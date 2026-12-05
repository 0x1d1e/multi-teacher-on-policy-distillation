import asyncio
import importlib.util
import json
import sys
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mopd.agent import MAX_CONTEXT_CHARS, Generation

if importlib.util.find_spec("harbor") is None:
    raise unittest.SkipTest("install harbor==0.28.0 for the optional Harbor agent tests")

from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig

from mopd import harbor_agent
from mopd.gguf import _TransportTimeout
from mopd.harbor_agent import MOPDHarborAgentV1


class ScriptedBackend:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.calls = []

    def generate(self, messages, *, max_new_tokens, temperature, seed):
        self.calls.append((messages, max_new_tokens, temperature, seed))
        action = next(self.actions)
        if isinstance(action, Generation):
            return action
        text = action if isinstance(action, str) else json.dumps(action)
        return Generation(text, [101, 102], [11, 12, 13])


class FakeEnvironment:
    """Exercise the generated Linux scripts against disposable test fixtures."""

    def __init__(self, workdir):
        self.workdir = workdir
        self.calls = []

    async def exec(self, command, *, timeout_sec):
        self.calls.append((command, timeout_sec))
        process = await asyncio.create_subprocess_shell(
            command, cwd=self.workdir, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_sec)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        return ExecResult(stdout=stdout.decode(errors="replace"), stderr=stderr.decode(errors="replace"),
                          return_code=process.returncode)


class FakeFastEnvironment:
    def __init__(self):
        self.calls = []

    async def exec(self, command, *, timeout_sec):
        self.calls.append((command, timeout_sec))
        if "pwd -P" in command:
            return ExecResult(stdout="/app\n", return_code=0)
        raise AssertionError("unexpected command")


class HarborAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workdir = self.root / "task workdir"
        self.workdir.mkdir()
        self.logs = self.root / "agent"

    async def run_agent(self, agent, environment):
        await agent.setup(environment)
        context = AgentContext(metadata={"existing": True})
        await agent.run("Repair the fixture.", environment, context)
        return context

    def log_rows(self, logs=None):
        return [json.loads(line) for line in ((logs or self.logs) / "mopd-actions.jsonl").read_text().splitlines()]

    async def test_compact_actions_use_harbor_workspace_and_preserve_feedback(self):
        project = self.workdir / "project"
        project.mkdir()
        source = project / "source file.txt"
        source.write_bytes(b"broken\r\n")
        source.chmod(0o751)
        backend = ScriptedBackend([
            '{"action":"submit","action":"submit"}',
            {"action": "list", "path": "."},
            {"action": "read", "path": "project/source file.txt"},
            {"action": "edit", "path": "project/source file.txt", "old": "broken\r\n", "new": "café\r\n"},
            {"action": "write", "path": "project/sub/new 'file'.txt", "content": "$(false) ; echo nope\n"},
            {"action": "exec", "command": "printf '%s\\n' \"$PWD\"; printf 'failure\\n' >&2; exit 3", "cwd": "project"},
            {"action": "test"},
            {"action": "submit"},
        ])
        environment = FakeEnvironment(self.workdir)
        agent = MOPDHarborAgentV1(self.logs, backend=backend, max_tokens=16, seed=10,
                                  temperature=0.25, max_seconds=10)
        context = await self.run_agent(agent, environment)
        self.assertEqual(source.read_bytes(), "café\r\n".encode())
        self.assertEqual(source.stat().st_mode & 0o777, 0o751)
        self.assertEqual((project / "sub/new 'file'.txt").read_text(), "$(false) ; echo nope\n")
        self.assertEqual(len(environment.calls), 6)
        self.assertTrue(all(0 < timeout <= 10 for _, timeout in environment.calls))
        self.assertEqual([call[1:] for call in backend.calls], [(16 - 2*i, 0.25, i + 10) for i in range(8)])
        self.assertEqual(context.n_output_tokens, 16)
        self.assertEqual(context.n_input_tokens, 24)
        self.assertEqual(context.metadata, {
            "existing": True, "mopd": {"termination": "submitted", "turns": 8, "submitted": True},
        })
        turns = self.log_rows()[:-1]
        self.assertIn("duplicate field", turns[0]["observation"])
        self.assertEqual(turns[1]["observation"], "project\n")
        self.assertEqual(turns[2]["observation"], "broken\r\n")
        self.assertIn(str(project), turns[5]["observation"])
        self.assertIn("exit code 3", turns[5]["observation"])
        self.assertIn("stderr:\nfailure", turns[5]["observation"])
        self.assertIn("No public test command", turns[6]["observation"])
        self.assertEqual(turns[6]["messages"][-1]["content"], "Tool observation:\n" + turns[5]["observation"])
        self.assertEqual(turns[7]["prompt_ids"], [11, 12, 13])
        self.assertEqual(turns[7]["token_ids"], [101, 102])
        self.assertEqual(self.log_rows()[-1]["event"], "end")

    async def test_rejects_direct_harness_paths_symlinks_and_edit_ambiguity(self):
        script = self.workdir / "source"
        script.write_text("aaa\n")
        (self.workdir / "shortcut").symlink_to("/tests")
        backend = ScriptedBackend([
            {"action": "exec", "command": "cat '/logs/verifier/reward.txt'"},
            {"action": "exec", "command": "cat /app/../solution/solve.sh"},
            {"action": "exec", "command": "pwd", "cwd": "../tests"},
            {"action": "read", "path": "/tests/test.sh"},
            {"action": "read", "path": "shortcut/test.sh"},
            {"action": "edit", "path": "source", "old": "aa", "new": "overlap"},
            {"action": "submit"},
        ])
        environment = FakeEnvironment(self.workdir)
        await self.run_agent(MOPDHarborAgentV1(self.logs, backend=backend), environment)
        self.assertEqual(len(environment.calls), 3)
        self.assertEqual(script.read_text(), "aaa\n")
        observations = [row["observation"] for row in self.log_rows()[:-1]]
        for index in (0, 1, 4):
            self.assertIn("Harbor harness path is reserved", observations[index])
        for index in (2, 3):
            self.assertIn("relative repository path", observations[index])
        self.assertIn("old text has multiple matches", observations[5])

    async def test_token_overrun_does_not_execute_action(self):
        environment = FakeFastEnvironment()
        backend = ScriptedBackend([Generation('{"action":"exec","command":"touch bad"}', [1, 2])])
        context = await self.run_agent(MOPDHarborAgentV1(self.logs, backend=backend, max_tokens=1), environment)
        self.assertEqual(len(environment.calls), 1)
        self.assertEqual(context.n_output_tokens, 2)
        self.assertEqual(context.metadata["mopd"]["termination"], "token_limit")
        self.assertIsNone(self.log_rows()[0]["action"])

    async def test_exec_output_and_turn_limit(self):
        environment = FakeEnvironment(self.workdir)
        backend = ScriptedBackend([{
            "action": "exec", "command": "printf '%010000d' 0; printf 'diagnostic\\n' >&2; exit 2",
        }])
        agent = MOPDHarborAgentV1(self.logs, backend=backend, max_turns=1)
        context = await self.run_agent(agent, environment)
        self.assertEqual(context.metadata["mopd"]["termination"], "turn_limit")
        observation = self.log_rows()[0]["observation"]
        self.assertTrue(observation.startswith("exit code 2\n"))
        self.assertIn("stderr:\ndiagnostic", observation)
        self.assertTrue(observation.endswith("[output truncated]"))

    async def test_generation_uses_shared_deadline_and_preserves_logged_prompts_and_ids(self):
        responses = iter([
            Generation('{"action":"test"}', [17, 19], [101, 102, 103]),
            Generation('{"action":"submit"}', [25], [201, 202]),
        ])

        def generate_until(messages, *, max_new_tokens, temperature, seed, deadline):
            self.assertTrue(harbor_agent._INFERENCE_LOCK.locked())
            self.assertGreater(deadline, time.monotonic())
            messages[0]["content"] = "backend mutation"
            return next(responses)

        backend = SimpleNamespace(generate=Mock(side_effect=AssertionError("used simple generation")),
                                  generate_until=Mock(side_effect=generate_until))
        agent = MOPDHarborAgentV1(self.logs, backend=backend, max_tokens=6, max_seconds=5,
                                  temperature=0.25, seed=3)
        before = time.monotonic()
        context = await self.run_agent(agent, FakeFastEnvironment())
        after = time.monotonic()
        first, second = [dict(call.kwargs) for call in backend.generate_until.call_args_list]
        first_deadline = first.pop("deadline")
        second_deadline = second.pop("deadline")
        self.assertGreaterEqual(first_deadline, before + 5)
        self.assertLessEqual(second_deadline, after + 5)
        self.assertAlmostEqual(first_deadline, second_deadline, delta=0.01)
        self.assertEqual(first, {"max_new_tokens": 6, "temperature": 0.25, "seed": 3})
        self.assertEqual(second, {"max_new_tokens": 4, "temperature": 0.25, "seed": 4})
        backend.generate.assert_not_called()
        turns = self.log_rows()[:-1]
        self.assertEqual([row["messages"][0]["content"] for row in turns], [harbor_agent._HARBOR_PROMPT] * 2)
        self.assertEqual([row["token_ids"] for row in turns], [[17, 19], [25]])
        self.assertEqual([row["prompt_ids"] for row in turns], [[101, 102, 103], [201, 202]])
        self.assertEqual((context.n_input_tokens, context.n_output_tokens), (5, 3))
        self.assertEqual(context.metadata["mopd"]["termination"], "submitted")

    async def test_cooperative_timeout_never_evicts_injected_backend(self):
        backend = SimpleNamespace(generate=Mock(), generate_until=Mock(side_effect=[
            _TransportTimeout("request timed out"), Generation('{"action":"submit"}', [1]),
        ]))
        agent = MOPDHarborAgentV1(self.logs, backend=backend, gguf_model_path="/model.gguf",
                                  llama_server_path="/bin/llama-server")
        cached = (agent._model_key, backend)
        lifetime = Mock(spec=ExitStack)
        with patch.object(harbor_agent, "_active_model", cached), \
                patch.object(harbor_agent, "_MODEL_LIFETIME", lifetime):
            context = await self.run_agent(agent, FakeFastEnvironment())
            self.assertEqual(context.metadata["mopd"]["termination"], "time_limit")
            self.assertEqual(self.log_rows()[0]["termination"], "time_limit")
            self.assertIs(harbor_agent._active_model, cached)
            lifetime.close.assert_not_called()
            context = await self.run_agent(agent, FakeFastEnvironment())
            self.assertEqual(context.metadata["mopd"]["termination"], "submitted")
        backend.generate.assert_not_called()

    async def test_simple_backend_timeout_before_trial_deadline_remains_an_error(self):
        backend = SimpleNamespace(generate_until=None, generate=Mock(side_effect=TimeoutError("backend timed out")))
        agent = MOPDHarborAgentV1(self.logs, backend=backend)
        with self.assertRaisesRegex(TimeoutError, "backend timed out"):
            await self.run_agent(agent, FakeFastEnvironment())
        backend.generate.assert_called_once()
        self.assertEqual(self.log_rows()[0]["termination"], "error")

    async def test_wall_timeout_during_environment_command(self):
        class BlockingEnvironment(FakeFastEnvironment):
            async def exec(self, command, *, timeout_sec):
                if "pwd -P" in command:
                    return await super().exec(command, timeout_sec=timeout_sec)
                self.calls.append((command, timeout_sec))
                await asyncio.Future()

        environment = BlockingEnvironment()
        backend = ScriptedBackend([{"action": "exec", "command": "sleep 10"}])
        context = await self.run_agent(
            MOPDHarborAgentV1(self.logs, backend=backend, max_seconds=0.1), environment,
        )
        self.assertEqual(context.metadata["mopd"]["termination"], "time_limit")
        self.assertEqual(environment.calls[1][1], 1)
        self.assertIn("timeout --signal=KILL", environment.calls[1][0])
        self.assertIn("interrupted", self.log_rows()[0]["observation"])

    async def test_timed_out_worker_keeps_model_exclusive_until_it_returns(self):
        entered = threading.Event()
        release = threading.Event()
        calls = []

        class Backend:
            def generate(self, messages, *, max_new_tokens, temperature, seed):
                calls.append(seed)
                if seed == 1:
                    entered.set()
                    release.wait(5)
                return Generation('{"action":"submit"}', [1])

        backend = Backend()
        first = MOPDHarborAgentV1(self.logs, backend=backend, max_seconds=0.15, seed=1)
        second = MOPDHarborAgentV1(self.root / "second", backend=backend, max_seconds=0.15, seed=2)
        third = MOPDHarborAgentV1(self.root / "third", backend=backend, max_seconds=2, seed=3)
        environment = FakeFastEnvironment()
        try:
            result = await self.run_agent(first, environment)
            self.assertTrue(entered.is_set())
            self.assertEqual(result.metadata["mopd"]["termination"], "time_limit")
            result = await self.run_agent(second, environment)
            self.assertEqual(result.metadata["mopd"]["termination"], "time_limit")
            self.assertEqual(calls, [1])
        finally:
            release.set()
        result = await self.run_agent(third, environment)
        self.assertEqual(result.metadata["mopd"]["termination"], "submitted")
        self.assertEqual(calls, [1, 3])

    async def test_managed_gguf_reloads_only_after_transport_timeout(self):
        first = SimpleNamespace(generate=Mock(), generate_until=Mock(side_effect=[
            TimeoutError("deadline reached before request"), _TransportTimeout("transport timed out"),
        ]))
        replacement = SimpleNamespace(generate_until=Mock(return_value=Generation('{"action":"submit"}', [1])))
        reaped = Mock()
        first_context = Mock()
        first_context.__enter__ = Mock(return_value=first)
        first_context.__exit__ = reaped
        replacement_context = Mock()
        replacement_context.__enter__ = Mock(return_value=replacement)
        replacement_context.__exit__ = Mock()
        gguf = Mock(side_effect=[first_context, replacement_context])
        agent = MOPDHarborAgentV1(self.logs, gguf_model_path="/model.gguf", llama_server_path="/bin/llama-server")

        def assert_eviction(*exc):
            self.assertTrue(harbor_agent._INFERENCE_LOCK.locked())
            self.assertIsNone(harbor_agent._active_model)

        reaped.side_effect = assert_eviction
        with ExitStack() as lifetime, patch.object(harbor_agent, "_MODEL_LIFETIME", lifetime), \
                patch.object(harbor_agent, "_active_model", None), patch("mopd.gguf.GGUFBackend", gguf):
            context = await self.run_agent(agent, FakeFastEnvironment())
            self.assertEqual(context.metadata["mopd"]["termination"], "time_limit")
            self.assertIs(harbor_agent._active_model[1], first)
            reaped.assert_not_called()
            context = await self.run_agent(agent, FakeFastEnvironment())
            self.assertEqual(context.metadata["mopd"]["termination"], "time_limit")
            self.assertIsNone(harbor_agent._active_model)
            reaped.assert_called_once()
            context = await self.run_agent(agent, FakeFastEnvironment())
            self.assertEqual(context.metadata["mopd"]["termination"], "submitted")
            self.assertIs(harbor_agent._active_model[1], replacement)
        first.generate.assert_not_called()
        self.assertEqual(gguf.call_count, 2)
        replacement_context.__exit__.assert_called_once()

    async def test_versioned_plugin_path_loads_native_and_gguf_backends_lazily(self):
        generate = Generation('{"action":"submit"}', [1])
        native = Mock(return_value=SimpleNamespace(generate=Mock(return_value=generate)))
        gguf_instance = Mock()
        gguf_instance.__enter__ = Mock(return_value=SimpleNamespace(generate=Mock(return_value=generate)))
        gguf_instance.__exit__ = Mock(return_value=False)
        gguf = Mock(return_value=gguf_instance)
        config = AgentConfig(name="mopd.harbor_agent:MOPDHarborAgentV1", kwargs={"model_id": "/model"})
        with ExitStack() as lifetime, patch.object(harbor_agent, "_MODEL_LIFETIME", lifetime), \
                patch.object(harbor_agent, "_active_model", None), patch.dict(sys.modules, {
                    "mopd.model": SimpleNamespace(ModelBackend=native),
                    "mopd.gguf": SimpleNamespace(GGUFBackend=gguf),
                }):
            agent = AgentFactory.create_agent_from_config(config, self.logs)
            await agent.setup(FakeFastEnvironment())
            native.assert_not_called()
            self.assertEqual(agent.version(), "1.0.0")
            await self.run_agent(agent, FakeFastEnvironment())
            await self.run_agent(AgentFactory.create_agent_from_config(config, self.root / "reuse"), FakeFastEnvironment())
            native.assert_called_once_with("/model", local_files_only=True)
            gguf_agent = MOPDHarborAgentV1(self.root / "gguf", gguf_model_path="/model.gguf",
                                           llama_server_path="/bin/llama-server", backend_options={"threads": 2})
            await self.run_agent(gguf_agent, FakeFastEnvironment())
            gguf.assert_called_once_with("/bin/llama-server", "/model.gguf", threads=2)
            gguf_instance.__enter__.assert_called_once()
        gguf_instance.__exit__.assert_called_once()

    def test_context_limit_includes_harbor_system_prompt(self):
        messages = harbor_agent._messages("x" * MAX_CONTEXT_CHARS, [("old", "feedback")])
        self.assertEqual(len(messages), 2)
        self.assertEqual(sum(len(message["content"]) for message in messages), MAX_CONTEXT_CHARS)
        self.assertTrue(messages[-1]["content"].endswith("[instruction truncated]"))
        self.assertNotIn("/workspace", messages[0]["content"])
