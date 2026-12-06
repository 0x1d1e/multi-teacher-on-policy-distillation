import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unittest
from dataclasses import asdict
from unittest.mock import patch

from mopd.agent import MAX_FEEDBACK_CHARS, SYSTEM_PROMPT, Generation, Task, render_prompt, run_adaptive, run_episode
from mopd.sandbox import CommandResult, DEFAULT_IMAGE, MAX_FILE_BYTES, MAX_OUTPUT, Sandbox, SandboxError, SandboxTimeout


class ScriptedBackend:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.calls = []

    def generate(self, messages, *, max_new_tokens, temperature, seed):
        self.calls.append((messages, max_new_tokens, temperature, seed))
        action = next(self.actions)
        text = action if isinstance(action, str) else json.dumps(action)
        return Generation(text=text, token_ids=[101, 102], prompt_ids=[11, 12])


class DeadlineBackend(ScriptedBackend):
    def __init__(self, actions):
        super().__init__(actions)
        self.deadlines = []

    def generate(self, messages, *, max_new_tokens, temperature, seed):
        raise AssertionError("generate_until should be preferred")

    def generate_until(self, messages, *, max_new_tokens, temperature, seed, deadline):
        self.deadlines.append(deadline)
        return super().generate(messages, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)


class RuntimeTests(unittest.TestCase):
    def test_generation_uses_same_deadline_as_workspace_and_public_verifier(self):
        backend = DeadlineBackend([{"action": "read", "path": "file.txt"}, {"action": "submit"}])
        task = Task("deadline", "Read and submit.", {"file.txt": "answer"}, "true")
        with patch("mopd.agent.Sandbox") as sandbox, patch("mopd.agent.time") as clock:
            clock.monotonic.return_value = 12.0
            workspace = sandbox.return_value.__enter__.return_value
            workspace.read.return_value = "answer"
            workspace.snapshot.return_value = (task.files, [], 0)
            workspace.execute.return_value = CommandResult(0, "", False)
            episode = run_episode(backend, task, max_seconds=5, max_tokens=8, seed=17, temperature=0.2)

        self.assertEqual(episode.termination, "submitted", episode.error)
        self.assertTrue(episode.public_passed)
        self.assertEqual(backend.deadlines, [17.0, 17.0])
        self.assertEqual([call[1:] for call in backend.calls], [(8, 0.2, 17), (6, 0.2, 18)])
        self.assertEqual([call.kwargs["deadline"] for call in sandbox.call_args_list], [17.0, 17.0])
        self.assertEqual(sandbox.return_value.__exit__.call_count, 2)

    def test_cooperative_timeout_and_late_output_leave_workspace_unmodified(self):
        task = Task("deadline", "Submit.", {}, "")
        for late_result in (False, True):
            with self.subTest(late_result=late_result):
                backend = DeadlineBackend([{"action": "submit"}])
                with patch("mopd.agent.Sandbox") as sandbox, patch("mopd.agent.time") as clock:
                    def generate(*args, deadline, **kwargs):
                        clock.monotonic.return_value = deadline
                        if not late_result:
                            raise TimeoutError
                        return Generation('{"action":"submit"}', [101])

                    clock.monotonic.return_value = 12.0
                    with patch.object(backend, "generate_until", side_effect=generate):
                        episode = run_episode(backend, task, max_seconds=5, recover_snapshot=True)

                self.assertEqual(episode.termination, "time_limit" if late_result else "backend_timeout")
                self.assertFalse(episode.submitted)
                self.assertFalse(episode.recovered_snapshot)
                sandbox.return_value.__enter__.return_value.snapshot.assert_not_called()
                sandbox.return_value.__exit__.assert_called_once_with(None, None, None)

    def test_recovery_only_snapshots_changed_files_or_executable_modes_before_teardown(self):
        task = Task("recover", "Fix and submit.", {"file.txt": "old"}, "true")
        write = {"action": "write", "path": "file.txt", "content": "new"}
        read = {"action": "read", "path": "file.txt"}
        for termination, actions, tokens, files, executable_files, status in (
            ("turn_limit", [write], 8, {"file.txt": "new"}, [], "captured"),
            ("token_limit", [write], 2, task.files, ["file.txt"], "captured"),
            ("loop_detected", [write, read, read, read], 16, {"file.txt": "new"}, [], "captured"),
            ("turn_limit", [read], 8, task.files, [], "unchanged"),
        ):
            with self.subTest(termination=termination, status=status):
                backend = DeadlineBackend(actions)
                with patch("mopd.agent.Sandbox") as sandbox:
                    context = sandbox.return_value
                    workspace = context.__enter__.return_value
                    workspace.read.return_value = "new"

                    def snapshot():
                        context.__exit__.assert_not_called()
                        return files, executable_files, 0

                    workspace.snapshot.side_effect = snapshot
                    episode = run_episode(backend, task, max_tokens=tokens, max_turns=len(actions),
                                          recover_snapshot=True)

                self.assertEqual(episode.termination, termination)
                self.assertEqual(episode.recovery_status, status)
                self.assertEqual(episode.recovered_snapshot, status == "captured")
                self.assertFalse(episode.submitted)
                self.assertIsNone(episode.public_passed)
                self.assertEqual(episode.candidate_files, files if episode.recovered_snapshot else {})
                self.assertEqual(episode.candidate_executable_files, executable_files)
                self.assertEqual(len(backend.calls), len(actions))
                self.assertEqual([step.action for step in episode.steps], actions)
                self.assertEqual([step.token_ids for step in episode.steps], [[101, 102]] * len(actions))
                workspace.snapshot.assert_called_once_with()
                workspace.execute.assert_not_called()
                sandbox.assert_called_once()

    def test_recovery_skips_backend_sandbox_and_expired_episode_errors(self):
        task = Task("recover", "Fix and submit.", {"file.txt": "old"}, "")
        write = {"action": "write", "path": "file.txt", "content": "new"}
        for termination in ("backend_error", "sandbox_error", "time_limit", "turn_limit"):
            with self.subTest(termination=termination):
                backend = DeadlineBackend([write])
                with patch("mopd.agent.Sandbox") as sandbox, patch("mopd.agent.time") as clock:
                    clock.monotonic.return_value = 10.0
                    workspace = sandbox.return_value.__enter__.return_value
                    if termination == "sandbox_error":
                        sandbox.return_value.__enter__.side_effect = SandboxError("workspace unavailable")
                    elif termination == "time_limit":
                        workspace.write.side_effect = SandboxTimeout("write timed out")
                    elif termination == "turn_limit":
                        def finish_write(*args):
                            clock.monotonic.return_value = 15.0

                        workspace.write.side_effect = finish_write
                    turns = 2 if termination == "backend_error" else 1
                    episode = run_episode(backend, task, max_turns=turns, max_seconds=5, recover_snapshot=True)

                self.assertEqual(episode.termination, termination)
                self.assertEqual(episode.recovery_status, "budget_exhausted" if termination == "turn_limit" else "ineligible")
                self.assertFalse(episode.recovered_snapshot)
                self.assertEqual(episode.candidate_files, {})
                workspace.snapshot.assert_not_called()

    def test_failed_recovery_and_failed_cleanup_leave_no_candidate(self):
        task = Task("recover", "Fix and submit.", {"file.txt": "old"}, "")
        write = {"action": "write", "path": "file.txt", "content": "new"}
        for recovery_status, error in (
            ("snapshot_error", SandboxError("snapshot failed")),
            ("snapshot_timeout", SandboxTimeout("snapshot timed out")),
            ("ineligible", None),
        ):
            with self.subTest(recovery_status=recovery_status):
                with patch("mopd.agent.Sandbox") as sandbox:
                    context = sandbox.return_value
                    workspace = context.__enter__.return_value
                    workspace.snapshot.return_value = ({"file.txt": "new"}, [], 0)
                    workspace.snapshot.side_effect = error
                    if error is None:
                        context.__exit__.side_effect = SandboxError("cleanup failed")
                    episode = run_episode(DeadlineBackend([write]), task, max_turns=1, recover_snapshot=True)

                self.assertEqual(episode.termination, "sandbox_error" if error is None else "turn_limit")
                self.assertEqual(episode.recovery_status, recovery_status)
                self.assertFalse(episode.recovered_snapshot)
                self.assertEqual(episode.candidate_files, {})
                workspace.snapshot.assert_called_once_with()

    def test_native_call_requires_backend_opt_in(self):
        response = "<tool_call>\n<function=submit>\n</function>\n</tool_call>"
        backend = ScriptedBackend([response])
        with patch("mopd.agent.Sandbox") as sandbox:
            episode = run_episode(backend, Task("json", "Submit.", {}, ""), max_turns=1)

        self.assertFalse(episode.submitted)
        self.assertIsNone(episode.steps[0].action)
        self.assertTrue(episode.steps[0].observation.startswith("Action failed: "))
        sandbox.return_value.__enter__.return_value.snapshot.assert_not_called()

    def test_legacy_backend_timeout_still_cleans_up_while_inference_is_running(self):
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        backend = ScriptedBackend([{"action": "submit"}])

        def generate(*args, **kwargs):
            started.set()
            try:
                release.wait(timeout=3)
                return Generation('{"action":"submit"}', [101])
            finally:
                finished.set()

        with patch("mopd.agent.Sandbox") as sandbox, patch.object(backend, "generate", side_effect=generate):
            try:
                episode = run_episode(backend, Task("deadline", "Submit.", {}, ""), max_seconds=0.5)
                self.assertEqual(episode.termination, "backend_timeout")
                self.assertTrue(started.is_set())
                self.assertFalse(finished.is_set())
                self.assertFalse(episode.submitted)
                sandbox.return_value.__exit__.assert_called_once_with(None, None, None)
            finally:
                release.set()
            self.assertTrue(finished.wait(timeout=3))

    def test_third_identical_inspection_ends_episode_and_cleans_up(self):
        read = {"action": "read", "path": "file.txt"}
        backend = ScriptedBackend([read, '{"path":"file.txt","action":"read"}', read, {"action": "submit"}])
        task = Task("loop", "Read and submit.", {"file.txt": "answer"}, "true")
        with patch("mopd.agent.Sandbox") as sandbox:
            workspace = sandbox.return_value.__enter__.return_value
            workspace.read.return_value = "answer"
            episode = run_episode(backend, task)

        self.assertEqual(episode.termination, "loop_detected")
        self.assertEqual([step.observation for step in episode.steps], ["answer"] * 3)
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(workspace.read.call_count, 3)
        self.assertFalse(episode.submitted)
        workspace.snapshot.assert_not_called()
        workspace.execute.assert_not_called()
        sandbox.return_value.__exit__.assert_called_once_with(None, None, None)

    def test_changed_inspection_output_and_repeated_commands_allow_submission(self):
        read = {"action": "read", "path": "file.txt"}
        command = {"action": "exec", "command": "printf x >> file.txt"}
        backend = ScriptedBackend([read, read, read, command, command, command, {"action": "submit"}])
        task = Task("progress", "Update and submit.", {"file.txt": "old"}, "")
        with patch("mopd.agent.Sandbox") as sandbox:
            workspace = sandbox.return_value.__enter__.return_value
            workspace.read.side_effect = [SandboxError("missing"), SandboxError("missing"), "answer"]
            workspace.execute.return_value = CommandResult(0, "", False)
            workspace.snapshot.return_value = ({"file.txt": "answerxxx"}, [], 0)
            episode = run_episode(backend, task)

        self.assertEqual(episode.termination, "submitted", episode.error)
        self.assertEqual([step.observation for step in episode.steps[:3]], ["Action failed: missing"] * 2 + ["answer"])
        self.assertEqual(workspace.execute.call_count, 3)
        self.assertEqual(episode.candidate_files, {"file.txt": "answerxxx"})

    def test_redundant_test_nudge_and_loop_detection_preserves_failure_feedback(self):
        from mopd.agent import REDUNDANT_TEST_OBSERVATION, unsubmitted_feedback

        test_action = {"action": "test"}
        backend = ScriptedBackend([test_action, test_action, test_action, {"action": "submit"}])
        task = Task("test-loop", "Fix and submit.", {"file.txt": "old"}, "python3 smoke_test.py")
        with patch("mopd.agent.Sandbox") as sandbox:
            workspace = sandbox.return_value.__enter__.return_value
            workspace.execute.return_value = CommandResult(1, "AssertionError: expected 1", False)
            episode = run_episode(backend, task, max_turns=6)

        self.assertEqual(episode.termination, "loop_detected")
        self.assertEqual(workspace.execute.call_count, 1)
        self.assertEqual(len(episode.steps), 3)
        self.assertEqual(episode.steps[1].observation, REDUNDANT_TEST_OBSERVATION)
        self.assertEqual(episode.steps[2].observation, REDUNDANT_TEST_OBSERVATION)
        fb = unsubmitted_feedback(episode)
        self.assertIn("AssertionError: expected 1", fb)
        self.assertNotIn(REDUNDANT_TEST_OBSERVATION, fb)


    def test_adaptive_retry_uses_latest_failed_tool_observation_from_unsubmitted_attempt(self):
        backend = DeadlineBackend([
            {"action": "test"},
            {"action": "exec", "command": "false"},
            {"action": "exec", "command": "true"},
            {"action": "read", "path": "file.txt"},
            {"action": "submit"},
        ])
        task = Task("retry", "Fix and submit.", {"file.txt": "answer"}, "true")
        with patch("mopd.agent.Sandbox") as sandbox:
            workspace = sandbox.return_value.__enter__.return_value
            workspace.execute.side_effect = [
                CommandResult(1, "earlier failure", False),
                CommandResult(-9, "latest failure\n" + "x" * MAX_FEEDBACK_CHARS, False),
                CommandResult(0, "exit code 7\nsuccessful command output", False),
                CommandResult(0, "", False),
            ]
            workspace.read.return_value = "Action failed: file contents"
            workspace.snapshot.return_value = (task.files, [], 0)
            result = run_adaptive(backend, task, max_turns=4)

        self.assertEqual(result.accepted_index, 1)
        self.assertFalse(result.episodes[0].submitted)
        self.assertEqual(backend.calls[0][0], render_prompt(task))
        messages = backend.calls[4][0]
        self.assertEqual(len(messages), 2)
        prefix = render_prompt(task)[1]["content"] + "\n\nPrevious attempt's feedback:\n"
        retry_prompt = messages[1]["content"]
        self.assertTrue(retry_prompt.startswith(prefix))
        feedback = retry_prompt[len(prefix):]
        self.assertIn("exit code -9\nlatest failure", feedback)
        self.assertNotIn("earlier failure", feedback)
        self.assertNotIn("successful command output", feedback)
        self.assertNotIn("file contents", feedback)
        self.assertLessEqual(len(feedback), MAX_FEEDBACK_CHARS)

    def test_adaptive_retry_uses_failed_action_or_termination_guidance(self):
        for inspection, expected in [
            (SandboxError("missing file"), "Action failed: missing file"),
            ("Action failed: file contents", "turn limit"),
        ]:
            with self.subTest(inspection=inspection):
                task = Task("retry", "Fix and submit.", {"file.txt": "answer"}, "true")
                backend = DeadlineBackend([{"action": "read", "path": "file.txt"}, {"action": "submit"}])
                with patch("mopd.agent.Sandbox") as sandbox:
                    workspace = sandbox.return_value.__enter__.return_value
                    workspace.read.side_effect = [inspection]
                    workspace.snapshot.return_value = (task.files, [], 0)
                    workspace.execute.return_value = CommandResult(0, "", False)
                    result = run_adaptive(backend, task, max_turns=1)

                self.assertEqual(result.accepted_index, 1)
                retry_prompt = backend.calls[1][0][1]["content"]
                self.assertIn(expected, retry_prompt)
                self.assertNotIn("file contents", retry_prompt)


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("docker"):
            raise unittest.SkipTest("Docker CLI is unavailable")
        for args in (["info"], ["image", "inspect", os.environ.get("MOPD_SANDBOX_IMAGE", DEFAULT_IMAGE)]):
            try:
                result = subprocess.run(["docker", *args], capture_output=True, timeout=10)
            except subprocess.TimeoutExpired as error:
                raise unittest.SkipTest("Docker preflight timed out") from error
            if result.returncode:
                raise unittest.SkipTest("Docker daemon or configured local image is unavailable")

    def test_actions_and_fresh_public_verification(self):
        backend = ScriptedBackend([
            '{"action":"submit","action":"submit"}',
            {"action": "list", "path": "."},
            {"action": "read", "path": "../answer.txt"},
            {"action": "read", "path": "src/answer.txt"},
            {"action": "write", "path": "src/answer.txt", "content": "fixed\n"},
            {"action": "exec", "cwd": "src", "command": (
                "test \"$(pwd)\" = /workspace/src && test \"$(id -u)\" = 65534 && "
                "test -z \"$MOPD_RUNTIME_TEST_SECRET\" && test ! -S /var/run/docker.sock && "
                "test ! -e /dev/nvidia0 && test ! -e /dev/dri/renderD128 && "
                "python3 -c 'import socket; assert [name for _, name in socket.if_nameindex()] == [\"lo\"]' && "
                "rm obsolete.txt && touch /tmp/episode-only && "
                "printf '%s\\n' '#!/bin/sh' 'echo ready' > status.sh && chmod +x status.sh"
            )},
            {"action": "test"},
            {"action": "submit"},
        ])
        task = Task(
            "local", "Fix the answer and delete the obsolete file.",
            {"src/answer.txt": "broken\n", "src/obsolete.txt": "remove me\n"},
            "test ! -e /tmp/episode-only && test ! -e src/obsolete.txt && grep -qx fixed src/answer.txt "
            "&& test \"$(src/status.sh)\" = ready",
        )
        with patch.dict(os.environ, {"MOPD_RUNTIME_TEST_SECRET": "must stay on host"}):
            episode = run_episode(backend, task, seed=17)

        self.assertTrue(episode.submitted, episode.error)
        self.assertEqual(episode.candidate_files, {
            "src/answer.txt": "fixed\n", "src/status.sh": "#!/bin/sh\necho ready\n",
        })
        self.assertEqual(episode.candidate_executable_files, ["src/status.sh"])
        self.assertIn("duplicate field", episode.steps[0].observation)
        self.assertIn('"src"/', episode.steps[1].observation)
        self.assertIn("relative repository path", episode.steps[2].observation)
        self.assertEqual(episode.steps[3].observation, "broken\n")
        self.assertEqual(episode.steps[5].observation, "exit code 0")
        self.assertEqual(episode.steps[6].observation, "exit code 1")
        self.assertTrue(episode.public_passed, episode.public_feedback)
        self.assertEqual(episode.steps[-1].score, 1.0)
        self.assertEqual(episode.steps[-1].prompt_ids + episode.steps[-1].token_ids, [11, 12, 101, 102])
        self.assertEqual(episode.steps[-1].messages, backend.calls[-1][0])
        history = [(step.raw_response, step.observation) for step in episode.steps[:-1]]
        self.assertEqual(render_prompt(task, history), backend.calls[-1][0])
        self.assertEqual(episode.steps[0].messages[0]["content"], SYSTEM_PROMPT)
        self.assertEqual(backend.calls[-1][1:], (1010, 0.0, 24))
        json.dumps(asdict(episode))

    def test_native_actions_share_workspace_and_preserve_trace(self):
        # Replay an LFM3 call recorded by the JSON baseline in lfm3-base-dev-v1.
        inspect = (
            '<tool_call>\n<function=exec>\n<parameter=command>\n'
            'find /workspace -type f -name "*.py" | head -20\n</parameter>\n'
            '<parameter=cwd>\n/workspace\n</parameter>\n</function>\n</tool_call>'
        )
        write = (
            "<tool_call>\n<function=write>\n<parameter=path>\nanswer.py\n</parameter>\n"
            "<parameter=content>\nanswer = 42\n\n</parameter>\n</function>\n</tool_call>"
        )
        actions = [
            '{"action":"submit"}',
            inspect,
            write,
            "<tool_call>\n<function=test>\n</function>\n</tool_call>",
            "<tool_call>\n<function=submit>\n</function>\n</tool_call>",
        ]
        backend = DeadlineBackend(actions)
        backend.native_tools = True
        task = Task("native", "Set answer to 42.", {"answer.py": "answer = 0\n"}, "grep -qx 'answer = 42' answer.py")
        episode = run_episode(backend, task, max_tokens=10)

        self.assertEqual(episode.termination, "submitted", episode.error)
        self.assertTrue(episode.public_passed, episode.public_feedback)
        self.assertEqual(episode.candidate_files, {"answer.py": "answer = 42\n"})
        self.assertIsNone(episode.steps[0].action)
        self.assertTrue(episode.steps[0].observation.startswith("Action failed: "))
        self.assertEqual(episode.steps[1].action["cwd"], ".")
        self.assertEqual(episode.steps[1].observation.splitlines(), ["exit code 0", "/workspace/answer.py"])
        self.assertEqual(episode.steps[3].observation, "exit code 0")
        self.assertEqual([step.raw_response for step in episode.steps], actions)
        self.assertEqual([step.token_ids for step in episode.steps], [[101, 102]] * 5)
        self.assertEqual([step.prompt_ids for step in episode.steps], [[11, 12]] * 5)
        self.assertEqual([call[1] for call in backend.calls], [10, 8, 6, 4, 2])
        self.assertEqual(backend.deadlines, [backend.deadlines[0]] * 5)
        self.assertEqual(episode.steps[-1].messages, backend.calls[-1][0])
        self.assertEqual(episode.steps[-1].messages[-2:], [
            {"role": "assistant", "content": actions[-2]},
            {"role": "user", "content": "Tool observation:\nexit code 0"},
        ])

    def test_command_confirmation_preserves_observations_and_rejects_missing_cwd(self):
        actions = [
            {"action": "exec", "cwd": "missing", "command": "exit 0"},
            {"action": "exec", "cwd": "existing", "command": "exec 2>&1; printf out; printf err >&2; exit 7"},
            {"action": "exec", "command": "kill -TERM $$"},
            {"action": "test"},
        ]
        task = Task("confirmation", "Run checked commands.", {"existing/file": ""}, "exit 0")
        stock = run_episode(ScriptedBackend(actions), task, max_turns=len(actions))
        confirmed = run_episode(ScriptedBackend(actions), task, max_turns=len(actions), confirm_commands=True)
        self.assertEqual([step.command_exit_code for step in stock.steps], [None] * len(actions))
        self.assertEqual([step.command_exit_code for step in confirmed.steps], [None, 7, -15, 0])
        self.assertTrue(confirmed.steps[0].observation.startswith("exit code 1\nexec:"))
        self.assertEqual(confirmed.steps[1].observation, "exit code 7\nouterr")
        self.assertEqual(confirmed.steps[2].observation, "exit code 143")
        for left, right in zip(stock.steps, confirmed.steps, strict=True):
            self.assertEqual(left.observation, right.observation)
            self.assertEqual(left.messages, right.messages)
            self.assertEqual(left.prompt_ids, right.prompt_ids)
            self.assertEqual(left.token_ids, right.token_ids)

    def test_command_confirmation_captures_stdout_and_stderr(self):
        backend = ScriptedBackend([{"action": "exec", "command": "echo stdout; echo stderr >&2; exit 7"}])
        episode = run_episode(backend, Task("command-output", "Run a command.", {}, ""),
                              max_turns=1, confirm_commands=True)

        step, = episode.steps
        self.assertEqual(step.command_exit_code, 7)
        self.assertEqual(step.observation.splitlines(), ["exit code 7", "stdout", "stderr"])

    def test_context_and_output_caps(self):
        command = {"action": "exec", "command": "python3 -c 'print(\"x\" * 50000)'"}
        backend = ScriptedBackend([command, command, command, {"action": "list", "path": "."}])
        episode = run_episode(backend, Task("limits", "Example task.", {}, ""), max_tokens=8)

        self.assertEqual(episode.termination, "token_limit")
        self.assertFalse(episode.submitted)
        self.assertEqual(episode.candidate_files, {})
        self.assertIn("[output truncated]", episode.steps[0].observation)
        self.assertLess(len(episode.steps[0].observation), MAX_OUTPUT + 100)
        last = episode.steps[-1].messages
        self.assertEqual([message["role"] for message in last], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(last[-1]["content"], "Tool observation:\n" + episode.steps[2].observation)

    def test_adaptive_retry_uses_original_files_and_public_feedback(self):
        backend = ScriptedBackend([
            {"action": "write", "path": "answer.txt", "content": "wrong"},
            {"action": "submit"},
            {"action": "read", "path": "answer.txt"},
            {"action": "write", "path": "answer.txt", "content": "right"},
            {"action": "submit"},
        ])
        task = Task("retry", "Write the right answer.", {"answer.txt": "initial"}, "grep -x right answer.txt || cat answer.txt >&2 && grep -qx right answer.txt")
        result = run_adaptive(backend, task, branches=3, seed=5)

        self.assertEqual(result.accepted_index, 1)
        self.assertFalse(result.episodes[0].public_passed)
        self.assertEqual(result.episodes[1].steps[0].observation, "initial")
        self.assertIn("Public test exit code 1\nwrong", backend.calls[2][0][1]["content"])
        self.assertEqual(result.episodes[1].candidate_files, {"answer.txt": "right"})
        self.assertEqual([episode.seed for episode in result.episodes], [5, 6])
        json.dumps(asdict(result))

    def test_exact_edit_through_action_schema(self):
        backend = ScriptedBackend([
            {"action": "edit", "path": "file.txt", "old": "aa", "new": "changed"},
            {"action": "edit", "path": "file.txt", "old": "missing", "new": "changed"},
            {"action": "edit", "path": "file.txt", "old": "", "new": "changed"},
            {"action": "edit", "path": "file.txt", "old": "bbb", "new": "", "extra": "invalid"},
            {"action": "edit", "path": "../file.txt", "old": "bbb", "new": ""},
            {"action": "exec", "command": "ln -s file.txt link.txt && chmod +x file.txt"},
            {"action": "edit", "path": "link.txt", "old": "bbb", "new": ""},
            {"action": "edit", "path": "file.txt", "old": "bbb\r\n", "new": ""},
            {"action": "submit"},
        ])
        task = Task("edit", "Remove one line.", {"file.txt": "aaa\r\nbbb\r\ncafé\r\n"}, "")
        episode = run_episode(backend, task, max_turns=9)

        for index, message in enumerate((
            "multiple matches", "old text was not found", "old text must be nonempty",
            "invalid fields", "relative repository path",
        )):
            self.assertIn(message, episode.steps[index].observation)
        self.assertEqual(episode.steps[5].observation, "exit code 0")
        self.assertIn("Action failed: edit:", episode.steps[6].observation)
        self.assertEqual(episode.steps[7].observation, "File edited.")
        self.assertEqual(episode.candidate_files, {"file.txt": "aaa\r\ncafé\r\n"})
        self.assertEqual(episode.candidate_executable_files, ["file.txt"])

    def test_edit_size_bounds_leave_file_unchanged(self):
        original = "a" * (MAX_FILE_BYTES - 1) + "b"
        with Sandbox({"file.txt": original}, deadline=time.monotonic() + 15) as workspace:
            with self.assertRaisesRegex(ValueError, "combined edit text exceeds"):
                workspace.edit("file.txt", "a" * MAX_FILE_BYTES, "b")
            with self.assertRaisesRegex(SandboxError, "edited file exceeds"):
                workspace.edit("file.txt", "b", "é")
            self.assertEqual(workspace.snapshot()[0], {"file.txt": original})
            self.assertEqual(workspace.execute("printf c >> file.txt").returncode, 0)
            with self.assertRaisesRegex(SandboxError, "file exceeds"):
                workspace.edit("file.txt", "c", "")

    @unittest.skipUnless(hasattr(os, "sched_getaffinity") and shutil.which("taskset"), "requires Linux taskset")
    def test_container_inherits_taskset_cpu_affinity(self):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 2:
            self.skipTest("a narrower affinity mask requires at least two CPUs")
        chosen = cpus[::2][:2]
        script = """
import json
import os
import time
from mopd.sandbox import Sandbox

with Sandbox({}, deadline=time.monotonic() + 15) as workspace:
    result = workspace.execute("python3 -c 'import os; print(sorted(os.sched_getaffinity(0)))'")
    print(json.dumps([sorted(os.sched_getaffinity(0)), json.loads(result.output)]))
"""
        output = subprocess.check_output(
            ["taskset", "--cpu-list", ",".join(map(str, chosen)), sys.executable, "-B", "-c", script],
            timeout=22,
        )
        self.assertEqual(json.loads(output), [chosen, chosen])

    def test_command_timeout_disposes_workspace(self):
        with Sandbox({}, deadline=time.monotonic() + 15) as workspace:
            with patch("mopd.sandbox.MAX_COMMAND_SECONDS", 0.25), self.assertRaises(SandboxTimeout):
                workspace.execute("sleep 30")
            with self.assertRaisesRegex(SandboxError, "workspace is unavailable"):
                workspace.list()
        check = subprocess.run(["docker", "container", "inspect", workspace._name], capture_output=True, timeout=5)
        self.assertNotEqual(check.returncode, 0)
        self.assertIn(b"No such", check.stderr)


if __name__ == "__main__":
    unittest.main()
