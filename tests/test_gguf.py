from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

from mopd.agent import Task, run_episode
from mopd.gguf import GGUFBackend, _request, _TransportTimeout


_MOCK_SERVER = dedent(r'''
    from contextlib import suppress
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import os
    from pathlib import Path
    import sys
    from time import sleep

    args = sys.argv[1:]
    for flag in ("--offline", "--jinja", "--no-mmproj", "--no-ui", "--no-context-shift"):
        assert flag in args
    for name in ("LLAMA_ARG_HF_REPO", "LLAMA_ARG_CONNECT", "LLAMA_ARG_RPC"):
        assert name not in os.environ

    def value(flag):
        return args[args.index(flag) + 1]

    model_path = Path(value("--model"))
    assert model_path.name == "model-00001-of-00002.gguf"
    assert value("--host") == "127.0.0.1" and value("--port") == "0"
    assert value("--parallel") == "1"
    assert len(os.sched_getaffinity(0)) == int(value("--threads")) <= 12
    assert value("--threads-batch") == value("--threads")
    mode = model_path.read_text()
    if mode == "thinking":
        assert value("--n-gpu-layers") == "40" and value("--n-cpu-moe") == "30"
    if mode == "exit":
        sys.exit("mock model failed to load")
    if mode == "loading":
        sleep(30)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assert self.path == "/health"
            self.respond({"status": "ok"})

        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer " + os.environ["LLAMA_API_KEY"]
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            thinking = mode in ("thinking", "unfinished_thinking")
            template = "rendered <think>" + ("" if thinking else "</think>")
            if self.path == "/apply-template":
                assert data["messages"][-1]["role"] == "user"
                assert data["add_generation_prompt"] is True
                assert data["chat_template_kwargs"] == {"enable_thinking": thinking}
                self.respond({"prompt": template})
            elif self.path == "/tokenize":
                rendered = template if thinking else "rendered "
                assert data == {"content": rendered, "add_special": True, "parse_special": True}
                self.respond({"tokens": [100, 200, 300]})
            else:
                assert self.path == "/completion"
                assert data["prompt"] == [100, 200, 300]
                assert data["stream"] is False and data["return_tokens"] is True
                if mode == "grammar":
                    assert data["grammar"] == "root ::= [AB]"
                else:
                    assert "grammar" not in data
                if mode == "slow":
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    with suppress(OSError):
                        for _ in range(100):
                            self.wfile.write(b" ")
                            self.wfile.flush()
                            sleep(0.05)
                    return
                if mode == "thinking":
                    assert data["seed"] == 7 and data["temperature"] == 0.4
                elif mode.startswith("budget"):
                    assert data["n_predict"] == 3
                else:
                    assert data["seed"] == 0 and data["temperature"] == 0.0
                text = ' \n{"action":"submit"}\n '
                if thinking:
                    assert data["preserved_tokens"] == ["</think>"]
                    text = "Drafting action</think>" + text if mode == "thinking" else "Drafting action"
                result = {
                    "content": text, "tokens": [91, 83, 4, 999],
                    "tokens_predicted": 4, "tokens_evaluated": 3,
                }
                if mode == "missing_ids":
                    result["tokens"] = []
                elif mode == "budget_reported":
                    result["tokens"].pop()
                elif mode == "budget_raw":
                    result["tokens_predicted"] = 3
                self.respond(result)

    with HTTPServer((value("--host"), int(value("--port"))), Handler) as server:
        print(f"start: listening on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
''')


@unittest.skipUnless(hasattr(os, "sched_getaffinity"), "requires Linux CPU affinity")
class GGUFBackendTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        self.server = path / "llama-server"
        self.server.write_text(f"#!{sys.executable}\n" + _MOCK_SERVER)
        self.server.chmod(0o700)
        self.blob = path / "snapshot-blob"
        self.model = path / "model-00001-of-00002.gguf"
        self.model.symlink_to(self.blob)

    def backend(self, mode, **kwargs):
        self.blob.write_text(mode)
        return GGUFBackend(self.server, self.model, **kwargs)

    def generate(self, backend, *, temperature=0.0, seed=0, grammar=None):
        return backend.generate(
            [{"role": "user", "content": "Submit."}], max_new_tokens=4,
            temperature=temperature, seed=seed, grammar=grammar,
        )

    def test_template_and_raw_sample_ids_from_owned_process(self):
        ambient = {
            "LLAMA_ARG_HF_REPO": "ignored/test", "LLAMA_ARG_CONNECT": "1",
            "LLAMA_ARG_RPC": "ignored:1", "HTTP_PROXY": "http://127.0.0.1:1",
            "NO_PROXY": "",
        }
        with patch.dict(os.environ, ambient), self.backend("normal", threads=2) as backend:
            process = backend._process
            generation = self.generate(backend, seed=2**32 - 1)
            self.assertEqual(generation.text, '{"action":"submit"}')
            self.assertEqual(generation.token_ids, [91, 83, 4, 999])
            self.assertEqual(generation.prompt_ids, [100, 200, 300])
        self.assertIsNotNone(process.poll())
        with self.assertRaisesRegex(RuntimeError, "context manager"):
            self.generate(backend)

    def test_empty_thinking_block_is_stripped_only_when_disabled(self):
        with self.backend("normal") as backend:
            self.assertEqual(self.generate(backend).prompt_ids, [100, 200, 300])
        with self.backend("thinking", enable_thinking=True, gpu_layers=40, cpu_moe_layers=30) as backend:
            self.assertEqual(self.generate(backend, temperature=0.4, seed=7).prompt_ids, [100, 200, 300])

    def test_grammar_is_forwarded_and_validated(self):
        with self.backend("grammar") as backend:
            self.assertEqual(self.generate(backend, grammar="root ::= [AB]").text, '{"action":"submit"}')
            for grammar in ("", 1):
                with self.subTest(grammar=grammar), self.assertRaisesRegex(ValueError, "grammar must be a nonempty string"):
                    self.generate(backend, grammar=grammar)

    def test_harness_accepts_normalized_action_text(self):
        with self.backend("normal") as backend, patch("mopd.agent.Sandbox") as sandbox:
            workspace = sandbox.return_value.__enter__.return_value
            workspace.snapshot.return_value = {"answer.txt": "done"}, [], 0
            episode = run_episode(backend, Task("tiny", "Submit.", {}, ""), max_tokens=4)
        self.assertTrue(episode.submitted, episode.error)
        self.assertEqual(episode.candidate_files, {"answer.txt": "done"})
        self.assertEqual(episode.steps[0].raw_response, '{"action":"submit"}')

    def test_native_token_ceiling_checks_both_counts(self):
        for mode in ("budget", "budget_reported", "budget_raw"):
            with self.subTest(mode=mode), self.backend(mode) as backend:
                with self.assertRaisesRegex(RuntimeError, "max_new_tokens"):
                    backend.generate(
                        [{"role": "user", "content": "Submit."}], max_new_tokens=3,
                        temperature=0.0, seed=0,
                    )

    def test_harness_rejects_over_budget_generation_before_playback(self):
        with self.backend("budget") as backend, patch("mopd.agent.Sandbox") as sandbox:
            episode = run_episode(backend, Task("tiny", "Submit.", {}, ""), max_tokens=3)
        self.assertEqual(episode.termination, "backend_error")
        self.assertEqual(episode.steps, [])
        self.assertFalse(episode.submitted)
        sandbox.return_value.__enter__.return_value.snapshot.assert_not_called()

    def test_thinking_variant_removes_reasoning_but_keeps_its_tokens(self):
        with self.backend("thinking", enable_thinking=True, gpu_layers=40, cpu_moe_layers=30) as backend:
            generation = self.generate(backend, temperature=0.4, seed=7)
        self.assertEqual(generation.text, '{"action":"submit"}')
        self.assertEqual(generation.token_ids, [91, 83, 4, 999])

        with self.backend("unfinished_thinking", enable_thinking=True) as backend:
            generation = self.generate(backend)
        self.assertEqual(generation.text, "")
        self.assertEqual(generation.token_ids, [91, 83, 4, 999])

    def test_code_prefix_tokenizes_separately_when_the_assistant_newlines_merge(self):
        backend = self.backend("normal", code_prefix=True)
        backend._address = (1, "fake request")
        prefix = "\n```python\n"
        responses = [
            {"prompt": "rendered <think></think>\n\n"},
            {"tokens": [100, 200]}, {"tokens": [100, 999, 300]}, {"tokens": [301, 400]},
            {"content": prefix},
            {"content": "pass\n```", "tokens": [1, 2], "tokens_predicted": 2, "tokens_evaluated": 4},
        ]
        with patch("mopd.gguf._request", side_effect=responses) as request:
            generation = self.generate(backend)
        _, original, combined, separate, decoded, completion = (call.args for call in request.call_args_list)
        self.assertEqual(original[3], {"content": "rendered \n\n", "add_special": True, "parse_special": True})
        self.assertEqual(combined[3], {**original[3], "content": original[3]["content"] + prefix})
        self.assertEqual(separate[1], "/tokenize")
        self.assertEqual(separate[3], {"content": prefix, "add_special": False, "parse_special": True})
        self.assertEqual(decoded[3], {"tokens": [301, 400]})
        self.assertEqual(completion[3]["prompt"], [100, 200, 301, 400])
        self.assertEqual(completion[3]["n_predict"], 2)
        self.assertEqual(generation.prompt_ids, [100, 200])
        self.assertEqual(generation.token_ids, [301, 400, 1, 2])
        self.assertEqual(generation.text, prefix + "pass\n```")

    def test_code_prefix_rejects_unverifiable_boundaries_and_too_short_budgets(self):
        backend = self.backend("normal", code_prefix=True)
        backend._address = (1, "fake request")
        template = {"prompt": "rendered <think></think>"}
        prompt = {"tokens": [100, 200]}
        combined = {"tokens": [100, 200, 300, 400]}
        cases = (
            (4, [{"prompt": "rendered <think>\n"}], "outside thinking"),
            (4, [template, prompt, prompt, {"tokens": []}], "at least one token"),
            (4, [template, prompt, prompt, {"tokens": [5]}, {"content": "```python\n"}], "exact Python fence"),
            (2, [template, prompt, combined], "max_new_tokens must exceed the 2 code_prefix tokens"),
            (4, [template, prompt, combined, {"content": "```python\n"}], "exact Python fence"),
        )
        for budget, responses, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic), patch("mopd.gguf._request", side_effect=responses) as request:
                with self.assertRaisesRegex(ValueError, diagnostic):
                    backend.generate([{"role": "user", "content": "Submit."}], max_new_tokens=budget,
                                     temperature=0.0, seed=0)
                self.assertEqual(request.call_count, len(responses))
                self.assertNotIn("/completion", [call.args[1] for call in request.call_args_list])

    def test_code_prefix_checks_context_with_the_original_prompt_and_full_completion_budget(self):
        backend = self.backend("normal", code_prefix=True, ctx_size=5)
        backend._address = (1, "fake request")
        responses = [
            {"prompt": "rendered <think></think>\n\n"}, {"tokens": [100, 200]},
            {"tokens": [100, 999]}, {"tokens": [301, 400]},
        ]
        with (patch("mopd.gguf._request", side_effect=responses) as request,
              self.assertRaisesRegex(ValueError, "context size")):
            self.generate(backend)
        self.assertEqual(request.call_count, len(responses))

    def test_code_prefix_checks_server_counts_against_the_reduced_budget_and_full_prompt(self):
        backend = self.backend("normal", code_prefix=True)
        backend._address = (1, "fake request")
        responses = [
            {"prompt": "rendered <think></think>"}, {"tokens": [100, 200]},
            {"tokens": [100, 200, 300, 400]}, {"content": "\n```python\n"},
        ]
        cases = (
            ([1, 2], 3, 4, "max_new_tokens"),
            ([1, 2, 3], 2, 4, "max_new_tokens"),
            ([1, 2], 2, 2, "token counts"),
        )
        for tokens, predicted, evaluated, diagnostic in cases:
            with self.subTest(tokens=tokens, predicted=predicted, evaluated=evaluated):
                result = {"tokens": tokens, "tokens_predicted": predicted, "tokens_evaluated": evaluated}
                with (patch("mopd.gguf._request", side_effect=[*responses, result]),
                      self.assertRaisesRegex(RuntimeError, diagnostic)):
                    self.generate(backend)

    def test_code_prefix_rejects_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "code_prefix must be a boolean"):
            self.backend("normal", code_prefix="```python\n")
        with self.assertRaisesRegex(ValueError, "code_prefix requires enable_thinking=False"):
            self.backend("normal", code_prefix=True, enable_thinking=True)

    def test_missing_raw_token_ids_fail_before_use(self):
        with self.backend("missing_ids") as backend:
            with self.assertRaisesRegex(RuntimeError, "token counts"):
                self.generate(backend)

    def test_startup_exit_includes_model_loader_error(self):
        with self.assertRaisesRegex(RuntimeError, "mock model failed to load"):
            with self.backend("exit"):
                self.fail("server unexpectedly started")

    def test_startup_timeout_reaps_loading_process(self):
        spawned = []
        popen = subprocess.Popen

        def record_process(*args, **kwargs):
            process = popen(*args, **kwargs)
            spawned.append(process)
            return process

        with patch("mopd.gguf.subprocess.Popen", side_effect=record_process):
            backend = self.backend("loading", startup_timeout=0.2)
            with self.assertRaisesRegex(TimeoutError, "startup deadline"):
                with backend:
                    self.fail("server unexpectedly started")
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].returncode)

    def test_request_timeout_cuts_off_a_trickling_response(self):
        with self.backend("slow", request_timeout=0.35) as backend:
            process = backend._process
            started = monotonic()
            with self.assertRaisesRegex(TimeoutError, "during /completion"):
                self.generate(backend)
            self.assertLess(monotonic() - started, 1.5)
            self.assertIsNotNone(process.returncode)

    def test_generation_uses_earlier_transport_deadline_and_allows_reentry(self):
        for request_timeout, playback_timeout in ((0.35, 5), (5, 0.35)):
            with self.subTest(request_timeout=request_timeout, playback_timeout=playback_timeout):
                backend = self.backend("slow", request_timeout=request_timeout)
                with backend:
                    process = backend._process
                    started = monotonic()
                    with self.assertRaisesRegex(TimeoutError, "during /completion"):
                        backend.generate_until(
                            [{"role": "user", "content": "Submit."}], max_new_tokens=4,
                            temperature=0.0, seed=0, deadline=started + playback_timeout,
                        )
                    self.assertLess(monotonic() - started, 1.5)
                    self.assertIsNotNone(process.returncode)
                    with self.assertRaisesRegex(RuntimeError, "context manager"):
                        self.generate(backend)
                self.blob.write_text("normal")
                with backend:
                    self.assertEqual(self.generate(backend).text, '{"action":"submit"}')

    def test_expired_deadline_keeps_idle_server_available(self):
        with self.backend("normal") as backend:
            process = backend._process
            with patch("mopd.gguf.HTTPConnection") as connection:
                with self.assertRaisesRegex(TimeoutError, "before /apply-template"):
                    backend.generate_until(
                        [{"role": "user", "content": "Submit."}], max_new_tokens=4,
                        temperature=0.0, seed=0, deadline=monotonic() - 1,
                    )
                connection.assert_not_called()
            self.assertIsNone(process.poll())
            self.assertEqual(self.generate(backend).text, '{"action":"submit"}')

    def test_late_timeout_cannot_close_reentered_server(self):
        backend = self.backend("normal")
        started = Event()
        expired = Event()

        def request(address, path, deadline, body=None):
            if address is old_address and path == "/apply-template":
                started.set()
                self.assertTrue(expired.wait(2))
                raise _TransportTimeout("old transport expired")
            return _request(address, path, deadline, body)

        with ThreadPoolExecutor(max_workers=1) as executor:
            with backend, patch("mopd.gguf._request", side_effect=request):
                old_address = backend._address
                pending = executor.submit(self.generate, backend)
                self.assertTrue(started.wait(2))
            with backend:
                expired.set()
                with self.assertRaisesRegex(TimeoutError, "old transport expired"):
                    pending.result(timeout=2)
                self.assertEqual(self.generate(backend).text, '{"action":"submit"}')

    def test_rejects_invalid_artifacts_and_cpu_counts(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 12"):
            self.backend("normal", threads=13)
        self.blob.unlink()
        with self.assertRaisesRegex(ValueError, "local GGUF"):
            with GGUFBackend(self.server, self.model):
                self.fail("server unexpectedly started")


if __name__ == "__main__":
    unittest.main()
