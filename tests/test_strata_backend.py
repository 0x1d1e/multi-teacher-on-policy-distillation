import json
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch

from mopd.strata_backend import StrataBackend, _strip_json_fence


class _FakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        self.server.last_body = body
        resp = {
            "choices": [{"message": {"role": "assistant", "content": '```json\n{"action":"submit"}\n```'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5},
        }
        raw = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


class StrataBackendTests(unittest.TestCase):
    def test_strip_json_fence(self):
        self.assertEqual(_strip_json_fence('```json\n{"a":1}\n```'), '{"a":1}')
        self.assertEqual(_strip_json_fence('{"a":1}'), '{"a":1}')

    def test_generate_until_parses_chat_completions(self):
        srv = HTTPServer(("127.0.0.1", 0), _FakeHandler)
        t = Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            backend = StrataBackend("server.py", "cfg.json", loop_passes=2)
            backend._port = srv.server_address[1]
            gen = backend.generate_until(
                [{"role": "user", "content": "hi"}],
                max_new_tokens=32,
                temperature=0.0,
                seed=37,
                deadline=None,
            )
            self.assertEqual(gen.text, '{"action":"submit"}')
            self.assertEqual(len(gen.token_ids), 5)
            self.assertEqual(len(gen.prompt_ids), 12)
            self.assertEqual(srv.last_body["loop_passes"], 2)
            self.assertEqual(srv.last_body["chat_template_kwargs"], {"enable_thinking": False})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_parse_strata_logpos_exact_binding(self):
        from mopd.strata_backend import parse_strata_logpos

        tsv = "4\t101\t-0.25\t101\t-0.25\t1\t0\t-0.25\n5\t202\t-1.50\t99\t-0.40\t0\t0\t-1.50\n"
        self.assertEqual(parse_strata_logpos(tsv, prompt_len=5, target_ids=[101, 202]), [-0.25, -1.50])
        with self.assertRaises(ValueError):
            parse_strata_logpos(tsv, prompt_len=5, target_ids=[101, 999])


if __name__ == "__main__":
    unittest.main()


def test_remote_openai_logprob_scorer(tmp_path) -> None:
    import json
    from unittest.mock import MagicMock, patch
    from mopd.strata_backend import RemoteOpenAILogprobScorer

    mj = tmp_path / "models.json"
    mj.write_text(json.dumps({
        "providers": {
            "dgx": {
                "baseUrl": "http://example.local:8010",
                "apiKey": "secret-not-logged",
                "models": [{"id": "radixark-qwen4-35b-a3b-nvfp4"}],
            }
        }
    }))
    fake_resp = MagicMock()
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.read.return_value = json.dumps({
        "choices": [{"logprobs": {"token_logprobs": [None, -1.2, -0.5, -0.25, -0.1]}}]
    }).encode()
    with patch("urllib.request.urlopen", return_value=fake_resp):
        with RemoteOpenAILogprobScorer("radixark-qwen4-35b-a3b-nvfp4", models_json=mj) as scorer:
            lps = scorer.score_action([10, 11], [12, 13])
    assert lps == [-0.5, -0.25]


def test_contamination_screener_and_gate(tmp_path) -> None:
    from mopd.contamination import ContaminationScreener
    from scripts.eval_external_gate import build_v2_test_commands

    screener = ContaminationScreener(
        holdout_ids=["swe_task_9999"],
        holdout_texts=["def unique_holdout_function_alpha(x, y): return x * y + 123456789"],
        ngram_size=6,
    )
    assert screener.match_reason("working on swe_task_9999 today") == "holdout_id:swe_task_9999"
    assert screener.match_reason("here is def unique_holdout_function_alpha(x, y): return x * y + 123456789") == "ngram_6_overlap"
    assert screener.match_reason("completely unrelated clean repair snippet") is None

    cmds = build_v2_test_commands(
        python_bin="python3",
        model_dir=tmp_path / "model",
        adapter_dir=tmp_path / "adapter",
        out_dir=tmp_path / "out",
    )
    assert len(cmds) == 2
    assert "--split" in cmds[0] and "test" in cmds[0]
    assert "--policy" in cmds[1] and "adaptive" in cmds[1]
