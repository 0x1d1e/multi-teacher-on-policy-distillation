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


if __name__ == "__main__":
    unittest.main()
