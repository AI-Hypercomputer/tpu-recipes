"""Tests for scripts/check_openai_endpoint.py against a local fake server."""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import os
import re
import threading
import unittest

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)


def _load_script():
  path = os.path.join(_ENV_ROOT, "scripts", "check_openai_endpoint.py")
  spec = importlib.util.spec_from_file_location("check_openai_endpoint", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


check = _load_script()


def _true_answer(prompt: str) -> str:
  line = re.search(r"What value is recorded on Line (\d+)\?", prompt).group(1)
  return re.search(
      rf"^Line {line}: .* records value (\d+)\.$", prompt, re.M
  ).group(1)


class _FakeServer(http.server.ThreadingHTTPServer):
  # "correct", "bang" (replies "!!!!"), "wrong" or "error" (HTTP 500).
  mode = "correct"
  requests = 0
  last_auth: str | None = None


class _Handler(http.server.BaseHTTPRequestHandler):

  def log_message(self, *args):  # pylint: disable=arguments-differ
    pass

  def do_POST(self):  # pylint: disable=invalid-name
    server = self.server
    server.requests += 1
    server.last_auth = self.headers.get("Authorization")
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    prompt = body["messages"][0]["content"]
    if server.mode == "error":
      self.send_response(500)
      self.end_headers()
      self.wfile.write(b'{"error": "EngineCore encountered an issue"}')
      return
    content = {
        "correct": _true_answer(prompt),
        "bang": "!!!!!!!!",
        "wrong": str(int(_true_answer(prompt)) + 1),
    }[server.mode]
    reply = {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": len(prompt) // 4},
    }
    data = json.dumps(reply).encode()
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)


class CheckOpenAIEndpointTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.server = _FakeServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=self.server.serve_forever, daemon=True)
    thread.start()
    self.addCleanup(self.server.server_close)
    self.addCleanup(self.server.shutdown)
    self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

  def _run(self, mode: str) -> tuple[int, str]:
    self.server.mode = mode
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      code = check.main([
          "--base_url",
          self.base_url,
          "--lengths",
          "500,2000",
          "--concurrency",
          "4",
          "--timeout",
          "30",
      ])
    return code, out.getvalue()

  def test_build_prompt_answer_matches_haystack(self):
    for seed in range(1, 30):
      prompt, expected = check.build_prompt(3000, seed)
      self.assertEqual(_true_answer(prompt), expected)

  def test_build_prompt_scales_with_target(self):
    short, _ = check.build_prompt(1000, 1)
    long, _ = check.build_prompt(64000, 1)
    self.assertGreater(long.count("\n"), 50 * short.count("\n"))

  def test_passes_when_all_answers_correct(self):
    code, out = self._run("correct")
    self.assertEqual(code, 0, out)
    self.assertIn("SUMMARY: 6/6 correct, 0 failed", out)
    self.assertEqual(self.server.requests, 6)

  def test_fails_on_bang_replies(self):
    code, out = self._run("bang")
    self.assertEqual(code, 1)
    self.assertIn("token-0/NaN symptom", out)

  def test_fails_on_wrong_answers(self):
    code, out = self._run("wrong")
    self.assertEqual(code, 1)
    self.assertIn("wrong answer", out)

  def test_fails_on_http_errors(self):
    code, out = self._run("error")
    self.assertEqual(code, 1)
    self.assertIn("HTTP Error 500", out)

  def test_uses_openai_api_key_env_by_default(self):
    prev = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "secret-token"
    try:
      code, _ = self._run("correct")
    finally:
      if prev is None:
        os.environ.pop("OPENAI_API_KEY", None)
      else:
        os.environ["OPENAI_API_KEY"] = prev
    self.assertEqual(code, 0)
    self.assertEqual(self.server.last_auth, "Bearer secret-token")


if __name__ == "__main__":
  unittest.main()
