"""Tests for mcp_for_all_clients across OpenAI Chat, Anthropic Messages, and OpenAI Responses."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpHub  # noqa: E402
from serve.server import Service, serve  # noqa: E402
from serve.test_mcp import ByteTokenizer, ScriptedEngine, call_script, stdio  # noqa: E402


class McpAllClients(unittest.TestCase):
    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio()}, {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.hub.close()
        os.environ.pop("FAKE_MCP_LOG", None)
        if os.path.exists(self.log.name):
            os.unlink(self.log.name)

    def start(self, *scripts, all_clients=True):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts))
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.svc.mcp_for_all_clients = all_clients
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path: str, body: dict, headers: dict | None = None):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode("utf-8")

    def test_openai_chat_auto_mcp_without_strata_mcp_flag(self):
        self.start(call_script("fake__echo", text="from-openai"), "</think>\n\nDone openai.")
        code, text = self.post(
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        self.assertEqual(code, 200, text)
        chunks = [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: {")]
        # Standard OpenAI clients must NOT receive Strata's private strata_mcp SSE chunks.
        self.assertFalse(any("strata_mcp" in c for c in chunks))
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks)
        self.assertEqual(content, "Let me check.Done openai.")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.prompts), 2)

    def test_openai_chat_tool_choice_none_skips_mcp(self):
        self.start("</think>\n\nPlain reply.")
        code, text = self.post(
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tool_choice": "none", "stream": False},
        )
        self.assertEqual(code, 200, text)
        self.assertNotIn("fake__echo", self.engine.prompt_text(0))

    def test_anthropic_messages_auto_mcp_stream_and_non_stream(self):
        self.start(call_script("fake__echo", text="from-anthropic"), "</think>\n\nDone anthropic.")
        code, text = self.post(
            "/v1/messages",
            {"model": "m", "max_tokens": 512, "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        self.assertEqual(code, 200, text)
        data = json.loads(text)
        self.assertEqual(data["stop_reason"], "end_turn")
        joined = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        self.assertEqual(joined, "Let me check.Done anthropic.")
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn("from-anthropic", self.engine.prompt_text(1))

    def test_anthropic_client_own_tool_passes_through(self):
        self.start(call_script("client_bash", cmd="ls"))
        code, text = self.post(
            "/v1/messages",
            {
                "model": "m",
                "max_tokens": 512,
                "messages": [{"role": "user", "content": "list files"}],
                "tools": [{"name": "client_bash", "description": "run bash", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
                "stream": False,
            },
        )
        self.assertEqual(code, 200, text)
        data = json.loads(text)
        self.assertEqual(data["stop_reason"], "tool_use")
        uses = [b for b in data["content"] if b.get("type") == "tool_use"]
        self.assertEqual(len(uses), 1)
        self.assertEqual(uses[0]["name"], "client_bash")
        self.assertEqual(uses[0]["input"], {"cmd": "ls"})
        self.assertEqual(len(self.engine.prompts), 1)

    def test_openai_responses_auto_mcp(self):
        self.start(call_script("fake__echo", text="from-responses"), "</think>\n\nDone responses.")
        code, text = self.post(
            "/v1/responses",
            {"model": "m", "input": "hi", "stream": False},
        )
        self.assertEqual(code, 200, text)
        data = json.loads(text)
        self.assertEqual(data["status"], "completed")
        out_text = "".join(
            part.get("text", "")
            for item in data.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        )
        self.assertEqual(out_text, "Let me check.Done responses.")
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn("from-responses", self.engine.prompt_text(1))


if __name__ == "__main__":
    unittest.main()
