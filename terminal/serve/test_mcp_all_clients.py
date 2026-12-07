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
        uses = [b for b in data["content"] if b.get("type") == "mcp_tool_use"]
        results = [b for b in data["content"] if b.get("type") == "mcp_tool_result"]
        self.assertEqual(len(uses), 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(uses[0]["name"], "fake__echo")
        self.assertEqual(uses[0]["server_name"], "fake")
        self.assertEqual(uses[0]["input"], {"text": "from-anthropic"})
        self.assertEqual(results[0]["tool_use_id"], uses[0]["id"])
        self.assertFalse(results[0]["is_error"])
        self.assertIn("from-anthropic", results[0]["content"][0]["text"])
        joined = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        self.assertEqual(joined, "Let me check.Done anthropic.")
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn("from-anthropic", self.engine.prompt_text(1))

    def test_anthropic_messages_stream_emits_mcp_tool_blocks_and_replays_cleanly(self):
        self.start(
            call_script("fake__echo", text="stream-query"),
            "</think>\n\nAnswered after search.",
            "</think>\n\nTurn two reply.",
        )
        code, text = self.post(
            "/v1/messages",
            {"model": "m", "max_tokens": 512, "messages": [{"role": "user", "content": "search"}], "stream": True},
        )
        self.assertEqual(code, 200, text)
        events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
        starts = [e for e in events if e.get("type") == "content_block_start"]
        stops = [e for e in events if e.get("type") == "content_block_stop"]
        self.assertEqual([e["index"] for e in starts], list(range(len(starts))))
        self.assertEqual([e["index"] for e in stops], list(range(len(starts))))
        types = [e["content_block"]["type"] for e in starts]
        self.assertIn("mcp_tool_use", types)
        self.assertIn("mcp_tool_result", types)
        use_i, res_i = types.index("mcp_tool_use"), types.index("mcp_tool_result")
        self.assertLess(use_i, res_i)
        use_block = starts[use_i]["content_block"]
        res_block = starts[res_i]["content_block"]
        self.assertEqual(use_block["name"], "fake__echo")
        self.assertEqual(use_block["server_name"], "fake")
        self.assertEqual(use_block["input"], {"text": "stream-query"})
        self.assertEqual(res_block["tool_use_id"], use_block["id"])
        self.assertFalse(res_block["is_error"])
        self.assertIn("stream-query", res_block["content"][0]["text"])
        delta_events = [e for e in events if e.get("type") == "message_delta"]
        self.assertEqual(delta_events[-1]["delta"]["stop_reason"], "end_turn")

        # Turn 2: replaying assistant content containing mcp_tool_use + mcp_tool_result succeeds cleanly.
        code2, text2 = self.post(
            "/v1/messages",
            {
                "model": "m",
                "max_tokens": 512,
                "messages": [
                    {"role": "user", "content": "search"},
                    {"role": "assistant", "content": [use_block, res_block, {"type": "text", "text": "Answered after search."}]},
                    {"role": "user", "content": "follow up"},
                ],
                "stream": False,
            },
        )
        self.assertEqual(code2, 200, text2)
        self.assertEqual(json.loads(text2)["stop_reason"], "end_turn")

    def test_anthropic_messages_mcp_tool_error(self):
        self.start(call_script("fake__fail"), "</think>\n\nHandled failure.")
        code, text = self.post(
            "/v1/messages",
            {"model": "m", "max_tokens": 512, "messages": [{"role": "user", "content": "fail"}], "stream": False},
        )
        self.assertEqual(code, 200, text)
        data = json.loads(text)
        results = [b for b in data["content"] if b.get("type") == "mcp_tool_result"]
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["is_error"])
        self.assertIn("it failed on purpose", results[0]["content"][0]["text"])
        self.assertEqual(data["stop_reason"], "end_turn")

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
        self.start(
            call_script("fake__echo", text="from-responses"),
            "</think>\n\nDone responses.",
            "</think>\n\nTurn two responses.",
        )
        code, text = self.post(
            "/v1/responses",
            {"model": "m", "input": "hi", "stream": False},
        )
        self.assertEqual(code, 200, text)
        data = json.loads(text)
        self.assertEqual(data["status"], "completed")
        mcp_items = [item for item in data.get("output", []) if item.get("type") == "mcp_call"]
        self.assertEqual(len(mcp_items), 1)
        self.assertEqual(mcp_items[0]["status"], "completed")
        self.assertEqual(mcp_items[0]["server_label"], "fake")
        self.assertEqual(mcp_items[0]["name"], "echo")
        self.assertEqual(json.loads(mcp_items[0]["arguments"]), {"text": "from-responses"})
        self.assertIn("from-responses", mcp_items[0]["output"])
        self.assertIsNone(mcp_items[0]["error"])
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

        # Turn 2: replaying the mcp_call output item in input succeeds and preserves tool call + result in prompt.
        code2, text2 = self.post(
            "/v1/responses",
            {
                "model": "m",
                "input": [
                    {"type": "message", "role": "user", "content": "hi"},
                    mcp_items[0],
                    {"type": "message", "role": "assistant", "content": "Done responses."},
                    {"type": "message", "role": "user", "content": "next"},
                ],
                "stream": False,
            },
        )
        self.assertEqual(code2, 200, text2)
        self.assertEqual(json.loads(text2)["status"], "completed")
        self.assertIn("fake__echo", self.engine.prompt_text(2))
        self.assertIn("from-responses", self.engine.prompt_text(2))

    def test_openai_responses_stream_emits_mcp_call_and_error(self):
        self.start(call_script("fake__fail"), "</think>\n\nResponses handled failure.")
        code, text = self.post(
            "/v1/responses",
            {"model": "m", "input": "trigger failure", "stream": True},
        )
        self.assertEqual(code, 200, text)
        events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
        added = [e for e in events if e.get("type") == "response.output_item.added" and e["item"].get("type") == "mcp_call"]
        done = [e for e in events if e.get("type") == "response.output_item.done" and e["item"].get("type") == "mcp_call"]
        self.assertEqual(len(added), 1)
        self.assertEqual(len(done), 1)
        self.assertEqual(added[0]["item"]["status"], "in_progress")
        self.assertEqual(added[0]["item"]["server_label"], "fake")
        self.assertEqual(added[0]["item"]["name"], "fail")
        self.assertEqual(done[0]["item"]["status"], "failed")
        self.assertIsNone(done[0]["item"]["output"])
        self.assertIn("it failed on purpose", done[0]["item"]["error"])
        self.assertEqual(done[0]["item"]["id"], added[0]["item"]["id"])
        completed = [e for e in events if e.get("type") == "response.completed"]
        self.assertEqual(len(completed), 1)
        self.assertTrue(any(it.get("type") == "mcp_call" for it in completed[0]["response"]["output"]))


if __name__ == "__main__":
    unittest.main()
