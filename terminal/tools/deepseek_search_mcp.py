#!/usr/bin/env python3
"""Minimal zero-dependency stdio MCP server wrapping DeepSeek's Search & Fetch APIs.

Endpoints:
  - POST https://api.deepseek.com/v1/tools/search -> tool `web_search`
  - POST https://api.deepseek.com/v1/tools/fetch  -> tool `web_fetch`

Configuration via environment variables:
  - DEEPSEEK_API_KEY       Direct API key (Bearer token)
  - DEEPSEEK_API_KEY_FILE  Optional path to a chmod-600 file holding the key
                           (either raw key or `DEEPSEEK_API_KEY=...` line)
  - DEEPSEEK_API_BASE      Base URL (default: https://api.deepseek.com)
  - DEEPSEEK_SEARCH_TIMEOUT Request timeout in seconds (default: 30)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

SERVER_INFO = {"name": "deepseek-search-mcp", "version": "0.1.0"}
DEFAULT_BASE = "https://api.deepseek.com"
DEFAULT_TIMEOUT = 30.0
DEFAULT_FETCH_MAX_CHARS = 16000
MAX_QUERY_CHARS = 128

TOOLS = [
    {
        "name": "web_search",
        "description": (
            "Search the live web using DeepSeek's search engine to find up-to-date information, "
            "news, documentation, or facts. Returns ranked titles, URLs, relevance scores, and "
            "high-density summaries. Supports operators like site:, -site:, and quoted phrases."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise search query (1-128 characters).",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of results to return (1-20, default 5).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                },
                "need_content": {
                    "type": "boolean",
                    "description": "Include full page body in results (default false; prefer web_fetch on selected URLs).",
                    "default": False,
                },
                "ori_question": {
                    "type": "string",
                    "description": "Optional original user question (<=128 chars) to improve search ranking.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": (
            "Fetch a web page by HTTP/HTTPS URL using DeepSeek's Fetch API and return its "
            "cleaned Markdown content."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target http:// or https:// URL to fetch.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum Markdown characters to return (500-40000, default 16000).",
                    "default": DEFAULT_FETCH_MAX_CHARS,
                    "minimum": 500,
                    "maximum": 40000,
                },
            },
            "required": ["url"],
        },
    },
]

_cancelled: set = set()
_cancelled_lock = threading.Lock()


def _load_api_key() -> str:
    direct = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if direct:
        return direct
    key_file = (os.environ.get("DEEPSEEK_API_KEY_FILE") or "").strip()
    if key_file:
        p = Path(key_file).expanduser()
        if p.is_file():
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == "DEEPSEEK_API_KEY":
                        return v.strip().strip('"').strip("'")
                else:
                    return line
    return ""


def _post_json(path: str, payload: dict) -> dict:
    api_key = _load_api_key()
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not configured (set DEEPSEEK_API_KEY or DEEPSEEK_API_KEY_FILE)."
        )
    base = (os.environ.get("DEEPSEEK_API_BASE") or DEFAULT_BASE).rstrip("/")
    try:
        timeout = float(os.environ.get("DEEPSEEK_SEARCH_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    url = f"{base}{path}"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "strata-deepseek-search-mcp/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read(4096).decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        raise RuntimeError(f"DeepSeek API HTTP {e.code} {e.reason}: {detail[:300]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"DeepSeek API network error: {e.reason}") from None
    except OSError as e:
        raise RuntimeError(f"DeepSeek API I/O error: {e}") from None


def _run_web_search(args: dict) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("query must be a non-empty string")
    if len(query) > MAX_QUERY_CHARS:
        query = query[:MAX_QUERY_CHARS].rstrip()
    try:
        count = int(args.get("count", 5))
    except (TypeError, ValueError):
        count = 5
    count = max(1, min(20, count))
    need_content = bool(args.get("need_content", False))
    payload: dict = {"query": query, "count": count, "need_content": need_content}
    ori = str(args.get("ori_question") or "").strip()
    if ori:
        payload["ori_question"] = ori[:MAX_QUERY_CHARS]

    data = _post_json("/v1/tools/search", payload)
    results = data.get("results") or []
    if not results:
        return f"No search results found for query: {query}"

    lines = [f"Search results for: {query}\n"]
    for idx, item in enumerate(results, 1):
        title = (item.get("title") or "(untitled)").strip()
        url = (item.get("url") or "").strip()
        score = item.get("rerank_score")
        score_str = f" (score: {score:.2f})" if isinstance(score, (int, float)) else ""
        lines.append(f"[{idx}] {title}{score_str}")
        if url:
            lines.append(f"URL: {url}")
        summary = (item.get("summary") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        body = summary or snippet
        if body:
            if len(body) > 1600:
                body = body[:1600].rstrip() + "..."
            lines.append(body)
        if need_content:
            content = (item.get("content") or "").strip()
            if content:
                if len(content) > 3000:
                    content = content[:3000].rstrip() + "\n...(truncated)"
                lines.append("Content:\n" + content)
        lines.append("")
    return "\n".join(lines).strip()


def _run_web_fetch(args: dict) -> str:
    url = str(args.get("url") or "").strip()
    if not url or not url.startswith(("http://", "https://")):
        raise ValueError("url must start with http:// or https://")
    try:
        max_chars = int(args.get("max_chars", DEFAULT_FETCH_MAX_CHARS))
    except (TypeError, ValueError):
        max_chars = DEFAULT_FETCH_MAX_CHARS
    max_chars = max(500, min(40000, max_chars))

    data = _post_json("/v1/tools/fetch", {"url": url})
    title = (data.get("title") or "").strip()
    content = (data.get("content") or "").strip()
    if not content:
        return f"Fetched {url}, but no readable content was returned."
    header = f"# {title}\nURL: {url}\n\n" if title else f"URL: {url}\n\n"
    if len(content) > max_chars:
        content = content[:max_chars].rstrip() + "\n\n...(content truncated)"
    return header + content


def _text_result(text: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def handle(msg: dict) -> dict | None:
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}

    if "id" not in msg:
        if method == "notifications/cancelled":
            with _cancelled_lock:
                _cancelled.add(params.get("requestId"))
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": _text_result("error: tool arguments must be a JSON object", is_error=True),
            }
        try:
            if name == "web_search":
                out = _run_web_search(args)
            elif name == "web_fetch":
                out = _run_web_fetch(args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32602, "message": f"unknown tool: {name}"},
                }
            return {"jsonrpc": "2.0", "id": rid, "result": _text_result(out, is_error=False)}
        except Exception as e:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": _text_result(f"error: {e}", is_error=True),
            }
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def main() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    out_lock = threading.Lock()

    def answer(msg: dict) -> None:
        resp = handle(msg)
        if resp is None:
            return
        rid = msg.get("id")
        with _cancelled_lock:
            if rid in _cancelled:
                _cancelled.discard(rid)
                return
        with out_lock:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            sys.stderr.write(f"[deepseek-search-mcp] invalid JSON: {e}\n")
            sys.stderr.flush()
            continue
        if msg.get("method") == "tools/call":
            threading.Thread(target=answer, args=(msg,), daemon=True).start()
        else:
            answer(msg)


if __name__ == "__main__":
    main()
