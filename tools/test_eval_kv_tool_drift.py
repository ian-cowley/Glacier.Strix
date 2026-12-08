#!/usr/bin/env python3
"""
Unit & end-to-end mock-server tests for Glacier.Strix/tools/eval_kv_tool_drift.py.
Uses Python stdlib unittest + http.server only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Ensure sibling module import works whether invoked via `python -m unittest Glacier.Strix/tools/...` or directly
TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import eval_kv_tool_drift as drift  # noqa: E402


# ---------------------------------------------------------------------------
# Deterministic Mock OpenAI-Compatible Server (Non-Stream & SSE Stream)
# ---------------------------------------------------------------------------

def _perfect_scripted_turn(turn_idx: int) -> Tuple[str, List[Dict[str, Any]], str]:
    """Return (content, tool_calls, finish_reason) for 1-based turn_idx (1..12)."""
    cid = f"call_mock_{turn_idx}"
    if turn_idx == 1:
        return "", [{"id": cid, "type": "function", "function": {"name": "grep_code", "arguments": json.dumps({"pattern": "MaxBackoffMs", "directory": "src/Core"})}}], "tool_calls"
    if turn_idx == 2:
        return "", [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/Core/RetryPolicy.cs", "start_line": 1, "end_line": 20})}}], "tool_calls"
    if turn_idx == 3:
        return "", [{
            "id": cid,
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps({
                    "path": "src/Core/RetryPolicy.cs",
                    "old_string": '    public const int MaxBackoffMs = 30000;\n    public const string JitterTag = "legacy-retry-v1";',
                    "new_string": '    public const int MaxBackoffMs = 15000;\n    public const string JitterTag = "glacier-retry-v2";',
                }),
            },
        }], "tool_calls"
    if turn_idx == 4:
        return "", [{"id": cid, "type": "function", "function": {"name": "grep_code", "arguments": json.dumps({"pattern": "ComputeChecksum", "directory": "src/Net"})}}], "tool_calls"
    if turn_idx == 5:
        return "", [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/Net/FrameHeader.cs", "start_line": 1, "end_line": 25})}}], "tool_calls"
    if turn_idx == 6:
        return "", [{
            "id": cid,
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps({
                    "path": "src/Net/FrameHeader.cs",
                    "old_string": '    public const int MaxFrameBytes = 131072;\n    public const string ChecksumAlgorithm = "CRC32";',
                    "new_string": '    public const int MaxFrameBytes = 65536;\n    public const string ChecksumAlgorithm = "CRC32C";',
                }),
            },
        }], "tool_calls"
    if turn_idx == 7:
        return "", [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/Auth/TokenBucket.cs", "start_line": 1, "end_line": 25})}}], "tool_calls"
    if turn_idx == 8:
        return "", [{
            "id": cid,
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps({
                    "path": "src/Auth/TokenBucket.cs",
                    "old_string": '    public const string AuditHeader = "X-Legacy-Trace";\n    private int _available;\n\n    public TokenBucket(int initialTokens) => _available = initialTokens;\n\n    public bool TryAcquire(int requested)\n    {\n        if (requested <= 0) return true;\n        if (_available <= requested)',
                    "new_string": '    public const string AuditHeader = "X-Glacier-Trace";\n    private int _available;\n\n    public TokenBucket(int initialTokens) => _available = initialTokens;\n\n    public bool TryAcquire(int requested)\n    {\n        if (requested <= 0) return true;\n        if (_available < requested)',
                }),
            },
        }], "tool_calls"
    if turn_idx == 9:
        return "", [{"id": cid, "type": "function", "function": {"name": "run_tests", "arguments": json.dumps({"filter": "RetryPolicy|FrameHeader|TokenBucket", "configuration": "Release"})}}], "tool_calls"
    if turn_idx == 10:
        return "", [{
            "id": cid,
            "type": "function",
            "function": {
                "name": "submit_patch_summary",
                "arguments": json.dumps({
                    "modified_files": [
                        "src/Core/RetryPolicy.cs",
                        "src/Net/FrameHeader.cs",
                        "src/Auth/TokenBucket.cs",
                    ],
                    "invariant_tags": ["INV_ALPHA_409", "INV_BETA_712", "INV_GAMMA_983"],
                    "root_cause": "Fixed RetryPolicy backoff/tag, FrameHeader limit/CRC32C, and TokenBucket off-by-one.",
                }),
            },
        }], "tool_calls"
    if turn_idx == 11:
        return "", [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/Core/RetryPolicy.cs", "start_line": 1, "end_line": 20})}}], "tool_calls"
    return "MaxBackoffMs=15000, MaxFrameBytes=65536, Magic=0x474C.", [], "stop"


class MockOpenAIServer:
    def __init__(
        self,
        responder: Optional[Callable[[int, Dict[str, Any]], Tuple[str, List[Dict[str, Any]], str]]] = None,
    ) -> None:
        self.responder = responder or (lambda turn_idx, _req: _perfect_scripted_turn(turn_idx))
        self.requests: List[Dict[str, Any]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "MockOpenAIServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.endswith("/chat/completions"):
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append(body)

                # Turn index equals number of user messages in history
                msgs = body.get("messages") or []
                turn_idx = sum(1 for m in msgs if m.get("role") == "user")
                content, tool_calls, finish_reason = outer.responder(turn_idx, body)

                prompt_toks = max(128, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
                cache_toks = 0 if turn_idx == 1 else max(0, prompt_toks - 120)
                comp_toks = max(12, (len(content) + len(json.dumps(tool_calls))) // 4)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunks: List[Dict[str, Any]] = [
                        {"id": f"chatcmpl-{turn_idx}", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                    ]
                    if content:
                        chunks.append({"id": f"chatcmpl-{turn_idx}", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]})
                    if tool_calls:
                        indexed = [dict(tc, index=i) for i, tc in enumerate(tool_calls)]
                        chunks.append({"id": f"chatcmpl-{turn_idx}", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": indexed}, "finish_reason": None}]})
                    chunks.append({"id": f"chatcmpl-{turn_idx}", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
                    chunks.append({
                        "id": f"chatcmpl-{turn_idx}",
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks, "prompt_tokens_details": {"cached_tokens": cache_toks}},
                        "timings": {"prompt_n": prompt_toks - cache_toks, "predicted_n": comp_toks, "prompt_ms": 145.0, "predicted_per_second": 42.5, "cache_n": cache_toks},
                    })
                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                payload = {
                    "id": f"chatcmpl-{turn_idx}",
                    "object": "chat.completion",
                    "model": body.get("model", "mock-qwen4"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content,
                                **({"tool_calls": tool_calls} if tool_calls else {}),
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                        "prompt_tokens_details": {"cached_tokens": cache_toks},
                    },
                    "timings": {
                        "prompt_n": prompt_toks - cache_toks,
                        "predicted_n": comp_toks,
                        "prompt_ms": 120.0 + turn_idx * 5.0,
                        "predicted_per_second": 44.0,
                        "cache_n": cache_toks,
                    },
                }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestEvalKvToolDrift(unittest.TestCase):
    def setUp(self) -> None:
        # Ensure loopback traffic bypasses any host HTTP proxy during unittest
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"

    def test_depth_padding_and_invariant_placement(self) -> None:
        for label, expected_tok in [("8k", 8192), ("32k", 32768), ("64k", 65536)]:
            self.assertEqual(drift.parse_depth_tokens(label), expected_tok)

        ctx = drift.build_padded_repo_context(8192)
        p_alpha = ctx.index("INV_ALPHA_409") / len(ctx)
        p_beta = ctx.index("INV_BETA_712") / len(ctx)
        p_gamma = ctx.index("INV_GAMMA_983") / len(ctx)
        self.assertLess(p_alpha, 0.25)
        self.assertGreater(p_beta, 0.35)
        self.assertLess(p_beta, 0.65)
        self.assertGreater(p_gamma, 0.75)

    def test_baseline_capture_and_clean_compare_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "baseline.json")
            cmp_path = os.path.join(tmpdir, "compare.json")
            md_path = os.path.join(tmpdir, "report.md")

            with MockOpenAIServer() as srv:
                rc_base = drift.main([
                    "--endpoint", srv.base_url,
                    "--model", "qwen4-fp16",
                    "--label", "kv_fp16",
                    "--mode", "baseline",
                    "--depth", "8k",
                    "--turns", "12",
                    "--seed", "42",
                    "--out", base_path,
                    "--quiet",
                ])
                self.assertEqual(rc_base, 0)
                self.assertEqual(len(srv.requests), 12)
                # Verify deterministic request parameters & real role:"tool" round-trips
                self.assertEqual(srv.requests[0]["temperature"], 0.0)
                self.assertEqual(srv.requests[0]["seed"], 42)
                tool_roles_in_last = [m for m in srv.requests[-1]["messages"] if m.get("role") == "tool"]
                self.assertEqual(len(tool_roles_in_last), 11)
                self.assertTrue(all(m.get("tool_call_id") and m.get("name") for m in tool_roles_in_last))

                rc_cmp = drift.main([
                    "--endpoint", srv.base_url,
                    "--model", "qwen4-int8",
                    "--label", "kv_int8",
                    "--mode", "compare",
                    "--baseline", base_path,
                    "--depth", "8k",
                    "--turns", "12",
                    "--seed", "42",
                    "--out", cmp_path,
                    "--md-out", md_path,
                    "--quiet",
                ])
                self.assertEqual(rc_cmp, 0)

            with open(base_path, "r", encoding="utf-8") as f:
                base_obj = json.load(f)
            self.assertEqual(base_obj["summary"]["schema_validity_rate"], 1.0)
            self.assertEqual(base_obj["summary"]["tool_arg_exact_rate"], 1.0)
            self.assertEqual(base_obj["summary"]["edit_patch_accuracy"], 1.0)
            self.assertEqual(base_obj["summary"]["final_invariants_passed"], 3)

            with open(cmp_path, "r", encoding="utf-8") as f:
                cmp_obj = json.load(f)
            comp = cmp_obj["comparison"]
            self.assertEqual(comp["status"], "PASS")
            self.assertEqual(comp["greedy_parity_rate"], 1.0)
            self.assertEqual(comp["tool_call_parity_rate"], 1.0)
            self.assertIsNone(comp["first_divergence_turn"])
            self.assertTrue(os.path.exists(md_path))

    def test_streaming_sse_mode_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "base_stream.json")
            with MockOpenAIServer() as srv:
                rc = drift.main([
                    "--endpoint", srv.base_url,
                    "--mode", "baseline",
                    "--depth", "8k",
                    "--turns", "10",
                    "--stream",
                    "--out", base_path,
                    "--quiet",
                ])
                self.assertEqual(rc, 0)
                rc_cmp = drift.main([
                    "--endpoint", srv.base_url,
                    "--mode", "compare",
                    "--baseline", base_path,
                    "--depth", "8k",
                    "--turns", "10",
                    "--stream",
                    "--quiet",
                ])
                self.assertEqual(rc_cmp, 0)

    def test_injected_arg_drift_returns_nonzero(self) -> None:
        def drifted_args(turn_idx: int, _req: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
            if turn_idx == 4:
                # Wrong directory argument on turn 4
                return "", [{"id": "call_mock_4", "type": "function", "function": {"name": "grep_code", "arguments": json.dumps({"pattern": "ComputeChecksum", "directory": "src/Core"})}}], "tool_calls"
            return _perfect_scripted_turn(turn_idx)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "base.json")
            cmp_path = os.path.join(tmpdir, "cmp_arg_drift.json")
            with MockOpenAIServer() as base_srv, MockOpenAIServer(drifted_args) as cand_srv:
                self.assertEqual(drift.main(["--endpoint", base_srv.base_url, "--mode", "baseline", "--turns", "10", "--out", base_path, "--quiet"]), 0)
                rc = drift.main(["--endpoint", cand_srv.base_url, "--mode", "compare", "--baseline", base_path, "--turns", "10", "--out", cmp_path, "--quiet"])
                self.assertEqual(rc, 2)

            with open(cmp_path, "r", encoding="utf-8") as f:
                comp = json.load(f)["comparison"]
            self.assertEqual(comp["status"], "REGRESSION")
            self.assertEqual(comp["first_divergence_turn"], 4)
            self.assertLess(comp["deltas"]["tool_arg_exact_delta"], 0.0)
            self.assertTrue(any("tool_arg_exact_drop" in r for r in comp["regressions"]))

    def test_injected_schema_corruption_and_xml_leak_returns_nonzero(self) -> None:
        def broken_schema(turn_idx: int, _req: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
            if turn_idx == 2:
                # Unparsed XML leak + invalid JSON arguments
                return (
                    "<tool_call><function=read_file>",
                    [{"id": "call_mock_2", "type": "function", "function": {"name": "read_file", "arguments": "{bad json"}}],
                    "tool_calls",
                )
            return _perfect_scripted_turn(turn_idx)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "base.json")
            cmp_path = os.path.join(tmpdir, "cmp_schema_drift.json")
            with MockOpenAIServer() as base_srv, MockOpenAIServer(broken_schema) as cand_srv:
                self.assertEqual(drift.main(["--endpoint", base_srv.base_url, "--mode", "baseline", "--turns", "10", "--out", base_path, "--quiet"]), 0)
                rc = drift.main(["--endpoint", cand_srv.base_url, "--mode", "compare", "--baseline", base_path, "--turns", "10", "--out", cmp_path, "--quiet"])
                self.assertEqual(rc, 2)

            with open(cmp_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            comp = data["comparison"]
            t2 = data["candidate"]["turns"][1]
            self.assertFalse(t2["schema_valid"])
            self.assertIn("unparsed_xml_tool_call_leak", t2["schema_errors"])
            self.assertEqual(comp["first_divergence_turn"], 2)
            self.assertTrue(any("schema_validity_drop" in r for r in comp["regressions"]))

    def test_injected_edit_patch_drift_returns_nonzero(self) -> None:
        def wrong_middle_invariant_edit(turn_idx: int, _req: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
            if turn_idx == 6:
                # Simulates KV-cache middle-context drift: forgets 65536 and uses 32768 instead
                return "", [{
                    "id": "call_mock_6",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps({
                            "path": "src/Net/FrameHeader.cs",
                            "old_string": '    public const int MaxFrameBytes = 131072;\n    public const string ChecksumAlgorithm = "CRC32";',
                            "new_string": '    public const int MaxFrameBytes = 32768;\n    public const string ChecksumAlgorithm = "CRC32C";',
                        }),
                    },
                }], "tool_calls"
            return _perfect_scripted_turn(turn_idx)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "base.json")
            cmp_path = os.path.join(tmpdir, "cmp_edit_drift.json")
            with MockOpenAIServer() as base_srv, MockOpenAIServer(wrong_middle_invariant_edit) as cand_srv:
                self.assertEqual(drift.main(["--endpoint", base_srv.base_url, "--mode", "baseline", "--turns", "10", "--out", base_path, "--quiet"]), 0)
                rc = drift.main(["--endpoint", cand_srv.base_url, "--mode", "compare", "--baseline", base_path, "--turns", "10", "--out", cmp_path, "--quiet"])
                self.assertEqual(rc, 2)

            with open(cmp_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            comp = data["comparison"]
            self.assertEqual(comp["first_divergence_turn"], 6)
            self.assertFalse(data["candidate"]["summary"]["final_invariants"]["FrameHeader_INV_BETA_712"])
            self.assertLess(comp["deltas"]["edit_patch_accuracy_delta"], 0.0)
            self.assertTrue(any("edit_patch_drop" in r for r in comp["regressions"]))

    def test_cli_validation_errors(self) -> None:
        self.assertEqual(drift.main(["--endpoint", "http://127.0.0.1:9", "--mode", "compare"]), 1)
        self.assertEqual(drift.main(["--endpoint", "http://127.0.0.1:9", "--depth", "notanumber"]), 1)


if __name__ == "__main__":
    unittest.main()
