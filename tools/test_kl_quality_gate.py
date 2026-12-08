#!/usr/bin/env python3
"""
Offline unit & mock-server tests for Glacier.Strix/tools/kl_quality_gate.py.
Uses Python stdlib unittest + http.server + unittest.mock only.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import kl_quality_gate as klg  # noqa: E402


# ---------------------------------------------------------------------------
# Mock OpenAI-Compatible HTTP Server
# ---------------------------------------------------------------------------

class _MockServerHarness:
    def __init__(self, handler_fn: Callable[[str, Dict[str, Any]], Dict[str, Any]]):
        self.handler_fn = handler_fn
        self.requests: List[Tuple[str, Dict[str, Any]]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw)
                parent.requests.append((self.path, body))
                resp_obj = parent.handler_fn(self.path, body)
                payload = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "_MockServerHarness":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def _make_chat_response(
    content: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    logprobs_content: Optional[List[Dict[str, Any]]] = None,
    prompt_tokens: int = 256,
    completion_tokens: int = 12,
) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    choice: Dict[str, Any] = {
        "index": 0,
        "message": msg,
        "finish_reason": "tool_calls" if tool_calls else "stop",
    }
    if logprobs_content is not None:
        choice["logprobs"] = {"content": logprobs_content}
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": "qwen4-35b-a3b",
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timings": {
            "prompt_n": prompt_tokens,
            "predicted_n": completion_tokens,
            "prompt_per_second": 420.0,
            "predicted_per_second": 42.5,
        },
    }


def _identify_probe_from_request(body: Dict[str, Any]) -> str:
    if body.get("tools"):
        return "tool_call_190"
    msgs = body.get("messages") or []
    user_txt = msgs[-1].get("content", "") if msgs else ""
    if "AUDIT CHECKPOINT" in user_txt:
        return "long_sparse_7500"
    return "short_256"


def _build_mock_handler(
    *,
    with_logprobs: bool,
    regress_kl: bool = False,
    regress_tool_margin: bool = False,
    regress_tool_args: bool = False,
    regress_needle: bool = False,
) -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    def _handle(_path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        probe = _identify_probe_from_request(body)
        if probe == "short_256":
            text = "template<typename T, size_t N> struct SpscRing { alignas(64) std::atomic<size_t> head{0}; };"
            if regress_kl:
                text = "class RingBuffer { std::mutex mu; std::vector<int> buf; };"
            lps = None
            if with_logprobs:
                if not regress_kl:
                    lps = [
                        {
                            "token": "template",
                            "logprob": math.log(0.90),
                            "top_logprobs": [
                                {"token": "template", "logprob": math.log(0.90)},
                                {"token": "struct", "logprob": math.log(0.08)},
                            ],
                        },
                        {
                            "token": "<",
                            "logprob": math.log(0.95),
                            "top_logprobs": [
                                {"token": "<", "logprob": math.log(0.95)},
                                {"token": " ", "logprob": math.log(0.04)},
                            ],
                        },
                    ]
                else:
                    lps = [
                        {
                            "token": "class",
                            "logprob": math.log(0.85),
                            "top_logprobs": [
                                {"token": "class", "logprob": math.log(0.85)},
                                {"token": "template", "logprob": math.log(0.05)},
                            ],
                        },
                        {
                            "token": " ",
                            "logprob": math.log(0.80),
                            "top_logprobs": [
                                {"token": " ", "logprob": math.log(0.80)},
                                {"token": "<", "logprob": math.log(0.05)},
                            ],
                        },
                    ]
            return _make_chat_response(text, logprobs_content=lps, prompt_tokens=256)

        if probe == "tool_call_190":
            args = {"path": "src/engine/kv_cache.cpp", "start_line": 120, "end_line": 160}
            if regress_tool_args:
                args["end_line"] = 999
            tcs = [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps(args)},
                }
            ]
            lps = None
            if with_logprobs:
                if not regress_tool_margin:
                    lps = [
                        {
                            "token": "<tool_call>",
                            "logprob": math.log(0.92),
                            "top_logprobs": [
                                {"token": "<tool_call>", "logprob": math.log(0.92)},
                                {"token": "Sure", "logprob": math.log(0.05)},
                            ],
                        },
                        {
                            "token": "\n",
                            "logprob": math.log(0.98),
                            "top_logprobs": [
                                {"token": "\n", "logprob": math.log(0.98)},
                                {"token": " ", "logprob": math.log(0.01)},
                            ],
                        },
                    ]
                else:
                    lps = [
                        {
                            "token": "Sure",
                            "logprob": math.log(0.65),
                            "top_logprobs": [
                                {"token": "Sure", "logprob": math.log(0.65)},
                                {"token": "<tool_call>", "logprob": math.log(0.30)},
                            ],
                        },
                        {
                            "token": "\n",
                            "logprob": math.log(0.98),
                            "top_logprobs": [
                                {"token": "\n", "logprob": math.log(0.98)},
                                {"token": " ", "logprob": math.log(0.01)},
                            ],
                        },
                    ]
            return _make_chat_response("", tool_calls=tcs, logprobs_content=lps, prompt_tokens=190)

        # long_sparse_7500
        if not regress_needle:
            text = (
                "EARLY: ALPHA-7419-KRONOS\n"
                "MIDDLE: BRAVO-3852-VEGA\n"
                "LATE: CHARLIE-9164-ORION"
            )
        else:
            text = (
                "EARLY: ALPHA-7419-KRONOS\n"
                "MIDDLE: UNKNOWN-0000\n"
                "LATE: CHARLIE-9164-ORION"
            )
        lps = None
        if with_logprobs:
            lps = [
                {
                    "token": "EARLY",
                    "logprob": math.log(0.96),
                    "top_logprobs": [
                        {"token": "EARLY", "logprob": math.log(0.96)},
                        {"token": "Early", "logprob": math.log(0.03)},
                    ],
                }
            ]
        return _make_chat_response(text, logprobs_content=lps, prompt_tokens=7620)

    return _handle


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------

class TestProbeSuite(unittest.TestCase):
    def test_all_probes_built_and_long_context_exceeds_7500_tokens(self) -> None:
        suite = klg.build_probe_suite(klg.ALL_PROBE_NAMES, long_target_tokens=7600)
        self.assertEqual([p.name for p in suite], ["short_256", "tool_call_190", "long_sparse_7500"])

        short_p, tool_p, long_p = suite
        self.assertGreater(klg.estimate_tokens(short_p.raw_prompt), 120)
        self.assertTrue(tool_p.expect_tool_call)
        self.assertEqual(len(tool_p.tools), 2)
        self.assertIn("<tool_call>", tool_p.raw_prompt)

        est_long = klg.estimate_tokens(long_p.raw_prompt)
        self.assertGreaterEqual(est_long, 7500)
        for _label, code in long_p.needles:
            self.assertIn(code, long_p.raw_prompt)


class TestKLMathAndMargins(unittest.TestCase):
    def test_identical_distributions_zero_kl(self) -> None:
        dist = {"a": math.log(0.7), "b": math.log(0.2), "c": math.log(0.05)}
        kl, jsd = klg.compute_step_kl(dist, dist)
        self.assertAlmostEqual(kl, 0.0, places=9)
        self.assertAlmostEqual(jsd, 0.0, places=9)

    def test_analytical_bernoulli_kl(self) -> None:
        p = {"x": math.log(0.8), "y": math.log(0.2)}
        q = {"x": math.log(0.5), "y": math.log(0.5)}
        expected_kl = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
        kl, jsd = klg.compute_step_kl(p, q)
        self.assertAlmostEqual(kl, expected_kl, places=6)
        self.assertGreater(jsd, 0.0)
        self.assertLessEqual(jsd, kl)

    def test_disjoint_topk_is_finite_and_positive(self) -> None:
        p = {"a": math.log(0.6), "b": math.log(0.3)}
        q = {"c": math.log(0.7), "d": math.log(0.2)}
        kl, jsd = klg.compute_step_kl(p, q)
        self.assertTrue(math.isfinite(kl))
        self.assertGreater(kl, 0.5)
        self.assertGreater(jsd, 0.1)

    def test_sequence_kl_tracks_first_divergence(self) -> None:
        ref = [
            {"token": "A", "logprob": math.log(0.9), "top_logprobs": {"A": math.log(0.9), "B": math.log(0.1)}},
            {"token": "B", "logprob": math.log(0.8), "top_logprobs": {"B": math.log(0.8), "C": math.log(0.2)}},
            {"token": "C", "logprob": math.log(0.9), "top_logprobs": {"C": math.log(0.9), "D": math.log(0.1)}},
        ]
        cand = [
            {"token": "A", "logprob": math.log(0.9), "top_logprobs": {"A": math.log(0.9), "B": math.log(0.1)}},
            {"token": "C", "logprob": math.log(0.7), "top_logprobs": {"C": math.log(0.7), "B": math.log(0.3)}},
            {"token": "C", "logprob": math.log(0.9), "top_logprobs": {"C": math.log(0.9), "D": math.log(0.1)}},
        ]
        res = klg.compute_sequence_kl(ref, cand)
        self.assertEqual(res["aligned_steps"], 3)
        self.assertEqual(res["top1_matches"], 2)
        self.assertAlmostEqual(res["top1_agreement"], 2.0 / 3.0, places=6)
        self.assertEqual(res["first_divergence_step"], 1)
        self.assertGreater(res["mean_kl"], 0.1)
        self.assertGreater(res["mean_kl_prefix"], 0.1)

    def test_tool_call_boundary_margin_positive_and_negative(self) -> None:
        pos_steps = [
            {
                "token": "<tool_call>",
                "logprob": math.log(0.90),
                "top_logprobs": {"<tool_call>": math.log(0.90), "Sure": math.log(0.05)},
            }
        ]
        pos = klg.compute_tool_call_boundary_margin(pos_steps)
        self.assertTrue(pos["available"])
        self.assertEqual(pos["boundary_step"], 0)
        self.assertAlmostEqual(pos["margin"], math.log(0.90) - math.log(0.05), places=6)

        neg_steps = [
            {
                "token": "Sure",
                "logprob": math.log(0.70),
                "top_logprobs": {"Sure": math.log(0.70), "<tool_call>": math.log(0.20)},
            }
        ]
        neg = klg.compute_tool_call_boundary_margin(neg_steps)
        self.assertLess(neg["margin"], 0.0)


class TestParsers(unittest.TestCase):
    def test_qwen4_xml_and_json_tool_call_parsing(self) -> None:
        xml_out = (
            "<tool_call>\n<function=read_file>\n"
            "<parameter=path>\nsrc/engine/kv_cache.cpp\n</parameter>\n"
            "<parameter=start_line>\n120\n</parameter>\n"
            "<parameter=end_line>\n160\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls = klg.parse_qwen4_tool_calls_from_text(xml_out)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "read_file")
        self.assertEqual(calls[0]["arguments"], {"path": "src/engine/kv_cache.cpp", "start_line": 120, "end_line": 160})

        json_out = '<tool_call>{"name":"grep_code","arguments":{"pattern":"qsa","directory":"src"}}</tool_call>'
        jcalls = klg.parse_qwen4_tool_calls_from_text(json_out)
        self.assertEqual(len(jcalls), 1)
        self.assertEqual(jcalls[0]["name"], "grep_code")
        self.assertEqual(jcalls[0]["arguments"]["pattern"], "qsa")

    def test_parse_strix_bench_stdout(self) -> None:
        raw = (
            "[vk] RADV Radeon 890M initialized\n"
            "[strix-bench] Loaded Qwen4-35B-A3B\n"
            "EARLY: ALPHA-7419-KRONOS\n"
            "MIDDLE: BRAVO-3852-VEGA\n"
            "LATE: CHARLIE-9164-ORION\n\n"
            "[stats] prompt=7612 (412.5 tok/s) | gen=28 (44.80 tok/s) | acc=78.5% mean_len=3.14 | lookup=0(0/0) mtp=8(20/24) | draft=1.20ms verify=12.30ms commit=0.40ms\n"
        )
        text, stats = klg.parse_strix_bench_stdout(raw)
        self.assertIn("ALPHA-7419-KRONOS", text)
        self.assertNotIn("[vk]", text)
        self.assertNotIn("[stats]", text)
        self.assertEqual(stats["prompt_tokens"], 7612)
        self.assertEqual(stats["completion_tokens"], 28)
        self.assertAlmostEqual(stats["prefill_tok_per_sec"], 412.5, places=1)
        self.assertAlmostEqual(stats["decode_tok_per_sec"], 44.8, places=1)


class TestEndToEndHTTPAndStrixBench(unittest.TestCase):
    def test_http_logprobs_record_and_compare_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = os.path.join(tmp, "baseline.json")
            report_path = os.path.join(tmp, "report.json")

            # 1. Record reference baseline with logprobs
            with _MockServerHarness(_build_mock_handler(with_logprobs=True)) as srv:
                rc = klg.main([
                    "--mode", "record",
                    "--url", srv.url,
                    "--label", "fp16-ref",
                    "--output", baseline_path,
                ])
                self.assertEqual(rc, 0)
                self.assertEqual(len(srv.requests), 3)

            # 2. Compare identical candidate -> PASS (exit 0)
            with _MockServerHarness(_build_mock_handler(with_logprobs=True)) as srv:
                rc = klg.main([
                    "--mode", "compare",
                    "--url", srv.url,
                    "--baseline", baseline_path,
                    "--label", "int8-cand",
                    "--output", report_path,
                ])
                self.assertEqual(rc, 0)
            with open(report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["logprobs_mode"])
            for pr in rep["probes"]:
                self.assertAlmostEqual(pr["kl"]["mean_kl"], 0.0, places=9)
                self.assertAlmostEqual(pr["kl"]["top1_agreement"], 1.0, places=9)

            # 3. Compare regressed candidate (KL + tool margin + needle) -> FAIL (exit 2)
            with _MockServerHarness(
                _build_mock_handler(
                    with_logprobs=True,
                    regress_kl=True,
                    regress_tool_margin=True,
                    regress_needle=True,
                )
            ) as srv:
                rc = klg.main([
                    "--mode", "compare",
                    "--url", srv.url,
                    "--baseline", baseline_path,
                    "--label", "regressed-cand",
                    "--output", report_path,
                ])
                self.assertEqual(rc, 2)
            with open(report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertFalse(rep["passed"])
            by_name = {p["probe"]: p for p in rep["probes"]}
            self.assertFalse(by_name["short_256"]["passed"])
            self.assertFalse(by_name["tool_call_190"]["passed"])
            self.assertFalse(by_name["long_sparse_7500"]["passed"])

    def test_http_no_logprobs_fallback_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = os.path.join(tmp, "baseline_nolp.json")
            report_path = os.path.join(tmp, "report_nolp.json")

            # Simulate current strix-serve (no logprobs returned)
            with _MockServerHarness(_build_mock_handler(with_logprobs=False)) as srv:
                rc = klg.main([
                    "--mode", "record",
                    "--url", srv.url,
                    "--label", "strix-serve-ref",
                    "--output", baseline_path,
                ])
                self.assertEqual(rc, 0)

            with _MockServerHarness(_build_mock_handler(with_logprobs=False)) as srv:
                rc = klg.main([
                    "--mode", "compare",
                    "--url", srv.url,
                    "--baseline", baseline_path,
                    "--output", report_path,
                ])
                self.assertEqual(rc, 0)
            with open(report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertTrue(rep["passed"])
            self.assertFalse(rep["logprobs_mode"])

            # Regress tool args -> must FAIL (exit 2)
            with _MockServerHarness(_build_mock_handler(with_logprobs=False, regress_tool_args=True)) as srv:
                rc = klg.main([
                    "--mode", "compare",
                    "--url", srv.url,
                    "--baseline", baseline_path,
                ])
                self.assertEqual(rc, 2)

    def test_strix_bench_backend_record_and_compare(self) -> None:
        def _make_fake_run(regress_needle: bool = False):
            def _fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                pf_idx = cmd.index("--prompt-file") + 1
                prompt_text = Path(cmd[pf_idx]).read_text(encoding="utf-8")
                if "AUDIT CHECKPOINT" in prompt_text:
                    if not regress_needle:
                        out = (
                            "[strix-bench] init ok\n"
                            "EARLY: ALPHA-7419-KRONOS\nMIDDLE: BRAVO-3852-VEGA\nLATE: CHARLIE-9164-ORION\n\n"
                            "[stats] prompt=7605 (380.0 tok/s) | gen=24 (41.00 tok/s)\n"
                        )
                    else:
                        out = (
                            "[strix-bench] init ok\n"
                            "EARLY: ALPHA-7419-KRONOS\nMIDDLE: MISS\nLATE: CHARLIE-9164-ORION\n\n"
                            "[stats] prompt=7605 (380.0 tok/s) | gen=24 (41.00 tok/s)\n"
                        )
                elif "<tools>" in prompt_text:
                    out = (
                        "<tool_call>\n<function=read_file>\n"
                        "<parameter=path>\nsrc/engine/kv_cache.cpp\n</parameter>\n"
                        "<parameter=start_line>\n120\n</parameter>\n"
                        "<parameter=end_line>\n160\n</parameter>\n"
                        "</function>\n</tool_call>\n\n"
                        "[stats] prompt=192 (410.0 tok/s) | gen=30 (45.20 tok/s)\n"
                    )
                else:
                    out = (
                        "template<typename T, size_t N> struct SpscRing {};\n\n"
                        "[stats] prompt=258 (405.0 tok/s) | gen=16 (46.00 tok/s)\n"
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return _fake_run

        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = os.path.join(tmp, "bench_base.json")
            with mock.patch("kl_quality_gate.subprocess.run", side_effect=_make_fake_run(False)):
                rc = klg.main([
                    "--mode", "record",
                    "--strix-bench", "/fake/strix-bench",
                    "--strix-args", "-m /fake/model.gguf --kv fp16 --ctx 16384",
                    "--output", baseline_path,
                ])
                self.assertEqual(rc, 0)

            with mock.patch("kl_quality_gate.subprocess.run", side_effect=_make_fake_run(False)):
                rc = klg.main([
                    "--mode", "compare",
                    "--strix-bench", "/fake/strix-bench",
                    "--strix-args", "-m /fake/model.gguf --kv int8 --ctx 16384",
                    "--baseline", baseline_path,
                ])
                self.assertEqual(rc, 0)

            with mock.patch("kl_quality_gate.subprocess.run", side_effect=_make_fake_run(True)):
                rc = klg.main([
                    "--mode", "compare",
                    "--strix-bench", "/fake/strix-bench",
                    "--strix-args", "-m /fake/model.gguf --kv int8 --ctx 16384",
                    "--baseline", baseline_path,
                ])
                self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
