#!/usr/bin/env python3
"""
Glacier.Strix Fleet Health, Streaming Dispatch, and DFlash2 Regression Benchmark.

Checks:
  1. GET /v1/team?probe=1 across all configured cluster members.
  2. Streaming SSE POST /v1/team/dispatch ("stream": true) with shared-prefix context
     and soft prefer_member ("a7-177" for risks).
  3. Direct lead-node DFlash2 + HybridDrafterRouter probation, cross-turn lookup,
     and --cache-disk prefix cache replay benchmarks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_team_dispatch(base_url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[list[tuple[str, float, dict[str, Any]]], dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/v1/team/dispatch"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t0 = time.perf_counter()
    events: list[tuple[str, float, dict[str, Any]]] = []
    complete_payload: dict[str, Any] | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype.lower():
            parsed = json.loads(resp.read().decode("utf-8"))
            events.append(("complete", (time.perf_counter() - t0) * 1000.0, parsed))
            return events, parsed

        ev_name = "message"
        data_lines: list[str] = []

        def flush_event() -> None:
            nonlocal ev_name, data_lines, complete_payload
            if not data_lines:
                ev_name = "message"
                return
            raw = "\n".join(data_lines).strip()
            data_lines = []
            name = ev_name
            ev_name = "message"
            if not raw or raw == "[DONE]":
                return
            obj = json.loads(raw)
            ms = (time.perf_counter() - t0) * 1000.0
            events.append((name, ms, obj))
            if name == "complete":
                complete_payload = obj

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                flush_event()
            elif line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        flush_event()

    if complete_payload is None:
        raise RuntimeError("SSE /v1/team/dispatch stream ended without 'complete' event")
    return events, complete_payload


def bench_chat_completion(base_url: str, messages: list[dict[str, str]], max_tokens: int, seed: int = 42) -> dict[str, Any]:
    payload = {
        "model": "lead",
        "messages": messages,
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = http_json("POST", f"{base_url.rstrip('/')}/v1/chat/completions", payload, timeout=180.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    usage = resp.get("usage", {})
    comp_tok = int(usage.get("completion_tokens", 0) or 0)
    prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
    timings = resp.get("timings", {}) or {}
    tg_tps = float(timings.get("predicted_per_second") or (comp_tok / (wall_ms / 1000.0) if wall_ms > 0 else 0.0))
    pp_tps = float(timings.get("prompt_per_second") or 0.0)
    return {
        "wall_ms": wall_ms,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "tg_tok_s": tg_tps,
        "pp_tok_s": pp_tps,
        "cached_tokens": int(timings.get("cache_n", 0) or 0),
        "content": ((resp.get("choices") or [{}])[0].get("message") or {}).get("content", ""),
        "timings": timings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Glacier.Strix 4-node fleet health & benchmark")
    parser.add_argument("--lead", default=os.environ.get("STRIX_LEAD_URL", "http://127.0.0.1:8085"), help="Lead Strix coordinator URL")
    parser.add_argument("--skip-benchmarks", action="store_true", help="Only run probe + SSE dispatch checks")
    args = parser.parse_args()

    print(f"=== 1. Fleet Health Probe ({args.lead}/v1/team?probe=1) ===")
    team = http_json("GET", f"{args.lead.rstrip('/')}/v1/team?probe=1", timeout=20.0)
    members = team.get("members", [])
    enabled = [m for m in members if m.get("enabled")]
    healthy = [m for m in enabled if m.get("healthy")]
    for m in members:
        print(
            f"  - {m['id']:<12} healthy={str(m.get('healthy')):<5} "
            f"model={m.get('model',''):<20} transport={m.get('transport',''):<46} "
            f"ewma={m.get('ewma_tok_s',0):.1f} t/s saved={m.get('wire_bytes_saved_pct',0):.1f}%"
        )
    if len(healthy) != len(enabled) or not enabled:
        print(f"[FAIL] Expected all enabled nodes healthy ({len(healthy)}/{len(enabled)})", file=sys.stderr)
        return 1
    print(f"[PASS] Fleet healthy: {len(healthy)}/{len(enabled)} nodes, aggregate wire savings={team.get('wire_bytes_saved_pct', 0):.2f}%\n")

    print("=== 2. Streaming SSE /v1/team/dispatch + Grounded Shared Prefix + prefer_member ===")
    shared_prefix = (
        "Active Workspace Snapshot:\n"
        "Files: include/strix/team_router.h, src/team_router.cpp, src/strix_server.cpp, src/mtp_speculator.cpp\n"
        "Summary: TeamRouter provides Lock-free lease acquisition, PQ StrixLink-PQ frames, NSL v1 shorthand, and SSE streaming.\n\n---\nTask:\n"
    )
    disp_payload = {
        "stream": True,
        "synthesize": True,
        "synthesizer": "fastest",
        "neuralese": "shorthand",
        "tasks": [
            {"id": "architecture", "member": "auto", "max_tokens": 128, "messages": [{"role": "user", "content": shared_prefix + "Summarize TeamRouter SSE architecture in 3 bullets."}]},
            {"id": "implementation", "member": "auto", "max_tokens": 128, "messages": [{"role": "user", "content": shared_prefix + "Explain acquire_preferred_idle_route fallback logic in 3 bullets."}]},
            {"id": "risks", "member": "auto", "prefer_member": "a7-177", "max_tokens": 128, "messages": [{"role": "user", "content": shared_prefix + "List top 3 concurrency or streaming risks and mitigations."}]},
            {"id": "verification", "member": "auto", "max_tokens": 128, "messages": [{"role": "user", "content": shared_prefix + "List verification tests for SSE and prefer_member."}]},
        ],
    }
    events, complete = stream_team_dispatch(args.lead, disp_payload)
    ev_names = [e[0] for e in events]
    for name, ms, obj in events:
        if name == "dispatch_start":
            print(f"  [{ms:7.1f}ms] dispatch_start: {[(t['id'], t['member']) for t in obj.get('tasks', [])]}")
        elif name == "worker_done":
            print(f"  [{ms:7.1f}ms] worker_done:    id={obj.get('id')} member={obj.get('member')} ok={obj.get('ok')} lat={obj.get('latency_ms', 0):.1f}ms")
        elif name == "synthesis_start":
            print(f"  [{ms:7.1f}ms] synthesis_start: member={obj.get('member')}")
        elif name == "complete":
            print(f"  [{ms:7.1f}ms] complete:       wall={obj.get('total_wall_ms', 0):.1f}ms speedup={obj.get('speedup', 0):.2f}x")

    tasks_out = complete.get("tasks", [])
    all_ok = len(tasks_out) == 4 and all(t.get("ok") for t in tasks_out)
    risks_member = next((t.get("member") for t in tasks_out if t.get("id") == "risks"), None)
    nsl = complete.get("neuralese", {})
    if not ev_names or ev_names[0] != "dispatch_start" or ev_names[-1] != "complete" or not all_ok:
        print(f"[FAIL] Streaming SSE dispatch failed: events={ev_names} all_ok={all_ok}", file=sys.stderr)
        return 1
    print(f"[PASS] SSE dispatch 4/4 OK · risks={risks_member} · speedup={complete.get('speedup', 0):.2f}x · wire_ratio={nsl.get('wire_compression_ratio', 1.0):.2f}x\n")

    if args.skip_benchmarks:
        return 0

    print("=== 3. Lead DFlash2 Probation, Cross-Turn Lookup & Prefix-Cache Benchmarks ===")
    suites = [
        ("code_spsc", [{"role": "user", "content": "Write a concise C++20 thread-safe lock-free SPSC ring buffer class template using std::atomic with acquire/release memory ordering and power-of-two capacity."}], 192),
        ("rare_python_ctypes", [{"role": "user", "content": "Write a concise Python 3 script using ctypes.Structure and ctypes.WinDLL (or CDLL) with errcheck callbacks, POINTER(c_uint8), and Structure._pack_ = 1 to marshal a packed telemetry struct."}], 192),
        ("prose", [{"role": "user", "content": "In crisp prose (no code blocks), compare cooperative multitasking, preemptive OS threads, and lock-free actor queues for interactive desktop tools."}], 192),
    ]
    for label, msgs, max_tok in suites:
        r = bench_chat_completion(args.lead, msgs, max_tok)
        print(f"  {label:<20}: tok={r['completion_tokens']:>3} wall={r['wall_ms']:7.1f}ms tg={r['tg_tok_s']:5.1f} t/s pp={r['pp_tok_s']:5.1f} t/s cache={r['cached_tokens']}")

    # Cross-turn lookup test (Turn A writes unique Python struct, Turn B asks to add a helper method citing exact signature)
    turn_a_prompt = (
        "Print verbatim and then briefly explain this C++20 struct:\n"
        "struct AlignedSlabHeader {\n"
        "    uint64_t magic_signature_v4;\n"
        "    uint32_t slot_stride_bytes;\n"
        "    uint32_t checksum_ecma64_lo;\n"
        "    std::atomic<uint32_t> active_epoch_seq;\n"
        "};\n"
    )
    r_ta = bench_chat_completion(args.lead, [{"role": "user", "content": turn_a_prompt}], 96)
    r_tb = bench_chat_completion(
        args.lead,
        [{"role": "user", "content": "Now output only the identical AlignedSlabHeader struct definition verbatim again so it matches character-for-character."}],
        96,
    )
    print(f"  cross_turn_a        : tok={r_ta['completion_tokens']:>3} wall={r_ta['wall_ms']:7.1f}ms tg={r_ta['tg_tok_s']:5.1f} t/s")
    print(f"  cross_turn_b_lookup : tok={r_tb['completion_tokens']:>3} wall={r_tb['wall_ms']:7.1f}ms tg={r_tb['tg_tok_s']:5.1f} t/s cache={r_tb['cached_tokens']}")

    # Cold vs warm prefix cache replay (~700 tokens so it triggers KV checkpoint >= 32 tokens cleanly)
    repeated_ctx = " ".join(f"module_{i:03d}_spec_invariant_check" for i in range(180))
    cold = bench_chat_completion(args.lead, [{"role": "user", "content": repeated_ctx + "\nAnswer ONLY: OK"}], 16)
    warm = bench_chat_completion(args.lead, [{"role": "user", "content": repeated_ctx + "\nAnswer ONLY: OK"}], 16)
    print(f"  prefix_cold         : prompt={cold['prompt_tokens']} wall={cold['wall_ms']:7.1f}ms cache={cold['cached_tokens']}")
    print(f"  prefix_warm_hit     : prompt={warm['prompt_tokens']} wall={warm['wall_ms']:7.1f}ms cache={warm['cached_tokens']}")
    print("[PASS] Fleet benchmark finished cleanly.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as ex:
        print(f"[FAIL] Network error: {ex}", file=sys.stderr)
        raise SystemExit(2)
