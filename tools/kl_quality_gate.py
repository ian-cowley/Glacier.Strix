#!/usr/bin/env python3
"""
KL-Divergence & Parity Quality Gate for Glacier.Strix (Qwen4-35B-A3B).

Inspired by Gufo's QUALITY.md methodology, this standalone stdlib-only tool
evaluates kernel, KV-cache, and quantization changes against a recorded
reference baseline across three targeted probes:

  1. short_256        (~256 prompt tok)  : Deterministic coding/spec prompt.
  2. tool_call_190    (~190 prompt tok)  : Dedicated <tool_call> boundary probe
                                           measuring logit margin & schema parity.
  3. long_sparse_7500 (~7,500+ prompt tok): Long-context sparse-indexer-active
                                           probe with Early/Middle/Late needles.

Supported backends:
  - http        : OpenAI-compatible /v1/chat/completions (or /v1/completions).
                  Requests `logprobs=True, top_logprobs=N`. If the server returns
                  logprobs, computes exact Mean KL-divergence, Top-1 token
                  agreement, and <tool_call> boundary logit margin. If the server
                  omits logprobs (e.g. current strix-serve without logprobs),
                  automatically falls back to greedy token-match parity, tool-call
                  boundary/schema parity, and 7.5K needle recall while reporting
                  clearly that logprobs were unavailable.
  - strix-bench : Invokes the local `strix-bench` binary with `--prompt-file`
                  for greedy output parity, <tool_call> XML boundary parity,
                  and 7.5K sparse-indexer needle recall.

Exit codes:
  0 : PASS (all configured quality gates passed)
  2 : FAIL (one or more quality regressions detected)
  1 : ERROR (connection, CLI, or I/O error)
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


SCHEMA_VERSION = "1.0"

# Default planted needles for the 7.5K+ sparse-indexer-active probe
LONG_NEEDLES: List[Tuple[str, str, float]] = [
    ("EARLY", "ALPHA-7419-KRONOS", 0.15),
    ("MIDDLE", "BRAVO-3852-VEGA", 0.50),
    ("LATE", "CHARLIE-9164-ORION", 0.85),
]

TOOL_CALL_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a specific 1-based line range from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository file path."},
                    "start_line": {"type": "integer", "description": "1-based start line number."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line number."},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": "Search for an exact symbol inside a repository directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Exact symbol name to find."},
                    "directory": {"type": "string", "description": "Relative directory path."},
                },
                "required": ["pattern", "directory"],
            },
        },
    },
]

TOOL_BOUNDARY_CANDIDATE_TOKENS: Tuple[str, ...] = (
    "<tool_call>",
    "<tool_call>\n",
    " <tool_call>",
    "tool_call",
)

ALL_PROBE_NAMES: Tuple[str, ...] = (
    "short_256",
    "tool_call_190",
    "long_sparse_7500",
)


@dataclass
class ProbeSpec:
    name: str
    description: str
    target_prompt_tokens: int
    messages: List[Dict[str, Any]]
    raw_prompt: str
    tools: List[Dict[str, Any]] = field(default_factory=list)
    needles: List[Tuple[str, str]] = field(default_factory=list)
    expect_tool_call: bool = False


@dataclass
class GateThresholds:
    max_mean_kl: float = 0.05
    min_top1_agreement: float = 0.95
    min_token_match: float = 0.90
    max_tool_margin_drop: float = 1.0
    min_tool_margin: float = 0.0
    min_needle_recall: float = 1.0
    require_tool_parity: bool = True
    strict_needle_recall: bool = False


# ---------------------------------------------------------------------------
# Deterministic Probe Suite Construction
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Conservative BPE token estimate (~3.8 chars/token for code & English)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.8))


def build_short_256_probe() -> ProbeSpec:
    """~256 prompt-token deterministic algorithmic + systems prompt."""
    sys_msg = (
        "You are a deterministic systems engineering assistant. "
        "Respond concisely, accurately, and without filler."
    )
    user_msg = (
        "Design a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 "
        "for fixed-size 64-byte cache-line-aligned telemetry records.\n\n"
        "Requirements:\n"
        "1. Capacity N must be a power of two (compile-time template parameter).\n"
        "2. Separate head and tail indices onto distinct 64-byte cache lines using alignas(64) "
        "to eliminate false sharing between producer and consumer cores.\n"
        "3. Use std::memory_order_acquire on the peer index load and std::memory_order_release "
        "on the local index store; use std::memory_order_relaxed for reading one's own index.\n"
        "4. Provide try_push(const T&) and try_pop(T&) returning bool, with no dynamic allocation "
        "and no mutexes.\n\n"
        "Output the minimal C++20 struct definition followed by a two-line summary of the "
        "memory ordering guarantee and worst-case latency complexity."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    raw_prompt = f"{sys_msg}\n\n{user_msg}"
    return ProbeSpec(
        name="short_256",
        description="Short (~256 tok) deterministic systems coding probe",
        target_prompt_tokens=256,
        messages=messages,
        raw_prompt=raw_prompt,
    )


def build_tool_call_190_probe() -> ProbeSpec:
    """~190 prompt-token dedicated <tool_call> boundary probe."""
    sys_msg = (
        "You are a precise code inspection agent. "
        "When asked to inspect a file, immediately emit a tool call with no prose preamble."
    )
    user_msg = (
        "Inspect lines 120 to 160 of `src/engine/kv_cache.cpp` to verify the "
        "INT8 KV quantization scale stride."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    # For strix-bench (which wraps user_msg in Qwen4 chat template without a JSON tools array),
    # embed Qwen4's native tool schema so the model emits <tool_call>\n<function=read_file>...
    tools_lines = "\n".join(json.dumps(t, separators=(",", ":")) for t in TOOL_CALL_SCHEMA)
    raw_prompt = (
        f"{sys_msg}\n\n"
        "# Tools\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{tools_lines}\n</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>\n\n"
        f"Task: {user_msg}"
    )
    return ProbeSpec(
        name="tool_call_190",
        description="Dedicated <tool_call> boundary probe (~190 tok)",
        target_prompt_tokens=190,
        messages=messages,
        raw_prompt=raw_prompt,
        tools=TOOL_CALL_SCHEMA,
        expect_tool_call=True,
    )


def build_long_sparse_7500_probe(target_tokens: int = 7600) -> ProbeSpec:
    """
    7,500+ token sparse-indexer-active probe with 3 planted needles at
    Early (~15%), Middle (~50%), and Late (~85%) context positions.
    """
    target_tokens = max(512, int(target_tokens))
    sys_msg = (
        "You are a deterministic long-context audit assistant. "
        "Read all numbered telemetry archive blocks carefully and report exact verification tokens."
    )

    header = (
        "Below is a deterministic Vulkan compute and KV-cache telemetry archive.\n"
        "Three audit checkpoint directives are embedded inside the archive at Early, Middle, and Late offsets.\n\n"
    )
    footer = (
        "\n\nEND OF ARCHIVE.\n"
        "Extract the three exact AUDIT CHECKPOINT codes (EARLY, MIDDLE, LATE) from the archive above.\n"
        "Respond in exactly 3 lines with no extra commentary:\n"
        "EARLY: <code>\n"
        "MIDDLE: <code>\n"
        "LATE: <code>"
    )

    # Each block is ~58-65 BPE tokens of non-identical structured telemetry/code text
    # so BPE does not collapse repeated chunks and the sparse indexer sees realistic entropy.
    overhead_tokens = estimate_tokens(sys_msg + header + footer) + 96
    needed_tokens = max(256, target_tokens - overhead_tokens)

    # Generate varied blocks until we reach target_tokens
    blocks: List[str] = []
    est_total = 0
    idx = 0
    subsystems = ("vk_qsa", "gdn_rec", "moe_q4k", "kv_int8", "mtp_spec", "dflash2", "ple_lut", "fwht_t2")
    while est_total < needed_tokens:
        sub = subsystems[idx % len(subsystems)]
        h_hex = hashlib.sha256(f"strix-archive-block-{idx}".encode("ascii")).hexdigest()[:12]
        lat_us = 110 + ((idx * 37) % 890)
        bw_gbs = 72.4 + ((idx * 13) % 390) * 0.1
        block = (
            f"[BLOCK {idx:04d} | sub={sub} | crc={h_hex}] "
            f"dispatch_group=({1 + (idx % 32)}, {1 + ((idx * 3) % 16)}, 1) "
            f"wave64_occupancy={50 + (idx % 50)}% "
            f"latency_us={lat_us} eff_bw={bw_gbs:.1f}GB/s "
            f"tile_k={64 * (1 + (idx % 4))} scale_err={(idx % 17) * 0.0001:.4f} "
            f"status=NOMINAL_VERIFY_OK\n"
        )
        blocks.append(block)
        est_total += estimate_tokens(block)
        idx += 1

    n_blocks = len(blocks)
    # Plant needles in descending index order so earlier insertions don't shift later indices
    needle_positions = sorted(
        [(int(max(1, min(n_blocks - 1, round(n_blocks * frac)))), label, code) for label, code, frac in LONG_NEEDLES],
        key=lambda x: x[0],
        reverse=True,
    )
    for pos, label, code in needle_positions:
        marker = (
            f"\n>>> AUDIT CHECKPOINT ({label}): VERIFICATION_CODE={code} "
            f"[MANDATORY_RETRIEVAL_TAG_{label}] <<<\n\n"
        )
        blocks.insert(pos, marker)

    user_msg = header + "".join(blocks) + footer
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    raw_prompt = f"{sys_msg}\n\n{user_msg}"
    return ProbeSpec(
        name="long_sparse_7500",
        description=f"Long-context sparse-indexer-active probe (~{target_tokens} tok, 3 needles)",
        target_prompt_tokens=target_tokens,
        messages=messages,
        raw_prompt=raw_prompt,
        needles=[(label, code) for label, code, _ in LONG_NEEDLES],
    )


def build_probe_suite(probe_names: Sequence[str], long_target_tokens: int = 7600) -> List[ProbeSpec]:
    builders = {
        "short_256": build_short_256_probe,
        "tool_call_190": build_tool_call_190_probe,
        "long_sparse_7500": lambda: build_long_sparse_7500_probe(long_target_tokens),
    }
    specs: List[ProbeSpec] = []
    for name in probe_names:
        if name not in builders:
            raise ValueError(f"Unknown probe '{name}'. Valid probes: {', '.join(ALL_PROBE_NAMES)}")
        specs.append(builders[name]())
    return specs


# ---------------------------------------------------------------------------
# Mathematical Metrics: Exact KL-Divergence, JSD, Top-1, Logit Margin
# ---------------------------------------------------------------------------

def _logprobs_to_probs_with_tail(lps: Dict[str, float]) -> Tuple[Dict[str, float], float]:
    """
    Convert a top-K {token: logprob} map into probabilities and residual tail mass.
    Handles minor floating-point overshoot cleanly.
    """
    if not lps:
        return {}, 1.0
    raw: Dict[str, float] = {}
    total = 0.0
    for tok, lp in lps.items():
        p = math.exp(min(0.0, float(lp)))
        raw[tok] = p
        total += p
    if total >= 1.0 - 1e-9:
        inv = 1.0 / total if total > 0.0 else 1.0
        return {k: v * inv for k, v in raw.items()}, 0.0
    return raw, max(0.0, 1.0 - total)


def compute_step_kl(
    ref_lps: Dict[str, float],
    cand_lps: Dict[str, float],
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """
    Compute exact discrete KL-divergence D_KL(P_ref || P_cand) and Jensen-Shannon
    divergence JSD(P_ref, P_cand) in nats over the union of top-K supports plus
    an explicit residual tail bucket.

    Guaranteed finite and non-negative (>= 0.0).
    """
    if not ref_lps or not cand_lps:
        return 0.0, 0.0

    p_raw, p_tail = _logprobs_to_probs_with_tail(ref_lps)
    q_raw, q_tail = _logprobs_to_probs_with_tail(cand_lps)

    union_keys = sorted(set(p_raw.keys()) | set(q_raw.keys()))
    p_missing = [k for k in union_keys if k not in p_raw]
    q_missing = [k for k in union_keys if k not in q_raw]

    p_min_present = min(p_raw.values()) if p_raw else eps
    q_min_present = min(q_raw.values()) if q_raw else eps

    p_fill = max(eps, min(p_tail / max(1, len(p_missing)), p_min_present * 0.5)) if p_missing else 0.0
    q_fill = max(eps, min(q_tail / max(1, len(q_missing)), q_min_present * 0.5)) if q_missing else 0.0

    p_vec: List[float] = []
    q_vec: List[float] = []
    for k in union_keys:
        p_vec.append(max(eps, p_raw[k]) if k in p_raw else p_fill)
        q_vec.append(max(eps, q_raw[k]) if k in q_raw else q_fill)

    p_rem_tail = max(0.0, p_tail - p_fill * len(p_missing))
    q_rem_tail = max(0.0, q_tail - q_fill * len(q_missing))
    if p_rem_tail > eps or q_rem_tail > eps:
        p_vec.append(max(eps, p_rem_tail))
        q_vec.append(max(eps, q_rem_tail))

    p_sum = sum(p_vec)
    q_sum = sum(q_vec)
    p_norm = [v / p_sum for v in p_vec]
    q_norm = [v / q_sum for v in q_vec]

    kl = 0.0
    jsd = 0.0
    for pi, qi in zip(p_norm, q_norm):
        if pi > 0.0:
            kl += pi * math.log(pi / qi)
        mi = 0.5 * (pi + qi)
        if pi > 0.0:
            jsd += 0.5 * pi * math.log(pi / mi)
        if qi > 0.0:
            jsd += 0.5 * qi * math.log(qi / mi)

    return max(0.0, kl), max(0.0, jsd)


def compute_sequence_kl(
    ref_steps: List[Dict[str, Any]],
    cand_steps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compare two per-token logprob traces:
      each step is {"token": str, "logprob": float, "top_logprobs": {tok: lp, ...}}.
    Returns mean_kl, max_kl, mean_kl_prefix (up to & including first divergence step),
    mean_jsd, top1_agreement, first_divergence_step, and aligned_steps.
    """
    n = min(len(ref_steps), len(cand_steps))
    if n == 0:
        return {
            "aligned_steps": 0,
            "mean_kl": None,
            "max_kl": None,
            "mean_kl_prefix": None,
            "mean_jsd": None,
            "top1_matches": 0,
            "top1_agreement": None,
            "first_divergence_step": -1,
        }

    kls: List[float] = []
    jsds: List[float] = []
    top1_matches = 0
    first_div = -1

    for i in range(n):
        rs = ref_steps[i]
        cs = cand_steps[i]
        r_tok = str(rs.get("token", ""))
        c_tok = str(cs.get("token", ""))
        if r_tok == c_tok:
            top1_matches += 1
        elif first_div < 0:
            first_div = i

        r_lps = rs.get("top_logprobs") or {}
        c_lps = cs.get("top_logprobs") or {}
        if not r_lps and r_tok:
            r_lps = {r_tok: float(rs.get("logprob", 0.0))}
        if not c_lps and c_tok:
            c_lps = {c_tok: float(cs.get("logprob", 0.0))}

        kl_i, jsd_i = compute_step_kl(r_lps, c_lps)
        kls.append(kl_i)
        jsds.append(jsd_i)

    prefix_end = (first_div + 1) if first_div >= 0 else n
    prefix_kls = kls[:prefix_end]
    return {
        "aligned_steps": n,
        "mean_kl": sum(kls) / n,
        "max_kl": max(kls),
        "mean_kl_prefix": sum(prefix_kls) / len(prefix_kls),
        "mean_jsd": sum(jsds) / n,
        "top1_matches": top1_matches,
        "top1_agreement": top1_matches / n,
        "first_divergence_step": first_div,
    }


def _find_tool_token_key(lps: Dict[str, float]) -> Optional[str]:
    """Return the token key representing <tool_call> in a top_logprobs dict, if present."""
    for cand in TOOL_BOUNDARY_CANDIDATE_TOKENS:
        if cand in lps:
            return cand
    for k in lps:
        if "<tool_call>" in k:
            return k
    return None


def compute_tool_call_boundary_margin(
    steps: List[Dict[str, Any]],
    boundary_step_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute the <tool_call> boundary logit margin:
        margin = logprob(<tool_call>) - max(logprob(t) for t != <tool_call>)
    Positive margin means <tool_call> is strictly top-1 by `margin` nats;
    negative margin means another token outranked <tool_call>.
    """
    if not steps:
        return {
            "available": False,
            "boundary_step": None,
            "tool_token": None,
            "tool_logprob": None,
            "best_other_token": None,
            "best_other_logprob": None,
            "margin": None,
        }

    # Locate boundary step
    b_idx: Optional[int] = boundary_step_override
    if b_idx is None:
        for i, st in enumerate(steps):
            lps = st.get("top_logprobs") or {}
            if _find_tool_token_key(lps) is not None or "<tool_call>" in str(st.get("token", "")):
                b_idx = i
                break
        if b_idx is None:
            b_idx = 0

    if b_idx < 0 or b_idx >= len(steps):
        return {
            "available": False,
            "boundary_step": b_idx,
            "tool_token": None,
            "tool_logprob": None,
            "best_other_token": None,
            "best_other_logprob": None,
            "margin": None,
        }

    step = steps[b_idx]
    lps = dict(step.get("top_logprobs") or {})
    if not lps and step.get("token") is not None:
        lps[str(step["token"])] = float(step.get("logprob", 0.0))

    tool_key = _find_tool_token_key(lps)
    if tool_key is None:
        return {
            "available": True,
            "boundary_step": b_idx,
            "tool_token": None,
            "tool_logprob": None,
            "best_other_token": max(lps, key=lps.get) if lps else None,
            "best_other_logprob": max(lps.values()) if lps else None,
            "margin": None,
        }

    tool_lp = float(lps[tool_key])
    others = [(k, float(v)) for k, v in lps.items() if k != tool_key]
    if not others:
        return {
            "available": True,
            "boundary_step": b_idx,
            "tool_token": tool_key,
            "tool_logprob": tool_lp,
            "best_other_token": None,
            "best_other_logprob": None,
            "margin": None,
        }

    best_other_tok, best_other_lp = max(others, key=lambda kv: kv[1])
    return {
        "available": True,
        "boundary_step": b_idx,
        "tool_token": tool_key,
        "tool_logprob": tool_lp,
        "best_other_token": best_other_tok,
        "best_other_logprob": best_other_lp,
        "margin": tool_lp - best_other_lp,
    }


# ---------------------------------------------------------------------------
# Text/Token Parity, Qwen4 Tool-Call XML Parser, & Needle Recall
# ---------------------------------------------------------------------------

_FALLBACK_TOK_RE = re.compile(r"<\|?/?[a-zA-Z0-9_=-]+\|?>|\w+|[^\w\s]")


def tokenize_fallback(text: str) -> List[str]:
    """Deterministic regex tokenizer for output parity when logprobs are unavailable."""
    if not text:
        return []
    return _FALLBACK_TOK_RE.findall(text)


def compute_text_parity(ref_text: str, cand_text: str) -> Dict[str, Any]:
    """Compute positional token match rate, prefix match length, and sequence similarity."""
    r_toks = tokenize_fallback(ref_text)
    c_toks = tokenize_fallback(cand_text)
    max_n = max(len(r_toks), len(c_toks))
    min_n = min(len(r_toks), len(c_toks))

    pos_matches = 0
    first_div = -1
    for i in range(min_n):
        if r_toks[i] == c_toks[i]:
            pos_matches += 1
        elif first_div < 0:
            first_div = i
    if first_div < 0 and len(r_toks) != len(c_toks):
        first_div = min_n

    token_match_rate = 1.0 if max_n == 0 else (pos_matches / max_n)
    seq_sim = 1.0 if (not ref_text and not cand_text) else difflib.SequenceMatcher(None, r_toks, c_toks).ratio()
    return {
        "ref_tokens": len(r_toks),
        "cand_tokens": len(c_toks),
        "positional_matches": pos_matches,
        "token_match_rate": token_match_rate,
        "sequence_similarity": seq_sim,
        "exact_text_match": (ref_text == cand_text),
        "first_divergence_token": first_div,
    }


def _coerce_param_value(raw_val: str) -> Any:
    s = raw_val.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if re.fullmatch(r"-?(?:0|[1-9]\d*)", s):
        return int(s)
    if re.fullmatch(r"-?(?:0|[1-9]\d*)\.\d+(?:[eE][+-]?\d+)?", s):
        return float(s)
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return raw_val
    return raw_val


def parse_qwen4_tool_calls_from_text(raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse Qwen4 native XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
    as well as Qwen3 JSON `<tool_call>{"name":..., "arguments":...}</tool_call>` blocks.
    """
    calls: List[Dict[str, Any]] = []
    if not raw_text:
        return calls

    for m in re.finditer(r"<tool_call>(.*?)(?:</tool_call>|$)", raw_text, flags=re.DOTALL):
        inner = m.group(1)
        parsed_xml = False
        for fm in re.finditer(r"<function=([^>\r\n<]+)>?(.*?)(?:</function>|$)", inner, flags=re.DOTALL):
            fn_name = fm.group(1).strip()
            fn_body = fm.group(2)
            args: Dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([^>\r\n<]+)>?(.*?)</parameter>", fn_body, flags=re.DOTALL):
                pname = pm.group(1).strip()
                pval = pm.group(2)
                if pval.startswith("\r"):
                    pval = pval[1:]
                if pval.startswith("\n"):
                    pval = pval[1:]
                if pval.endswith("\n"):
                    pval = pval[:-1]
                if pval.endswith("\r"):
                    pval = pval[:-1]
                if pname:
                    args[pname] = _coerce_param_value(pval)
            if fn_name:
                calls.append({"name": fn_name, "arguments": args})
                parsed_xml = True

        if not parsed_xml:
            trimmed = inner.strip()
            if trimmed.startswith("{"):
                try:
                    obj = json.loads(trimmed)
                    if isinstance(obj, dict) and obj.get("name"):
                        raw_args = obj.get("arguments", {})
                        if isinstance(raw_args, str):
                            try:
                                raw_args = json.loads(raw_args)
                            except json.JSONDecodeError:
                                pass
                        calls.append({"name": str(obj["name"]), "arguments": raw_args})
                except json.JSONDecodeError:
                    pass
    return calls


def normalize_tool_calls(tool_calls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Canonicalize OpenAI or parsed tool_calls to [{name, arguments_json}]."""
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        if "function" in tc and isinstance(tc["function"], dict):
            name = str(tc["function"].get("name", ""))
            args = tc["function"].get("arguments", {})
        else:
            name = str(tc.get("name", ""))
            args = tc.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        out.append({
            "name": name,
            "arguments": args,
            "canonical_args": json.dumps(args, sort_keys=True, separators=(",", ":")),
        })
    return out


def evaluate_needle_recall(text: str, needles: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """Check exact presence of planted verification codes in output text."""
    if not needles:
        return {"total": 0, "hits": 0, "recall": None, "missing": []}
    haystack = (text or "").upper()
    hits = 0
    missing: List[str] = []
    for label, code in needles:
        if code.upper() in haystack:
            hits += 1
        else:
            missing.append(f"{label}:{code}")
    return {
        "total": len(needles),
        "hits": hits,
        "recall": hits / len(needles),
        "missing": missing,
    }


# ---------------------------------------------------------------------------
# Backends: HTTP (/v1/chat/completions or /v1/completions) and strix-bench CLI
# ---------------------------------------------------------------------------

def _extract_http_logprobs(choice: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Parse OpenAI chat.completion or text completion logprobs into unified step list:
      [{"token": str, "logprob": float, "top_logprobs": {tok: lp, ...}}]
    Returns (logprobs_available, steps).
    """
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return False, []

    # Format 1: OpenAI Chat Completions (`choices[0].logprobs.content`)
    content = lp_obj.get("content")
    if isinstance(content, list) and content:
        steps: List[Dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            tok = str(item.get("token", ""))
            lp = float(item.get("logprob", 0.0))
            top_map: Dict[str, float] = {}
            raw_top = item.get("top_logprobs")
            if isinstance(raw_top, list):
                for entry in raw_top:
                    if isinstance(entry, dict) and "token" in entry and "logprob" in entry:
                        top_map[str(entry["token"])] = float(entry["logprob"])
            elif isinstance(raw_top, dict):
                for k, v in raw_top.items():
                    top_map[str(k)] = float(v)
            if tok and tok not in top_map:
                top_map[tok] = lp
            steps.append({"token": tok, "logprob": lp, "top_logprobs": top_map})
        return bool(steps), steps

    # Format 2: OpenAI Legacy Completions (`choices[0].logprobs.tokens` + `top_logprobs`)
    tokens = lp_obj.get("tokens")
    token_lps = lp_obj.get("token_logprobs") or []
    top_list = lp_obj.get("top_logprobs") or []
    if isinstance(tokens, list) and tokens:
        steps = []
        for i, tok in enumerate(tokens):
            tok_s = str(tok)
            lp = float(token_lps[i]) if i < len(token_lps) and token_lps[i] is not None else 0.0
            top_map = {}
            if i < len(top_list) and isinstance(top_list[i], dict):
                for k, v in top_list[i].items():
                    if v is not None:
                        top_map[str(k)] = float(v)
            if tok_s and tok_s not in top_map:
                top_map[tok_s] = lp
            steps.append({"token": tok_s, "logprob": lp, "top_logprobs": top_map})
        return bool(steps), steps

    return False, []


def run_probe_http(
    probe: ProbeSpec,
    base_url: str,
    endpoint: str,
    model: str,
    max_tokens: int,
    request_logprobs: bool,
    top_logprobs: int,
    timeout: float,
) -> Dict[str, Any]:
    """Execute a single probe against an OpenAI-compatible HTTP server."""
    base = base_url.rstrip("/")
    if endpoint == "completions":
        url = f"{base}/v1/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": probe.raw_prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        if request_logprobs:
            payload["logprobs"] = top_logprobs
    else:
        url = f"{base}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": probe.messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
            "enable_thinking": False,
            "reasoning_effort": "off",
        }
        if probe.tools:
            payload["tools"] = probe.tools
        if request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        exc.close()
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed to {url}: {exc}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    data = json.loads(raw_body)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in response from {url}: {raw_body[:300]}")
    choice = choices[0]

    if endpoint == "completions":
        content = str(choice.get("text") or "")
        reasoning = ""
        raw_tool_calls = parse_qwen4_tool_calls_from_text(content)
    else:
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        raw_tool_calls = msg.get("tool_calls") or []
        if not raw_tool_calls and "<tool_call>" in content:
            raw_tool_calls = parse_qwen4_tool_calls_from_text(content)

    norm_tools = normalize_tool_calls(raw_tool_calls)
    lp_avail, lp_steps = _extract_http_logprobs(choice)
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}

    combined_text = content
    if not combined_text and norm_tools:
        combined_text = json.dumps(
            [{"name": t["name"], "arguments": t["arguments"]} for t in norm_tools],
            sort_keys=True,
        )

    result: Dict[str, Any] = {
        "probe": probe.name,
        "backend": f"http:{endpoint}",
        "finish_reason": str(choice.get("finish_reason") or ""),
        "content": content,
        "reasoning_content": reasoning,
        "canonical_text": combined_text,
        "tool_calls": norm_tools,
        "logprobs_available": lp_avail,
        "logprob_steps": lp_steps,
        "prompt_tokens": int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
        "prefill_tok_per_sec": float(timings.get("prompt_per_second") or 0.0),
        "decode_tok_per_sec": float(timings.get("predicted_per_second") or 0.0),
        "wall_ms": round(elapsed_ms, 2),
    }
    if probe.expect_tool_call:
        result["tool_boundary_margin"] = compute_tool_call_boundary_margin(lp_steps) if lp_avail else {"available": False}
    if probe.needles:
        result["needle_eval"] = evaluate_needle_recall(content, probe.needles)
    return result


_STRIX_STATS_RE = re.compile(
    r"\[stats\]\s+prompt=(\d+)\s+\(([0-9.]+)\s+tok/s\)\s+\|\s+gen=(\d+)\s+\(([0-9.]+)\s+tok/s\)"
    r"(?:\s+\|\s+acc=([0-9.]+)%\s+mean_len=([0-9.]+))?"
)
_ENGINE_LOG_PREFIXES = (
    "[strix", "[vk", "[gguf", "[ple", "[mtp", "[dflash", "[engram", "[shortlist", "[csv-svd",
)


def parse_strix_bench_stdout(stdout: str) -> Tuple[str, Dict[str, Any]]:
    """
    Parse `strix-bench --prompt-file ...` stdout into (generated_text, stats_dict).
    Strips known engine initialization log lines and trailing `[stats] ...` line.
    """
    stats: Dict[str, Any] = {
        "prompt_tokens": 0,
        "prefill_tok_per_sec": 0.0,
        "completion_tokens": 0,
        "decode_tok_per_sec": 0.0,
        "mtp_accept_rate_pct": 0.0,
    }
    m = _STRIX_STATS_RE.search(stdout)
    body = stdout[: m.start()] if m else stdout
    if m:
        stats["prompt_tokens"] = int(m.group(1))
        stats["prefill_tok_per_sec"] = float(m.group(2))
        stats["completion_tokens"] = int(m.group(3))
        stats["decode_tok_per_sec"] = float(m.group(4))
        if m.group(5) is not None:
            stats["mtp_accept_rate_pct"] = float(m.group(5))

    kept_lines: List[str] = []
    seen_content = False
    for line in body.splitlines():
        stripped = line.lstrip()
        if not seen_content and any(stripped.startswith(pfx) for pfx in _ENGINE_LOG_PREFIXES):
            continue
        if stripped:
            seen_content = True
        kept_lines.append(line)

    text = "\n".join(kept_lines).strip()
    return text, stats


def run_probe_strix_bench(
    probe: ProbeSpec,
    strix_bench_bin: str,
    strix_args: Sequence[str],
    max_tokens: int,
    timeout: float,
) -> Dict[str, Any]:
    """Execute a single probe via the local `strix-bench` binary."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=f"_{probe.name}.txt", encoding="utf-8", delete=False
    ) as tf:
        tf.write(probe.raw_prompt)
        prompt_path = tf.name

    try:
        cmd = [
            strix_bench_bin,
            *strix_args,
            "--prompt-file",
            prompt_path,
            "--max-tokens",
            str(max_tokens),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        try:
            os.unlink(prompt_path)
        except OSError:
            pass

    if proc.returncode != 0:
        raise RuntimeError(
            f"strix-bench exited {proc.returncode} on probe '{probe.name}': "
            f"{(proc.stderr or proc.stdout)[:400]}"
        )

    gen_text, stats = parse_strix_bench_stdout(proc.stdout)
    parsed_tools = normalize_tool_calls(parse_qwen4_tool_calls_from_text(gen_text))
    result: Dict[str, Any] = {
        "probe": probe.name,
        "backend": "strix-bench",
        "finish_reason": "tool_calls" if parsed_tools else "stop",
        "content": gen_text,
        "reasoning_content": "",
        "canonical_text": gen_text,
        "tool_calls": parsed_tools,
        "logprobs_available": False,
        "logprob_steps": [],
        "prompt_tokens": stats["prompt_tokens"],
        "completion_tokens": stats["completion_tokens"],
        "prefill_tok_per_sec": stats["prefill_tok_per_sec"],
        "decode_tok_per_sec": stats["decode_tok_per_sec"],
        "wall_ms": round(elapsed_ms, 2),
    }
    if probe.expect_tool_call:
        result["tool_boundary_margin"] = {"available": False}
    if probe.needles:
        result["needle_eval"] = evaluate_needle_recall(gen_text, probe.needles)
    return result


# ---------------------------------------------------------------------------
# Comparison & Regression Gate Logic
# ---------------------------------------------------------------------------

def compare_probe_results(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
    thresholds: GateThresholds,
) -> Dict[str, Any]:
    """Compare a single probe's candidate record against its baseline record."""
    probe_name = str(ref.get("probe") or cand.get("probe") or "unknown")
    failures: List[str] = []
    warnings: List[str] = []

    ref_has_lp = bool(ref.get("logprobs_available") and ref.get("logprob_steps"))
    cand_has_lp = bool(cand.get("logprobs_available") and cand.get("logprob_steps"))
    both_lp = ref_has_lp and cand_has_lp

    text_parity = compute_text_parity(
        str(ref.get("canonical_text") or ref.get("content") or ""),
        str(cand.get("canonical_text") or cand.get("content") or ""),
    )

    kl_metrics: Dict[str, Any] = {
        "available": False,
        "aligned_steps": 0,
        "mean_kl": None,
        "max_kl": None,
        "mean_kl_prefix": None,
        "mean_jsd": None,
        "top1_matches": 0,
        "top1_agreement": None,
        "first_divergence_step": -1,
    }

    if both_lp:
        kl_metrics = compute_sequence_kl(ref["logprob_steps"], cand["logprob_steps"])
        kl_metrics["available"] = True

        mean_kl = kl_metrics["mean_kl"]
        top1_agr = kl_metrics["top1_agreement"]
        if mean_kl is not None and mean_kl > thresholds.max_mean_kl:
            failures.append(
                f"mean_kl={mean_kl:.5f} > max_mean_kl={thresholds.max_mean_kl:.5f}"
            )
        elif mean_kl is not None and mean_kl > 0.01:
            warnings.append(f"elevated mean_kl={mean_kl:.5f} (>0.01 nats)")

        if top1_agr is not None and top1_agr < thresholds.min_top1_agreement:
            failures.append(
                f"top1_agreement={top1_agr:.4f} < min_top1_agreement={thresholds.min_top1_agreement:.4f}"
            )
    else:
        if ref_has_lp != cand_has_lp:
            warnings.append(
                "logprobs present on only one side; falling back to greedy token-match parity"
            )
        tok_match = text_parity["token_match_rate"]
        if tok_match < thresholds.min_token_match:
            failures.append(
                f"token_match_rate={tok_match:.4f} < min_token_match={thresholds.min_token_match:.4f}"
            )

    # Tool-call boundary & schema parity check
    tool_cmp: Optional[Dict[str, Any]] = None
    if probe_name == "tool_call_190" or ref.get("tool_calls") or cand.get("tool_calls"):
        ref_tcs = normalize_tool_calls(ref.get("tool_calls") or [])
        cand_tcs = normalize_tool_calls(cand.get("tool_calls") or [])
        ref_names = [t["name"] for t in ref_tcs]
        cand_names = [t["name"] for t in cand_tcs]
        ref_args = [t["canonical_args"] for t in ref_tcs]
        cand_args = [t["canonical_args"] for t in cand_tcs]

        name_match = (ref_names == cand_names)
        args_match = (ref_args == cand_args)
        boundary_parity = bool(ref_tcs) == bool(cand_tcs) and name_match and args_match

        margin_cmp: Dict[str, Any] = {"available": False, "ref_margin": None, "cand_margin": None, "delta": None}
        if both_lp:
            ref_m = compute_tool_call_boundary_margin(ref["logprob_steps"])
            b_step = ref_m.get("boundary_step")
            cand_m = compute_tool_call_boundary_margin(cand["logprob_steps"], boundary_step_override=b_step)
            r_val = ref_m.get("margin")
            c_val = cand_m.get("margin")
            margin_cmp = {
                "available": True,
                "boundary_step": b_step,
                "ref_margin": r_val,
                "cand_margin": c_val,
                "delta": (c_val - r_val) if (r_val is not None and c_val is not None) else None,
            }
            if r_val is not None:
                if c_val is None:
                    failures.append("tool_call_margin: <tool_call> disappeared from candidate top_logprobs")
                else:
                    drop = r_val - c_val
                    if drop > thresholds.max_tool_margin_drop:
                        failures.append(
                            f"tool_call_margin drop={drop:.4f} > max_tool_margin_drop={thresholds.max_tool_margin_drop:.4f}"
                        )
                    if r_val >= thresholds.min_tool_margin and c_val < thresholds.min_tool_margin:
                        failures.append(
                            f"tool_call_margin={c_val:.4f} < min_tool_margin={thresholds.min_tool_margin:.4f}"
                        )

        if thresholds.require_tool_parity and ref_tcs and not boundary_parity:
            failures.append(
                f"tool_call parity mismatch: ref={ref_names}/{ref_args} vs cand={cand_names}/{cand_args}"
            )

        tool_cmp = {
            "ref_tool_calls": ref_tcs,
            "cand_tool_calls": cand_tcs,
            "name_match": name_match,
            "args_match": args_match,
            "boundary_parity": boundary_parity,
            "logit_margin": margin_cmp,
        }

    # Long-context 7.5K sparse-indexer needle recall check
    needle_cmp: Optional[Dict[str, Any]] = None
    ref_ne = ref.get("needle_eval")
    cand_ne = cand.get("needle_eval")
    if isinstance(cand_ne, dict) and cand_ne.get("total", 0) > 0:
        ref_rec = float(ref_ne["recall"]) if isinstance(ref_ne, dict) and ref_ne.get("recall") is not None else 1.0
        cand_rec = float(cand_ne["recall"])
        required_rec = (
            thresholds.min_needle_recall
            if thresholds.strict_needle_recall
            else min(thresholds.min_needle_recall, ref_rec)
        )
        if cand_rec < required_rec - 1e-9:
            failures.append(
                f"needle_recall={cand_rec:.2f} < required={required_rec:.2f} (missing={cand_ne.get('missing', [])})"
            )
        needle_cmp = {
            "ref_recall": ref_rec,
            "cand_recall": cand_rec,
            "required_recall": required_rec,
            "missing": cand_ne.get("missing", []),
        }

    return {
        "probe": probe_name,
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "kl": kl_metrics,
        "text_parity": text_parity,
        "tool_call": tool_cmp,
        "needle": needle_cmp,
        "perf": {
            "ref_prompt_tokens": ref.get("prompt_tokens", 0),
            "cand_prompt_tokens": cand.get("prompt_tokens", 0),
            "ref_prefill_tps": ref.get("prefill_tok_per_sec", 0.0),
            "cand_prefill_tps": cand.get("prefill_tok_per_sec", 0.0),
            "ref_decode_tps": ref.get("decode_tok_per_sec", 0.0),
            "cand_decode_tps": cand.get("decode_tok_per_sec", 0.0),
        },
    }


def compare_baselines(
    baseline_doc: Dict[str, Any],
    candidate_doc: Dict[str, Any],
    thresholds: GateThresholds,
) -> Dict[str, Any]:
    """Compare full baseline and candidate run documents across all shared probes."""
    ref_by_name = {p["probe"]: p for p in baseline_doc.get("probes", [])}
    cand_by_name = {p["probe"]: p for p in candidate_doc.get("probes", [])}

    shared = [name for name in ref_by_name if name in cand_by_name]
    if not shared:
        raise ValueError("No overlapping probes found between baseline and candidate.")

    probe_reports = [
        compare_probe_results(ref_by_name[name], cand_by_name[name], thresholds)
        for name in shared
    ]

    overall_passed = all(r["passed"] for r in probe_reports)
    any_logprobs = any(r["kl"]["available"] for r in probe_reports)

    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_label": baseline_doc.get("label", ""),
        "candidate_label": candidate_doc.get("label", ""),
        "passed": overall_passed,
        "logprobs_mode": any_logprobs,
        "thresholds": {
            "max_mean_kl": thresholds.max_mean_kl,
            "min_top1_agreement": thresholds.min_top1_agreement,
            "min_token_match": thresholds.min_token_match,
            "max_tool_margin_drop": thresholds.max_tool_margin_drop,
            "min_tool_margin": thresholds.min_tool_margin,
            "min_needle_recall": thresholds.min_needle_recall,
            "require_tool_parity": thresholds.require_tool_parity,
        },
        "probes": probe_reports,
    }


def format_report_table(report: Dict[str, Any]) -> str:
    """Render a concise human-readable summary table for terminal & CI logs."""
    lines: List[str] = []
    status = "PASS" if report["passed"] else "FAIL"
    mode_tag = "EXACT-KL (logprobs)" if report["logprobs_mode"] else "PARITY-FALLBACK (no logprobs)"
    lines.append("=" * 88)
    lines.append(
        f"Glacier.Strix KL Quality Gate: [{status}] | Mode: {mode_tag} | "
        f"Baseline='{report.get('baseline_label') or 'ref'}' vs Candidate='{report.get('candidate_label') or 'cand'}'"
    )
    lines.append("=" * 88)
    lines.append(
        f"{'Probe':<18} {'Status':<6} {'MeanKL':>9} {'Top1/Match':>11} "
        f"{'ToolMargin/Par':>16} {'Needles':>8} {'Prefill/Dec (t/s)':>18}"
    )
    lines.append("-" * 88)

    for p in report["probes"]:
        st = "PASS" if p["passed"] else "FAIL"
        kl = p["kl"]
        tp = p["text_parity"]
        kl_s = f"{kl['mean_kl']:.5f}" if kl["available"] and kl["mean_kl"] is not None else "n/a"
        if kl["available"] and kl["top1_agreement"] is not None:
            agr_s = f"{100.0 * kl['top1_agreement']:6.2f}% t1"
        else:
            agr_s = f"{100.0 * tp['token_match_rate']:6.2f}% tm"

        tc = p.get("tool_call")
        if tc is not None:
            lm = tc.get("logit_margin") or {}
            if lm.get("available") and lm.get("cand_margin") is not None:
                delta_s = f"({lm['delta']:+.2f})" if lm.get("delta") is not None else ""
                tc_s = f"{lm['cand_margin']:.2f}{delta_s}"
            else:
                tc_s = "OK" if tc["boundary_parity"] else "MISMATCH"
        else:
            tc_s = "-"

        nd = p.get("needle")
        nd_s = f"{int(round(nd['cand_recall'] * 100)):3d}%" if nd is not None else "-"

        pf = p["perf"]
        perf_s = f"{pf['cand_prefill_tps']:.0f} / {pf['cand_decode_tps']:.1f}"
        lines.append(
            f"{p['probe']:<18} {st:<6} {kl_s:>9} {agr_s:>11} {tc_s:>16} {nd_s:>8} {perf_s:>18}"
        )
        for w in p.get("warnings", []):
            lines.append(f"  [WARN] {w}")
        for f in p.get("failures", []):
            lines.append(f"  [FAIL] {f}")

    lines.append("-" * 88)
    if not report["logprobs_mode"]:
        lines.append(
            "NOTE: Server/backend did not return `logprobs`. Exact KL-divergence & <tool_call> logit margin "
            "require `top_logprobs` support in strix_server.cpp; parity + tool-schema + 7.5K needle gates were evaluated."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _resolve_backend(args: argparse.Namespace) -> str:
    if args.backend != "auto":
        return args.backend
    if args.url:
        return "http"
    if args.strix_bench:
        return "strix-bench"
    raise ValueError("Specify --url <http://host:port> or --strix-bench <path/to/strix-bench>.")


def _execute_suite(args: argparse.Namespace, probes: List[ProbeSpec]) -> Dict[str, Any]:
    backend = _resolve_backend(args)
    results: List[Dict[str, Any]] = []
    strix_extra = shlex.split(args.strix_args) if args.strix_args else []

    for probe in probes:
        if backend == "http":
            if not args.url:
                raise ValueError("--url is required when --backend http")
            res = run_probe_http(
                probe=probe,
                base_url=args.url,
                endpoint=args.endpoint,
                model=args.model,
                max_tokens=args.max_tokens,
                request_logprobs=(not args.no_logprobs),
                top_logprobs=args.top_logprobs,
                timeout=args.timeout,
            )
        else:
            if not args.strix_bench:
                raise ValueError("--strix-bench is required when --backend strix-bench")
            res = run_probe_strix_bench(
                probe=probe,
                strix_bench_bin=args.strix_bench,
                strix_args=strix_extra,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
        results.append(res)

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": args.label or "",
        "backend": backend,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "long_target_tokens": args.long_target_tokens,
        "probes": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Glacier.Strix KL-Divergence & Parity Quality Gate (Qwen4-35B-A3B)"
    )
    p.add_argument("--mode", choices=["record", "compare"], required=True)
    p.add_argument("--backend", choices=["auto", "http", "strix-bench"], default="auto")
    p.add_argument("--url", default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8086)")
    p.add_argument("--endpoint", choices=["chat", "completions"], default="chat")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--strix-bench", default="", help="Path to strix-bench binary")
    p.add_argument("--strix-args", default="", help="Extra args string for strix-bench (quoted)")
    p.add_argument(
        "--probes",
        default="all",
        help=f"Comma-separated probe names or 'all' ({','.join(ALL_PROBE_NAMES)})",
    )
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--long-target-tokens", type=int, default=7600)
    p.add_argument("--top-logprobs", type=int, default=20)
    p.add_argument("--no-logprobs", action="store_true", help="Do not request logprobs in HTTP payload")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--label", default="", help="Optional label for this baseline/candidate run")
    p.add_argument("--baseline", default="", help="Baseline JSON path (required for --mode compare)")
    p.add_argument("--output", default="", help="Output JSON path (required for --mode record; optional report path for compare)")

    # Regression gate thresholds
    p.add_argument("--max-mean-kl", type=float, default=0.05)
    p.add_argument("--min-top1-agreement", type=float, default=0.95)
    p.add_argument("--min-token-match", type=float, default=0.90)
    p.add_argument("--max-tool-margin-drop", type=float, default=1.0)
    p.add_argument("--min-tool-margin", type=float, default=0.0)
    p.add_argument("--min-needle-recall", type=float, default=1.0)
    p.add_argument("--strict-needle-recall", action="store_true")
    p.add_argument("--allow-tool-drift", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    probe_names = list(ALL_PROBE_NAMES) if args.probes.strip().lower() == "all" else [
        x.strip() for x in args.probes.split(",") if x.strip()
    ]

    try:
        probes = build_probe_suite(probe_names, long_target_tokens=args.long_target_tokens)
        if args.mode == "record":
            if not args.output:
                raise ValueError("--output <baseline.json> is required for --mode record")
            doc = _execute_suite(args, probes)
            out_dir = os.path.dirname(os.path.abspath(args.output))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2)
            lp_count = sum(1 for pr in doc["probes"] if pr.get("logprobs_available"))
            print(
                f"[kl_quality_gate] Recorded baseline '{args.label or 'ref'}' "
                f"({len(doc['probes'])} probes, logprobs={lp_count}/{len(doc['probes'])}) -> {args.output}"
            )
            if lp_count == 0 and doc["backend"].startswith("http"):
                print(
                    "[kl_quality_gate] NOTE: Server omitted `logprobs`; baseline saved in parity + tool-boundary + 7.5K needle mode."
                )
            return 0

        # --mode compare
        if not args.baseline:
            raise ValueError("--baseline <baseline.json> is required for --mode compare")
        with open(args.baseline, "r", encoding="utf-8") as f:
            baseline_doc = json.load(f)

        # Match baseline's long_target_tokens if user did not explicitly override
        cand_doc = _execute_suite(args, probes)
        thresholds = GateThresholds(
            max_mean_kl=args.max_mean_kl,
            min_top1_agreement=args.min_top1_agreement,
            min_token_match=args.min_token_match,
            max_tool_margin_drop=args.max_tool_margin_drop,
            min_tool_margin=args.min_tool_margin,
            min_needle_recall=args.min_needle_recall,
            require_tool_parity=(not args.allow_tool_drift),
            strict_needle_recall=args.strict_needle_recall,
        )
        report = compare_baselines(baseline_doc, cand_doc, thresholds)
        print(format_report_table(report))

        if args.output:
            out_dir = os.path.dirname(os.path.abspath(args.output))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)

        return 0 if report["passed"] else 2
    except Exception as exc:
        print(f"[kl_quality_gate] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
