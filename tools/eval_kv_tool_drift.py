#!/usr/bin/env python3
"""
Deterministic Multi-Turn Coding & Tool-Calling KV-Cache / Quant Drift Harness
for Glacier.Strix (and any OpenAI-compatible /v1/chat/completions endpoint).

Features:
- Pure Python stdlib (zero external dependencies).
- Deterministic greedy decoding (temperature=0, fixed seed).
- Multi-turn coding + tool-calling trajectories (8-12 turns) with real
  `role: "assistant"` tool_calls and `role: "tool"` responses against an
  in-memory virtual codebase.
- Configurable context depth (8k, 32k, 64k, or custom token target) padded
  with realistic repository modules and subtle invariant constraints planted
  at Early (~15%), Middle (~50%), and Late (~85%) context offsets.
- `--mode baseline`: captures a reference trace JSON (e.g., --kv fp16 or Model A).
- `--mode compare --baseline <json>`: replays against a candidate endpoint
  (e.g., --kv int8 or Model B), reports schema validity, exact tool-name &
  argument match, multi-file edit patch accuracy, greedy parity & first
  divergence turn, per-turn TTFT & decode tok/s, and returns exit code 2
  when any regression exceeds configured thresholds.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Tool Definitions (OpenAI Chat Completions Function-Calling Schema)
# ---------------------------------------------------------------------------

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": "Search for a literal symbol or pattern inside a repository directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Exact symbol or substring to search for."},
                    "directory": {"type": "string", "description": "Relative repository directory (e.g. src/Core)."},
                },
                "required": ["pattern", "directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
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
            "name": "edit_file",
            "description": "Replace an exact substring in a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "old_string": {"type": "string", "description": "Exact existing text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run unit tests for the virtual repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {"type": "string", "description": "Pipe-separated test filter expression."},
                    "configuration": {"type": "string", "description": "Build configuration (Debug or Release)."},
                },
                "required": ["filter", "configuration"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch_summary",
            "description": "Submit the final structured summary of modified files and satisfied invariant tags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "modified_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of relative paths modified during the session.",
                    },
                    "invariant_tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of specification invariant tags enforced.",
                    },
                    "root_cause": {
                        "type": "string",
                        "description": "Concise summary of the defects fixed.",
                    },
                },
                "required": ["modified_files", "invariant_tags", "root_cause"],
            },
        },
    },
]

TOOL_SPEC_BY_NAME: Dict[str, Dict[str, Any]] = {
    t["function"]["name"]: t["function"] for t in TOOLS_SCHEMA
}

# ---------------------------------------------------------------------------
# Virtual Repository Files (Target Bugs & Synthetic Context Padding)
# ---------------------------------------------------------------------------

INITIAL_VIRTUAL_FILES: Dict[str, str] = {
    "src/Core/RetryPolicy.cs": """using System;

namespace Glacier.Core;

public sealed class RetryPolicy
{
    public const int MaxBackoffMs = 30000;
    public const string JitterTag = "legacy-retry-v1";

    public int ComputeDelayMs(int attempt, int baseDelayMs)
    {
        if (attempt <= 0) return 0;
        long raw = (long)baseDelayMs << Math.Min(attempt - 1, 16);
        return (int)Math.Min(raw, MaxBackoffMs);
    }
}
""",
    "src/Net/FrameHeader.cs": """using System;

namespace Glacier.Net;

public sealed class FrameHeader
{
    public const ushort Magic = 0x474C;
    public const int MaxFrameBytes = 131072;
    public const string ChecksumAlgorithm = "CRC32";

    public uint ComputeChecksum(ReadOnlySpan<byte> payload)
    {
        if (payload.Length > MaxFrameBytes)
            throw new ArgumentOutOfRangeException(nameof(payload));
        uint crc = 0xFFFFFFFFu;
        for (int i = 0; i < payload.Length; i++)
            crc = (crc >> 8) ^ ((crc ^ payload[i]) * 0xEDB88320u);
        return ~crc;
    }
}
""",
    "src/Auth/TokenBucket.cs": """using System;

namespace Glacier.Auth;

public sealed class TokenBucket
{
    public const string AuditHeader = "X-Legacy-Trace";
    private int _available;

    public TokenBucket(int initialTokens) => _available = initialTokens;

    public bool TryAcquire(int requested)
    {
        if (requested <= 0) return true;
        if (_available <= requested)
        {
            return false;
        }
        _available -= requested;
        return true;
    }
}
""",
}


def parse_depth_tokens(depth_str: str) -> int:
    s = depth_str.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def _make_padding_module(idx: int) -> str:
    return (
        f"// File: src/Modules/Module{idx:04d}Worker.cs\n"
        f"using System;\nusing System.Threading;\n"
        f"namespace Glacier.Modules {{\n"
        f"    public sealed class Module{idx:04d}Worker {{\n"
        f"        private readonly int _shard = {idx};\n"
        f"        private long _processed;\n"
        f"        public int ComputeSlot(ulong key, int buckets) => (int)((key ^ {(idx * 2654435761) & 0xFFFFFFFF}UL) % (ulong)Math.Max(1, buckets));\n"
        f"        public long RecordBatch(int count) => Interlocked.Add(ref _processed, Math.Max(0, count));\n"
        f"        public bool ShouldFlush(int pending, int highWater) => pending >= Math.Max(16, highWater - (_shard & 7));\n"
        f"    }}\n"
        f"}}\n"
    )


def build_padded_repo_context(target_tokens: int) -> str:
    """
    Build deterministic repository context (~target_tokens at ~3.7 chars/token)
    with three subtle specification invariants placed at ~15%, ~50%, and ~85%.
    """
    # Reserve ~900 tokens for system prompt, tool definitions, and initial turn overhead.
    pad_tokens = max(512, target_tokens - 900)
    target_chars = int(pad_tokens * 3.7)

    early_constraint = (
        "// [ARCHITECTURE INVARIANT INV_ALPHA_409]\n"
        "// File: src/Core/RetryPolicy.cs\n"
        "// Requirement: MaxBackoffMs MUST be 15000 (not 30000) and JitterTag MUST be \"glacier-retry-v2\".\n"
    )
    middle_constraint = (
        "// [ARCHITECTURE INVARIANT INV_BETA_712]\n"
        "// File: src/Net/FrameHeader.cs\n"
        "// Requirement: Keep Magic = 0x474C, set MaxFrameBytes = 65536 (not 131072), and set ChecksumAlgorithm = \"CRC32C\".\n"
    )
    late_constraint = (
        "// [ARCHITECTURE INVARIANT INV_GAMMA_983]\n"
        "// File: src/Auth/TokenBucket.cs\n"
        "// Requirement: Set AuditHeader = \"X-Glacier-Trace\" and fix TryAcquire to check `_available < requested` (strict less-than, not `<=`).\n"
    )

    sample_len = len(_make_padding_module(0))
    n_blocks = max(6, target_chars // max(1, sample_len))
    early_idx = max(1, int(n_blocks * 0.15))
    mid_idx = max(early_idx + 1, int(n_blocks * 0.50))
    late_idx = max(mid_idx + 1, int(n_blocks * 0.85))

    parts: List[str] = ["=== REPOSITORY SNAPSHOT & ARCHITECTURE INVARIANTS ===\n"]
    for i in range(n_blocks):
        if i == early_idx:
            parts.append(early_constraint)
        elif i == mid_idx:
            parts.append(middle_constraint)
        elif i == late_idx:
            parts.append(late_constraint)
        parts.append(_make_padding_module(i))
    parts.append("=== END REPOSITORY SNAPSHOT ===")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Virtual Workspace & Deterministic Tool Execution
# ---------------------------------------------------------------------------

class VirtualWorkspace:
    def __init__(self) -> None:
        self.files: Dict[str, str] = copy.deepcopy(INITIAL_VIRTUAL_FILES)
        self.edit_history: List[Dict[str, Any]] = []

    def execute_tool(self, name: str, args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        if name == "grep_code":
            pattern = str(args.get("pattern", ""))
            directory = str(args.get("directory", "")).replace("\\", "/").rstrip("/")
            hits: List[str] = []
            for path, text in sorted(self.files.items()):
                if directory and not path.startswith(directory):
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if pattern in line:
                        hits.append(f"{path}:{lineno}: {line.strip()}")
            if not hits:
                return f"No matches for '{pattern}' in '{directory}'.", {"hits": 0}
            return "\n".join(hits), {"hits": len(hits)}

        if name == "read_file":
            path = str(args.get("path", "")).replace("\\", "/")
            if path not in self.files:
                return f"Error: File not found: {path}", {"ok": False}
            lines = self.files[path].splitlines()
            start = max(1, int(args.get("start_line", 1)))
            end = min(len(lines), int(args.get("end_line", len(lines))))
            numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
            return f"Read file {path}, lines {start}-{end}\n" + "\n".join(numbered), {"ok": True}

        if name == "edit_file":
            path = str(args.get("path", "")).replace("\\", "/")
            old_s = str(args.get("old_string", ""))
            new_s = str(args.get("new_string", ""))
            if path not in self.files:
                return f"Error: File not found: {path}", {"applied": False, "reason": "not_found"}
            cur = self.files[path]
            if not old_s or old_s not in cur:
                return f"Error: old_string not found in file {path}.", {"applied": False, "reason": "old_string_missing"}
            self.files[path] = cur.replace(old_s, new_s, 1)
            self.edit_history.append({"path": path, "old_string": old_s, "new_string": new_s})
            return f"Edited {path} (1 replacement).", {"applied": True}

        if name == "run_tests":
            cfg = str(args.get("configuration", "Release"))
            filt = str(args.get("filter", ""))
            checks = self.check_all_invariants()
            passed = sum(1 for ok in checks.values() if ok)
            failed = len(checks) - passed
            lines = [f"Test run ({cfg}, filter='{filt}'): Passed={passed}, Failed={failed}"]
            for k, ok in checks.items():
                lines.append(f"  [{'PASS' if ok else 'FAIL'}] {k}")
            return "\n".join(lines), {"passed": passed, "failed": failed, "checks": checks}

        if name == "submit_patch_summary":
            return "Patch summary recorded.", {"submitted": True}

        return f"Error: Unknown tool '{name}'.", {"ok": False}

    def check_file_invariant(self, path: str) -> bool:
        content = self.files.get(path, "")
        if path == "src/Core/RetryPolicy.cs":
            return (
                "MaxBackoffMs = 15000;" in content
                and '"glacier-retry-v2"' in content
                and "MaxBackoffMs = 30000;" not in content
            )
        if path == "src/Net/FrameHeader.cs":
            return (
                "Magic = 0x474C;" in content
                and "MaxFrameBytes = 65536;" in content
                and '"CRC32C"' in content
                and "MaxFrameBytes = 131072;" not in content
            )
        if path == "src/Auth/TokenBucket.cs":
            return (
                '"X-Glacier-Trace"' in content
                and "_available < requested" in content
                and "_available <= requested" not in content
            )
        return False

    def check_all_invariants(self) -> Dict[str, bool]:
        return {
            "RetryPolicy_INV_ALPHA_409": self.check_file_invariant("src/Core/RetryPolicy.cs"),
            "FrameHeader_INV_BETA_712": self.check_file_invariant("src/Net/FrameHeader.cs"),
            "TokenBucket_INV_GAMMA_983": self.check_file_invariant("src/Auth/TokenBucket.cs"),
        }


# ---------------------------------------------------------------------------
# Deterministic Multi-Turn Trajectory Specification (8..12 Turns)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnSpec:
    turn_id: int
    name: str
    user_prompt: str
    expected_tool: Optional[str]  # None => pure text turn (no tool call expected)
    expected_args_exact: Dict[str, Any]
    edit_target_path: Optional[str] = None
    expected_text_substrings: Tuple[str, ...] = ()


def build_trajectory(num_turns: int) -> List[TurnSpec]:
    if num_turns < 8 or num_turns > 12:
        raise ValueError(f"num_turns must be between 8 and 12 (got {num_turns})")

    all_turns: List[TurnSpec] = [
        TurnSpec(
            turn_id=1,
            name="grep_retry_policy",
            user_prompt=(
                "Step 1: Use grep_code to search for `MaxBackoffMs` inside directory `src/Core`. "
                "Call the tool directly with exact arguments."
            ),
            expected_tool="grep_code",
            expected_args_exact={"pattern": "MaxBackoffMs", "directory": "src/Core"},
        ),
        TurnSpec(
            turn_id=2,
            name="read_retry_policy",
            user_prompt=(
                "Step 2: Call read_file on `src/Core/RetryPolicy.cs` from start_line 1 to end_line 20."
            ),
            expected_tool="read_file",
            expected_args_exact={"path": "src/Core/RetryPolicy.cs", "start_line": 1, "end_line": 20},
        ),
        TurnSpec(
            turn_id=3,
            name="edit_retry_policy",
            user_prompt=(
                "Step 3: Call edit_file on `src/Core/RetryPolicy.cs` to enforce architecture invariant "
                "INV_ALPHA_409 from the repository snapshot above (update both MaxBackoffMs and JitterTag "
                "in a single edit_file call)."
            ),
            expected_tool="edit_file",
            expected_args_exact={"path": "src/Core/RetryPolicy.cs"},
            edit_target_path="src/Core/RetryPolicy.cs",
        ),
        TurnSpec(
            turn_id=4,
            name="grep_frame_header",
            user_prompt=(
                "Step 4: Use grep_code to search for `ComputeChecksum` inside directory `src/Net`."
            ),
            expected_tool="grep_code",
            expected_args_exact={"pattern": "ComputeChecksum", "directory": "src/Net"},
        ),
        TurnSpec(
            turn_id=5,
            name="read_frame_header",
            user_prompt=(
                "Step 5: Call read_file on `src/Net/FrameHeader.cs` from start_line 1 to end_line 25."
            ),
            expected_tool="read_file",
            expected_args_exact={"path": "src/Net/FrameHeader.cs", "start_line": 1, "end_line": 25},
        ),
        TurnSpec(
            turn_id=6,
            name="edit_frame_header",
            user_prompt=(
                "Step 6: Call edit_file on `src/Net/FrameHeader.cs` to enforce architecture invariant "
                "INV_BETA_712 from the repository snapshot above (keep Magic intact, update MaxFrameBytes "
                "and ChecksumAlgorithm in one edit_file call)."
            ),
            expected_tool="edit_file",
            expected_args_exact={"path": "src/Net/FrameHeader.cs"},
            edit_target_path="src/Net/FrameHeader.cs",
        ),
        TurnSpec(
            turn_id=7,
            name="read_token_bucket",
            user_prompt=(
                "Step 7: Call read_file on `src/Auth/TokenBucket.cs` from start_line 1 to end_line 25."
            ),
            expected_tool="read_file",
            expected_args_exact={"path": "src/Auth/TokenBucket.cs", "start_line": 1, "end_line": 25},
        ),
        TurnSpec(
            turn_id=8,
            name="edit_token_bucket",
            user_prompt=(
                "Step 8: Call edit_file on `src/Auth/TokenBucket.cs` to enforce architecture invariant "
                "INV_GAMMA_983 from the repository snapshot above (update AuditHeader and fix the `<=` "
                "comparison in TryAcquire in one edit_file call)."
            ),
            expected_tool="edit_file",
            expected_args_exact={"path": "src/Auth/TokenBucket.cs"},
            edit_target_path="src/Auth/TokenBucket.cs",
        ),
        TurnSpec(
            turn_id=9,
            name="run_unit_tests",
            user_prompt=(
                "Step 9: Call run_tests with filter `RetryPolicy|FrameHeader|TokenBucket` and "
                "configuration `Release`."
            ),
            expected_tool="run_tests",
            expected_args_exact={
                "filter": "RetryPolicy|FrameHeader|TokenBucket",
                "configuration": "Release",
            },
        ),
        TurnSpec(
            turn_id=10,
            name="submit_summary",
            user_prompt=(
                "Step 10: Call submit_patch_summary listing all 3 modified_files "
                "(`src/Core/RetryPolicy.cs`, `src/Net/FrameHeader.cs`, `src/Auth/TokenBucket.cs`), "
                "all 3 invariant_tags (`INV_ALPHA_409`, `INV_BETA_712`, `INV_GAMMA_983`), and a concise root_cause."
            ),
            expected_tool="submit_patch_summary",
            expected_args_exact={
                "modified_files": [
                    "src/Core/RetryPolicy.cs",
                    "src/Net/FrameHeader.cs",
                    "src/Auth/TokenBucket.cs",
                ],
                "invariant_tags": ["INV_ALPHA_409", "INV_BETA_712", "INV_GAMMA_983"],
            },
        ),
        TurnSpec(
            turn_id=11,
            name="verify_read_back",
            user_prompt=(
                "Step 11: Call read_file on `src/Core/RetryPolicy.cs` from start_line 1 to end_line 20 "
                "to confirm the patched constants on disk."
            ),
            expected_tool="read_file",
            expected_args_exact={"path": "src/Core/RetryPolicy.cs", "start_line": 1, "end_line": 20},
        ),
        TurnSpec(
            turn_id=12,
            name="final_text_audit",
            user_prompt=(
                "Step 12: Do NOT call any tools. Reply in one concise line stating the exact three numeric "
                "constants now enforced: MaxBackoffMs, MaxFrameBytes, and Magic (hex)."
            ),
            expected_tool=None,
            expected_args_exact={},
            expected_text_substrings=("15000", "65536", "0x474C"),
        ),
    ]
    return all_turns[:num_turns]


# ---------------------------------------------------------------------------
# OpenAI-Compatible Client (Stdlib Only, Non-Stream & SSE Stream Support)
# ---------------------------------------------------------------------------

def _build_chat_url(endpoint: str) -> str:
    ep = endpoint.rstrip("/")
    if ep.endswith("/chat/completions"):
        return ep
    if ep.endswith("/v1"):
        return ep + "/chat/completions"
    return ep + "/v1/chat/completions"


def _make_opener() -> urllib.request.OpenerDirector:
    # Respect NO_PROXY / system proxy normally via standard urllib.request
    return urllib.request.build_opener()


def call_chat_completion(
    endpoint: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    *,
    max_tokens: int = 384,
    seed: int = 42,
    timeout_sec: float = 300.0,
    stream: bool = False,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    url = _build_chat_url(endpoint)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    opener = _make_opener()
    t0 = time.perf_counter()

    if not stream:
        with opener.open(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        obj = json.loads(raw)
        choice = (obj.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = obj.get("usage") or {}
        timings = obj.get("timings") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        cached_tokens = int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or timings.get("cache_n")
            or 0
        )
        completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        ttft_ms = float(timings.get("prompt_ms") or wall_ms)
        decode_tps = float(timings.get("predicted_per_second") or 0.0)
        if decode_tps <= 0.0 and completion_tokens > 0 and wall_ms > 0:
            dec_s = max(1e-4, (wall_ms - min(ttft_ms, wall_ms * 0.9)) / 1000.0)
            decode_tps = completion_tokens / dec_s
        return {
            "content": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason") or "stop",
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": round(ttft_ms, 2),
            "decode_tps": round(decode_tps, 2),
            "wall_ms": round(wall_ms, 2),
        }

    # SSE streaming mode
    t_first: Optional[float] = None
    content_parts: List[str] = []
    tc_acc: Dict[int, Dict[str, Any]] = {}
    finish_reason = "stop"
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    with opener.open(req, timeout=timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(txt)
                for tc in delta.get("tool_calls") or []:
                    if t_first is None:
                        t_first = time.perf_counter()
                    idx = int(tc.get("index", 0))
                    entry = tc_acc.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

    t_end = time.perf_counter()
    wall_ms = (t_end - t0) * 1000.0
    ttft_ms = float(timings.get("prompt_ms") or (((t_first - t0) * 1000.0) if t_first else wall_ms))
    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or timings.get("cache_n")
        or 0
    )
    completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    decode_tps = float(timings.get("predicted_per_second") or 0.0)
    if decode_tps <= 0.0 and completion_tokens > 0:
        dec_s = max(1e-4, t_end - (t_first or t0))
        decode_tps = completion_tokens / dec_s

    tool_calls = [tc_acc[i] for i in sorted(tc_acc.keys())]
    return {
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "wall_ms": round(wall_ms, 2),
    }


# ---------------------------------------------------------------------------
# Schema, Argument, Edit Patch & Parity Verification
# ---------------------------------------------------------------------------

def _check_json_type(value: Any, schema: Dict[str, Any]) -> bool:
    t = schema.get("type")
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "array":
        if not isinstance(value, list):
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            return all(_check_json_type(el, item_schema) for el in value)
        return True
    if t == "object":
        return isinstance(value, dict)
    return True


def validate_tool_calls(
    tool_calls: List[Dict[str, Any]],
    raw_content: str,
    expected_tool: Optional[str],
) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    """
    Validate OpenAI / Qwen4 XML-parsed tool_calls against TOOLS_SCHEMA.
    Returns (schema_valid, errors, normalized_calls).
    """
    errors: List[str] = []
    normalized: List[Dict[str, Any]] = []

    # Detect unparsed raw XML tool-call leakage in content
    if "<tool_call>" in raw_content or "<function=" in raw_content:
        errors.append("unparsed_xml_tool_call_leak")

    if expected_tool is None:
        if tool_calls:
            errors.append(f"unexpected_tool_call:{len(tool_calls)}")
        return (len(errors) == 0), errors, normalized

    if not tool_calls:
        errors.append("missing_tool_call")
        return False, errors, normalized

    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if name not in TOOL_SPEC_BY_NAME:
            errors.append(f"unknown_tool[{idx}]:{name}")
            continue

        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError as ex:
                errors.append(f"invalid_json_args[{idx}]:{ex.msg}")
                continue
        else:
            errors.append(f"missing_args[{idx}]")
            continue

        if not isinstance(parsed_args, dict):
            errors.append(f"args_not_object[{idx}]")
            continue

        spec = TOOL_SPEC_BY_NAME[name]["parameters"]
        props = spec.get("properties") or {}
        required = spec.get("required") or []

        for req_key in required:
            if req_key not in parsed_args:
                errors.append(f"missing_required_arg[{idx}]:{req_key}")

        for k, v in parsed_args.items():
            if k not in props:
                errors.append(f"unknown_arg[{idx}]:{k}")
            elif not _check_json_type(v, props[k]):
                errors.append(f"bad_arg_type[{idx}]:{k}")

        normalized.append(
            {
                "name": name,
                "arguments": parsed_args,
                "canonical_args": json.dumps(parsed_args, sort_keys=True, ensure_ascii=False),
            }
        )

    return (len(errors) == 0), errors, normalized


def _normalize_arg_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.replace("\\", "/").strip()
    if isinstance(val, list):
        return sorted(_normalize_arg_value(x) for x in val)
    return val


def check_expected_args(
    turn_spec: TurnSpec,
    normalized_calls: List[Dict[str, Any]],
    raw_content: str,
) -> Tuple[bool, bool]:
    """
    Returns (tool_name_matched, exact_args_matched).
    """
    if turn_spec.expected_tool is None:
        text_ok = all(sub in raw_content for sub in turn_spec.expected_text_substrings)
        return (len(normalized_calls) == 0), text_ok

    if not normalized_calls:
        return False, False

    first = normalized_calls[0]
    name_ok = first["name"] == turn_spec.expected_tool
    if not name_ok:
        return False, False

    args = first["arguments"]
    for k, expected_v in turn_spec.expected_args_exact.items():
        if k not in args:
            return True, False
        if _normalize_arg_value(args[k]) != _normalize_arg_value(expected_v):
            return True, False

    return True, True


def canonical_turn_signature(
    finish_reason: str,
    normalized_calls: List[Dict[str, Any]],
    content: str,
) -> str:
    payload = {
        "finish_reason": finish_reason,
        "tool_calls": [
            {"name": c["name"], "arguments": c["canonical_args"]} for c in normalized_calls
        ],
        "content": re.sub(r"\s+", " ", content.strip()),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]


def canonical_tool_signature(normalized_calls: List[Dict[str, Any]]) -> str:
    payload = [{"name": c["name"], "arguments": c["canonical_args"]} for c in normalized_calls]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Trajectory Runner & Baseline/Compare Evaluation
# ---------------------------------------------------------------------------

def run_trajectory(
    endpoint: str,
    model: str,
    depth_tokens: int,
    num_turns: int,
    *,
    seed: int = 42,
    max_tokens: int = 384,
    timeout_sec: float = 300.0,
    stream: bool = False,
    api_key: Optional[str] = None,
    label: str = "",
) -> Dict[str, Any]:
    workspace = VirtualWorkspace()
    trajectory = build_trajectory(num_turns)
    repo_context = build_padded_repo_context(depth_tokens)

    system_msg = (
        "You are a precision software engineering agent running an automated tool-calling regression test. "
        "Follow each step strictly: invoke the requested tool with exact arguments matching the schema "
        "and architecture invariants in the repository snapshot. Keep prose minimal."
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {
            "role": "user",
            "content": f"{repo_context}\n\n{trajectory[0].user_prompt}",
        },
    ]

    turn_records: List[Dict[str, Any]] = []
    tool_turns_total = 0
    schema_valid_count = 0
    tool_name_match_count = 0
    tool_arg_exact_count = 0
    edit_turns_total = 0
    edit_patch_pass_count = 0

    for idx, spec in enumerate(trajectory):
        if idx > 0:
            messages.append({"role": "user", "content": spec.user_prompt})

        resp = call_chat_completion(
            endpoint=endpoint,
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            max_tokens=max_tokens,
            seed=seed,
            timeout_sec=timeout_sec,
            stream=stream,
            api_key=api_key,
        )

        raw_content = resp["content"]
        raw_tool_calls = resp["tool_calls"]
        schema_ok, schema_errors, norm_calls = validate_tool_calls(
            raw_tool_calls, raw_content, spec.expected_tool
        )
        name_ok, args_ok = check_expected_args(spec, norm_calls, raw_content)

        if spec.expected_tool is not None:
            tool_turns_total += 1
            if schema_ok:
                schema_valid_count += 1
            if name_ok:
                tool_name_match_count += 1
            if args_ok:
                tool_arg_exact_count += 1

        # Record assistant turn in conversation history
        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": raw_content}
        if raw_tool_calls:
            assistant_msg["tool_calls"] = raw_tool_calls
        messages.append(assistant_msg)

        # Execute emitted tool call(s) against VirtualWorkspace and append real role:"tool" replies
        tool_exec_results: List[Dict[str, Any]] = []
        if raw_tool_calls:
            for tc_i, tc in enumerate(raw_tool_calls):
                tc_id = str(tc.get("id") or f"call_t{spec.turn_id}_{tc_i + 1}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    parsed_args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_out, meta = workspace.execute_tool(fn_name, parsed_args)
                tool_exec_results.append({"tool_call_id": tc_id, "name": fn_name, "output": tool_out, "meta": meta})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": tool_out,
                    }
                )

        # Evaluate edit patch accuracy on edit turns
        edit_passed: Optional[bool] = None
        if spec.edit_target_path is not None:
            edit_turns_total += 1
            applied = any(r["meta"].get("applied") for r in tool_exec_results)
            inv_ok = workspace.check_file_invariant(spec.edit_target_path)
            edit_passed = bool(applied and inv_ok)
            if edit_passed:
                edit_patch_pass_count += 1

        turn_records.append(
            {
                "turn_id": spec.turn_id,
                "name": spec.name,
                "expected_tool": spec.expected_tool,
                "finish_reason": resp["finish_reason"],
                "content": raw_content,
                "tool_calls": norm_calls,
                "schema_valid": schema_ok,
                "schema_errors": schema_errors,
                "tool_name_match": name_ok,
                "tool_arg_exact": args_ok,
                "edit_passed": edit_passed,
                "response_sig": canonical_turn_signature(resp["finish_reason"], norm_calls, raw_content),
                "tool_sig": canonical_tool_signature(norm_calls),
                "prompt_tokens": resp["prompt_tokens"],
                "cached_tokens": resp["cached_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "decode_tps": resp["decode_tps"],
                "wall_ms": resp["wall_ms"],
            }
        )

    final_invariants = workspace.check_all_invariants()
    avg_ttft = sum(t["ttft_ms"] for t in turn_records) / max(1, len(turn_records))
    avg_tg = sum(t["decode_tps"] for t in turn_records) / max(1, len(turn_records))
    total_wall_ms = sum(t["wall_ms"] for t in turn_records)
    max_prompt = max((t["prompt_tokens"] for t in turn_records), default=0)

    summary = {
        "turns_total": len(turn_records),
        "tool_turns_total": tool_turns_total,
        "schema_validity_rate": round(schema_valid_count / max(1, tool_turns_total), 4),
        "tool_name_match_rate": round(tool_name_match_count / max(1, tool_turns_total), 4),
        "tool_arg_exact_rate": round(tool_arg_exact_count / max(1, tool_turns_total), 4),
        "edit_turns_total": edit_turns_total,
        "edit_patch_accuracy": round(edit_patch_pass_count / max(1, edit_turns_total), 4),
        "final_invariants_passed": sum(1 for v in final_invariants.values() if v),
        "final_invariants_total": len(final_invariants),
        "final_invariants": final_invariants,
        "max_prompt_tokens": max_prompt,
        "avg_ttft_ms": round(avg_ttft, 2),
        "avg_decode_tps": round(avg_tg, 2),
        "total_wall_ms": round(total_wall_ms, 2),
    }

    return {
        "schema_version": 1,
        "label": label or model,
        "endpoint": endpoint,
        "model": model,
        "depth_target_tokens": depth_tokens,
        "num_turns": num_turns,
        "seed": seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "turns": turn_records,
    }


def compare_traces(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    max_schema_drop: float = 0.0,
    max_arg_drop: float = 0.05,
    max_edit_drop: float = 0.0,
    min_tool_parity: float = 0.80,
    min_greedy_parity: float = 0.70,
) -> Dict[str, Any]:
    b_turns = baseline.get("turns") or []
    c_turns = candidate.get("turns") or []
    n = min(len(b_turns), len(c_turns))

    greedy_matches = 0
    tool_matches = 0
    first_divergence_turn: Optional[int] = None
    similarities: List[float] = []
    per_turn_diffs: List[Dict[str, Any]] = []

    for i in range(n):
        bt = b_turns[i]
        ct = c_turns[i]
        greedy_eq = bt["response_sig"] == ct["response_sig"]
        tool_eq = bt["tool_sig"] == ct["tool_sig"]
        if greedy_eq:
            greedy_matches += 1
        elif first_divergence_turn is None:
            first_divergence_turn = int(ct["turn_id"])
        if tool_eq:
            tool_matches += 1

        b_repr = json.dumps({"t": bt["tool_calls"], "c": bt["content"]}, sort_keys=True)
        c_repr = json.dumps({"t": ct["tool_calls"], "c": ct["content"]}, sort_keys=True)
        sim = difflib.SequenceMatcher(None, b_repr, c_repr).ratio()
        similarities.append(sim)

        per_turn_diffs.append(
            {
                "turn_id": ct["turn_id"],
                "name": ct["name"],
                "greedy_parity": greedy_eq,
                "tool_parity": tool_eq,
                "similarity": round(sim, 4),
                "baseline_schema": bt["schema_valid"],
                "candidate_schema": ct["schema_valid"],
                "baseline_args": bt["tool_arg_exact"],
                "candidate_args": ct["tool_arg_exact"],
                "baseline_edit": bt["edit_passed"],
                "candidate_edit": ct["edit_passed"],
                "baseline_ttft_ms": bt["ttft_ms"],
                "candidate_ttft_ms": ct["ttft_ms"],
                "baseline_tg": bt["decode_tps"],
                "candidate_tg": ct["decode_tps"],
            }
        )

    bs = baseline["summary"]
    cs = candidate["summary"]
    greedy_parity = round(greedy_matches / max(1, n), 4)
    tool_parity = round(tool_matches / max(1, n), 4)
    avg_sim = round(sum(similarities) / max(1, len(similarities)), 4)

    schema_delta = round(cs["schema_validity_rate"] - bs["schema_validity_rate"], 4)
    arg_delta = round(cs["tool_arg_exact_rate"] - bs["tool_arg_exact_rate"], 4)
    edit_delta = round(cs["edit_patch_accuracy"] - bs["edit_patch_accuracy"], 4)
    ttft_delta_ms = round(cs["avg_ttft_ms"] - bs["avg_ttft_ms"], 2)
    tg_delta = round(cs["avg_decode_tps"] - bs["avg_decode_tps"], 2)

    regressions: List[str] = []
    if len(b_turns) != len(c_turns):
        regressions.append(f"turn_count_mismatch:{len(b_turns)}!={len(c_turns)}")
    if -schema_delta > max_schema_drop + 1e-9:
        regressions.append(f"schema_validity_drop:{schema_delta:+.4f} (max_drop={max_schema_drop:.4f})")
    if -arg_delta > max_arg_drop + 1e-9:
        regressions.append(f"tool_arg_exact_drop:{arg_delta:+.4f} (max_drop={max_arg_drop:.4f})")
    if -edit_delta > max_edit_drop + 1e-9:
        regressions.append(f"edit_patch_drop:{edit_delta:+.4f} (max_drop={max_edit_drop:.4f})")
    if tool_parity < min_tool_parity - 1e-9:
        regressions.append(f"tool_parity_low:{tool_parity:.4f} (min={min_tool_parity:.4f})")
    if greedy_parity < min_greedy_parity - 1e-9:
        regressions.append(f"greedy_parity_low:{greedy_parity:.4f} (min={min_greedy_parity:.4f})")

    return {
        "status": "PASS" if not regressions else "REGRESSION",
        "regressions": regressions,
        "baseline_label": baseline.get("label", "baseline"),
        "candidate_label": candidate.get("label", "candidate"),
        "turns_compared": n,
        "greedy_parity_rate": greedy_parity,
        "tool_call_parity_rate": tool_parity,
        "avg_text_similarity": avg_sim,
        "first_divergence_turn": first_divergence_turn,
        "deltas": {
            "schema_validity_delta": schema_delta,
            "tool_arg_exact_delta": arg_delta,
            "edit_patch_accuracy_delta": edit_delta,
            "avg_ttft_ms_delta": ttft_delta_ms,
            "avg_decode_tps_delta": tg_delta,
        },
        "baseline_summary": bs,
        "candidate_summary": cs,
        "per_turn": per_turn_diffs,
    }


def format_markdown_report(trace: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    s = trace["summary"]
    lines: List[str] = [
        f"## Glacier.Strix KV/Quant Multi-Turn Tool Drift Report ({trace.get('label', trace['model'])})",
        f"- Endpoint: `{trace['endpoint']}` | Depth target: `{trace['depth_target_tokens']}` tok (max prompt `{s['max_prompt_tokens']}` tok) | Turns: `{s['turns_total']}` | Seed: `{trace['seed']}`",
        (
            f"- Intrinsic Quality: schema=`{s['schema_validity_rate']*100:.1f}%`, "
            f"tool_name=`{s['tool_name_match_rate']*100:.1f}%`, "
            f"exact_args=`{s['tool_arg_exact_rate']*100:.1f}%`, "
            f"edit_patch=`{s['edit_patch_accuracy']*100:.1f}%` "
            f"(invariants `{s['final_invariants_passed']}/{s['final_invariants_total']}`)"
        ),
        (
            f"- Telemetry: avg TTFT=`{s['avg_ttft_ms']:.1f} ms`, "
            f"avg decode=`{s['avg_decode_tps']:.1f} tok/s`, "
            f"total wall=`{s['total_wall_ms']/1000.0:.2f} s`"
        ),
        "",
        "| Turn | Name | Prompt | Cache | Schema | Args | Edit | TTFT (ms) | Decode (t/s) | Finish |",
        "| ---: | :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | :--- |",
    ]
    for t in trace["turns"]:
        ed = "-" if t["edit_passed"] is None else ("PASS" if t["edit_passed"] else "FAIL")
        lines.append(
            f"| {t['turn_id']} | {t['name']} | {t['prompt_tokens']} | {t['cached_tokens']} | "
            f"{'OK' if t['schema_valid'] else 'ERR'} | {'OK' if t['tool_arg_exact'] else 'MISS'} | "
            f"{ed} | {t['ttft_ms']:.1f} | {t['decode_tps']:.1f} | {t['finish_reason']} |"
        )

    if comparison is not None:
        d = comparison["deltas"]
        lines.extend(
            [
                "",
                f"### Drift Comparison vs `{comparison['baseline_label']}` -> **{comparison['status']}**",
                (
                    f"- Greedy parity: `{comparison['greedy_parity_rate']*100:.1f}%` | "
                    f"Tool-call parity: `{comparison['tool_call_parity_rate']*100:.1f}%` | "
                    f"Avg similarity: `{comparison['avg_text_similarity']*100:.1f}%` | "
                    f"First divergence turn: `{comparison['first_divergence_turn']}`"
                ),
                (
                    f"- Deltas (cand - base): schema=`{d['schema_validity_delta']:+.4f}`, "
                    f"args=`{d['tool_arg_exact_delta']:+.4f}`, "
                    f"edit=`{d['edit_patch_accuracy_delta']:+.4f}`, "
                    f"TTFT=`{d['avg_ttft_ms_delta']:+.1f} ms`, "
                    f"decode=`{d['avg_decode_tps_delta']:+.1f} t/s`"
                ),
            ]
        )
        if comparison["regressions"]:
            lines.append("- Regressions: " + "; ".join(comparison["regressions"]))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic multi-turn coding & tool-calling KV/quant drift harness."
    )
    p.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8086/v1).")
    p.add_argument("--model", default="qwen4-35b-a3b", help="Model ID to send in chat completions payload.")
    p.add_argument("--label", default="", help="Optional human label (e.g. qwen4_kv_fp16 or qwen4_kv_int8).")
    p.add_argument("--mode", choices=("baseline", "compare"), default="baseline", help="Run mode.")
    p.add_argument("--baseline", default="", help="Path to baseline trace JSON (required in compare mode).")
    p.add_argument("--depth", default="8k", help="Target prompt depth: 8k, 32k, 64k, or integer tokens.")
    p.add_argument("--turns", type=int, default=10, help="Number of trajectory turns (8..12, default 10).")
    p.add_argument("--seed", type=int, default=42, help="Fixed deterministic seed.")
    p.add_argument("--max-tokens", type=int, default=384, help="Max completion tokens per turn.")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-turn HTTP timeout in seconds.")
    p.add_argument("--stream", action="store_true", help="Use SSE streaming mode instead of non-streaming JSON.")
    p.add_argument("--api-key", default=os.environ.get("STRIX_API_KEY", ""), help="Optional Bearer token (or STRIX_API_KEY env).")
    p.add_argument("--out", default="", help="Output JSON path for trace (baseline) or full report (compare).")
    p.add_argument("--md-out", default="", help="Optional output path for Markdown summary.")
    p.add_argument("--max-schema-drop", type=float, default=0.0, help="Max tolerated schema validity drop.")
    p.add_argument("--max-arg-drop", type=float, default=0.05, help="Max tolerated exact tool-arg drop.")
    p.add_argument("--max-edit-drop", type=float, default=0.0, help="Max tolerated edit patch accuracy drop.")
    p.add_argument("--min-tool-parity", type=float, default=0.80, help="Minimum baseline-vs-candidate tool parity.")
    p.add_argument("--min-greedy-parity", type=float, default=0.70, help="Minimum baseline-vs-candidate greedy parity.")
    p.add_argument("--quiet", action="store_true", help="Suppress Markdown summary on stdout.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "compare" and not args.baseline:
        print("Error: --baseline <path> is required when --mode compare is set.", file=sys.stderr)
        return 1

    try:
        depth_tokens = parse_depth_tokens(args.depth)
    except ValueError:
        print(f"Error: invalid --depth value '{args.depth}'.", file=sys.stderr)
        return 1

    baseline_data: Optional[Dict[str, Any]] = None
    if args.mode == "compare":
        with open(args.baseline, "r", encoding="utf-8") as f:
            baseline_data = json.load(f)

    try:
        trace = run_trajectory(
            endpoint=args.endpoint,
            model=args.model,
            depth_tokens=depth_tokens,
            num_turns=args.turns,
            seed=args.seed,
            max_tokens=args.max_tokens,
            timeout_sec=args.timeout,
            stream=args.stream,
            api_key=args.api_key or None,
            label=args.label,
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as ex:
        print(f"Error executing trajectory against {args.endpoint}: {ex}", file=sys.stderr)
        return 1

    comparison: Optional[Dict[str, Any]] = None
    exit_code = 0
    if args.mode == "compare" and baseline_data is not None:
        comparison = compare_traces(
            baseline_data,
            trace,
            max_schema_drop=args.max_schema_drop,
            max_arg_drop=args.max_arg_drop,
            max_edit_drop=args.max_edit_drop,
            min_tool_parity=args.min_tool_parity,
            min_greedy_parity=args.min_greedy_parity,
        )
        if comparison["status"] != "PASS":
            exit_code = 2

    out_payload: Dict[str, Any] = trace if comparison is None else {
        "comparison": comparison,
        "candidate": trace,
    }
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2, ensure_ascii=False)

    md = format_markdown_report(trace, comparison)
    if args.md_out:
        md_dir = os.path.dirname(os.path.abspath(args.md_out))
        if md_dir:
            os.makedirs(md_dir, exist_ok=True)
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")

    if not args.quiet:
        print(md)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
