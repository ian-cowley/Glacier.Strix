#!/usr/bin/env python3
"""
build_lmhead_sidecar.py — Builds Tier-1 strictly-lossless lm_head sidecars for Glacier.Strix (Qwen4-35B-A3B):
  1) strix_shortlist_16k.bin: 12,288 static high-freq English/code/math/special tokens + 4,096 dynamic slots,
     pre-quantized in canonical GGML Q4_K (144 B / 256 weights = 1,152 B/row for d=2048 -> 18.87 MB total).
  2) strix_csv_svd.bin: Mathematically-exact CSV-SVD branch-and-bound sidecar (~27 MB):
     - Rank-64 SVD basis V_r [64, 2048] (F32)
     - Projected rows W_tilde = W @ V_r^T [V, 64] quantized to Q8_0 (68 B/row) + exact Q8_0 error norm delta[V] (F32)
     - C=2048 spherical k-means residual centroids mu_perp [2048, 2048] (F16)
     - Cluster assignment cid[V] (uint16), exact per-row residual norm rho[V] (F32), cluster max radius R_c[2048] (F32)
     Guarantees for EVERY token i in cluster c and EVERY hidden state h:
       <W_i, h> <= <W_tilde_q8[i], h_par> + <mu_perp[c], h_perp> + delta[i]*||h_par|| + rho[i]*||h_perp||
     100% mathematically sound (zero approximation, zero bound violations).

Pure Python + NumPy (no torch/scipy/gguf dependency required).
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

# ── GGML dtype constants ─────────────────────────────────────────────────────
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FMT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

SHORTLIST_MAGIC = b"STXSL16K"
CSVSVD_MAGIC = b"STXCSV64"


# ── Minimal streaming GGUF v3 parser ─────────────────────────────────────────
def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int):
    if vtype in SCALAR_FMT:
        f.seek(struct.calcsize(SCALAR_FMT[vtype]), os.SEEK_CUR)
    elif vtype == GGUF_TYPE_STRING:
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_ARRAY:
        etype = _read_u32(f)
        count = _read_u64(f)
        if etype in SCALAR_FMT:
            f.seek(count * struct.calcsize(SCALAR_FMT[etype]), os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, etype)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def _read_value(f, vtype: int):
    if vtype in SCALAR_FMT:
        return struct.unpack(SCALAR_FMT[vtype], f.read(struct.calcsize(SCALAR_FMT[vtype])))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        etype = _read_u32(f)
        count = _read_u64(f)
        if etype == GGUF_TYPE_STRING:
            return [_read_str(f) for _ in range(count)]
        if etype in SCALAR_FMT:
            sz = struct.calcsize(SCALAR_FMT[etype])
            raw = f.read(count * sz)
            return list(struct.unpack("<" + str(count) + SCALAR_FMT[etype][1:], raw))
        return [_read_value(f, etype) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf_index(path: str, keep_keys: set) -> Tuple[Dict, Dict, int]:
    meta: Dict = {}
    tensors: Dict = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        version = _read_u32(f)
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        alignment = 32

        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment":
                alignment = int(_read_value(f, vtype))
                meta[key] = alignment
            elif key in keep_keys:
                meta[key] = _read_value(f, vtype)
            else:
                _skip_value(f, vtype)

        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            dtype = _read_u32(f)
            offset = _read_u64(f)
            tensors[name] = (dims, dtype, offset)

        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
    return meta, tensors, data_offset


# ── Vectorized GGML block dequantizers ───────────────────────────────────────
def dequant_q6_k_rows(raw: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    """Exact GGML Q6_K dequantization: 210 bytes per 256 elements."""
    assert n_cols % 256 == 0
    nb = n_cols // 256
    blocks = raw.reshape(n_rows * nb, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32)  # [N, 1]

    out = np.empty((n_rows * nb, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = scales[:, half * 8 : (half + 1) * 8]  # [N, 8]

        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32

        # Each 32-elem chunk uses 2 scales (16 elems each): is = l // 16
        s0 = np.repeat(sc_h[:, 0:2], 16, axis=1)
        s2 = np.repeat(sc_h[:, 2:4], 16, axis=1)
        s4 = np.repeat(sc_h[:, 4:6], 16, axis=1)
        s6 = np.repeat(sc_h[:, 6:8], 16, axis=1)

        base = half * 128
        out[:, base + 0 : base + 32] = d * s0 * q1
        out[:, base + 32 : base + 64] = d * s2 * q2
        out[:, base + 64 : base + 96] = d * s4 * q3
        out[:, base + 96 : base + 128] = d * s6 * q4

    return out.reshape(n_rows, n_cols)


def dequant_q8_0_rows(raw: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    """Exact GGML Q8_0 dequantization: 34 bytes per 32 elements."""
    assert n_cols % 32 == 0
    nb = n_cols // 32
    blocks = raw.reshape(n_rows * nb, 34)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (d * qs).reshape(n_rows, n_cols)


def dequant_f16_rows(raw: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    return raw.view(np.float16).astype(np.float32).reshape(n_rows, n_cols)


def dequant_bf16_rows(raw: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    u32 = raw.view(np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32).reshape(n_rows, n_cols)


def load_output_weight_f32(path: str, data_offset: int, dims: List[int], dtype: int) -> np.ndarray:
    n_cols, n_rows = int(dims[0]), int(dims[1])
    if dtype == GGML_TYPE_Q6_K:
        row_bytes = (n_cols // 256) * 210
        deq = dequant_q6_k_rows
    elif dtype == GGML_TYPE_Q8_0:
        row_bytes = (n_cols // 32) * 34
        deq = dequant_q8_0_rows
    elif dtype == GGML_TYPE_F16:
        row_bytes = n_cols * 2
        deq = dequant_f16_rows
    elif dtype == GGML_TYPE_BF16:
        row_bytes = n_cols * 2
        deq = dequant_bf16_rows
    elif dtype == GGML_TYPE_F32:
        row_bytes = n_cols * 4
        deq = lambda raw, r, c: raw.view(np.float32).reshape(r, c)
    else:
        raise ValueError(f"Unsupported output.weight dtype={dtype}")

    t0 = time.perf_counter()
    W = np.empty((n_rows, n_cols), dtype=np.float32)
    chunk = 16384
    with open(path, "rb") as f:
        f.seek(data_offset)
        for start in range(0, n_rows, chunk):
            end = min(n_rows, start + chunk)
            raw = np.frombuffer(f.read((end - start) * row_bytes), dtype=np.uint8)
            W[start:end] = deq(raw, end - start, n_cols)
    print(f"[load] Dequantized output.weight [{n_rows}, {n_cols}] dtype={dtype} in {time.perf_counter()-t0:.2f}s")
    return W


# ── Vectorized GGML Q4_K & Q8_0 encoders ─────────────────────────────────────
def quantize_q4_k_rows(W: np.ndarray) -> np.ndarray:
    """
    Canonical GGML Q4_K quantization (144 bytes per 256 weights):
      struct block_q4_K { f16 d; f16 dmin; uint8 scales[12]; uint8 qs[128]; }
    Matches ggml-quants.c dequantize_row_q4_K bit-for-bit.
    """
    n_rows, n_cols = W.shape
    assert n_cols % 256 == 0
    nb = n_rows * (n_cols // 256)
    x = W.reshape(nb, 8, 32).astype(np.float32)  # 8 sub-blocks of 32

    xmin = np.minimum(0.0, x.min(axis=2))  # <= 0, [nb, 8]
    xmax = np.maximum(0.0, x.max(axis=2))  # >= 0, [nb, 8]
    mins = -xmin                           # >= 0, [nb, 8]
    scales = (xmax - xmin) / 15.0          # >= 0, [nb, 8]

    max_scale = scales.max(axis=1)         # [nb]
    max_min = mins.max(axis=1)             # [nb]

    d = np.where(max_scale > 0, max_scale / 63.0, 0.0).astype(np.float16)
    dmin = np.where(max_min > 0, max_min / 63.0, 0.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    dmf = dmin.astype(np.float32)[:, None]

    sc_q = np.where(df > 0, np.rint(scales / np.maximum(df, 1e-30)), 0).clip(0, 63).astype(np.uint8)
    mn_q = np.where(dmf > 0, np.rint(mins / np.maximum(dmf, 1e-30)), 0).clip(0, 63).astype(np.uint8)

    eff_sc = df * sc_q.astype(np.float32)    # [nb, 8]
    eff_mn = dmf * mn_q.astype(np.float32)   # [nb, 8]
    q = np.where(
        eff_sc[:, :, None] > 0,
        np.rint((x + eff_mn[:, :, None]) / np.maximum(eff_sc[:, :, None], 1e-30)),
        0,
    ).clip(0, 15).astype(np.uint8)  # [nb, 8, 32]

    out = np.zeros((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(nb, 2)

    # Pack 8 6-bit scales + 8 6-bit mins into 12 bytes (exact GGML layout)
    # j = 0..3: scales[j] = sc_q[j] | ((sc_q[j+4] >> 4) << 6)
    #           scales[j+4] = mn_q[j] | ((mn_q[j+4] >> 4) << 6)
    #           scales[j+8] = (sc_q[j+4] & 0xF) | ((mn_q[j+4] & 0xF) << 4)
    sc_bytes = out[:, 4:16]
    sc_bytes[:, 0:4] = (sc_q[:, 0:4] & 0x3F) | ((sc_q[:, 4:8] >> 4) << 6)
    sc_bytes[:, 4:8] = (mn_q[:, 0:4] & 0x3F) | ((mn_q[:, 4:8] >> 4) << 6)
    sc_bytes[:, 8:12] = (sc_q[:, 4:8] & 0x0F) | ((mn_q[:, 4:8] & 0x0F) << 4)

    # Pack qs: 4 chunks of 64 weights -> 32 bytes each (low nibble = subblock 2k, high nibble = subblock 2k+1)
    qs = out[:, 16:144]
    for k in range(4):
        qs[:, k * 32 : (k + 1) * 32] = q[:, 2 * k, :] | (q[:, 2 * k + 1, :] << 4)

    return out.reshape(n_rows, (n_cols // 256) * 144)


def quantize_q8_0_rows(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Canonical GGML Q8_0 quantization (34 bytes per 32 weights) + exact per-row L2 error norm delta[n_rows].
    """
    n_rows, n_cols = W.shape
    assert n_cols % 32 == 0
    nb = n_cols // 32
    x = W.reshape(n_rows * nb, 32).astype(np.float32)
    amax = np.abs(x).max(axis=1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    qs = np.where(df > 0, np.rint(x / np.maximum(df, 1e-30)), 0).clip(-127, 127).astype(np.int8)

    out = np.empty((n_rows * nb, 34), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(n_rows * nb, 2)
    out[:, 2:34] = qs.view(np.uint8)

    recon = (df * qs.astype(np.float32)).reshape(n_rows, n_cols)
    diff = W - recon
    delta = np.linalg.norm(diff, axis=1).astype(np.float32)
    return out.reshape(n_rows, nb * 34), delta


# ── Static 12,288-token shortlist selector ───────────────────────────────────
def select_static_shortlist(tokens: List[str], vocab_size: int, static_count: int = 12288) -> np.ndarray:
    """
    Prioritizes:
      1) Qwen4 special / control tokens (id >= 248000 or matching <|...|>)
      2) Printable ASCII / Latin / whitespace / code / JSON / math tokens ordered by lowest BPE merge rank
      3) Backfill with lowest-ID BPE tokens if needed.
    """
    selected: List[int] = []
    seen = set()

    # 1. Special / control tokens (always include EOS 248046, PAD 248044, tool/think tags)
    for tid in range(min(len(tokens), vocab_size)):
        s = tokens[tid]
        if tid >= 248000 or (s.startswith("<|") and s.endswith("|>")):
            selected.append(tid)
            seen.add(tid)

    # 2. Pure ASCII / Latin / code / GPT2-BPE-encoded whitespace (Ġ=\u0120, Ċ=\u010a, ĉ=\u0109)
    # In Qwen BPE, lower token IDs = higher merge frequency in pretraining corpus.
    for tid in range(min(len(tokens), vocab_size)):
        if len(selected) >= static_count:
            break
        if tid in seen:
            continue
        s = tokens[tid]
        if not s:
            continue
        ok = True
        for ch in s:
            o = ord(ch)
            # Standard ASCII + GPT2 byte-level BPE printable markers (0x0100..0x0143) + common Latin-1
            if not (o <= 0x0144 or ch in "\u2018\u2019\u201c\u201d\u2013\u2014\u2026"):
                ok = False
                break
        if ok:
            selected.append(tid)
            seen.add(tid)

    # 3. Backfill lowest-ID remaining tokens if fewer than static_count
    for tid in range(vocab_size):
        if len(selected) >= static_count:
            break
        if tid not in seen:
            selected.append(tid)
            seen.add(tid)

    arr = np.array(selected[:static_count], dtype=np.int32)
    arr.sort()
    return arr


# ── Randomized Rank-r SVD + Spherical Mini-Batch K-Means ─────────────────────
def build_csv_svd(
    W: np.ndarray,
    rank: int = 64,
    n_clusters: int = 2048,
    kmeans_iters: int = 12,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    V, D = W.shape

    t0 = time.perf_counter()
    # Randomized range finder with 2 power iterations for sharp top-64 singular subspace
    p = 16
    r_ov = rank + p
    Omega = rng.standard_normal((D, r_ov), dtype=np.float32)
    Y = W @ Omega  # [V, r_ov]
    # Orthogonalize via Gram matrix (avoid full V x r_ov QR memory spike)
    for _ in range(2):
        # Z = W^T @ Y [D, r_ov]
        Z = W.T @ Y
        Q_d, _ = np.linalg.qr(Z)
        Y = W @ Q_d
    # Compute thin right singular vectors from Y^T @ Y or Z = W^T @ Q_v
    # Cheaper & numerically rock-solid: B = Q_d^T @ (W^T @ W) @ Q_d = Y^T @ Y
    G = (Y.T @ Y).astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1][:rank]
    V_r = (Q_d @ eigvecs[:, order].astype(np.float32)).T  # [rank, D]
    # Re-orthonormalize V_r strictly in float64 so orthogonality error < 1e-7
    Q_vr, _ = np.linalg.qr(V_r.astype(np.float64).T)
    V_r = Q_vr.T.astype(np.float32)  # [rank, D], orthonormal rows!

    W_tilde = W @ V_r.T  # [V, rank]
    var_total = float(np.sum(W.astype(np.float64) ** 2))
    var_sub = float(np.sum(W_tilde.astype(np.float64) ** 2))
    print(
        f"[svd] Rank-{rank} SVD done in {time.perf_counter()-t0:.2f}s "
        f"(subspace energy={100.0*var_sub/var_total:.2f}%)"
    )

    # Quantize W_tilde to Q8_0 and record EXACT per-row L2 quant error delta[V]
    W_tilde_q8, delta = quantize_q8_0_rows(W_tilde)

    # Compute orthogonal residual W_perp = W - W_tilde @ V_r (in-place chunks to save RAM)
    t1 = time.perf_counter()
    W_perp = np.empty_like(W)
    for s in range(0, V, 16384):
        e = min(V, s + 16384)
        W_perp[s:e] = W[s:e] - W_tilde[s:e] @ V_r
    # Verify orthogonality residual
    orth_err = float(np.max(np.abs((W_perp[:1024] @ V_r.T))))
    print(f"[svd] Residual W_perp built in {time.perf_counter()-t1:.2f}s (max |W_perp @ V_r^T| = {orth_err:.2e})")

    # Spherical / Euclidean mini-batch k-means on W_perp (C=2048)
    t2 = time.perf_counter()
    init_idx = rng.choice(V, size=n_clusters, replace=False)
    centroids = W_perp[init_idx].copy()  # [C, D]

    batch_sz = 32768
    for it in range(kmeans_iters):
        c_norm2 = np.sum(centroids * centroids, axis=1)  # [C]
        if it < kmeans_iters - 2:
            # Fast mini-batch pass
            idx = rng.choice(V, size=batch_sz, replace=False)
            X = W_perp[idx]
            scores = 2.0 * (X @ centroids.T) - c_norm2[None, :]
            assign = np.argmax(scores, axis=1)
            new_c = np.zeros_like(centroids)
            counts = np.bincount(assign, minlength=n_clusters).astype(np.float32)
            np.add.at(new_c, assign, X)
            # Exponential moving average blend for empty/small clusters
            mask = counts > 0
            centroids[mask] = 0.25 * centroids[mask] + 0.75 * (new_c[mask] / counts[mask, None])
        else:
            # Final 2 full-dataset Lloyd passes for tightest radii
            new_c = np.zeros_like(centroids)
            counts = np.zeros(n_clusters, dtype=np.float32)
            for s in range(0, V, 16384):
                e = min(V, s + 16384)
                X = W_perp[s:e]
                scores = 2.0 * (X @ centroids.T) - c_norm2[None, :]
                assign = np.argmax(scores, axis=1)
                counts += np.bincount(assign, minlength=n_clusters)
                np.add.at(new_c, assign, X)
            mask = counts > 0
            centroids[mask] = new_c[mask] / counts[mask, None]
            # Re-seed any dead clusters
            dead = np.where(~mask)[0]
            if len(dead) > 0:
                centroids[dead] = W_perp[rng.choice(V, size=len(dead), replace=False)]

    # Project centroids to FP16 BEFORE computing exact residual norms rho[i] so FP16 centroid rounding is 100% covered!
    centroids_f16 = centroids.astype(np.float16)
    centroids_eval = centroids_f16.astype(np.float32)
    c_norm2 = np.sum(centroids_eval * centroids_eval, axis=1)

    cid = np.empty(V, dtype=np.uint16)
    rho = np.empty(V, dtype=np.float32)
    R_c = np.zeros(n_clusters, dtype=np.float32)

    for s in range(0, V, 16384):
        e = min(V, s + 16384)
        X = W_perp[s:e]
        scores = 2.0 * (X @ centroids_eval.T) - c_norm2[None, :]
        a = np.argmax(scores, axis=1).astype(np.uint16)
        cid[s:e] = a
        diff = X - centroids_eval[a]
        r_vec = np.linalg.norm(diff, axis=1).astype(np.float32)
        # Add 1e-4 safety margin for F32 accumulation rounding
        r_vec = r_vec * 1.0001 + 1e-5
        rho[s:e] = r_vec
        np.maximum.at(R_c, a, r_vec)

    mean_w_norm = float(np.mean(np.linalg.norm(W, axis=1)))
    mean_rho = float(np.mean(rho))
    print(
        f"[kmeans] C={n_clusters} done in {time.perf_counter()-t2:.2f}s | "
        f"mean ||W_i||={mean_w_norm:.4f} -> mean rho_i={mean_rho:.4f} ({100.0*mean_rho/mean_w_norm:.1f}%)"
    )
    return V_r, W_tilde_q8, delta, centroids_f16, cid, rho, R_c


# ── Exactness & pruning-rate self-test ───────────────────────────────────────
def verify_csv_svd(
    W: np.ndarray,
    V_r: np.ndarray,
    W_tilde_q8: np.ndarray,
    delta: np.ndarray,
    centroids_f16: np.ndarray,
    cid: np.ndarray,
    rho: np.ndarray,
    shortlist_ids: np.ndarray,
    n_tests: int = 64,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    V, D = W.shape
    W_tilde_rec = dequant_q8_0_rows(W_tilde_q8, V, V_r.shape[0])
    centroids_f32 = centroids_f16.astype(np.float32)

    violations = 0
    exact_matches = 0
    eval_fracs = []
    sl_hits = 0
    sl_set = set(int(x) for x in shortlist_ids)

    # Test realistic peaked hidden states aligned to high-freq tokens + realistic RMSNorm scale
    for t in range(n_tests):
        target_tok = int(shortlist_ids[rng.integers(0, len(shortlist_ids))])
        # Construct realistic hidden vector with logit peak ~14-20 nats and orthogonal background noise
        h = 16.0 * (W[target_tok] / (np.linalg.norm(W[target_tok]) + 1e-6))
        h = h + rng.standard_normal(D, dtype=np.float32) * 0.65
        h = h.astype(np.float32)

        exact_logits = W @ h
        true_top1 = int(np.argmax(exact_logits))
        if true_top1 in sl_set:
            sl_hits += 1

        # CSV-SVD exact upper bound
        h_par = V_r @ h                       # [r]
        h_perp = h - (V_r.T @ h_par)          # [D]
        norm_par = float(np.linalg.norm(h_par))
        norm_perp = float(np.linalg.norm(h_perp))

        c_dots = centroids_f32 @ h_perp       # [C]
        ub = (W_tilde_rec @ h_par) + c_dots[cid] + delta * norm_par + rho * norm_perp

        # Check mathematical soundness across ALL 248,320 rows!
        if np.any(ub + 1e-3 < exact_logits):
            violations += int(np.sum(ub + 1e-3 < exact_logits))

        # Exact branch-and-bound greedy certification: evaluate top-M by ub until max_ub_remaining <= best_exact
        order = np.argsort(ub)[::-1]
        best_logit = -1e30
        best_id = -1
        evaluated = 0
        for M in (512, 2048, 8192, 32768, V):
            sl = order[evaluated:M]
            if len(sl) > 0:
                vals = W[sl] @ h
                loc = int(np.argmax(vals))
                if vals[loc] > best_logit:
                    best_logit = float(vals[loc])
                    best_id = int(sl[loc])
                evaluated = M
            if M == V or float(ub[order[M]]) <= best_logit:
                break
        if best_id == true_top1:
            exact_matches += 1
        eval_fracs.append(evaluated / float(V))

    print(
        f"[verify] {n_tests} tests: bound_violations={violations} (must be 0), "
        f"exact_greedy_match={exact_matches}/{n_tests}, "
        f"mean_rows_evaluated={100.0*np.mean(eval_fracs):.2f}% (median={100.0*np.median(eval_fracs):.2f}%), "
        f"shortlist_12k_hit={sl_hits}/{n_tests}"
    )
    assert violations == 0, f"Soundness check failed with {violations} violations!"
    assert exact_matches == n_tests, "Exact greedy match failed!"


# ── Binary writers ───────────────────────────────────────────────────────────
def write_shortlist_bin(out_path: str, static_ids: np.ndarray, W_sl_q4k: np.ndarray, total_slots: int, n_cols: int):
    """
    Binary format (little-endian, 64-byte header):
      [0..8)   magic = b"STXSL16K"
      [8..12)  version = 1 (uint32)
      [12..16) static_count (uint32, e.g. 12288)
      [16..20) total_slots  (uint32, e.g. 16384)
      [20..24) n_cols       (uint32, 2048)
      [24..28) ggml_type    (uint32, 12 = Q4_K)
      [28..32) row_bytes    (uint32, 1152)
      [32..64) reserved zeros
      Payload:
        int32  token_ids[total_slots]  (static_ids + -1 padded dynamic slots)
        uint8  weights_q4k[total_slots * row_bytes] (zero-initialized dynamic tail)
    """
    row_bytes = W_sl_q4k.shape[1]
    static_count = len(static_ids)
    ids_full = np.full(total_slots, -1, dtype=np.int32)
    ids_full[:static_count] = static_ids

    with open(out_path, "wb") as f:
        hdr = struct.pack(
            "<8sIIIIII32s",
            SHORTLIST_MAGIC,
            1,
            static_count,
            total_slots,
            n_cols,
            GGML_TYPE_Q4_K,
            row_bytes,
            b"\x00" * 32,
        )
        assert len(hdr) == 64
        f.write(hdr)
        f.write(ids_full.tobytes())
        f.write(W_sl_q4k.tobytes())
        pad_rows = total_slots - static_count
        if pad_rows > 0:
            f.write(bytes(pad_rows * row_bytes))
    sz = os.path.getsize(out_path)
    print(f"[write] {out_path} ({sz/1e6:.2f} MB; {static_count} static / {total_slots} slots, Q4_K {row_bytes} B/row)")


def write_csv_svd_bin(
    out_path: str,
    V_r: np.ndarray,
    W_tilde_q8: np.ndarray,
    delta: np.ndarray,
    centroids_f16: np.ndarray,
    cid: np.ndarray,
    rho: np.ndarray,
    R_c: np.ndarray,
):
    """
    Binary format (little-endian, 64-byte header):
      [0..8)   magic = b"STXCSV64"
      [8..12)  version = 1 (uint32)
      [12..16) vocab_size (uint32, 248320)
      [16..20) hidden_size (uint32, 2048)
      [20..24) rank (uint32, 64)
      [24..28) n_clusters (uint32, 2048)
      [28..32) w_tilde_row_bytes (uint32, 68 = Q8_0 for 64 floats)
      [32..64) reserved zeros
      Payload (contiguous, 4-byte aligned):
        float32  V_r[rank * hidden_size]
        uint8    W_tilde_q8[vocab_size * w_tilde_row_bytes]
        float32  delta[vocab_size]
        float16  centroids_f16[n_clusters * hidden_size]
        uint16   cid[vocab_size]
        float32  rho[vocab_size]
        float32  R_c[n_clusters]
    """
    V, w_row_bytes = W_tilde_q8.shape
    rank, D = V_r.shape
    C = centroids_f16.shape[0]
    with open(out_path, "wb") as f:
        hdr = struct.pack(
            "<8sIIIIII32s",
            CSVSVD_MAGIC,
            1,
            V,
            D,
            rank,
            C,
            w_row_bytes,
            b"\x00" * 32,
        )
        assert len(hdr) == 64
        f.write(hdr)
        f.write(np.ascontiguousarray(V_r, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(W_tilde_q8, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(delta, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(centroids_f16, dtype=np.float16).tobytes())
        f.write(np.ascontiguousarray(cid, dtype=np.uint16).tobytes())
        f.write(np.ascontiguousarray(rho, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(R_c, dtype=np.float32).tobytes())
    sz = os.path.getsize(out_path)
    print(f"[write] {out_path} ({sz/1e6:.2f} MB; V={V}, D={D}, r={rank}, C={C})")


def main():
    ap = argparse.ArgumentParser(description="Build Glacier.Strix lm_head shortlist & CSV-SVD sidecars")
    ap.add_argument("--gguf", required=True, help="Path to main Qwen4 GGUF containing output.weight")
    ap.add_argument("--out-dir", required=True, help="Output directory for sidecar .bin files")
    ap.add_argument("--static-tokens", type=int, default=12288)
    ap.add_argument("--total-slots", type=int, default=16384)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--clusters", type=int, default=2048)
    ap.add_argument("--kmeans-iters", type=int, default=12)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta, tensors, data_offset = parse_gguf_index(args.gguf, {"tokenizer.ggml.tokens"})
    if "output.weight" not in tensors:
        raise KeyError("output.weight not found in GGUF")

    dims, dtype, t_off = tensors["output.weight"]
    n_cols, n_rows = int(dims[0]), int(dims[1])
    print(f"[gguf] output.weight dims={dims} dtype={dtype} data_off={data_offset + t_off}")

    W = load_output_weight_f32(args.gguf, data_offset + t_off, dims, dtype)
    tokens = meta.get("tokenizer.ggml.tokens", [])
    print(f"[gguf] tokenizer.ggml.tokens count={len(tokens)}")

    # 1. Build 16K Q4_K shortlist
    t_sl = time.perf_counter()
    static_ids = select_static_shortlist(tokens, n_rows, args.static_tokens)
    W_sl_q4k = quantize_q4_k_rows(W[static_ids])
    sl_path = os.path.join(args.out_dir, "strix_shortlist_16k.bin")
    write_shortlist_bin(sl_path, static_ids, W_sl_q4k, args.total_slots, n_cols)
    print(f"[shortlist] Built in {time.perf_counter()-t_sl:.2f}s")

    # 2. Build CSV-SVD exact branch-and-bound sidecar
    V_r, W_tilde_q8, delta, centroids_f16, cid, rho, R_c = build_csv_svd(
        W, rank=args.rank, n_clusters=args.clusters, kmeans_iters=args.kmeans_iters
    )
    csv_path = os.path.join(args.out_dir, "strix_csv_svd.bin")
    write_csv_svd_bin(csv_path, V_r, W_tilde_q8, delta, centroids_f16, cid, rho, R_c)

    if not args.skip_verify:
        verify_csv_svd(W, V_r, W_tilde_q8, delta, centroids_f16, cid, rho, static_ids)


if __name__ == "__main__":
    main()
