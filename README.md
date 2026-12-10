![Glacier.Strix Banner](assets/banner.jpg)

# Glacier.Strix

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%7C%20Vulkan%201.4-f59e0b.svg)](#why-a-dedicated-engine)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

Bare-metal C++20, Vulkan 1.4 RADV, and Zen 5 AVX-512 inference engine built specifically for `Qwen4-35B-A3B` on AMD Strix Point APUs (Ryzen AI 9 HX 370 / Radeon 890M `gfx1150` / 64 GiB LPDDR5X unified memory).

On a single 64 GiB **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (AMD Ryzen AI 9 HX 370, Radeon 890M RDNA 3.5, 64 GiB LPDDR5X-7500 UMA, Fedora 45), `Glacier.Strix` runs `Qwen4-35B-A3B` (`Strix-Q4K-Hadamard`, `19.27 GiB`) at **32.7 tok/s plain decode**, **34.4–45.1 tok/s on live coding/agentic workloads** (peak **51.3 tok/s** on V2, **48.5–60.6 tok/s** on realistic C# file refactoring, and **77.7–82.9 tok/s** on verbatim prompt-lookup bursts), and **458–514 tok/s prompt prefill**, scoring **164/200 (+14 pts over `llama.cpp`)** on the V2 coding suite with **2.75 s** cold load and **4.72 ms** cross-session GPU prefix cache restore.

## Why a Dedicated Engine

`Qwen4-35B-A3B` is a 40-layer hybrid Mixture-of-Experts architecture (`35B` total parameters, `~3B` active per token): 30 Gated DeltaNet recurrent layers interleaved with 10 QSA sparse-attention layers (Lightning Indexer block pooling), 4-stream Hyper-Connections, a `blk.1` PLE 3-gram Engram table, and a native `blk.40` Multi-Token Prediction (MTP) draft layer.

Generic runtimes leave substantial bandwidth on the table on Strix Point unified memory:

- **Direct Vulkan 1.4 RADV + BDA**: Every weight and state buffer uses Vulkan Buffer Device Addresses inside 2 MiB huge-page-aligned mega-arenas (`VkMegaArena`), eliminating descriptor-set churn. Single-token decode and `K=2..8` speculative verify passes replay pre-recorded command buffers with zero per-step CPU recording overhead.
- **Fused RDNA 3.5 Compute Shaders (`1.17x–1.28x` 40L GPU speedup + `CN=16` GDN & Extrema LM Head)**: Custom GLSL 460 shaders cover `CN=16` chunked WY DeltaNet prefill (`gdn_chunk_prefill.comp`, `26,624 B` LDS, 128 VGPRs, 0 spills, `Subgroups/SIMD=8`, `+2.0%..+3.7%` prefill), concurrent shared-expert overlap beside MoE router/histogram, two-stage chunk-extrema greedy LM head (`lm_head_extrema.comp`), fused in-register `Q8_1` MoE `gate+up+SwiGLU`, LDS-shared Gated DeltaNet TreeWY verification (`1.48x` faster at `B=8`), Small-B guarded FP16 WMMA (`gemm_wmma_{q4_k,q5_k,q8_0}` for `B >= 6`), direct-FP32 activation GEMV, QSA FlashAttention + Lightning Indexer top-k, and online Fast Walsh-Hadamard Transforms (`H_2048`).
- **Hybrid O(1) Prompt-Lookup + Safe-Fallback `DFlash2` / Native `blk.40` MTP Router (Strictly Lossless)**: Pairs an `8,192`-token cross-turn LZ77 hash-chain suffix matcher (`< 1 us` on Zen 5, `0.0 ms` GPU draft cost, `-1` turn-boundary sentinels, 4-gram cold-probe guard, `K=4..8` pre-recorded verify CBs) with `HybridDrafterRouter` (`--hybrid-router` default ON when both `DFlash2` and `blk.40` MTP are loaded, `--drafter-long-ctx 8192`): `pos >= 8192` routes straight to embedded `blk.40` MTP, while `pos < 8192` runs an 8-pass `DFlash2` probation (floored at `min(3, max_d)`) and locks code/FFI turns (`>= 2.25` tok/pass or `>= 42%` accept) on `DFlash2` while switching lower-yield prose turns to `blk.40` MTP.
- **4-Slot Independent GPU Prefix Cache**: Each slot lazily backs up all 11 QSA + MTP KV and Lightning Indexer caches (`k`, `v`, `idx_k_raw`, `idx_k_pool`) plus all 30 Gated DeltaNet recurrent states and PLE convolution history on GPU (`vkCmdCopyBuffer` + `cmd_copy_f32` in one command buffer, zero CPU write-combined reads). Unrelated side-requests (chat title generation, summarizers, memory consolidation) no longer wipe the active coding session's KV cache.
- **Persistent Spin-Then-Futex CPU Pool (`StrixSpinPool`, zero `libgomp`)**: `src/avx512_kernels.cpp` pins up to 12 worker threads once on CPUs `0..N-1` with a single atomic packed dispatch word, per-worker cache-line completion flags, lock-free argmax reduction, and a `16,384`-pause adaptive spin window before `SYS_futex` sleep (`0%` idle CPU). Eliminates `libgomp` team-resize stalls when alternating between `4T` (`ple_gather_dequant_q8_0`, `csv_svd_select_candidates`), `8T` (`tmac_vbmi_gemv_2bit`), and `12T` (`shortlist_lmhead_q4_k`): in isolated WSL Ubuntu Zen 5 (`Ryzen AI 9 HX 370`) microbenchmarks, interleaved `ple(4T) -> shortlist(12T) -> csv_svd(4T)` drops from `35.99 ms` (`libgomp`, both default and `OMP_WAIT_POLICY=ACTIVE`) to **`0.70–0.93 ms`** (**`39x–51x`** faster), while `ple_gather` p99 falls `8.0 -> 0.7 us`, `shortlist_lmhead` p95 `342.7 -> 297.5 us`, and `csv_svd_select` p95 `576.7 -> 491.3 us` at `0.0e+00` bit parity. (`strix-serve`, `strix-bench`, and `libglacier_strix.so` no longer link OpenMP.)
- **Native Qwen4 XML Tool Calling & OpenAI Server**: `strix-serve` implements the exact Qwen4 chat template, hardened native `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` XML parsing (newline/tag-boundary termination tolerant of omitted closing `>`), streaming tool-XML filtering, UTF-8 multi-byte chunk safety + trailing incomplete UTF-8 sequence trimming on `max_tokens` cutoffs, and RFC 8259 UTF-16 surrogate pair decoding.

## Strix Point Hardware Shootout ([GMKtec NucBox EVO-X1](https://www.gmktec.com))

Before writing the engine, we benchmarked the exact memory and dispatch ceilings of the test machine — a **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (AMD Ryzen AI 9 HX 370 12C/24T Zen 5, Radeon 890M 16 CU RDNA 3.5, XDNA 2 NPU, 64 GiB LPDDR5X-7500 UMA, Fedora 45):

| Backend / Bus Path | Measured UMA Read BW | 400-Dispatch Submit Latency | Key Finding |
| :--- | ---: | ---: | :--- |
| **Vulkan 1.4 RADV (`gfx1150`)** | **111.4 GB/s** | **344 us** | Zero GTT cliff across full unified memory; fastest dispatch and clean 2 MiB huge-page arenas. |
| ROCm 7.2 HIP (`gfx1150`) | 108.0 GB/s | 690 us | 2x higher dispatch latency on small MoE/GDN kernels; higher kernel launch overhead. |
| Zen 5 CPU AVX-512 (24T) | ~92 GB/s | — | Useful for L3-resident scalar/embedding/shortlist work, but shares the same LPDDR5X memory controller. |
| Concurrent CPU + iGPU + XDNA 2 NPU | ~112 GB/s aggregate | — | **Shared-bus wall**: running CPU or NPU GEMMs concurrently with the 890M splits the same ~112 GB/s LPDDR5X bus instead of adding bandwidth. |

Because decode is strictly memory-bandwidth-bound on a single shared LPDDR5X controller, the winning architecture keeps all dense matrix traffic on the 890M via Vulkan 1.4 RADV while using Zen 5 strictly for non-contending work (tokenization, embedding row extraction, PLE 3-gram hashing/prefetch, and sampling).

## Quantized Profiles & Empirical Benchmarks

All measurements were taken on the same 64 GiB **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (AMD Ryzen AI 9 HX 370 / Radeon 890M / Fedora 45) against `llama.cpp` (Vulkan RADV, same hardware, same model family):

| Engine & Quant Profile | Model Size | Cold Load | Plain Decode (`tg128`) | Hybrid MTP + Lookup | Prefill (`pp`) | V2 Coding Suite | V3 Gauntlet | Turn-2 Cached TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` (`UD-Q4_K_XL`, stock) | 22.9 GiB | ~12.0 s | 18.6 tok/s | 25.9 tok/s *(MTP)* | 363–429 tok/s | 150 / 200 | 105 / 180 | 0.56 s |
| `Glacier.Strix` (`UD-Q4_K_XL`, Tier 1) | 22.9 GiB | 3.00 s | 25.8–26.5 tok/s | 35.2–40.0 *(MTP)* / **71.9** *(lookup)* | 429–514 tok/s | **163 / 200 (+13)** | **135 / 180 (+30)** | **0.27 s** |
| **`Glacier.Strix` (`Strix-Q4K-Hadamard`)** *(daily driver)* | **19.27 GiB** | **2.75 s** | **32.66 tok/s (+76%)** | **34.4–51.3** *(V2)* / **48.5–60.6** *(C# edit)* / **77.7–82.9** *(lookup)* | **458–474 tok/s** | **164 / 200 (+14)** | **105 / 180** *(255.9s, -18.2% wall)* | **0.19–0.25 s** |
| `Glacier.Strix` (`Strix-Q3K-Hadamard`) | 15.29 GiB | 1.76 s | **33.10 tok/s (+78%)** | **38.0–43.8 tok/s** *(MTP)* | 432 tok/s | 149 / 200 | 120 / 180 | 0.22 s |

### Per-Batch 40-Layer GPU Kernel Speedup & Hybrid Speculation (`Strix-Q4K-Hadamard`)

Measured via `vkCmdWriteTimestamp` across all 40 trunk layers on the Radeon 890M (Fused-Q8 MoE `MODE 6/7` + LDS TreeWY + Small-B Guarded FP16 WMMA for `B >= 6`):

| Batch `B` | Prior 40L GPU Time | Optimized 40L GPU Time | Speedup | Speculative Role |
| :--- | ---: | ---: | ---: | :--- |
| `B=1` | 27.78 ms | **23.71 ms** | **1.17x** (`-4.07 ms`) | Plain single-token decode |
| `B=3` | 42.14 ms | **35.69 ms** | **1.18x** (`-6.45 ms`) | Embedded `blk.40` MTP depth-2 |
| `B=5` | 59.12 ms | **49.18 ms** | **1.20x** (`-9.94 ms`) | Embedded `blk.40` MTP depth-4 / Lookup-4 probe |
| `B=6` | 69.21 ms | **55.60 ms** | **1.24x** (`-13.61 ms`) | Prompt-Lookup-5 (Small-B WMMA active) |
| `B=8` | 82.22 ms | **64.46 ms** | **1.28x** (`-17.76 ms`) | Prompt-Lookup-7 (`82.86 tok/s` synthetic, `0.0 ms` draft) |

Real-world end-to-end verification on `Strix-Q4K-Hadamard` (`strix-serve --mtp 1 --mtp-adaptive --prompt-lookup --lookup-max 6`):
- **`eval_grand_suite_v2.py` (200-pt native tool suite)**: **`164/200` (25/30, +14 pts over `llama.cpp`)**, **`34.4 tok/s`** avg (peak **`51.3 tok/s`**), **`337.6 tok/s`** prefill (+33.2% over `llama.cpp`).
- **`eval_v3_weakness_gauntlet.py` (180-pt)**: **`105/180`**, **`33.7 tok/s`** avg (peak **`42.8 tok/s`** on cached Turn-2 tool repair with `91.7%` lookup acceptance), **`359.5 tok/s`** prefill, **`255.9 s`** wall (-18.2% vs `llama.cpp`'s `312.8 s`).
- **`qwen4_agentic_sweep.py` (6-tier up to 10.2K tok)**: **`6/6 PASS`**, **`45.1 tok/s`** Test 1, **`0.25 s` TTFT / `37.6 tok/s`** Test 5 cached.
- **Realistic C# file refactoring (`384` gen tok)**: `31.4 tok/s` plain -> `35.3 tok/s` MTP-only -> **`48.5–60.6 tok/s`** Hybrid-6 (`78–91%` lookup accept rate, zero prose false positives).

Verified `UD-Q4_K_XL` live EVO-X1 suite (`--ctx 131072 --batch 512 --kv int8 --mtp 1 --mtp-adaptive --prompt-lookup --lookup-max 6`, `effort=off`):
- **CRT-fixed V3 Weakness Gauntlet (`180-pt`)**: **`135/180` (`9/12`, +30 pts over `Strix-Q4K-Hadamard`)**, **`33.0 tok/s`** avg `tg`, **`378.4 tok/s`** `pp`, **`231.5 s`** wall (100% on Long-Context, C# Systems, SQL, and Agent).
- **44-Item 6-Axis Extended Limits Suite**: **`39/44` (`88.64%`)** standalone in fast `effort=off` mode (**`8/8`** `long_horizon` up to `21.9K` actual prompt tokens, **`10/10`** `sycophancy`, **`6/6`** `agentic_root_cause`, **`7/7`** balanced controls, `425.0 pp / 30.7 tg tok/s`).
- **Paired with `Glacier.MemEx.Gateway --enable-symbolic-verifier` (Pattern B+ fail-open post-hoc Python verifier, `tools=[]` across all turns)**: **`43/44` (`97.73%`)** strict (`+4 W→R` fixing all 4 symbolic failures, **`0` `R→W`**, **`7/7`** controls, Brier **`0.0202`** [`-78.1%`], ECE-5 **`0.0039`** [`-95.4%`], **`100%`** live Turn-1 KV prefix reuse, `+15.64%` amortized wall), plus **`150/180`** on V3 (`v3_quant_exact_mod_math` fixed).

Profile details:
- **`Strix-Q4K-Hadamard` (`19.27 GiB`, recommended)**: 256-slice `imatrix` `Q4_K` routed MoE experts, `Q5_K` on edge layers (`blk.0`, `blk.39`), QSA projections, Hyper-Connections, shared experts, and `blk.40` MTP, `Q6_K` `lm_head`, `F16` `ple_conv1d`, zero `Q3_K` tensors, and `H_2048` Walsh-Hadamard rotation on Attn/GDN inputs (`strix.hadamard_attn=true`). Companion GGUF pack: [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF).
- **`Strix-Q3K-Hadamard` (`15.29 GiB`, max speed)**: 256-slice `imatrix` `Q3_K` routed MoE experts + `H_2048` Attn/GDN inputs. Fastest raw token rate (`33.1` plain / `43.8` peak MTP) with modest coding-accuracy trade-off relative to `Strix-Q4K-Hadamard` and `UD-Q4_K_XL`.

### `2026-12-09` R&D Integrated Suite (`Strix-T2A-Outlier24`, EVO-X1 Radeon 890M)

Integrated BEFORE (`63c10b5`) vs AFTER (`6e9ea21`, default ON with zero env overrides: `HybridDrafterRouter`, `CN=16` GDN prefill, concurrent shared-expert overlap, two-stage chunk-extrema greedy LM head; `--ctx 32768 --kv int8 --hadamard` + Engram FP8 + Shortlist 16K + Dec7-Q4_K + DFlash2-Q8 d=5 + `--mtp-adaptive`):

| Benchmark | BEFORE | AFTER | Delta |
| :--- | ---: | ---: | :---: |
| `strix-bench` `pp512` / `pp2048` / `pp8192` / `pp16384` (median-of-3) | `435.0` / `384.2` / `348.1` / `339.4` | **`446.7` / `431.9` / `411.0` / `396.7` tok/s** | **`+2.7%` / `+12.4%` / `+18.1%` / `+16.9%`** |
| `strix-bench` plain decode (`tg128`, no spec) | `31.01 tok/s` | **`33.21 tok/s`** | **`+7.1%`** |
| `strix-bench --bench` (`pp715` / `tg128`, `pp2608` / `tg128`) | `399.1 / 62.81`, `387.9 / 60.77` | **`463.5 / 73.17`**, **`461.9 / 70.42`** | **`+16.5%` / `+15.9%` tg** |
| `strix-serve` `prose_T0` / `prose_T07` | `26.1` / `24.3 tok/s` | **`28.65` / `29.02 tok/s`** | **`+9.8%` / `+19.4%`** |
| `strix-serve` `code_T0` / `code_T07` | `28.2` / `26.2 tok/s` | **`30.30` / `28.67 tok/s`** | **`+7.4%` / `+9.4%`** |
| `strix-serve` `ctx16k_T0` / `ctx16k_T07` | `24.9` / `21.6 tok/s` | **`29.06` / `28.85 tok/s`** | **`+16.7%` / `+33.6%`** |
| `qwen4_agentic_sweep.py` (6-tier) | `6/6 PASS` (`34.2` Turn-2) | **`6/6 PASS`** (`40.5` Turn-2, `51.4` BugFix) | **`+18.4%` Turn-2** |
| `kl_quality_gate.py` & `16K/32K` 3-Needle | Baseline | **`100.00%` tm PASS**, **`3/3` needles** (`25K`/`32K`) | Exact parity |

### `128K` Long-Context Scaling & Multi-Slot GPU Prefix Cache (`--ctx 131072`)

Because 30 of Qwen4's 40 layers are fixed-state Gated DeltaNet recurrences and the remaining 10 QSA layers attend to at most 2,051 Lightning-Indexer-selected KV cells regardless of prompt length, decode throughput stays flat from `32K` all the way past `100K` context.

Live production telemetry on the 64 GiB **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (`--ctx 131072`, `Strix-Q4K-Hadamard`, running concurrently with `Glacier.MemEx.Gateway` and XDNA 2 NPU `flm serve`):

- **Sustained `99K–111K` Context Throughput**: **`41.0–55.2 tok/s`** decode and **`187–251 ms` TTFT** (`99.9%–100.0%` prefix cache hits, **`4.01M` total cached tokens** across a live multi-turn agentic session) — zero context-length decode cliff from `32K -> 111K`, with **`18 GiB` host RAM still free**.
- **Live Production Cross-Session GPU KV Restores**: **`10.41 ms`** for `385 MiB` (`13K` tokens) after idle sleep consolidation dreaming, and **`18.40–20.55 ms`** for `832–963 MiB` (`31K–36K` tokens) after background side-requests.

Controlled 5-request interleaved parity proof (`--ctx 65536`, `qsa_active=1`, `temperature=0.0`, comparing against a clean no-side-request baseline):

| Request | Prompt Tokens | Cache Hit | GPU Restore Time | Server TTFT | Client E2E TTFT | Parity vs Clean Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `req#1` Session A Turn 1 (cold) | 6,136 | 0 (0.0%) | — | 16,429 ms | 16,484 ms | Exact match |
| `req#2` Unrelated Side-Request B (wipes live KV) | 3,007 | 0 (0.0%) | — | 7,746 ms | 7,807 ms | — |
| `req#3` Session A Turn 2 (post-3K wipe) | 6,198 | **6,159 (99.4%)** | **4.72 ms** (216.1 MiB) | **277 ms** | 283 ms (base 258 ms) | **100% token-exact** |
| `req#4` Longer Side-Request C (7.5K > Session A) | 7,499 | 0 (0.0%) | — | 20,101 ms | 20,109 ms | — |
| `req#5` Session A Turn 3 (post-7.5K wipe) | 6,266 | **6,236 (99.5%)** | **4.97 ms** (218.0 MiB) | **237 ms** | 244 ms (base 232 ms) | **100% token-exact** |

UMA memory headroom after populating all 4 slots at 64K context: **31 GiB available**.

### `INT8` QSA+MTP KV Cache, `B=512` Multi-CB Prefill & `256K` 3-Needle Scaling (`--kv int8 --batch 512`)

To push long-context capacity past `128K` without exhausting unified memory or hitting Mesa RADV ~2 s compute TDR timeouts on large prefill chunks:

- **Per-64 Symmetric `INT8` QSA + MTP KV Cache (`--kv fp16|int8`)**: Quantizes `K` and `V` (`[max_seq, 2, 256]`) into `int8_t` with per-64 FP16 scales (`528 B/tok` vs `1,024 B/tok` FP16, isolating RoPE `[0..63]` inside block 0 while keeping Lightning Indexer keys in FP16 for exact Top-512 block selection). Cuts 11-layer QSA+MTP cache size by **`41.9%`** (`3.18 -> 1.85 GiB/slot` at `128K`), saves **`3.25 GiB`** in the state arena at `128K` (`5.75 -> 2.50 GiB`), and shrinks 32K prefix cache slots by **`38.9%`** (`3,518 -> 2,150 MiB`, reducing cross-session GPU restore latency **`6.02 -> 4.61 ms`**).
- **`B=512` Default Prefill + 10-Layer Multi-CB Splitting**: Splits large prefill chunks (`>= 512`) into 10-layer Vulkan command buffer submissions, eliminating RADV `amdgpu` context-loss TDRs while raising prompt throughput **`+5–14%`** over `B=256` (`--batch 1024` also supported; `B=2048` rejected as slower with `+1.75 GiB` scratch).
- **Multi-Query `QSA_ROWS` Indexer & Deterministic `subgroupExclusiveAdd` Emit**: Evaluates `NQ` verify queries in registers against one pass of `k_pool` with `BLKS_PER_SG=16` and `uvec2` loads, and fixes `atomicAdd` block-emission non-determinism on prompts `> 2,051` tokens.
- **Near-Tail / Previous-Message-Boundary Prefix Checkpointing**: Automatically checkpoints the 2nd-to-last `<|im_start|>` turn boundary (or `N - 512` raw tail), raising turn-edit prefix hits to **`99.6%`** (`7,764 / 7,794` tokens; **`12.8x`** live `strix-serve` TTFT speedup, `2,257 -> 176.5 ms`).

Verified 3-needle (`[A=1 B=1 G=1]`) long-context runs on the **GMKtec NucBox EVO-X1** (Radeon 890M, 46 GiB allocatable UMA, `T2Safe-Colab`, `--batch 512`):

| Context & KV Mode | Prompt Tokens | Total UMA | State Arena | Prefill (`pp`) | Decode (`tg`) | 3-Needle Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `32K` (`fp16`) | 33,013 | 20.50 GiB | — | **436.3 tok/s** (`75.7 s`) | 33.34 tok/s | **3 / 3** |
| `32K` (`int8`) | 33,013 | **20.25 GiB** | — | 419.7 tok/s (`78.7 s`) | **35.63 tok/s** | **3 / 3** |
| `128K` (`fp16`) | 131,344 | 25.00 GiB | 5.75 GiB | **341.8 tok/s** (`384.3 s`) | **30.99 tok/s** | **3 / 3** |
| `128K` (`int8`) | 131,344 | **21.75 GiB** | **2.50 GiB (-3.25 GiB)** | 334.1 tok/s (`393.2 s`) | 28.47 tok/s | **3 / 3** |
| `256K` (`int8`) | 262,376 | **25.25 GiB** | **6.00 GiB** | 259.2 tok/s (`1,012.3 s`) | **25.35 tok/s** | **3 / 3** |

### Real-World Agentic Coding Progression (OpenCode + `Glacier.MemEx.Gateway`)

End-to-end timed builds of multi-file C# / .NET 10 CLI and web applications using OpenCode (`@ai-sdk/openai-compatible`) backed by `Glacier.Strix` (`Strix-Q4K-Hadamard`) behind [`Glacier.MemEx.Gateway`](https://github.com/ian-cowley/Glacier.MemEx):

| Run | Stack State | Total Wall Time | Decode Speed | Prefix Cache Hit | Warm TTFT | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `ConsoleApp02` | Early `UD-Q4_K_XL` + baseline prompts | 386.7 s (`6m 26s`) | ~26 tok/s | ~85% | ~450 ms | Build & pass |
| `ConsoleApp05` | `Strix-Q4K-Hadamard` + MemEx v1 (hit 179s side-request cache wipe) | 377.4 s (`6m 17s`) | 31–33 tok/s | 91% (wiped on side-req) | 220 ms (179s on wipe) | Build & pass |
| **`ConsoleApp06`** | **`Strix-Q4K-Hadamard` + 4-Slot GPU KV Backup + MemEx v2 (utility/domain gated)** | **197.7 s (`3m 17s`)** | **32.3–34.8 tok/s** | **98.88%** | **186–224 ms** | **Build & pass, 28/28 recall follow-through, tool errors 3 -> 1** |

## Building from Source

### Prerequisites (Linux / AMD RDNA 3.5 + Zen 5)

- CMake `>= 3.22`, GCC `>= 13` or Clang `>= 17` (C++20, pthreads; OpenMP optional for standalone `tools/strix_repack_local.cpp`)
- Vulkan SDK / `vulkan-headers`, `vulkan-loader`, Mesa RADV (`>= 24.3`), and `glslc` (from `shaderc`)
- For non-Zen-5 x86_64 CPUs, pass `-DSTRIX_NATIVE_ZNVER5=OFF` to fall back to `-march=native`

### Compile

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Build outputs in `build/`:
- `build/strix-serve` — OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`)
- `build/strix-bench` — Standalone benchmark, interactive CLI, and golden-logit parity verifier
- `build/libglacier_strix.so` — C ABI shared library (`include/strix/strix_api.h`) used by [`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference)
- `build/shaders/*.spv` — Compiled SPIR-V 1.6 compute kernels

## Running `strix-serve`

### 1. Obtain Model Weights & Companion Files

- **Trunk GGUF**: Download `Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf` + `strix_shortlist_16k.bin` from [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF) (or use standard `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`).
- **PLE Engram Table**: Download `Qwen4-35B-A3B-engram-Q8_0.gguf_file` from `unsloth/Qwen4-35B-A3B-GGUF`.
- **Optional**: Rebuild the 16K `Q4_K` MTP shortlist sidecar from any `Qwen4-35B-A3B` GGUF with `python3 tools/build_lmhead_sidecar.py`.

### 2. Launch the Server

```bash
./build/strix-serve \
  --model /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --host 127.0.0.1 \
  --port 8086 \
  --ctx 131072 \
  --batch 512 \
  --kv int8 \
  --mtp 1 \
  --mtp-adaptive \
  --prompt-lookup \
  --lookup-max 6
```

`strix-serve` reads `strix.hadamard_attn` and `strix.hadamard_moe_in` directly from GGUF metadata, enabling online FWHT automatically on Hadamard-rotated checkpoints while leaving standard `UD-Q4_K_XL` checkpoints unrotated. Prompt-Lookup (`--no-prompt-lookup` disables, `--lookup-max <3..7>`) and `HybridDrafterRouter` (`--hybrid-router` default ON when both `DFlash2` and `blk.40` MTP are loaded, `--no-hybrid-router` disables, `--drafter-long-ctx 8192`) are active by default. Env opt-outs: `STRIX_GDN_C16=0`, `STRIX_SHARED_OVERLAP=0`, `STRIX_LMHEAD_EXTREMA=0`. Use `--kv int8` (recommended for `128K–256K` contexts and multi-slot prefix caching) or `--kv fp16` (default).

### 3. Benchmark, 3-Needle Long-Context & Golden Parity Check

```bash
./build/strix-bench \
  -m /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --ctx 8192 --batch 512 --mtp 1 --mtp-adaptive --bench

# 3-needle long-context & prefix turn-edit verification:
./build/strix-bench \
  -m /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --kv int8 --batch 512 --needle-bench --needle-ctx 32768,131072,262144
./build/strix-bench -m /path/to/model.gguf --kv int8 --batch 512 --ctx 32768 --prefix-bench
```

## Multi-Node Team Dispatch, Disk Prefix Cache & Harness Notes

`strix-serve` (`v0.1.0`, `abi_version: 1` exposed on `GET /health`, `GET /v1/team`, and C ABI `strix_version()` / `strix_abi_version()`) supports encrypted multi-node routing (`--team`, `--link-psk-file`) over `strixs` (`X25519+ML-KEM-768+ChaCha20-Poly1305`), real-time SSE `delta.reasoning_content` streaming when `enable_thinking: true`, and SSE streaming on `POST /v1/team/dispatch` (`"stream": true`, emitting `dispatch_start`, `worker_done`, `synthesis_start`, and `complete`), with soft `prefer_member` routing (for example routing `risks` to a diverse-model node like `gpt-oss-20b` with automatic failover) and persistent `--cache-disk` checkpoints (`1,648` tokens: `71.9 ms` warm hit). Run the end-to-end fleet check with:

```bash
python scripts/bench_fleet.py --lead http://<host>:8085
```

Latest 4-node fleet verification (`bench_fleet.py`, Dec 10): `4/4` healthy peers (`24.42%` aggregate wire savings), SSE dispatch `4/4 OK` (`1.36x` speedup, `1.26x` Neuralese shorthand compression), `code_spsc 46.1 t/s`, `rare_python_ctypes 47.1 t/s`, `prose 36.9 t/s`, and `cross_turn_b_lookup 40.3 t/s`. Future R&D roadmap item: optional GGUF LoRA harness-adapter loading (`Glacier.Studio` tool/edit efficiency) evaluated against `kl_quality_gate.py`.

## Pairing with OpenCode, `Glacier.MemEx.Gateway`, XDNA 2 NPU `small_model`, and MCP Docs

For persistent cross-session episodic memory without breaking prefix caching, place [`Glacier.MemEx.Gateway`](https://github.com/ian-cowley/Glacier.MemEx) on port `8085` in front of `strix-serve` on `127.0.0.1:8086`. On AMD Strix Point APUs, offload OpenCode's background title generation and 20K–32K conversation compaction side-requests to the XDNA 2 NPU via FastFlowLM (`flm serve qwen3.5:4b --port 8087 --ctx-len 32768 --cors 1 --pmode turbo` — `548 tok/s` prefill on a `26.6K`-token compaction with `0 bytes` of 890M GPU VRAM touched), and optionally wire remote MCP documentation servers (`context7`, `microsoft-learn`) so the agent pulls current library APIs instead of guessing from training weights:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "glacier-strix": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Glacier Strix (Qwen4-35B-A3B)",
      "options": {
        "baseURL": "http://<host>:8085/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (Strix-Q4K-Hadamard, 128K)",
          "limit": {
            "context": 131072,
            "output": 8192
          }
        }
      }
    },
    "glacier-npu": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Glacier XDNA 2 NPU (FastFlowLM)",
      "options": {
        "baseURL": "http://<host>:8087/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen3.5:4b": {
          "name": "Qwen3.5-4B (XDNA 2 NPU, 32K)",
          "limit": {
            "context": 32768,
            "output": 4096
          }
        }
      }
    }
  },
  "model": "glacier-strix/qwen4-35b-a3b",
  "small_model": "glacier-npu/qwen3.5:4b",
  "mcp": {
    "servers": {
      "context7": {
        "type": "remote",
        "url": "https://mcp.context7.com/mcp"
      },
      "microsoft-learn": {
        "type": "remote",
        "url": "https://learn.microsoft.com/api/mcp"
      }
    }
  }
}
```

## Repository Layout

- `include/strix/` — Public C ABI (`strix_api.h`) and internal model, GGUF, tokenizer, Engram, AVX-512, and Vulkan headers
- `src/` — Engine core (`qwen4_runner.cpp`, `vk_kernels.cpp`, `vk_runtime.cpp`, `gguf_loader.cpp`, `mtp_speculator.cpp`, `ple_engram.cpp`, `avx512_kernels.cpp`, `tokenizer.cpp`, `csv_svd_lmhead.cpp`, `strix_c_api.cpp`, `strix_main.cpp`, `strix_server.cpp`)
- `shaders/` — GLSL 460 compute shaders (including `gdn_chunk_prefill.comp` `CN=16` & `lm_head_extrema.comp`) compiled to SPIR-V 1.6 at build time
- `tests/` — CTest unit suite (`test_hybrid_router.cpp` / `strix_hybrid_router_tests`)
- `tools/` — `build_lmhead_sidecar.py` (16K `Q4_K` MTP shortlist builder), `kl_quality_gate.py`, and `strix_repack_local.cpp` (local GGUF inspection/repacking tool)

## Related Repositories & Changelog

- [Changelog](CHANGELOG.md) — release history from initial build through `INT8` QSA+MTP KV caching and `B=512` prefill
- [`ian-cowley/Glacier.MemEx`](https://github.com/ian-cowley/Glacier.MemEx) — Episodic memory engine and `Glacier.MemEx.Gateway` transparent OpenAI proxy (Turn-1 frozen recall, idle sleep consolidation, utility-gated domain filtering)
- [`ian-cowley/Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference) — .NET 10 inference host with P/Invoke bindings to `libglacier_strix.so` (`Qwen4StrixNativeModel.cs`)
- [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF) — Pre-built `Strix-Q4K-Hadamard` GGUF and 16K shortlist sidecar

## Known Limits & Trade-Offs

- **Hardware target**: Tuned for Linux Mesa RADV on AMD RDNA 3.5 (`gfx1150`) with 64 GiB unified memory and Zen 5 AVX-512. Other Vulkan 1.3+ GPUs that support `VK_KHR_buffer_device_address`, `VK_KHR_shader_float16_int8`, and `VK_KHR_cooperative_matrix` can compile it with `-DSTRIX_NATIVE_ZNVER5=OFF`, but have not been benchmarked.
- **Hadamard checkpoint compatibility**: `Strix-Q4K-Hadamard` and `Strix-Q3K-Hadamard` rotate Attn/GDN input weights with `H_2048` and require `Glacier.Strix` (not vanilla `llama.cpp`). Standard unrotated `Qwen4-35B-A3B` GGUFs (e.g., `UD-Q4_K_XL`) run out of the box in `Glacier.Strix` without rotation.
- **Server concurrency & memory**: `strix-serve` processes requests serially against a single model instance; multi-slot prefix backup lazily allocates `1.59 GiB` per active slot at `--ctx 65536` (`3.18 GiB/slot` at `--ctx 131072`, capping at 3 slots on systems under 48 GiB UMA).

## License

MIT License — see [LICENSE](LICENSE). `Qwen4-35B-A3B` model weights remain subject to their upstream Apache 2.0 license.
