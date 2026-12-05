# Glacier.Strix

Bare-metal C++20, Vulkan 1.4 RADV, and Zen 5 AVX-512 inference engine built specifically for `Qwen4-35B-A3B` on AMD Strix Point APUs (Ryzen AI 9 HX 370 / Radeon 890M `gfx1150` / 64 GiB LPDDR5X unified memory).

On a single 64 GiB **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (AMD Ryzen AI 9 HX 370, Radeon 890M RDNA 3.5, 64 GiB LPDDR5X-7500 UMA, Fedora 45), `Glacier.Strix` runs `Qwen4-35B-A3B` at **32.1–33.1 tok/s plain decode** (+72–78% over `llama.cpp`), **36.9–43.8 tok/s with adaptive native MTP speculative decoding** (+42–69% over `llama.cpp`), and **432–514 tok/s prompt prefill**, with **2.75 s** cold model load and **4.72 ms** cross-session GPU prefix cache restore across interleaved agent requests.

## Why a Dedicated Engine

`Qwen4-35B-A3B` is a 40-layer hybrid Mixture-of-Experts architecture (`35B` total parameters, `~3B` active per token): 30 Gated DeltaNet recurrent layers interleaved with 10 QSA sparse-attention layers (Lightning Indexer block pooling), 4-stream Hyper-Connections, a `blk.1` PLE 3-gram Engram table, and a native `blk.40` Multi-Token Prediction (MTP) draft layer.

Generic runtimes leave substantial bandwidth on the table on Strix Point unified memory:

- **Direct Vulkan 1.4 RADV + BDA**: Every weight and state buffer uses Vulkan Buffer Device Addresses inside 2 MiB huge-page-aligned mega-arenas (`VkMegaArena`), eliminating descriptor-set churn. Single-token decode and K=2..5 MTP tree verification replay pre-recorded command buffers with zero per-step CPU recording overhead.
- **Fused RDNA 3.5 Compute Shaders**: 26 custom GLSL 460 shaders cover fused MoE `gate+up+SwiGLU` and `down+combine`, direct-FP32 activation GEMV/WMMA (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F32`), fused Gated DeltaNet recurrence and TreeWY speculative state commit, QSA FlashAttention + Lightning Indexer top-k, and online Fast Walsh-Hadamard Transforms (`H_2048`).
- **Adaptive Native MTP + 16K Shortlist**: Uses the model's embedded `blk.40` MTP layer with a dynamic 16K `Q4_K` vocabulary shortlist (auto-registering prompt tokens) and adaptive chain depth (`1..4`) driven by rolling acceptance rate.
- **4-Slot Independent GPU Prefix Cache**: Each slot lazily backs up all 11 QSA + MTP KV and Lightning Indexer caches (`k`, `v`, `idx_k_raw`, `idx_k_pool`) plus all 30 Gated DeltaNet recurrent states and PLE convolution history on GPU (`vkCmdCopyBuffer` + `cmd_copy_f32` in one command buffer, zero CPU write-combined reads). Unrelated side-requests (chat title generation, summarizers, memory consolidation) no longer wipe the active coding session's KV cache.
- **Native Qwen4 XML Tool Calling & OpenAI Server**: `strix-serve` implements the exact Qwen4 chat template, native `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` XML parsing, streaming tool-XML filtering, UTF-8 multi-byte chunk safety, and RFC 8259 UTF-16 surrogate pair decoding.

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

| Engine & Quant Profile | Model Size | Cold Load | Plain Decode (`tg128`) | MTP Decode | Prefill (`pp`) | V2 Coding Suite | V3 Gauntlet | Turn-2 Cached TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` (`UD-Q4_K_XL`, stock) | 22.9 GiB | ~12.0 s | 18.6 tok/s | 25.9 tok/s | 363–429 tok/s | 150 / 200 | 105 / 180 | — |
| `Glacier.Strix` (`UD-Q4_K_XL`, Tier 1) | 22.9 GiB | 3.00 s | 26.5 tok/s (+42%) | 35.4–40.0 tok/s (+36–54%) | 456–514 tok/s | **163 / 200 (+13)** | **135 / 180 (+30)** | **0.27 s** |
| **`Glacier.Strix` (`Strix-Q4K-Hadamard`)** *(daily driver)* | **19.27 GiB** | **2.75 s** | **32.05 tok/s (+72%)** | **36.88 tok/s (+42%)** | **437 tok/s** | — | — | **0.19–0.27 s** |
| `Glacier.Strix` (`Strix-Q3K-Hadamard`) | 15.29 GiB | 1.76 s | **33.10 tok/s (+78%)** | **38.0–43.8 tok/s (+47–69%)** | 432 tok/s | 149 / 200 | 120 / 180 | 0.22 s |

Profile details:
- **`Strix-Q4K-Hadamard` (`19.27 GiB`, recommended)**: 256-slice `imatrix` `Q4_K` routed MoE experts, `Q5_K` on edge layers (`blk.0`, `blk.39`), QSA projections, Hyper-Connections, shared experts, and `blk.40` MTP, `Q6_K` `lm_head`, `F16` `ple_conv1d`, zero `Q3_K` tensors, and `H_2048` Walsh-Hadamard rotation on Attn/GDN inputs (`strix.hadamard_attn=true`). Companion GGUF pack: [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF).
- **`Strix-Q3K-Hadamard` (`15.29 GiB`, max speed)**: 256-slice `imatrix` `Q3_K` routed MoE experts + `H_2048` Attn/GDN inputs. Fastest raw token rate (`33.1` plain / `43.8` peak MTP) with modest coding-accuracy trade-off relative to `Strix-Q4K-Hadamard` and `UD-Q4_K_XL`.

### Multi-Slot Cross-Session GPU Prefix Cache Proof (`--ctx 65536`)

Tested on `Strix-Q4K-Hadamard` with `qsa_active=1` (`> 2051` tokens, activating full QSA KV + Lightning Indexer raw/pooled caches + 30x Gated DeltaNet + PLE + `blk.40` MTP), comparing a 5-request interleaved workload against a clean no-side-request baseline (`temperature=0.0`):

| Request | Prompt Tokens | Cache Hit | GPU Restore Time | Server TTFT | Client E2E TTFT | Parity vs Clean Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `req#1` Session A Turn 1 (cold) | 6,136 | 0 (0.0%) | — | 16,429 ms | 16,484 ms | Exact match |
| `req#2` Unrelated Side-Request B (wipes live KV) | 3,007 | 0 (0.0%) | — | 7,746 ms | 7,807 ms | — |
| `req#3` Session A Turn 2 (post-3K wipe) | 6,198 | **6,159 (99.4%)** | **4.72 ms** (216.1 MiB) | **277 ms** | 283 ms (base 258 ms) | **100% token-exact** |
| `req#4` Longer Side-Request C (7.5K > Session A) | 7,499 | 0 (0.0%) | — | 20,101 ms | 20,109 ms | — |
| `req#5` Session A Turn 3 (post-7.5K wipe) | 6,266 | **6,236 (99.5%)** | **4.97 ms** (218.0 MiB) | **237 ms** | 244 ms (base 232 ms) | **100% token-exact** |

UMA memory headroom after populating all 4 slots at 64K context: **31 GiB available**.

### Real-World Agentic Coding Progression (OpenCode + `Glacier.MemEx.Gateway`)

End-to-end timed builds of multi-file C# / .NET 10 CLI and web applications using OpenCode (`@ai-sdk/openai-compatible`) backed by `Glacier.Strix` (`Strix-Q4K-Hadamard`) behind [`Glacier.MemEx.Gateway`](https://github.com/ian-cowley/Glacier.MemEx):

| Run | Stack State | Total Wall Time | Decode Speed | Prefix Cache Hit | Warm TTFT | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `ConsoleApp02` | Early `UD-Q4_K_XL` + baseline prompts | 386.7 s (`6m 26s`) | ~26 tok/s | ~85% | ~450 ms | Build & pass |
| `ConsoleApp05` | `Strix-Q4K-Hadamard` + MemEx v1 (hit 179s side-request cache wipe) | 377.4 s (`6m 17s`) | 31–33 tok/s | 91% (wiped on side-req) | 220 ms (179s on wipe) | Build & pass |
| **`ConsoleApp06`** | **`Strix-Q4K-Hadamard` + 4-Slot GPU KV Backup + MemEx v2 (utility/domain gated)** | **197.7 s (`3m 17s`)** | **32.3–34.8 tok/s** | **98.88%** | **186–224 ms** | **Build & pass, 28/28 recall follow-through, tool errors 3 -> 1** |

## Building from Source

### Prerequisites (Linux / AMD RDNA 3.5 + Zen 5)

- CMake `>= 3.22`, GCC `>= 13` or Clang `>= 17` (C++20 + OpenMP)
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
  --ctx 65536 \
  --mtp 1 \
  --mtp-adaptive
```

`strix-serve` reads `strix.hadamard_attn` and `strix.hadamard_moe_in` directly from GGUF metadata, enabling online FWHT automatically on Hadamard-rotated checkpoints while leaving standard `UD-Q4_K_XL` checkpoints unrotated.

### 3. Benchmark & Golden Parity Check

```bash
./build/strix-bench \
  -m /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --ctx 8192 --mtp 1 --mtp-adaptive --bench
```

## Pairing with OpenCode & `Glacier.MemEx.Gateway`

For persistent cross-session episodic memory without breaking prefix caching, place [`Glacier.MemEx.Gateway`](https://github.com/ian-cowley/Glacier.MemEx) on port `8085` in front of `strix-serve` on `127.0.0.1:8086`, and point OpenCode at the gateway in `opencode.json`:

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
          "name": "Qwen4-35B-A3B (Strix-Q4K-Hadamard)",
          "limit": {
            "context": 65536,
            "output": 8192
          }
        }
      }
    }
  },
  "model": "glacier-strix/qwen4-35b-a3b"
}
```

## Repository Layout

- `include/strix/` — Public C ABI (`strix_api.h`) and internal model, GGUF, tokenizer, Engram, AVX-512, and Vulkan headers
- `src/` — Engine core (`qwen4_runner.cpp`, `vk_kernels.cpp`, `vk_runtime.cpp`, `gguf_loader.cpp`, `mtp_speculator.cpp`, `ple_engram.cpp`, `avx512_kernels.cpp`, `tokenizer.cpp`, `csv_svd_lmhead.cpp`, `strix_c_api.cpp`, `strix_main.cpp`, `strix_server.cpp`)
- `shaders/` — 26 GLSL 460 compute shaders compiled to SPIR-V 1.6 at build time
- `tools/` — `build_lmhead_sidecar.py` (16K `Q4_K` MTP shortlist builder) and `strix_repack_local.cpp` (local GGUF inspection/repacking tool)

## Related Repositories

- [`ian-cowley/Glacier.MemEx`](https://github.com/ian-cowley/Glacier.MemEx) — Episodic memory engine and `Glacier.MemEx.Gateway` transparent OpenAI proxy (Turn-1 frozen recall, idle sleep consolidation, utility-gated domain filtering)
- [`ian-cowley/Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference) — .NET 10 inference host with P/Invoke bindings to `libglacier_strix.so` (`Qwen4StrixNativeModel.cs`)
- [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF) — Pre-built `Strix-Q4K-Hadamard` GGUF and 16K shortlist sidecar

## Known Limits & Trade-Offs

- **Hardware target**: Tuned for Linux Mesa RADV on AMD RDNA 3.5 (`gfx1150`) with 64 GiB unified memory and Zen 5 AVX-512. Other Vulkan 1.3+ GPUs that support `VK_KHR_buffer_device_address`, `VK_KHR_shader_float16_int8`, and `VK_KHR_cooperative_matrix` can compile it with `-DSTRIX_NATIVE_ZNVER5=OFF`, but have not been benchmarked.
- **Hadamard checkpoint compatibility**: `Strix-Q4K-Hadamard` and `Strix-Q3K-Hadamard` rotate Attn/GDN input weights with `H_2048` and require `Glacier.Strix` (not vanilla `llama.cpp`). Standard unrotated `Qwen4-35B-A3B` GGUFs (e.g., `UD-Q4_K_XL`) run out of the box in `Glacier.Strix` without rotation.
- **Server concurrency & memory**: `strix-serve` processes requests serially against a single model instance; multi-slot prefix backup lazily allocates `1.59 GiB` per active slot at `--ctx 65536` (`6.36 GiB` when all 4 slots are populated, capping at 3 slots on systems under 48 GiB UMA).

## License

MIT License — see [LICENSE](LICENSE). `Qwen4-35B-A3B` model weights remain subject to their upstream Apache 2.0 license.
