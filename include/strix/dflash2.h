#pragma once

#include "strix/gguf.h"
#include "strix/qwen4_model.h"
#include "strix/vk_runtime.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strix {

class ShortlistLmHead;

// Native Vulkan 1.4 RADV + Zen 5 DFlash2 Block-Diffusion Speculative Drafter.
// Loads dflash2-Qwen4-35B-A3B-BF16.gguf (81 tensors, 5 GQA layers + dynamic conv + rank-256 selector).
// Generates 7 parallel draft tokens in ONE forward pass (block_size = 8) to feed Glacier.Strix's
// pre-recorded B=8 WMMA + GDN TreeWY verify path.
class DFlash2Drafter {
public:
    static constexpr int32_t kMaxLayers     = 8;
    static constexpr int32_t kMaxTaps       = 8;
    static constexpr int32_t kDefaultWindow = 2048;

    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    bool init(VkRuntime* rt,
              VkKernelDispatch* vk,
              const std::string& gguf_path,
              const std::string& shader_dir,
              int32_t max_target_batch,
              int32_t quant_mode = 2,
              std::string* err = nullptr);
    void destroy();

    bool valid() const { return loaded_; }
    int32_t block_size() const { return block_size_; }           // 8
    int32_t n_draft_tokens() const { return block_size_ - 1; }   // 7
    int32_t mask_token_id() const { return mask_token_id_; }     // 248077
    int32_t n_taps() const { return static_cast<int32_t>(target_layers_.size()); }
    int32_t window_len() const { return sliding_window_; }       // 2048
    int32_t quant_mode() const { return quant_mode_; }           // 0=BF16, 1=Q8_0, 2=Q4_K

    // Returns 0..n_taps-1 if `layer_idx` is a tapped target layer (e.g. 20,24,28,32,36), else -1.
    int32_t target_layer_slot(int32_t layer_idx) const;

    // Record GPU copy of target's pre-attention mixed vector `mixed_bda [batch, 2048]`
    // into interleaved tap buffer `taps_ [batch, n_taps * 2048]`.
    void cmd_record_tap(VkCommandBuffer cb, uint64_t mixed_bda, int32_t tap_slot, uint32_t batch);

    // Record GPU context KV injection from `taps_[0..n_tokens-1]` into DFlash2's 5-layer
    // sliding-window KV ring buffer at positions `[start_pos .. start_pos + n_tokens - 1]`.
    void cmd_inject_context(VkCommandBuffer cb, uint32_t start_pos, uint32_t n_tokens);

    // Execute ONE parallel block-diffusion draft pass (`block_size = 8`: [anchor_tok, MASK x 7])
    // at sequence position `start_pos` and emit `out_draft[0..6]` (7 tokens) via the DFlash2
    // candidate selector. Uses `shortlist` (16K Q4_K, ~0.25 ms) when non-null & valid, else full `output_w`.
    bool draft_block(VkCommandBuffer cb,
                     const Qwen4Weights& target_w,
                     Qwen4Scratch& target_sc,
                     ShortlistLmHead* shortlist,
                     int32_t anchor_tok,
                     int32_t start_pos,
                     int32_t* out_draft,
                     int32_t max_draft = 7,
                     bool use_full_lmhead = false);

    // Sliding-window KV ring buffer backup/restore for multi-turn prefix cache (~20 MB total).
    size_t kv_backup_bytes() const;
    void   cmd_backup_kv(VkCommandBuffer cb, uint64_t dst_bda);
    void   cmd_restore_kv(VkCommandBuffer cb, uint64_t src_bda);

private:
    struct LayerWeights {
        TensorRef attn_norm;       // [2048] F32
        TensorRef attn_conv_base;  // [2048, 2, 2] F32
        TensorRef attn_conv_proj;  // [2048, 512] BF16 or Q8_0
        TensorRef attn_q;          // [2048, 2048] BF16 or Q8_0
        TensorRef attn_k;          // [2048, 256] BF16 or Q8_0
        TensorRef attn_v;          // [2048, 256] BF16 or Q8_0
        TensorRef attn_output;     // [2048, 2048] BF16 or Q8_0
        TensorRef attn_q_norm;     // [128] F32
        TensorRef attn_k_norm;     // [128] F32
        TensorRef ffn_norm;        // [2048] F32
        TensorRef ffn_conv_base;   // [2048, 2, 2] F32
        TensorRef ffn_conv_proj;   // [2048, 512] BF16 or Q8_0
        TensorRef ffn_gate;        // [2048, 6144] BF16 or Q8_0
        TensorRef ffn_up;          // [2048, 6144] BF16 or Q8_0
        TensorRef ffn_down;        // [6144, 2048] BF16 or Q8_0
    };

    TensorRef upload_weight(const std::string& name, int32_t target_quant, std::string* err);

    VkRuntime*        rt_ = nullptr;
    VkKernelDispatch* vk_ = nullptr;
    GgufArchive       archive_{};
    VkMegaArena       arena_{};

    VkComputePipeline p_ops_{};
    VkComputePipeline p_attn_{};
    VkComputePipeline p_q6k_to_q2k_{};
    VkComputePipeline p_gemv_q2k_[4]{}; // MAX_B buckets: 1, 3, 5, 8
    VkComputePipeline p_topk_s1_{};
    VkComputePipeline p_topk_s2_{};

    bool    loaded_          = false;
    int32_t quant_mode_      = 2;
    int32_t n_layers_        = 5;
    int32_t d_model_         = 2048;
    int32_t ffn_dim_         = 6144;
    int32_t n_heads_         = 16;
    int32_t n_kv_heads_      = 2;
    int32_t head_dim_        = 128;
    int32_t vocab_size_      = 248320;
    int32_t block_size_      = 8;
    int32_t mask_token_id_   = 248077;
    int32_t conv_kernel_     = 2;
    int32_t conv_group_      = 16;
    int32_t selector_rank_   = 256;
    int32_t selector_top_k_  = 16;
    int32_t sliding_window_  = 2048;
    int32_t causal_          = 1;
    int32_t max_target_batch_= 512;
    float   rms_eps_         = 1e-6f;
    float   rope_theta_      = 10000000.0f;

    std::vector<int32_t>      target_layers_; // e.g. [20, 24, 28, 32, 36]
    TensorRef                 fc_{};          // [10240, 2048]
    TensorRef                 enc_norm_{};    // [2048] F32
    TensorRef                 out_norm_{};    // [2048] F32
    std::vector<LayerWeights> layers_;

    // Host mmap pointers for CPU selector (zero GPU upload for 254 MB codebooks!)
    const uint16_t* sel_hidden_bf16_ = nullptr; // [256, 2048] BF16
    const uint16_t* sel_prev_bf16_   = nullptr; // [248320, 256] BF16
    const uint16_t* sel_next_bf16_   = nullptr; // [248320, 256] BF16

    // GPU scratch & sliding-window KV ring buffers
    VkBufferRef ctrl_buf_{}; // 32-byte DFlashControlBlock (host-visible for pre-recorded draft CB!)
    VkBufferRef taps_{};       // [max_target_batch, n_taps * 2048] F32
    VkBufferRef inj_h_{};      // [max_target_batch, 2048] F32
    VkBufferRef inj_k_{};      // [max_target_batch, 256] F32
    VkBufferRef inj_v_{};      // [max_target_batch, 256] F32

    VkBufferRef blk_h_{};      // [8, 2048] F32 (host-visible for embedding write & selector read)
    VkBufferRef blk_norm_{};   // [8, 2048] F32
    VkBufferRef blk_conv_{};   // [8, 2048] F32
    VkBufferRef blk_dyn_{};    // [8, 512] F32
    VkBufferRef blk_q_{};      // [8, 2048] F32
    VkBufferRef blk_k_{};      // [8, 256] F32
    VkBufferRef blk_v_{};      // [8, 256] F32
    VkBufferRef blk_attn_{};   // [8, 2048] F32
    VkBufferRef blk_out_{};    // [8, 2048] F32
    VkBufferRef blk_gate_{};   // [8, 6144] F32
    VkBufferRef blk_up_{};     // [8, 6144] F32
    VkBufferRef blk_act_{};    // [8, 6144] F32
    VkBufferRef blk_logits_{}; // [7, 16384] F32 (shortlist logits, host-visible!)
    VkBufferRef topk_ids_{};   // [7, 32] U32 (GPU Top-K candidate indices)
    VkBufferRef topk_vals_{};  // [7, 32] F32 (GPU Top-K candidate logits)
    VkBufferRef q8_q_{};       // [max_target_batch, 10240] int8 (for cmd_linear)
    VkBufferRef q8_ds_{};      // [max_target_batch, 10240/32] vec2

    // Q2_K coarse LM head + 2-stage radix Top-K -> exact Q6_K rescore buffers
    static constexpr uint32_t kRescoreK          = 64u;
    static constexpr uint32_t kDraftPrefixVocab  = 98304u;
    static constexpr int32_t  kRescoreWindowSteps = 32;
    VkBufferRef q2k_head_{};          // [vocab_size, d_model] Q2_K (~166.87 MB, lazy on-GPU quant)
    VkBufferRef topk_scratch_vals_{}; // [7, 2048] F32
    VkBufferRef topk_scratch_ids_{};  // [7, 2048] U32
    VkBufferRef coarse_ids_{};        // [7, kRescoreK] U32 (host-visible for selector ID remap)
    VkBufferRef coarse_vals_{};       // [7, kRescoreK] F32
    VkBufferRef rescore_logits_{};    // [7, kRescoreK] F32

    bool     q2k_ready_            = false;
    uint64_t q2k_src_bda_          = 0;
    uint32_t q2k_src_rows_         = 0;
    uint32_t q2k_src_cols_         = 0;
    int32_t  rescore_mode_         = 1; // 0=off (16K), 1=auto (98K->248K), 2=98K, 3=248K
    int32_t  rescore_248k_window_  = 0;
    int32_t  last_draft_start_pos_ = -1;
    uint64_t last_target_out_bda_  = 0;

    std::vector<float> sel_hidden_f32_; // [rank, D] F32 cached in system RAM
    std::vector<float> h_norm_cache_;   // [B, D] F32 cached copy per draft_block
    std::vector<float> gate_cache_;     // [B - 1, rank] F32 cached selector gates per draft_block
    std::vector<float> cond_cache_;     // [rank] F32 scratch for greedy selector walk
    std::vector<float> mask_emb_f32_;   // [D] F32 cached MASK token embedding (zero WC reads)
    const uint8_t*     mask_emb_src_ = nullptr;

    std::vector<VkBufferRef> kv_k_; // [n_layers] each [2048, 2, 128] F32 (2 MB/layer)
    std::vector<VkBufferRef> kv_v_; // [n_layers] each [2048, 2, 128] F32 (2 MB/layer)

    struct DraftCbSlot {
        VkCommandBuffer cb             = VK_NULL_HANDLE;
        bool            valid          = false;
        uint32_t        n_draft        = 0;
        uint32_t        vocab_mode     = 0; // 0=16K shortlist, 1=98K Q2K->Q6K, 2=248K Q2K->Q6K, 3=full lmhead
        uint32_t        lm_vocab       = 0;
        uint64_t        target_out_bda = 0;
    };
    static constexpr int32_t kMaxDraftCbSlots = 8; // n_draft in 1..7 direct-mapped
    static constexpr int32_t kMaxDraftCbModes = 4; // 0=16K, 1=98K, 2=248K, 3=full
    std::array<std::array<DraftCbSlot, kMaxDraftCbModes>, kMaxDraftCbSlots> draft_cb_cache_{};
};

} // namespace strix
