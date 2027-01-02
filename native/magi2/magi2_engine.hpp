// SPDX-License-Identifier: MIT
// Native C++20 MAGI-2 Inference Engine (4-Stream mHC, Sinkhorn-20, 4-Axis FourierRoPE,
// GQA Sink-Attention, Clamped SwiGLU7, 16-Head x 256-Expert O_DIRECT MoE [QTIP TCQ 2-Bit & IQ2_XS],
// Full Direct-Vulkan RDNA 2 Wave64 GPU Execution + Double-Buffered Async NVMe O_DIRECT Prefetch).
// Compiles cleanly with -fno-exceptions -fno-rtti on both PS5 prospero-clang18 and Linux x86_64.
#pragma once

#include "magi2_direct_io.hpp"
#include "magi2_format.h"
#include "magi2_quants.h"
#include "magi2_vulkan_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace magi2 {

struct TensorView {
    Magi2TensorEntry     meta{};
    const std::uint8_t * data        = nullptr;
    std::uint64_t        bank_offset = 0;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
    BufferSpan           gpu_span{};
#endif
};

struct ForwardContext {
    std::uint32_t              total = 0;
    std::uint32_t              valid = 0;
    std::uint32_t              sizes[MAGI2_NUM_MODALITIES] = {0, 0, 0};
    bool                       video_prefix_contiguous = true;
    bool                       is_identity_perm = true;
    bool                       use_spark_step = false;
    bool                       force_q8_wire_step = false;
    bool                       use_moe_prune_step = false;
    bool                       fast_edge_wire_step = false;
    bool                       use_fast_gemm = false;
    bool                       profile_kernels = false;
    bool                       compact_q4_scale = false;
    bool                       use_nf3_wire_step = false;
    bool                       nf3_partial_landing = false;
    std::uint32_t              moe_video_topk = 0u;
    std::uint32_t              q8_landing_tail = 10u;
    std::uint64_t              cache_sig = 0ull;
    std::vector<std::int32_t>  perm;       // [total] seq_idx = perm[sorted_idx]
    std::vector<std::int32_t>  inv_perm;   // [total] sorted_idx = inv_perm[seq_idx]
    std::vector<std::int32_t>  mod_sorted; // [total] modality in sorted order
    std::vector<float>         rope_seq;   // [total * head_dim] ([sin | cos]) in seq order
};

struct TpCommChannel {
    using ExchangeFn         = bool (*)(void * user, const void * tx_buf, void * rx_buf, std::size_t nbytes) noexcept;
    using BeginAsyncAsymFn   = bool (*)(void * user, const void * tx_buf, std::size_t tx_bytes, void * rx_buf, std::size_t rx_bytes) noexcept;
    using BeginAsyncStagedFn = bool (*)(void * user, const void * tx_buf, std::size_t tx_ready_init, std::size_t tx_total,
                                        void * rx_buf, std::size_t rx_total, std::size_t rx_milestone) noexcept;
    using CommitTxFn         = void (*)(void * user, std::size_t new_ready) noexcept;
    using AbortStagedFn      = void (*)(void * user) noexcept;
    using WaitFn             = bool (*)(void * user) noexcept;
    using WaitBytesFn        = bool (*)(void * user, std::size_t target_bytes) noexcept;
    ExchangeFn         exchange           = nullptr;
    ExchangeFn         begin_async        = nullptr;
    BeginAsyncAsymFn   begin_async_asym   = nullptr;
    BeginAsyncStagedFn begin_async_staged = nullptr;
    CommitTxFn         commit_tx          = nullptr;
    AbortStagedFn      abort_staged       = nullptr;
    WaitFn             wait_rx_milestone  = nullptr;
    WaitBytesFn        wait_rx_bytes      = nullptr;
    WaitFn             wait_async         = nullptr;
    void *             user               = nullptr;
    int                wire_dtype         = MAGI2_DTYPE_Q4_HYBRID;
};

struct V5TransitionProfile {
    std::uint64_t tr1_rs_gpu_us     = 0;
    std::uint64_t tr1_rs_wait_us    = 0;
    std::uint64_t tr1_ag_gpu_us     = 0;
    std::uint64_t tr1_ag_wait_us    = 0;
    std::uint64_t tr2_rs_gpu_us     = 0;
    std::uint64_t tr2_rs_wait_us    = 0;
    std::uint64_t tr2_ag_gpu_us     = 0;
    std::uint64_t tr2_ag_wait_us    = 0;
    std::uint64_t nvme_wait_us      = 0;
    std::uint64_t nvme_both_idle_us = 0;
    std::uint32_t layers            = 0;
};

inline ForwardContext build_forward_context(
    const std::int32_t * modality_seq,
    std::uint32_t        total,
    std::uint32_t        valid
) {
    ForwardContext ctx;
    ctx.total = total;
    ctx.valid = valid;
    ctx.perm.resize(total);
    ctx.inv_perm.resize(total);
    ctx.mod_sorted.resize(total);
    for (std::uint32_t i = 0; i < total; ++i) {
        ctx.perm[i] = static_cast<std::int32_t>(i);
        const std::int32_t m = modality_seq[i];
        if (m >= 0 && m < MAGI2_NUM_MODALITIES) {
            ctx.sizes[m] += 1u;
        }
    }
    for (std::uint32_t i = 0; i < ctx.sizes[MAGI2_MOD_VIDEO] && i < total; ++i) {
        if (modality_seq[i] != MAGI2_MOD_VIDEO) {
            ctx.video_prefix_contiguous = false;
            break;
        }
    }
    std::stable_sort(ctx.perm.begin(), ctx.perm.end(), [&](std::int32_t a, std::int32_t b) {
        return modality_seq[a] < modality_seq[b];
    });
    for (std::uint32_t sorted_idx = 0; sorted_idx < total; ++sorted_idx) {
        const std::int32_t seq_idx = ctx.perm[sorted_idx];
        if (seq_idx != static_cast<std::int32_t>(sorted_idx)) {
            ctx.is_identity_perm = false;
        }
        ctx.inv_perm[seq_idx] = static_cast<std::int32_t>(sorted_idx);
        ctx.mod_sorted[sorted_idx] = modality_seq[seq_idx];
    }
    return ctx;
}

inline void compute_fourier_rope(
    const float * coords,
    std::uint32_t total,
    std::uint32_t coord_cols,
    std::uint32_t head_dim,
    bool          multimodal,
    float *       out_rope,
    std::uint32_t rope_dim_override = 0u
) {
    const std::uint32_t eff_rope_dim = (rope_dim_override > 0u && rope_dim_override <= head_dim)
                                           ? rope_dim_override
                                           : head_dim;
    const std::uint32_t num_bands = eff_rope_dim / 8u;
    const std::uint32_t num_axes  = multimodal ? 4u : 3u;
    const std::uint32_t half_rope = num_axes * num_bands;
    std::vector<float> bands(num_bands);
    for (std::uint32_t b = 0; b < num_bands; ++b) {
        const float exponent = static_cast<float>(b) / static_cast<float>(num_bands);
        bands[b] = 1.0f / std::pow(10000.0f, exponent);
    }
    std::memset(out_rope, 0, static_cast<std::size_t>(total) * head_dim * sizeof(float));
    const std::uint32_t first = multimodal ? 1u : 0u;
    for (std::uint32_t r = 0; r < total; ++r) {
        const float * c = coords + static_cast<std::size_t>(r) * coord_cols;
        float pos[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        std::uint32_t ax_off = 0;
        if (multimodal) {
            pos[0] = c[0];
            ax_off = 1u;
        }
        for (std::uint32_t a = 0; a < 3u; ++a) {
            const float thw  = c[first + a];
            const float sz   = c[first + 3u + a];
            const float ref  = c[first + 6u + a];
            const float sc   = (ref == 1.0f && sz == 1.0f) ? 1.0f : ((ref - 1.0f) / (sz - 1.0f));
            const float cntr = (a == 0u) ? 0.0f : ((sz - 1.0f) * 0.5f);
            pos[ax_off + a] = (thw - cntr) * sc;
        }
        float * dst = out_rope + static_cast<std::size_t>(r) * head_dim;
        for (std::uint32_t a = 0; a < num_axes; ++a) {
            for (std::uint32_t b = 0; b < num_bands; ++b) {
                const float ang = pos[a] * bands[b];
                const std::uint32_t k = a * num_bands + b;
                dst[k]             = std::sin(ang);
                dst[half_rope + k] = std::cos(ang);
            }
        }
    }
}

inline void compute_sinusoidal_time_1d(
    const float * raw_t,
    std::uint32_t total,
    std::uint32_t valid,
    std::uint32_t dim,
    float *       out_time
) {
    const std::uint32_t half = dim / 2u;
    std::vector<float> freqs(half);
    const float log10k = std::log(10000.0f);
    for (std::uint32_t i = 0; i < half; ++i) {
        freqs[i] = std::exp(-log10k * static_cast<float>(i) / static_cast<float>(half));
    }
    for (std::uint32_t r = 0; r < total; ++r) {
        float * dst = out_time + static_cast<std::size_t>(r) * dim;
        if (r >= valid) {
            std::memset(dst, 0, dim * sizeof(float));
            continue;
        }
        const float p = raw_t[r] * 1000.0f;
        for (std::uint32_t i = 0; i < half; ++i) {
            const float arg = p * freqs[i];
            dst[i]        = std::cos(arg);
            dst[half + i] = std::sin(arg);
        }
    }
}

class Magi2Engine {
public:
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
    struct LongVideoStreamBank {
        const UmaBuffer * buf = nullptr;
        std::uint32_t     r0  = 0u;
        std::uint32_t     r1  = 0u;
    };

    struct LongVideoStreamChunk {
        std::uint32_t sr0      = 0u;
        std::uint32_t cnt      = 0u;
        BufferSpan    str_span = {};
    };

    struct LongVideoWorkspaceLayout {
        std::uint32_t        T                 = 0u;
        std::uint32_t        Tc                = 0u;
        std::uint32_t        active_moe_rings  = 0u;
        std::uint32_t        num_stream_banks  = 0u;
        std::uint32_t        num_chunks        = 0u;
        bool                 full_dense_gu     = false;
        LongVideoStreamBank  stream_banks[4]   = {};
        LongVideoStreamChunk chunks[64]        = {};
        BufferSpan           br_chunk          = {};
        BufferSpan           h_post_full       = {};
        BufferSpan           h_res_full        = {};
        BufferSpan           perm_full         = {};
        BufferSpan           inv_perm_full     = {};
        BufferSpan           mod_full          = {};
        BufferSpan           rope_full         = {};
        BufferSpan           dummy_span        = {};
        BufferSpan           rot_x_chunk       = {};
        BufferSpan           xnorm_chunk       = {};
        BufferSpan           shared_dn_chunk   = {};
        BufferSpan           mod_dn_chunk      = {};
        BufferSpan           k_full            = {};
        BufferSpan           v_full            = {};
        BufferSpan           g_full            = {};
        BufferSpan           q_full            = {};
        BufferSpan           k_cent_full       = {};
        BufferSpan           spark_tbl_chunk   = {};
        BufferSpan           dense_gu_span     = {};
        BufferSpan           attn_out_full     = {};
        BufferSpan           attn_qkv_i8       = {};
        BufferSpan           attn_qkv_sc       = {};
        BufferSpan           attn_prj_i8       = {};
        BufferSpan           attn_prj_sc       = {};
        BufferSpan           split_full        = {};
        BufferSpan           heads_out_full    = {};
        BufferSpan           wire_tx_chunk     = {};
        BufferSpan           wire_rx_chunk     = {};
        BufferSpan           wire_rx_ag_chunk  = {};
        BufferSpan           router_eids_full  = {};
        BufferSpan           router_probs_full = {};
    };
#endif

    Magi2Engine() = default;
    ~Magi2Engine() noexcept { release_gpu_buffers(); }

    Magi2Engine(const Magi2Engine &) = delete;
    Magi2Engine & operator=(const Magi2Engine &) = delete;

    bool load_runtime(const std::string & dir_path, bool try_vulkan = true) noexcept {
        release_gpu_buffers();
        runtime_dir_ = dir_path;
        if (try_vulkan) {
            vk_ctx_.init();
        }
        const char * candidates[3] = {
            "magi2-head.mg2trk",
            "magi2-tail.mg2trk",
            "magi2-standalone.mg2trk",
        };
        std::string trk_path;
        for (const char * c : candidates) {
            std::string p = dir_path + "/" + c;
            if (::access(p.c_str(), R_OK) == 0) {
                trk_path = p;
                break;
            }
        }
        if (trk_path.empty()) return false;
        if (!load_trunk_file(trk_path.c_str())) return false;

        moe_readers_.clear();
        moe_readers_.resize(hdr_.num_layers_total);
        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/moe_layer_%02u.mg2moe", l);
            std::string mpath = dir_path + fname;
            if (::access(mpath.c_str(), R_OK) == 0) {
                if (!moe_readers_[l].open(mpath.c_str())) {
                    return false;
                }
            }
        }

        std::size_t max_stride = 4096;
        std::uint32_t max_eph = hdr_.moe_experts_per_head > 0 ? hdr_.moe_experts_per_head : 1u;
        for (const auto & r : moe_readers_) {
            if (r.is_open()) {
                if (r.header().expert_stride_bytes > max_stride) {
                    max_stride = static_cast<std::size_t>(r.header().expert_stride_bytes);
                }
                if (r.header().experts_per_head > max_eph) {
                    max_eph = r.header().experts_per_head;
                }
            }
        }

        if (!moe_ring_[0].allocate(max_stride, MAGI2_O_DIRECT_ALIGN) ||
            !moe_ring_[1].allocate(max_stride, MAGI2_O_DIRECT_ALIGN)) {
            return false;
        }

        std::uint64_t ring_budget = moe_ring_[0].size() + moe_ring_[1].size();
        test_long_cap_tokens_ = 0u;
        if (const char * env_lcap = std::getenv("MAGI2_TEST_LONG_CAP_TOKENS")) {
            const long v = std::strtol(env_lcap, nullptr, 10);
            if (v >= 128 && v <= 65536) {
                test_long_cap_tokens_ = static_cast<std::uint32_t>(v);
            }
        }
        (void)moe_stripe_store_.open(dir_path.c_str());
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready()) {
            const std::uint64_t raw_hb = static_cast<std::uint64_t>(max_eph) * max_stride;
            const std::uint64_t padded_16k_hb = raw_hb + 2ull * MAGI2_PS5_PAGE_ALIGN;
            const std::uint64_t stripe_unit = static_cast<std::uint64_t>(MAGI2_NUM_MOE_STRIPES) * MAGI2_PS5_PAGE_ALIGN;
            const std::size_t   aligned_stripe_hb = static_cast<std::size_t>(
                ((padded_16k_hb + stripe_unit - 1ull) / stripe_unit) * stripe_unit);
            const std::size_t head_ring_bytes = std::max(
                aligned_stripe_hb,
                moe_stripe_store_.is_open() ? moe_stripe_store_.required_head_buffer_bytes() : aligned_stripe_hb);
        gpu_moe_ring_lead_[0] = gpu_moe_ring_lead_[1] = gpu_moe_ring_lead_[2] = gpu_moe_ring_lead_[3] = gpu_moe_ring_lead_[4] = 0u;
            if (!vk_ctx_.alloc_uma_buffer(head_ring_bytes, gpu_moe_ring_[0]) ||
                !vk_ctx_.alloc_uma_buffer(head_ring_bytes, gpu_moe_ring_[1]) ||
                !vk_ctx_.alloc_uma_buffer(head_ring_bytes, gpu_moe_ring_[2])) {
                return false;
            }
            n_moe_rings_ = 3u;
            if (hdr_.moe_num_heads >= 4u && vk_ctx_.alloc_uma_buffer(head_ring_bytes, gpu_moe_ring_[3])) {
                n_moe_rings_ = 4u;
            }
            ring_budget = gpu_moe_ring_[0].size + gpu_moe_ring_[1].size + gpu_moe_ring_[2].size +
                          gpu_moe_ring_[3].size + gpu_moe_ring_[4].size;

            const std::uint32_t owned_count = (hdr_.layer_end_inclusive >= hdr_.layer_start)
                                                  ? (hdr_.layer_end_inclusive - hdr_.layer_start + 1u)
                                                  : 0u;
            const std::size_t lut_total = static_cast<std::size_t>(1u + owned_count) * MAGI2_QTIP_LUTS_BYTES;
            if (!vk_ctx_.alloc_uma_buffer(lut_total, gpu_moe_luts_)) {
                return false;
            }
            // Slot 0: packed 512-entry IQ2_XS lattice codebook (256 uint32s)
            auto * grid_u32 = reinterpret_cast<std::uint32_t *>(gpu_moe_luts_.mapped);
            for (std::uint32_t i = 0; i < 256u; ++i) {
                grid_u32[i] = static_cast<std::uint32_t>(magi2_kgrid_2bit_512[2u * i + 0u]) |
                              (static_cast<std::uint32_t>(magi2_kgrid_2bit_512[2u * i + 1u]) << 16u);
            }
            // Slots 1..owned_count: per-layer [gu_lut | dn_lut] QTIP or W3A8 codebooks
            for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
                if (l < moe_readers_.size() && moe_readers_[l].is_open()) {
                    const std::size_t slot_off = static_cast<std::size_t>(1u + (l - hdr_.layer_start)) * MAGI2_QTIP_LUTS_BYTES;
                    if (moe_readers_[l].qtip_luts()) {
                        std::memcpy(gpu_moe_luts_.mapped + slot_off, moe_readers_[l].qtip_luts(), MAGI2_QTIP_LUTS_BYTES);
                    } else if (moe_readers_[l].w3a8_codebooks()) {
                        std::memcpy(gpu_moe_luts_.mapped + slot_off, moe_readers_[l].w3a8_codebooks(), 64u);
                    }
                }
            }

            // Pre-allocate full 15,360-token (640x352 5s @ 12.5fps) GPU workspace upfront on 482B runtime load
            // so runtime /warmup and /denoise_loop requests NEVER reallocate or fragment PS5 RADV VkDeviceMemory!
            if ((hdr_.num_layers_total >= 20u || test_long_cap_tokens_ > 0u) && can_use_gpu_layers()) {
                const std::uint32_t boot_ws_T = (test_long_cap_tokens_ > 0u) ? test_long_cap_tokens_ : 15360u;
                while (!ensure_gpu_workspace(boot_ws_T) && n_moe_rings_ > 3u) {
                    --n_moe_rings_;
                    vk_ctx_.free_uma_buffer(gpu_moe_ring_[n_moe_rings_]);
                    ring_budget = gpu_moe_ring_[0].size + gpu_moe_ring_[1].size + gpu_moe_ring_[2].size +
                                  gpu_moe_ring_[3].size + gpu_moe_ring_[4].size;
                }
                if (ws_cap_tokens_ < boot_ws_T && !ensure_gpu_workspace(boot_ws_T)) {
                    return false;
                }
            }
            const std::uint64_t pre_ws_bytes =
                ws_streams_buf_.size + ws_branch_buf_.size + ws_scratch_a_buf_.size +
                ws_scratch_c_buf_.size + ws_scratch_bcd_buf_.size + ws_moe_buf_.size + ws_v3_buf_.size +
                ws_moe_unpack_buf_[0].size + ws_moe_unpack_buf_[1].size +
                ws_moe_unpack_buf_[2].size + ws_moe_unpack_buf_[3].size +
                ws_tp_wire_buf_.size + gpu_moe_luts_.size;
            std::uint64_t trunk_sum = 0;
            for (std::uint64_t b : bank_used_) trunk_sum += b;
            static constexpr std::uint64_t kPs5SafeDirectBudget = 11264ull << 20; // Leaves >= 2.5 GiB free Direct-RAM above OS floor
            const std::uint64_t hw_heap = vk_ctx_.device_local_heap_bytes();
            const std::uint64_t eff_cap = (hw_heap > 0u) ? std::min<std::uint64_t>(hw_heap, kPs5SafeDirectBudget)
                                                         : kPs5SafeDirectBudget;
            const std::uint64_t eff_ws_bytes = (pre_ws_bytes > 0u)
                                                   ? pre_ws_bytes
                                                   : ((hdr_.tp_degree == 2u) ? (4600ull << 20) : (5000ull << 20));
            static constexpr std::uint64_t kSafeFloorBytes = 512ull << 20;
            if (hdr_.num_layers_total >= 20u && head_ring_bytes > 0u &&
                trunk_sum + ring_budget + eff_ws_bytes + kSafeFloorBytes + head_ring_bytes <= eff_cap) {
                const std::uint64_t spare = eff_cap - (trunk_sum + ring_budget + eff_ws_bytes + kSafeFloorBytes);
                const std::uint32_t max_heads = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(8u, spare / head_ring_bytes));
                const std::uint32_t heads_per_bank = static_cast<std::uint32_t>(
                    std::max<std::size_t>(1u, std::min<std::size_t>(max_heads, MAGI2_MAX_BANK_BYTES / head_ring_bytes)));
                std::uint32_t allocated_heads = 0u;
                while (allocated_heads < max_heads) {
                    const std::uint32_t cnt = std::min(heads_per_bank, max_heads - allocated_heads);
                    UmaBuffer cbuf{};
                    if (!vk_ctx_.alloc_uma_buffer(static_cast<std::size_t>(cnt) * head_ring_bytes, cbuf)) {
                        break;
                    }
                    gpu_moe_cache_banks_.push_back(cbuf);
                    ring_budget += cbuf.size;
                    const std::uint32_t bank_id = static_cast<std::uint32_t>(gpu_moe_cache_banks_.size() - 1u);
                    for (std::uint32_t s = 0; s < cnt; ++s) {
                        MoeCacheSlot slot{};
                        slot.bank_idx = bank_id;
                        slot.byte_off = static_cast<std::size_t>(s) * head_ring_bytes;
                        slot.byte_len = head_ring_bytes;
                        gpu_moe_cache_slots_.push_back(slot);
                    }
                    allocated_heads += cnt;
                }
                std::uint32_t c_cursor = 0u;
                for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive && c_cursor < gpu_moe_cache_slots_.size(); ++l) {
                    if (l < moe_readers_.size() && moe_readers_[l].is_open()) {
                        gpu_moe_cache_slots_[c_cursor].layer_idx = l;
                        gpu_moe_cache_slots_[c_cursor].head_idx  = 0u;
                        ++c_cursor;
                    }
                }
            }
        }
#endif

        std::uint64_t act_budget = 768ull << 20;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        const std::uint64_t gpu_ws_total =
            ws_streams_buf_.size + ws_branch_buf_.size + ws_scratch_a_buf_.size +
            ws_scratch_c_buf_.size + ws_scratch_bcd_buf_.size + ws_moe_buf_.size + ws_v3_buf_.size +
            ws_moe_unpack_buf_[0].size + ws_moe_unpack_buf_[1].size +
            ws_moe_unpack_buf_[2].size + ws_moe_unpack_buf_[3].size +
            ws_tp_wire_buf_.size + ws_host_rb_buf_.size + gpu_moe_luts_.size;
        if (gpu_ws_total > 0u) act_budget = gpu_ws_total;
#endif
        budget_ = evaluate_ps5_memory_budget(
            bank_used_.data(),
            static_cast<std::uint32_t>(bank_used_.size()),
            ring_budget,
            act_budget);
        loaded_ = budget_.within_ps5_limits;
        return loaded_;
    }

    bool                       is_loaded() const noexcept { return loaded_; }
    const Magi2TrunkHeader &   header() const noexcept { return hdr_; }
    const MemoryBudgetReport & budget() const noexcept { return budget_; }
    const VulkanDeviceInfo &   vulkan_info() const noexcept { return vk_ctx_.info(); }
    const char *               last_error() const noexcept { return last_err_; }
    bool                       has_moe_stripes() const noexcept { return moe_stripe_store_.is_open(); }
    bool                       moe_stripes_o_direct() const noexcept { return moe_stripe_store_.uses_o_direct(); }
    std::uint32_t              moe_stripes_o_direct_count() const noexcept { return moe_stripe_store_.o_direct_count(); }
    std::uint32_t              stripe_build_progress() const noexcept { return stripe_build_progress_.load(std::memory_order_relaxed); }
    const std::string &        runtime_dir() const noexcept { return runtime_dir_; }
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
    std::uint32_t              moe_unpack_banks() const noexcept { return n_moe_banks_; }
    std::uint32_t              moe_rings() const noexcept { return n_moe_rings_; }
    std::uint64_t              device_local_heap_bytes() const noexcept { return vk_ctx_.device_local_heap_bytes(); }
    std::uint32_t              fast_workspace_tokens() const noexcept { return ws_cap_tokens_; }
    std::uint32_t              max_sequence_tokens() const noexcept {
        const std::uint32_t lv_max = max_long_video_tokens();
        return (lv_max > 0u) ? lv_max : ((ws_cap_tokens_ > 0u) ? ws_cap_tokens_ : 262144u);
    }
#else
    std::uint32_t              moe_unpack_banks() const noexcept { return 0u; }
    std::uint32_t              moe_rings() const noexcept { return 2u; }
    std::uint64_t              device_local_heap_bytes() const noexcept { return 0ull; }
    std::uint32_t              fast_workspace_tokens() const noexcept { return 0u; }
    std::uint32_t              max_sequence_tokens() const noexcept { return 262144u; }
#endif

    std::uint32_t moe_o_direct_layer_count() const noexcept {
        std::uint32_t c = 0u;
        for (const auto & r : moe_readers_) {
            if (r.is_open() && r.uses_o_direct()) ++c;
        }
        return c;
    }

    int moe_first_direct_errno() const noexcept {
        for (const auto & r : moe_readers_) {
            if (r.is_open() && r.first_direct_errno() != 0) return r.first_direct_errno();
        }
        return 0;
    }

    double benchmark_nvme_read_mib_s(std::uint32_t max_heads = 8u) noexcept {
        if (!loaded_ || max_heads == 0u) return 0.0;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        moe_prefetcher_.stop();
        void *      dst_ptr = gpu_moe_ring_[0].mapped;
        std::size_t dst_cap = gpu_moe_ring_[0].size;
#else
        void *      dst_ptr = nullptr;
        std::size_t dst_cap = 0u;
#endif
        if (moe_stripe_store_.is_open() && dst_ptr && dst_cap >= moe_stripe_store_.required_head_buffer_bytes()) {
            return moe_stripe_store_.benchmark_read_mib_s(max_heads, dst_ptr, dst_cap);
        }
        AlignedBuffer fallback;
        std::uint32_t sampled = 0u;
        std::uint64_t total_bytes = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t l = 0u; l < moe_readers_.size() && sampled < max_heads; ++l) {
            if (!moe_readers_[l].is_open()) continue;
            const auto & mh = moe_readers_[l].header();
            const std::uint32_t E = mh.experts_per_head;
            const std::uint32_t h = sampled % (mh.num_heads > 0u ? mh.num_heads : 1u);
            const std::size_t need = static_cast<std::size_t>(E) * mh.expert_stride_bytes + 2u * MAGI2_PS5_PAGE_ALIGN;
            if (!dst_ptr || dst_cap < need) {
                if (fallback.size() < need && !fallback.allocate(need, MAGI2_PS5_PAGE_ALIGN)) return 0.0;
                dst_ptr = fallback.data();
                dst_cap = fallback.size();
            }
            std::size_t lead = 0u;
            if (!moe_readers_[l].read_expert_span_aligned16k(h * E, E, dst_ptr, dst_cap, &lead)) return 0.0;
            total_bytes += static_cast<std::uint64_t>(E) * mh.expert_stride_bytes;
            ++sampled;
        }
        if (sampled == 0u) return 0.0;
        const double dt_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / dt_s;
    }

    bool build_and_activate_stripes(double * out_write_mib_s = nullptr, double * out_read_mib_s = nullptr) noexcept {
        if (!loaded_ || runtime_dir_.empty()) return false;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        moe_prefetcher_.stop();
        void *      ext_buf = gpu_moe_ring_[0].mapped;
        std::size_t ext_cap = gpu_moe_ring_[0].size;
#else
        void *      ext_buf = nullptr;
        std::size_t ext_cap = 0u;
#endif
        if (!moe_stripe_store_.build_from_readers(
                runtime_dir_.c_str(),
                moe_readers_.data(),
                hdr_.num_layers_total,
                ext_buf,
                ext_cap,
                &stripe_build_progress_,
                out_write_mib_s)) {
            std::snprintf(last_err_, sizeof(last_err_), "build_stripes_failed");
            return false;
        }
        if (out_read_mib_s) {
            AlignedBuffer fallback_bench;
            void *      b_ptr = ext_buf;
            std::size_t b_cap = ext_cap;
            const std::size_t req_b = moe_stripe_store_.required_head_buffer_bytes();
            if (!b_ptr || b_cap < req_b) {
                if (fallback_bench.allocate(req_b, MAGI2_PS5_PAGE_ALIGN)) {
                    b_ptr = fallback_bench.data();
                    b_cap = fallback_bench.size();
                }
            }
            *out_read_mib_s = (b_ptr && b_cap >= req_b)
                                  ? moe_stripe_store_.benchmark_read_mib_s(8u, b_ptr, b_cap)
                                  : 0.0;
        }
        return moe_stripe_store_.is_open();
    }

    void set_tp_comm(const TpCommChannel & comm) noexcept { tp_comm_ = comm; }
    void set_active_layer_counter(std::atomic<std::uint32_t> * ctr) noexcept { active_layer_ctr_ = ctr; }
    bool is_tp2() const noexcept { return hdr_.tp_degree == 2u; }
    std::uint32_t global_num_heads_q() const noexcept {
        return hdr_.num_heads_q * std::max<std::uint32_t>(1u, hdr_.tp_degree);
    }

    float * acquire_streams_ptr(std::uint32_t total, std::vector<float> & cpu_fallback) noexcept {
        if (!loaded_ || total == 0u) return nullptr;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (can_use_gpu_layers()) {
            if (can_use_long_video_gpu(total) && ws_streams_.ptr != nullptr) {
                return reinterpret_cast<float *>(ws_streams_.ptr);
            }
            if (ensure_gpu_workspace(total) && ws_streams_.ptr != nullptr) {
                return reinterpret_cast<float *>(ws_streams_.ptr);
            }
            std::snprintf(last_err_, sizeof(last_err_), "gpu_workspace_failed(T=%u):%s", total, vk_ctx_.last_error());
            return nullptr;
        }
#endif
        cpu_fallback.resize(static_cast<std::size_t>(total) * W);
        return cpu_fallback.data();
    }

    // Release per-clip CPU prompt/RoPE caches after a multi-step clip completes so consecutive
    // videos with varying prompt lengths never hit 2x std::vector reallocation spikes in PS5 Flexible RAM.
    void release_transient_cpu_caches() noexcept {
        pa_cache_sig_     = 0ull;
        pa_cache_ctx_sig_ = 0ull;
        pa_cache_ctx_     = ForwardContext{};
        std::vector<float>().swap(pa_cache_text_);
        std::vector<std::uint32_t>().swap(pa_cache_seq_to_tidx_);
    }

    // v12 A-3 / A-7: Pre-warm GPU workspace and enqueue first MoE layer (Layer 2) entry heads NVMe DMA early!
    bool warmup_for_step(std::uint32_t total) noexcept {
        if (!loaded_) return false;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready() && use_v3_gpu()) {
            const std::uint32_t eff_T = std::max(total, 64u);
            LongVideoWorkspaceLayout lv{};
            if (can_use_long_video_gpu(eff_T, &lv)) {
                (void)prefetch_first_moe_layer_entry(lv.active_moe_rings);
                return true;
            }
            if (!ensure_gpu_workspace(eff_T)) return false;
            if (can_v5_overlap_tp2(eff_T)) {
                (void)prefetch_first_moe_layer_entry();
            }
        }
#else
        (void)total;
#endif
        return true;
    }

    // Zero-copy UMA Head entry: PreAdapter + time_features overwrite + sort directly into dst_sorted ([total, W])
    bool run_pre_adapter_and_sort_ptr(
        const float *          x_seq,
        const float *          text_rows,
        const float *          coords_seq,
        std::uint32_t          coord_cols,
        const std::int32_t *   mod_seq,
        const float *          time_seq,
        std::uint32_t          time_dim,
        std::uint32_t          total,
        std::uint32_t          valid,
        ForwardContext &       out_ctx,
        float *                dst_sorted
    ) noexcept {
        if (!loaded_ || !dst_sorted) return false;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        const std::uint32_t g_hq = global_num_heads_q();
        const std::uint32_t rope_dim = (g_hq > 0u && (hdr_.hidden_size % g_hq) == 0u)
                                           ? (hdr_.hidden_size / g_hq)
                                           : hdr_.head_dim;

        const TensorView * vw = find_tensor("pre_adapter.video_embedder.weight");
        const TensorView * vb = find_tensor("pre_adapter.video_embedder.bias");
        const TensorView * aw = find_tensor("pre_adapter.audio_embedder.weight");
        const TensorView * ab = find_tensor("pre_adapter.audio_embedder.bias");
        const TensorView * tw = find_tensor("pre_adapter.text_embedder.weight");
        const TensorView * tb = find_tensor("pre_adapter.text_embedder.bias");
        if (!vw || !vb || !aw || !ab || !tw || !tb) return false;

        // v12 A-3: Kick off Layer 2 entry-head NVMe O_DIRECT DMA immediately before PreAdapter + Layer 0 + Layer 1!
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        LongVideoWorkspaceLayout lv_pa{};
        const bool use_long_pa = vk_ctx_.is_ready() && use_v3_gpu() && can_use_long_video_gpu(total, &lv_pa);
        if (use_long_pa) {
            (void)prefetch_first_moe_layer_entry(lv_pa.active_moe_rings);
        } else if (vk_ctx_.is_ready() && use_v3_gpu() && ensure_gpu_workspace(std::max(total, 64u)) && can_v5_overlap_tp2(total)) {
            (void)prefetch_first_moe_layer_entry();
        }
#endif

        // Fast 64-bit FNV-1a signature over static multi-step inputs (mod_seq + coords_seq + text_rows)
        auto hash_bytes64 = [](std::uint64_t h, const void * data, std::size_t nbytes) noexcept -> std::uint64_t {
            const auto * p8 = static_cast<const std::uint8_t *>(data);
            std::size_t i = 0u;
            for (; i + 8u <= nbytes; i += 8u) {
                std::uint64_t w = 0u;
                std::memcpy(&w, p8 + i, 8u);
                h = (h ^ w) * 1099511628211ull;
            }
            for (; i < nbytes; ++i) {
                h = (h ^ static_cast<std::uint64_t>(p8[i])) * 1099511628211ull;
            }
            return h;
        };
        std::uint64_t sig = 14695981039346656037ull;
        const std::uint32_t meta_hdr[4] = {total, valid, coord_cols, rope_dim};
        sig = hash_bytes64(sig, meta_hdr, sizeof(meta_hdr));
        sig = hash_bytes64(sig, mod_seq, static_cast<std::size_t>(total) * sizeof(std::int32_t));
        sig = hash_bytes64(sig, coords_seq, static_cast<std::size_t>(total) * coord_cols * sizeof(float));

        const bool ctx_hit = (pa_cache_sig_ != 0ull && pa_cache_ctx_sig_ == sig &&
                              pa_cache_ctx_.total == total && pa_cache_ctx_.valid == valid);
        if (ctx_hit) {
            out_ctx = pa_cache_ctx_;
        } else {
            pa_cache_ctx_ = ForwardContext{};
            std::vector<std::uint32_t>().swap(pa_cache_seq_to_tidx_);
            out_ctx = build_forward_context(mod_seq, total, valid);
            out_ctx.rope_seq.resize(static_cast<std::size_t>(total) * hdr_.head_dim);
            compute_fourier_rope(
                coords_seq, total, coord_cols, hdr_.head_dim, true, out_ctx.rope_seq.data(), rope_dim);
            pa_cache_seq_to_tidx_.assign(total, 0u);
            std::uint32_t tc = 0u;
            for (std::uint32_t r = 0u; r < total; ++r) {
                if (mod_seq[r] == MAGI2_MOD_TEXT) {
                    pa_cache_seq_to_tidx_[r] = tc++;
                }
            }
            pa_cache_ctx_sig_ = sig;
            pa_cache_ctx_     = out_ctx;
        }

        const std::uint32_t n_text = out_ctx.sizes[MAGI2_MOD_TEXT];
        if (n_text > 0u && text_rows) {
            sig = hash_bytes64(sig, text_rows, static_cast<std::size_t>(n_text) * hdr_.text_in_channels * sizeof(float));
        }
        if (sig == 0ull) sig = 1ull;
        out_ctx.cache_sig = sig;
        if (ctx_hit) pa_cache_ctx_.cache_sig = sig;
        const std::vector<std::uint32_t> & seq_to_text_idx = pa_cache_seq_to_tidx_;

        // Step-cached GPU text_embedder ([24576, 5120]) using ws_moe_interm_ as output so ws_streams_ is safe
        [[maybe_unused]] bool gpu_text_in_interm = false;
        const std::vector<float> * text_f32_ptr = nullptr;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready() && (use_long_pa || ensure_gpu_workspace(std::max(total, std::max(n_text, 1u))))) {
            const std::size_t tx_bytes = static_cast<std::size_t>(n_text) * hdr_.text_in_channels * sizeof(float);
            const std::size_t ty_bytes = static_cast<std::size_t>(n_text) * W * sizeof(float);
            if (n_text == 0u) {
                gpu_text_in_interm = true;
            } else if (pa_cache_sig_ == sig && pa_cache_text_.size() == static_cast<std::size_t>(n_text) * W) {
                text_f32_ptr = &pa_cache_text_;
                if (ty_bytes <= ws_moe_interm_.range) {
                    std::memcpy(ws_moe_interm_.ptr, pa_cache_text_.data(), ty_bytes);
                    gpu_text_in_interm = true;
                }
            } else if (tx_bytes <= ws_scratch_a_.range && ty_bytes <= ws_moe_interm_.range &&
                       can_gpu_linear_dtype(tw->meta.dtype, hdr_.text_in_channels)) {
                std::memcpy(ws_scratch_a_.ptr, text_rows, tx_bytes);
                const bool ok_te = use_v3_gpu()
                    ? (vk_ctx_.begin_batch() &&
                       record_v3_linear(*tw, tb, W, hdr_.text_in_channels, n_text, 1u,
                                        ws_scratch_a_, ws_moe_interm_, 0u, false, false, false, false, false) &&
                       vk_ctx_.submit_and_wait())
                    : (vk_ctx_.begin_batch() &&
                       record_gpu_linear(*tw, tb, W, hdr_.text_in_channels, n_text, 1u,
                                         ws_scratch_a_, ws_moe_interm_, 0u, false, false) &&
                       vk_ctx_.submit_and_wait());
                if (ok_te) {
                    const bool will_use_gpu_pa =
                        use_v3_gpu() && streams_v3_bf16() &&
                        (reinterpret_cast<const std::uint8_t *>(dst_sorted) == ws_streams_.ptr);
                    if (!will_use_gpu_pa) {
                        std::vector<float>().swap(pa_cache_text_);
                        pa_cache_text_.resize(static_cast<std::size_t>(n_text) * W);
                        std::memcpy(pa_cache_text_.data(), ws_moe_interm_.ptr, ty_bytes);
                        pa_cache_sig_ = sig;
                        text_f32_ptr  = &pa_cache_text_;
                    }
                    gpu_text_in_interm = true;
                }
            }
        }
#endif

        bool pack_streams_bf16 = false;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        pack_streams_bf16 = streams_v3_bf16() && (reinterpret_cast<const std::uint8_t *>(dst_sorted) == ws_streams_.ptr);

        // v12 A-3: 100% GPU PreAdapter (op_mode == 7 in kPipeV3UnpackRot) — replaces ~2,000 ms CPU loop with ~5 ms GPU!
        const std::uint32_t n_vid = out_ctx.sizes[MAGI2_MOD_VIDEO];
        const std::uint32_t n_aud = out_ctx.sizes[MAGI2_MOD_AUDIO];
        const std::size_t x_bytes    = align256(static_cast<std::size_t>(total) * 64u * sizeof(float));
        const std::size_t time_bytes = align256(static_cast<std::size_t>(total) * time_dim * sizeof(float));
        const std::size_t tidx_bytes = align256(static_cast<std::size_t>(std::max(total, 1u)) * sizeof(std::uint32_t));
        if (pack_streams_bf16 && use_long_pa && gpu_text_in_interm &&
            (n_vid + n_aud + n_text == total) && (W % 32u == 0u) &&
            vw->meta.dtype == MAGI2_DTYPE_F32 && vb->meta.dtype == MAGI2_DTYPE_F32 &&
            aw->meta.dtype == MAGI2_DTYPE_F32 && ab->meta.dtype == MAGI2_DTYPE_F32 &&
            hdr_.video_in_channels > 0u && hdr_.video_in_channels <= 64u &&
            hdr_.audio_in_channels > 0u && hdr_.audio_in_channels <= 64u &&
            time_dim <= 64u && (x_bytes + time_bytes + tidx_bytes) <= ws_scratch_a_.range) {
            if (run_long_video_pre_adapter_gpu(
                    lv_pa, x_seq, time_seq, time_dim, seq_to_text_idx, out_ctx, sig,
                    n_vid, n_aud, n_text, *vw, *vb, *aw, *ab)) {
                return true;
            }
        }
        if (pack_streams_bf16 && !use_long_pa && use_v3_gpu() && gpu_text_in_interm &&
            (n_vid + n_aud + n_text == total) && (W % 32u == 0u) &&
            vw->meta.dtype == MAGI2_DTYPE_F32 && vb->meta.dtype == MAGI2_DTYPE_F32 &&
            aw->meta.dtype == MAGI2_DTYPE_F32 && ab->meta.dtype == MAGI2_DTYPE_F32 &&
            hdr_.video_in_channels > 0u && hdr_.video_in_channels <= 64u &&
            hdr_.audio_in_channels > 0u && hdr_.audio_in_channels <= 64u &&
            time_dim <= 64u && (x_bytes + time_bytes + tidx_bytes) <= ws_scratch_a_.range) {
            if (ws_ctx_uploaded_sig_ != sig) {
                std::memcpy(ws_perm_.ptr,     out_ctx.perm.data(),       static_cast<std::size_t>(total) * sizeof(std::int32_t));
                std::memcpy(ws_inv_perm_.ptr, out_ctx.inv_perm.data(),   static_cast<std::size_t>(total) * sizeof(std::int32_t));
                std::memcpy(ws_mod_.ptr,      out_ctx.mod_sorted.data(), static_cast<std::size_t>(total) * sizeof(std::int32_t));
                std::memcpy(ws_rope_.ptr,     out_ctx.rope_seq.data(),   static_cast<std::size_t>(total) * hdr_.head_dim * sizeof(float));
                ws_ctx_uploaded_sig_ = sig;
            }
            std::memcpy(ws_scratch_a_.ptr, x_seq, static_cast<std::size_t>(total) * 64u * sizeof(float));
            if (time_dim > 0u) {
                std::memcpy(ws_scratch_a_.ptr + x_bytes, time_seq, static_cast<std::size_t>(total) * time_dim * sizeof(float));
            }
            if (n_text > 0u) {
                std::memcpy(ws_scratch_a_.ptr + x_bytes + time_bytes, seq_to_text_idx.data(),
                            static_cast<std::size_t>(total) * sizeof(std::uint32_t));
            }
            const BufferSpan xt_span   = sub_span_bytes(ws_scratch_a_, 0u, x_bytes + std::max<std::size_t>(time_bytes, 256u));
            const BufferSpan tidx_span = sub_span_bytes(ws_scratch_a_, x_bytes + time_bytes, tidx_bytes);
            const std::uint32_t time_u32_off = static_cast<std::uint32_t>(x_bytes >> 2u);
            const std::uint32_t col_blks     = W >> 5u;

            auto record_pa_mod = [&](std::uint32_t sr0, std::uint32_t cnt, std::uint32_t in_ch,
                                     const BufferSpan & w_or_txt, const BufferSpan & b_or_tidx) -> bool {
                if (cnt == 0u) return true;
                BufferSpan pspans[6] = {xt_span, w_or_txt, ws_streams_, ws_dummy_, b_or_tidx, ws_perm_};
                PushV3Util ppc{};
                ppc.op_mode        = 7u;
                ppc.rows_or_tokens = cnt;
                ppc.cols_or_dim    = W;
                ppc.param_a        = sr0;
                ppc.param_b        = (in_ch & 0xFFu) | ((time_dim & 0xFFu) << 8u);
                ppc.param_c        = time_u32_off;
                std::uint32_t gx = 0u, gy = 0u;
                split_wg_2d(((cnt + 15u) >> 4u) * col_blks, gx, gy);
                return vk_ctx_.record_dispatch(kPipeV3UnpackRot, pspans, 6u, &ppc, sizeof(ppc), gx, gy, 1u, false);
            };

            if (vk_ctx_.begin_batch() &&
                record_pa_mod(0u,            n_vid,  hdr_.video_in_channels, vw->gpu_span,    vb->gpu_span) &&
                record_pa_mod(n_vid,         n_aud,  hdr_.audio_in_channels, aw->gpu_span,    ab->gpu_span) &&
                record_pa_mod(n_vid + n_aud, n_text, 0u,                     ws_moe_interm_, tidx_span) &&
                vk_ctx_.submit_and_wait()) {
                return true;
            }
        }
#endif
        auto worker = [&](std::uint32_t /*wid*/, std::uint32_t sr_begin, std::uint32_t sr_end) noexcept {
            std::vector<float> row_w(hdr_.text_in_channels > 256 ? hdr_.text_in_channels : 256);
            std::vector<float> row_out;
            if (pack_streams_bf16) row_out.resize(W);
            for (std::uint32_t sr = sr_begin; sr < sr_end; ++sr) {
                const std::uint32_t r = static_cast<std::uint32_t>(out_ctx.perm[sr]);
                const std::int32_t m = mod_seq[r];
                float * dst = pack_streams_bf16 ? row_out.data() : (dst_sorted + static_cast<std::size_t>(sr) * W);
                std::memset(dst, 0, W * sizeof(float));
                if (m == MAGI2_MOD_TEXT) {
                    const std::uint32_t tidx = seq_to_text_idx[r];
                    if (text_f32_ptr && !text_f32_ptr->empty()) {
                        std::memcpy(dst, text_f32_ptr->data() + static_cast<std::size_t>(tidx) * W, W * sizeof(float));
                    } else {
                        const float * tx = text_rows + static_cast<std::size_t>(tidx) * hdr_.text_in_channels;
                        linear_one_row(*tw, W, hdr_.text_in_channels, tx, dst,
                                       reinterpret_cast<const float *>(tb->data), row_w);
                    }
                } else if (m == MAGI2_MOD_AUDIO) {
                    const float * ax = x_seq + static_cast<std::size_t>(r) * 64u;
                    linear_one_row(*aw, W, hdr_.audio_in_channels, ax, dst,
                                   reinterpret_cast<const float *>(ab->data), row_w);
                } else if (m == MAGI2_MOD_VIDEO) {
                    const float * vx = x_seq + static_cast<std::size_t>(r) * 64u;
                    linear_one_row(*vw, W, hdr_.video_in_channels, vx, dst,
                                   reinterpret_cast<const float *>(vb->data), row_w);
                }
                for (std::uint32_t c = 0; c < time_dim && c < W; ++c) {
                    dst[c] = time_seq[static_cast<std::size_t>(r) * time_dim + c];
                }
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
                if (pack_streams_bf16) {
                    auto * dst_u16 = use_long_pa
                        ? long_video_stream_row_bf16_ptr(lv_pa, sr)
                        : (reinterpret_cast<std::uint16_t *>(ws_streams_.ptr) + static_cast<std::size_t>(sr) * W);
                    if (dst_u16) {
                        for (std::uint32_t c = 0; c < W; ++c) {
                            dst_u16[c] = magi2_fp32_to_bf16(dst[c]);
                        }
                    }
                } else
#endif
                {
                    for (std::uint32_t c = 0; c < W; ++c) {
                        dst[c] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(dst[c]));
                    }
                }
            }
        };

        if (total < 128u) {
            worker(0u, 0u, total);
        } else {
            global_cpu_parallel_team().parallel_for(total, worker);
        }
        return true;
    }

    // Head entry wrapper (std::vector overload kept for unit tests)
    bool run_pre_adapter_and_sort(
        const float *          x_seq,
        const float *          text_rows,
        const float *          coords_seq,
        std::uint32_t          coord_cols,
        const std::int32_t *   mod_seq,
        const float *          time_seq,
        std::uint32_t          time_dim,
        std::uint32_t          total,
        std::uint32_t          valid,
        ForwardContext &       out_ctx,
        std::vector<float> &   out_hidden_sorted
    ) noexcept {
        if (!loaded_) return false;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        out_hidden_sorted.resize(static_cast<std::size_t>(total) * W);
        return run_pre_adapter_and_sort_ptr(
            x_seq, text_rows, coords_seq, coord_cols, mod_seq, time_seq, time_dim,
            total, valid, out_ctx, out_hidden_sorted.data());
    }

    bool run_owned_layers_ptr(
        const ForwardContext & ctx,
        float *                hidden_sorted_ptr
    ) noexcept {
        if (!loaded_ || !hidden_sorted_ptr) return false;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (can_use_gpu_layers()) {
            return run_owned_layers_gpu_ptr(ctx, hidden_sorted_ptr);
        }
#endif
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        std::vector<float> tmp(hidden_sorted_ptr, hidden_sorted_ptr + static_cast<std::size_t>(ctx.total) * W);
        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            if (!run_single_layer_cpu(l, ctx, tmp)) return false;
        }
        std::memcpy(hidden_sorted_ptr, tmp.data(), tmp.size() * sizeof(float));
        return true;
    }

    // Run owned layer slice [hdr_.layer_start .. hdr_.layer_end_inclusive]
    bool run_owned_layers(
        const ForwardContext & ctx,
        std::vector<float> &   hidden_sorted
    ) noexcept {
        if (!loaded_) return false;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (can_use_gpu_layers()) {
            return run_owned_layers_gpu_ptr(ctx, hidden_sorted.data());
        }
#endif
        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            if (!run_single_layer_cpu(l, ctx, hidden_sorted)) {
                return false;
            }
        }
        return true;
    }

    // Tail / TP0 exit (pointer version, GPU-accelerated on v3 with 4-thread vectorized CPU fallback)
    bool run_unsort_and_post_adapter_ptr(
        const ForwardContext & ctx,
        const float *          hidden_sorted_ptr,
        const std::int32_t *   mod_seq_opt,
        std::vector<float> &   out_velocity
    ) noexcept {
        const TensorView * fv = find_tensor("post_adapter.final_linear_video.weight");
        const TensorView * fa = find_tensor("post_adapter.final_linear_audio.weight");
        if (!fv || !fa || !hidden_sorted_ptr) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        const std::uint32_t vc = hdr_.video_in_channels;
        const std::uint32_t ac = hdr_.audio_in_channels;
        const std::uint32_t out_dim = std::max(vc, ac);
        out_velocity.assign(static_cast<std::size_t>(T) * out_dim, 0.0f);

#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        LongVideoWorkspaceLayout lv_post{};
        if (use_v3_gpu() && (W % 64u) == 0u &&
            reinterpret_cast<const std::uint8_t *>(hidden_sorted_ptr) == ws_streams_.ptr &&
            can_use_long_video_gpu(T, &lv_post) &&
            can_gpu_linear_dtype(fv->meta.dtype, W) && can_gpu_linear_dtype(fa->meta.dtype, W)) {
            if (run_long_video_post_adapter_gpu(lv_post, ctx, mod_seq_opt, *fv, *fa, out_velocity)) {
                return true;
            }
        }
        if (use_v3_gpu() && (W % 64u) == 0u && !can_use_long_video_gpu(T) && ensure_gpu_workspace(T) &&
            can_gpu_linear_dtype(fv->meta.dtype, W) && can_gpu_linear_dtype(fa->meta.dtype, W)) {
            const bool str_bf16 = streams_v3_bf16();
            const std::size_t row_w_b = static_cast<std::size_t>(W) * sizeof(float);
            std::uint32_t chunk = static_cast<std::uint32_t>(ws_scratch_a_.range / row_w_b);
            if (chunk > 2048u) chunk = 2048u;
            if (chunk >= 64u) chunk &= ~63u;
            const std::size_t vid_b = align256(static_cast<std::size_t>(std::max(chunk, 1u)) * vc * sizeof(float));
            const std::size_t aud_b = align256(static_cast<std::size_t>(std::max(chunk, 1u)) * ac * sizeof(float));
            if (chunk > 0u && (vid_b + aud_b) <= ws_moe_interm_.range) {
                if (reinterpret_cast<const std::uint8_t *>(hidden_sorted_ptr) != ws_streams_.ptr) {
                    if (str_bf16) {
                        auto * dst_u16 = reinterpret_cast<std::uint16_t *>(ws_streams_.ptr);
                        const std::size_t n_el = static_cast<std::size_t>(T) * W;
                        for (std::size_t i = 0u; i < n_el; ++i) dst_u16[i] = magi2_fp32_to_bf16(hidden_sorted_ptr[i]);
                    } else {
                        std::memcpy(ws_streams_.ptr, hidden_sorted_ptr, static_cast<std::size_t>(T) * row_w_b);
                    }
                }
                std::memcpy(ws_inv_perm_.ptr, ctx.inv_perm.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
                const BufferSpan & pa_base = ((vid_b + aud_b) <= ws_pa_rb_.range && ws_pa_rb_.ptr) ? ws_pa_rb_ : ws_moe_interm_;
                BufferSpan vid_span{pa_base.buffer, pa_base.offset, vid_b, pa_base.ptr};
                BufferSpan aud_span{pa_base.buffer, pa_base.offset + vid_b, aud_b, pa_base.ptr + vid_b};
                bool gpu_pa_ok = true;
                for (std::uint32_t r0 = 0u; r0 < T; r0 += chunk) {
                    const std::uint32_t cnt = std::min(chunk, T - r0);
                    BufferSpan norm_span{ws_scratch_a_.buffer, ws_scratch_a_.offset, static_cast<std::size_t>(cnt) * row_w_b, ws_scratch_a_.ptr};
                    BufferSpan c_spans[6] = {ws_streams_, ws_dummy_, norm_span, ws_dummy_, ws_inv_perm_, ws_mod_};
                    PushV3Util cpc{};
                    cpc.op_mode = 3u;
                    cpc.rows_or_tokens = cnt;
                    cpc.cols_or_dim = W;
                    cpc.param_a = r0;
                    cpc.param_e = str_bf16 ? 1u : 0u;
                    std::uint32_t gx = 0u, gy = 0u;
                    split_wg_2d(cnt, gx, gy);
                    if (!vk_ctx_.begin_batch() ||
                        !vk_ctx_.record_dispatch(kPipeV3Comm, c_spans, 6u, &cpc, sizeof(cpc), gx, gy, 1u, false) ||
                        !record_v3_linear(*fv, nullptr, vc, W, cnt, 1u, norm_span, vid_span, 0u, false, false, false, true) ||
                        !record_v3_linear(*fa, nullptr, ac, W, cnt, 1u, norm_span, aud_span, 0u, false, false, false, false) ||
                        !vk_ctx_.submit_and_wait()) {
                        gpu_pa_ok = false;
                        break;
                    }
                    const auto * vp = reinterpret_cast<const float *>(vid_span.ptr);
                    const auto * ap = reinterpret_cast<const float *>(aud_span.ptr);
                    for (std::uint32_t i = 0u; i < cnt; ++i) {
                        const std::uint32_t seq_r = r0 + i;
                        const std::uint32_t sr = static_cast<std::uint32_t>(ctx.inv_perm[seq_r]);
                        const std::int32_t m = mod_seq_opt ? mod_seq_opt[seq_r] : ctx.mod_sorted[sr];
                        float * dst = out_velocity.data() + static_cast<std::size_t>(seq_r) * out_dim;
                        if (m == MAGI2_MOD_VIDEO) {
                            std::memcpy(dst, vp + static_cast<std::size_t>(i) * vc, vc * sizeof(float));
                        } else if (m == MAGI2_MOD_AUDIO) {
                            std::memcpy(dst, ap + static_cast<std::size_t>(i) * ac, ac * sizeof(float));
                        }
                    }
                }
                if (gpu_pa_ok) return true;
            }
        }
#endif

        bool cpu_str_bf16 = false;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        cpu_str_bf16 = streams_v3_bf16() && (reinterpret_cast<const std::uint8_t *>(hidden_sorted_ptr) == ws_streams_.ptr);
#endif
        auto worker = [&](std::uint32_t /*wid*/, std::uint32_t r0, std::uint32_t r1) noexcept {
            std::vector<float> normed(W);
            std::vector<float> scratch_w(W);
            for (std::uint32_t seq_r = r0; seq_r < r1; ++seq_r) {
                const std::uint32_t sr = static_cast<std::uint32_t>(ctx.inv_perm[seq_r]);
                const std::int32_t m = mod_seq_opt ? mod_seq_opt[seq_r] : ctx.mod_sorted[sr];
                if (m != MAGI2_MOD_VIDEO && m != MAGI2_MOD_AUDIO) continue;

                double sq = 0.0;
                if (cpu_str_bf16) {
                    const std::uint16_t * src16 = nullptr;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
                    if (lv_post.num_stream_banks > 0u) {
                        src16 = long_video_stream_row_bf16_ptr(lv_post, sr);
                    } else
#endif
                    {
                        src16 = reinterpret_cast<const std::uint16_t *>(hidden_sorted_ptr) + static_cast<std::size_t>(sr) * W;
                    }
                    for (std::uint32_t j = 0; j < W; ++j) {
                        const float v = magi2_bf16_to_fp32(src16[j]);
                        normed[j] = v;
                        sq += static_cast<double>(v) * v;
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / W) + 1e-6f);
                    for (std::uint32_t j = 0; j < W; ++j) normed[j] *= inv_rms;
                } else {
                    const float * src = hidden_sorted_ptr + static_cast<std::size_t>(sr) * W;
                    for (std::uint32_t j = 0; j < W; ++j) sq += static_cast<double>(src[j]) * src[j];
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / W) + 1e-6f);
                    for (std::uint32_t j = 0; j < W; ++j) normed[j] = src[j] * inv_rms;
                }

                float * dst = out_velocity.data() + static_cast<std::size_t>(seq_r) * out_dim;
                if (m == MAGI2_MOD_VIDEO) {
                    linear_one_row(*fv, vc, W, normed.data(), dst, nullptr, scratch_w);
                } else {
                    linear_one_row(*fa, ac, W, normed.data(), dst, nullptr, scratch_w);
                }
            }
        };

        if (T < 128u) {
            worker(0u, 0u, T);
        } else {
            global_cpu_parallel_team().parallel_for(T, worker);
        }
        return true;
    }

    // Tail exit: unsort via ctx.inv_perm + PostAdapter -> [L, out_dim] FP32 velocity
    bool run_unsort_and_post_adapter(
        const ForwardContext &     ctx,
        const std::vector<float> & hidden_sorted,
        const std::int32_t *       mod_seq_opt,
        std::vector<float> &       out_velocity
    ) noexcept {
        return run_unsort_and_post_adapter_ptr(ctx, hidden_sorted.data(), mod_seq_opt, out_velocity);
    }

    V5TransitionProfile last_v5_profile() const noexcept {
        V5TransitionProfile p{};
        p.tr1_rs_gpu_us  = last_tr1_rs_gpu_us_.load(std::memory_order_relaxed);
        p.tr1_rs_wait_us = last_tr1_rs_wait_us_.load(std::memory_order_relaxed);
        p.tr1_ag_gpu_us  = last_tr1_ag_gpu_us_.load(std::memory_order_relaxed);
        p.tr1_ag_wait_us = last_tr1_ag_wait_us_.load(std::memory_order_relaxed);
        p.tr2_rs_gpu_us  = last_tr2_rs_gpu_us_.load(std::memory_order_relaxed);
        p.tr2_rs_wait_us = last_tr2_rs_wait_us_.load(std::memory_order_relaxed);
        p.tr2_ag_gpu_us  = last_tr2_ag_gpu_us_.load(std::memory_order_relaxed);
        p.tr2_ag_wait_us    = last_tr2_ag_wait_us_.load(std::memory_order_relaxed);
        p.nvme_wait_us      = last_nvme_wait_us_.load(std::memory_order_relaxed);
        p.nvme_both_idle_us = last_nvme_both_idle_us_.load(std::memory_order_relaxed);
        p.layers            = last_prof_layers_.load(std::memory_order_relaxed);
        return p;
    }

    GpuStepTimestampProfile last_gpu_profile() const noexcept {
        std::lock_guard<std::mutex> lk(gpu_prof_mtx_);
        return last_gpu_prof_;
    }

private:
    static std::size_t align256(std::size_t v) noexcept {
        return (v + 255u) & ~static_cast<std::size_t>(255u);
    }

    void release_gpu_buffers() noexcept {
        moe_stripe_store_.close();
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        moe_prefetcher_.stop();
        if (vk_ctx_.is_ready()) {
            vk_ctx_.free_uma_buffer(ws_streams_buf_);
            vk_ctx_.free_uma_buffer(ws_branch_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_a_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_c_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_bcd_buf_);
            vk_ctx_.free_uma_buffer(ws_moe_buf_);
            vk_ctx_.free_uma_buffer(ws_v3_buf_);
            vk_ctx_.free_uma_buffer(ws_moe_unpack_buf_[0]);
            vk_ctx_.free_uma_buffer(ws_moe_unpack_buf_[1]);
            vk_ctx_.free_uma_buffer(ws_moe_unpack_buf_[2]);
            vk_ctx_.free_uma_buffer(ws_moe_unpack_buf_[3]);
            vk_ctx_.free_uma_buffer(ws_tp_wire_buf_);
            vk_ctx_.free_uma_buffer(ws_host_rb_buf_);
            vk_ctx_.free_uma_buffer(gpu_moe_luts_);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[0]);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[1]);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[2]);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[3]);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[4]);
            for (auto & cb : gpu_moe_cache_banks_) {
                vk_ctx_.free_uma_buffer(cb);
            }
            for (auto & b : gpu_banks_) {
                vk_ctx_.free_uma_buffer(b);
            }
        }
        gpu_moe_cache_banks_.clear();
        gpu_moe_cache_slots_.clear();
        gpu_banks_.clear();
        n_moe_banks_ = 2u;
        n_moe_rings_ = 3u;
        ws_half_moe_interm_ = false;
        ws_cap_tokens_ = 0;
        ws_ctx_uploaded_sig_ = 0ull;
        ws_long_ctx_uploaded_sig_ = 0ull;
        prefetched_moe_entry_layer_ = UINT32_MAX;
        prefetched_moe_entry_rings_ = 0u;
        for (auto & s : prefetched_moe_entry_seq_) s = 0u;
#endif
    }

    bool load_trunk_file(const char * path) noexcept {
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        if (!pread_exact(fd, &hdr_, sizeof(Magi2TrunkHeader), 0)) {
            ::close(fd);
            return false;
        }
        if (std::memcmp(hdr_.magic, MAGI2_TRUNK_MAGIC_STR, 8) != 0 || hdr_.version != 1u ||
            hdr_.num_banks == 0 || hdr_.num_banks > 6u) {
            ::close(fd);
            return false;
        }
        std::vector<Magi2TensorEntry> entries(hdr_.num_tensors);
        if (hdr_.num_tensors > 0 &&
            !pread_exact(fd, entries.data(), entries.size() * sizeof(Magi2TensorEntry), sizeof(Magi2TrunkHeader))) {
            ::close(fd);
            return false;
        }

        bank_used_.assign(hdr_.num_banks, 0);
        for (const auto & e : entries) {
            if (e.bank_index >= hdr_.num_banks) {
                ::close(fd);
                return false;
            }
            const std::uint64_t aligned = (bank_used_[e.bank_index] + 255ull) & ~255ull;
            bank_used_[e.bank_index] = aligned + e.byte_length;
            if (bank_used_[e.bank_index] > MAGI2_MAX_BANK_BYTES) {
                ::close(fd);
                return false;
            }
        }

        banks_.clear();
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        gpu_banks_.clear();
        if (vk_ctx_.is_ready()) {
            gpu_banks_.resize(hdr_.num_banks);
            for (std::uint32_t b = 0; b < hdr_.num_banks; ++b) {
                if (!vk_ctx_.alloc_uma_buffer(static_cast<std::size_t>(bank_used_[b]), gpu_banks_[b])) {
                    ::close(fd);
                    return false;
                }
            }
        } else
#endif
        {
            banks_.resize(hdr_.num_banks);
            for (std::uint32_t b = 0; b < hdr_.num_banks; ++b) {
                if (!banks_[b].allocate(static_cast<std::size_t>(bank_used_[b]), MAGI2_O_DIRECT_ALIGN)) {
                    ::close(fd);
                    return false;
                }
            }
        }

        tensors_.clear();
        tensors_.reserve(entries.size());
        std::vector<std::uint64_t> cursors(hdr_.num_banks, 0);
        for (const auto & e : entries) {
            const std::uint64_t off_in_bank = (cursors[e.bank_index] + 255ull) & ~255ull;
            std::uint8_t * dst = nullptr;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
            if (vk_ctx_.is_ready()) {
                dst = gpu_banks_[e.bank_index].mapped + off_in_bank;
            } else
#endif
            {
                dst = banks_[e.bank_index].data() + off_in_bank;
            }
            if (!pread_exact(fd, dst, static_cast<std::size_t>(e.byte_length), e.file_offset)) {
                ::close(fd);
                return false;
            }
            cursors[e.bank_index] = off_in_bank + e.byte_length;
            TensorView tv;
            tv.meta = e;
            tv.data = dst;
            tv.bank_offset = off_in_bank;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
            if (vk_ctx_.is_ready()) {
                tv.gpu_span = make_span(
                    gpu_banks_[e.bank_index],
                    static_cast<std::size_t>(off_in_bank),
                    static_cast<std::size_t>(e.byte_length));
            }
#endif
            tensors_.push_back(tv);
        }
        ::close(fd);
        return true;
    }

    const TensorView * find_tensor(const std::string & name) const noexcept {
        for (const auto & t : tensors_) {
            if (std::strncmp(t.meta.name, name.c_str(), sizeof(t.meta.name)) == 0) {
                return &t;
            }
        }
        return nullptr;
    }

#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
    static bool can_gpu_linear_dtype(std::uint32_t dtype, std::uint32_t cols) noexcept {
        if (cols == 0u || (cols % 64u) != 0u) return false;
        switch (dtype) {
            case MAGI2_DTYPE_F32:     return true;
            case MAGI2_DTYPE_BF16:    return true;
            case MAGI2_DTYPE_Q8_0:    return true;
            case MAGI2_DTYPE_IQ4_XS:  return (cols % 256u) == 0u;
            case MAGI2_DTYPE_W3A8:    return (cols % 256u) == 0u;
            case MAGI2_DTYPE_W4_INT8: return (cols % 256u) == 0u;
            default:                  return false;
        }
    }

    bool has_v3_weights() const noexcept {
        for (const auto & r : moe_readers_) {
            if (r.is_open() && r.header().dtype == MAGI2_DTYPE_W3A8) return true;
        }
        for (const auto & tv : tensors_) {
            if (tv.meta.dtype == MAGI2_DTYPE_W3A8 || tv.meta.dtype == MAGI2_DTYPE_W4_INT8) return true;
        }
        return false;
    }

    bool use_v3_gpu() const noexcept {
        return vk_ctx_.is_ready() && vk_ctx_.info().shader_fp16 && vk_ctx_.info().subgroup_size >= 16u &&
               has_v3_weights();
    }

    bool streams_v3_bf16() const noexcept {
        return use_v3_gpu() && (is_tp2() || hdr_.role == MAGI2_ROLE_STANDALONE);
    }

    std::size_t streams_elem_bytes() const noexcept {
        return streams_v3_bf16() ? 2u : 4u;
    }

    bool can_use_gpu_layers() const noexcept {
        if (!vk_ctx_.is_ready()) return false;
        if (hdr_.head_dim != 128u || hdr_.num_streams != 4u) return false;
        if (hdr_.num_heads_kv == 0u || (hdr_.num_heads_q % hdr_.num_heads_kv) != 0u ||
            (hdr_.num_heads_q / hdr_.num_heads_kv) > 8u) {
            return false;
        }
        if (has_v3_weights() && (!vk_ctx_.info().shader_fp16 || vk_ctx_.info().subgroup_size < 16u)) {
            return false;
        }
        const std::uint32_t d_head = hdr_.split_merge_size / (hdr_.moe_num_heads > 0 ? hdr_.moe_num_heads : 1u);
        for (const auto & r : moe_readers_) {
            if (r.is_open()) {
                const auto dt = r.header().dtype;
                if (dt != MAGI2_DTYPE_IQ2_XS && dt != MAGI2_DTYPE_QTIP_2BIT && dt != MAGI2_DTYPE_W3A8) return false;
                if ((d_head % 256u) != 0u || (hdr_.moe_expert_interm % 256u) != 0u) return false;
            }
        }
        for (const auto & tv : tensors_) {
            if (std::strncmp(tv.meta.name, "block.layers.", 13) == 0) {
                if (tv.meta.ndim >= 2u) {
                    const std::uint32_t cols = static_cast<std::uint32_t>(tv.meta.shape[tv.meta.ndim - 1u]);
                    if (!can_gpu_linear_dtype(tv.meta.dtype, cols)) return false;
                } else if (tv.meta.dtype != MAGI2_DTYPE_F32) {
                    return false;
                }
            }
        }
        return true;
    }

    static void split_wg_2d(std::uint32_t total_wgs, std::uint32_t & gx, std::uint32_t & gy) noexcept {
        if (total_wgs == 0u) {
            gx = 0u;
            gy = 0u;
            return;
        }
        gx = (total_wgs > 16384u) ? 16384u : total_wgs;
        gy = (total_wgs + gx - 1u) / gx;
    }

    bool ensure_gpu_workspace(std::uint32_t T_req) noexcept {
        if (!vk_ctx_.is_ready()) return false;
        const bool v3 = use_v3_gpu();
        const bool need_full_moe_interm = !is_tp2() ||
                                          tp_comm_.wire_dtype == MAGI2_DTYPE_BF16 ||
                                          tp_comm_.wire_dtype == MAGI2_DTYPE_F32;
        if (T_req <= ws_cap_tokens_ && (!ws_half_moe_interm_ || !need_full_moe_interm) &&
            ws_streams_buf_.mapped && ws_branch_buf_.mapped &&
            ws_scratch_a_buf_.mapped && ws_scratch_c_buf_.mapped && ws_scratch_bcd_buf_.mapped && ws_moe_buf_.mapped &&
            (!v3 || (ws_v3_buf_.mapped && ws_host_rb_buf_.mapped &&
                     ws_moe_unpack_buf_[0].mapped && ws_moe_unpack_buf_[1].mapped &&
                     (n_moe_banks_ < 3u || ws_moe_unpack_buf_[2].mapped) &&
                     (n_moe_banks_ < 4u || ws_moe_unpack_buf_[3].mapped)))) {
            return true;
        }
        const std::uint32_t T = std::max(T_req, 64u);
        const std::size_t C = hdr_.hidden_size;
        const std::size_t W = static_cast<std::size_t>(hdr_.num_streams) * C;
        const std::size_t Qsz = static_cast<std::size_t>(hdr_.num_heads_q) * hdr_.head_dim;
        const std::size_t KVsz = static_cast<std::size_t>(hdr_.num_heads_kv) * hdr_.head_dim;
        const std::size_t QKVsz = Qsz + 2u * KVsz;
        const std::size_t F = hdr_.intermediate_size;
        const std::size_t mid = hdr_.split_merge_size;
        const std::size_t H = hdr_.moe_num_heads > 0 ? hdr_.moe_num_heads : 1u;
        const std::size_t d_head = mid / H;
        const std::size_t K = hdr_.moe_top_k > 0 ? hdr_.moe_top_k : 8u;
        const std::size_t E = hdr_.moe_experts_per_head > 0 ? hdr_.moe_experts_per_head : 16u;
        const std::size_t f_exp = hdr_.moe_expert_interm > 0 ? hdr_.moe_expert_interm : 256u;
        const std::size_t f_shr = hdr_.shared_expert_interm;
        const std::size_t f_mod = hdr_.modality_expert_interm;
        const std::size_t tot_exp = H * E;
        const std::size_t eb = v3 ? 2u : 4u; // v3/v5 packs branch/GEMM/Attention/MoE activations in 16-bit (2 B/elem)
        const std::size_t str_eb = streams_elem_bytes();

        const std::size_t sz_streams = align256(T * W * str_eb);
        const std::size_t sz_br_slice = align256(T * C * eb);

        const std::size_t cap_b    = align256(T * std::max(Qsz, mid) * eb);
        const std::size_t cap_c    = align256(T * C * eb);
        const std::size_t cap_kv_g = 2u * align256(T * KVsz * eb) +
                                     align256(T * static_cast<std::size_t>(hdr_.num_heads_q) * 4u);
        const std::size_t cap_d    = std::max(cap_kv_g, align256(T * C * eb));

        const std::size_t max_tiles = (T * K) / 32u + E + 16u;
        const std::size_t cap_idx   = align256(E * 4u) + align256((max_tiles * 4u + T * K) * 4u);
        const std::size_t cap_slots = align256(T * K * 4u);
        const std::size_t cap_probs = align256(T * K * 4u);

        const std::size_t max_rot_cols = std::max({C, F, Qsz, mid, f_shr, f_mod, static_cast<std::size_t>(hdr_.text_in_channels)});
        const std::size_t cap_rotx = align256(T * max_rot_cols * 2u);
        std::size_t off_moe_upk = 0;
        const std::size_t cap_mgu_i8 = align256(std::max<std::size_t>(256u, E * (2u * f_exp) * d_head));
        const std::size_t cap_mdn_i8 = align256(std::max<std::size_t>(256u, E * d_head * f_exp));
        const std::size_t cap_mgu_sc = align256(std::max<std::size_t>(256u, E * (2u * f_exp) * 4u));
        const std::size_t cap_mdn_sc = align256(std::max<std::size_t>(256u, E * d_head * 4u));
        const std::size_t o_mgu_i8 = off_moe_upk; off_moe_upk += cap_mgu_i8;
        const std::size_t o_mdn_i8 = off_moe_upk; off_moe_upk += cap_mdn_i8;
        const std::size_t o_mgu_sc = off_moe_upk; off_moe_upk += cap_mgu_sc;
        const std::size_t o_mdn_sc = off_moe_upk; off_moe_upk += cap_mdn_sc;

        if (sz_streams > MAGI2_MAX_BANK_BYTES || cap_c > MAGI2_MAX_BANK_BYTES || (cap_b + cap_d) > MAGI2_MAX_BANK_BYTES) {
            return false;
        }
        auto free_ws_only = [&]() noexcept {
            vk_ctx_.free_uma_buffer(ws_streams_buf_);
            vk_ctx_.free_uma_buffer(ws_branch_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_a_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_c_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_bcd_buf_);
            vk_ctx_.free_uma_buffer(ws_moe_buf_);
            vk_ctx_.free_uma_buffer(ws_v3_buf_);
            for (std::uint32_t ub = 0u; ub < 4u; ++ub) {
                vk_ctx_.free_uma_buffer(ws_moe_unpack_buf_[ub]);
            }
            vk_ctx_.free_uma_buffer(ws_tp_wire_buf_);
            vk_ctx_.free_uma_buffer(ws_host_rb_buf_);
            n_moe_banks_ = 2u;
            ws_half_moe_interm_ = false;
        ws_cap_tokens_ = 0;
        ws_ctx_uploaded_sig_ = 0ull;
        ws_long_ctx_uploaded_sig_ = 0ull;
        prefetched_moe_entry_layer_ = UINT32_MAX;
        prefetched_moe_entry_rings_ = 0u;
        for (auto & s : prefetched_moe_entry_seq_) s = 0u;
        };

        std::size_t max_w_elems = 256u;
        std::size_t max_w_rows  = 16u;
        std::size_t slot_i8_off[kTrkSlotCnt]{};
        std::size_t slot_i8_len[kTrkSlotCnt]{};
        std::size_t slot_sc_off[kTrkSlotCnt]{};
        std::size_t slot_sc_len[kTrkSlotCnt]{};
        std::size_t trk_i8_sum = 0u;
        std::size_t trk_sc_sum = 0u;
        if (v3) {
            for (const auto & tv : tensors_) {
                if (tv.meta.dtype == MAGI2_DTYPE_W3A8 || tv.meta.dtype == MAGI2_DTYPE_W4_INT8) {
                    std::size_t r = 1u;
                    for (std::uint32_t di = 0; di + 1u < tv.meta.ndim; ++di) r *= static_cast<std::size_t>(tv.meta.shape[di]);
                    const std::size_t k = static_cast<std::size_t>(tv.meta.shape[tv.meta.ndim - 1u]);
                    max_w_elems = std::max(max_w_elems, r * k);
                    max_w_rows  = std::max(max_w_rows, r);
                }
            }
            const std::size_t slot_rows[kTrkSlotCnt] = {
                0u, mid, 2u * f_shr, static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * 2u * f_mod,
                C, static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * C, C,
                static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * QKVsz,
                static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * C,
                std::max<std::size_t>(static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * hdr_.num_heads_q, tot_exp),
            };
            const std::size_t slot_cols[kTrkSlotCnt] = {
                0u, C, C, C, f_shr, f_mod, mid, C, Qsz, std::max<std::size_t>(C, d_head),
            };
            const std::size_t aux_elems_exact = std::max<std::size_t>(
                static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * hdr_.num_heads_q * C,
                tot_exp * d_head);
            for (std::uint32_t s = 1u; s < kTrkSlotCnt; ++s) {
                const std::size_t s_elems = (s == kTrkAux) ? aux_elems_exact : (slot_rows[s] * slot_cols[s]);
                slot_i8_off[s] = trk_i8_sum;
                slot_i8_len[s] = align256(std::max<std::size_t>(256u, s_elems));
                trk_i8_sum += slot_i8_len[s];
                slot_sc_off[s] = trk_sc_sum;
                slot_sc_len[s] = align256(std::max<std::size_t>(256u, slot_rows[s] * 4u));
                trk_sc_sum += slot_sc_len[s];
            }
        }

        std::size_t o_interm = 0u, cap_interm = 0u;
        std::size_t o_sb = 0u, o_sd = 0u;
        std::size_t o_idx[5]{}, o_slots[5]{}, o_probs[5]{};
        bool        aliased_attn_b2  = false;
        bool        aliased_dense_b0 = false;
        bool        aliased_kv_moe   = false;

        auto try_alloc_layout = [&](std::uint32_t req_nb) -> bool {
            free_ws_only();
            aliased_attn_b2  = false;
            aliased_dense_b0 = false;
            aliased_kv_moe   = false;
            const bool alias_mb = (req_nb >= 3u);
            const bool alias_4b = (req_nb >= 4u);
            const bool half_interm = alias_mb && !need_full_moe_interm && (H >= 8u) && (T >= 2048u);
            const std::size_t moe_interm_rows = half_interm ? ((T / 2u) + 128u) : T;
            const std::size_t cap_dense_gu = align256(T * F * eb);
            const std::size_t cap_attn_out = align256(T * Qsz * eb) +
                                             align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(hdr_.num_heads_q) * 130u * 4u);
            const std::size_t off_b2_base = cap_rotx +
                                            slot_i8_len[kTrkAttnQkv] + slot_sc_len[kTrkAttnQkv] +
                                            slot_i8_len[kTrkAttnPrj] + slot_sc_len[kTrkAttnPrj];
            const bool can_alias_dense_b0 = v3 && alias_mb && (cap_dense_gu <= off_moe_upk);
            const bool can_alias_attn_b2  = v3 && alias_mb && ((off_b2_base + cap_attn_out) <= off_moe_upk);
            const std::size_t cur_cap_a = std::max({
                align256(T * QKVsz * eb),
                can_alias_dense_b0 ? static_cast<std::size_t>(256u) : cap_dense_gu,
                align256(T * mid * eb) + (v3 ? align256(moe_interm_rows * K * d_head * 2u) : align256(T * K * d_head * 4u)),
                align256(T * mid * eb) + align256(T * f_shr * eb) + align256(T * f_mod * eb),
                align256(T * f_shr * eb),
                align256(T * f_mod * eb),
                align256(std::min<std::size_t>(T, 512u) * static_cast<std::size_t>(hdr_.text_in_channels) * 4u),
            });
            if (cur_cap_a > MAGI2_MAX_BANK_BYTES) return false;
            cap_interm = align256(std::max({
                moe_interm_rows * K * f_exp * eb,
                T * std::max<std::size_t>(tot_exp, 64u) * 4u,
                can_alias_attn_b2 ? align256(T * Qsz * eb) : cap_attn_out,
                std::min<std::size_t>(T, 512u) * W * 4u,
            }));
            const std::size_t gqa_r_pre    = (hdr_.num_heads_kv > 0u) ? (hdr_.num_heads_q / hdr_.num_heads_kv) : 1u;
            const std::size_t bm_q_pre     = std::max<std::size_t>(1u, 64u / std::max<std::size_t>(1u, gqa_r_pre));
            const std::size_t max_vblk_pre = (T + 63u) / 64u + 2u;
            const std::size_t max_qwgs_pre = (std::min<std::size_t>(T, 16384u) + bm_q_pre - 1u) / bm_q_pre + 4u;
            const std::size_t cap_kcnt_pre = align256(max_vblk_pre * std::max<std::size_t>(1u, hdr_.num_heads_kv) * 64u * 4u);
            const std::size_t cap_spkt_pre = align256(max_qwgs_pre * std::max<std::size_t>(1u, hdr_.num_heads_kv) * 512u * 4u);
            const bool can_alias_kv_moe = v3 && alias_mb && can_alias_attn_b2 &&
                                          ((cap_kv_g + cap_kcnt_pre + cap_spkt_pre) <= cap_interm) &&
                                          (align256(T * C * eb) <= cur_cap_a);
            std::size_t off_bcd = 0u;
            o_sb = off_bcd; off_bcd += cap_b;
            o_sd = off_bcd;
            if (!can_alias_kv_moe) off_bcd += cap_d;

            std::size_t off_moe = 0;
            o_interm = off_moe; off_moe += cap_interm;
            for (std::uint32_t ms = 0u; ms < 5u; ++ms) {
                o_idx[ms]   = off_moe; off_moe += cap_idx;
                o_slots[ms] = off_moe; off_moe += cap_slots;
                o_probs[ms] = off_moe; off_moe += cap_probs;
            }
            if (off_moe > MAGI2_MAX_BANK_BYTES) return false;

            std::size_t off_br = 0;
            std::size_t o_br_in = 0, o_xnorm = 0;
            if (!alias_mb) {
                o_br_in = off_br; off_br += sz_br_slice;
            }
            const std::size_t o_br_out  = off_br; off_br += sz_br_slice;
            if (!alias_mb) {
                o_xnorm = off_br; off_br += sz_br_slice;
            }
            const std::size_t o_hpost   = off_br; off_br += align256(T * 4u * 4u);
            const std::size_t o_hres    = off_br; off_br += align256(T * 16u * 4u);
            const std::size_t o_perm    = off_br; off_br += align256(T * 4u);
            const std::size_t o_invperm = off_br; off_br += align256(T * 4u);
            const std::size_t o_mod     = off_br; off_br += align256(T * 4u);
            const std::size_t o_rope    = off_br; off_br += align256(T * hdr_.head_dim * 4u);
            const std::size_t o_dummy   = off_br; off_br += align256(4096u);
            if (test_long_cap_tokens_ > 0u && T == test_long_cap_tokens_) {
                off_br  = std::max<std::size_t>(off_br,  8ull << 20);
                off_bcd = std::max<std::size_t>(off_bcd, 8ull << 20);
                off_moe = std::max<std::size_t>(off_moe, 16ull << 20);
            }
            const std::size_t eff_cap_a = (test_long_cap_tokens_ > 0u && T == test_long_cap_tokens_)
                                              ? std::max<std::size_t>(cur_cap_a, 8ull << 20)
                                              : cur_cap_a;
            if (off_br > MAGI2_MAX_BANK_BYTES || eff_cap_a > MAGI2_MAX_BANK_BYTES) return false;

            // Optimal DEVICE_LOCAL Garlic GDDR6 bin-packing:
            // - With 5 MoE rings (~571 MiB left in DEVICE_LOCAL): pack branch (189 MiB) + scratch_a (181 MiB) + scratch_c (180 MiB) = 550 MiB (96.3%)!
            // - With <= 4 MoE rings (~912 MiB left in DEVICE_LOCAL): pack streams (720 MiB) + branch (189 MiB) = 909 MiB (99.6%)!
            if (n_moe_rings_ >= 5u) {
                if (!vk_ctx_.alloc_uma_buffer(off_br, ws_branch_buf_) ||
                    !vk_ctx_.alloc_uma_buffer(eff_cap_a, ws_scratch_a_buf_) ||
                    !vk_ctx_.alloc_uma_buffer(cap_c, ws_scratch_c_buf_) ||
                    !vk_ctx_.alloc_uma_buffer(sz_streams, ws_streams_buf_)) {
                    return false;
                }
            } else {
                if (!vk_ctx_.alloc_uma_buffer(sz_streams, ws_streams_buf_) ||
                    !vk_ctx_.alloc_uma_buffer(off_br, ws_branch_buf_) ||
                    !vk_ctx_.alloc_uma_buffer(eff_cap_a, ws_scratch_a_buf_) ||
                    !vk_ctx_.alloc_uma_buffer(cap_c, ws_scratch_c_buf_)) {
                    return false;
                }
            }
            if (!vk_ctx_.alloc_uma_buffer(off_bcd, ws_scratch_bcd_buf_) ||
                !vk_ctx_.alloc_uma_buffer(off_moe, ws_moe_buf_)) {
                return false;
            }

            if (v3) {
                const std::size_t cap_slot0_i8 = align256(max_w_elems);
                const std::size_t cap_slot0_sc = align256(max_w_rows * 4u);
                const std::size_t cap_reid = align256(T * H * K * 4u);
                const std::size_t cap_rprb = align256(T * H * K * 4u);
                const std::size_t max_half_rows = (T / 2u) + 64u;
                const std::size_t cap_wire = (hdr_.tp_degree == 2u)
                    ? (align256(((max_half_rows * C + 31u) / 32u) * 36u) + 512u)
                    : 0u;
                const std::size_t gqa_r    = (hdr_.num_heads_kv > 0u) ? (hdr_.num_heads_q / hdr_.num_heads_kv) : 1u;
                const std::size_t bm_q     = std::max<std::size_t>(1u, 64u / std::max<std::size_t>(1u, gqa_r));
                const std::size_t max_vblk = (T + 63u) / 64u + 2u;
                const std::size_t max_qwgs = (std::min<std::size_t>(T, 16384u) + bm_q - 1u) / bm_q + 4u;
                const std::size_t cap_kcnt = align256(max_vblk * std::max<std::size_t>(1u, hdr_.num_heads_kv) * 64u * 4u);
                const std::size_t cap_spkt = align256(max_qwgs * std::max<std::size_t>(1u, hdr_.num_heads_kv) * 512u * 4u);

                // Lifetime-disjoint aliasing for 4-bank (Desktop 16 GiB) and 3-bank (PS5 11.125 GiB RADV heap, -155 MiB below 2-bank!):
                // - ws_branch_in_ aliases ws_branch_out_; ws_x_norm_ aliases ws_scratch_c_ (-360 MiB)
                // - Bank 1: slot 0 (Dense MLP / fallback scratch; unused on MoE layers)
                // - Bank 2: ws_rot_x_ + kTrkAttnQkv (s=7) + kTrkAttnPrj (s=8) (live in Tr2 RS end .. Tr1 RS; dead across MoE!)
                // - Bank 3 (4-bank only): s=1..5 (kTrkMoeSplit..MDn; dead after Tr1 AG, before Head 7 Peer!)
                std::size_t off_b1 = 0u;
                const std::size_t o_b1_w_i8 = off_b1; off_b1 += cap_slot0_i8;
                const std::size_t o_b1_w_sc = off_b1; off_b1 += cap_slot0_sc;

                std::size_t off_b2 = cap_rotx;
                const std::size_t o_b2_qkv_i8 = off_b2; off_b2 += slot_i8_len[kTrkAttnQkv];
                const std::size_t o_b2_qkv_sc = off_b2; off_b2 += slot_sc_len[kTrkAttnQkv];
                const std::size_t o_b2_prj_i8 = off_b2; off_b2 += slot_i8_len[kTrkAttnPrj];
                const std::size_t o_b2_prj_sc = off_b2; off_b2 += slot_sc_len[kTrkAttnPrj];
                const std::size_t o_b2_attn   = off_b2;
                if (can_alias_attn_b2) off_b2 += cap_attn_out;

                std::size_t off_b3 = 0u;
                std::size_t o_b3_i8[6]{}, o_b3_sc[6]{};
                for (std::uint32_t s = 1u; s <= 5u; ++s) {
                    o_b3_i8[s] = off_b3; off_b3 += slot_i8_len[s];
                    o_b3_sc[s] = off_b3; off_b3 += slot_sc_len[s];
                }

                std::size_t off_v3 = 0u;
                std::size_t o_wi8 = 0u, o_wsc = 0u, o_rotx = 0u;
                std::size_t o_v3_i8[kTrkSlotCnt]{}, o_v3_sc[kTrkSlotCnt]{};
                if (alias_mb) {
                    if (!alias_4b) {
                        for (std::uint32_t s = 1u; s <= 5u; ++s) {
                            o_v3_i8[s] = off_v3; off_v3 += slot_i8_len[s];
                            o_v3_sc[s] = off_v3; off_v3 += slot_sc_len[s];
                        }
                    }
                    o_v3_i8[kTrkMoeMerge] = off_v3; off_v3 += slot_i8_len[kTrkMoeMerge];
                    o_v3_sc[kTrkMoeMerge] = off_v3; off_v3 += slot_sc_len[kTrkMoeMerge];
                    o_v3_i8[kTrkAux]      = off_v3; off_v3 += slot_i8_len[kTrkAux];
                    o_v3_sc[kTrkAux]      = off_v3; off_v3 += slot_sc_len[kTrkAux];
                } else {
                    const std::size_t cap_wi8 = std::max(cap_slot0_i8, trk_i8_sum);
                    const std::size_t cap_wsc = std::max(cap_slot0_sc, trk_sc_sum);
                    o_wi8  = off_v3; off_v3 += cap_wi8;
                    o_wsc  = off_v3; off_v3 += cap_wsc;
                    o_rotx = off_v3; off_v3 += cap_rotx;
                }
                const std::size_t o_kcnt = off_v3;
                if (!can_alias_kv_moe) off_v3 += cap_kcnt;
                const std::size_t o_spkt = off_v3;
                if (!can_alias_kv_moe) off_v3 += cap_spkt;

                // v12 A-1: Place CPU-read router indices/probs + PostAdapter readback in Onion WB HOST_CACHED memory
                const std::size_t cap_pa_rb = align256(2048u * static_cast<std::size_t>(hdr_.video_in_channels + hdr_.audio_in_channels) * 4u);
                std::size_t off_hrb = 0u;
                const std::size_t o_reid  = off_hrb; off_hrb += cap_reid;
                const std::size_t o_rprb  = off_hrb; off_hrb += cap_rprb;
                const std::size_t o_pa_rb = off_hrb; off_hrb += cap_pa_rb;

                const std::uint32_t nb = alias_4b ? 4u : (alias_mb ? 3u : 2u);
                const bool pad_test_lv = (test_long_cap_tokens_ > 0u && T == test_long_cap_tokens_);
                const std::size_t test_b01_floor = pad_test_lv ? (16ull << 20) : 0u;
                const std::size_t bank_req[4] = {
                    std::max(off_moe_upk, test_b01_floor),
                    std::max(alias_mb ? std::max(off_moe_upk, off_b1) : off_moe_upk, test_b01_floor),
                    std::max(alias_mb ? std::max(off_moe_upk, off_b2) : off_moe_upk, pad_test_lv ? sz_streams : 0u),
                    alias_4b ? std::max(off_moe_upk, off_b3) : off_moe_upk,
                };
                if (off_v3 > MAGI2_MAX_BANK_BYTES || !vk_ctx_.alloc_uma_buffer(off_v3, ws_v3_buf_) ||
                    off_hrb > MAGI2_MAX_BANK_BYTES || !vk_ctx_.alloc_uma_buffer(off_hrb, ws_host_rb_buf_, /*prefer_host_cached=*/true)) {
                    return false;
                }
                for (std::uint32_t ub = 0u; ub < nb; ++ub) {
                    if (bank_req[ub] > MAGI2_MAX_BANK_BYTES || !vk_ctx_.alloc_uma_buffer(bank_req[ub], ws_moe_unpack_buf_[ub])) {
                        return false;
                    }
                }
                if (cap_wire > 0u) {
                    if ((3u * cap_wire) > MAGI2_MAX_BANK_BYTES ||
                        !vk_ctx_.alloc_uma_buffer(3u * cap_wire, ws_tp_wire_buf_, /*prefer_host_cached=*/true)) {
                        return false;
                    }
                    ws_wire_tx_    = make_span(ws_tp_wire_buf_, 0u,            cap_wire);
                    ws_wire_rx_    = make_span(ws_tp_wire_buf_, cap_wire,      cap_wire);
                    ws_wire_rx_ag_ = make_span(ws_tp_wire_buf_, 2u * cap_wire, cap_wire);
                } else {
                    ws_wire_tx_    = make_span(ws_scratch_a_buf_, 0u, 256u);
                    ws_wire_rx_    = make_span(ws_scratch_a_buf_, 0u, 256u);
                    ws_wire_rx_ag_ = make_span(ws_scratch_a_buf_, 0u, 256u);
                }

                if (alias_mb) {
                    ws_w_i8_      = make_span(ws_moe_unpack_buf_[1], o_b1_w_i8, cap_slot0_i8);
                    ws_w_sc_      = make_span(ws_moe_unpack_buf_[1], o_b1_w_sc, cap_slot0_sc);
                    ws_trk_i8_[0] = ws_w_i8_;
                    ws_trk_sc_[0] = ws_w_sc_;
                    for (std::uint32_t s = 1u; s <= 5u; ++s) {
                        if (alias_4b) {
                            ws_trk_i8_[s] = make_span(ws_moe_unpack_buf_[3], o_b3_i8[s], slot_i8_len[s]);
                            ws_trk_sc_[s] = make_span(ws_moe_unpack_buf_[3], o_b3_sc[s], slot_sc_len[s]);
                        } else {
                            ws_trk_i8_[s] = make_span(ws_v3_buf_, o_v3_i8[s], slot_i8_len[s]);
                            ws_trk_sc_[s] = make_span(ws_v3_buf_, o_v3_sc[s], slot_sc_len[s]);
                        }
                    }
                    ws_trk_i8_[kTrkMoeMerge] = make_span(ws_v3_buf_,            o_v3_i8[kTrkMoeMerge], slot_i8_len[kTrkMoeMerge]);
                    ws_trk_sc_[kTrkMoeMerge] = make_span(ws_v3_buf_,            o_v3_sc[kTrkMoeMerge], slot_sc_len[kTrkMoeMerge]);
                    ws_trk_i8_[kTrkAttnQkv]  = make_span(ws_moe_unpack_buf_[2], o_b2_qkv_i8, slot_i8_len[kTrkAttnQkv]);
                    ws_trk_sc_[kTrkAttnQkv]  = make_span(ws_moe_unpack_buf_[2], o_b2_qkv_sc, slot_sc_len[kTrkAttnQkv]);
                    ws_trk_i8_[kTrkAttnPrj]  = make_span(ws_moe_unpack_buf_[2], o_b2_prj_i8, slot_i8_len[kTrkAttnPrj]);
                    ws_trk_sc_[kTrkAttnPrj]  = make_span(ws_moe_unpack_buf_[2], o_b2_prj_sc, slot_sc_len[kTrkAttnPrj]);
                    ws_trk_i8_[kTrkAux]      = make_span(ws_v3_buf_,            o_v3_i8[kTrkAux], slot_i8_len[kTrkAux]);
                    ws_trk_sc_[kTrkAux]      = make_span(ws_v3_buf_,            o_v3_sc[kTrkAux], slot_sc_len[kTrkAux]);
                    ws_rot_x_                = make_span(ws_moe_unpack_buf_[2], 0u,          cap_rotx);
                    if (can_alias_attn_b2) {
                        ws_attn_out_    = make_span(ws_moe_unpack_buf_[2], o_b2_attn, cap_attn_out);
                        aliased_attn_b2 = true;
                    }
                    if (can_alias_dense_b0) {
                        ws_dense_gu_     = make_span(ws_moe_unpack_buf_[0], 0u, cap_dense_gu);
                        aliased_dense_b0 = true;
                    }
                    if (can_alias_kv_moe) {
                        aliased_kv_moe = true;
                    }
                } else {
                    const std::size_t cap_wi8 = std::max(cap_slot0_i8, trk_i8_sum);
                    const std::size_t cap_wsc = std::max(cap_slot0_sc, trk_sc_sum);
                    ws_w_i8_      = make_span(ws_v3_buf_, o_wi8, cap_wi8);
                    ws_w_sc_      = make_span(ws_v3_buf_, o_wsc, cap_wsc);
                    ws_trk_i8_[0] = ws_w_i8_;
                    ws_trk_sc_[0] = ws_w_sc_;
                    for (std::uint32_t s = 1u; s < kTrkSlotCnt; ++s) {
                        ws_trk_i8_[s] = make_span(ws_v3_buf_, o_wi8 + slot_i8_off[s], slot_i8_len[s]);
                        ws_trk_sc_[s] = make_span(ws_v3_buf_, o_wsc + slot_sc_off[s], slot_sc_len[s]);
                    }
                    ws_rot_x_ = make_span(ws_v3_buf_, o_rotx, cap_rotx);
                }
                ws_router_eids_  = make_span(ws_host_rb_buf_, o_reid,  cap_reid);
                ws_router_probs_ = make_span(ws_host_rb_buf_, o_rprb,  cap_rprb);
                ws_pa_rb_        = make_span(ws_host_rb_buf_, o_pa_rb, cap_pa_rb);
                if (can_alias_kv_moe) {
                    ws_k_cent_    = make_span(ws_moe_buf_, o_interm + cap_kv_g,            cap_kcnt);
                    ws_spark_tbl_ = make_span(ws_moe_buf_, o_interm + cap_kv_g + cap_kcnt, cap_spkt);
                } else {
                    ws_k_cent_    = make_span(ws_v3_buf_,  o_kcnt, cap_kcnt);
                    ws_spark_tbl_ = make_span(ws_v3_buf_,  o_spkt, cap_spkt);
                }
                n_moe_banks_     = nb;
                for (std::uint32_t ub = 0u; ub < 4u; ++ub) {
                    const UmaBuffer & bbuf = ws_moe_unpack_buf_[ub < nb ? ub : (ub & 1u)];
                    ws_moe_gu_i8_[ub] = make_span(bbuf, o_mgu_i8, cap_mgu_i8);
                    ws_moe_dn_i8_[ub] = make_span(bbuf, o_mdn_i8, cap_mdn_i8);
                    ws_moe_gu_sc_[ub] = make_span(bbuf, o_mgu_sc, cap_mgu_sc);
                    ws_moe_dn_sc_[ub] = make_span(bbuf, o_mdn_sc, cap_mdn_sc);
                }
            }

            ws_half_moe_interm_ = half_interm;
            ws_streams_    = make_span(ws_streams_buf_, 0u, T * W * str_eb);
            ws_branch_out_ = make_span(ws_branch_buf_,  o_br_out, T * C * eb);
            ws_branch_in_  = alias_mb ? ws_branch_out_
                                      : make_span(ws_branch_buf_, o_br_in, T * C * eb);
            ws_x_norm_     = alias_mb ? make_span(ws_scratch_c_buf_, 0u, T * C * eb)
                                      : make_span(ws_branch_buf_, o_xnorm, T * C * eb);
            ws_h_post_     = make_span(ws_branch_buf_,  o_hpost,   T * 16u);
            ws_h_res_      = make_span(ws_branch_buf_,  o_hres,    T * 64u);
            ws_perm_       = make_span(ws_branch_buf_,  o_perm,    T * 4u);
            ws_inv_perm_   = make_span(ws_branch_buf_,  o_invperm, T * 4u);
            ws_mod_        = make_span(ws_branch_buf_,  o_mod,     T * 4u);
            ws_rope_       = make_span(ws_branch_buf_,  o_rope,    T * hdr_.head_dim * 4u);
            ws_dummy_      = make_span(ws_branch_buf_,  o_dummy,   4096u);
            return true;
        };

        // v10 Proposal 1: 3-Bank Lifetime-Disjoint Aliased MoE Arena (-106 MiB below 2-bank, fits PS5 11.125 GiB RADV heap
        // while overlapping 3 heads in Tr1 AG and ALL 4 heads in Tr2 RS!), with 2-Bank fallback
        const bool can_alias_mb = v3 && is_tp2() && (H >= 4u) && (off_moe_upk <= MAGI2_MAX_BANK_BYTES);
        bool layout_ok = can_alias_mb && try_alloc_layout(3u);
        while (!layout_ok && can_alias_mb && n_moe_rings_ > 3u) {
            moe_prefetcher_.stop();
            prefetched_moe_entry_layer_ = UINT32_MAX;
            for (auto & s : prefetched_moe_entry_seq_) s = 0u;
            --n_moe_rings_;
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[n_moe_rings_]);
            layout_ok = try_alloc_layout(3u);
        }
        if (!layout_ok && !try_alloc_layout(2u)) {
            free_ws_only();
            return false;
        }

        ws_scratch_a_  = make_span(ws_scratch_a_buf_,   0u,       ws_scratch_a_buf_.size);
        ws_scratch_b_  = make_span(ws_scratch_bcd_buf_, o_sb,     cap_b);
        ws_scratch_c_  = make_span(ws_scratch_c_buf_,   0u,       cap_c);
        ws_moe_interm_ = make_span(ws_moe_buf_,         o_interm, cap_interm);
        ws_scratch_d_  = aliased_kv_moe ? make_span(ws_moe_buf_, o_interm, cap_kv_g)
                                        : make_span(ws_scratch_bcd_buf_, o_sd, cap_d);
        ws_mod_out_    = aliased_kv_moe ? ws_branch_out_ : ws_scratch_d_;
        if (!aliased_attn_b2)  ws_attn_out_ = ws_moe_interm_;
        if (!aliased_dense_b0) ws_dense_gu_ = ws_scratch_a_;
        for (std::uint32_t ms = 0u; ms < 5u; ++ms) {
            ws_moe_idx_2_[ms]   = make_span(ws_moe_buf_, o_idx[ms],   cap_idx);
            ws_moe_slots_2_[ms] = make_span(ws_moe_buf_, o_slots[ms], cap_slots);
            ws_moe_probs_2_[ms] = make_span(ws_moe_buf_, o_probs[ms], cap_probs);
        }
        ws_moe_idx_   = ws_moe_idx_2_[0];
        ws_moe_slots_ = ws_moe_slots_2_[0];
        ws_moe_probs_ = ws_moe_probs_2_[0];

        ws_cap_tokens_ = T;
        return true;
    }

    bool record_gpu_mhc(
        std::uint32_t      mode,
        std::uint32_t      T,
        std::uint32_t      dim,
        std::uint32_t      num_modality,
        const BufferSpan & buf_in_or_streams,
        const TensorView * weight,
        const TensorView * bias,
        const BufferSpan & buf_branch_or_out,
        bool               bf16_round,
        bool               barrier_before = true
    ) noexcept {
        BufferSpan spans[7] = {
            buf_in_or_streams,
            weight ? weight->gpu_span : ws_dummy_,
            bias   ? bias->gpu_span   : ws_dummy_,
            buf_branch_or_out,
            ws_h_post_,
            ws_h_res_,
            ws_mod_,
        };
        PushMhc pc{};
        pc.num_rows     = T;
        pc.hidden_size  = dim;
        pc.num_modality = num_modality;
        pc.mode         = mode;
        pc.rms_eps      = 1.0e-6f;
        pc.sinkhorn_eps = 1.0e-12f;
        pc.has_weight   = (weight != nullptr) ? 1u : 0u;
        pc.bf16_round   = bf16_round ? 1u : 0u;
        return vk_ctx_.record_dispatch(kPipeMhc, spans, 7u, &pc, sizeof(pc), T, 1u, 1u, barrier_before);
    }

    bool record_gpu_linear(
        const TensorView & w,
        const TensorView * bias,
        std::uint32_t      out_features,
        std::uint32_t      in_features,
        std::uint32_t      T,
        std::uint32_t      num_modality,
        const BufferSpan & x_span,
        const BufferSpan & y_span,
        std::uint32_t      op_mode,    // 0 = linear, 1 = fused SwiGLU7
        bool               bf16_round,
        bool               barrier_before = true,
        std::uint32_t      head_blocks = 0u
    ) noexcept {
        BufferSpan spans[6] = {
            w.gpu_span,
            x_span,
            ws_mod_,
            y_span,
            bias ? bias->gpu_span : ws_dummy_,
            ws_dummy_,
        };
        PushLinear pc{};
        pc.num_rows     = T;
        pc.in_features  = in_features;
        pc.out_features = out_features;
        pc.num_modality = num_modality;
        pc.weight_dtype = w.meta.dtype;
        pc.op_mode      = op_mode;
        pc.has_bias     = ((bias != nullptr) ? 1u : 0u) | (head_blocks << 8u);
        pc.bf16_round   = bf16_round ? 1u : 0u;
        const std::uint32_t gx = (op_mode == 1u) ? (((out_features >> 1u) + 7u) >> 3u) : ((out_features + 15u) >> 4u);
        const std::uint32_t gy = (T + 63u) >> 6u;
        return vk_ctx_.record_dispatch(kPipeLinear, spans, 6u, &pc, sizeof(pc), gx, gy, 1u, barrier_before);
    }

    bool record_gpu_3way_combine(
        std::uint32_t      total_elems,
        const BufferSpan & routed_span,
        const BufferSpan & shared_span,
        const BufferSpan & mod_span,
        const BufferSpan & out_span
    ) noexcept {
        BufferSpan spans[6] = {
            ws_dummy_,
            routed_span,
            ws_mod_,
            out_span,
            shared_span,
            mod_span,
        };
        PushLinear pc{};
        pc.num_rows = total_elems;
        pc.op_mode  = 2u;
        std::uint32_t gx = 0u, gy = 0u;
        split_wg_2d((total_elems + 63u) >> 6u, gx, gy);
        return vk_ctx_.record_dispatch(kPipeLinear, spans, 6u, &pc, sizeof(pc), gx, gy, 1u, true);
    }

    bool record_gpu_attention_block(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx,
        bool                   first_in_batch
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_a_w = find_tensor(lpfx + "mhc_attn.proj.weight");
        const TensorView * mhc_a_b = find_tensor(lpfx + "mhc_attn.bias");
        const std::string pfx = lpfx + "attention.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * lin_g = find_tensor(pfx + "linear_g.weight");
        const TensorView * qkv_w = find_tensor(pfx + "linear_qkv.weight");
        const TensorView * prj_w = find_tensor(pfx + "linear_proj.weight");
        const TensorView * q_n   = find_tensor(pfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(pfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(pfx + "sinks");
        if (!mhc_a_w || !mhc_a_b || !pre_n || !lin_g || !qkv_w || !prj_w || !q_n || !k_n || !snk_t) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t Hq = hdr_.num_heads_q;
        const std::uint32_t Hkv = hdr_.num_heads_kv;
        const std::uint32_t D = hdr_.head_dim;
        const std::uint32_t Qsz = Hq * D;
        const std::uint32_t KVsz = Hkv * D;
        const std::uint32_t QKVsz = Qsz + 2u * KVsz;

        // Partition ws_scratch_d_ into [k_seq | v_seq | g_sorted] with 256-byte sub-alignment
        const std::size_t kv_bytes = align256(static_cast<std::size_t>(T) * KVsz * sizeof(float));
        const std::size_t g_bytes  = align256(static_cast<std::size_t>(T) * Hq * sizeof(float));
        BufferSpan k_span{ws_scratch_d_.buffer, ws_scratch_d_.offset, kv_bytes, ws_scratch_d_.ptr};
        BufferSpan v_span{ws_scratch_d_.buffer, ws_scratch_d_.offset + kv_bytes, kv_bytes, ws_scratch_d_.ptr + kv_bytes};
        BufferSpan g_span{ws_scratch_d_.buffer, ws_scratch_d_.offset + 2u * kv_bytes, g_bytes, ws_scratch_d_.ptr + 2u * kv_bytes};

        if (!record_gpu_mhc(0u, T, C, num_modality, ws_streams_, mhc_a_w, mhc_a_b, ws_branch_in_, true, !first_in_batch)) return false;
        if (!record_gpu_mhc(2u, T, C, num_modality, ws_branch_in_, pre_n, nullptr, ws_x_norm_, true, true)) return false;
        if (!record_gpu_linear(*lin_g, nullptr, Hq, C, T, num_modality, ws_x_norm_, g_span, 0u, false, true)) return false;
        if (!record_gpu_linear(*qkv_w, nullptr, QKVsz, C, T, num_modality, ws_x_norm_, ws_scratch_a_, 0u, true, false)) return false;

        BufferSpan attn_spans[13] = {
            ws_scratch_a_, // qkv_sorted
            q_n->gpu_span,
            k_n->gpu_span,
            ws_rope_,
            snk_t->gpu_span,
            g_span,
            ws_perm_,
            ws_inv_perm_,
            ws_mod_,
            ws_scratch_b_,  // q_seq
            k_span,         // k_seq
            v_span,         // v_seq
            ws_moe_interm_, // out_sorted (aliases MoE intermediate buffer to keep Bank 4 <= 1.17 GiB)
        };
        PushAttn pca{};
        pca.seq_total     = T;
        pca.seq_valid     = ctx.valid;
        pca.num_heads_q   = Hq;
        pca.num_heads_kv  = Hkv;
        pca.num_modality  = num_modality;
        pca.pass_mode     = 0u;
        pca.rms_eps       = 1.0e-6f;
        pca.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
        if (!vk_ctx_.record_dispatch(kPipeAttn, attn_spans, 13u, &pca, sizeof(pca), T, Hq + 2u * Hkv, 1u, true)) return false;

        // Sub-batch GQA-8 Shared-KV Attention Pass 1 (BM_Q=2 query rows/wg, Workgroup Y = Hkv) in slices of <= 512 query rows
        static constexpr std::uint32_t kAttnRowChunk = 512u;
        if (T <= kAttnRowChunk) {
            pca.pass_mode = 1u;
            if (!vk_ctx_.record_dispatch(kPipeAttn, attn_spans, 13u, &pca, sizeof(pca), (T + 1u) >> 1u, Hkv, 1u, true)) return false;
        } else {
            if (!vk_ctx_.submit_and_wait()) return false;
            for (std::uint32_t r0 = 0u; r0 < T; r0 += kAttnRowChunk) {
                const std::uint32_t r_cnt = std::min(kAttnRowChunk, T - r0);
                if (!vk_ctx_.begin_batch()) return false;
                pca.pass_mode = 1u | (r0 << 8u);
                if (!vk_ctx_.record_dispatch(kPipeAttn, attn_spans, 13u, &pca, sizeof(pca), (r_cnt + 1u) >> 1u, Hkv, 1u, false)) return false;
                if (!vk_ctx_.submit_and_wait()) return false;
            }
            if (!vk_ctx_.begin_batch()) return false;
        }

        if (!record_gpu_linear(*prj_w, nullptr, C, Qsz, T, num_modality, ws_moe_interm_, ws_branch_out_, 0u, true, true)) return false;
        if (!record_gpu_mhc(1u, T, C, num_modality, ws_streams_, nullptr, nullptr, ws_branch_out_, true, true)) return false;
        return true;
    }

    bool record_gpu_dense_mlp_block(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * gu_w  = find_tensor(pfx + "gate_up_proj.weight");
        const TensorView * dn_w  = find_tensor(pfx + "down_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !gu_w || !dn_w) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t F = hdr_.intermediate_size;

        if (!record_gpu_mhc(0u, T, C, num_modality, ws_streams_, mhc_m_w, mhc_m_b, ws_branch_in_, true, true)) return false;
        if (!record_gpu_mhc(2u, T, C, num_modality, ws_branch_in_, pre_n, nullptr, ws_x_norm_, true, true)) return false;
        // Fused gate_up_proj + Clamped SwiGLU7 -> ws_scratch_a_ ([T, F])
        if (!record_gpu_linear(*gu_w, nullptr, 2u * F, C, T, num_modality, ws_x_norm_, ws_scratch_a_, 1u, true, true)) return false;
        if (!record_gpu_linear(*dn_w, nullptr, C, F, T, num_modality, ws_scratch_a_, ws_branch_out_, 0u, true, true)) return false;
        if (!record_gpu_mhc(1u, T, C, num_modality, ws_streams_, nullptr, nullptr, ws_branch_out_, true, true)) return false;
        return true;
    }

    bool run_gpu_moe_layer(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n   = find_tensor(pfx + "pre_norm.weight");
        const TensorView * split_w = find_tensor(pfx + "split_linear.weight");
        const TensorView * merge_w = find_tensor(pfx + "merge_linear.weight");
        const TensorView * rtr_w   = find_tensor(pfx + "moe_mlp.router.weight");
        const TensorView * rtr_b   = find_tensor(pfx + "moe_mlp.router.expert_bias");
        const TensorView * s_gu    = find_tensor(pfx + "shared_gate_up_proj.weight");
        const TensorView * s_dn    = find_tensor(pfx + "shared_down_proj.weight");
        const TensorView * m_gu    = find_tensor(pfx + "modality_gate_up_proj.weight");
        const TensorView * m_dn    = find_tensor(pfx + "modality_down_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !split_w || !merge_w || !rtr_w || !rtr_b ||
            !s_gu || !s_dn || !m_gu || !m_dn) return false;
        if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t mid = hdr_.split_merge_size;
        const std::uint32_t H = hdr_.moe_num_heads;
        const std::uint32_t E = hdr_.moe_experts_per_head;
        const std::uint32_t K = hdr_.moe_top_k;
        const std::uint32_t d = mid / H;
        const std::uint32_t f_exp = hdr_.moe_expert_interm;
        const std::uint32_t f_shr = hdr_.shared_expert_interm;
        const std::uint32_t f_mod = hdr_.modality_expert_interm;
        const DirectMoeBundleReader & reader = moe_readers_[layer_idx];
        const Magi2MoeBundleHeader & mhdr = reader.header();
        const bool is_qtip = (mhdr.dtype == MAGI2_DTYPE_QTIP_2BIT);

        const std::size_t lut_slot = is_qtip ? static_cast<std::size_t>(1u + (layer_idx - hdr_.layer_start)) : 0u;
        const BufferSpan lut_span = make_span(gpu_moe_luts_, lut_slot * MAGI2_QTIP_LUTS_BYTES, MAGI2_QTIP_LUTS_BYTES);

        // Batch 1a: Attention block
        if (!vk_ctx_.begin_batch() ||
            !record_gpu_attention_block(layer_idx, num_modality, ctx, true) ||
            !vk_ctx_.submit_and_wait()) {
            std::snprintf(last_err_, sizeof(last_err_), "moe_attn_L%u:%s", layer_idx, vk_ctx_.last_error());
            return false;
        }
        // Batch 1b: mHC.pre(mlp) + Shared Expert + Modality Expert + Split + 16-Head GPU Router + Zero(heads_out)
        if (!vk_ctx_.begin_batch()) return false;
        if (!record_gpu_mhc(0u, T, C, num_modality, ws_streams_, mhc_m_w, mhc_m_b, ws_branch_in_, true, false)) return false;
        if (!record_gpu_mhc(2u, T, C, MAGI2_NUM_MODALITIES, ws_branch_in_, pre_n, nullptr, ws_x_norm_, true, true)) return false;

        // Shared expert -> ws_scratch_c_
        if (!record_gpu_linear(*s_gu, nullptr, 2u * f_shr, C, T, 1u, ws_x_norm_, ws_scratch_a_, 1u, true, true)) return false;
        if (!record_gpu_linear(*s_dn, nullptr, C, f_shr, T, 1u, ws_scratch_a_, ws_scratch_c_, 0u, true, true)) return false;

        // Modality expert -> ws_scratch_d_
        if (!record_gpu_linear(*m_gu, nullptr, 2u * f_mod, C, T, MAGI2_NUM_MODALITIES, ws_x_norm_, ws_scratch_a_, 1u, true, true)) return false;
        if (!record_gpu_linear(*m_dn, nullptr, C, f_mod, T, MAGI2_NUM_MODALITIES, ws_scratch_a_, ws_scratch_d_, 0u, true, true)) return false;

        const std::size_t split_bytes = align256(static_cast<std::size_t>(T) * mid * sizeof(float));
        const std::size_t slot_bytes  = align256(static_cast<std::size_t>(T) * K * d * sizeof(float));
        const BufferSpan split_span{ws_scratch_a_.buffer, ws_scratch_a_.offset, split_bytes, ws_scratch_a_.ptr};
        const BufferSpan slot_out_span{
            ws_scratch_a_.buffer,
            ws_scratch_a_.offset + split_bytes,
            slot_bytes,
            ws_scratch_a_.ptr + split_bytes,
        };

        // split_linear -> split_span ([T, mid] at base of ws_scratch_a_)
        if (!record_gpu_linear(*split_w, nullptr, mid, C, T, 1u, ws_x_norm_, split_span, 0u, true, true)) return false;

        // Block-diagonal 16-head GPU Router ([T, mid] x [H*E, d]^T -> ws_moe_interm_ [T, H*E])
        if (!record_gpu_linear(*rtr_w, nullptr, H * E, d, T, 1u, split_span, ws_moe_interm_, 0u, false, true, H)) return false;

        if (!vk_ctx_.submit_and_wait()) {
            std::snprintf(last_err_, sizeof(last_err_), "moe_pre_L%u:%s", layer_idx, vk_ctx_.last_error());
            return false;
        }

        // Build 32-row flat tile table + zero-barrier gather slot table across all 16 heads
        struct HeadPlan {
            std::vector<std::uint32_t> tiles;     // 4 uint32s per 32-row tile: {rel_e, a0, cnt, 0}
            std::vector<std::uint32_t> tok_ids;   // [T * K]
            std::vector<float>         probs;     // [T * K]
            std::vector<std::uint32_t> tok_slots; // [T * K] assignment slot indices in increasing expert order
            std::uint32_t              e_min = UINT32_MAX;
            std::uint32_t              e_max = 0;
        };
        std::vector<HeadPlan> plans(H);
        const auto * router_dots = reinterpret_cast<const float *>(ws_moe_interm_.ptr);
        const auto * router_b = reinterpret_cast<const float *>(rtr_b->data);

        struct Assignment {
            std::uint32_t tok;
            float         prob;
        };

        auto route_head_range = [&](std::uint32_t h0, std::uint32_t h1) {
            std::vector<std::vector<Assignment>> buckets(E);
            std::vector<std::pair<float, std::uint32_t>> cand(E);
            std::vector<float> raw_scores(E);
            std::vector<std::uint32_t> tok_fill(T);

            for (std::uint32_t h = h0; h < h1; ++h) {
                for (auto & b : buckets) b.clear();
                for (std::uint32_t s = 0; s < T; ++s) {
                    const float * r_row = router_dots + static_cast<std::size_t>(s) * (H * E) + h * E;
                    for (std::uint32_t e = 0; e < E; ++e) {
                        const float sc = 1.0f / (1.0f + std::exp(-r_row[e]));
                        raw_scores[e] = sc;
                        cand[e] = {sc + router_b[h * E + e], e};
                    }
                    std::partial_sort(cand.begin(), cand.begin() + K, cand.end(),
                                      [](const auto & a, const auto & b) {
                                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                      });
                    float l1 = 0.0f;
                    for (std::uint32_t k = 0; k < K; ++k) l1 += raw_scores[cand[k].second];
                    const float inv_l1 = hdr_.moe_route_scale / std::max(l1, 1.0e-12f);
                    for (std::uint32_t k = 0; k < K; ++k) {
                        const std::uint32_t eid = cand[k].second;
                        buckets[eid].push_back({s, raw_scores[eid] * inv_l1});
                    }
                }

                HeadPlan & hp = plans[h];
                std::fill(tok_fill.begin(), tok_fill.end(), 0u);
                hp.tok_ids.reserve(static_cast<std::size_t>(T) * K);
                hp.probs.reserve(static_cast<std::size_t>(T) * K);
                hp.tok_slots.assign(static_cast<std::size_t>(T) * K, 0u);
                hp.tiles.reserve(((static_cast<std::size_t>(T) * K) / 32u + E + 4u) * 4u);

                for (std::uint32_t e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    if (e < hp.e_min) hp.e_min = e;
                    if (e > hp.e_max) hp.e_max = e;
                    const std::uint32_t exp_a0  = static_cast<std::uint32_t>(hp.tok_ids.size());
                    const std::uint32_t exp_cnt = static_cast<std::uint32_t>(buckets[e].size());
                    for (const auto & asg : buckets[e]) {
                        const std::uint32_t flat_idx = static_cast<std::uint32_t>(hp.tok_ids.size());
                        hp.tok_ids.push_back(asg.tok);
                        hp.probs.push_back(asg.prob);
                        hp.tok_slots[static_cast<std::size_t>(asg.tok) * K + tok_fill[asg.tok]++] = flat_idx;
                    }
                    const std::uint32_t rel_e = e - hp.e_min;
                    for (std::uint32_t off = 0u; off < exp_cnt; off += 64u) {
                        hp.tiles.push_back(rel_e);
                        hp.tiles.push_back(exp_a0 + off);
                        hp.tiles.push_back(std::min(64u, exp_cnt - off));
                        hp.tiles.push_back(0u);
                    }
                }
            }
        };

        if (H >= 4u && T >= 64u) {
            std::thread r_thrs[4];
            for (std::uint32_t ti = 0; ti < 4u; ++ti) {
                r_thrs[ti] = std::thread(route_head_range, (H * ti) / 4u, (H * (ti + 1u)) / 4u);
            }
            for (std::uint32_t ti = 0; ti < 4u; ++ti) r_thrs[ti].join();
        } else {
            route_head_range(0u, H);
        }

        // Helper to O_DIRECT stream active expert span [e_min..e_max] of head h into gpu_moe_ring_[h & 1]
        auto stream_head_fn = [&](std::uint32_t h_idx) -> bool {
            const HeadPlan & hp = plans[h_idx];
            if (hp.e_min > hp.e_max) return true;
            const std::uint32_t span_cnt = hp.e_max - hp.e_min + 1u;
            UmaBuffer & dst_ring = gpu_moe_ring_[h_idx & 1u];
            return reader.read_expert_span_raw(h_idx * E + hp.e_min, span_cnt, dst_ring.mapped, dst_ring.size);
        };

        // Prefetch Head 0 synchronously, then overlap Head h+1 NVMe O_DIRECT read with Head h GPU execution!
        if (!stream_head_fn(0u)) return false;

        const std::uint32_t gu_words = static_cast<std::uint32_t>(mhdr.gate_up_bytes >> 2u);

        for (std::uint32_t h = 0; h < H; ++h) {
            bool next_ok = true;
            std::thread prefetch_thr;
            if (h + 1u < H) {
                prefetch_thr = std::thread([&, next_h = h + 1u]() {
                    next_ok = stream_head_fn(next_h);
                });
            }

            const HeadPlan & hp = plans[h];
            const std::uint32_t n_asg_head = static_cast<std::uint32_t>(hp.tok_ids.size());
            const std::uint32_t num_tiles  = static_cast<std::uint32_t>(hp.tiles.size() >> 2u);
            if (num_tiles > 0 && n_asg_head > 0) {
                const std::size_t tiles_bytes = hp.tiles.size() * sizeof(std::uint32_t);
                std::memcpy(ws_moe_idx_.ptr, hp.tiles.data(), tiles_bytes);
                std::memcpy(ws_moe_idx_.ptr + tiles_bytes, hp.tok_ids.data(), n_asg_head * sizeof(std::uint32_t));
                std::memcpy(ws_moe_probs_.ptr, hp.probs.data(), n_asg_head * sizeof(float));
            }
            if (!hp.tok_slots.empty()) {
                std::memcpy(ws_moe_slots_.ptr, hp.tok_slots.data(), hp.tok_slots.size() * sizeof(std::uint32_t));
            }

            if (!vk_ctx_.begin_batch()) {
                if (prefetch_thr.joinable()) prefetch_thr.join();
                return false;
            }

            bool need_barrier = false;
            // Before Head 0, rotate split_span in-place by ConvRot-256 when using QTIP TCQ 2-bit
            if (h == 0u && is_qtip) {
                BufferSpan rot_spans[6] = {ws_dummy_, ws_dummy_, split_span, ws_dummy_, ws_dummy_, lut_span};
                PushMoe pcr{};
                pcr.num_tiles_or_elems = (T * mid) >> 8u;
                pcr.mode_and_gu_off    = 2u | 4u;
                std::uint32_t r_gx = 0u, r_gy = 0u;
                split_wg_2d(pcr.num_tiles_or_elems, r_gx, r_gy);
                if (!vk_ctx_.record_dispatch(kPipeMoe, rot_spans, 6u, &pcr, sizeof(pcr), r_gx, r_gy, 1u, false)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
                need_barrier = true;
            }

            if (num_tiles > 0 && n_asg_head > 0 && hp.e_min <= hp.e_max) {
                const BufferSpan ring_span = make_span(gpu_moe_ring_[h & 1u]);

                // Single-dispatch Pass 0: 2D-tiled W_gate_up + Clamped SwiGLU7 (BM=32 x BN=8) across all active experts
                BufferSpan p0_spans[6] = {
                    ring_span,
                    split_span,
                    ws_moe_interm_,
                    ws_moe_idx_,
                    ws_moe_probs_,
                    lut_span,
                };
                PushMoe pcm0{};
                pcm0.num_tiles_or_elems  = num_tiles;
                pcm0.tok_ids_u32_off     = num_tiles * 4u;
                pcm0.head_idx            = h;
                pcm0.num_heads           = H;
                pcm0.d_head              = d;
                pcm0.expert_interm       = f_exp;
                pcm0.expert_stride_bytes = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                pcm0.mode_and_gu_off     = 0u | (is_qtip ? 4u : 0u);
                if (!vk_ctx_.record_dispatch(kPipeMoe, p0_spans, 6u, &pcm0, sizeof(pcm0),
                                             (f_exp + 7u) >> 3u, num_tiles, 1u, need_barrier)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }

                // Rotate head_interm [n_asg_head, f_exp] in-place by ConvRot-256 before W_down when QTIP
                if (is_qtip) {
                    BufferSpan rot_spans[6] = {ws_dummy_, ws_dummy_, ws_moe_interm_, ws_dummy_, ws_dummy_, lut_span};
                    PushMoe pcr{};
                    pcr.num_tiles_or_elems = (n_asg_head * f_exp) >> 8u;
                    pcr.mode_and_gu_off    = 2u | 4u;
                    std::uint32_t r_gx = 0u, r_gy = 0u;
                    split_wg_2d(pcr.num_tiles_or_elems, r_gx, r_gy);
                    if (!vk_ctx_.record_dispatch(kPipeMoe, rot_spans, 6u, &pcr, sizeof(pcr), r_gx, r_gy, 1u, true)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }

                // Single-dispatch Pass 1: Zero-barrier 2D-tiled W_down (BM=32 x BN=16) -> slot_out_span
                BufferSpan p1_spans[6] = {
                    ring_span,
                    ws_moe_interm_,
                    slot_out_span,
                    ws_moe_idx_,
                    ws_moe_probs_,
                    lut_span,
                };
                PushMoe pcm1 = pcm0;
                pcm1.mode_and_gu_off = 1u | (is_qtip ? (4u | 8u) : 0u) | (gu_words << 4u);
                if (!vk_ctx_.record_dispatch(kPipeMoe, p1_spans, 6u, &pcm1, sizeof(pcm1),
                                             (d + 15u) >> 4u, num_tiles, 1u, true)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
                need_barrier = true;
            }

            // Single-dispatch Pass 3: Deterministic gather-sum of top-K slots + BF16 round -> heads_out (ws_scratch_b_)
            {
                BufferSpan g_spans[6] = {ws_dummy_, slot_out_span, ws_scratch_b_, ws_moe_slots_, ws_dummy_, lut_span};
                PushMoe pcg{};
                pcg.num_tiles_or_elems = T;
                pcg.tok_ids_u32_off    = (num_tiles > 0 && n_asg_head > 0) ? K : 0u;
                pcg.head_idx           = h;
                pcg.num_heads          = H;
                pcg.d_head             = d;
                pcg.mode_and_gu_off    = 3u;
                std::uint32_t g_gx = 0u, g_gy = 0u;
                split_wg_2d((T * d + 63u) >> 6u, g_gx, g_gy);
                if (!vk_ctx_.record_dispatch(kPipeMoe, g_spans, 6u, &pcg, sizeof(pcg), g_gx, g_gy, 1u, need_barrier)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
            }

            // Fuse merge_linear + 3-way combine + mHC.post directly onto Head 15's submit!
            if (h + 1u == H) {
                if (!record_gpu_linear(*merge_w, nullptr, C, mid, T, 1u, ws_scratch_b_, ws_branch_out_, 0u, true, true) ||
                    !record_gpu_3way_combine(T * C, ws_branch_out_, ws_scratch_c_, ws_scratch_d_, ws_branch_in_) ||
                    !record_gpu_mhc(1u, T, C, num_modality, ws_streams_, nullptr, nullptr, ws_branch_in_, true, true)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
            }

            const bool gpu_ok = vk_ctx_.submit_and_wait();
            if (prefetch_thr.joinable()) prefetch_thr.join();
            if (!gpu_ok || !next_ok) {
                std::snprintf(last_err_, sizeof(last_err_), "moe_H%u_L%u:gpu=%d(%s)_io=%d",
                              h, layer_idx, gpu_ok ? 1 : 0, vk_ctx_.last_error(), next_ok ? 1 : 0);
                return false;
            }
        }
        return true;
    }

    // ---------------- v3 / v4 GPU Execution Path (16-bit BF16 WS + 64x128 f16vec2-LDS GEMM + FP16 FlashAttn + Overlapped TP=2) ----------------
    static BufferSpan sub_span_bytes(const BufferSpan & s, std::size_t byte_off, std::size_t byte_len) noexcept {
        return BufferSpan{
            s.buffer,
            s.offset + static_cast<VkDeviceSize>(byte_off),
            static_cast<VkDeviceSize>(byte_len > 0u ? byte_len : 4u),
            s.ptr ? (s.ptr + byte_off) : nullptr,
        };
    }

    static BufferSpan sub_span_rows(const BufferSpan & s, std::uint32_t r_off, std::uint32_t r_cnt, std::size_t row_bytes) noexcept {
        return sub_span_bytes(s, static_cast<std::size_t>(r_off) * row_bytes, static_cast<std::size_t>(r_cnt) * row_bytes);
    }

    bool record_v3_mhc_slice(
        std::uint32_t      mode,
        std::uint32_t      r_off,
        std::uint32_t      r_cnt,
        std::uint32_t      dim,
        std::uint32_t      num_modality,
        const BufferSpan & buf_in_or_streams,
        const TensorView * weight,
        const TensorView * bias,
        const BufferSpan & buf_branch_or_out,
        std::uint32_t      bf16_flags,
        bool               barrier_before = true,
        const BufferSpan * alt_unrot_out = nullptr
    ) noexcept {
        if (r_cnt == 0u) return true;
        BufferSpan spans[7] = {
            buf_in_or_streams,
            weight ? weight->gpu_span : ws_dummy_,
            bias   ? bias->gpu_span   : ws_dummy_,
            buf_branch_or_out,
            sub_span_rows(ws_h_post_, r_off, r_cnt, 16u),
            alt_unrot_out ? *alt_unrot_out : sub_span_rows(ws_h_res_, r_off, r_cnt, 64u),
            sub_span_rows(ws_mod_,    r_off, r_cnt, 4u),
        };
        PushMhc pc{};
        pc.num_rows     = r_cnt;
        pc.hidden_size  = dim;
        pc.num_modality = num_modality;
        pc.mode         = mode;
        pc.rms_eps      = 1.0e-6f;
        pc.sinkhorn_eps = 1.0e-12f;
        pc.has_weight   = (weight != nullptr) ? 1u : 0u;
        pc.bf16_round   = bf16_flags | (((mode == 0u || mode == 1u) && streams_v3_bf16()) ? 8u : 0u) |
                          ((active_fast_gemm_ && ((dim & 7u) == 0u)) ? 32u : 0u);
        return vk_ctx_.record_dispatch(kPipeMhc, spans, 7u, &pc, sizeof(pc), r_cnt, 1u, 1u, barrier_before);
    }

    bool record_v3_mhc(
        std::uint32_t      mode,
        std::uint32_t      T,
        std::uint32_t      dim,
        std::uint32_t      num_modality,
        const BufferSpan & buf_in_or_streams,
        const TensorView * weight,
        const TensorView * bias,
        const BufferSpan & buf_branch_or_out,
        std::uint32_t      bf16_flags,
        bool               barrier_before = true
    ) noexcept {
        return record_v3_mhc_slice(
            mode, 0u, T, dim, num_modality, buf_in_or_streams, weight, bias, buf_branch_or_out, bf16_flags, barrier_before);
    }

    bool record_v3_convrot256(
        const BufferSpan & src_span,
        const BufferSpan & dst_bf16_span,
        std::uint32_t      num_elements,
        bool               src_is_f32,
        bool               barrier_before = true
    ) noexcept {
        const std::uint32_t num_groups = num_elements >> 8u;
        if (num_groups == 0u) return true;
        BufferSpan spans[6] = {src_span, ws_dummy_, dst_bf16_span, ws_dummy_, ws_dummy_, ws_mod_};
        PushV3Util pc{};
        pc.op_mode        = 2u;
        pc.rows_or_tokens = num_groups;
        pc.cols_or_dim    = src_is_f32 ? 1u : 0u;
        std::uint32_t gx = 0u, gy = 0u;
        split_wg_2d((num_groups * 16u + 255u) >> 8u, gx, gy);
        return vk_ctx_.record_dispatch(kPipeV3UnpackRot, spans, 6u, &pc, sizeof(pc), gx, gy, 1u, barrier_before);
    }

    bool record_v3_unpack_trunk(
        const TensorView & w,
        std::uint32_t      out_features,
        std::uint32_t      in_features,
        std::uint32_t      num_modality,
        std::uint32_t      trk_slot,
        bool               barrier_before
    ) noexcept {
        const std::uint32_t dt = w.meta.dtype;
        if (dt != MAGI2_DTYPE_W3A8 && dt != MAGI2_DTYPE_W4_INT8) return true;
        const std::uint32_t slot         = (trk_slot < kTrkSlotCnt) ? trk_slot : 0u;
        const std::uint32_t total_w_rows = num_modality * out_features;
        const std::uint32_t bits         = (dt == MAGI2_DTYPE_W3A8) ? 3u : 4u;
        const std::uint32_t total_items  = total_w_rows * (in_features >> 4u);
        BufferSpan uspans[6] = {w.gpu_span, ws_dummy_, ws_trk_i8_[slot], ws_trk_sc_[slot], ws_dummy_, ws_mod_};
        PushV3Util upc{};
        upc.op_mode        = 0u;
        upc.rows_or_tokens = total_w_rows;
        upc.cols_or_dim    = in_features;
        upc.param_a        = bits;
        std::uint32_t ugx = 0u, ugy = 0u;
        split_wg_2d((total_items + 255u) >> 8u, ugx, ugy);
        return vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc), ugx, ugy, 1u, barrier_before);
    }

    bool record_v3_linear_slice(
        const TensorView & w,
        const TensorView * bias,
        std::uint32_t      out_features,
        std::uint32_t      in_features,
        std::uint32_t      r_off,
        std::uint32_t      r_cnt,
        std::uint32_t      num_modality,
        const BufferSpan & x_span,
        const BufferSpan & y_span,
        std::uint32_t      op_mode, // 0 = Linear, 1 = Fused SwiGLU7
        bool               x_is_bf16,
        bool               y_is_bf16,
        bool               bf16_round_f32_out,
        bool               barrier_before = true,
        bool               x_already_rotated = false,
        std::uint32_t      head_blocks = 0u,
        bool               w_already_unpacked = false,
        std::uint32_t      trk_slot = 0u,
        const BufferSpan * fuse_3way_sc = nullptr,
        const BufferSpan * fuse_3way_sd = nullptr
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::uint32_t dt = w.meta.dtype;
        const bool is_planar_rot = (dt == MAGI2_DTYPE_W3A8 || dt == MAGI2_DTYPE_W4_INT8);
        const BufferSpan mod_sp = sub_span_rows(ws_mod_, r_off, r_cnt, 4u);
        BufferSpan eff_x = x_span;
        bool eff_x_bf16 = x_is_bf16;
        bool need_bar = barrier_before;

        const auto trk_subcat = [&]() noexcept -> GpuProfSubCat {
            switch (trk_slot) {
                case kTrkAttnQkv:  return kGpuSubTrkQkv;
                case kTrkAttnPrj:  return kGpuSubTrkAttnPrj;
                case kTrkMoeSplit: return kGpuSubTrkSplit;
                case kTrkMoeMerge: return kGpuSubTrkMerge;
                case kTrkMoeSGu:   return kGpuSubTrkSharedGu;
                case kTrkMoeSDn:   return kGpuSubTrkSharedDn;
                case kTrkMoeMGu:   return kGpuSubTrkModGu;
                case kTrkMoeMDn:   return kGpuSubTrkModDn;
                case kTrkAux:      return kGpuSubTrkRouterGate;
                default:
                    if (op_mode == 1u) return kGpuSubTrkDenseGu;
                    if (in_features == hdr_.intermediate_size && out_features == hdr_.hidden_size) return kGpuSubTrkDenseDn;
                    return kGpuSubTrkRouterGate;
            }
        }();

        if (is_planar_rot) {
            const std::uint32_t slot = (trk_slot < kTrkSlotCnt) ? trk_slot : 0u;
            if (!x_already_rotated) {
                const std::uint32_t h_mult = std::max(1u, head_blocks);
                if (!record_v3_convrot256(x_span, ws_rot_x_, r_cnt * in_features * h_mult, !x_is_bf16, need_bar)) {
                    return false;
                }
                eff_x = ws_rot_x_;
                eff_x_bf16 = true;
                need_bar = w_already_unpacked;
            }
            if (!w_already_unpacked) {
                if (!record_v3_unpack_trunk(w, out_features, in_features, num_modality, slot, need_bar)) {
                    return false;
                }
                need_bar = true;
            }

            const bool use_bm64 = eff_x_bf16 && ((in_features & 31u) == 0u) && (in_features >= 32u);
            const bool flush32  = use_bm64 && !active_fast_gemm_;
            const bool do_fuse_3way = use_bm64 && (op_mode == 0u) && y_is_bf16 && (bias == nullptr) &&
                                      (num_modality <= 1u) && (fuse_3way_sc != nullptr) && (fuse_3way_sd != nullptr);
            BufferSpan gspans[6] = {
                ws_trk_i8_[slot],
                ws_trk_sc_[slot],
                eff_x,
                y_span,
                do_fuse_3way ? *fuse_3way_sc : (bias ? bias->gpu_span : ws_dummy_),
                do_fuse_3way ? *fuse_3way_sd : mod_sp,
            };
            PushV3Gemm gpc{};
            gpc.num_rows     = r_cnt;
            gpc.in_features  = in_features;
            gpc.out_features = out_features;
            gpc.num_modality = num_modality;
            gpc.weight_dtype = 0u; // INT8_UNPACKED
            gpc.op_mode      = op_mode;
            gpc.flags        = (eff_x_bf16 ? 1u : 0u) | (y_is_bf16 ? 2u : 0u) |
                               ((bias != nullptr) ? 4u : 0u) | (bf16_round_f32_out ? 8u : 0u) |
                               (do_fuse_3way ? 32u : 0u) | (flush32 ? 64u : 0u) | (head_blocks << 8u);
            const std::uint32_t gx = use_bm64
                ? ((op_mode == 1u) ? (((out_features >> 1u) + 63u) >> 6u) : ((out_features + 127u) >> 7u))
                : ((op_mode == 1u) ? (((out_features >> 1u) + 31u) >> 5u) : ((out_features + 63u) >> 6u));
            const std::uint32_t gy = use_bm64 ? ((r_cnt + 63u) >> 6u) : ((r_cnt + 127u) >> 7u);
            return vk_ctx_.record_dispatch(use_bm64 ? kPipeV3GemmFast : kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc), gx, gy, 1u, need_bar, trk_subcat);
        }

        if (dt == MAGI2_DTYPE_F32 || dt == MAGI2_DTYPE_BF16) {
            BufferSpan gspans[6] = {
                w.gpu_span,
                ws_dummy_,
                eff_x,
                y_span,
                bias ? bias->gpu_span : ws_dummy_,
                mod_sp,
            };
            PushV3Gemm gpc{};
            gpc.num_rows     = r_cnt;
            gpc.in_features  = in_features;
            gpc.out_features = out_features;
            gpc.num_modality = num_modality;
            gpc.weight_dtype = (dt == MAGI2_DTYPE_F32) ? 1u : 2u;
            gpc.op_mode      = op_mode;
            gpc.flags        = (eff_x_bf16 ? 1u : 0u) | (y_is_bf16 ? 2u : 0u) |
                               ((bias != nullptr) ? 4u : 0u) | (bf16_round_f32_out ? 8u : 0u) |
                               (head_blocks << 8u);
            const std::uint32_t gx = (op_mode == 1u) ? (((out_features >> 1u) + 31u) >> 5u) : ((out_features + 63u) >> 6u);
            const std::uint32_t gy = (r_cnt + 127u) >> 7u;
            return vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc), gx, gy, 1u, need_bar, trk_subcat);
        }
        return false;
    }

    bool record_v3_linear(
        const TensorView & w,
        const TensorView * bias,
        std::uint32_t      out_features,
        std::uint32_t      in_features,
        std::uint32_t      T,
        std::uint32_t      num_modality,
        const BufferSpan & x_span,
        const BufferSpan & y_span,
        std::uint32_t      op_mode,
        bool               x_is_bf16,
        bool               y_is_bf16,
        bool               bf16_round_f32_out,
        bool               barrier_before = true,
        bool               x_already_rotated = false,
        std::uint32_t      head_blocks = 0u
    ) noexcept {
        return record_v3_linear_slice(
            w, bias, out_features, in_features, 0u, T, num_modality, x_span, y_span,
            op_mode, x_is_bf16, y_is_bf16, bf16_round_f32_out, barrier_before, x_already_rotated, head_blocks, false);
    }

    bool layer_uses_q4_wire(std::uint32_t layer_idx, bool is_moe, const ForwardContext & ctx) const noexcept {
        if (tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0) return true;
        if (tp_comm_.wire_dtype != MAGI2_DTYPE_Q4_HYBRID) return false;
        if (ctx.force_q8_wire_step && !ctx.fast_edge_wire_step) {
            // B-4 / v13 / v18: Final landing step upgrades edge layers Video wire to Q8_0:
            //   - q8_landing_tail >= 2 (exact=10): first 2 + final `q8_landing_tail` layers use Q8_0
            //   - q8_landing_tail == 1 (balanced=1): Layer 0 + Layer 39 use Q8_0 (Audio & Text are ALWAYS 100% Q8_0!)
            if (hdr_.num_layers_total < 16u) return false;
            if (ctx.q8_landing_tail < 2u) {
                if (layer_idx < ctx.q8_landing_tail || (layer_idx + ctx.q8_landing_tail >= hdr_.num_layers_total)) {
                    return false;
                }
                return true;
            }
            if (!is_moe) return false;
            if (layer_idx < 2u || (layer_idx + ctx.q8_landing_tail >= hdr_.num_layers_total)) return false;
            return true;
        }
        if (ctx.fast_edge_wire_step) {
            return true;
        }
        if (!is_moe) return false;
        const bool is_mid = (hdr_.num_layers_total >= 8u)
                                ? (layer_idx >= 2u && layer_idx + 2u < hdr_.num_layers_total)
                                : (layer_idx > 0u && layer_idx + 1u < hdr_.num_layers_total);
        return is_mid;
    }

    bool layer_uses_spark(std::uint32_t target_l, const ForwardContext & ctx) const noexcept {
        const std::uint32_t vid_toks   = ctx.sizes[MAGI2_MOD_VIDEO];
        const std::uint32_t n_vblks    = vid_toks >> 6u;
        const std::uint32_t total_blks = (ctx.valid + 63u) >> 6u;
        const bool is_mid = (hdr_.num_layers_total >= 8u)
                                ? (target_l >= 2u && target_l + 2u < hdr_.num_layers_total)
                                : (target_l > 0u && target_l + 1u < hdr_.num_layers_total);
        const std::uint32_t keep_vblks = std::max<std::uint32_t>(3u, (n_vblks * 2u + 4u) / 5u);
        return ctx.use_spark_step && ctx.video_prefix_contiguous &&
               is_mid && n_vblks > keep_vblks && total_blks <= 510u;
    }

    std::uint32_t layer_router_param_b(std::uint32_t layer_idx, const ForwardContext & ctx) const noexcept {
        const std::uint32_t K = hdr_.moe_top_k;
        if (!ctx.use_moe_prune_step || K < 8u) return K;
        const bool prune_mid = (hdr_.num_layers_total >= 10u)
                                   ? (layer_idx >= 2u && layer_idx + 2u < hdr_.num_layers_total)
                                   : (layer_idx >= 1u && layer_idx + 1u < hdr_.num_layers_total);
        if (!prune_mid) return K;
        const std::uint32_t vcap = (ctx.moe_video_topk >= 2u && ctx.moe_video_topk < K) ? ctx.moe_video_topk : 6u;
        return K | (vcap << 8u) | (20u << 16u);
    }

    bool layer_can_split_attn(std::uint32_t T_0, const ForwardContext & ctx) const noexcept {
        if (!ctx.is_identity_perm || hdr_.num_heads_kv == 0u) return false;
        const std::uint32_t gqa_ratio = hdr_.num_heads_q / hdr_.num_heads_kv;
        const std::uint32_t bm_q = 64u / std::max(1u, gqa_ratio);
        const std::uint32_t T = ctx.total;
        if (T_0 == 0u || T_0 >= T || ctx.valid <= T_0) return false;
        if ((T_0 % 64u) != 0u || (T_0 % bm_q) != 0u) return false;
        if (T_0 > 16384u || (T - T_0) > 16384u || (T_0 >> 6u) >= 4096u) return false;
        return true;
    }

    bool can_v5_overlap_tp2(std::uint32_t T) const noexcept {
        if (!use_v3_gpu() || !is_tp2()) return false;
        if (!tp_comm_.begin_async_asym || !tp_comm_.wait_async) return false;
        if (tp_comm_.wire_dtype != MAGI2_DTYPE_Q8_0 &&
            tp_comm_.wire_dtype != MAGI2_DTYPE_Q4_0 &&
            tp_comm_.wire_dtype != MAGI2_DTYPE_Q4_HYBRID) {
            return false;
        }
        if ((hdr_.hidden_size % 64u) != 0u || T < 65u) return false;
        const std::uint32_t T_0 = ((T / 2u) + 63u) & ~63u;
        return (T_0 > 0u && T_0 < T);
    }

    struct V5MoeAsg {
        std::uint32_t tok;
        float         prob;
    };

    struct V5MoeHeadPlan {
        std::vector<std::uint32_t> active_experts;
        std::vector<std::uint32_t> tiles;
        std::vector<std::uint32_t> tok_ids;
        std::vector<float>         probs;
        std::vector<std::uint32_t> tok_slots;
        std::uint32_t              e_min = UINT32_MAX;
        std::uint32_t              e_max = 0u;

        void clear_keep_cap(std::size_t n_slots) {
            active_experts.clear();
            tiles.clear();
            tok_ids.clear();
            probs.clear();
            tok_slots.assign(n_slots, 0xFFFFFFFFu);
            e_min = UINT32_MAX;
            e_max = 0u;
        }
    };

    bool can_use_bm64_moe_gemm() const noexcept {
        const std::uint32_t mid   = hdr_.split_merge_size;
        const std::uint32_t H     = hdr_.moe_num_heads;
        const std::uint32_t d     = (H > 0u) ? (mid / H) : 0u;
        const std::uint32_t f_exp = hdr_.moe_expert_interm;
        return use_v3_gpu() && ((d & 31u) == 0u) && (d >= 32u) && ((f_exp & 31u) == 0u) && (f_exp >= 32u);
    }

    // Zero-allocation O(N) 2-pass flat counting-sort MoE Head Tile Builder (< 0.12 ms/head on Zen 2!)
    void bucket_v5_head_slice(
        std::uint32_t   h,
        std::uint32_t   r_off,
        std::uint32_t   r_cnt,
        bool            full_span,
        std::uint32_t   scratch_idx,
        V5MoeHeadPlan & hp,
        bool            identity_slots = false
    ) noexcept {
        const std::uint32_t H = hdr_.moe_num_heads;
        const std::uint32_t E = hdr_.moe_experts_per_head;
        const std::uint32_t K = hdr_.moe_top_k;
        const std::uint32_t si = scratch_idx & 3u;
        auto & cnts     = moe_cnt_scratch_[si];
        auto & curs     = moe_cur_scratch_[si];
        auto & flat_asg = moe_flat_asg_scratch_[si];
        auto & tok_fill = moe_tok_fill_scratch_[si];

        cnts.assign(E, 0u);
        curs.resize(E);
        tok_fill.assign(r_cnt, 0u);

        const std::size_t max_asg = static_cast<std::size_t>(r_cnt) * K;
        hp.clear_keep_cap(max_asg);
        if (r_cnt == 0u || E == 0u || K == 0u) return;

        const auto * top_eids  = reinterpret_cast<const std::uint32_t *>(ws_router_eids_.ptr);
        const auto * top_probs = reinterpret_cast<const float *>(ws_router_probs_.ptr);

        // Pass 1: Sequential histogram over [r_off .. r_off + r_cnt)
        std::uint32_t total_valid = 0u;
        for (std::uint32_t s_rel = 0u; s_rel < r_cnt; ++s_rel) {
            const std::size_t base = (static_cast<std::size_t>(r_off + s_rel) * H + h) * K;
            for (std::uint32_t k = 0u; k < K; ++k) {
                const std::uint32_t eid = top_eids[base + k];
                if (eid < E) {
                    ++cnts[eid];
                    ++total_valid;
                }
            }
        }
        if (total_valid == 0u) return;

        std::uint32_t run_off = 0u;
        for (std::uint32_t e = 0u; e < E; ++e) {
            curs[e] = run_off;
            const std::uint32_t c = cnts[e];
            if (c > 0u) {
                if (e < hp.e_min) hp.e_min = e;
                if (e > hp.e_max) hp.e_max = e;
                run_off += c;
            }
        }

        // Pass 2: Contiguous flat scatter + tile emission (preserves exact ascending s_rel order per expert!)
        if (flat_asg.size() < total_valid) flat_asg.resize(total_valid);
        for (std::uint32_t s_rel = 0u; s_rel < r_cnt; ++s_rel) {
            const std::size_t base = (static_cast<std::size_t>(r_off + s_rel) * H + h) * K;
            for (std::uint32_t k = 0u; k < K; ++k) {
                const std::uint32_t eid = top_eids[base + k];
                if (eid < E) {
                    flat_asg[curs[eid]++] = {s_rel, top_probs[base + k]};
                }
            }
        }

        hp.tok_ids.resize(total_valid);
        hp.probs.resize(total_valid);
        hp.active_experts.reserve(E);
        hp.tiles.reserve((total_valid / 128u + E + 4u) * 4u);

        const std::uint32_t base_e = full_span ? 0u : hp.e_min;
        std::uint32_t exp_a0 = 0u;
        for (std::uint32_t e = hp.e_min; e <= hp.e_max; ++e) {
            const std::uint32_t exp_cnt = cnts[e];
            if (exp_cnt == 0u) continue;
            const std::uint32_t active_slot = static_cast<std::uint32_t>(hp.active_experts.size());
            const std::uint32_t rel_e       = e - base_e;
            hp.active_experts.push_back(rel_e);
            for (std::uint32_t i = 0u; i < exp_cnt; ++i) {
                const std::uint32_t flat_idx = exp_a0 + i;
                const V5MoeAsg & asg = flat_asg[flat_idx];
                hp.tok_ids[flat_idx] = asg.tok;
                hp.probs[flat_idx]   = asg.prob;
                hp.tok_slots[static_cast<std::size_t>(asg.tok) * K + tok_fill[asg.tok]++] = flat_idx;
            }
            const std::uint32_t tile_slot = identity_slots ? rel_e : active_slot;
            const std::uint32_t tile_m    = can_use_bm64_moe_gemm() ? 64u : 128u;
            for (std::uint32_t off = 0u; off < exp_cnt; off += tile_m) {
                hp.tiles.push_back(tile_slot);
                hp.tiles.push_back(exp_a0 + off);
                hp.tiles.push_back(std::min(tile_m, exp_cnt - off));
                hp.tiles.push_back(0u);
            }
            exp_a0 += exp_cnt;
        }
    }

    void build_v10_union_moe_plans(V5MoeHeadPlan & peer_hp, V5MoeHeadPlan & own_hp) noexcept {
        const auto & pa = peer_hp.active_experts;
        const auto & oa = own_hp.active_experts;
        if (pa.empty() && oa.empty()) return;
        std::vector<std::uint32_t> u_act;
        u_act.reserve(pa.size() + oa.size());
        std::vector<std::uint32_t> p_map(pa.size(), 0u);
        std::vector<std::uint32_t> o_map(oa.size(), 0u);
        std::size_t ip = 0u, io = 0u;
        while (ip < pa.size() || io < oa.size()) {
            const std::uint32_t ep = (ip < pa.size()) ? pa[ip] : UINT32_MAX;
            const std::uint32_t eo = (io < oa.size()) ? oa[io] : UINT32_MAX;
            const std::uint32_t eu = std::min(ep, eo);
            const std::uint32_t uslot = static_cast<std::uint32_t>(u_act.size());
            u_act.push_back(eu);
            if (ip < pa.size() && ep == eu) p_map[ip++] = uslot;
            if (io < oa.size() && eo == eu) o_map[io++] = uslot;
        }
        for (std::size_t t = 0u; t + 3u < peer_hp.tiles.size(); t += 4u) {
            const std::uint32_t old_s = peer_hp.tiles[t];
            if (old_s < p_map.size()) peer_hp.tiles[t] = p_map[old_s];
        }
        for (std::size_t t = 0u; t + 3u < own_hp.tiles.size(); t += 4u) {
            const std::uint32_t old_s = own_hp.tiles[t];
            if (old_s < o_map.size()) own_hp.tiles[t] = o_map[old_s];
        }
        const std::uint32_t u_min = u_act.front();
        const std::uint32_t u_max = u_act.back();
        peer_hp.active_experts = u_act;
        own_hp.active_experts  = std::move(u_act);
        if (peer_hp.e_min > u_min) peer_hp.e_min = u_min;
        if (peer_hp.e_max < u_max) peer_hp.e_max = u_max;
        if (own_hp.e_min > u_min)  own_hp.e_min  = u_min;
        if (own_hp.e_max < u_max)  own_hp.e_max  = u_max;
    }

    void build_v14_union4_moe_plans(
        V5MoeHeadPlan & p0_hp,
        V5MoeHeadPlan & p1_hp,
        V5MoeHeadPlan * p2_opt,
        V5MoeHeadPlan & own_hp
    ) noexcept {
        V5MoeHeadPlan empty_p2{};
        V5MoeHeadPlan & p2_hp = p2_opt ? *p2_opt : empty_p2;
        const auto & a0 = p0_hp.active_experts;
        const auto & a1 = p1_hp.active_experts;
        const auto & a2 = p2_hp.active_experts;
        const auto & a3 = own_hp.active_experts;
        if (a0.empty() && a1.empty() && a2.empty() && a3.empty()) return;
        std::vector<std::uint32_t> u_act;
        u_act.reserve(a0.size() + a1.size() + a2.size() + a3.size());
        std::vector<std::uint32_t> m0(a0.size(), 0u), m1(a1.size(), 0u), m2(a2.size(), 0u), m3(a3.size(), 0u);
        std::size_t i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
        while (i0 < a0.size() || i1 < a1.size() || i2 < a2.size() || i3 < a3.size()) {
            const std::uint32_t e0 = (i0 < a0.size()) ? a0[i0] : UINT32_MAX;
            const std::uint32_t e1 = (i1 < a1.size()) ? a1[i1] : UINT32_MAX;
            const std::uint32_t e2 = (i2 < a2.size()) ? a2[i2] : UINT32_MAX;
            const std::uint32_t e3 = (i3 < a3.size()) ? a3[i3] : UINT32_MAX;
            const std::uint32_t eu = std::min({e0, e1, e2, e3});
            const std::uint32_t uslot = static_cast<std::uint32_t>(u_act.size());
            u_act.push_back(eu);
            if (i0 < a0.size() && e0 == eu) m0[i0++] = uslot;
            if (i1 < a1.size() && e1 == eu) m1[i1++] = uslot;
            if (i2 < a2.size() && e2 == eu) m2[i2++] = uslot;
            if (i3 < a3.size() && e3 == eu) m3[i3++] = uslot;
        }
        auto remap_t = [](V5MoeHeadPlan & hp, const std::vector<std::uint32_t> & mp) noexcept {
            for (std::size_t t = 0u; t + 3u < hp.tiles.size(); t += 4u) {
                const std::uint32_t s = hp.tiles[t];
                if (s < mp.size()) hp.tiles[t] = mp[s];
            }
        };
        remap_t(p0_hp, m0);
        remap_t(p1_hp, m1);
        if (p2_opt) remap_t(p2_hp, m2);
        remap_t(own_hp, m3);
        const std::uint32_t u_min = u_act.front();
        const std::uint32_t u_max = u_act.back();
        p0_hp.active_experts  = u_act;
        p1_hp.active_experts  = u_act;
        if (p2_opt) p2_hp.active_experts = u_act;
        own_hp.active_experts = std::move(u_act);
        auto clamp_mm = [&](V5MoeHeadPlan & hp) noexcept {
            if (hp.e_min > u_min) hp.e_min = u_min;
            if (hp.e_max < u_max) hp.e_max = u_max;
        };
        clamp_mm(p0_hp);
        clamp_mm(p1_hp);
        if (p2_opt) clamp_mm(p2_hp);
        clamp_mm(own_hp);
    }

    void copy_v5_moe_meta(const V5MoeHeadPlan & hp, std::uint32_t meta_slot) noexcept {
        const std::uint32_t b = (meta_slot < 5u) ? meta_slot : (meta_slot & 3u);
        const std::uint32_t n_act      = static_cast<std::uint32_t>(hp.active_experts.size());
        const std::uint32_t n_asg_head = static_cast<std::uint32_t>(hp.tok_ids.size());
        const std::uint32_t num_tiles  = static_cast<std::uint32_t>(hp.tiles.size() >> 2u);
        if (n_act > 0u) {
            const std::size_t act_bytes = static_cast<std::size_t>(n_act) * sizeof(std::uint32_t);
            std::memcpy(ws_moe_idx_2_[b].ptr, hp.active_experts.data(), act_bytes);
            if (num_tiles > 0u && n_asg_head > 0u) {
                const std::size_t tiles_off   = align256(act_bytes);
                const std::size_t tiles_bytes = hp.tiles.size() * sizeof(std::uint32_t);
                std::memcpy(ws_moe_idx_2_[b].ptr + tiles_off, hp.tiles.data(), tiles_bytes);
                std::memcpy(ws_moe_idx_2_[b].ptr + tiles_off + tiles_bytes, hp.tok_ids.data(), static_cast<std::size_t>(n_asg_head) * sizeof(std::uint32_t));
                std::memcpy(ws_moe_probs_2_[b].ptr, hp.probs.data(), static_cast<std::size_t>(n_asg_head) * sizeof(float));
            }
        }
        if (!hp.tok_slots.empty()) {
            std::memcpy(ws_moe_slots_2_[b].ptr, hp.tok_slots.data(), hp.tok_slots.size() * sizeof(std::uint32_t));
        }
    }

    AsyncMoePrefetcher::SpanReq make_v5_moe_prefetch_req(
        std::uint32_t         layer_idx,
        std::uint32_t         h_idx,
        const V5MoeHeadPlan * plan_opt,
        bool                  force_full_span
    ) noexcept {
        AsyncMoePrefetcher::SpanReq req{};
        if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return req;
        const std::uint32_t E = hdr_.moe_experts_per_head;
        const bool use_stripes = moe_stripe_store_.has_layer(layer_idx);
        const int cidx = find_moe_cache_slot(layer_idx, h_idx);
        if (cidx >= 0) {
            MoeCacheSlot & cs = gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)];
            if (cs.populated) return req; // count = 0 -> instant cache hit!
            if (use_stripes && cs.byte_len >= moe_stripe_store_.required_head_buffer_bytes()) {
                req.stripe_store = &moe_stripe_store_;
                req.layer_idx    = layer_idx;
                req.head_idx     = h_idx;
                req.first_expert = 0u;
                req.count        = E;
            } else {
                req.reader       = &moe_readers_[layer_idx];
                req.first_expert = h_idx * E;
                req.count        = E;
            }
            req.dst          = gpu_moe_cache_banks_[cs.bank_idx].mapped + cs.byte_off;
            req.dst_cap      = cs.byte_len;
            req.out_lead_off = &cs.lead_off;
            req.mark_cached  = &cs.populated;
            return req;
        }
        const std::uint32_t rslot = h_idx % n_moe_rings_;
        UmaBuffer & dst_ring = gpu_moe_ring_[rslot];
        req.dst          = dst_ring.mapped;
        req.dst_cap      = dst_ring.size;
        req.out_lead_off = &gpu_moe_ring_lead_[rslot];
        if (use_stripes) {
            req.stripe_store = &moe_stripe_store_;
            req.layer_idx    = layer_idx;
            req.head_idx     = h_idx;
            if (!force_full_span && plan_opt) {
                if (plan_opt->e_min > plan_opt->e_max) return req;
                req.first_expert = plan_opt->e_min;
                req.count        = plan_opt->e_max - plan_opt->e_min + 1u;
            } else {
                req.first_expert = 0u;
                req.count        = E;
            }
            return req;
        }
        if (!force_full_span && plan_opt) {
            if (plan_opt->e_min > plan_opt->e_max) return req;
            req.reader       = &moe_readers_[layer_idx];
            req.first_expert = h_idx * E + plan_opt->e_min;
            req.count        = plan_opt->e_max - plan_opt->e_min + 1u;
        } else {
            req.reader       = &moe_readers_[layer_idx];
            req.first_expert = h_idx * E;
            req.count        = E;
        }
        return req;
    }

    bool record_v5_moe_head_slice(
        std::uint32_t                layer_idx,
        std::uint32_t                h,
        std::uint32_t                r_off,
        std::uint32_t                r_cnt,
        const V5MoeHeadPlan &        hp,
        std::uint32_t                meta_slot,
        const BufferSpan &           split_span,
        const BufferSpan &           slot_out_span,
        const BufferSpan &           cb_span,
        const Magi2MoeBundleHeader & mhdr,
        bool                         barrier_before,
        bool                         unpack_all_identity = false,
        bool                         reuse_unpacked = false,
        std::uint32_t                upk_bank = 0u,
        bool                         force_unpack_active = false
    ) noexcept {
        if (r_cnt == 0u && !unpack_all_identity && !force_unpack_active) return true;
        const std::uint32_t b     = (meta_slot < 5u) ? meta_slot : (meta_slot & 3u);
        const std::uint32_t ub    = (upk_bank < n_moe_banks_) ? upk_bank : (upk_bank & 1u);
        const std::uint32_t mid   = hdr_.split_merge_size;
        const std::uint32_t H     = hdr_.moe_num_heads;
        const std::uint32_t E     = hdr_.moe_experts_per_head;
        const std::uint32_t K     = hdr_.moe_top_k;
        const std::uint32_t d     = mid / H;
        const std::uint32_t f_exp = hdr_.moe_expert_interm;
        const std::size_t mid_rb  = static_cast<std::size_t>(mid) * 2u;

        const BufferSpan split_sl     = (r_cnt > 0u) ? sub_span_rows(split_span,    r_off, r_cnt, mid_rb) : ws_dummy_;
        const BufferSpan heads_out_sl = (r_cnt > 0u) ? sub_span_rows(ws_scratch_b_, r_off, r_cnt, mid_rb) : ws_dummy_;

        const std::uint32_t n_act      = static_cast<std::uint32_t>(hp.active_experts.size());
        const std::uint32_t n_asg_head = static_cast<std::uint32_t>(hp.tok_ids.size());
        const std::uint32_t num_tiles  = static_cast<std::uint32_t>(hp.tiles.size() >> 2u);
        const bool          has_work   = (r_cnt > 0u && num_tiles > 0u && n_asg_head > 0u && n_act > 0u && hp.e_min <= hp.e_max);
        bool need_bar = barrier_before;

        auto make_head_src_ring = [&]() -> BufferSpan {
            const int cidx = find_moe_cache_slot(layer_idx, h);
            if (cidx >= 0) {
                const auto & cs = gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)];
                return make_span(gpu_moe_cache_banks_[cs.bank_idx],
                                 cs.byte_off + cs.lead_off,
                                 cs.byte_len - cs.lead_off);
            }
            const std::uint32_t rslot = h % n_moe_rings_;
            const std::size_t   loff  = gpu_moe_ring_lead_[rslot];
            return make_span(gpu_moe_ring_[rslot], loff, gpu_moe_ring_[rslot].size - loff);
        };

        auto dispatch_dual_moe_unpack = [&](std::uint32_t n_disp, bool id_flag, const BufferSpan & act_sp, bool bar_first) -> bool {
            const BufferSpan src_ring = make_head_src_ring();
            const std::uint32_t id_bit = id_flag ? 0x80000000u : 0u;
            {
                BufferSpan uspans[6] = {src_ring, cb_span, ws_moe_gu_i8_[ub], ws_moe_gu_sc_[ub], act_sp, ws_mod_};
                PushV3Util upc{};
                upc.op_mode        = 1u;
                upc.rows_or_tokens = 2u * f_exp;
                upc.cols_or_dim    = d;
                upc.param_a        = 3u;
                upc.param_b        = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                upc.param_c        = 0u | id_bit;
                upc.param_d        = n_disp;
                upc.param_e        = 0u;
                const std::uint32_t items_gu = (2u * f_exp) * (d >> 4u);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc),
                                             (items_gu + 255u) >> 8u, n_disp, 1u, bar_first)) {
                    return false;
                }
            }
            {
                BufferSpan uspans[6] = {src_ring, cb_span, ws_moe_dn_i8_[ub], ws_moe_dn_sc_[ub], act_sp, ws_mod_};
                PushV3Util upc{};
                upc.op_mode        = 1u;
                upc.rows_or_tokens = d;
                upc.cols_or_dim    = f_exp;
                upc.param_a        = 3u;
                upc.param_b        = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                upc.param_c        = 8u | id_bit;
                upc.param_d        = n_disp;
                upc.param_e        = static_cast<std::uint32_t>(mhdr.gate_up_bytes);
                const std::uint32_t items_dn = d * (f_exp >> 4u);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc),
                                             (items_dn + 255u) >> 8u, n_disp, 1u, false)) {
                    return false;
                }
            }
            return true;
        };

        if (!has_work && !reuse_unpacked) {
            if (unpack_all_identity && E > 0u) {
                const BufferSpan id_act = sub_span_bytes(ws_moe_idx_2_[b], 0u, static_cast<std::size_t>(E) * sizeof(std::uint32_t));
                if (!dispatch_dual_moe_unpack(E, true, id_act, need_bar)) return false;
                need_bar = true;
            } else if (force_unpack_active && n_act > 0u) {
                const BufferSpan u_act_sp = sub_span_bytes(ws_moe_idx_2_[b], 0u, static_cast<std::size_t>(n_act) * sizeof(std::uint32_t));
                if (!dispatch_dual_moe_unpack(n_act, false, u_act_sp, need_bar)) return false;
                need_bar = true;
            }
        }

        if (has_work) {
            const std::size_t act_bytes   = static_cast<std::size_t>(n_act) * sizeof(std::uint32_t);
            const std::size_t tiles_off   = align256(act_bytes);
            const std::size_t tiles_bytes = hp.tiles.size() * sizeof(std::uint32_t);
            const std::uint32_t n_upk     = unpack_all_identity ? E : n_act;
            const BufferSpan act_span     = sub_span_bytes(ws_moe_idx_2_[b], 0u, static_cast<std::size_t>(n_upk) * sizeof(std::uint32_t));
            const BufferSpan tiles_span   = sub_span_bytes(ws_moe_idx_2_[b], tiles_off, tiles_bytes);
            const BufferSpan tiles_and_tok_span = sub_span_bytes(
                ws_moe_idx_2_[b], tiles_off, tiles_bytes + static_cast<std::size_t>(n_asg_head) * sizeof(std::uint32_t));

            // (a) Unpack W_gate_up + W_down into dedicated ws_moe_unpack_buf_[ub] (skipped 100% when reuse_unpacked!)
            if (!reuse_unpacked) {
                if (!dispatch_dual_moe_unpack(n_upk, unpack_all_identity, act_span, need_bar)) {
                    return false;
                }
                need_bar = true;
            }
            const bool use_bm64_moe = can_use_bm64_moe_gemm();
            const Magi2PipeId moe_gemm_pipe = use_bm64_moe ? kPipeV3GemmFast : kPipeV3Gemm;
            const std::uint32_t flush32_flag = (use_bm64_moe && !active_fast_gemm_) ? 64u : 0u;
            // (b) Wide-Row GEMM W_gate_up + Direct Pre-Gather from split_sl + Fused SwiGLU7 -> ws_moe_interm_ (BF16)
            {
                BufferSpan gspans[6] = {ws_moe_gu_i8_[ub], ws_moe_gu_sc_[ub], split_sl, ws_moe_interm_, tiles_and_tok_span, ws_moe_probs_2_[b]};
                PushV3Gemm gpc{};
                gpc.num_rows            = num_tiles;
                gpc.in_features         = d;
                gpc.out_features        = f_exp;
                gpc.weight_dtype        = 0u;
                gpc.op_mode             = 2u;
                gpc.flags               = 1u | 2u | 16u | flush32_flag | (H << 8u) | (h << 16u);
                gpc.moe_rows_per_expert = 2u * f_exp;
                const std::uint32_t gu_gx = use_bm64_moe ? ((f_exp + 63u) >> 6u) : ((f_exp + 31u) >> 5u);
                if (!vk_ctx_.record_dispatch(moe_gemm_pipe, gspans, 6u, &gpc, sizeof(gpc),
                                             gu_gx, num_tiles, 1u, need_bar)) {
                    return false;
                }
            }
            // (c) In-place Wave64 ConvRot-256 on ws_moe_interm_
            if (!record_v3_convrot256(ws_moe_interm_, ws_moe_interm_, n_asg_head * f_exp, false, true)) {
                return false;
            }
            // (d) Wide-Row GEMM W_down (using co-resident ws_moe_dn_i8_[ub]!) -> 16-bit BF16 slot_out_span
            {
                BufferSpan gspans[6] = {ws_moe_dn_i8_[ub], ws_moe_dn_sc_[ub], ws_moe_interm_, slot_out_span, tiles_span, ws_moe_probs_2_[b]};
                PushV3Gemm gpc{};
                gpc.num_rows            = num_tiles;
                gpc.in_features         = f_exp;
                gpc.out_features        = d;
                gpc.weight_dtype        = 0u;
                gpc.op_mode             = 3u;
                gpc.flags               = 1u | 2u | flush32_flag; // x_bf16 | y_bf16 | optional flush32
                gpc.moe_rows_per_expert = d;
                const std::uint32_t dn_gx = use_bm64_moe ? ((d + 127u) >> 7u) : ((d + 63u) >> 6u);
                if (!vk_ctx_.record_dispatch(moe_gemm_pipe, gspans, 6u, &gpc, sizeof(gpc),
                                             dn_gx, num_tiles, 1u, true)) {
                    return false;
                }
            }
            need_bar = true;
        }
        if (r_cnt == 0u) return true;

        // (f) Coalesced 128-bit (8-BF16/thread) Deterministic Top-K Slot Gather-Sum -> BF16 heads_out_sl
        {
            const bool use_u4 = ((d & 7u) == 0u);
            BufferSpan gspans[6] = {slot_out_span, ws_moe_slots_2_[b], heads_out_sl, ws_moe_probs_2_[b], ws_dummy_, ws_mod_};
            PushV3Util gpc{};
            gpc.op_mode        = 4u;
            gpc.rows_or_tokens = r_cnt;
            gpc.cols_or_dim    = d;
            gpc.param_a        = h;
            gpc.param_b        = H;
            gpc.param_c        = use_u4 ? 2u : 1u;
            gpc.param_e        = has_work ? K : 0u;
            std::uint32_t ggx = 0u, ggy = 0u;
            split_wg_2d((r_cnt * (use_u4 ? (d >> 3u) : (d >> 1u)) + 255u) >> 8u, ggx, ggy);
            return vk_ctx_.record_dispatch(kPipeV3UnpackRot, gspans, 6u, &gpc, sizeof(gpc), ggx, ggy, 1u, need_bar);
        }
    }

    std::uint32_t wire_q_flag(bool is_q4, std::uint32_t C) const noexcept {
        if (!is_q4) return 0u;
        if (active_nf3_wire_ && ((C & 127u) == 0u)) return 3u;
        return (active_compact_q4_ && ((C & 127u) == 0u)) ? 2u : 1u;
    }

    static constexpr std::uint32_t wire_u32_count(std::uint32_t blk_total, std::uint32_t q4_blks, std::uint32_t q_flag) noexcept {
        const std::uint32_t q4_u32 =
            (q_flag == 3u) ? ((q4_blks >> 2u) * 13u) :
            (q_flag == 2u) ? ((q4_blks >> 2u) * 17u) : (q4_blks * 5u);
        return q4_u32 + (blk_total - q4_blks) * 9u;
    }

    struct V10PeerWireSplit {
        bool          enabled     = false;
        std::uint32_t q_flag      = 0u;
        std::uint32_t T_p0        = 0u;
        std::uint32_t T_p1        = 0u;
        std::uint32_t blk_p0      = 0u;
        std::uint32_t blk_p1      = 0u;
        std::uint32_t q4_blks_p0  = 0u;
        std::uint32_t q4_blks_p1  = 0u;
        std::uint32_t wire_u32_0  = 0u;
        std::size_t   wire_b0     = 0u;
        std::size_t   pkt_peer    = 0u;
        std::uint32_t blk_own     = 0u;
        std::uint32_t q4_blks_own = 0u;
        std::size_t   pkt_own     = 0u;
    };

    struct V10OverlapCarry {
        bool          attn_precomputed   = false;
        bool          qkv_preunpacked    = false;
        bool          prj_preunpacked    = false;
        bool          moe_trk_preunpacked= false;
        bool          own_kv_partial     = false;
        bool          peer0_kv_partial   = false;
        bool          phase_b_scan_hi    = true;
        std::uint32_t kv_split_blk       = 0u;
        std::uint32_t peer0_rows         = 0u;
        std::uint32_t io_prefetched_layer = UINT32_MAX;
        std::uint32_t entry_io_mask       = 0u;
        std::uint64_t entry_io_seq[5]{};
    };

    V10PeerWireSplit compute_v10_peer_wire_split(
        std::uint32_t T,
        std::uint32_t T_0,
        std::uint32_t C,
        std::uint32_t vid_rows,
        bool          is_q4
    ) const noexcept {
        const std::uint32_t T_1    = T - T_0;
        const bool          rank0  = (hdr_.tp_rank == 0u);
        const std::uint32_t r_own  = rank0 ? 0u  : T_0;
        const std::uint32_t T_own  = rank0 ? T_0 : T_1;
        const std::uint32_t r_peer = rank0 ? T_0 : 0u;
        const std::uint32_t T_peer = rank0 ? T_1 : T_0;

        V10PeerWireSplit sp{};
        sp.q_flag  = wire_q_flag(is_q4, C);
        sp.blk_own = (T_own * C) >> 5u;
        const std::uint32_t blk_peer = (T_peer * C) >> 5u;
        const std::uint32_t vid_own  = (r_own  < vid_rows) ? std::min(T_own,  vid_rows - r_own)  : 0u;
        const std::uint32_t vid_peer = (r_peer < vid_rows) ? std::min(T_peer, vid_rows - r_peer) : 0u;
        sp.q4_blks_own = is_q4 ? ((vid_own  * C) >> 5u) : 0u;
        const std::uint32_t q4_blks_peer = is_q4 ? ((vid_peer * C) >> 5u) : 0u;
        sp.pkt_own  = static_cast<std::size_t>(wire_u32_count(sp.blk_own, sp.q4_blks_own, sp.q_flag)) * 4u;
        sp.pkt_peer = static_cast<std::size_t>(wire_u32_count(blk_peer,   q4_blks_peer,   sp.q_flag)) * 4u;

        // Symmetric 50/50 peer wire chunk split on both TP0 and TP1 (v11 runs full 50% Split-KV immediately on TP1 too!)
        const std::uint32_t T_p0_cand = ((T_peer / 2u) + 63u) & ~63u;
        if (tp_comm_.begin_async_staged && tp_comm_.commit_tx && tp_comm_.abort_staged &&
            tp_comm_.wait_rx_milestone && T_p0_cand >= 64u && T_p0_cand < T_peer) {
            sp.enabled    = true;
            sp.T_p0       = T_p0_cand;
            sp.T_p1       = T_peer - T_p0_cand;
            sp.blk_p0     = (sp.T_p0 * C) >> 5u;
            sp.blk_p1     = blk_peer - sp.blk_p0;
            sp.q4_blks_p0 = std::min(q4_blks_peer, sp.blk_p0);
            sp.q4_blks_p1 = q4_blks_peer - sp.q4_blks_p0;
            sp.wire_u32_0 = wire_u32_count(sp.blk_p0, sp.q4_blks_p0, sp.q_flag);
            sp.wire_b0    = static_cast<std::size_t>(sp.wire_u32_0) * 4u;
        } else {
            sp.enabled    = false;
            sp.T_p0       = T_peer;
            sp.T_p1       = 0u;
            sp.blk_p0     = blk_peer;
            sp.blk_p1     = 0u;
            sp.q4_blks_p0 = q4_blks_peer;
            sp.q4_blks_p1 = 0u;
            sp.wire_u32_0 = static_cast<std::uint32_t>(sp.pkt_peer >> 2u);
            sp.wire_b0    = sp.pkt_peer;
        }
        return sp;
    }

    // v12 A-2 / v18: Multi-Chunk Streaming Pre-Send RS Descriptor (4-chunk, 5-chunk, or 6-chunk 12.5%+18.75%x2+16.7%x3 zero-NIC-starvation!)
    struct V12PeerWireSplit4 {
        bool          enabled   = false;
        std::uint32_t n_chunks  = 4u;
        std::uint32_t p0_chunks = 2u;
        std::uint32_t T_c[6]{};
        std::uint32_t r_off[6]{};
        std::uint32_t blk_c[6]{};
        std::uint32_t br_u32_off[6]{};
        std::uint32_t wire_u32_off[6]{};
        std::uint32_t q4_c[6]{};
        std::size_t   cum_bytes[6]{};
    };

    V12PeerWireSplit4 compute_v12_peer_wire_split4(
        const V10PeerWireSplit & sp,
        std::uint32_t            r_peer,
        std::uint32_t            C,
        bool                     slim_first_chunk = false,
        bool                     split_p0_3way    = false
    ) const noexcept {
        V12PeerWireSplit4 s4{};
        if (!sp.enabled) return s4;
        s4.enabled = true;
        if (split_p0_3way && sp.T_p0 >= 384u) {
            s4.p0_chunks = 3u;
            if (slim_first_chunk && sp.T_p1 >= 384u) {
                // v18: 6-Chunk (12.5% + 18.75% x 2 + 25.0% [75% Split-KV Phase B!] + 12.5% x 2) Zero-Starvation Tr1 RS!
                // T_c[3] matches sp4_ag.T_c[2] (25%) so p0_merge_chunks == 4u runs Phase B across all 75% of Peer!
                s4.n_chunks  = 6u;
                s4.T_c[0]    = ((sp.T_p0 / 4u) + 63u) & ~63u;
                const std::uint32_t rem0 = sp.T_p0 - s4.T_c[0];
                s4.T_c[1]    = ((rem0 / 2u) + 63u) & ~63u;
                s4.T_c[2]    = rem0 - s4.T_c[1];
                s4.T_c[3]    = ((sp.T_p1 / 2u) + 63u) & ~63u;
                const std::uint32_t rem1 = sp.T_p1 - s4.T_c[3];
                s4.T_c[4]    = (rem1 >= 128u) ? (((rem1 / 2u) + 63u) & ~63u) : rem1;
                s4.T_c[5]    = rem1 - s4.T_c[4];
            } else {
                s4.n_chunks  = 5u;
                s4.T_c[0]    = ((sp.T_p0 / 3u) + 63u) & ~63u;
                const std::uint32_t rem0 = sp.T_p0 - s4.T_c[0];
                s4.T_c[1]    = ((rem0 / 2u) + 63u) & ~63u;
                s4.T_c[2]    = rem0 - s4.T_c[1];
                s4.T_c[3]    = (sp.T_p1 >= 128u) ? (((sp.T_p1 / 2u) + 63u) & ~63u) : sp.T_p1;
                s4.T_c[4]    = sp.T_p1 - s4.T_c[3];
            }
        } else {
            s4.n_chunks  = 4u;
            s4.p0_chunks = 2u;
            if (slim_first_chunk && sp.T_p0 >= 256u) {
                s4.T_c[0] = ((sp.T_p0 / 4u) + 63u) & ~63u;
            } else {
                s4.T_c[0] = (sp.T_p0 >= 128u) ? (((sp.T_p0 / 2u) + 63u) & ~63u) : sp.T_p0;
            }
            s4.T_c[1] = sp.T_p0 - s4.T_c[0];
            s4.T_c[2] = (sp.T_p1 >= 128u) ? (((sp.T_p1 / 2u) + 63u) & ~63u) : sp.T_p1;
            s4.T_c[3] = sp.T_p1 - s4.T_c[2];
        }

        std::uint32_t row_acc      = 0u;
        std::uint32_t blk_acc      = 0u;
        std::uint32_t wire_u32_acc = 0u;
        std::uint32_t q4_rem       = sp.q4_blks_p0 + sp.q4_blks_p1;
        for (std::uint32_t i = 0u; i < s4.n_chunks; ++i) {
            s4.r_off[i]        = r_peer + row_acc;
            s4.blk_c[i]        = (s4.T_c[i] * C) >> 5u;
            s4.br_u32_off[i]   = blk_acc * 16u;
            s4.q4_c[i]         = std::min(q4_rem, s4.blk_c[i]);
            q4_rem            -= s4.q4_c[i];
            s4.wire_u32_off[i] = wire_u32_acc;
            wire_u32_acc      += wire_u32_count(s4.blk_c[i], s4.q4_c[i], sp.q_flag);
            s4.cum_bytes[i]    = static_cast<std::size_t>(wire_u32_acc) * 4u;
            row_acc           += s4.T_c[i];
            blk_acc           += s4.blk_c[i];
        }
        return s4;
    }

    bool record_v10_wire_encode_slice(
        const BufferSpan & br_peer,
        std::uint32_t      blk_cnt,
        std::uint32_t      br_u32_off,
        std::uint32_t      wire_u32_off,
        std::uint32_t      q4_blks,
        std::uint32_t      q_flag,
        bool               barrier_before
    ) noexcept {
        if (blk_cnt == 0u) return true;
        std::uint32_t gx = 0u, gy = 0u;
        split_wg_2d((blk_cnt + 31u) >> 5u, gx, gy);
        BufferSpan enc_spans[6] = {br_peer, ws_dummy_, ws_wire_tx_, ws_dummy_, ws_inv_perm_, ws_mod_};
        PushV3Util epc{};
        epc.op_mode        = 0u;
        epc.rows_or_tokens = blk_cnt;
        epc.cols_or_dim    = wire_u32_off;
        epc.param_a        = br_u32_off;
        epc.param_d        = q4_blks;
        epc.param_e        = q_flag;
        return vk_ctx_.record_dispatch(kPipeV3Comm, enc_spans, 6u, &epc, sizeof(epc), gx, gy, 1u, barrier_before);
    }

    bool record_v10_wire_decode_slice(
        const BufferSpan & br_peer,
        std::uint32_t      blk_cnt,
        std::uint32_t      br_u32_off,
        std::uint32_t      wire_u32_off,
        std::uint32_t      q4_blks,
        std::uint32_t      q_flag,
        bool               barrier_before
    ) noexcept {
        if (blk_cnt == 0u) return true;
        std::uint32_t gx = 0u, gy = 0u;
        split_wg_2d((blk_cnt + 31u) >> 5u, gx, gy);
        BufferSpan ag_spans[6] = {ws_wire_rx_ag_, ws_dummy_, br_peer, ws_dummy_, ws_inv_perm_, ws_mod_};
        PushV3Util apc{};
        apc.op_mode        = 1u;
        apc.rows_or_tokens = blk_cnt;
        apc.cols_or_dim    = wire_u32_off;
        apc.param_a        = br_u32_off;
        apc.param_b        = 0u;
        apc.param_c        = 0u;
        apc.param_d        = q4_blks;
        apc.param_e        = q_flag;
        return vk_ctx_.record_dispatch(kPipeV3Comm, ag_spans, 6u, &apc, sizeof(apc), gx, gy, 1u, barrier_before);
    }

    // v10 Asymmetric 2-Chunk Pipelined (Staged RS + Milestone AG) Sequence-Parallel x Tensor-Parallel (SP+TP) Transition:
    //   TP0 owns Half 0 [0 .. T_0) and sends Half 1 [T_0 .. T) during RS;
    //   TP1 owns Half 1 [T_0 .. T) and sends Half 0 [0 .. T_0) during RS.
    //   Supports pre-staged Tr1 RS (Chunk 0 NIC TX overlapped with Chunk 1 GPU compute), early on_rs_start NVMe DMA launch,
    //   and sub-packet wait_rx_milestone AG (decoding & running Peer Chunk 0 + forward Split-KV inside AG wait_async!).
    template <typename FnOnRsStart, typename FnDuringRsOwn, typename FnOnRsDone, typename FnDuringAgOwn, typename FnAgPeerSlice>
    bool run_v5_tp2_sp_transition(
        BufferSpan &          branch_full,
        std::uint32_t         T,
        std::uint32_t         T_0,
        std::uint32_t         C,
        std::uint32_t         num_modality_cur,
        std::uint32_t         vid_rows,
        bool                  is_q4,
        bool                  is_tr2,
        bool                  rs_already_started,
        std::uint64_t         rs_pre_gpu_us,
        V5TransitionProfile & prof,
        FnOnRsStart &&        on_rs_start,
        FnDuringRsOwn &&      during_rs_own,
        FnOnRsDone &&         on_rs_done,
        FnDuringAgOwn &&      during_ag_own,
        FnAgPeerSlice &&      on_ag_peer_slice,
        bool                  async_post_ag = false
    ) noexcept {
        const std::uint32_t T_1 = T - T_0;
        const std::uint32_t W   = hdr_.num_streams * C;
        const std::size_t   str_rb = static_cast<std::size_t>(W) * streams_elem_bytes();

        const bool rank0 = (hdr_.tp_rank == 0u);
        const std::uint32_t r_own  = rank0 ? 0u  : T_0;
        const std::uint32_t T_own  = rank0 ? T_0 : T_1;
        const std::uint32_t r_peer = rank0 ? T_0 : 0u;
        const std::uint32_t T_peer = rank0 ? T_1 : T_0;
        const V10PeerWireSplit sp = compute_v10_peer_wire_split(T, T_0, C, vid_rows, is_q4);
        const std::uint32_t q_flag = sp.q_flag;

        const BufferSpan br_own   = sub_span_rows(branch_full, r_own,  T_own,  static_cast<std::size_t>(C) * 2u);
        const BufferSpan br_peer  = sub_span_rows(branch_full, r_peer, T_peer, static_cast<std::size_t>(C) * 2u);
        const BufferSpan str_own  = sub_span_rows(ws_streams_, r_own,  T_own,  str_rb);

        std::uint32_t bgx_own = 0u, bgy_own = 0u;
        split_wg_2d((sp.blk_own + 31u) >> 5u, bgx_own, bgy_own);

        if (!rs_already_started) {
            const std::uint32_t blk_peer = (T_peer * C) >> 5u;
            const std::uint32_t q4_peer  = sp.q4_blks_p0 + sp.q4_blks_p1;
            if (!record_v10_wire_encode_slice(br_peer, blk_peer, 0u, 0u, q4_peer, q_flag, true) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
            errno = 0;
            if (!tp_comm_.begin_async_asym(tp_comm_.user, ws_wire_tx_.ptr, sp.pkt_peer, ws_wire_rx_.ptr, sp.pkt_own)) {
                std::snprintf(last_err_, sizeof(last_err_), "v5_rs_begin_failed(errno=%d)", errno);
                return false;
            }
        }

        const auto t_rss0 = std::chrono::steady_clock::now();
        const bool rss_ok = on_rs_start();
        const auto t_rs0  = std::chrono::steady_clock::now();
        bool gpu_ok = rss_ok && vk_ctx_.begin_batch() && during_rs_own() && vk_ctx_.submit_and_wait();
        if (!gpu_ok && rss_ok) (void)vk_ctx_.submit_and_wait();
        const auto t_rs1 = std::chrono::steady_clock::now();
        // v18 ③: Kick off next-layer entry-head NVMe O_DIRECT DMA IMMEDIATELY after during_rs_own()'s GPU fence completes
        // (all MoE rings of Layer l are 100% finished at t_rs1!) BEFORE sleeping in tp_comm_.wait_async()!
        const bool cb_ok = gpu_ok ? on_rs_done() : false;
        const auto t_rs_cb = std::chrono::steady_clock::now();
        errno = 0;
        const bool rs_ok = tp_comm_.wait_async(tp_comm_.user);
        const auto t_rs2 = std::chrono::steady_clock::now();
        const auto rs_gpu_us  = rs_pre_gpu_us +
                                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_rs1 - t_rs0).count());
        const auto rs_wait_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_rs2 - t_rs_cb).count());
        const auto rs_io_us   = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_rs0 - t_rss0).count()) +
                                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_rs_cb - t_rs1).count());
        if (is_tr2) {
            prof.tr2_rs_gpu_us  += rs_gpu_us;
            prof.tr2_rs_wait_us += rs_wait_us;
        } else {
            prof.tr1_rs_gpu_us  += rs_gpu_us;
            prof.tr1_rs_wait_us += rs_wait_us;
        }
        prof.nvme_wait_us += rs_io_us;
        if (!gpu_ok || !rs_ok || !cb_ok) {
            if (!rs_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v5_rs_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        const V12PeerWireSplit4 sp4_ag = compute_v12_peer_wire_split4(sp, r_peer, C);
        const bool use_mile25 = (is_tr2 && sp.enabled && sp4_ag.enabled && sp4_ag.T_c[0] > 0u && sp4_ag.T_c[1] > 0u &&
                                 tp_comm_.wait_rx_bytes != nullptr);
        const bool use_mile75 = (sp.enabled && sp4_ag.enabled && sp4_ag.T_c[2] > 0u && sp4_ag.T_c[3] > 0u &&
                                 tp_comm_.wait_rx_bytes != nullptr);
        const std::size_t first_rx_mile = use_mile25 ? sp4_ag.cum_bytes[0] : sp.wire_b0;

        // 3. v18 ②: 2-Chunk Async Ping-Pong GPU RS_Sum + Re-Encode(Own-Half -> ws_wire_tx_) + Bit-Exact Local BF16 Sync:
        //    Starts 1GbE AG NIC TX immediately after Chunk A (25%, ~0.55 ms) while Chunk B (75%, ~1.65 ms) finishes on Slot 1!
        bool ag_started = false;
        const std::uint32_t T_own_a = ((T_own / 4u) + 63u) & ~63u;
        if (sp.enabled && T_own >= 256u && T_own_a > 0u && T_own_a < T_own) {
            const std::uint32_t blk_own_a = (T_own_a * C) >> 5u;
            const std::uint32_t blk_own_b = sp.blk_own - blk_own_a;
            const std::uint32_t q4_own_a  = std::min(sp.q4_blks_own, blk_own_a);
            const std::uint32_t q4_own_b  = sp.q4_blks_own - q4_own_a;
            const std::uint32_t u32_own_a = wire_u32_count(blk_own_a, q4_own_a, q_flag);
            const std::size_t   b_own_a   = static_cast<std::size_t>(u32_own_a) * 4u;

            std::uint32_t gx_a = 0u, gy_a = 0u, gx_b = 0u, gy_b = 0u;
            split_wg_2d((blk_own_a + 31u) >> 5u, gx_a, gy_a);
            split_wg_2d((blk_own_b + 31u) >> 5u, gx_b, gy_b);
            BufferSpan rs_spans[6] = {ws_wire_rx_, br_own, br_own, ws_wire_tx_, ws_inv_perm_, ws_mod_};

            PushV3Util rpc_a{};
            rpc_a.op_mode        = 1u;
            rpc_a.rows_or_tokens = blk_own_a;
            rpc_a.cols_or_dim    = 0u;
            rpc_a.param_a        = 0u;
            rpc_a.param_b        = 1u;
            rpc_a.param_c        = 1u;
            rpc_a.param_d        = q4_own_a;
            rpc_a.param_e        = q_flag;

            PushV3Util rpc_b{};
            rpc_b.op_mode        = 1u;
            rpc_b.rows_or_tokens = blk_own_b;
            rpc_b.cols_or_dim    = u32_own_a;
            rpc_b.param_a        = blk_own_a * 16u;
            rpc_b.param_b        = 1u;
            rpc_b.param_c        = 1u;
            rpc_b.param_d        = q4_own_b;
            rpc_b.param_e        = q_flag;

            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc_a, sizeof(rpc_a), gx_a, gy_a, 1u, false) ||
                !vk_ctx_.submit_async() ||
                !vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc_b, sizeof(rpc_b), gx_b, gy_b, 1u, false) ||
                !vk_ctx_.submit_async() ||
                !vk_ctx_.wait_current_slot()) {
                (void)vk_ctx_.wait_submitted();
                return false;
            }
            errno = 0;
            ag_started = tp_comm_.begin_async_staged(tp_comm_.user, ws_wire_tx_.ptr, b_own_a, sp.pkt_own,
                                                     ws_wire_rx_ag_.ptr, sp.pkt_peer, first_rx_mile);
            if (!vk_ctx_.wait_submitted()) {
                if (ag_started) tp_comm_.abort_staged(tp_comm_.user);
                return false;
            }
            if (!ag_started) {
                std::snprintf(last_err_, sizeof(last_err_), "v5_ag_begin_failed(errno=%d)", errno);
                return false;
            }
            tp_comm_.commit_tx(tp_comm_.user, sp.pkt_own);
        } else {
            BufferSpan rs_spans[6] = {ws_wire_rx_, br_own, br_own, ws_wire_tx_, ws_inv_perm_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 1u;
            rpc.rows_or_tokens = sp.blk_own;
            rpc.param_a        = 0u;
            rpc.param_b        = 1u;
            rpc.param_c        = 1u;
            rpc.param_d        = sp.q4_blks_own;
            rpc.param_e        = q_flag;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx_own, bgy_own, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
            errno = 0;
            ag_started = sp.enabled
                ? tp_comm_.begin_async_staged(tp_comm_.user, ws_wire_tx_.ptr, sp.pkt_own, sp.pkt_own,
                                              ws_wire_rx_ag_.ptr, sp.pkt_peer, first_rx_mile)
                : tp_comm_.begin_async_asym(tp_comm_.user, ws_wire_tx_.ptr, sp.pkt_own, ws_wire_rx_ag_.ptr, sp.pkt_peer);
            if (!ag_started) {
                std::snprintf(last_err_, sizeof(last_err_), "v5_ag_begin_failed(errno=%d)", errno);
                return false;
            }
        }
        const auto t_ag0 = std::chrono::steady_clock::now();
        gpu_ok = vk_ctx_.begin_batch() &&
                 record_v3_mhc_slice(1u, r_own, T_own, C, num_modality_cur, str_own, nullptr, nullptr, br_own, 1u | 2u, false) &&
                 during_ag_own() &&
                 vk_ctx_.submit_and_wait();
        if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
        const auto t_ag1 = std::chrono::steady_clock::now();

        std::uint64_t ag_gpu_us  = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag1 - t_ag0).count());
        std::uint64_t ag_wait_us = 0u;
        bool ag_ok = false;

        if (gpu_ok && sp.enabled) {
            errno = 0;
            const bool mile_ok = tp_comm_.wait_rx_milestone(tp_comm_.user);
            const auto t_ag_m0 = std::chrono::steady_clock::now();
            ag_wait_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_m0 - t_ag1).count());
            bool mile50_ok = true;
            if (mile_ok && use_mile25) {
                // v18 ②: 4-Stage Tr2 AG (25% -> 50% -> 75% -> 100%) wakes GPU ~56 ms earlier on Peer[0..25%)!
                const BufferSpan br_c0  = sub_span_rows(branch_full, sp4_ag.r_off[0], sp4_ag.T_c[0], static_cast<std::size_t>(C) * 2u);
                const BufferSpan str_c0 = sub_span_rows(ws_streams_, sp4_ag.r_off[0], sp4_ag.T_c[0], str_rb);
                gpu_ok = vk_ctx_.begin_batch() &&
                         record_v10_wire_decode_slice(br_peer, sp4_ag.blk_c[0], sp4_ag.br_u32_off[0],
                                                      sp4_ag.wire_u32_off[0], sp4_ag.q4_c[0], q_flag, false) &&
                         record_v3_mhc_slice(1u, sp4_ag.r_off[0], sp4_ag.T_c[0], C, num_modality_cur, str_c0, nullptr, nullptr, br_c0, 1u | 2u, true) &&
                         on_ag_peer_slice(sp4_ag.r_off[0], sp4_ag.T_c[0], /*ag_stage=*/0u) &&
                         vk_ctx_.submit_and_wait();
                if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
                const auto t_ag_25_1 = std::chrono::steady_clock::now();
                ag_gpu_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_25_1 - t_ag_m0).count());
                if (gpu_ok) {
                    errno = 0;
                    mile50_ok = tp_comm_.wait_rx_bytes(tp_comm_.user, sp4_ag.cum_bytes[1]);
                    const auto t_ag_50_0 = std::chrono::steady_clock::now();
                    ag_wait_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_50_0 - t_ag_25_1).count());
                    if (mile50_ok) {
                        const BufferSpan br_c1  = sub_span_rows(branch_full, sp4_ag.r_off[1], sp4_ag.T_c[1], static_cast<std::size_t>(C) * 2u);
                        const BufferSpan str_c1 = sub_span_rows(ws_streams_, sp4_ag.r_off[1], sp4_ag.T_c[1], str_rb);
                        gpu_ok = vk_ctx_.begin_batch() &&
                                 record_v10_wire_decode_slice(br_peer, sp4_ag.blk_c[1], sp4_ag.br_u32_off[1],
                                                              sp4_ag.wire_u32_off[1], sp4_ag.q4_c[1], q_flag, false) &&
                                 record_v3_mhc_slice(1u, sp4_ag.r_off[1], sp4_ag.T_c[1], C, num_modality_cur, str_c1, nullptr, nullptr, br_c1, 1u | 2u, true) &&
                                 on_ag_peer_slice(sp4_ag.r_off[1], sp4_ag.T_c[1], /*ag_stage=*/0u) &&
                                 vk_ctx_.submit_and_wait();
                        if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
                    } else {
                        gpu_ok = false;
                    }
                    const auto t_ag_50_1 = std::chrono::steady_clock::now();
                    ag_gpu_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_50_1 - t_ag_50_0).count());
                }
            } else if (mile_ok) {
                const BufferSpan br_p0  = sub_span_rows(branch_full, r_peer, sp.T_p0, static_cast<std::size_t>(C) * 2u);
                const BufferSpan str_p0 = sub_span_rows(ws_streams_, r_peer, sp.T_p0, str_rb);
                gpu_ok = vk_ctx_.begin_batch() &&
                         record_v10_wire_decode_slice(br_peer, sp.blk_p0, 0u, 0u, sp.q4_blks_p0, q_flag, false) &&
                         record_v3_mhc_slice(1u, r_peer, sp.T_p0, C, num_modality_cur, str_p0, nullptr, nullptr, br_p0, 1u | 2u, true) &&
                         on_ag_peer_slice(r_peer, sp.T_p0, /*ag_stage=*/0u) &&
                         vk_ctx_.submit_and_wait();
                if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
                const auto t_ag_50_1 = std::chrono::steady_clock::now();
                ag_gpu_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_50_1 - t_ag_m0).count());
            } else {
                gpu_ok = false;
            }
            auto t_ag_prev = std::chrono::steady_clock::now();

            // v13 ①-C / v18 ①: 75% Sub-Packet RX Milestone (runs Peer[50%..75%) Decode + mHC.post + MoE_Pre/Next_QKV + Split-KV Phase A
            // IN PARALLEL with the final 25% of the AG packet crossing 1GbE LAN!)
            bool mile75_ok = true;
            if (gpu_ok && use_mile75) {
                errno = 0;
                mile75_ok = tp_comm_.wait_rx_bytes(tp_comm_.user, sp4_ag.cum_bytes[2]);
                const auto t_ag_75_0 = std::chrono::steady_clock::now();
                ag_wait_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_75_0 - t_ag_prev).count());
                if (mile75_ok) {
                    const BufferSpan br_c2  = sub_span_rows(branch_full, sp4_ag.r_off[2], sp4_ag.T_c[2], static_cast<std::size_t>(C) * 2u);
                    const BufferSpan str_c2 = sub_span_rows(ws_streams_, sp4_ag.r_off[2], sp4_ag.T_c[2], str_rb);
                    gpu_ok = vk_ctx_.begin_batch() &&
                             record_v10_wire_decode_slice(br_peer, sp4_ag.blk_c[2], sp4_ag.br_u32_off[2],
                                                          sp4_ag.wire_u32_off[2], sp4_ag.q4_c[2], q_flag, false) &&
                             record_v3_mhc_slice(1u, sp4_ag.r_off[2], sp4_ag.T_c[2], C, num_modality_cur, str_c2, nullptr, nullptr, br_c2, 1u | 2u, true) &&
                             on_ag_peer_slice(sp4_ag.r_off[2], sp4_ag.T_c[2], /*ag_stage=*/1u) &&
                             vk_ctx_.submit_and_wait();
                    if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
                } else {
                    gpu_ok = false;
                }
                const auto t_ag_75_1 = std::chrono::steady_clock::now();
                ag_gpu_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag_75_1 - t_ag_75_0).count());
                t_ag_prev = t_ag_75_1;
            }

            errno = 0;
            ag_ok = tp_comm_.wait_async(tp_comm_.user) && mile_ok && mile50_ok && mile75_ok;
            const auto t_ag2 = std::chrono::steady_clock::now();
            ag_wait_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag2 - t_ag_prev).count());
        } else {
            errno = 0;
            ag_ok = tp_comm_.wait_async(tp_comm_.user);
            const auto t_ag2 = std::chrono::steady_clock::now();
            ag_wait_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag2 - t_ag1).count());
        }

        if (is_tr2) {
            prof.tr2_ag_gpu_us  += ag_gpu_us;
            prof.tr2_ag_wait_us += ag_wait_us;
        } else {
            prof.tr1_ag_gpu_us  += ag_gpu_us;
            prof.tr1_ag_wait_us += ag_wait_us;
        }
        if (!gpu_ok || !ag_ok) {
            if (!ag_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v5_ag_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        // 5. Post-AG — GPU AG_Decode + mHC.post + on_ag_peer_slice on final remaining Peer rows (just 25% when use_mile75!)
        const std::uint32_t r_rem    = use_mile75 ? sp4_ag.r_off[3]        : (sp.enabled ? (r_peer + sp.T_p0) : r_peer);
        const std::uint32_t T_rem    = use_mile75 ? sp4_ag.T_c[3]          : (sp.enabled ? sp.T_p1            : T_peer);
        const std::uint32_t blk_rem  = use_mile75 ? sp4_ag.blk_c[3]        : (sp.enabled ? sp.blk_p1          : sp.blk_p0);
        const std::uint32_t br_u32_r = use_mile75 ? sp4_ag.br_u32_off[3]   : (sp.enabled ? (sp.blk_p0 * 16u)  : 0u);
        const std::uint32_t wr_u32_r = use_mile75 ? sp4_ag.wire_u32_off[3] : (sp.enabled ? sp.wire_u32_0      : 0u);
        const std::uint32_t q4_rem   = use_mile75 ? sp4_ag.q4_c[3]         : (sp.enabled ? sp.q4_blks_p1      : sp.q4_blks_p0);
        const BufferSpan br_rem  = sub_span_rows(branch_full, r_rem, T_rem, static_cast<std::size_t>(C) * 2u);
        const BufferSpan str_rem = sub_span_rows(ws_streams_, r_rem, T_rem, str_rb);
        return vk_ctx_.begin_batch() &&
               record_v10_wire_decode_slice(br_peer, blk_rem, br_u32_r, wr_u32_r, q4_rem, q_flag, false) &&
               record_v3_mhc_slice(1u, r_rem, T_rem, C, num_modality_cur, str_rem, nullptr, nullptr, br_rem, 1u | 2u, true) &&
               on_ag_peer_slice(r_rem, T_rem, /*ag_stage=*/2u) &&
               (async_post_ag ? vk_ctx_.submit_async() : vk_ctx_.submit_and_wait());
    }

    bool record_v4_attn_qkv_slice(
        std::uint32_t layer_idx,
        std::uint32_t num_modality,
        std::uint32_t T,
        std::uint32_t r_off,
        std::uint32_t r_cnt,
        bool          first_in_batch,
        bool          reuse_qkv_w
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_a_w = find_tensor(lpfx + "mhc_attn.proj.weight");
        const TensorView * mhc_a_b = find_tensor(lpfx + "mhc_attn.bias");
        const std::string pfx = lpfx + "attention.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * lin_g = find_tensor(pfx + "linear_g.weight");
        const TensorView * qkv_w = find_tensor(pfx + "linear_qkv.weight");
        if (!mhc_a_w || !mhc_a_b || !pre_n || !lin_g || !qkv_w) return false;

        const std::uint32_t C     = hdr_.hidden_size;
        const std::uint32_t W     = hdr_.num_streams * C;
        const std::uint32_t Hq    = hdr_.num_heads_q;
        const std::uint32_t Hkv   = hdr_.num_heads_kv;
        const std::uint32_t D     = hdr_.head_dim;
        const std::uint32_t QKVsz = (Hq + 2u * Hkv) * D;
        const std::size_t kv_bytes = align256(static_cast<std::size_t>(T) * (Hkv * D) * 2u);
        const std::size_t g_bytes  = align256(static_cast<std::size_t>(T) * Hq * 4u);
        const BufferSpan  g_span   = sub_span_bytes(ws_scratch_d_, 2u * kv_bytes, g_bytes);

        const BufferSpan str_sl  = sub_span_rows(ws_streams_,   r_off, r_cnt, static_cast<std::size_t>(W) * streams_elem_bytes());
        const BufferSpan brin_sl = sub_span_rows(ws_branch_in_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan xn_sl   = sub_span_rows(ws_x_norm_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan g_sl    = sub_span_rows(g_span,        r_off, r_cnt, static_cast<std::size_t>(Hq) * 4u);
        const BufferSpan qkv_sl  = sub_span_rows(ws_scratch_a_, r_off, r_cnt, static_cast<std::size_t>(QKVsz) * 2u);

        const bool lg_rot  = (lin_g->meta.dtype == MAGI2_DTYPE_W3A8 || lin_g->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool qkv_rot = (qkv_w->meta.dtype == MAGI2_DTYPE_W3A8 || qkv_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        if (!record_v3_mhc_slice(0u, r_off, r_cnt, C, num_modality, str_sl, mhc_a_w, mhc_a_b, brin_sl, 1u | 2u, !first_in_batch)) {
            return false;
        }
        if (qkv_rot && !lg_rot && ((C & 255u) == 0u)) {
            const BufferSpan unrot_sl = sub_span_rows(ws_rot_x_, 0u, r_cnt, static_cast<std::size_t>(C) * 2u);
            return record_v3_mhc_slice(3u, r_off, r_cnt, C, num_modality, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u | 16u, true, &unrot_sl) &&
                   record_v3_linear_slice(*lin_g, nullptr, Hq, C, r_off, r_cnt, num_modality, unrot_sl, g_sl, 0u, true, false, false, true, false, 0u, false, kTrkAux) &&
                   record_v3_linear_slice(*qkv_w, nullptr, QKVsz, C, r_off, r_cnt, num_modality, xn_sl, qkv_sl, 0u, true, true, true, !reuse_qkv_w, true, 0u, reuse_qkv_w, kTrkAttnQkv);
        }
        if (!record_v3_mhc_slice(2u, r_off, r_cnt, C, num_modality, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true)) {
            return false;
        }
        if (lg_rot && !record_v3_convrot256(xn_sl, xn_sl, r_cnt * C, false, true)) return false;
        if (!record_v3_linear_slice(*lin_g, nullptr, Hq, C, r_off, r_cnt, num_modality, xn_sl, g_sl, 0u, true, false, false, true, lg_rot, 0u, false, kTrkAux)) {
            return false;
        }
        if (qkv_rot && !lg_rot && !record_v3_convrot256(xn_sl, xn_sl, r_cnt * C, false, true)) return false;
        return record_v3_linear_slice(*qkv_w, nullptr, QKVsz, C, r_off, r_cnt, num_modality, xn_sl, qkv_sl, 0u, true, true, true, true, qkv_rot, 0u, reuse_qkv_w, kTrkAttnQkv);
    }

    bool record_v4_attn_pass0_slice(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx,
        std::uint32_t          r_off,
        std::uint32_t          r_cnt,
        bool                   barrier_before
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::string pfx = "block.layers." + std::to_string(layer_idx) + ".attention.";
        const TensorView * q_n   = find_tensor(pfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(pfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(pfx + "sinks");
        if (!q_n || !k_n || !snk_t) return false;

        const std::uint32_t T   = ctx.total;
        const std::uint32_t C   = hdr_.hidden_size;
        const std::uint32_t Hq  = hdr_.num_heads_q;
        const std::uint32_t Hkv = hdr_.num_heads_kv;
        const std::uint32_t D   = hdr_.head_dim;
        const std::uint32_t g_hq = global_num_heads_q();
        const std::uint32_t rope_dim  = (g_hq > 0u && (C % g_hq) == 0u) ? (C / g_hq) : D;
        const std::uint32_t rope_half = rope_dim >> 1u;

        const std::size_t kv_bytes = align256(static_cast<std::size_t>(T) * (Hkv * D) * 2u);
        const std::size_t g_bytes  = align256(static_cast<std::size_t>(T) * Hq * 4u);
        BufferSpan attn_spans[13] = {
            ws_scratch_a_,
            q_n->gpu_span,
            k_n->gpu_span,
            ws_rope_,
            snk_t->gpu_span,
            sub_span_bytes(ws_scratch_d_, 2u * kv_bytes, g_bytes),
            ws_perm_,
            ws_inv_perm_,
            ws_mod_,
            ws_scratch_b_,
            sub_span_bytes(ws_scratch_d_, 0u, kv_bytes),
            sub_span_bytes(ws_scratch_d_, kv_bytes, kv_bytes),
            ws_attn_out_,
        };
        PushAttn pca{};
        pca.seq_total     = T;
        pca.seq_valid     = ctx.valid;
        pca.num_heads_q   = Hq;
        pca.num_heads_kv  = Hkv;
        pca.num_modality  = num_modality | (rope_half << 8u);
        pca.rms_eps       = 1.0e-6f;
        pca.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

        const std::uint32_t slot_wgs = (Hq + 2u * Hkv + 3u) >> 2u;
        const std::uint32_t r_end = r_off + r_cnt;
        for (std::uint32_t r0 = r_off; r0 < r_end; r0 += 16384u) {
            const std::uint32_t cnt = std::min(16384u, r_end - r0);
            pca.pass_mode = 0u | (r0 << 8u);
            if (!vk_ctx_.record_dispatch(kPipeV3Attn, attn_spans, 13u, &pca, sizeof(pca), cnt, slot_wgs, 1u, (r0 == r_off) ? barrier_before : false)) {
                return false;
            }
        }
        return true;
    }

    bool record_v4_dense_mlp_gu_slice(
        std::uint32_t layer_idx,
        std::uint32_t num_modality,
        std::uint32_t r_off,
        std::uint32_t r_cnt,
        bool          first_in_batch,
        bool          reuse_gu_w
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * gu_w  = find_tensor(pfx + "gate_up_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !gu_w) return false;

        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t W = hdr_.num_streams * C;
        const std::uint32_t F = hdr_.intermediate_size;
        const BufferSpan str_sl  = sub_span_rows(ws_streams_,   r_off, r_cnt, static_cast<std::size_t>(W) * streams_elem_bytes());
        const BufferSpan brin_sl = sub_span_rows(ws_branch_in_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan xn_sl   = sub_span_rows(ws_x_norm_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan gu_sl   = sub_span_rows(ws_dense_gu_,  r_off, r_cnt, static_cast<std::size_t>(F) * 2u);

        const bool gu_rot = (gu_w->meta.dtype == MAGI2_DTYPE_W3A8 || gu_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool fuse_rn_rot = gu_rot && ((C & 255u) == 0u);
        return record_v3_mhc_slice(0u, r_off, r_cnt, C, num_modality, str_sl, mhc_m_w, mhc_m_b, brin_sl, 1u | 2u, !first_in_batch) &&
               record_v3_mhc_slice(fuse_rn_rot ? 3u : 2u, r_off, r_cnt, C, num_modality, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true) &&
               ((!gu_rot || fuse_rn_rot) || record_v3_convrot256(xn_sl, xn_sl, r_cnt * C, false, true)) &&
               record_v3_linear_slice(*gu_w, nullptr, 2u * F, C, r_off, r_cnt, num_modality, xn_sl, gu_sl, 1u, true, true, true, true, gu_rot, 0u, reuse_gu_w);
    }

    bool record_v4_moe_pre_stage1_slice(
        std::uint32_t layer_idx,
        std::uint32_t num_modality,
        std::uint32_t T,
        std::uint32_t r_off,
        std::uint32_t r_cnt,
        bool          first_in_batch,
        bool          moe_trk_preunpacked = false
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n   = find_tensor(pfx + "pre_norm.weight");
        const TensorView * split_w = find_tensor(pfx + "split_linear.weight");
        const TensorView * s_gu    = find_tensor(pfx + "shared_gate_up_proj.weight");
        const TensorView * m_gu    = find_tensor(pfx + "modality_gate_up_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !split_w || !s_gu || !m_gu) return false;

        const std::uint32_t C     = hdr_.hidden_size;
        const std::uint32_t W     = hdr_.num_streams * C;
        const std::uint32_t mid   = hdr_.split_merge_size;
        const std::uint32_t f_shr = hdr_.shared_expert_interm;
        const std::uint32_t f_mod = hdr_.modality_expert_interm;

        const std::size_t split_bytes = align256(static_cast<std::size_t>(T) * mid * 2u);
        const std::size_t s_tmp_bytes = align256(static_cast<std::size_t>(T) * f_shr * 2u);
        const std::size_t m_tmp_bytes = align256(static_cast<std::size_t>(T) * f_mod * 2u);
        const BufferSpan split_span = sub_span_bytes(ws_scratch_a_, 0u, split_bytes);
        const BufferSpan s_tmp_span = sub_span_bytes(ws_scratch_a_, split_bytes, s_tmp_bytes);
        const BufferSpan m_tmp_span = sub_span_bytes(ws_scratch_a_, split_bytes + s_tmp_bytes, m_tmp_bytes);

        const BufferSpan str_sl  = sub_span_rows(ws_streams_,   r_off, r_cnt, static_cast<std::size_t>(W) * streams_elem_bytes());
        const BufferSpan brin_sl = sub_span_rows(ws_branch_in_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan xn_sl   = sub_span_rows(ws_x_norm_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);

        const bool xnorm_rot = (s_gu->meta.dtype == MAGI2_DTYPE_W3A8 || s_gu->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool fuse_rn_rot = xnorm_rot && ((C & 255u) == 0u);
        if (!record_v3_mhc_slice(0u, r_off, r_cnt, C, num_modality, str_sl, mhc_m_w, mhc_m_b, brin_sl, 1u | 2u, !first_in_batch) ||
            !record_v3_mhc_slice(fuse_rn_rot ? 3u : 2u, r_off, r_cnt, C, MAGI2_NUM_MODALITIES, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true)) {
            return false;
        }
        if (xnorm_rot && !fuse_rn_rot && !record_v3_convrot256(xn_sl, xn_sl, r_cnt * C, false, true)) {
            return false;
        }
        const bool inter_bar = !moe_trk_preunpacked || !xnorm_rot;
        return record_v3_linear_slice(*split_w, nullptr, mid, C, r_off, r_cnt, 1u, xn_sl,
                                      sub_span_rows(split_span, r_off, r_cnt, static_cast<std::size_t>(mid) * 2u),
                                      0u, true, true, true, true, xnorm_rot, 0u, moe_trk_preunpacked, kTrkMoeSplit) &&
               record_v3_linear_slice(*s_gu, nullptr, 2u * f_shr, C, r_off, r_cnt, 1u, xn_sl,
                                      sub_span_rows(s_tmp_span, r_off, r_cnt, static_cast<std::size_t>(f_shr) * 2u),
                                      1u, true, true, true, inter_bar, xnorm_rot, 0u, moe_trk_preunpacked, kTrkMoeSGu) &&
               record_v3_linear_slice(*m_gu, nullptr, 2u * f_mod, C, r_off, r_cnt, MAGI2_NUM_MODALITIES, xn_sl,
                                      sub_span_rows(m_tmp_span, r_off, r_cnt, static_cast<std::size_t>(f_mod) * 2u),
                                      1u, true, true, true, inter_bar, xnorm_rot, 0u, moe_trk_preunpacked, kTrkMoeMGu);
    }

    bool record_v4_moe_pre_stage2_slice(
        std::uint32_t          layer_idx,
        std::uint32_t          T,
        std::uint32_t          r_off,
        std::uint32_t          r_cnt,
        const ForwardContext & ctx,
        bool                   barrier_before,
        bool                   moe_trk_preunpacked = false
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::string pfx = "block.layers." + std::to_string(layer_idx) + ".mlp.";
        const TensorView * s_dn  = find_tensor(pfx + "shared_down_proj.weight");
        const TensorView * m_dn  = find_tensor(pfx + "modality_down_proj.weight");
        const TensorView * rtr_w = find_tensor(pfx + "moe_mlp.router.weight");
        const TensorView * rtr_b = find_tensor(pfx + "moe_mlp.router.expert_bias");
        if (!s_dn || !m_dn || !rtr_w || !rtr_b) return false;

        const std::uint32_t C     = hdr_.hidden_size;
        const std::uint32_t mid   = hdr_.split_merge_size;
        const std::uint32_t H     = hdr_.moe_num_heads;
        const std::uint32_t E     = hdr_.moe_experts_per_head;
        const std::uint32_t K     = hdr_.moe_top_k;
        const std::uint32_t d     = mid / H;
        const std::uint32_t f_shr = hdr_.shared_expert_interm;
        const std::uint32_t f_mod = hdr_.modality_expert_interm;

        const std::size_t split_bytes = align256(static_cast<std::size_t>(T) * mid * 2u);
        const std::size_t s_tmp_bytes = align256(static_cast<std::size_t>(T) * f_shr * 2u);
        const std::size_t m_tmp_bytes = align256(static_cast<std::size_t>(T) * f_mod * 2u);
        const BufferSpan split_span = sub_span_bytes(ws_scratch_a_, 0u, split_bytes);
        const BufferSpan s_tmp_span = sub_span_bytes(ws_scratch_a_, split_bytes, s_tmp_bytes);
        const BufferSpan m_tmp_span = sub_span_bytes(ws_scratch_a_, split_bytes + s_tmp_bytes, m_tmp_bytes);

        const BufferSpan sp_sl   = sub_span_rows(split_span,       r_off, r_cnt, static_cast<std::size_t>(mid) * 2u);
        const BufferSpan st_sl   = sub_span_rows(s_tmp_span,       r_off, r_cnt, static_cast<std::size_t>(f_shr) * 2u);
        const BufferSpan mt_sl   = sub_span_rows(m_tmp_span,       r_off, r_cnt, static_cast<std::size_t>(f_mod) * 2u);
        const BufferSpan rlog_sl = sub_span_rows(ws_moe_interm_,   r_off, r_cnt, static_cast<std::size_t>(H) * E * 4u);
        const BufferSpan reid_sl = sub_span_rows(ws_router_eids_,  r_off, r_cnt, static_cast<std::size_t>(H) * K * 4u);
        const BufferSpan rprb_sl = sub_span_rows(ws_router_probs_, r_off, r_cnt, static_cast<std::size_t>(H) * K * 4u);

        const bool sdn_rot = (s_dn->meta.dtype == MAGI2_DTYPE_W3A8 || s_dn->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool mdn_rot = (m_dn->meta.dtype == MAGI2_DTYPE_W3A8 || m_dn->meta.dtype == MAGI2_DTYPE_W4_INT8);
        bool bar = barrier_before;
        if (sdn_rot) {
            if (!record_v3_convrot256(st_sl, st_sl, r_cnt * f_shr, false, bar)) return false;
            bar = false;
        }
        if (mdn_rot) {
            if (!record_v3_convrot256(mt_sl, mt_sl, r_cnt * f_mod, false, bar)) return false;
            bar = false;
        }
        if (!record_v3_linear_slice(*s_dn, nullptr, C, f_shr, r_off, r_cnt, 1u, st_sl,
                                    sub_span_rows(ws_scratch_c_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u),
                                    0u, true, true, true, (sdn_rot || mdn_rot) ? true : bar, sdn_rot, 0u, moe_trk_preunpacked, kTrkMoeSDn) ||
            !record_v3_linear_slice(*m_dn, nullptr, C, f_mod, r_off, r_cnt, MAGI2_NUM_MODALITIES, mt_sl,
                                    sub_span_rows(ws_mod_out_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u),
                                    0u, true, true, true, !moe_trk_preunpacked, mdn_rot, 0u, moe_trk_preunpacked, kTrkMoeMDn) ||
            !record_v3_linear_slice(*rtr_w, nullptr, H * E, d, r_off, r_cnt, 1u,
                                    sp_sl, rlog_sl, 0u, true, false, false, false, false, H, false, kTrkAux)) {
            return false;
        }
        const BufferSpan mod_sl = sub_span_rows(ws_mod_, r_off, r_cnt, 4u);
        BufferSpan rspans[6] = {rlog_sl, rtr_b->gpu_span, reid_sl, rprb_sl, ws_dummy_, mod_sl};
        PushV3Util rpc{};
        rpc.op_mode        = 6u;
        rpc.rows_or_tokens = r_cnt;
        rpc.cols_or_dim    = E;
        rpc.param_a        = H;
        rpc.param_b        = layer_router_param_b(layer_idx, ctx);
        std::memcpy(&rpc.param_d, &hdr_.moe_route_scale, sizeof(std::uint32_t));
        std::uint32_t rgx = 0u, rgy = 0u;
        split_wg_2d((r_cnt * H * 16u + 255u) >> 8u, rgx, rgy);
        return vk_ctx_.record_dispatch(kPipeV3UnpackRot, rspans, 6u, &rpc, sizeof(rpc), rgx, rgy, 1u, true) &&
               record_v3_convrot256(sp_sl, sp_sl, r_cnt * mid, false, false);
    }

    bool record_v4_3way_combine_slice(
        std::uint32_t r_off,
        std::uint32_t r_cnt,
        std::uint32_t C,
        bool          barrier_before
    ) noexcept {
        if (r_cnt == 0u) return true;
        const BufferSpan br_sl = sub_span_rows(ws_branch_out_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan sc_sl = sub_span_rows(ws_scratch_c_,  r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan sd_sl = sub_span_rows(ws_mod_out_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        BufferSpan cspans[6] = {br_sl, sc_sl, br_sl, ws_dummy_, sd_sl, ws_mod_};
        PushV3Util cpc{};
        cpc.op_mode        = 5u;
        cpc.rows_or_tokens = (r_cnt * C) >> 1u;
        std::uint32_t cgx = 0u, cgy = 0u;
        split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
        return vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, barrier_before);
    }

    bool run_v5_overlapped_layer(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        bool                   is_moe,
        bool                   has_next,
        std::uint32_t          next_num_modality,
        std::uint32_t          T_0,
        const ForwardContext & ctx,
        V10OverlapCarry &      carry,
        V5TransitionProfile &  prof
    ) noexcept {
        ++prof.layers;
        const std::uint32_t T   = ctx.total;
        const std::uint32_t T_1 = T - T_0;
        const bool rank0        = (hdr_.tp_rank == 0u);
        const std::uint32_t r_own  = rank0 ? 0u  : T_0;
        const std::uint32_t T_own  = rank0 ? T_0 : T_1;
        const std::uint32_t r_peer = rank0 ? T_0 : 0u;
        const std::uint32_t T_peer = rank0 ? T_1 : T_0;

        const std::uint32_t C     = hdr_.hidden_size;
        const std::uint32_t Hq    = hdr_.num_heads_q;
        const std::uint32_t Hkv   = hdr_.num_heads_kv;
        const std::uint32_t D     = hdr_.head_dim;
        const std::uint32_t Qsz   = Hq * D;
        const std::uint32_t KVsz  = Hkv * D;
        const std::uint32_t QKVsz = Qsz + 2u * KVsz;

        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const std::string apfx = lpfx + "attention.";
        const TensorView * prj_w = find_tensor(apfx + "linear_proj.weight");
        const TensorView * q_n   = find_tensor(apfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(apfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(apfx + "sinks");
        if (!prj_w || !q_n || !k_n || !snk_t) return false;

        const std::uint32_t H = hdr_.moe_num_heads;
        const bool use_q4_wire = layer_uses_q4_wire(layer_idx, is_moe, ctx);
        const bool use_4bank_moe = (n_moe_banks_ >= 3u && H >= 8u);
        // v10 Proposal 1: 3-Bank Co-Resident MoE Arena pre-unpacks Heads 0..2 inside Tr1 RS (launching Heads 3..5 NVMe DMA
        // at t=0 of Tr1 AG, 180 ms earlier!), overlaps 3 heads in Tr1 AG, and overlaps ALL 4 heads (Heads 4..7) in Tr2 RS!
        const std::uint32_t n_tr1_ov = use_4bank_moe ? 3u : std::min<std::uint32_t>(H, 2u);
        const std::uint32_t n_tr2_ov = use_4bank_moe
                                           ? 4u
                                           : ((H > n_tr1_ov) ? std::min<std::uint32_t>(H - n_tr1_ov, use_q4_wire ? 2u : 3u) : 0u);
        const std::uint32_t mid_end  = H - n_tr2_ov;

        const std::uint32_t entry_cap = use_4bank_moe ? std::min<std::uint32_t>(5u, n_moe_rings_) : 3u;

        auto prefetch_layer_entry_heads = [&](std::uint32_t target_l, std::uint32_t req_mask = 0x1Fu) -> bool {
            if (target_l > hdr_.layer_end_inclusive || target_l >= moe_readers_.size() || !moe_readers_[target_l].is_open()) {
                return true;
            }
            if (moe_readers_[target_l].header().dtype != MAGI2_DTYPE_W3A8) return true;
            if (carry.io_prefetched_layer != target_l) {
                if (carry.io_prefetched_layer != UINT32_MAX && !moe_prefetcher_.wait()) return false;
                carry.io_prefetched_layer = target_l;
                carry.entry_io_mask       = 0u;
                for (auto & s : carry.entry_io_seq) s = 0u;
            }
            const std::uint32_t n0         = std::min<std::uint32_t>(H, entry_cap);
            const std::uint32_t valid_mask = (n0 > 0u) ? ((1u << n0) - 1u) : 0u;
            const std::uint32_t todo       = (req_mask & valid_mask) & ~carry.entry_io_mask;
            if (todo == 0u) return true;
            for (std::uint32_t h = 0u; h < n0; ++h) {
                if (((todo >> h) & 1u) == 0u) continue;
                if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(target_l, h, nullptr, true), &carry.entry_io_seq[h])) {
                    return false;
                }
                carry.entry_io_mask |= (1u << h);
            }
            return true;
        };

        std::uint64_t cur_entry_seq[5]{};
        if (is_moe) {
            if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return false;
            if (moe_readers_[layer_idx].header().dtype != MAGI2_DTYPE_W3A8) return false;
            const std::uint32_t full_entry_mask = (H > 0u) ? ((1u << std::min<std::uint32_t>(H, entry_cap)) - 1u) : 0u;
            if (carry.io_prefetched_layer != layer_idx || carry.entry_io_mask != full_entry_mask) {
                if (!prefetch_layer_entry_heads(layer_idx, 0x1Fu)) return false;
            }
            for (std::uint32_t h = 0u; h < 5u; ++h) {
                cur_entry_seq[h]      = carry.entry_io_seq[h];
                carry.entry_io_seq[h] = 0u;
            }
            carry.io_prefetched_layer = UINT32_MAX;
            carry.entry_io_mask       = 0u;
        }
        auto abort_prefetch = [&]() noexcept {
            (void)moe_prefetcher_.wait();
            carry.io_prefetched_layer = UINT32_MAX;
            carry.entry_io_mask       = 0u;
            for (auto & s : carry.entry_io_seq) s = 0u;
        };

        // v16 Proposal 4: Enqueue Head 3 into free ring[3] immediately at Layer l entry (AFTER Tr2 AG TCP finishes so Tr2 AG
        // suffers zero extra NVMe DMA contention, yet ~150 ms BEFORE during_tr1_rs_own so Head 2 -> Head 3 streams seamlessly!)
        bool          h3_early_enqueued = false;
        std::uint64_t h3_early_seq      = 0u;

        // 1. Attention Pre-QKV + Pass 0 (skipped if overlapped behind Layer l-1 Tr2 AG!) + 2-Chunk Staged Pre-Send Tr1 RS
        if (!vk_ctx_.begin_batch()) {
            abort_prefetch();
            return false;
        }
        bool batch_has_work = false;
        if (!carry.attn_precomputed) {
            carry.own_kv_partial      = false;
            carry.peer0_kv_partial    = false;
            carry.qkv_preunpacked     = false;
            carry.prj_preunpacked     = false;
            carry.moe_trk_preunpacked = false;
            if (!record_v4_attn_qkv_slice(layer_idx, num_modality, T, 0u, T, true, false) ||
                !record_v4_attn_pass0_slice(layer_idx, num_modality, ctx, 0u, T, true)) {
                abort_prefetch();
                return false;
            }
            batch_has_work = true;
        }

        const std::uint32_t g_hq      = global_num_heads_q();
        const std::uint32_t rope_dim  = (g_hq > 0u && (C % g_hq) == 0u) ? (C / g_hq) : D;
        const std::uint32_t rope_half = rope_dim >> 1u;
        const std::size_t kv_bytes = align256(static_cast<std::size_t>(T) * KVsz * 2u);
        const std::size_t g_bytes  = align256(static_cast<std::size_t>(T) * Hq * 4u);
        BufferSpan k_span = sub_span_bytes(ws_scratch_d_, 0u,            kv_bytes);
        BufferSpan v_span = sub_span_bytes(ws_scratch_d_, kv_bytes,      kv_bytes);
        BufferSpan g_span = sub_span_bytes(ws_scratch_d_, 2u * kv_bytes, g_bytes);

        const std::uint32_t gqa_ratio = Hq / Hkv;
        const std::uint32_t bm_q = 64u / gqa_ratio;
        static constexpr std::uint32_t kV5AttnRowChunk = 16384u;
        const std::uint32_t vid_toks   = ctx.sizes[MAGI2_MOD_VIDEO];
        const std::uint32_t n_vblks    = vid_toks >> 6u;
        const std::uint32_t keep_vblks = std::max<std::uint32_t>(3u, (n_vblks * 2u + 4u) / 5u);
        const bool run_spark           = layer_uses_spark(layer_idx, ctx);
        const bool can_split_attn      = layer_can_split_attn(T_0, ctx);
        const std::uint32_t split_blk  = T_0 >> 6u;

        auto record_spark_pool_range = [&](std::uint32_t vb_off, std::uint32_t vb_cnt, bool need_bar) -> bool {
            if (vb_cnt == 0u) return true;
            BufferSpan pool_spans[6] = {k_span, ws_dummy_, ws_k_cent_, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util ppc{};
            ppc.op_mode        = 4u;
            ppc.rows_or_tokens = ctx.valid;
            ppc.cols_or_dim    = vid_toks;
            ppc.param_a        = vb_off;
            ppc.param_b        = Hkv;
            return vk_ctx_.record_dispatch(kPipeV3Comm, pool_spans, 6u, &ppc, sizeof(ppc), vb_cnt, Hkv, 1u, need_bar);
        };

        auto record_pass1_ex = [&](std::uint32_t target_l,
                                   std::uint32_t target_nmod,
                                   bool          target_spark,
                                   std::uint32_t r0,
                                   std::uint32_t r_cnt,
                                   std::uint32_t pm,          // 1=Full, 2=Split-KV Phase A, 3=Split-KV Phase B
                                   std::uint32_t spk_mode,
                                   std::uint32_t spk_keep,
                                   bool          scan_hi_flag,
                                   std::uint32_t sb_override,
                                   bool          need_bar) -> bool {
            if (r_cnt == 0u) return true;
            const std::string t_apfx = "block.layers." + std::to_string(target_l) + ".attention.";
            const TensorView * t_qn  = (target_l == layer_idx) ? q_n   : find_tensor(t_apfx + "q_norm.weight");
            const TensorView * t_kn  = (target_l == layer_idx) ? k_n   : find_tensor(t_apfx + "k_norm.weight");
            const TensorView * t_snk = (target_l == layer_idx) ? snk_t : find_tensor(t_apfx + "sinks");
            if (!t_qn || !t_kn || !t_snk) return false;

            const std::uint32_t eff_sb = (sb_override > 0u) ? sb_override : split_blk;
            const std::uint32_t q_wgs  = (r_cnt + bm_q - 1u) / bm_q;
            if (target_spark) {
                BufferSpan sel_spans[6] = {ws_scratch_b_, ws_k_cent_, ws_spark_tbl_, g_span, ws_inv_perm_, ws_mod_};
                PushV3Util spc{};
                spc.op_mode        = 5u;
                spc.rows_or_tokens = ctx.valid;
                spc.cols_or_dim    = vid_toks;
                spc.param_a        = Hq;
                spc.param_b        = Hkv;
                spc.param_c        = spk_keep;
                spc.param_d        = r0;
                spc.param_e        = 1u | (spk_mode << 1u) | (eff_sb << 4u);
                if (!vk_ctx_.record_dispatch(kPipeV3Comm, sel_spans, 6u, &spc, sizeof(spc), q_wgs, Hkv, 1u, need_bar)) {
                    return false;
                }
                need_bar = true;
            }
            BufferSpan a_spans[13] = {
                target_spark ? ws_spark_tbl_ : ws_scratch_a_,
                t_qn->gpu_span, t_kn->gpu_span, ws_rope_, t_snk->gpu_span, g_span,
                ws_perm_, ws_inv_perm_, ws_mod_, ws_scratch_b_, k_span, v_span, ws_attn_out_,
            };
            PushAttn p{};
            p.seq_total     = T;
            p.seq_valid     = ctx.valid;
            p.num_heads_q   = Hq;
            p.num_heads_kv  = Hkv;
            p.num_modality  = target_nmod | (rope_half << 8u) |
                              (target_spark ? 0x10000u : 0u) |
                              ((pm >= 2u && scan_hi_flag) ? 0x20000u : 0u) |
                              ((pm >= 2u) ? (eff_sb << 18u) : 0u);
            p.pass_mode     = pm | (r0 << 8u);
            p.rms_eps       = 1.0e-6f;
            p.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
            return vk_ctx_.record_dispatch(kPipeV3Attn, a_spans, 13u, &p, sizeof(p), q_wgs, Hkv, 1u, need_bar);
        };

        const bool cur_prj_pre       = carry.prj_preunpacked;
        const bool cur_moe_trk_pre   = carry.moe_trk_preunpacked;
        const bool cur_own_partial   = can_split_attn && !run_spark && carry.own_kv_partial && (carry.kv_split_blk > 0u);
        const bool cur_peer0_partial = can_split_attn && !run_spark && carry.peer0_kv_partial && (carry.kv_split_blk > 0u);
        const bool cur_pb_hi         = carry.phase_b_scan_hi;
        const std::uint32_t cur_sb   = carry.kv_split_blk;
        const std::uint32_t cur_p0_r = carry.peer0_rows;
        carry.attn_precomputed    = false;
        carry.qkv_preunpacked     = false;
        carry.prj_preunpacked     = false;
        carry.moe_trk_preunpacked = false;
        carry.own_kv_partial   = false;
        carry.peer0_kv_partial = false;
        carry.phase_b_scan_hi  = true;
        carry.kv_split_blk     = 0u;
        carry.peer0_rows       = 0u;

        if (run_spark && n_vblks > 0u) {
            if (!record_spark_pool_range(0u, n_vblks, batch_has_work)) {
                abort_prefetch();
                return false;
            }
            batch_has_work = true;
        }

        const bool prj_rot = (prj_w->meta.dtype == MAGI2_DTYPE_W3A8 || prj_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const std::size_t qsz_rb = static_cast<std::size_t>(Qsz) * 2u;
        auto record_prj_slice_inplace = [&](std::uint32_t r_sl, std::uint32_t T_sl, bool w_ready, bool bar_in) -> bool {
            if (T_sl == 0u) return true;
            const BufferSpan mi_sl = sub_span_rows(ws_attn_out_,   r_sl, T_sl, qsz_rb);
            const BufferSpan bo_sl = sub_span_rows(ws_branch_out_, r_sl, T_sl, static_cast<std::size_t>(C) * 2u);
            if (prj_rot) {
                return record_v3_convrot256(mi_sl, mi_sl, T_sl * Qsz, false, bar_in) &&
                       record_v3_linear_slice(*prj_w, nullptr, C, Qsz, r_sl, T_sl, num_modality,
                                               mi_sl, bo_sl, 0u, true, true, true, true, true, 0u, w_ready, kTrkAttnPrj);
            }
            return record_v3_linear_slice(*prj_w, nullptr, C, Qsz, r_sl, T_sl, num_modality,
                                          mi_sl, bo_sl, 0u, true, true, true, bar_in, false, 0u, false, kTrkAttnPrj);
        };

        const V10PeerWireSplit  sp_tr1  = compute_v10_peer_wire_split(T, T_0, C, vid_toks, use_q4_wire);
        const V12PeerWireSplit4 sp4_tr1 = compute_v12_peer_wire_split4(sp_tr1, r_peer, C, /*slim_first_chunk=*/true, /*split_p0_3way=*/true);
        const BufferSpan br_peer_full = sub_span_rows(ws_branch_out_, r_peer, T_peer, static_cast<std::size_t>(C) * 2u);
        const std::uint32_t q_flag_tr1 = sp_tr1.q_flag;
        bool tr1_rs_staged = false;
        std::uint64_t tr1_rs_pre_gpu_us = 0u;

        if (can_split_attn && sp4_tr1.enabled) {
            // v18: 2-Slot Async Ping-Pong 6-Chunk (12.5% + 18.75% x 2 + 16.7% x 3) Zero-Starvation Streaming Pre-Send Tr1 RS!
            // Starts 1GbE NIC TX after just 12.5% (~19 ms) and keeps every subsequent chunk <= preceding TX window (0 ms NIC starvation)!
            const std::uint32_t p0_mc = sp4_tr1.p0_chunks;
            const std::uint32_t p0_merge_chunks =
                (!cur_peer0_partial) ? 0u :
                (cur_p0_r == sp_tr1.T_p0 + sp4_tr1.T_c[p0_mc]) ? (p0_mc + 1u) :
                (cur_p0_r == sp_tr1.T_p0) ? p0_mc : 0u;
            std::uint32_t c_list[6]{};
            std::uint32_t n_c = 0u;
            for (std::uint32_t ci = 0u; ci < sp4_tr1.n_chunks; ++ci) {
                if (sp4_tr1.T_c[ci] > 0u) c_list[n_c++] = ci;
            }
            auto submit_tr1_chunk = [&](std::uint32_t idx) -> bool {
                const std::uint32_t ci = c_list[idx];
                const bool ci_merge = (ci < p0_merge_chunks);
                return (idx == 0u || vk_ctx_.begin_batch()) &&
                       record_pass1_ex(layer_idx, num_modality, run_spark, sp4_tr1.r_off[ci], sp4_tr1.T_c[ci],
                                       ci_merge ? 3u : 1u, 0u, keep_vblks,
                                       ci_merge ? cur_pb_hi : false, ci_merge ? cur_sb : 0u,
                                       (idx == 0u) ? batch_has_work : false) &&
                       record_prj_slice_inplace(sp4_tr1.r_off[ci], sp4_tr1.T_c[ci], (idx == 0u) ? cur_prj_pre : true, true) &&
                       record_v10_wire_encode_slice(br_peer_full, sp4_tr1.blk_c[ci], sp4_tr1.br_u32_off[ci],
                                                    sp4_tr1.wire_u32_off[ci], sp4_tr1.q4_c[ci], q_flag_tr1, true) &&
                       vk_ctx_.submit_async();
            };
            auto t_pre_0 = std::chrono::steady_clock::now();
            if (n_c > 0u && !submit_tr1_chunk(0u)) {
                (void)vk_ctx_.wait_submitted();
                abort_prefetch();
                return false;
            }
            for (std::uint32_t idx = 0u; idx < n_c; ++idx) {
                const std::uint32_t ci = c_list[idx];
                const bool has_more = (idx + 1u < n_c);
                if (has_more && !submit_tr1_chunk(idx + 1u)) {
                    (void)vk_ctx_.wait_submitted();
                    if (tr1_rs_staged) tp_comm_.abort_staged(tp_comm_.user);
                    abort_prefetch();
                    return false;
                }
                const bool fence_ok = has_more ? vk_ctx_.wait_current_slot() : vk_ctx_.wait_submitted();
                if (!fence_ok) {
                    (void)vk_ctx_.wait_submitted();
                    if (tr1_rs_staged) tp_comm_.abort_staged(tp_comm_.user);
                    abort_prefetch();
                    return false;
                }
                if (!tr1_rs_staged) {
                    errno = 0;
                    if (!tp_comm_.begin_async_staged(tp_comm_.user, ws_wire_tx_.ptr, sp4_tr1.cum_bytes[ci], sp_tr1.pkt_peer,
                                                     ws_wire_rx_.ptr, sp_tr1.pkt_own, sp_tr1.pkt_own)) {
                        (void)vk_ctx_.wait_submitted();
                        abort_prefetch();
                        std::snprintf(last_err_, sizeof(last_err_), "v12_tr1_rs_stage_failed(errno=%d)", errno);
                        return false;
                    }
                    tr1_rs_staged = true;
                    t_pre_0 = std::chrono::steady_clock::now();
                } else {
                    tp_comm_.commit_tx(tp_comm_.user, sp4_tr1.cum_bytes[ci]);
                }
            }
            if (tr1_rs_staged) {
                tp_comm_.commit_tx(tp_comm_.user, sp_tr1.pkt_peer);
                const auto t_pre_1 = std::chrono::steady_clock::now();
                tr1_rs_pre_gpu_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_pre_1 - t_pre_0).count());
            }
        } else {
            if (can_split_attn) {
                const bool use_p_merge = (cur_peer0_partial && cur_p0_r == T_peer);
                if (!record_pass1_ex(layer_idx, num_modality, run_spark, r_peer, T_peer,
                                     use_p_merge ? 3u : 1u, 0u, keep_vblks,
                                     use_p_merge ? cur_pb_hi : false, use_p_merge ? cur_sb : 0u, batch_has_work)) {
                    abort_prefetch();
                    return false;
                }
                batch_has_work = true;
            } else if (T <= kV5AttnRowChunk) {
                if (!record_pass1_ex(layer_idx, num_modality, run_spark, 0u, T,
                                     1u, 0u, keep_vblks, false, 0u, batch_has_work)) {
                    abort_prefetch();
                    return false;
                }
                batch_has_work = true;
            } else {
                if (batch_has_work && !vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    return false;
                }
                for (std::uint32_t r0 = 0u; r0 < T; r0 += kV5AttnRowChunk) {
                    const std::uint32_t r_cnt = std::min(kV5AttnRowChunk, T - r0);
                    if (!vk_ctx_.begin_batch() ||
                        !record_pass1_ex(layer_idx, num_modality, run_spark, r0, r_cnt,
                                         1u, 0u, keep_vblks, false, 0u, false) ||
                        !vk_ctx_.submit_and_wait()) {
                        abort_prefetch();
                        return false;
                    }
                }
                if (!vk_ctx_.begin_batch()) {
                    abort_prefetch();
                    return false;
                }
                batch_has_work = false;
            }
            if (!record_prj_slice_inplace(r_peer, T_peer, cur_prj_pre, batch_has_work)) {
                abort_prefetch();
                return false;
            }
        }

        const std::uint32_t nr  = n_moe_rings_;
        const std::uint32_t mid = hdr_.split_merge_size;
        const std::uint32_t K   = hdr_.moe_top_k;
        const std::uint32_t d   = (H > 0u) ? (mid / H) : 0u;
        const std::size_t slot_out_rows  = (ws_half_moe_interm_ && use_4bank_moe)
                                               ? ((static_cast<std::size_t>(T) / 2u) + 128u)
                                               : static_cast<std::size_t>(T);
        const std::size_t split_bytes    = is_moe ? align256(static_cast<std::size_t>(T) * mid * 2u) : 0u;
        const std::size_t slot_out_bytes = is_moe ? align256(slot_out_rows * K * d * 2u) : 0u;
        const BufferSpan split_span    = is_moe ? sub_span_bytes(ws_scratch_a_, 0u,          split_bytes) : BufferSpan{};
        const BufferSpan slot_out_span = is_moe ? sub_span_bytes(ws_scratch_a_, split_bytes, slot_out_bytes) : BufferSpan{};
        const std::size_t lut_slot     = static_cast<std::size_t>(1u + (layer_idx - hdr_.layer_start));
        const BufferSpan  cb_span      = is_moe ? make_span(gpu_moe_luts_, lut_slot * MAGI2_QTIP_LUTS_BYTES, 64u) : BufferSpan{};

        // 2. Transition 1 (SP+TP):
        //    - During RS: GPU computes Own-Half FlashAttention Pass 1 + prj_w(Own) + 6 MoE trunk unpacks + Heads 0..2 W3A8->INT8 pre-unpack!
        //    - On RS done (t=0 of Tr1 AG, 180 ms earlier!): ring[0..2] are already free -> immediately enqueue Heads 3..5 NVMe DMA!
        //    - During AG: GPU computes mHC.post(Own) + MoE_Pre(Own) + Heads 0..2(Own) reusing bank[0..2] (0 unpacks!),
        //                 then wakes at RX milestone to overlap Peer Chunk 0 Decode + mHC.post + MoE_Pre/Dense_GU!
        bool early_io_active = false;
        std::uint32_t early_io_end = h3_early_enqueued ? 4u : entry_cap;
        std::uint64_t head_io_seq[16]{};
        if (h3_early_enqueued) {
            head_io_seq[3] = h3_early_seq;
        } else {
            for (std::uint32_t eh = 3u; eh < entry_cap && eh < 5u; ++eh) {
                if (cur_entry_seq[eh] != 0u) {
                    head_io_seq[eh]   = cur_entry_seq[eh];
                    cur_entry_seq[eh] = 0u;
                }
            }
        }

        auto wait_entry_head_timed = [&](std::uint32_t eh) -> bool {
            if (eh >= 3u || cur_entry_seq[eh] == 0u) return true;
            const bool gpu_busy_t0 = vk_ctx_.is_gpu_busy();
            const auto t_nv0 = std::chrono::steady_clock::now();
            const bool nv_ok = moe_prefetcher_.wait_seq(cur_entry_seq[eh]);
            const auto t_nv1 = std::chrono::steady_clock::now();
            if (!vk_ctx_.is_gpu_busy()) {
                const auto dt_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_nv1 - t_nv0).count());
                prof.nvme_wait_us += dt_us;
                if (!gpu_busy_t0) {
                    prof.nvme_both_idle_us += dt_us;
                }
            }
            cur_entry_seq[eh] = 0u;
            return nv_ok;
        };

        auto during_tr1_rs_own = [&]() -> bool {
            // v12 A-4 / v14 A-3: Unpack Heads 0..1 FIRST at t=0 of Tr1 RS, immediately launching Heads 3..4 NVMe DMA ~50 ms
            // earlier while Head 2 finishes behind Own FlashAttention + prj_w(Own)!
            const bool early_h01_upk = is_moe && use_4bank_moe && (n_tr1_ov >= 2u);
            const std::uint32_t h01_enq_end = std::min<std::uint32_t>(H, nr + 2u);
            if (early_h01_upk) {
                if (!wait_entry_head_timed(0u) || !wait_entry_head_timed(1u)) return false;
                const Magi2MoeBundleHeader & mhdr_pre0 = moe_readers_[layer_idx].header();
                const V5MoeHeadPlan empty_hp0{};
                for (std::uint32_t h = 0u; h < 2u; ++h) {
                    if (!record_v5_moe_head_slice(layer_idx, h, 0u, 0u, empty_hp0, h,
                                                  split_span, slot_out_span, cb_span, mhdr_pre0,
                                                  /*barrier_before=*/false, /*unpack_all_identity=*/true,
                                                  /*reuse_unpacked=*/false, /*upk_bank=*/h)) {
                        return false;
                    }
                }
                if (!vk_ctx_.submit_async() || !vk_ctx_.begin_batch()) return false;
            }
            bool bar = false;
            if (can_split_attn) {
                if (cur_own_partial) {
                    if (!record_pass1_ex(layer_idx, num_modality, run_spark, r_own, T_own,
                                         3u, 0u, keep_vblks, /*scan_hi=*/cur_pb_hi, cur_sb, false)) {
                        return false;
                    }
                } else {
                    if (!record_pass1_ex(layer_idx, num_modality, run_spark, r_own, T_own,
                                         1u, 0u, keep_vblks, false, 0u, false)) {
                        return false;
                    }
                }
                bar = true;
            }
            if (!record_prj_slice_inplace(r_own, T_own, /*w_ready=*/true, bar)) {
                return false;
            }
            if (is_moe) {
                const std::string mpfx = lpfx + "mlp.";
                const TensorView * split_w_pre = find_tensor(mpfx + "split_linear.weight");
                const TensorView * s_gu_pre    = find_tensor(mpfx + "shared_gate_up_proj.weight");
                const TensorView * m_gu_pre    = find_tensor(mpfx + "modality_gate_up_proj.weight");
                const TensorView * s_dn_pre    = find_tensor(mpfx + "shared_down_proj.weight");
                const TensorView * m_dn_pre    = find_tensor(mpfx + "modality_down_proj.weight");
                const TensorView * merge_w_pre = find_tensor(mpfx + "merge_linear.weight");
                if (!split_w_pre || !s_gu_pre || !m_gu_pre || !s_dn_pre || !m_dn_pre || !merge_w_pre) return false;
                const std::uint32_t mid_l   = hdr_.split_merge_size;
                const std::uint32_t f_shr_l = hdr_.shared_expert_interm;
                const std::uint32_t f_mod_l = hdr_.modality_expert_interm;
                if (!cur_moe_trk_pre) {
                    if (!record_v3_unpack_trunk(*split_w_pre, mid_l,        C,       1u,                   kTrkMoeSplit, false) ||
                        !record_v3_unpack_trunk(*s_gu_pre,    2u * f_shr_l, C,       1u,                   kTrkMoeSGu,   false) ||
                        !record_v3_unpack_trunk(*m_gu_pre,    2u * f_mod_l, C,       MAGI2_NUM_MODALITIES, kTrkMoeMGu,   false) ||
                        !record_v3_unpack_trunk(*s_dn_pre,    C,            f_shr_l, 1u,                   kTrkMoeSDn,   false) ||
                        !record_v3_unpack_trunk(*m_dn_pre,    C,            f_mod_l, MAGI2_NUM_MODALITIES, kTrkMoeMDn,   false) ||
                        !record_v3_unpack_trunk(*merge_w_pre, C,            mid_l,   1u,                   kTrkMoeMerge, false)) {
                        return false;
                    }
                }
                if (use_4bank_moe) {
                    if (!vk_ctx_.submit_async()) return false;
                    if (early_h01_upk) {
                        if (!vk_ctx_.wait_current_slot()) {
                            (void)vk_ctx_.wait_submitted();
                            return false;
                        }
                        const std::uint32_t eh0 = h3_early_enqueued ? 4u : entry_cap;
                        for (std::uint32_t eh = eh0; eh < h01_enq_end; ++eh) {
                            if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(layer_idx, eh, nullptr, true), &head_io_seq[eh])) {
                                (void)vk_ctx_.wait_submitted();
                                return false;
                            }
                        }
                    }
                    const std::uint32_t h_rem_start = early_h01_upk ? 2u : 0u;
                    for (std::uint32_t h = h_rem_start; h < n_tr1_ov; ++h) {
                        if (!wait_entry_head_timed(h)) {
                            (void)vk_ctx_.wait_submitted();
                            return false;
                        }
                    }
                    if (h_rem_start < n_tr1_ov) {
                        if (!vk_ctx_.begin_batch()) {
                            (void)vk_ctx_.wait_submitted();
                            return false;
                        }
                        const Magi2MoeBundleHeader & mhdr_pre = moe_readers_[layer_idx].header();
                        const V5MoeHeadPlan empty_hp{};
                        for (std::uint32_t h = h_rem_start; h < n_tr1_ov; ++h) {
                            if (!record_v5_moe_head_slice(layer_idx, h, 0u, 0u, empty_hp, h,
                                                          split_span, slot_out_span, cb_span, mhdr_pre,
                                                          /*barrier_before=*/(h == 2u), /*unpack_all_identity=*/true,
                                                          /*reuse_unpacked=*/false, /*upk_bank=*/h)) {
                                (void)vk_ctx_.wait_submitted();
                                return false;
                            }
                        }
                        if (!vk_ctx_.submit_and_wait()) return false;
                    } else if (!vk_ctx_.wait_submitted()) {
                        return false;
                    }
                    const std::uint32_t eh0_rem     = h3_early_enqueued ? 4u : entry_cap;
                    const std::uint32_t h_early_lim = std::min<std::uint32_t>(H, nr + n_tr1_ov);
                    for (std::uint32_t eh = early_h01_upk ? h01_enq_end : eh0_rem; eh < h_early_lim; ++eh) {
                        if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(layer_idx, eh, nullptr, true), &head_io_seq[eh])) {
                            return false;
                        }
                    }
                    early_io_end = h_early_lim;
                }
            }
            return true;
        };

        std::uint32_t tr1_peer_heads_done_rows = 0u;
        bool own_mid_tr2_prebucketed = false;
        bool tr1_ok = false;
        if (is_moe) {
            const std::uint32_t n_mid_pre = mid_end - n_tr1_ov;
            if (moe_plans_own_.size()     < n_tr1_ov)  moe_plans_own_.resize(n_tr1_ov);
            if (moe_plans_peer_.size()    < n_tr1_ov)  moe_plans_peer_.resize(n_tr1_ov);
            if (moe_plans_mid_own_.size() < n_mid_pre) moe_plans_mid_own_.resize(n_mid_pre);
            if (moe_plans_tr2_own_.size() < n_tr2_ov)  moe_plans_tr2_own_.resize(n_tr2_ov);
            const Magi2MoeBundleHeader & mhdr = moe_readers_[layer_idx].header();
            const std::uint32_t h_early_lim = std::min<std::uint32_t>(H, nr + n_tr1_ov);
            tr1_ok = run_v5_tp2_sp_transition(
                ws_branch_out_, T, T_0, C, num_modality, vid_toks, use_q4_wire, false,
                tr1_rs_staged, tr1_rs_pre_gpu_us, prof,
                []() -> bool { return true; },
                during_tr1_rs_own,
                [&]() -> bool { return use_4bank_moe ? true : moe_prefetcher_.wait(); },
                [&]() -> bool {
                    if (!record_v4_moe_pre_stage1_slice(layer_idx, num_modality, T, r_own, T_own, false, true) ||
                        !record_v4_moe_pre_stage2_slice(layer_idx, T, r_own, T_own, ctx, true, true) ||
                        !vk_ctx_.submit_and_wait()) {
                        return false;
                    }
                    global_cpu_parallel_team().parallel_for(n_tr1_ov, [&](std::uint32_t wid, std::uint32_t h0, std::uint32_t h1) noexcept {
                        for (std::uint32_t h = h0; h < h1; ++h) {
                            bucket_v5_head_slice(h, r_own, T_own, true, wid, moe_plans_own_[h], /*identity_slots=*/true);
                            copy_v5_moe_meta(moe_plans_own_[h], h);
                        }
                    });
                    if (use_4bank_moe) {
                        if (!vk_ctx_.begin_batch()) return false;
                        for (std::uint32_t h = 0u; h < n_tr1_ov; ++h) {
                            if (!record_v5_moe_head_slice(layer_idx, h, r_own, T_own, moe_plans_own_[h], h,
                                                          split_span, slot_out_span, cb_span, mhdr,
                                                          h > 0u, /*unpack_all_identity=*/false,
                                                          /*reuse_unpacked=*/true, /*upk_bank=*/h)) {
                                return false;
                            }
                        }
                        // v12 A-5: Submit Heads 0..2 (Own) asynchronously and immediately pre-bucket ALL remaining Own
                        // heads (Heads 3..7) on 8 CPU cores out of HOST_CACHED memory while the GPU runs Heads 0..2!
                        if (!vk_ctx_.submit_async()) return false;
                        const std::uint32_t n_own_pre = n_mid_pre + n_tr2_ov;
                        if (n_own_pre > 0u) {
                            global_cpu_parallel_team().parallel_for(n_own_pre, [&](std::uint32_t wid, std::uint32_t j0, std::uint32_t j1) noexcept {
                                for (std::uint32_t j = j0; j < j1; ++j) {
                                    if (j < n_mid_pre) {
                                        bucket_v5_head_slice(n_tr1_ov + j, r_own, T_own, true, wid, moe_plans_mid_own_[j], false);
                                    } else {
                                        const std::uint32_t k = j - n_mid_pre;
                                        bucket_v5_head_slice(mid_end + k, r_own, T_own, true, wid, moe_plans_tr2_own_[k], false);
                                    }
                                }
                            });
                            own_mid_tr2_prebucketed = true;
                        }
                        return vk_ctx_.wait_submitted();
                    }

                    if (!vk_ctx_.begin_batch()) return false;
                    for (std::uint32_t h = 0u; h < n_tr1_ov; ++h) {
                        if (!record_v5_moe_head_slice(layer_idx, h, r_own, T_own, moe_plans_own_[h], h,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      h > 0u, /*unpack_all_identity=*/true, /*reuse_unpacked=*/false,
                                                      /*upk_bank=*/h)) {
                            return false;
                        }
                    }
                    if (!vk_ctx_.submit_and_wait()) return false;

                    if (h_early_lim > 3u) {
                        AsyncMoePrefetcher::SpanReq ereqs[3]{};
                        std::uint32_t n_ereq = 0u;
                        for (std::uint32_t eh = 3u; eh < h_early_lim; ++eh) {
                            ereqs[n_ereq++] = make_v5_moe_prefetch_req(layer_idx, eh, nullptr, true);
                        }
                        if (!moe_prefetcher_.begin_batch(ereqs, n_ereq)) return false;
                        early_io_active = true;
                        early_io_end    = h_early_lim;
                    }
                    return true;
                },
                [&](std::uint32_t r_sl, std::uint32_t T_sl, std::uint32_t ag_stage) -> bool {
                    if (!record_v4_moe_pre_stage1_slice(layer_idx, num_modality, T, r_sl, T_sl, false, true) ||
                        !record_v4_moe_pre_stage2_slice(layer_idx, T, r_sl, T_sl, ctx, true, true)) {
                        return false;
                    }
                    // v11-B: Fill Tr1 AG's 50% RX milestone wait_async bubble by immediately running Heads 0..2 (Peer Chunk 0)
                    // reusing bank[0..2] while the remaining 50% crosses 1GbE LAN (skipping 75% avoids extra tail-tile overhead)!
                    if (ag_stage == 0u && use_4bank_moe && T_sl > 0u && T_sl < T_peer) {
                        if (!vk_ctx_.submit_and_wait()) return false;
                        global_cpu_parallel_team().parallel_for(n_tr1_ov, [&](std::uint32_t wid, std::uint32_t h0, std::uint32_t h1) noexcept {
                            for (std::uint32_t h = h0; h < h1; ++h) {
                                bucket_v5_head_slice(h, r_sl, T_sl, true, wid, moe_plans_peer_[h], /*identity_slots=*/true);
                                copy_v5_moe_meta(moe_plans_peer_[h], h);
                            }
                        });
                        if (!vk_ctx_.begin_batch()) return false;
                        for (std::uint32_t h = 0u; h < n_tr1_ov; ++h) {
                            if (!record_v5_moe_head_slice(layer_idx, h, r_sl, T_sl, moe_plans_peer_[h], h,
                                                          split_span, slot_out_span, cb_span, mhdr,
                                                          h > 0u, /*unpack_all_identity=*/false,
                                                          /*reuse_unpacked=*/true, /*upk_bank=*/h)) {
                                return false;
                            }
                        }
                        tr1_peer_heads_done_rows = T_sl;
                    }
                    return true;
                });
        } else {
            tr1_ok = run_v5_tp2_sp_transition(
                ws_branch_out_, T, T_0, C, num_modality, vid_toks, use_q4_wire, false,
                tr1_rs_staged, tr1_rs_pre_gpu_us, prof,
                []() -> bool { return true; },
                during_tr1_rs_own,
                []() -> bool { return true; },
                [&]() -> bool { return record_v4_dense_mlp_gu_slice(layer_idx, num_modality, r_own, T_own, false, false); },
                [&](std::uint32_t r_sl, std::uint32_t T_sl, std::uint32_t /*ag_stage*/) -> bool {
                    return record_v4_dense_mlp_gu_slice(layer_idx, num_modality, r_sl, T_sl, false, true);
                });
        }
        if (!tr1_ok) {
            abort_prefetch();
            if (last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v5_tr1_L%u:%s", layer_idx, vk_ctx_.last_error());
            }
            return false;
        }

        const bool next_spark = has_next && layer_uses_spark(layer_idx + 1u, ctx);
        const bool do_v10_split_kv = has_next && can_split_attn && !next_spark;
        const TensorView * next_qkv_w = has_next
            ? find_tensor("block.layers." + std::to_string(layer_idx + 1u) + ".attention.linear_qkv.weight")
            : nullptr;
        const TensorView * next_prj_w = has_next
            ? find_tensor("block.layers." + std::to_string(layer_idx + 1u) + ".attention.linear_proj.weight")
            : nullptr;
        if (has_next && (!next_qkv_w || !next_prj_w)) {
            abort_prefetch();
            return false;
        }

        bool next_qkv_ready        = false;
        bool next_prj_preunpacked  = false;
        bool next_moe_trk_ready    = false;
        bool next_own_kv_partial   = false;
        bool next_peer0_kv_partial = false;
        bool next_phase_b_scan_hi  = rank0;
        std::uint32_t next_kv_sb   = 0u;
        std::uint32_t next_p0_rows = 0u;

        // v15 Phase 2 (#5): Pre-unpack Layer l+1's QKV, Attention Proj, AND all 6 MoE trunk tensors inside Tr2 RS's
        // 70.8 ms/layer idle LAN wait bubble so Tr2 AG and Tr1 RS run zero redundant trunk unpacks!
        auto record_preunpack_next_qkv = [&](bool bar_qkv) -> bool {
            if (!has_next || !next_qkv_w || !next_prj_w) return true;
            if (!record_v3_unpack_trunk(*next_qkv_w, QKVsz, C, next_num_modality, kTrkAttnQkv, bar_qkv) ||
                !record_v3_unpack_trunk(*next_prj_w, C,   Qsz, next_num_modality, kTrkAttnPrj, false)) {
                return false;
            }
            next_qkv_ready       = true;
            next_prj_preunpacked = true;
            if (n_moe_banks_ >= 3u) {
                const std::string nlpfx = "block.layers." + std::to_string(layer_idx + 1u) + ".mlp.";
                const TensorView * n_sp  = find_tensor(nlpfx + "split_linear.weight");
                const TensorView * n_sgu = n_sp ? find_tensor(nlpfx + "shared_gate_up_proj.weight")   : nullptr;
                const TensorView * n_mgu = n_sp ? find_tensor(nlpfx + "modality_gate_up_proj.weight") : nullptr;
                const TensorView * n_sdn = n_sp ? find_tensor(nlpfx + "shared_down_proj.weight")      : nullptr;
                const TensorView * n_mdn = n_sp ? find_tensor(nlpfx + "modality_down_proj.weight")    : nullptr;
                const TensorView * n_mrg = n_sp ? find_tensor(nlpfx + "merge_linear.weight")          : nullptr;
                if (n_sp && n_sgu && n_mgu && n_sdn && n_mdn && n_mrg) {
                    const std::uint32_t mid_n   = hdr_.split_merge_size;
                    const std::uint32_t f_shr_n = hdr_.shared_expert_interm;
                    const std::uint32_t f_mod_n = hdr_.modality_expert_interm;
                    if (!record_v3_unpack_trunk(*n_sp,  mid_n,        C,       1u,                   kTrkMoeSplit, false) ||
                        !record_v3_unpack_trunk(*n_sgu, 2u * f_shr_n, C,       1u,                   kTrkMoeSGu,   false) ||
                        !record_v3_unpack_trunk(*n_mgu, 2u * f_mod_n, C,       MAGI2_NUM_MODALITIES, kTrkMoeMGu,   false) ||
                        !record_v3_unpack_trunk(*n_sdn, C,            f_shr_n, 1u,                   kTrkMoeSDn,   false) ||
                        !record_v3_unpack_trunk(*n_mdn, C,            f_mod_n, MAGI2_NUM_MODALITIES, kTrkMoeMDn,   false) ||
                        !record_v3_unpack_trunk(*n_mrg, C,            mid_n,   1u,                   kTrkMoeMerge, false)) {
                        return false;
                    }
                    next_moe_trk_ready = true;
                }
            }
            return true;
        };

        auto during_tr2_ag_own = [&]() -> bool {
            if (!has_next) return true;
            if (!record_v4_attn_qkv_slice(layer_idx + 1u, next_num_modality, T, r_own, T_own, false, next_qkv_ready) ||
                !record_v4_attn_pass0_slice(layer_idx + 1u, next_num_modality, ctx, r_own, T_own, true)) {
                return false;
            }
            next_qkv_ready = true;
            if (!next_prj_preunpacked) {
                if (!record_v3_unpack_trunk(*next_prj_w, C, Qsz, next_num_modality, kTrkAttnPrj, false)) {
                    return false;
                }
                next_prj_preunpacked = true;
            }
            // v11-C: Symmetric 50% Split-KV Phase A immediately inside during_tr2_ag_own on BOTH TP0 AND TP1!
            // - TP0 (rank0) scans Own forward KV [0 .. T_0) (scan_hi = false, Phase B scan_hi = true)
            // - TP1 (!rank0) scans Own resident KV [T_0 .. valid) (scan_hi = true, Phase B scan_hi = false), filling TP1's 219 ms bubble!
            if (do_v10_split_kv && split_blk > 0u) {
                if (!record_pass1_ex(layer_idx + 1u, next_num_modality, false, r_own, T_own,
                                     2u, 0u, 0u, /*scan_hi=*/!rank0, split_blk, true)) {
                    return false;
                }
                next_own_kv_partial  = true;
                next_phase_b_scan_hi = rank0;
                next_kv_sb           = split_blk;
            }
            return true;
        };

        auto on_tr2_ag_peer_slice = [&](std::uint32_t r_sl, std::uint32_t T_sl, std::uint32_t ag_stage) -> bool {
            if (!has_next || T_sl == 0u) return true;
            if (!record_v4_attn_qkv_slice(layer_idx + 1u, next_num_modality, T, r_sl, T_sl, false, next_qkv_ready) ||
                !record_v4_attn_pass0_slice(layer_idx + 1u, next_num_modality, ctx, r_sl, T_sl, true)) {
                return false;
            }
            if ((ag_stage == 0u || (ag_stage == 1u && active_fast_gemm_)) && do_v10_split_kv && split_blk > 0u) {
                // v18 ①+②: Both TP0 and TP1 precompute 50% Own-Half Split-KV Phase A across 25% -> 50% -> 75% RX milestones
                // (Peer[0..75%) in balanced, saving 25%x50% KV scan on Layer l+1 Tr1 RS; Peer[0..50%) in exact for bit-identity)!
                if (!record_pass1_ex(layer_idx + 1u, next_num_modality, false, r_sl, T_sl,
                                     2u, 0u, 0u, /*scan_hi=*/!rank0, split_blk, true)) {
                    return false;
                }
                next_peer0_kv_partial = true;
                next_phase_b_scan_hi  = rank0;
                next_kv_sb            = split_blk;
                next_p0_rows         += T_sl;
            }
            return true;
        };

        auto commit_carry_for_next = [&]() noexcept {
            carry.attn_precomputed    = has_next;
            carry.qkv_preunpacked     = has_next && next_qkv_ready;
            carry.prj_preunpacked     = has_next && next_prj_preunpacked;
            carry.moe_trk_preunpacked = has_next && next_moe_trk_ready;
            carry.own_kv_partial      = has_next && next_own_kv_partial;
            carry.peer0_kv_partial = has_next && next_peer0_kv_partial;
            carry.phase_b_scan_hi  = has_next ? next_phase_b_scan_hi : true;
            carry.kv_split_blk     = has_next ? next_kv_sb   : 0u;
            carry.peer0_rows       = has_next ? next_p0_rows : 0u;
        };

        const V10PeerWireSplit & sp_tr2  = sp_tr1;
        const V12PeerWireSplit4  sp4_tr2 = compute_v12_peer_wire_split4(sp_tr2, r_peer, C, /*slim_first_chunk=*/true);

        // 3a. Dense Layer Exit + Transition 2 (v12 A-2 4-Chunk Streaming Pre-Send Tr2 RS + next_qkv_w unpack!)
        if (!is_moe) {
            const TensorView * dn_w = find_tensor(lpfx + "mlp.down_proj.weight");
            if (!dn_w || !vk_ctx_.begin_batch()) return false;
            const std::uint32_t F = hdr_.intermediate_size;
            const std::size_t f_rb = static_cast<std::size_t>(F) * 2u;
            const bool dn_rot = (dn_w->meta.dtype == MAGI2_DTYPE_W3A8 || dn_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
            bool tr2_rs_staged = false;
            std::uint64_t tr2_rs_pre_gpu_us = 0u;
            if (sp4_tr2.enabled) {
                std::uint32_t c_list[4]{};
                std::uint32_t n_c = 0u;
                for (std::uint32_t ci = 0u; ci < 4u; ++ci) {
                    if (sp4_tr2.T_c[ci] > 0u) c_list[n_c++] = ci;
                }
                auto submit_dense_tr2_chunk = [&](std::uint32_t idx) -> bool {
                    const std::uint32_t ci = c_list[idx];
                    const BufferSpan gu_ci = sub_span_rows(ws_dense_gu_,   sp4_tr2.r_off[ci], sp4_tr2.T_c[ci], f_rb);
                    const BufferSpan bo_ci = sub_span_rows(ws_branch_out_, sp4_tr2.r_off[ci], sp4_tr2.T_c[ci], static_cast<std::size_t>(C) * 2u);
                    const bool reuse_dn = (idx > 0u) && dn_rot;
                    return (idx == 0u || vk_ctx_.begin_batch()) &&
                           (!dn_rot || record_v3_convrot256(gu_ci, gu_ci, sp4_tr2.T_c[ci] * F, false, false)) &&
                           record_v3_linear_slice(*dn_w, nullptr, C, F, sp4_tr2.r_off[ci], sp4_tr2.T_c[ci], num_modality,
                                                  gu_ci, bo_ci, 0u, true, true, true, dn_rot, dn_rot, 0u, reuse_dn) &&
                           record_v10_wire_encode_slice(br_peer_full, sp4_tr2.blk_c[ci], sp4_tr2.br_u32_off[ci],
                                                        sp4_tr2.wire_u32_off[ci], sp4_tr2.q4_c[ci], q_flag_tr1, true) &&
                           vk_ctx_.submit_async();
                };
                auto t_d1_0 = std::chrono::steady_clock::now();
                if (n_c > 0u && !submit_dense_tr2_chunk(0u)) {
                    (void)vk_ctx_.wait_submitted();
                    return false;
                }
                for (std::uint32_t idx = 0u; idx < n_c; ++idx) {
                    const std::uint32_t ci = c_list[idx];
                    const bool has_more = (idx + 1u < n_c);
                    if (has_more && !submit_dense_tr2_chunk(idx + 1u)) {
                        (void)vk_ctx_.wait_submitted();
                        if (tr2_rs_staged) tp_comm_.abort_staged(tp_comm_.user);
                        return false;
                    }
                    const bool fence_ok = has_more ? vk_ctx_.wait_current_slot() : vk_ctx_.wait_submitted();
                    if (!fence_ok) {
                        (void)vk_ctx_.wait_submitted();
                        if (tr2_rs_staged) tp_comm_.abort_staged(tp_comm_.user);
                        return false;
                    }
                    if (!tr2_rs_staged) {
                        errno = 0;
                        if (!tp_comm_.begin_async_staged(tp_comm_.user, ws_wire_tx_.ptr, sp4_tr2.cum_bytes[ci], sp_tr2.pkt_peer,
                                                         ws_wire_rx_.ptr, sp_tr2.pkt_own, sp_tr2.pkt_own)) {
                            (void)vk_ctx_.wait_submitted();
                            std::snprintf(last_err_, sizeof(last_err_), "v12_dense_tr2_stage_failed(errno=%d)", errno);
                            return false;
                        }
                        tr2_rs_staged = true;
                        t_d1_0 = std::chrono::steady_clock::now();
                    } else {
                        tp_comm_.commit_tx(tp_comm_.user, sp4_tr2.cum_bytes[ci]);
                    }
                }
                if (tr2_rs_staged) {
                    tp_comm_.commit_tx(tp_comm_.user, sp_tr2.pkt_peer);
                    const auto t_d1_1 = std::chrono::steady_clock::now();
                    tr2_rs_pre_gpu_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_d1_1 - t_d1_0).count());
                }
            } else {
                const BufferSpan gu_peer = sub_span_rows(ws_dense_gu_, r_peer, T_peer, f_rb);
                if ((dn_rot && !record_v3_convrot256(gu_peer, gu_peer, T_peer * F, false, false)) ||
                    !record_v3_linear_slice(*dn_w, nullptr, C, F, r_peer, T_peer, num_modality,
                                            gu_peer,
                                            sub_span_rows(ws_branch_out_, r_peer, T_peer, static_cast<std::size_t>(C) * 2u),
                                            0u, true, true, true, dn_rot, dn_rot, 0u, false)) {
                    return false;
                }
            }
            const bool tr2_ok = run_v5_tp2_sp_transition(
                ws_branch_out_, T, T_0, C, num_modality, vid_toks, use_q4_wire, true,
                tr2_rs_staged, tr2_rs_pre_gpu_us, prof,
                []() -> bool { return true; },
                [&]() -> bool {
                    const BufferSpan gu_own = sub_span_rows(ws_dense_gu_, r_own, T_own, f_rb);
                    if ((dn_rot && !record_v3_convrot256(gu_own, gu_own, T_own * F, false, false)) ||
                        !record_v3_linear_slice(*dn_w, nullptr, C, F, r_own, T_own, num_modality,
                                                gu_own,
                                                sub_span_rows(ws_branch_out_, r_own, T_own, static_cast<std::size_t>(C) * 2u),
                                                0u, true, true, true, dn_rot, dn_rot, 0u, dn_rot)) {
                        return false;
                    }
                    return record_preunpack_next_qkv(true);
                },
                [&]() -> bool { return has_next ? prefetch_layer_entry_heads(layer_idx + 1u) : true; },
                during_tr2_ag_own,
                on_tr2_ag_peer_slice,
                /*async_post_ag=*/has_next);
            if (!tr2_ok) {
                abort_prefetch();
                if (last_err_[0] == '\0') {
                    std::snprintf(last_err_, sizeof(last_err_), "v5_dense_tr2_L%u:%s", layer_idx, vk_ctx_.last_error());
                }
                return false;
            }
            commit_carry_for_next();
            return true;
        }

        // 3b. v10 Routed MoE Remaining Work (4-Bank Own U Peer Union Single-Unpack Reuse + Early Layer l+1 NVMe Prefetch):
        const TensorView * merge_w = find_tensor(lpfx + "mlp.merge_linear.weight");
        if (!merge_w) {
            abort_prefetch();
            return false;
        }
        const Magi2MoeBundleHeader & mhdr = moe_readers_[layer_idx].header();
        const std::uint32_t n_mid = mid_end - n_tr1_ov;
        const bool use_stripes_cur = moe_stripe_store_.has_layer(layer_idx);
        const bool all_tr2_union_reused = (n_tr2_ov > 0u && (use_4bank_moe || n_tr2_ov <= n_moe_banks_));

        const std::uint32_t r_tr1_p_rem = r_peer + tr1_peer_heads_done_rows;
        const std::uint32_t T_tr1_p_rem = T_peer - tr1_peer_heads_done_rows;
        const bool          reupk_k2_early = (n_tr2_ov == 4u && n_moe_banks_ == 3u);
        const bool          defer_h3_own_to_tr2 = (use_4bank_moe && nr >= 4u && n_tr1_ov == 3u &&
                                                   mid_end == 4u && n_tr2_ov == 4u && n_moe_banks_ == 3u);
        const bool          split_tr2_moe  = (use_4bank_moe && sp4_tr2.enabled && n_tr2_ov == 4u && sp4_tr2.T_c[0] < T_peer);
        const bool          split3_tr2_moe = split_tr2_moe && (sp4_tr2.T_c[1] > 0u) && ((sp4_tr2.T_c[2] + sp4_tr2.T_c[3]) > 0u);
        const std::uint32_t T_tr2_h7_c0    = split_tr2_moe  ? sp4_tr2.T_c[0] : T_peer;
        const std::uint32_t T_tr2_h7_c1    = split3_tr2_moe ? sp4_tr2.T_c[1] : (split_tr2_moe ? (T_peer - sp4_tr2.T_c[0]) : 0u);
        const std::uint32_t T_tr2_h7_c2    = split3_tr2_moe ? (sp4_tr2.T_c[2] + sp4_tr2.T_c[3]) : 0u;

        if (moe_plans_peer_.size()      < n_tr1_ov) moe_plans_peer_.resize(n_tr1_ov);
        if (moe_plans_full_.size()      < H)        moe_plans_full_.resize(H);
        if (moe_plans_mid_own_.size()   < n_mid)    moe_plans_mid_own_.resize(n_mid);
        if (moe_plans_mid_peer_.size()  < n_mid)    moe_plans_mid_peer_.resize(n_mid);
        if (moe_plans_tr2_peer_.size()  < n_tr2_ov) moe_plans_tr2_peer_.resize(n_tr2_ov);
        if (moe_plans_tr2_peer1_.size() < n_tr2_ov) moe_plans_tr2_peer1_.resize(n_tr2_ov);
        if (moe_plans_tr2_peer2_.size() < n_tr2_ov) moe_plans_tr2_peer2_.resize(n_tr2_ov);
        if (moe_plans_tr2_own_.size()   < n_tr2_ov) moe_plans_tr2_own_.resize(n_tr2_ov);

        const std::uint32_t mid_jobs     = use_4bank_moe ? (own_mid_tr2_prebucketed ? n_mid : (2u * n_mid)) : n_mid;
        const std::uint32_t tr2_own_jobs = (use_4bank_moe && own_mid_tr2_prebucketed) ? 0u : n_tr2_ov;
        const std::uint32_t tr2_p1_jobs  = split3_tr2_moe ? 2u : (split_tr2_moe ? 1u : 0u);
        const std::uint32_t n_bjobs      = n_tr1_ov + mid_jobs + n_tr2_ov + tr2_own_jobs + tr2_p1_jobs;
        global_cpu_parallel_team().parallel_for(n_bjobs, [&](std::uint32_t wid, std::uint32_t j0, std::uint32_t j1) noexcept {
            for (std::uint32_t j = j0; j < j1; ++j) {
                if (j < n_tr1_ov) {
                    bucket_v5_head_slice(j, r_tr1_p_rem, T_tr1_p_rem, true, wid, moe_plans_peer_[j], /*identity_slots=*/true);
                } else if (j < n_tr1_ov + mid_jobs) {
                    const std::uint32_t mj = j - n_tr1_ov;
                    if (use_4bank_moe) {
                        if (own_mid_tr2_prebucketed) {
                            bucket_v5_head_slice(n_tr1_ov + mj, r_peer, T_peer, true, wid, moe_plans_mid_peer_[mj], false);
                        } else {
                            const std::uint32_t m_idx = mj >> 1u;
                            const std::uint32_t h_mid = n_tr1_ov + m_idx;
                            if ((mj & 1u) == 0u) {
                                bucket_v5_head_slice(h_mid, r_own, T_own, true, wid, moe_plans_mid_own_[m_idx], false);
                            } else {
                                bucket_v5_head_slice(h_mid, r_peer, T_peer, true, wid, moe_plans_mid_peer_[m_idx], false);
                            }
                        }
                    } else {
                        const std::uint32_t h_mid = n_tr1_ov + mj;
                        const bool full_sp = (h_mid < early_io_end) || use_stripes_cur || (find_moe_cache_slot(layer_idx, h_mid) >= 0);
                        bucket_v5_head_slice(h_mid, 0u, T, full_sp, wid, moe_plans_full_[h_mid], false);
                    }
                } else if (j < n_tr1_ov + mid_jobs + n_tr2_ov) {
                    const std::uint32_t k = j - (n_tr1_ov + mid_jobs);
                    const bool id_s = !all_tr2_union_reused && (k + 2u >= n_tr2_ov);
                    const bool full_p_k = !split_tr2_moe || (k + 1u < n_tr2_ov);
                    bucket_v5_head_slice(mid_end + k, r_peer, full_p_k ? T_peer : T_tr2_h7_c0, true, wid, moe_plans_tr2_peer_[k], id_s);
                } else if (j < n_tr1_ov + mid_jobs + n_tr2_ov + tr2_own_jobs) {
                    const std::uint32_t k = j - (n_tr1_ov + mid_jobs + n_tr2_ov);
                    const bool id_s = !all_tr2_union_reused && (k + 2u >= n_tr2_ov);
                    bucket_v5_head_slice(mid_end + k, r_own, T_own, true, wid, moe_plans_tr2_own_[k], id_s);
                } else {
                    const std::uint32_t p_sub    = j - (n_tr1_ov + mid_jobs + n_tr2_ov + tr2_own_jobs);
                    const std::uint32_t k_last_j = n_tr2_ov - 1u;
                    if (p_sub == 0u) {
                        bucket_v5_head_slice(mid_end + k_last_j, r_peer + T_tr2_h7_c0, T_tr2_h7_c1, true, wid, moe_plans_tr2_peer1_[k_last_j], false);
                    } else {
                        bucket_v5_head_slice(mid_end + k_last_j, r_peer + T_tr2_h7_c0 + T_tr2_h7_c1, T_tr2_h7_c2, true, wid, moe_plans_tr2_peer2_[k_last_j], false);
                    }
                }
            }
        });
        if (use_4bank_moe) {
            global_cpu_parallel_team().parallel_for(n_mid + n_tr2_ov, [&](std::uint32_t /*wid*/, std::uint32_t u0, std::uint32_t u1) noexcept {
                for (std::uint32_t u = u0; u < u1; ++u) {
                    if (u < n_mid) {
                        build_v10_union_moe_plans(moe_plans_mid_own_[u], moe_plans_mid_peer_[u]);
                    } else {
                        const std::uint32_t k = u - n_mid;
                        if (n_moe_banks_ >= 4u || (k != 2u && !(defer_h3_own_to_tr2 && k == 1u))) {
                            if (split_tr2_moe && (k + 1u == n_tr2_ov)) {
                                build_v14_union4_moe_plans(
                                    moe_plans_tr2_peer_[k],
                                    moe_plans_tr2_peer1_[k],
                                    split3_tr2_moe ? &moe_plans_tr2_peer2_[k] : nullptr,
                                    moe_plans_tr2_own_[k]);
                            } else {
                                build_v10_union_moe_plans(moe_plans_tr2_peer_[k], moe_plans_tr2_own_[k]);
                            }
                        }
                    }
                }
            });
        } else if (all_tr2_union_reused) {
            for (std::uint32_t k = 0u; k < n_tr2_ov; ++k) {
                build_v10_union_moe_plans(moe_plans_tr2_peer_[k], moe_plans_tr2_own_[k]);
            }
        }

        auto wait_nvme_timed = [&]() -> bool {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = moe_prefetcher_.wait();
            const auto t1 = std::chrono::steady_clock::now();
            prof.nvme_wait_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
            return ok;
        };
        std::uint32_t io_inflight_h = UINT32_MAX;
        auto ensure_head_io = [&](std::uint32_t h_need) -> bool {
            if (early_io_active && h_need >= 3u && h_need < early_io_end) {
                if (!wait_nvme_timed()) return false;
                early_io_active = false;
            }
            if (io_inflight_h == h_need) {
                if (!wait_nvme_timed()) return false;
                io_inflight_h = UINT32_MAX;
            }
            return true;
        };
        auto start_head_io = [&](std::uint32_t next_h) -> bool {
            if (next_h >= H) return true;
            if (early_io_active) {
                if (!wait_nvme_timed()) return false;
                early_io_active = false;
            }
            if (io_inflight_h != UINT32_MAX) {
                if (!wait_nvme_timed()) return false;
                io_inflight_h = UINT32_MAX;
            }
            const bool force_full = (next_h < early_io_end) || (next_h >= mid_end) || use_stripes_cur;
            const V5MoeHeadPlan * p_opt = force_full ? nullptr : &moe_plans_full_[next_h];
            const auto req = make_v5_moe_prefetch_req(layer_idx, next_h, p_opt, force_full);
            if (req.count == 0u) return true;
            if (!moe_prefetcher_.begin(req, nullptr)) return false;
            io_inflight_h = next_h;
            return true;
        };
        auto plan_for_gpu_head = [&](std::uint32_t nh) -> const V5MoeHeadPlan & {
            if (nh < n_tr1_ov) return moe_plans_peer_[nh];
            if (nh < mid_end)  return moe_plans_full_[nh];
            return moe_plans_tr2_peer_[nh - mid_end];
        };

        const bool merge_rot = (merge_w->meta.dtype == MAGI2_DTYPE_W3A8 || merge_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const std::size_t mid_rb = static_cast<std::size_t>(mid) * 2u;
        auto record_merge_and_combine_inplace = [&](std::uint32_t r_sl, std::uint32_t T_sl, bool bar_in) -> bool {
            const BufferSpan sb_sl = sub_span_rows(ws_scratch_b_,  r_sl, T_sl, mid_rb);
            const BufferSpan bo_sl = sub_span_rows(ws_branch_out_, r_sl, T_sl, static_cast<std::size_t>(C) * 2u);
            const BufferSpan sc_sl = sub_span_rows(ws_scratch_c_,  r_sl, T_sl, static_cast<std::size_t>(C) * 2u);
            const BufferSpan sd_sl = sub_span_rows(ws_mod_out_,    r_sl, T_sl, static_cast<std::size_t>(C) * 2u);
            const bool alias_mod_bo = (ws_mod_out_.buffer == ws_branch_out_.buffer);
            if (merge_rot) {
                const bool fuse_3way = ((mid & 31u) == 0u) && (mid >= 32u);
                const BufferSpan m_dst = (!fuse_3way && alias_mod_bo)
                                             ? sub_span_rows(ws_scratch_a_, 0u, T_sl, static_cast<std::size_t>(C) * 2u)
                                             : bo_sl;
                if (!record_v3_convrot256(sb_sl, sb_sl, T_sl * mid, false, bar_in) ||
                    !record_v3_linear_slice(*merge_w, nullptr, C, mid, r_sl, T_sl, 1u,
                                            sb_sl, m_dst, 0u, true, true, true, true, true, 0u, true, kTrkMoeMerge,
                                            fuse_3way ? &sc_sl : nullptr, fuse_3way ? &sd_sl : nullptr)) {
                    return false;
                }
                if (fuse_3way) return true;
                if (alias_mod_bo) {
                    BufferSpan cspans[6] = {m_dst, sc_sl, bo_sl, ws_dummy_, sd_sl, ws_mod_};
                    PushV3Util cpc{};
                    cpc.op_mode        = 5u;
                    cpc.rows_or_tokens = (T_sl * C) >> 1u;
                    std::uint32_t cgx = 0u, cgy = 0u;
                    split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
                    return vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, true);
                }
                return record_v4_3way_combine_slice(r_sl, T_sl, C, true);
            }
            const BufferSpan m_dst = alias_mod_bo
                                         ? sub_span_rows(ws_scratch_a_, 0u, T_sl, static_cast<std::size_t>(C) * 2u)
                                         : bo_sl;
            if (!record_v3_linear_slice(*merge_w, nullptr, C, mid, r_sl, T_sl, 1u,
                                        sb_sl, m_dst, 0u, true, true, true, bar_in, false, 0u, false, kTrkMoeMerge)) {
                return false;
            }
            if (alias_mod_bo) {
                BufferSpan cspans[6] = {m_dst, sc_sl, bo_sl, ws_dummy_, sd_sl, ws_mod_};
                PushV3Util cpc{};
                cpc.op_mode        = 5u;
                cpc.rows_or_tokens = (T_sl * C) >> 1u;
                std::uint32_t cgx = 0u, cgy = 0u;
                split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
                return vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, true);
            }
            return record_v4_3way_combine_slice(r_sl, T_sl, C, true);
        };

        if (use_4bank_moe) {
            auto enqueue_head_seq = [&](std::uint32_t nh) -> bool {
                if (nh >= H || nh >= 16u) return true;
                return moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(layer_idx, nh, nullptr, true), &head_io_seq[nh]);
            };
            auto wait_head_seq_timed = [&](std::uint32_t nh) -> bool {
                if (nh >= H || nh >= 16u || head_io_seq[nh] == 0u) return true;
                if (vk_ctx_.is_current_slot_busy() && !vk_ctx_.wait_current_slot()) return false;
                const bool gpu_busy_t0 = vk_ctx_.is_gpu_busy();
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = moe_prefetcher_.wait_seq(head_io_seq[nh]);
                const auto t1 = std::chrono::steady_clock::now();
                const auto dt_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
                if (!vk_ctx_.is_gpu_busy()) {
                    prof.nvme_wait_us += dt_us;
                    if (!gpu_busy_t0) {
                        prof.nvme_both_idle_us += dt_us;
                    }
                }
                head_io_seq[nh] = 0u;
                return ok;
            };

            // 1) v14 A-3 Dual Early-Unpack Ring-Release Pipeline:
            //    Run Head 0 (Peer_rem) + Head 1 (Peer_rem) + parallel Head 3 (ring[0]->bank[1]) & Head 4 (ring[1]->bank[0])
            //    Unpack-Only FIRST, freeing BOTH ring[0] and ring[1] immediately to launch Head 6 AND Head 7 NVMe DMA ~55 ms earlier!
            std::uint32_t h_mid_start          = n_tr1_ov;
            bool          h4_preunpacked_in_b0 = false;
            if (n_tr1_ov == 3u && mid_end == 4u && n_tr2_ov == 4u) {
                if (!wait_head_seq_timed(3u) || !wait_head_seq_timed(4u)) {
                    abort_prefetch();
                    return false;
                }
                copy_v5_moe_meta(moe_plans_peer_[0],     0u);
                copy_v5_moe_meta(moe_plans_peer_[1],     1u);
                copy_v5_moe_meta(moe_plans_tr2_peer_[0], 2u);
                copy_v5_moe_meta(moe_plans_mid_own_[0],  3u);
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, 0u, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[0], 0u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                    !record_v5_moe_head_slice(layer_idx, 1u, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[1], 1u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/true, /*upk_bank=*/1u) ||
                    !record_v5_moe_head_slice(layer_idx, 3u, 0u, 0u, moe_plans_mid_own_[0], 3u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/false, /*upk_bank=*/1u, /*force_unpack_active=*/true) ||
                    !record_v5_moe_head_slice(layer_idx, 4u, 0u, 0u, moe_plans_tr2_peer_[0], 2u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, false, /*reuse_unpacked=*/false, /*upk_bank=*/0u, /*force_unpack_active=*/true) ||
                    !vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    std::snprintf(last_err_, sizeof(last_err_), "v14_moe_e01_L%u:%s", layer_idx, vk_ctx_.last_error());
                    return false;
                }
                if (!enqueue_head_seq(3u + nr) || !enqueue_head_seq(4u + nr)) {
                    abort_prefetch();
                    return false;
                }
                copy_v5_moe_meta(moe_plans_mid_peer_[0], 0u);
                copy_v5_moe_meta(moe_plans_peer_[2],     2u);
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, 2u, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[2], 2u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, false, /*reuse_unpacked=*/true, /*upk_bank=*/2u) ||
                    (!defer_h3_own_to_tr2 &&
                     !record_v5_moe_head_slice(layer_idx, 3u, r_own, T_own, moe_plans_mid_own_[0], 3u,
                                               split_span, slot_out_span, cb_span, mhdr,
                                               true, false, /*reuse_unpacked=*/true, /*upk_bank=*/1u)) ||
                    !record_v5_moe_head_slice(layer_idx, 3u, r_peer, T_peer, moe_plans_mid_peer_[0], 0u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/true, /*upk_bank=*/1u) ||
                    !vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    std::snprintf(last_err_, sizeof(last_err_), "v14_moe_e23_L%u:%s", layer_idx, vk_ctx_.last_error());
                    return false;
                }
                h4_preunpacked_in_b0 = true;
                h_mid_start          = 4u;
            } else if (n_tr1_ov == 3u && mid_end > 3u) {
                if (!wait_head_seq_timed(3u)) {
                    abort_prefetch();
                    return false;
                }
                copy_v5_moe_meta(moe_plans_peer_[0],    0u);
                copy_v5_moe_meta(moe_plans_mid_own_[0], 3u);
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, 0u, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[0], 0u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                    !record_v5_moe_head_slice(layer_idx, 3u, 0u, 0u, moe_plans_mid_own_[0], 3u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/false, /*upk_bank=*/0u, /*force_unpack_active=*/true) ||
                    !vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    std::snprintf(last_err_, sizeof(last_err_), "v10_moe_e0_L%u:%s", layer_idx, vk_ctx_.last_error());
                    return false;
                }
                if (!enqueue_head_seq(3u + nr)) {
                    abort_prefetch();
                    return false;
                }
                copy_v5_moe_meta(moe_plans_peer_[1],     1u);
                copy_v5_moe_meta(moe_plans_peer_[2],     2u);
                copy_v5_moe_meta(moe_plans_mid_peer_[0], 0u);
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, 1u, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[1], 1u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, false, /*reuse_unpacked=*/true, /*upk_bank=*/1u) ||
                    !record_v5_moe_head_slice(layer_idx, 2u, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[2], 2u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/true, /*upk_bank=*/2u) ||
                    !record_v5_moe_head_slice(layer_idx, 3u, r_own, T_own, moe_plans_mid_own_[0], 3u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                    !record_v5_moe_head_slice(layer_idx, 3u, r_peer, T_peer, moe_plans_mid_peer_[0], 0u,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              true, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                    !vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    std::snprintf(last_err_, sizeof(last_err_), "v10_moe_e123_L%u:%s", layer_idx, vk_ctx_.last_error());
                    return false;
                }
                h_mid_start = 4u;
            } else {
                for (std::uint32_t h = 0u; h < n_tr1_ov; ++h) {
                    copy_v5_moe_meta(moe_plans_peer_[h], h);
                }
                if (!vk_ctx_.begin_batch()) {
                    abort_prefetch();
                    return false;
                }
                for (std::uint32_t h = 0u; h < n_tr1_ov; ++h) {
                    if (!record_v5_moe_head_slice(layer_idx, h, r_tr1_p_rem, T_tr1_p_rem, moe_plans_peer_[h], h,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  h > 0u, /*unpack_all_identity=*/false,
                                                  /*reuse_unpacked=*/true, /*upk_bank=*/h)) {
                        abort_prefetch();
                        return false;
                    }
                }
                if (!vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    std::snprintf(last_err_, sizeof(last_err_), "v10_moe_init_L%u:%s", layer_idx, vk_ctx_.last_error());
                    return false;
                }
            }

            // 2) Stream any remaining Mid-MoE heads [h_mid_start .. mid_end-1], unpacking first to release ring[h % 3] early!
            for (std::uint32_t h = h_mid_start; h < mid_end; ++h) {
                if (!wait_head_seq_timed(h)) {
                    abort_prefetch();
                    return false;
                }
                const std::uint32_t m_idx = h - n_tr1_ov;
                copy_v5_moe_meta(moe_plans_mid_own_[m_idx],  0u);
                copy_v5_moe_meta(moe_plans_mid_peer_[m_idx], 1u);
                if (h + nr < H) {
                    if (!vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, h, 0u, 0u, moe_plans_mid_own_[m_idx], 0u,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  false, false, false, /*upk_bank=*/0u, /*force_unpack_active=*/true) ||
                        !vk_ctx_.submit_and_wait() ||
                        !enqueue_head_seq(h + nr) ||
                        !vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, h, r_own, T_own, moe_plans_mid_own_[m_idx], 0u,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  false, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                        !record_v5_moe_head_slice(layer_idx, h, r_peer, T_peer, moe_plans_mid_peer_[m_idx], 1u,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  true, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                        !vk_ctx_.submit_and_wait()) {
                        abort_prefetch();
                        std::snprintf(last_err_, sizeof(last_err_), "v10_moe_H%u_L%u:%s", h, layer_idx, vk_ctx_.last_error());
                        return false;
                    }
                } else {
                    if (!vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, h, r_own, T_own, moe_plans_mid_own_[m_idx], 0u,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  false, false, false, /*upk_bank=*/0u, /*force_unpack_active=*/true) ||
                        !record_v5_moe_head_slice(layer_idx, h, r_peer, T_peer, moe_plans_mid_peer_[m_idx], 1u,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  true, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                        !vk_ctx_.submit_and_wait()) {
                        abort_prefetch();
                        std::snprintf(last_err_, sizeof(last_err_), "v10_moe_H%u_L%u:%s", h, layer_idx, vk_ctx_.last_error());
                        return false;
                    }
                }
            }

            // 3) Pipeline Pre-Tr2 Peer heads k = 0 .. n_tr2_ov - 2 across Full Peer (T_peer) using double-buffered
            //    submit_async() across disjoint meta_slots (0, 1, 2) & upk_banks (0, 1, 2) while Head 7 streams from NVMe!
            const std::uint32_t k_last   = n_tr2_ov - 1u;
            const std::uint32_t h_last   = mid_end + k_last;
            const bool          reupk_k2 = reupk_k2_early;
            for (std::uint32_t k = 0u; k < k_last; ++k) {
                const std::uint32_t hk      = mid_end + k;
                const bool          u_act   = !((reupk_k2 && k == 2u) || (defer_h3_own_to_tr2 && k == 1u));
                const std::uint32_t pk_bank = (defer_h3_own_to_tr2 && k == 1u) ? 2u : k;
                if (vk_ctx_.is_current_slot_busy() && !vk_ctx_.wait_current_slot()) {
                    (void)vk_ctx_.wait_submitted();
                    abort_prefetch();
                    return false;
                }
                const bool          bar_k   = vk_ctx_.has_in_flight();
                copy_v5_moe_meta(moe_plans_tr2_peer_[k], k);
                if (k == 0u && h4_preunpacked_in_b0) {
                    if (!vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, hk, r_peer, T_peer, moe_plans_tr2_peer_[0], 0u,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  bar_k, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                        !vk_ctx_.submit_async()) {
                        (void)vk_ctx_.wait_submitted();
                        abort_prefetch();
                        std::snprintf(last_err_, sizeof(last_err_), "v14_moe_pk0_L%u:%s", layer_idx, vk_ctx_.last_error());
                        return false;
                    }
                    continue;
                }
                if (!wait_head_seq_timed(hk)) {
                    (void)vk_ctx_.wait_submitted();
                    abort_prefetch();
                    return false;
                }
                if (u_act && (hk + nr < H)) {
                    if (!vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, hk, 0u, 0u, moe_plans_tr2_peer_[k], k,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  bar_k, false, false, /*upk_bank=*/pk_bank, /*force_unpack_active=*/true) ||
                        !vk_ctx_.submit_and_wait() ||
                        !enqueue_head_seq(hk + nr) ||
                        !vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, hk, r_peer, T_peer, moe_plans_tr2_peer_[k], k,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  false, false, /*reuse_unpacked=*/true, /*upk_bank=*/pk_bank) ||
                        !vk_ctx_.submit_async()) {
                        (void)vk_ctx_.wait_submitted();
                        abort_prefetch();
                        std::snprintf(last_err_, sizeof(last_err_), "v12_moe_pk%u_L%u:%s", k, layer_idx, vk_ctx_.last_error());
                        return false;
                    }
                } else {
                    const bool need_ring_rel = (hk + nr < H);
                    if (!vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, hk, r_peer, T_peer, moe_plans_tr2_peer_[k], k,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  bar_k, false, false, /*upk_bank=*/pk_bank, /*force_unpack_active=*/u_act) ||
                        !(need_ring_rel ? vk_ctx_.submit_and_wait() : vk_ctx_.submit_async()) ||
                        (need_ring_rel && !enqueue_head_seq(hk + nr))) {
                        (void)vk_ctx_.wait_submitted();
                        abort_prefetch();
                        std::snprintf(last_err_, sizeof(last_err_), "v12_moe_pk%u_L%u:%s", k, layer_idx, vk_ctx_.last_error());
                        return false;
                    }
                }
            }

            // 4) Final Head (Head 7) Peer + v14 A-4 3-Slice (25% + 25% + 50%) Zero-NIC-Starvation Pre-Send Tr2 RS!
            const std::uint32_t last_bank = reupk_k2 ? 2u : k_last;
            copy_v5_moe_meta(moe_plans_tr2_peer_[k_last], k_last);
            if (!wait_head_seq_timed(h_last)) {
                (void)vk_ctx_.wait_submitted();
                abort_prefetch();
                return false;
            }
            bool tr2_rs_staged = false;
            std::uint64_t tr2_rs_pre_gpu_us = 0u;
            if (split_tr2_moe) {
                // v15 Phase 2: 2-Slot Async Ping-Pong across ALL 4 Head 7 + merge_w_3way + Encode chunks using disjoint
                // meta_slots (3, 0, 1) so Head 6 -> Chunk 0 -> Chunk 1 -> Chunk 2 -> Chunk 3 execute with 0 ns GPU gap!
                copy_v5_moe_meta(moe_plans_tr2_peer1_[k_last], 0u);
                if (split3_tr2_moe) {
                    copy_v5_moe_meta(moe_plans_tr2_peer2_[k_last], 1u);
                }
                std::uint32_t c_list[4]{};
                std::uint32_t n_c = 0u;
                for (std::uint32_t ci = 0u; ci < 4u; ++ci) {
                    if (sp4_tr2.T_c[ci] > 0u) c_list[n_c++] = ci;
                }
                bool h7_p1_rec = false;
                bool h7_p2_rec = !split3_tr2_moe;
                auto submit_moe_tr2_chunk = [&](std::uint32_t idx) -> bool {
                    const std::uint32_t ci = c_list[idx];
                    if (!vk_ctx_.begin_batch()) return false;
                    bool bar_ci = false;
                    if (idx == 0u) {
                        if (!record_v5_moe_head_slice(layer_idx, h_last, sp4_tr2.r_off[0], sp4_tr2.T_c[0],
                                                      moe_plans_tr2_peer_[k_last], k_last,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      vk_ctx_.has_in_flight(), false, false, /*upk_bank=*/last_bank,
                                                      /*force_unpack_active=*/true)) {
                            return false;
                        }
                        bar_ci = true;
                    } else if (!h7_p1_rec) {
                        if (!record_v5_moe_head_slice(layer_idx, h_last, r_peer + T_tr2_h7_c0, T_tr2_h7_c1,
                                                      moe_plans_tr2_peer1_[k_last], 0u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      false, false, /*reuse_unpacked=*/true, /*upk_bank=*/last_bank)) {
                            return false;
                        }
                        h7_p1_rec = true;
                        bar_ci    = true;
                    } else if (!h7_p2_rec) {
                        if (!record_v5_moe_head_slice(layer_idx, h_last, r_peer + T_tr2_h7_c0 + T_tr2_h7_c1, T_tr2_h7_c2,
                                                      moe_plans_tr2_peer2_[k_last], 1u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      false, false, /*reuse_unpacked=*/true, /*upk_bank=*/last_bank)) {
                            return false;
                        }
                        h7_p2_rec = true;
                        bar_ci    = true;
                    }
                    return record_merge_and_combine_inplace(sp4_tr2.r_off[ci], sp4_tr2.T_c[ci], bar_ci) &&
                           record_v10_wire_encode_slice(br_peer_full, sp4_tr2.blk_c[ci], sp4_tr2.br_u32_off[ci],
                                                        sp4_tr2.wire_u32_off[ci], sp4_tr2.q4_c[ci], q_flag_tr1, true) &&
                           vk_ctx_.submit_async();
                };
                auto t_m1_0 = std::chrono::steady_clock::now();
                if (n_c > 0u && !submit_moe_tr2_chunk(0u)) {
                    (void)vk_ctx_.wait_submitted();
                    abort_prefetch();
                    return false;
                }
                for (std::uint32_t idx = 0u; idx < n_c; ++idx) {
                    const std::uint32_t ci = c_list[idx];
                    const bool has_more = (idx + 1u < n_c);
                    if (has_more && !submit_moe_tr2_chunk(idx + 1u)) {
                        (void)vk_ctx_.wait_submitted();
                        if (tr2_rs_staged) tp_comm_.abort_staged(tp_comm_.user);
                        abort_prefetch();
                        return false;
                    }
                    const bool fence_ok = has_more ? vk_ctx_.wait_current_slot() : vk_ctx_.wait_submitted();
                    if (!fence_ok) {
                        (void)vk_ctx_.wait_submitted();
                        if (tr2_rs_staged) tp_comm_.abort_staged(tp_comm_.user);
                        abort_prefetch();
                        return false;
                    }
                    if (!tr2_rs_staged) {
                        errno = 0;
                        if (!tp_comm_.begin_async_staged(tp_comm_.user, ws_wire_tx_.ptr, sp4_tr2.cum_bytes[ci], sp_tr2.pkt_peer,
                                                         ws_wire_rx_.ptr, sp_tr2.pkt_own, sp_tr2.pkt_own)) {
                            (void)vk_ctx_.wait_submitted();
                            abort_prefetch();
                            std::snprintf(last_err_, sizeof(last_err_), "v12_moe_tr2_stage_failed(errno=%d)", errno);
                            return false;
                        }
                        tr2_rs_staged = true;
                        t_m1_0 = std::chrono::steady_clock::now();
                    } else {
                        tp_comm_.commit_tx(tp_comm_.user, sp4_tr2.cum_bytes[ci]);
                    }
                }
                if (tr2_rs_staged) {
                    tp_comm_.commit_tx(tp_comm_.user, sp_tr2.pkt_peer);
                    const auto t_m1_1 = std::chrono::steady_clock::now();
                    tr2_rs_pre_gpu_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_m1_1 - t_m1_0).count());
                }
            } else {
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, h_last, r_peer, T_peer, moe_plans_tr2_peer_[k_last], k_last,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              vk_ctx_.has_in_flight(), false, false, /*upk_bank=*/last_bank,
                                              /*force_unpack_active=*/true) ||
                    !record_merge_and_combine_inplace(r_peer, T_peer, true)) {
                    (void)vk_ctx_.wait_submitted();
                    abort_prefetch();
                    return false;
                }
            }

            // 5) Transition 2: Keep Tr2 RS 100% free of NVMe DMA contention so 1GbE TCP runs at peak speed,
            //    run ALL 5 Heads 3..7 (Own) inside Tr2 RS's ~61 ms/layer idle bubble (v16 Proposal 4), and enqueue Layer l+1 Heads 0..2 at on_rs_done!
            const bool tr2_ok = run_v5_tp2_sp_transition(
                ws_branch_out_, T, T_0, C, num_modality, vid_toks, use_q4_wire, true,
                tr2_rs_staged, tr2_rs_pre_gpu_us, prof,
                []() -> bool { return true; },
                [&]() -> bool {
                    if (defer_h3_own_to_tr2) {
                        copy_v5_moe_meta(moe_plans_mid_own_[0], 0u);
                        copy_v5_moe_meta(moe_plans_tr2_own_[0], 1u);
                        copy_v5_moe_meta(moe_plans_tr2_own_[3], 2u);
                        copy_v5_moe_meta(moe_plans_tr2_own_[1], 3u);
                        copy_v5_moe_meta(moe_plans_tr2_own_[2], 4u);
                        if (!record_v5_moe_head_slice(layer_idx, 3u, r_own, T_own, moe_plans_mid_own_[0], 0u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      false, false, /*reuse_unpacked=*/true, /*upk_bank=*/1u) ||
                            !record_v5_moe_head_slice(layer_idx, 4u, r_own, T_own, moe_plans_tr2_own_[0], 1u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      true, false, /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                            !record_v5_moe_head_slice(layer_idx, 7u, r_own, T_own, moe_plans_tr2_own_[3], 2u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      true, false, /*reuse_unpacked=*/true, /*upk_bank=*/2u) ||
                            !record_v5_moe_head_slice(layer_idx, 5u, r_own, T_own, moe_plans_tr2_own_[1], 3u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      true, false, /*reuse_unpacked=*/false, /*upk_bank=*/1u) ||
                            !record_v5_moe_head_slice(layer_idx, 6u, r_own, T_own, moe_plans_tr2_own_[2], 4u,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      true, false, /*reuse_unpacked=*/false, /*upk_bank=*/2u)) {
                            return false;
                        }
                    } else {
                        for (std::uint32_t k = 0u; k < n_tr2_ov; ++k) {
                            copy_v5_moe_meta(moe_plans_tr2_own_[k], k);
                        }
                        if (reupk_k2) {
                            const std::uint32_t ord[4]   = {0u, 1u, 3u, 2u};
                            const std::uint32_t bmap[4]  = {0u, 1u, 2u, 0u};
                            const bool          rmap[4]  = {true, true, true, false};
                            for (std::uint32_t step_i = 0u; step_i < 4u; ++step_i) {
                                const std::uint32_t k = ord[step_i];
                                if (!record_v5_moe_head_slice(layer_idx, mid_end + k, r_own, T_own, moe_plans_tr2_own_[k], k,
                                                              split_span, slot_out_span, cb_span, mhdr,
                                                              step_i > 0u, /*unpack_all_identity=*/false,
                                                              /*reuse_unpacked=*/rmap[step_i], /*upk_bank=*/bmap[step_i])) {
                                    return false;
                                }
                            }
                        } else {
                            for (std::uint32_t k = 0u; k < n_tr2_ov; ++k) {
                                if (!record_v5_moe_head_slice(layer_idx, mid_end + k, r_own, T_own, moe_plans_tr2_own_[k], k,
                                                              split_span, slot_out_span, cb_span, mhdr,
                                                              k > 0u, /*unpack_all_identity=*/false,
                                                              /*reuse_unpacked=*/true, /*upk_bank=*/k)) {
                                    return false;
                                }
                            }
                        }
                    }
                    return record_merge_and_combine_inplace(r_own, T_own, true) &&
                           record_preunpack_next_qkv(true);
                },
                [&]() -> bool { return has_next ? prefetch_layer_entry_heads(layer_idx + 1u) : true; },
                during_tr2_ag_own,
                on_tr2_ag_peer_slice,
                /*async_post_ag=*/has_next);
            if (!tr2_ok) {
                abort_prefetch();
                if (last_err_[0] == '\0') {
                    std::snprintf(last_err_, sizeof(last_err_), "v10_moe_tr2_L%u:%s", layer_idx, vk_ctx_.last_error());
                }
                return false;
            }
            commit_carry_for_next();
            return true;
        }

        // 2-Bank fallback path (e.g. mini unit-test fixtures with H < 8):
        const bool can_tail_pair = (H >= 4u && n_tr2_ov > 0u && (H - 3u) >= n_tr1_ov);
        const std::uint32_t h_pair0 = can_tail_pair ? (H - 3u) : H;
        const std::uint32_t h_stream_end = std::min(mid_end, h_pair0);

        const std::uint32_t n_fuse_init = std::min<std::uint32_t>(h_stream_end, (n_tr1_ov == 2u) ? 3u : n_tr1_ov);
        if (n_fuse_init > 0u) {
            for (std::uint32_t h = 0u; h < n_fuse_init; ++h) {
                copy_v5_moe_meta(plan_for_gpu_head(h), h);
            }
            if (!vk_ctx_.begin_batch()) {
                abort_prefetch();
                return false;
            }
            for (std::uint32_t h = 0u; h < n_fuse_init; ++h) {
                const bool is_peer_h = (h < n_tr1_ov);
                const std::uint32_t r_sl = is_peer_h ? r_peer : 0u;
                const std::uint32_t T_sl = is_peer_h ? T_peer : T;
                const V5MoeHeadPlan & cur_plan = is_peer_h ? moe_plans_peer_[h] : moe_plans_full_[h];
                const std::uint32_t bank_h = is_peer_h ? h : 0u;
                if (!record_v5_moe_head_slice(layer_idx, h, r_sl, T_sl, cur_plan, h,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              h > 0u, /*unpack_all_identity=*/false,
                                              /*reuse_unpacked=*/is_peer_h, /*upk_bank=*/bank_h)) {
                    abort_prefetch();
                    return false;
                }
            }
            if (!vk_ctx_.submit_and_wait()) {
                abort_prefetch();
                std::snprintf(last_err_, sizeof(last_err_), "v9_moe_init_L%u:%s", layer_idx, vk_ctx_.last_error());
                return false;
            }
            if (early_io_active) {
                if (!wait_nvme_timed()) {
                    abort_prefetch();
                    return false;
                }
                early_io_active = false;
            }
            if (n_fuse_init == 3u && !start_head_io(5u)) {
                abort_prefetch();
                return false;
            }
        }

        if (n_fuse_init < h_stream_end) {
            copy_v5_moe_meta(plan_for_gpu_head(n_fuse_init), n_fuse_init);
        }
        for (std::uint32_t h = n_fuse_init; h < h_stream_end; ++h) {
            if (!ensure_head_io(h)) {
                abort_prefetch();
                return false;
            }
            if (!vk_ctx_.begin_batch() ||
                !record_v5_moe_head_slice(layer_idx, h, 0u, T, moe_plans_full_[h], h,
                                          split_span, slot_out_span, cb_span, mhdr,
                                          false, /*unpack_all_identity=*/false, /*reuse_unpacked=*/false, /*upk_bank=*/0u) ||
                !vk_ctx_.submit_async()) {
                abort_prefetch();
                return false;
            }
            if (h + 1u < h_stream_end) {
                copy_v5_moe_meta(plan_for_gpu_head(h + 1u), h + 1u);
            }
            if (!vk_ctx_.wait_submitted()) {
                abort_prefetch();
                std::snprintf(last_err_, sizeof(last_err_), "v9_moe_H%u_L%u:%s", h, layer_idx, vk_ctx_.last_error());
                return false;
            }
            if (!start_head_io(h + nr)) {
                abort_prefetch();
                return false;
            }
        }

        if (n_tr2_ov > 0u) {
            const std::uint32_t k_last = n_tr2_ov - 1u;
            const std::uint32_t h_last = mid_end + k_last;
            if (can_tail_pair) {
                for (std::uint32_t hb = h_pair0; hb + 1u < H; ++hb) {
                    if (!ensure_head_io(hb)) {
                        abort_prefetch();
                        return false;
                    }
                    copy_v5_moe_meta(plan_for_gpu_head(hb), hb);
                }
                if (!vk_ctx_.begin_batch()) {
                    abort_prefetch();
                    return false;
                }
                bool bar = false;
                for (std::uint32_t hb = h_pair0; hb + 1u < H; ++hb) {
                    const bool is_full_hb = (hb < mid_end);
                    const std::uint32_t r_hb = is_full_hb ? 0u : r_peer;
                    const std::uint32_t T_hb = is_full_hb ? T  : T_peer;
                    const V5MoeHeadPlan & pl_hb = is_full_hb ? moe_plans_full_[hb] : moe_plans_tr2_peer_[hb - mid_end];
                    const std::uint32_t k_hb = is_full_hb ? 0u : (hb - mid_end);
                    const bool id_hb = !is_full_hb && !all_tr2_union_reused && (k_hb + 2u >= n_tr2_ov);
                    const bool f_upk = !is_full_hb && all_tr2_union_reused;
                    const std::uint32_t bank_hb = (!is_full_hb && (k_hb + 1u == n_tr2_ov)) ? 1u : 0u;
                    if (!record_v5_moe_head_slice(layer_idx, hb, r_hb, T_hb, pl_hb, hb,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  bar, id_hb, false, bank_hb, f_upk)) {
                        abort_prefetch();
                        return false;
                    }
                    bar = true;
                }
                if (!vk_ctx_.submit_and_wait()) {
                    abort_prefetch();
                    std::snprintf(last_err_, sizeof(last_err_), "v9_moe_pair_L%u:%s", layer_idx, vk_ctx_.last_error());
                    return false;
                }
                if (!ensure_head_io(h_last) || !wait_nvme_timed()) {
                    abort_prefetch();
                    return false;
                }
                io_inflight_h = UINT32_MAX;
                copy_v5_moe_meta(moe_plans_tr2_peer_[k_last], h_last);
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, h_last, r_peer, T_peer, moe_plans_tr2_peer_[k_last], h_last,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, /*unpack_all_identity=*/!all_tr2_union_reused,
                                              /*reuse_unpacked=*/false, /*upk_bank=*/1u,
                                              /*force_unpack_active=*/all_tr2_union_reused)) {
                    return false;
                }
            } else {
                if (h_stream_end < H) {
                    copy_v5_moe_meta(plan_for_gpu_head(h_stream_end), h_stream_end);
                }
                for (std::uint32_t k = 0u; k + 1u < n_tr2_ov; ++k) {
                    const std::uint32_t hk = mid_end + k;
                    if (!ensure_head_io(hk)) {
                        abort_prefetch();
                        return false;
                    }
                    const bool id_k = !all_tr2_union_reused && (k + 2u >= n_tr2_ov);
                    const std::uint32_t bank_k = (k + 1u == n_tr2_ov) ? 1u : 0u;
                    if (!vk_ctx_.begin_batch() ||
                        !record_v5_moe_head_slice(layer_idx, hk, r_peer, T_peer, moe_plans_tr2_peer_[k], hk,
                                                  split_span, slot_out_span, cb_span, mhdr,
                                                  false, id_k, false, bank_k, all_tr2_union_reused) ||
                        !vk_ctx_.submit_async()) {
                        abort_prefetch();
                        return false;
                    }
                    copy_v5_moe_meta(moe_plans_tr2_peer_[k + 1u], hk + 1u);
                    if (!vk_ctx_.wait_submitted()) {
                        abort_prefetch();
                        return false;
                    }
                }
                if (!ensure_head_io(h_last) || !wait_nvme_timed()) {
                    abort_prefetch();
                    return false;
                }
                io_inflight_h = UINT32_MAX;
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, h_last, r_peer, T_peer, moe_plans_tr2_peer_[k_last], h_last,
                                              split_span, slot_out_span, cb_span, mhdr,
                                              false, /*unpack_all_identity=*/!all_tr2_union_reused,
                                              /*reuse_unpacked=*/false, /*upk_bank=*/1u,
                                              /*force_unpack_active=*/all_tr2_union_reused)) {
                    return false;
                }
            }
            if (!record_merge_and_combine_inplace(r_peer, T_peer, true)) return false;

            const bool tr2_ok = run_v5_tp2_sp_transition(
                ws_branch_out_, T, T_0, C, num_modality, vid_toks, use_q4_wire, true,
                false, 0u, prof,
                [&]() -> bool { return (has_next && all_tr2_union_reused) ? prefetch_layer_entry_heads(layer_idx + 1u) : true; },
                [&]() -> bool {
                    for (std::uint32_t k = 0u; k < n_tr2_ov; ++k) {
                        copy_v5_moe_meta(moe_plans_tr2_own_[k], k);
                    }
                    for (std::uint32_t ki = n_tr2_ov; ki > 0u; --ki) {
                        const std::uint32_t k  = ki - 1u;
                        const std::uint32_t hk = mid_end + k;
                        const bool reuse_k = all_tr2_union_reused || (k + 2u >= n_tr2_ov);
                        const std::uint32_t bank_k = (k + 1u == n_tr2_ov) ? 1u : 0u;
                        if (!record_v5_moe_head_slice(layer_idx, hk, r_own, T_own, moe_plans_tr2_own_[k], k,
                                                      split_span, slot_out_span, cb_span, mhdr,
                                                      ki < n_tr2_ov, /*unpack_all_identity=*/false,
                                                      /*reuse_unpacked=*/reuse_k, /*upk_bank=*/bank_k)) {
                            return false;
                        }
                    }
                    return record_merge_and_combine_inplace(r_own, T_own, true) &&
                           record_preunpack_next_qkv(true);
                },
                [&]() -> bool { return (has_next && carry.io_prefetched_layer != layer_idx + 1u) ? prefetch_layer_entry_heads(layer_idx + 1u) : true; },
                during_tr2_ag_own,
                on_tr2_ag_peer_slice);
            if (!tr2_ok) {
                abort_prefetch();
                if (last_err_[0] == '\0') {
                    std::snprintf(last_err_, sizeof(last_err_), "v6_moe_tr2_L%u:%s", layer_idx, vk_ctx_.last_error());
                }
                return false;
            }
            commit_carry_for_next();
            return true;
        }

        // H <= n_tr1_ov fallback (e.g. unit test H=1..2): all heads already done
        if (!moe_prefetcher_.wait() || !vk_ctx_.begin_batch() ||
            !record_merge_and_combine_inplace(r_peer, T_peer, false)) {
            return false;
        }

        const bool tr2_ok = run_v5_tp2_sp_transition(
            ws_branch_out_, T, T_0, C, num_modality, vid_toks, use_q4_wire, true,
            false, 0u, prof,
            [&]() -> bool { return has_next ? prefetch_layer_entry_heads(layer_idx + 1u) : true; },
            [&]() -> bool {
                return record_merge_and_combine_inplace(r_own, T_own, false) &&
                       record_preunpack_next_qkv(false);
            },
            []() -> bool { return true; },
            during_tr2_ag_own,
            on_tr2_ag_peer_slice);
        if (!tr2_ok) {
            abort_prefetch();
            if (last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v6_moe_tr2_L%u:%s", layer_idx, vk_ctx_.last_error());
            }
            return false;
        }
        commit_carry_for_next();
        return true;
    }

    bool record_v3_attention_block(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx,
        bool                   first_in_batch
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_a_w = find_tensor(lpfx + "mhc_attn.proj.weight");
        const TensorView * mhc_a_b = find_tensor(lpfx + "mhc_attn.bias");
        const std::string pfx = lpfx + "attention.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * lin_g = find_tensor(pfx + "linear_g.weight");
        const TensorView * qkv_w = find_tensor(pfx + "linear_qkv.weight");
        const TensorView * prj_w = find_tensor(pfx + "linear_proj.weight");
        const TensorView * q_n   = find_tensor(pfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(pfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(pfx + "sinks");
        if (!mhc_a_w || !mhc_a_b || !pre_n || !lin_g || !qkv_w || !prj_w || !q_n || !k_n || !snk_t) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t Hq = hdr_.num_heads_q;
        const std::uint32_t Hkv = hdr_.num_heads_kv;
        const std::uint32_t D = hdr_.head_dim;
        const std::uint32_t Qsz = Hq * D;
        const std::uint32_t KVsz = Hkv * D;
        const std::uint32_t QKVsz = Qsz + 2u * KVsz;
        const std::uint32_t g_hq = global_num_heads_q();
        const std::uint32_t rope_dim = (g_hq > 0u && (C % g_hq) == 0u) ? (C / g_hq) : D;
        const std::uint32_t rope_half = rope_dim >> 1u;

        // Partition ws_scratch_d_ into [k_seq (FP16) | v_seq (FP16) | g_sorted (FP32)]
        const std::size_t kv_bytes = align256(static_cast<std::size_t>(T) * KVsz * 2u);
        const std::size_t g_bytes  = align256(static_cast<std::size_t>(T) * Hq * 4u);
        BufferSpan k_span{ws_scratch_d_.buffer, ws_scratch_d_.offset, kv_bytes, ws_scratch_d_.ptr};
        BufferSpan v_span{ws_scratch_d_.buffer, ws_scratch_d_.offset + kv_bytes, kv_bytes, ws_scratch_d_.ptr + kv_bytes};
        BufferSpan g_span{ws_scratch_d_.buffer, ws_scratch_d_.offset + 2u * kv_bytes, g_bytes, ws_scratch_d_.ptr + 2u * kv_bytes};

        if (!record_v3_mhc(0u, T, C, num_modality, ws_streams_, mhc_a_w, mhc_a_b, ws_branch_in_, 1u | 2u, !first_in_batch)) return false;
        if (!record_v3_mhc(2u, T, C, num_modality, ws_branch_in_, pre_n, nullptr, ws_x_norm_, 1u | 2u | 4u, true)) return false;
        if (!record_v3_linear(*lin_g, nullptr, Hq, C, T, num_modality, ws_x_norm_, g_span, 0u, true, false, false, true)) return false;
        if (!record_v3_linear(*qkv_w, nullptr, QKVsz, C, T, num_modality, ws_x_norm_, ws_scratch_a_, 0u, true, true, true, false)) return false;

        BufferSpan attn_spans[13] = {
            ws_scratch_a_,  // qkv_sorted (BF16)
            q_n->gpu_span,
            k_n->gpu_span,
            ws_rope_,
            snk_t->gpu_span,
            g_span,         // gate_sorted (FP32)
            ws_perm_,
            ws_inv_perm_,
            ws_mod_,
            ws_scratch_b_,  // q_seq (FP16)
            k_span,         // k_seq (FP16)
            v_span,         // v_seq (FP16)
            ws_attn_out_,   // out_sorted (BF16)
        };
        PushAttn pca{};
        pca.seq_total     = T;
        pca.seq_valid     = ctx.valid;
        pca.num_heads_q   = Hq;
        pca.num_heads_kv  = Hkv;
        pca.num_modality  = num_modality | (rope_half << 8u);
        pca.pass_mode     = 0u;
        pca.rms_eps       = 1.0e-6f;
        pca.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

        const std::uint32_t slot_wgs = (Hq + 2u * Hkv + 3u) >> 2u;
        for (std::uint32_t r0 = 0u; r0 < T; r0 += 16384u) {
            const std::uint32_t r_cnt = std::min(16384u, T - r0);
            pca.pass_mode = 0u | (r0 << 8u);
            if (!vk_ctx_.record_dispatch(kPipeV3Attn, attn_spans, 13u, &pca, sizeof(pca), r_cnt, slot_wgs, 1u, r0 == 0u)) return false;
        }

        const std::uint32_t gqa_ratio = Hq / Hkv;
        const std::uint32_t bm_q = 64u / gqa_ratio;
        static constexpr std::uint32_t kV3AttnRowChunk = 16384u;

        // Spark Sparse Attention: active after warmup steps on middle layers (edge layers + Audio/Text + Sinks stay 100% exact!)
        const std::uint32_t vid_toks   = ctx.sizes[MAGI2_MOD_VIDEO];
        const std::uint32_t n_vblks    = vid_toks >> 6u;
        const std::uint32_t total_blks = (ctx.valid + 63u) >> 6u;
        const bool is_mid_layer = (hdr_.num_layers_total >= 8u)
                                      ? (layer_idx >= 2u && layer_idx + 2u < hdr_.num_layers_total)
                                      : (layer_idx > 0u && layer_idx + 1u < hdr_.num_layers_total);
        const std::uint32_t keep_vblks = std::max<std::uint32_t>(3u, (n_vblks * 2u + 4u) / 5u); // Top 40% + local +-2 window
        const bool run_spark = ctx.use_spark_step && ctx.video_prefix_contiguous &&
                               is_mid_layer && n_vblks > keep_vblks && total_blks <= 510u;

        if (run_spark) {
            BufferSpan pool_spans[6] = {k_span, ws_dummy_, ws_k_cent_, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util ppc{};
            ppc.op_mode        = 4u;
            ppc.rows_or_tokens = ctx.valid;
            ppc.cols_or_dim    = vid_toks;
            ppc.param_b        = Hkv;
            if (!vk_ctx_.record_dispatch(kPipeV3Comm, pool_spans, 6u, &ppc, sizeof(ppc), n_vblks, Hkv, 1u, true)) {
                return false;
            }
            attn_spans[0] = ws_spark_tbl_;
            pca.num_modality |= 0x10000u;
        }

        auto record_pass1_chunk = [&](std::uint32_t r0, std::uint32_t r_cnt, bool need_bar) -> bool {
            const std::uint32_t q_wgs = (r_cnt + bm_q - 1u) / bm_q;
            if (run_spark) {
                BufferSpan sel_spans[6] = {ws_scratch_b_, ws_k_cent_, ws_spark_tbl_, g_span, ws_inv_perm_, ws_mod_};
                PushV3Util spc{};
                spc.op_mode        = 5u;
                spc.rows_or_tokens = ctx.valid;
                spc.cols_or_dim    = vid_toks;
                spc.param_a        = Hq;
                spc.param_b        = Hkv;
                spc.param_c        = keep_vblks;
                spc.param_d        = r0;
                spc.param_e        = 1u;
                if (!vk_ctx_.record_dispatch(kPipeV3Comm, sel_spans, 6u, &spc, sizeof(spc), q_wgs, Hkv, 1u, need_bar)) {
                    return false;
                }
                need_bar = true;
            }
            pca.pass_mode = 1u | (r0 << 8u);
            return vk_ctx_.record_dispatch(kPipeV3Attn, attn_spans, 13u, &pca, sizeof(pca), q_wgs, Hkv, 1u, need_bar);
        };

        if (T <= kV3AttnRowChunk) {
            if (!record_pass1_chunk(0u, T, true)) return false;
        } else {
            if (!vk_ctx_.submit_and_wait()) return false;
            for (std::uint32_t r0 = 0u; r0 < T; r0 += kV3AttnRowChunk) {
                const std::uint32_t r_cnt = std::min(kV3AttnRowChunk, T - r0);
                if (!vk_ctx_.begin_batch() ||
                    !record_pass1_chunk(r0, r_cnt, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
            }
            if (!vk_ctx_.begin_batch()) return false;
        }

        const bool use_q4_fb = layer_uses_q4_wire(layer_idx, find_tensor(lpfx + "mlp.split_linear.weight") != nullptr, ctx);
        if (!record_v3_linear(*prj_w, nullptr, C, Qsz, T, num_modality, ws_attn_out_, ws_branch_out_, 0u, true, true, true, true)) return false;
        if (!record_v3_tp2_allreduce_and_mhc_post(ws_branch_out_, T, C, num_modality, use_q4_fb)) return false;
        return true;
    }

    bool record_v3_tp2_allreduce_and_mhc_post(
        BufferSpan &  branch_bf16,
        std::uint32_t T,
        std::uint32_t C,
        std::uint32_t num_modality,
        bool          force_q4 = false
    ) noexcept {
        if (!is_tp2()) {
            return record_v3_mhc(1u, T, C, num_modality, ws_streams_, nullptr, nullptr, branch_bf16, 1u | 2u, true);
        }
        if (!tp_comm_.exchange) return false;

        const std::uint32_t total_blocks = (T * C) >> 5u;
        const std::uint32_t half_blocks  = total_blocks >> 1u;
        const std::uint32_t half_u32     = half_blocks * 16u;
        const std::uint32_t own_u32      = (hdr_.tp_rank == 0u) ? 0u : half_u32;
        const std::uint32_t send_u32     = (hdr_.tp_rank == 0u) ? half_u32 : 0u;

        // Lossless BF16 zero-copy UMA Ring All-Reduce when wire_dtype is BF16 or F32
        if (tp_comm_.wire_dtype == MAGI2_DTYPE_BF16 || tp_comm_.wire_dtype == MAGI2_DTYPE_F32) {
            const std::size_t pkt_bytes = static_cast<std::size_t>(half_u32) * sizeof(std::uint32_t);
            if (ws_tp_wire_buf_.size < pkt_bytes) return false;
            const BufferSpan bf16_rx = make_span(ws_tp_wire_buf_, 0u, pkt_bytes);
            if (!vk_ctx_.submit_and_wait()) return false;
            if (!tp_comm_.exchange(tp_comm_.user, branch_bf16.ptr + send_u32 * 4u, bf16_rx.ptr, pkt_bytes)) {
                return false;
            }
            BufferSpan sum_spans[6] = {bf16_rx, branch_bf16, branch_bf16, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util spc{};
            spc.op_mode        = 2u;
            spc.rows_or_tokens = half_u32;
            spc.param_a        = own_u32;
            std::uint32_t sgx = 0u, sgy = 0u;
            split_wg_2d((half_u32 + 255u) >> 8u, sgx, sgy);
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, sum_spans, 6u, &spc, sizeof(spc), sgx, sgy, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
            if (!tp_comm_.exchange(tp_comm_.user, branch_bf16.ptr + own_u32 * 4u, branch_bf16.ptr + send_u32 * 4u, pkt_bytes)) {
                return false;
            }
            return vk_ctx_.begin_batch() &&
                   record_v3_mhc(1u, T, C, num_modality, ws_streams_, nullptr, nullptr, branch_bf16, 1u | 2u, false);
        }

        // Fast GPU 8-Lane Cooperative Aligned-Q8 (36 B/blk), FWHT-32 NF4 (20 / 17 B/blk), or FWHT-32 NF3 (13 B/blk) Full-Duplex Ring All-Reduce
        const bool is_q4 = force_q4 || (tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0);
        const std::uint32_t q_flag = (is_q4 && ((half_blocks & 3u) == 0u))
            ? (active_nf3_wire_ ? 3u : (active_compact_q4_ ? 2u : 1u))
            : (is_q4 ? 1u : 0u);
        const std::size_t   pkt_bytes = static_cast<std::size_t>(wire_u32_count(half_blocks, is_q4 ? half_blocks : 0u, q_flag)) * 4u;
        std::uint32_t bgx = 0u, bgy = 0u;
        split_wg_2d((half_blocks + 31u) >> 5u, bgx, bgy);

        // Phase 1a: Fuse send-half Q8/Q4 encode onto current open batch before submit
        {
            BufferSpan enc_spans[6] = {branch_bf16, ws_dummy_, ws_wire_tx_, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util epc{};
            epc.op_mode        = 0u;
            epc.rows_or_tokens = half_blocks;
            epc.param_a        = send_u32;
            epc.param_d        = is_q4 ? half_blocks : 0u;
            epc.param_e        = q_flag;
            if (!vk_ctx_.record_dispatch(kPipeV3Comm, enc_spans, 6u, &epc, sizeof(epc), bgx, bgy, 1u, true) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }
        // Phase 1b: Full-duplex Reduce-Scatter TCP exchange
        errno = 0;
        if (!tp_comm_.exchange(tp_comm_.user, ws_wire_tx_.ptr, ws_wire_rx_.ptr, pkt_bytes)) {
            std::snprintf(last_err_, sizeof(last_err_), "tp2_rs_exchange_failed(errno=%d)", errno);
            return false;
        }
        // Phase 1c: Single-dispatch GPU Decode + BF16 Sum + Re-Encode tx Q8/Q4 + Exact Local BF16 Writeback
        {
            BufferSpan rs_spans[6] = {ws_wire_rx_, branch_bf16, branch_bf16, ws_wire_tx_, ws_inv_perm_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 1u;
            rpc.rows_or_tokens = half_blocks;
            rpc.param_a        = own_u32;
            rpc.param_b        = 1u;
            rpc.param_c        = 1u;
            rpc.param_d        = is_q4 ? half_blocks : 0u;
            rpc.param_e        = q_flag;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx, bgy, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }
        // Phase 2a: Full-duplex All-Gather TCP exchange
        errno = 0;
        if (!tp_comm_.exchange(tp_comm_.user, ws_wire_tx_.ptr, ws_wire_rx_.ptr, pkt_bytes)) {
            std::snprintf(last_err_, sizeof(last_err_), "tp2_ag_exchange_failed(errno=%d)", errno);
            return false;
        }
        // Phase 2b: Fuse recv-half Q8/Q4 decode + mHC.post into next open batch
        {
            BufferSpan ag_spans[6] = {ws_wire_rx_, ws_dummy_, branch_bf16, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util apc{};
            apc.op_mode        = 1u;
            apc.rows_or_tokens = half_blocks;
            apc.param_a        = send_u32;
            apc.param_b        = 0u;
            apc.param_c        = 0u;
            apc.param_d        = is_q4 ? half_blocks : 0u;
            apc.param_e        = q_flag;
            return vk_ctx_.begin_batch() &&
                   vk_ctx_.record_dispatch(kPipeV3Comm, ag_spans, 6u, &apc, sizeof(apc), bgx, bgy, 1u, false) &&
                   record_v3_mhc(1u, T, C, num_modality, ws_streams_, nullptr, nullptr, branch_bf16, 1u | 2u, true);
        }
    }

    bool record_v3_dense_mlp_block(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * gu_w  = find_tensor(pfx + "gate_up_proj.weight");
        const TensorView * dn_w  = find_tensor(pfx + "down_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !gu_w || !dn_w) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t F = hdr_.intermediate_size;

        if (!record_v3_mhc(0u, T, C, num_modality, ws_streams_, mhc_m_w, mhc_m_b, ws_branch_in_, 1u | 2u, true)) return false;
        if (!record_v3_mhc(2u, T, C, num_modality, ws_branch_in_, pre_n, nullptr, ws_x_norm_, 1u | 2u | 4u, true)) return false;
        if (!record_v3_linear(*gu_w, nullptr, 2u * F, C, T, num_modality, ws_x_norm_, ws_dense_gu_, 1u, true, true, true, true)) return false;
        if (!record_v3_linear(*dn_w, nullptr, C, F, T, num_modality, ws_dense_gu_, ws_branch_out_, 0u, true, true, true, true)) return false;
        if (!record_v3_tp2_allreduce_and_mhc_post(ws_branch_out_, T, C, num_modality, layer_uses_q4_wire(layer_idx, false, ctx))) return false;
        return true;
    }

    int find_moe_cache_slot(std::uint32_t layer_idx, std::uint32_t head_idx) const noexcept {
        for (std::size_t i = 0; i < gpu_moe_cache_slots_.size(); ++i) {
            if (gpu_moe_cache_slots_[i].layer_idx == layer_idx && gpu_moe_cache_slots_[i].head_idx == head_idx) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool run_v3_moe_layer(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        const ForwardContext & ctx
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n   = find_tensor(pfx + "pre_norm.weight");
        const TensorView * split_w = find_tensor(pfx + "split_linear.weight");
        const TensorView * merge_w = find_tensor(pfx + "merge_linear.weight");
        const TensorView * rtr_w   = find_tensor(pfx + "moe_mlp.router.weight");
        const TensorView * rtr_b   = find_tensor(pfx + "moe_mlp.router.expert_bias");
        const TensorView * s_gu    = find_tensor(pfx + "shared_gate_up_proj.weight");
        const TensorView * s_dn    = find_tensor(pfx + "shared_down_proj.weight");
        const TensorView * m_gu    = find_tensor(pfx + "modality_gate_up_proj.weight");
        const TensorView * m_dn    = find_tensor(pfx + "modality_down_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !split_w || !merge_w || !rtr_w || !rtr_b ||
            !s_gu || !s_dn || !m_gu || !m_dn) return false;
        if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return false;

        const std::uint32_t T     = ctx.total;
        const std::uint32_t C     = hdr_.hidden_size;
        const std::uint32_t mid   = hdr_.split_merge_size;
        const std::uint32_t H     = hdr_.moe_num_heads;
        const std::uint32_t E     = hdr_.moe_experts_per_head;
        const std::uint32_t K     = hdr_.moe_top_k;
        const std::uint32_t d     = mid / H;
        const std::uint32_t f_shr = hdr_.shared_expert_interm;
        const std::uint32_t f_mod = hdr_.modality_expert_interm;
        const DirectMoeBundleReader & reader = moe_readers_[layer_idx];
        const Magi2MoeBundleHeader &  mhdr   = reader.header();
        if (mhdr.dtype != MAGI2_DTYPE_W3A8) return false;

        const std::size_t lut_slot = static_cast<std::size_t>(1u + (layer_idx - hdr_.layer_start));
        const BufferSpan  cb_span  = make_span(gpu_moe_luts_, lut_slot * MAGI2_QTIP_LUTS_BYTES, 64u);

        // 1. Launch async 6-way O_DIRECT prefetch of Head 0 BEFORE Attention via persistent AsyncMoePrefetcher
        const auto req0 = make_v5_moe_prefetch_req(layer_idx, 0u, nullptr, true);
        if (req0.count > 0u && !moe_prefetcher_.begin(req0, nullptr)) return false;

        // 2. Run Attention block on GPU while NVMe streams Head 0 in parallel
        if (!vk_ctx_.begin_batch() ||
            !record_v3_attention_block(layer_idx, num_modality, ctx, true) ||
            !vk_ctx_.submit_and_wait()) {
            (void)moe_prefetcher_.wait();
            std::snprintf(last_err_, sizeof(last_err_), "v3_moe_attn_L%u:%s", layer_idx, vk_ctx_.last_error());
            return false;
        }

        // 3. Batch 1b: mHC.pre + pre_norm + rotate(x_norm) ONCE + Shared + Modality + Split + Router GEMM + GPU Router Top-K + ConvRot(split)
        const std::size_t split_bytes    = align256(static_cast<std::size_t>(T) * mid * 2u);
        const std::size_t slot_out_bytes = align256(static_cast<std::size_t>(T) * K * d * 2u);
        const BufferSpan split_span    = sub_span_bytes(ws_scratch_a_, 0u,          split_bytes);
        const BufferSpan slot_out_span = sub_span_bytes(ws_scratch_a_, split_bytes, slot_out_bytes);

        if (!vk_ctx_.begin_batch() ||
            !record_v3_mhc(0u, T, C, num_modality, ws_streams_, mhc_m_w, mhc_m_b, ws_branch_in_, 1u | 2u, false) ||
            !record_v3_mhc(2u, T, C, MAGI2_NUM_MODALITIES, ws_branch_in_, pre_n, nullptr, ws_x_norm_, 1u | 2u | 4u, true)) {
            (void)moe_prefetcher_.wait();
            return false;
        }

        const bool xnorm_rot = (s_gu->meta.dtype == MAGI2_DTYPE_W3A8 || s_gu->meta.dtype == MAGI2_DTYPE_W4_INT8);
        if (xnorm_rot && !record_v3_convrot256(ws_x_norm_, ws_rot_x_, T * C, false, true)) {
            (void)moe_prefetcher_.wait();
            return false;
        }
        const BufferSpan & x_for_s = xnorm_rot ? ws_rot_x_ : ws_x_norm_;
        const std::size_t s_tmp_bytes = align256(static_cast<std::size_t>(T) * f_shr * 2u);
        const std::size_t m_tmp_bytes = align256(static_cast<std::size_t>(T) * f_mod * 2u);
        const BufferSpan s_tmp_span = sub_span_bytes(ws_scratch_a_, split_bytes,               s_tmp_bytes);
        const BufferSpan m_tmp_span = sub_span_bytes(ws_scratch_a_, split_bytes + s_tmp_bytes, m_tmp_bytes);

        if (!record_v3_linear(*split_w, nullptr, mid, C, T, 1u, x_for_s, split_span, 0u, true, true, true, true, xnorm_rot) ||
            !record_v3_linear(*s_gu, nullptr, 2u * f_shr, C, T, 1u, x_for_s, s_tmp_span, 1u, true, true, true, true, xnorm_rot) ||
            !record_v3_linear(*m_gu, nullptr, 2u * f_mod, C, T, MAGI2_NUM_MODALITIES, x_for_s, m_tmp_span, 1u, true, true, true, true, xnorm_rot) ||
            !record_v3_linear(*s_dn, nullptr, C, f_shr, T, 1u, s_tmp_span, ws_scratch_c_, 0u, true, true, true, true) ||
            !record_v3_linear(*m_dn, nullptr, C, f_mod, T, MAGI2_NUM_MODALITIES, m_tmp_span, ws_mod_out_, 0u, true, true, true, true) ||
            !record_v3_linear(*rtr_w, nullptr, H * E, d, T, 1u, split_span, ws_moe_interm_, 0u, true, false, false, true, false, H)) {
            (void)moe_prefetcher_.wait();
            return false;
        }

        {
            BufferSpan rspans[6] = {ws_moe_interm_, rtr_b->gpu_span, ws_router_eids_, ws_router_probs_, ws_dummy_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 6u;
            rpc.rows_or_tokens = T;
            rpc.cols_or_dim    = E;
            rpc.param_a        = H;
            rpc.param_b        = layer_router_param_b(layer_idx, ctx);
            std::memcpy(&rpc.param_d, &hdr_.moe_route_scale, sizeof(std::uint32_t));
            std::uint32_t rgx = 0u, rgy = 0u;
            split_wg_2d((T * H * 16u + 255u) >> 8u, rgx, rgy);
            if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, rspans, 6u, &rpc, sizeof(rpc), rgx, rgy, 1u, true) ||
                !record_v3_convrot256(split_span, split_span, T * mid, false, false)) {
                (void)moe_prefetcher_.wait();
                return false;
            }
        }

        const bool pre_gpu_ok = vk_ctx_.submit_and_wait();
        const bool head0_io_ok = moe_prefetcher_.wait();
        if (!pre_gpu_ok || !head0_io_ok) {
            std::snprintf(last_err_, sizeof(last_err_), "v3_moe_pre_L%u:gpu=%d(%s)_io=%d",
                          layer_idx, pre_gpu_ok ? 1 : 0, vk_ctx_.last_error(), head0_io_ok ? 1 : 0);
            return false;
        }

        // 4. Bucket precomputed GPU Top-K winners into 128-row tiles across persistent 8 MiB-stack CpuParallelTeam
        if (moe_plans_full_.size() < H) moe_plans_full_.resize(H);
        const bool use_stripes_l = moe_stripe_store_.has_layer(layer_idx);
        global_cpu_parallel_team().parallel_for(H, [&](std::uint32_t wid, std::uint32_t h0, std::uint32_t h1) noexcept {
            for (std::uint32_t h = h0; h < h1; ++h) {
                const bool full_sp = (h == 0u || use_stripes_l || find_moe_cache_slot(layer_idx, h) >= 0);
                bucket_v5_head_slice(h, 0u, T, full_sp, wid, moe_plans_full_[h]);
            }
        });

        // Stage Head 0 metadata in slot 0
        copy_v5_moe_meta(moe_plans_full_[0], 0u);

        // 5. Execute all H heads with 128x64 GEMM + BF16 slot_out + overlapped NVMe prefetch & CPU metadata staging
        for (std::uint32_t h = 0u; h < H; ++h) {
            if (h + 1u < H) {
                const auto req_next = make_v5_moe_prefetch_req(layer_idx, h + 1u, &moe_plans_full_[h + 1u], false);
                if (req_next.count > 0u && !moe_prefetcher_.begin(req_next, nullptr)) return false;
            }

            if (!vk_ctx_.begin_batch() ||
                !record_v5_moe_head_slice(layer_idx, h, 0u, T, moe_plans_full_[h], h,
                                          split_span, slot_out_span, cb_span, mhdr, false)) {
                (void)moe_prefetcher_.wait();
                return false;
            }

            if (h + 1u == H) {
                const bool alias_mod_bo = (ws_mod_out_.buffer == ws_branch_out_.buffer);
                const BufferSpan m_dst = alias_mod_bo
                                             ? sub_span_bytes(ws_scratch_a_, 0u, static_cast<std::size_t>(T) * C * 2u)
                                             : ws_branch_out_;
                if (!record_v3_linear(*merge_w, nullptr, C, mid, T, 1u, ws_scratch_b_, m_dst, 0u, true, true, true, true)) {
                    (void)moe_prefetcher_.wait();
                    return false;
                }
                BufferSpan cspans[6] = {m_dst, ws_scratch_c_, ws_branch_out_, ws_dummy_, ws_mod_out_, ws_mod_};
                PushV3Util cpc{};
                cpc.op_mode        = 5u;
                cpc.rows_or_tokens = (T * C) >> 1u;
                std::uint32_t cgx = 0u, cgy = 0u;
                split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, true)) {
                    (void)moe_prefetcher_.wait();
                    return false;
                }
                (void)moe_prefetcher_.wait();
                if (!record_v3_tp2_allreduce_and_mhc_post(ws_branch_out_, T, C, num_modality, layer_uses_q4_wire(layer_idx, true, ctx)) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
                break;
            }

            if (!vk_ctx_.submit_async()) {
                (void)moe_prefetcher_.wait();
                return false;
            }
            copy_v5_moe_meta(moe_plans_full_[h + 1u], h + 1u);
            const bool gpu_ok  = vk_ctx_.wait_submitted();
            const bool next_ok = moe_prefetcher_.wait();
            if (!gpu_ok || !next_ok) {
                std::snprintf(last_err_, sizeof(last_err_), "v3_moe_H%u_L%u:gpu=%d(%s)_io=%d",
                              h, layer_idx, gpu_ok ? 1 : 0, vk_ctx_.last_error(), next_ok ? 1 : 0);
                return false;
            }
        }
        return true;
    }

    bool prefetch_first_moe_layer_entry(std::uint32_t max_rings_override = 0u) noexcept {
        const std::uint32_t H = hdr_.moe_num_heads;
        if (H == 0u) return true;
        const std::uint32_t eff_rings = (max_rings_override > 0u && max_rings_override <= n_moe_rings_)
                                            ? max_rings_override
                                            : n_moe_rings_;
        const std::uint32_t ent_n = (max_rings_override > 0u)
                                        ? eff_rings
                                        : ((n_moe_banks_ >= 3u && H >= 8u) ? std::min<std::uint32_t>(5u, eff_rings) : 3u);
        const std::uint32_t n0 = std::min<std::uint32_t>(H, ent_n);
        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            if (l < moe_readers_.size() && moe_readers_[l].is_open() &&
                moe_readers_[l].header().dtype == MAGI2_DTYPE_W3A8) {
                if (prefetched_moe_entry_layer_ == l && prefetched_moe_entry_rings_ == n0) return true;
                if (!moe_prefetcher_.wait()) return false;
                prefetched_moe_entry_layer_ = UINT32_MAX;
                prefetched_moe_entry_rings_ = 0u;
                for (auto & s : prefetched_moe_entry_seq_) s = 0u;
                const std::uint32_t saved_rings = n_moe_rings_;
                n_moe_rings_ = eff_rings;
                bool enq_ok = true;
                for (std::uint32_t h = 0u; h < n0; ++h) {
                    if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(l, h, nullptr, true), &prefetched_moe_entry_seq_[h])) {
                        enq_ok = false;
                        break;
                    }
                }
                n_moe_rings_ = saved_rings;
                if (!enq_ok) {
                    (void)moe_prefetcher_.wait();
                    for (auto & s : prefetched_moe_entry_seq_) s = 0u;
                    return false;
                }
                prefetched_moe_entry_layer_ = l;
                prefetched_moe_entry_rings_ = n0;
                return true;
            }
        }
        return true;
    }

    // ---------------- v19 Zero-Reallocation Multi-Bank Chunked Long-Video GPU Engine (T > 15,360 .. 46,272) ----------------
    bool compute_long_video_layout(std::uint32_t T, LongVideoWorkspaceLayout & L) const noexcept {
        L = LongVideoWorkspaceLayout{};
        if (!vk_ctx_.is_ready() || !use_v3_gpu() || !streams_v3_bf16() || ws_cap_tokens_ < 128u || T <= ws_cap_tokens_) {
            return false;
        }
        if (!ws_streams_buf_.mapped || !ws_branch_buf_.mapped || !ws_scratch_a_buf_.mapped ||
            !ws_scratch_c_buf_.mapped || !ws_scratch_bcd_buf_.mapped || !ws_moe_buf_.mapped ||
            !ws_v3_buf_.mapped || !ws_moe_unpack_buf_[0].mapped || !ws_moe_unpack_buf_[1].mapped) {
            return false;
        }
        const std::uint32_t Tc = std::min<std::uint32_t>((ws_cap_tokens_ / 2u) & ~63u, 7680u);
        if (Tc < 64u) return false;

        const std::size_t C       = hdr_.hidden_size;
        const std::size_t W       = static_cast<std::size_t>(hdr_.num_streams) * C;
        const std::size_t D       = hdr_.head_dim;
        const std::size_t Hq      = hdr_.num_heads_q;
        const std::size_t Hkv     = hdr_.num_heads_kv;
        const std::size_t Qsz     = Hq * D;
        const std::size_t KVsz    = Hkv * D;
        const std::size_t QKVsz   = Qsz + 2u * KVsz;
        const std::size_t F       = hdr_.intermediate_size;
        const std::size_t mid     = hdr_.split_merge_size;
        const std::size_t H       = hdr_.moe_num_heads > 0u ? hdr_.moe_num_heads : 1u;
        const std::size_t d_head  = mid / H;
        const std::size_t K       = hdr_.moe_top_k > 0u ? hdr_.moe_top_k : 8u;
        const std::size_t E       = hdr_.moe_experts_per_head > 0u ? hdr_.moe_experts_per_head : 16u;
        const std::size_t f_exp   = hdr_.moe_expert_interm > 0u ? hdr_.moe_expert_interm : 256u;
        const std::size_t f_shr   = hdr_.shared_expert_interm;
        const std::size_t f_mod   = hdr_.modality_expert_interm;
        const std::size_t tot_exp = H * E;
        const std::size_t str_rb  = W * 2u;

        L.T                = T;
        L.Tc               = Tc;
        L.active_moe_rings = n_moe_rings_;

        auto try_add_stream_bank = [&](const UmaBuffer & buf) -> bool {
            if (!buf.mapped || buf.size < 64u * str_rb || L.num_stream_banks >= 4u) return false;
            std::uint32_t rows = static_cast<std::uint32_t>((buf.size / str_rb) & ~static_cast<std::size_t>(63u));
            if (test_long_cap_tokens_ > 0u && rows > test_long_cap_tokens_) {
                rows = test_long_cap_tokens_ & ~63u;
            }
            if (rows == 0u) return false;
            const std::uint32_t prev_end = (L.num_stream_banks > 0u) ? L.stream_banks[L.num_stream_banks - 1u].r1 : 0u;
            L.stream_banks[L.num_stream_banks++] = LongVideoStreamBank{&buf, prev_end, prev_end + rows};
            return true;
        };

        if (!try_add_stream_bank(ws_streams_buf_)) return false;
        std::uint32_t cap_rows = L.stream_banks[L.num_stream_banks - 1u].r1;
        if (cap_rows < T && n_moe_banks_ >= 3u && ws_moe_unpack_buf_[2].mapped) {
            if (try_add_stream_bank(ws_moe_unpack_buf_[2])) {
                cap_rows = L.stream_banks[L.num_stream_banks - 1u].r1;
            }
        }
        if (cap_rows < T && n_moe_rings_ >= 4u && gpu_moe_ring_[3].mapped) {
            if (try_add_stream_bank(gpu_moe_ring_[3])) {
                cap_rows           = L.stream_banks[L.num_stream_banks - 1u].r1;
                L.active_moe_rings = 3u;
            }
        }
        if (cap_rows < T && n_moe_rings_ >= 3u && gpu_moe_ring_[2].mapped) {
            if (try_add_stream_bank(gpu_moe_ring_[2])) {
                cap_rows           = L.stream_banks[L.num_stream_banks - 1u].r1;
                L.active_moe_rings = 2u;
            }
        }
        if (cap_rows < T) return false;

        for (std::uint32_t bi = 0u; bi < L.num_stream_banks; ++bi) {
            const auto & sb = L.stream_banks[bi];
            if (sb.r0 >= T) break;
            const std::uint32_t b_end = std::min(T, sb.r1);
            for (std::uint32_t r = sb.r0; r < b_end; r += Tc) {
                if (L.num_chunks >= 64u) return false;
                const std::uint32_t cnt = std::min(Tc, b_end - r);
                L.chunks[L.num_chunks++] = LongVideoStreamChunk{
                    r,
                    cnt,
                    make_span(*sb.buf, static_cast<std::size_t>(r - sb.r0) * str_rb, static_cast<std::size_t>(cnt) * str_rb),
                };
            }
        }
        if (L.num_chunks == 0u) return false;

        // 1. ws_branch_buf_: [br_chunk (Tc) | h_post_full (T) | h_res_full (T) | perm (T) | inv_perm (T) | mod (T) | rope (T) | dummy]
        std::size_t off_br = 0u;
        const std::size_t br_c_b = align256(static_cast<std::size_t>(Tc) * C * 2u);
        L.br_chunk      = make_span(ws_branch_buf_, off_br, br_c_b); off_br += br_c_b;
        const std::size_t hp_b = align256(static_cast<std::size_t>(T) * 16u);
        L.h_post_full   = make_span(ws_branch_buf_, off_br, hp_b);   off_br += hp_b;
        const std::size_t hr_b = align256(static_cast<std::size_t>(T) * 64u);
        L.h_res_full    = make_span(ws_branch_buf_, off_br, hr_b);   off_br += hr_b;
        const std::size_t pm_b = align256(static_cast<std::size_t>(T) * 4u);
        L.perm_full     = make_span(ws_branch_buf_, off_br, pm_b);   off_br += pm_b;
        L.inv_perm_full = make_span(ws_branch_buf_, off_br, pm_b);   off_br += pm_b;
        L.mod_full      = make_span(ws_branch_buf_, off_br, pm_b);   off_br += pm_b;
        const std::size_t rp_b = align256(static_cast<std::size_t>(T) * D * 4u);
        L.rope_full     = make_span(ws_branch_buf_, off_br, rp_b);   off_br += rp_b;
        L.dummy_span    = make_span(ws_branch_buf_, off_br, 4096u);  off_br += align256(4096u);
        if (off_br > ws_branch_buf_.size) return false;

        // 2. ws_scratch_bcd_buf_: dedicated chunked ConvRot scratch across all phases
        const std::size_t max_rot_cols = std::max({C, F, Qsz, mid, f_shr, f_mod, static_cast<std::size_t>(hdr_.text_in_channels)});
        const std::size_t rot_c_b      = align256(static_cast<std::size_t>(Tc) * max_rot_cols * 2u);
        if (rot_c_b > ws_scratch_bcd_buf_.size) return false;
        L.rot_x_chunk = make_span(ws_scratch_bcd_buf_, 0u, rot_c_b);

        // 3. ws_scratch_a_buf_, ws_scratch_c_buf_, ws_moe_buf_ chunked capacities
        const std::size_t need_a = std::max({
            align256(static_cast<std::size_t>(Tc) * QKVsz * 2u),
            align256(static_cast<std::size_t>(Tc) * f_shr * 2u) + align256(static_cast<std::size_t>(Tc) * f_mod * 2u),
            align256(static_cast<std::size_t>(Tc) * K * d_head * 2u),
        });
        if (need_a > ws_scratch_a_buf_.size) return false;

        const std::size_t xn_c_b = align256(static_cast<std::size_t>(Tc) * C * 2u);
        if (2u * xn_c_b > ws_scratch_c_buf_.size) return false;
        L.xnorm_chunk     = make_span(ws_scratch_c_buf_, 0u,     xn_c_b);
        L.shared_dn_chunk = make_span(ws_scratch_c_buf_, xn_c_b, xn_c_b);

        const std::size_t need_moe_interm = align256(std::max({
            static_cast<std::size_t>(Tc) * K * f_exp * 2u,
            static_cast<std::size_t>(Tc) * std::max<std::size_t>(tot_exp, 64u) * 4u,
            xn_c_b,
        }));
        if (need_moe_interm > ws_moe_interm_.range) return false;
        L.mod_dn_chunk = make_span(ws_moe_buf_, 0u, xn_c_b);

        // 4. ws_moe_unpack_buf_[0]: Attention [k_full | v_full | g_full | q_full | k_cent | spark_tbl] & Dense [dense_gu]
        std::size_t off_b0 = 0u;
        const std::size_t kv_b = align256(static_cast<std::size_t>(T) * KVsz * 2u);
        const std::size_t g_b  = align256(static_cast<std::size_t>(T) * Hq * 4u);
        const std::size_t q_b  = align256(static_cast<std::size_t>(T) * Qsz * 2u);
        const std::size_t gqa_r = (Hkv > 0u) ? (Hq / Hkv) : 1u;
        const std::size_t bm_q  = std::max<std::size_t>(1u, 64u / std::max<std::size_t>(1u, gqa_r));
        const std::size_t kcnt_b = align256(((static_cast<std::size_t>(T) + 63u) / 64u + 2u) * std::max<std::size_t>(1u, Hkv) * 64u * 4u);
        const std::size_t spkt_b = align256(((std::min<std::size_t>(T, 16384u) + bm_q - 1u) / bm_q + 4u) * std::max<std::size_t>(1u, Hkv) * 512u * 4u);
        L.k_full          = make_span(ws_moe_unpack_buf_[0], off_b0, kv_b);   off_b0 += kv_b;
        L.v_full          = make_span(ws_moe_unpack_buf_[0], off_b0, kv_b);   off_b0 += kv_b;
        L.g_full          = make_span(ws_moe_unpack_buf_[0], off_b0, g_b);    off_b0 += g_b;
        L.q_full          = make_span(ws_moe_unpack_buf_[0], off_b0, q_b);    off_b0 += q_b;
        L.k_cent_full     = make_span(ws_moe_unpack_buf_[0], off_b0, kcnt_b); off_b0 += kcnt_b;
        L.spark_tbl_chunk = make_span(ws_moe_unpack_buf_[0], off_b0, spkt_b); off_b0 += spkt_b;
        if (off_b0 > ws_moe_unpack_buf_[0].size) return false;

        const std::size_t dgu_full_b  = align256(static_cast<std::size_t>(T) * F * 2u);
        const std::size_t dgu_chunk_b = align256(static_cast<std::size_t>(Tc) * F * 2u);
        if (dgu_full_b <= ws_moe_unpack_buf_[0].size) {
            L.full_dense_gu = true;
            L.dense_gu_span = make_span(ws_moe_unpack_buf_[0], 0u, dgu_full_b);
        } else if (dgu_chunk_b <= ws_moe_unpack_buf_[0].size) {
            L.full_dense_gu = false;
            L.dense_gu_span = make_span(ws_moe_unpack_buf_[0], 0u, dgu_chunk_b);
        } else {
            return false;
        }

        // 5. ws_moe_unpack_buf_[1]: Attention [attn_out_full | kTrkAttnQkv | kTrkAttnPrj] & MoE [split_full | heads_out_full]
        std::size_t off_b1_a = 0u;
        const std::size_t aout_b   = align256(static_cast<std::size_t>(T) * Qsz * 2u);
        const std::size_t qkv_i8_b = align256(std::max<std::size_t>(256u, static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * QKVsz * C));
        const std::size_t qkv_sc_b = align256(std::max<std::size_t>(256u, static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * QKVsz * 4u));
        const std::size_t prj_i8_b = align256(std::max<std::size_t>(256u, static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * C * Qsz));
        const std::size_t prj_sc_b = align256(std::max<std::size_t>(256u, static_cast<std::size_t>(MAGI2_NUM_MODALITIES) * C * 4u));
        L.attn_out_full = make_span(ws_moe_unpack_buf_[1], off_b1_a, aout_b);   off_b1_a += aout_b;
        L.attn_qkv_i8   = make_span(ws_moe_unpack_buf_[1], off_b1_a, qkv_i8_b); off_b1_a += qkv_i8_b;
        L.attn_qkv_sc   = make_span(ws_moe_unpack_buf_[1], off_b1_a, qkv_sc_b); off_b1_a += qkv_sc_b;
        L.attn_prj_i8   = make_span(ws_moe_unpack_buf_[1], off_b1_a, prj_i8_b); off_b1_a += prj_i8_b;
        L.attn_prj_sc   = make_span(ws_moe_unpack_buf_[1], off_b1_a, prj_sc_b); off_b1_a += prj_sc_b;
        if (off_b1_a > ws_moe_unpack_buf_[1].size) return false;

        const std::size_t sp_full_b = align256(static_cast<std::size_t>(T) * mid * 2u);
        if (2u * sp_full_b > ws_moe_unpack_buf_[1].size) return false;
        L.split_full     = make_span(ws_moe_unpack_buf_[1], 0u,        sp_full_b);
        L.heads_out_full = make_span(ws_moe_unpack_buf_[1], sp_full_b, sp_full_b);

        // 6. Wire chunk buffers & HOST_CACHED full-sequence router eids/probs
        const std::size_t max_half_c = (static_cast<std::size_t>(Tc) / 2u) + 64u;
        const std::size_t cap_wire_c = is_tp2()
            ? (align256(((max_half_c * C + 31u) / 32u) * 36u) + 512u)
            : 0u;
        if (is_tp2()) {
            if (3u * cap_wire_c > ws_tp_wire_buf_.size) return false;
            L.wire_tx_chunk    = make_span(ws_tp_wire_buf_, 0u,              cap_wire_c);
            L.wire_rx_chunk    = make_span(ws_tp_wire_buf_, cap_wire_c,      cap_wire_c);
            L.wire_rx_ag_chunk = make_span(ws_tp_wire_buf_, 2u * cap_wire_c, cap_wire_c);
        } else {
            L.wire_tx_chunk    = make_span(ws_scratch_a_buf_, 0u, 256u);
            L.wire_rx_chunk    = make_span(ws_scratch_a_buf_, 0u, 256u);
            L.wire_rx_ag_chunk = make_span(ws_scratch_a_buf_, 0u, 256u);
        }

        const std::size_t rtr_b = align256(static_cast<std::size_t>(T) * H * K * 4u);
        if (ws_tp_wire_buf_.mapped && (3u * cap_wire_c + 2u * rtr_b) <= ws_tp_wire_buf_.size) {
            L.router_eids_full  = make_span(ws_tp_wire_buf_, 3u * cap_wire_c,         rtr_b);
            L.router_probs_full = make_span(ws_tp_wire_buf_, 3u * cap_wire_c + rtr_b, rtr_b);
        } else if (ws_host_rb_buf_.mapped && (2u * rtr_b + ws_pa_rb_.range) <= ws_host_rb_buf_.size) {
            L.router_eids_full  = make_span(ws_host_rb_buf_, 0u,    rtr_b);
            L.router_probs_full = make_span(ws_host_rb_buf_, rtr_b, rtr_b);
        } else if ((2u * sp_full_b + 2u * rtr_b) <= ws_moe_unpack_buf_[1].size) {
            L.router_eids_full  = make_span(ws_moe_unpack_buf_[1], 2u * sp_full_b,         rtr_b);
            L.router_probs_full = make_span(ws_moe_unpack_buf_[1], 2u * sp_full_b + rtr_b, rtr_b);
        } else {
            return false;
        }
        return true;
    }

    bool can_use_long_video_gpu(std::uint32_t T, LongVideoWorkspaceLayout * out_l = nullptr) const noexcept {
        LongVideoWorkspaceLayout tmp{};
        const bool ok = compute_long_video_layout(T, tmp);
        if (ok && out_l) *out_l = tmp;
        return ok;
    }

    std::uint32_t max_long_video_tokens() const noexcept {
        if (!vk_ctx_.is_ready() || !use_v3_gpu() || !streams_v3_bf16() || ws_cap_tokens_ < 128u) {
            return 0u;
        }
        std::uint32_t lo = ws_cap_tokens_;
        std::uint32_t hi = 131072u;
        while (lo < hi) {
            const std::uint32_t mid_t = lo + ((hi - lo + 1u) >> 1u);
            if (mid_t <= ws_cap_tokens_ || can_use_long_video_gpu(mid_t)) {
                lo = mid_t;
            } else {
                hi = mid_t - 1u;
            }
        }
        return lo;
    }

    std::uint16_t * long_video_stream_row_bf16_ptr(const LongVideoWorkspaceLayout & L, std::uint32_t sr) const noexcept {
        const std::size_t W = static_cast<std::size_t>(hdr_.num_streams) * hdr_.hidden_size;
        for (std::uint32_t bi = 0u; bi < L.num_stream_banks; ++bi) {
            const auto & sb = L.stream_banks[bi];
            if (sr >= sb.r0 && sr < sb.r1 && sb.buf && sb.buf->mapped) {
                return reinterpret_cast<std::uint16_t *>(sb.buf->mapped) + static_cast<std::size_t>(sr - sb.r0) * W;
            }
        }
        return nullptr;
    }

    bool run_long_video_pre_adapter_gpu(
        const LongVideoWorkspaceLayout &  L,
        const float *                     x_seq,
        const float *                     time_seq,
        std::uint32_t                     time_dim,
        const std::vector<std::uint32_t> & seq_to_text_idx,
        const ForwardContext &            out_ctx,
        std::uint64_t                     sig,
        std::uint32_t                     n_vid,
        std::uint32_t                     n_aud,
        std::uint32_t                     n_text,
        const TensorView &                vw,
        const TensorView &                vb,
        const TensorView &                aw,
        const TensorView &                ab
    ) noexcept {
        const std::uint32_t total = L.T;
        const std::uint32_t W     = hdr_.num_streams * hdr_.hidden_size;
        if (L.active_moe_rings < n_moe_rings_) {
            if (!moe_prefetcher_.wait()) return false;
            if (prefetched_moe_entry_rings_ > L.active_moe_rings) {
                prefetched_moe_entry_layer_ = UINT32_MAX;
                prefetched_moe_entry_rings_ = 0u;
                for (auto & s : prefetched_moe_entry_seq_) s = 0u;
            }
        }
        if (ws_long_ctx_uploaded_sig_ != sig) {
            std::memcpy(L.perm_full.ptr,     out_ctx.perm.data(),       static_cast<std::size_t>(total) * sizeof(std::int32_t));
            std::memcpy(L.inv_perm_full.ptr, out_ctx.inv_perm.data(),   static_cast<std::size_t>(total) * sizeof(std::int32_t));
            std::memcpy(L.mod_full.ptr,      out_ctx.mod_sorted.data(), static_cast<std::size_t>(total) * sizeof(std::int32_t));
            std::memcpy(L.rope_full.ptr,     out_ctx.rope_seq.data(),   static_cast<std::size_t>(total) * hdr_.head_dim * sizeof(float));
            ws_long_ctx_uploaded_sig_ = sig;
            ws_ctx_uploaded_sig_      = 0ull;
        }
        const std::size_t x_bytes    = align256(static_cast<std::size_t>(total) * 64u * sizeof(float));
        const std::size_t time_bytes = align256(static_cast<std::size_t>(total) * time_dim * sizeof(float));
        const std::size_t tidx_bytes = align256(static_cast<std::size_t>(std::max(total, 1u)) * sizeof(std::uint32_t));
        std::memcpy(ws_scratch_a_.ptr, x_seq, static_cast<std::size_t>(total) * 64u * sizeof(float));
        if (time_dim > 0u) {
            std::memcpy(ws_scratch_a_.ptr + x_bytes, time_seq, static_cast<std::size_t>(total) * time_dim * sizeof(float));
        }
        if (n_text > 0u) {
            std::memcpy(ws_scratch_a_.ptr + x_bytes + time_bytes, seq_to_text_idx.data(),
                        static_cast<std::size_t>(total) * sizeof(std::uint32_t));
        }
        const BufferSpan xt_span         = sub_span_bytes(ws_scratch_a_, 0u, x_bytes + std::max<std::size_t>(time_bytes, 256u));
        const BufferSpan tidx_span       = sub_span_bytes(ws_scratch_a_, x_bytes + time_bytes, tidx_bytes);
        const std::uint32_t time_u32_off = static_cast<std::uint32_t>(x_bytes >> 2u);
        const std::uint32_t col_blks     = W >> 5u;
        const std::size_t   str_rb       = static_cast<std::size_t>(W) * 2u;

        auto record_pa_mod_multibank = [&](std::uint32_t sr0, std::uint32_t cnt, std::uint32_t in_ch,
                                           const BufferSpan & w_or_txt, const BufferSpan & b_or_tidx) -> bool {
            if (cnt == 0u) return true;
            const std::uint32_t sr1 = sr0 + cnt;
            for (std::uint32_t bi = 0u; bi < L.num_stream_banks; ++bi) {
                const auto & sb = L.stream_banks[bi];
                const std::uint32_t lo = std::max(sr0, sb.r0);
                const std::uint32_t hi = std::min(sr1, std::min(sb.r1, total));
                if (lo >= hi) continue;
                const std::uint32_t sub_cnt = hi - lo;
                const BufferSpan dst_sp  = make_span(*sb.buf, static_cast<std::size_t>(lo - sb.r0) * str_rb,
                                                     static_cast<std::size_t>(sub_cnt) * str_rb);
                const BufferSpan perm_sp = sub_span_rows(L.perm_full, lo, sub_cnt, 4u);
                BufferSpan pspans[6] = {xt_span, w_or_txt, dst_sp, L.dummy_span, b_or_tidx, perm_sp};
                PushV3Util ppc{};
                ppc.op_mode        = 7u;
                ppc.rows_or_tokens = sub_cnt;
                ppc.cols_or_dim    = W;
                ppc.param_a        = 0u;
                ppc.param_b        = (in_ch & 0xFFu) | ((time_dim & 0xFFu) << 8u);
                ppc.param_c        = time_u32_off;
                std::uint32_t gx = 0u, gy = 0u;
                split_wg_2d(((sub_cnt + 15u) >> 4u) * col_blks, gx, gy);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, pspans, 6u, &ppc, sizeof(ppc), gx, gy, 1u, false)) {
                    return false;
                }
            }
            return true;
        };

        return vk_ctx_.begin_batch() &&
               record_pa_mod_multibank(0u,            n_vid,  hdr_.video_in_channels, vw.gpu_span,    vb.gpu_span) &&
               record_pa_mod_multibank(n_vid,         n_aud,  hdr_.audio_in_channels, aw.gpu_span,    ab.gpu_span) &&
               record_pa_mod_multibank(n_vid + n_aud, n_text, 0u,                     ws_moe_interm_, tidx_span) &&
               vk_ctx_.submit_and_wait();
    }

    bool run_long_video_post_adapter_gpu(
        const LongVideoWorkspaceLayout & L,
        const ForwardContext &           ctx,
        const std::int32_t *             mod_seq_opt,
        const TensorView &               fv,
        const TensorView &               fa,
        std::vector<float> &             out_velocity
    ) noexcept {
        const std::uint32_t T       = L.T;
        const std::uint32_t W       = hdr_.num_streams * hdr_.hidden_size;
        const std::uint32_t vc      = hdr_.video_in_channels;
        const std::uint32_t ac      = hdr_.audio_in_channels;
        const std::uint32_t out_dim = std::max(vc, ac);
        const std::size_t   row_w_b = static_cast<std::size_t>(W) * sizeof(float);
        const std::size_t   str_rb  = static_cast<std::size_t>(W) * 2u;

        std::uint32_t chunk = static_cast<std::uint32_t>(ws_scratch_a_.range / row_w_b);
        if (chunk > 2048u) chunk = 2048u;
        if (chunk >= 64u) chunk &= ~63u;
        const std::size_t vid_b   = align256(static_cast<std::size_t>(std::max(chunk, 1u)) * vc * sizeof(float));
        const std::size_t aud_b   = align256(static_cast<std::size_t>(std::max(chunk, 1u)) * ac * sizeof(float));
        const std::size_t idp_b   = align256(static_cast<std::size_t>(std::max(chunk, 1u)) * sizeof(std::int32_t));
        if (chunk == 0u || (vid_b + aud_b) > ws_moe_interm_.range || idp_b > L.rot_x_chunk.range) {
            return false;
        }
        auto * id_perm_ptr = reinterpret_cast<std::int32_t *>(L.rot_x_chunk.ptr);
        for (std::uint32_t i = 0u; i < chunk; ++i) id_perm_ptr[i] = static_cast<std::int32_t>(i);
        const BufferSpan id_perm_span = sub_span_bytes(L.rot_x_chunk, 0u, idp_b);

        const BufferSpan & pa_base = ((vid_b + aud_b) <= ws_pa_rb_.range && ws_pa_rb_.ptr) ? ws_pa_rb_ : ws_moe_interm_;
        const BufferSpan vid_span{pa_base.buffer, pa_base.offset, vid_b, pa_base.ptr};
        const BufferSpan aud_span{pa_base.buffer, pa_base.offset + vid_b, aud_b, pa_base.ptr + vid_b};

        for (std::uint32_t bi = 0u; bi < L.num_stream_banks; ++bi) {
            const auto & sb = L.stream_banks[bi];
            if (sb.r0 >= T) break;
            const std::uint32_t b_end = std::min(T, sb.r1);
            for (std::uint32_t sr0 = sb.r0; sr0 < b_end; sr0 += chunk) {
                const std::uint32_t cnt      = std::min(chunk, b_end - sr0);
                const BufferSpan str_sub     = make_span(*sb.buf, static_cast<std::size_t>(sr0 - sb.r0) * str_rb,
                                                         static_cast<std::size_t>(cnt) * str_rb);
                const BufferSpan norm_span   = sub_span_bytes(ws_scratch_a_, 0u, static_cast<std::size_t>(cnt) * row_w_b);
                BufferSpan c_spans[6]        = {str_sub, L.dummy_span, norm_span, L.dummy_span, id_perm_span, L.dummy_span};
                PushV3Util cpc{};
                cpc.op_mode        = 3u;
                cpc.rows_or_tokens = cnt;
                cpc.cols_or_dim    = W;
                cpc.param_a        = 0u;
                cpc.param_e        = 1u;
                std::uint32_t gx = 0u, gy = 0u;
                split_wg_2d(cnt, gx, gy);
                if (!vk_ctx_.begin_batch() ||
                    !vk_ctx_.record_dispatch(kPipeV3Comm, c_spans, 6u, &cpc, sizeof(cpc), gx, gy, 1u, false) ||
                    !record_v3_linear(fv, nullptr, vc, W, cnt, 1u, norm_span, vid_span, 0u, false, false, false, true) ||
                    !record_v3_linear(fa, nullptr, ac, W, cnt, 1u, norm_span, aud_span, 0u, false, false, false, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
                const auto * vp = reinterpret_cast<const float *>(vid_span.ptr);
                const auto * ap = reinterpret_cast<const float *>(aud_span.ptr);
                for (std::uint32_t i = 0u; i < cnt; ++i) {
                    const std::uint32_t sr    = sr0 + i;
                    const std::uint32_t seq_r = static_cast<std::uint32_t>(ctx.perm[sr]);
                    const std::int32_t  m     = mod_seq_opt ? mod_seq_opt[seq_r] : ctx.mod_sorted[sr];
                    float * dst = out_velocity.data() + static_cast<std::size_t>(seq_r) * out_dim;
                    if (m == MAGI2_MOD_VIDEO) {
                        std::memcpy(dst, vp + static_cast<std::size_t>(i) * vc, vc * sizeof(float));
                    } else if (m == MAGI2_MOD_AUDIO) {
                        std::memcpy(dst, ap + static_cast<std::size_t>(i) * ac, ac * sizeof(float));
                    }
                }
            }
        }
        return true;
    }

    template <typename FnComputeSubSlice>
    bool run_long_chunk_sp_allreduce(
        const LongVideoWorkspaceLayout & L,
        const LongVideoStreamChunk &     ch,
        std::uint32_t                    num_modality,
        std::uint32_t                    vid_rows,
        bool                             is_q4,
        bool                             is_tr2,
        V5TransitionProfile &            prof,
        FnComputeSubSlice &&             fn_compute
    ) noexcept {
        const std::uint32_t sr0    = ch.sr0;
        const std::uint32_t cnt    = ch.cnt;
        if (cnt == 0u) return true;
        const std::uint32_t C      = hdr_.hidden_size;
        const std::uint32_t W      = hdr_.num_streams * C;
        const std::size_t   br_rb  = static_cast<std::size_t>(C) * 2u;
        const std::size_t   str_rb = static_cast<std::size_t>(W) * 2u;
        const BufferSpan    br_cur = sub_span_rows(L.br_chunk, 0u, cnt, br_rb);

        if (!is_tp2()) {
            return vk_ctx_.begin_batch() &&
                   fn_compute(0u, cnt, false) &&
                   record_v3_mhc_slice(1u, sr0, cnt, C, num_modality, ch.str_span, nullptr, nullptr, br_cur, 1u | 2u, true) &&
                   vk_ctx_.submit_and_wait();
        }

        // Lossless BF16/F32 wire or tiny-chunk synchronous Ring All-Reduce path
        const bool can_async_qwire =
            (tp_comm_.begin_async_asym != nullptr && tp_comm_.wait_async != nullptr) &&
            (tp_comm_.wire_dtype == MAGI2_DTYPE_Q8_0 ||
             tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0 ||
             tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_HYBRID) &&
            (cnt >= 64u);

        if (!can_async_qwire) {
            if (!tp_comm_.exchange) return false;
            const std::uint32_t total_blocks = (cnt * C) >> 5u;
            const std::uint32_t half_blocks  = total_blocks >> 1u;
            const std::uint32_t half_u32     = half_blocks * 16u;
            const std::uint32_t own_u32      = (hdr_.tp_rank == 0u) ? 0u : half_u32;
            const std::uint32_t send_u32     = (hdr_.tp_rank == 0u) ? half_u32 : 0u;

            if (tp_comm_.wire_dtype == MAGI2_DTYPE_BF16 || tp_comm_.wire_dtype == MAGI2_DTYPE_F32) {
                const std::size_t pkt_bytes = static_cast<std::size_t>(half_u32) * sizeof(std::uint32_t);
                const BufferSpan & rx_base = (L.wire_rx_chunk.range >= pkt_bytes) ? L.wire_rx_chunk : L.xnorm_chunk;
                if (rx_base.range < pkt_bytes) return false;
                const BufferSpan bf16_rx = sub_span_bytes(rx_base, 0u, pkt_bytes);
                if (!vk_ctx_.begin_batch() || !fn_compute(0u, cnt, false) || !vk_ctx_.submit_and_wait()) {
                    return false;
                }
                if (!tp_comm_.exchange(tp_comm_.user, br_cur.ptr + send_u32 * 4u, bf16_rx.ptr, pkt_bytes)) {
                    return false;
                }
                BufferSpan sum_spans[6] = {bf16_rx, br_cur, br_cur, ws_dummy_, ws_inv_perm_, ws_mod_};
                PushV3Util spc{};
                spc.op_mode        = 2u;
                spc.rows_or_tokens = half_u32;
                spc.param_a        = own_u32;
                std::uint32_t sgx = 0u, sgy = 0u;
                split_wg_2d((half_u32 + 255u) >> 8u, sgx, sgy);
                if (!vk_ctx_.begin_batch() ||
                    !vk_ctx_.record_dispatch(kPipeV3Comm, sum_spans, 6u, &spc, sizeof(spc), sgx, sgy, 1u, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
                if (!tp_comm_.exchange(tp_comm_.user, br_cur.ptr + own_u32 * 4u, br_cur.ptr + send_u32 * 4u, pkt_bytes)) {
                    return false;
                }
                return vk_ctx_.begin_batch() &&
                       record_v3_mhc_slice(1u, sr0, cnt, C, num_modality, ch.str_span, nullptr, nullptr, br_cur, 1u | 2u, false) &&
                       vk_ctx_.submit_and_wait();
            }

            const bool eff_q4 = is_q4 || (tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0);
            const std::uint32_t q_flag = (eff_q4 && ((half_blocks & 3u) == 0u)) ? wire_q_flag(true, C) : (eff_q4 ? 1u : 0u);
            auto half_q4_blks = [&](std::uint32_t u32_off) -> std::uint32_t {
                if (!eff_q4) return 0u;
                const std::uint64_t start_el = static_cast<std::uint64_t>(sr0) * C + static_cast<std::uint64_t>(u32_off) * 2ull;
                const std::uint64_t vid_el   = static_cast<std::uint64_t>(vid_rows) * C;
                if (start_el >= vid_el) return 0u;
                const std::uint64_t avail_el = std::min<std::uint64_t>(static_cast<std::uint64_t>(half_blocks) * 32ull, vid_el - start_el);
                return static_cast<std::uint32_t>((avail_el >> 5u) & ~3ull);
            };
            const std::uint32_t q4_send  = half_q4_blks(send_u32);
            const std::uint32_t q4_own   = half_q4_blks(own_u32);
            const std::size_t   pkt_send = static_cast<std::size_t>(wire_u32_count(half_blocks, q4_send, q_flag)) * 4u;
            const std::size_t   pkt_own  = static_cast<std::size_t>(wire_u32_count(half_blocks, q4_own,  q_flag)) * 4u;
            if (pkt_send != pkt_own) {
                // Fallback to uniform Q8_0 on boundary mini-chunks (<64 rows) so symmetric exchange size matches
                const std::size_t pkt_q8 = static_cast<std::size_t>(half_blocks) * 36u;
                std::uint32_t bgx = 0u, bgy = 0u;
                split_wg_2d((half_blocks + 31u) >> 5u, bgx, bgy);
                if (!vk_ctx_.begin_batch() || !fn_compute(0u, cnt, false) ||
                    !record_v10_wire_encode_slice(br_cur, half_blocks, send_u32, 0u, 0u, 0u, true) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
                if (!tp_comm_.exchange(tp_comm_.user, ws_wire_tx_.ptr, ws_wire_rx_.ptr, pkt_q8)) return false;
                BufferSpan rs_spans[6] = {ws_wire_rx_, br_cur, br_cur, ws_wire_tx_, ws_inv_perm_, ws_mod_};
                PushV3Util rpc{};
                rpc.op_mode = 1u; rpc.rows_or_tokens = half_blocks; rpc.param_a = own_u32; rpc.param_b = 1u; rpc.param_c = 1u;
                if (!vk_ctx_.begin_batch() ||
                    !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx, bgy, 1u, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
                if (!tp_comm_.exchange(tp_comm_.user, ws_wire_tx_.ptr, ws_wire_rx_ag_.ptr, pkt_q8)) return false;
                return vk_ctx_.begin_batch() &&
                       record_v10_wire_decode_slice(br_cur, half_blocks, send_u32, 0u, 0u, 0u, false) &&
                       record_v3_mhc_slice(1u, sr0, cnt, C, num_modality, ch.str_span, nullptr, nullptr, br_cur, 1u | 2u, true) &&
                       vk_ctx_.submit_and_wait();
            }
            std::uint32_t bgx = 0u, bgy = 0u;
            split_wg_2d((half_blocks + 31u) >> 5u, bgx, bgy);
            if (!vk_ctx_.begin_batch() || !fn_compute(0u, cnt, false) ||
                !record_v10_wire_encode_slice(br_cur, half_blocks, send_u32, 0u, q4_send, q_flag, true) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
            if (!tp_comm_.exchange(tp_comm_.user, ws_wire_tx_.ptr, ws_wire_rx_.ptr, pkt_send)) return false;
            BufferSpan rs_spans[6] = {ws_wire_rx_, br_cur, br_cur, ws_wire_tx_, ws_inv_perm_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode = 1u; rpc.rows_or_tokens = half_blocks; rpc.param_a = own_u32;
            rpc.param_b = 1u; rpc.param_c = 1u; rpc.param_d = q4_own; rpc.param_e = q_flag;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx, bgy, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
            if (!tp_comm_.exchange(tp_comm_.user, ws_wire_tx_.ptr, ws_wire_rx_ag_.ptr, pkt_own)) return false;
            return vk_ctx_.begin_batch() &&
                   record_v10_wire_decode_slice(br_cur, half_blocks, send_u32, 0u, q4_send, q_flag, false) &&
                   record_v3_mhc_slice(1u, sr0, cnt, C, num_modality, ch.str_span, nullptr, nullptr, br_cur, 1u | 2u, true) &&
                   vk_ctx_.submit_and_wait();
        }

        // Fast Overlapped 50/50 SP+TP Full-Duplex Async Transition:
        // Hides Own-Half GPU compute inside 1GbE RS TCP and Own-Half mHC.post inside 1GbE AG TCP!
        std::uint32_t c_0 = ((cnt / 2u) + 31u) & ~31u;
        if (c_0 == 0u || c_0 >= cnt) c_0 = cnt / 2u;
        const std::uint32_t c_1   = cnt - c_0;
        const bool          rank0 = (hdr_.tp_rank == 0u);

        const std::uint32_t own_off  = rank0 ? 0u  : c_0;
        const std::uint32_t own_cnt  = rank0 ? c_0 : c_1;
        const std::uint32_t peer_off = rank0 ? c_0 : 0u;
        const std::uint32_t peer_cnt = rank0 ? c_1 : c_0;

        const bool eff_q4          = is_q4 || (tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0);
        const std::uint32_t q_flag = wire_q_flag(eff_q4, C);
        auto calc_half_q4 = [&](std::uint32_t sub_off, std::uint32_t sub_cnt) noexcept -> std::uint32_t {
            if (!eff_q4) return 0u;
            const std::uint32_t g_r0 = sr0 + sub_off;
            const std::uint32_t v_r  = (g_r0 < vid_rows) ? std::min(sub_cnt, vid_rows - g_r0) : 0u;
            return ((v_r * C) >> 5u) & ~3u;
        };
        const std::uint32_t blk_own  = (own_cnt * C) >> 5u;
        const std::uint32_t blk_peer = (peer_cnt * C) >> 5u;
        const std::uint32_t q4_own   = calc_half_q4(own_off,  own_cnt);
        const std::uint32_t q4_peer  = calc_half_q4(peer_off, peer_cnt);
        const std::size_t   pkt_own  = static_cast<std::size_t>(wire_u32_count(blk_own,  q4_own,  q_flag)) * 4u;
        const std::size_t   pkt_peer = static_cast<std::size_t>(wire_u32_count(blk_peer, q4_peer, q_flag)) * 4u;

        const BufferSpan br_own   = sub_span_rows(L.br_chunk,  own_off,  own_cnt,  br_rb);
        const BufferSpan br_peer  = sub_span_rows(L.br_chunk,  peer_off, peer_cnt, br_rb);
        const BufferSpan str_own  = sub_span_rows(ch.str_span, own_off,  own_cnt,  str_rb);
        const BufferSpan str_peer = sub_span_rows(ch.str_span, peer_off, peer_cnt, str_rb);

        // 1) Compute Peer-Half + Wire Encode -> launch async RS TCP
        const auto t_pre0 = std::chrono::steady_clock::now();
        if (!vk_ctx_.begin_batch() ||
            !fn_compute(peer_off, peer_cnt, false) ||
            !record_v10_wire_encode_slice(br_peer, blk_peer, 0u, 0u, q4_peer, q_flag, true) ||
            !vk_ctx_.submit_and_wait()) {
            return false;
        }
        const auto t_pre1 = std::chrono::steady_clock::now();
        errno = 0;
        if (!tp_comm_.begin_async_asym(tp_comm_.user, ws_wire_tx_.ptr, pkt_peer, ws_wire_rx_.ptr, pkt_own)) {
            std::snprintf(last_err_, sizeof(last_err_), "lv_rs_begin_failed(errno=%d)", errno);
            return false;
        }

        // 2) Compute Own-Half on GPU IN PARALLEL with 1GbE RS TCP!
        const auto t_rs0 = std::chrono::steady_clock::now();
        const bool rs_gpu_ok = vk_ctx_.begin_batch() && fn_compute(own_off, own_cnt, false) && vk_ctx_.submit_and_wait();
        const auto t_rs1 = std::chrono::steady_clock::now();
        errno = 0;
        const bool rs_net_ok = tp_comm_.wait_async(tp_comm_.user);
        const auto t_rs2 = std::chrono::steady_clock::now();
        const auto rs_gpu_us  = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>((t_pre1 - t_pre0) + (t_rs1 - t_rs0)).count());
        const auto rs_wait_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_rs2 - t_rs1).count());
        if (is_tr2) {
            prof.tr2_rs_gpu_us  += rs_gpu_us;
            prof.tr2_rs_wait_us += rs_wait_us;
        } else {
            prof.tr1_rs_gpu_us  += rs_gpu_us;
            prof.tr1_rs_wait_us += rs_wait_us;
        }
        if (!rs_gpu_ok || !rs_net_ok) {
            if (!rs_net_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "lv_rs_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        // 3) RS_Sum + Re-Encode(Own-Half) -> launch async AG TCP
        std::uint32_t bgx_own = 0u, bgy_own = 0u;
        split_wg_2d((blk_own + 31u) >> 5u, bgx_own, bgy_own);
        {
            BufferSpan rs_spans[6] = {ws_wire_rx_, br_own, br_own, ws_wire_tx_, ws_inv_perm_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 1u;
            rpc.rows_or_tokens = blk_own;
            rpc.param_a        = 0u;
            rpc.param_b        = 1u;
            rpc.param_c        = 1u;
            rpc.param_d        = q4_own;
            rpc.param_e        = q_flag;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx_own, bgy_own, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }
        errno = 0;
        if (!tp_comm_.begin_async_asym(tp_comm_.user, ws_wire_tx_.ptr, pkt_own, ws_wire_rx_ag_.ptr, pkt_peer)) {
            std::snprintf(last_err_, sizeof(last_err_), "lv_ag_begin_failed(errno=%d)", errno);
            return false;
        }

        // 4) Run mHC.post(Own-Half) IN PARALLEL with 1GbE AG TCP!
        const auto t_ag0 = std::chrono::steady_clock::now();
        const bool ag_gpu_ok = vk_ctx_.begin_batch() &&
                               record_v3_mhc_slice(1u, sr0 + own_off, own_cnt, C, num_modality, str_own, nullptr, nullptr, br_own, 1u | 2u, false) &&
                               vk_ctx_.submit_and_wait();
        const auto t_ag1 = std::chrono::steady_clock::now();
        errno = 0;
        const bool ag_net_ok = tp_comm_.wait_async(tp_comm_.user);
        const auto t_ag2 = std::chrono::steady_clock::now();
        if (!ag_gpu_ok || !ag_net_ok) {
            if (!ag_net_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "lv_ag_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        // 5) AG_Decode + mHC.post(Peer-Half)
        const auto t_ag3 = std::chrono::steady_clock::now();
        const bool post_ok = vk_ctx_.begin_batch() &&
                             record_v10_wire_decode_slice(br_peer, blk_peer, 0u, 0u, q4_peer, q_flag, false) &&
                             record_v3_mhc_slice(1u, sr0 + peer_off, peer_cnt, C, num_modality, str_peer, nullptr, nullptr, br_peer, 1u | 2u, true) &&
                             vk_ctx_.submit_and_wait();
        const auto t_ag4 = std::chrono::steady_clock::now();
        const auto ag_gpu_us  = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>((t_ag1 - t_ag0) + (t_ag4 - t_ag3)).count());
        const auto ag_wait_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_ag2 - t_ag1).count());
        if (is_tr2) {
            prof.tr2_ag_gpu_us  += ag_gpu_us;
            prof.tr2_ag_wait_us += ag_wait_us;
        } else {
            prof.tr1_ag_gpu_us  += ag_gpu_us;
            prof.tr1_ag_wait_us += ag_wait_us;
        }
        return post_ok;
    }

    bool run_long_video_attention_block(
        const LongVideoWorkspaceLayout & L,
        std::uint32_t                    layer_idx,
        std::uint32_t                    num_modality,
        bool                             is_moe,
        const ForwardContext &           ctx,
        V5TransitionProfile &            prof
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_a_w = find_tensor(lpfx + "mhc_attn.proj.weight");
        const TensorView * mhc_a_b = find_tensor(lpfx + "mhc_attn.bias");
        const std::string pfx = lpfx + "attention.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * lin_g = find_tensor(pfx + "linear_g.weight");
        const TensorView * qkv_w = find_tensor(pfx + "linear_qkv.weight");
        const TensorView * prj_w = find_tensor(pfx + "linear_proj.weight");
        const TensorView * q_n   = find_tensor(pfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(pfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(pfx + "sinks");
        if (!mhc_a_w || !mhc_a_b || !pre_n || !lin_g || !qkv_w || !prj_w || !q_n || !k_n || !snk_t) return false;

        const std::uint32_t T         = L.T;
        const std::uint32_t C         = hdr_.hidden_size;
        const std::uint32_t Hq        = hdr_.num_heads_q;
        const std::uint32_t Hkv       = hdr_.num_heads_kv;
        const std::uint32_t D         = hdr_.head_dim;
        const std::uint32_t Qsz       = Hq * D;
        const std::uint32_t QKVsz     = Qsz + 2u * (Hkv * D);
        const std::uint32_t g_hq      = global_num_heads_q();
        const std::uint32_t rope_dim  = (g_hq > 0u && (C % g_hq) == 0u) ? (C / g_hq) : D;
        const std::uint32_t rope_half = rope_dim >> 1u;
        const std::uint32_t slot_wgs  = (Hq + 2u * Hkv + 3u) >> 2u;

        ws_trk_i8_[kTrkAttnQkv] = L.attn_qkv_i8;
        ws_trk_sc_[kTrkAttnQkv] = L.attn_qkv_sc;
        ws_trk_i8_[kTrkAttnPrj] = L.attn_prj_i8;
        ws_trk_sc_[kTrkAttnPrj] = L.attn_prj_sc;

        const bool lg_rot  = (lin_g->meta.dtype == MAGI2_DTYPE_W3A8 || lin_g->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool qkv_rot = (qkv_w->meta.dtype == MAGI2_DTYPE_W3A8 || qkv_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool prj_rot = (prj_w->meta.dtype == MAGI2_DTYPE_W3A8 || prj_w->meta.dtype == MAGI2_DTYPE_W4_INT8);

        if (!vk_ctx_.begin_batch() ||
            (qkv_rot && !record_v3_unpack_trunk(*qkv_w, QKVsz, C, num_modality, kTrkAttnQkv, false)) ||
            (prj_rot && !record_v3_unpack_trunk(*prj_w, C,   Qsz, num_modality, kTrkAttnPrj, false)) ||
            !vk_ctx_.submit_and_wait()) {
            return false;
        }

        // Phase 1: Chunked mHC.pre + PreNorm + QKV + Attention Pass 0 -> full-sequence Q, K, V, Gate in bank[0]
        for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
            const auto & ch = L.chunks[ci];
            const std::uint32_t sr0 = ch.sr0;
            const std::uint32_t cnt = ch.cnt;
            const BufferSpan br_sl  = sub_span_rows(L.br_chunk,    0u,  cnt, static_cast<std::size_t>(C) * 2u);
            const BufferSpan xn_sl  = sub_span_rows(L.xnorm_chunk, 0u,  cnt, static_cast<std::size_t>(C) * 2u);
            const BufferSpan g_sl   = sub_span_rows(L.g_full,      sr0, cnt, static_cast<std::size_t>(Hq) * 4u);
            const BufferSpan qkv_sl = sub_span_rows(ws_scratch_a_, 0u,  cnt, static_cast<std::size_t>(QKVsz) * 2u);

            if (!vk_ctx_.begin_batch() ||
                !record_v3_mhc_slice(0u, sr0, cnt, C, num_modality, ch.str_span, mhc_a_w, mhc_a_b, br_sl, 1u | 2u, false)) {
                return false;
            }
            if (qkv_rot && !lg_rot && ((C & 255u) == 0u)) {
                const BufferSpan unrot_sl = sub_span_rows(L.rot_x_chunk, 0u, cnt, static_cast<std::size_t>(C) * 2u);
                if (!record_v3_mhc_slice(3u, sr0, cnt, C, num_modality, br_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u | 16u, true, &unrot_sl) ||
                    !record_v3_linear_slice(*lin_g, nullptr, Hq, C, sr0, cnt, num_modality, unrot_sl, g_sl, 0u, true, false, false, true, false, 0u, false, kTrkAux) ||
                    !record_v3_linear_slice(*qkv_w, nullptr, QKVsz, C, sr0, cnt, num_modality, xn_sl, qkv_sl, 0u, true, true, true, false, true, 0u, true, kTrkAttnQkv)) {
                    return false;
                }
            } else {
                if (!record_v3_mhc_slice(2u, sr0, cnt, C, num_modality, br_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true)) return false;
                if (lg_rot && !record_v3_convrot256(xn_sl, xn_sl, cnt * C, false, true)) return false;
                if (!record_v3_linear_slice(*lin_g, nullptr, Hq, C, sr0, cnt, num_modality, xn_sl, g_sl, 0u, true, false, false, true, lg_rot, 0u, false, kTrkAux)) return false;
                if (qkv_rot && !lg_rot && !record_v3_convrot256(xn_sl, xn_sl, cnt * C, false, true)) return false;
                if (!record_v3_linear_slice(*qkv_w, nullptr, QKVsz, C, sr0, cnt, num_modality, xn_sl, qkv_sl, 0u, true, true, true, true, qkv_rot, 0u, qkv_rot, kTrkAttnQkv)) return false;
            }

            BufferSpan p0_spans[13] = {
                qkv_sl,
                q_n->gpu_span,
                k_n->gpu_span,
                L.rope_full,
                snk_t->gpu_span,
                L.g_full,
                sub_span_rows(L.perm_full, sr0, cnt, 4u),
                L.inv_perm_full,
                sub_span_rows(L.mod_full, sr0, cnt, 4u),
                L.q_full,
                L.k_full,
                L.v_full,
                L.attn_out_full,
            };
            PushAttn pca{};
            pca.seq_total     = cnt;
            pca.seq_valid     = ctx.valid;
            pca.num_heads_q   = Hq;
            pca.num_heads_kv  = Hkv;
            pca.num_modality  = num_modality | (rope_half << 8u);
            pca.pass_mode     = 0u;
            pca.rms_eps       = 1.0e-6f;
            pca.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
            if (!vk_ctx_.record_dispatch(kPipeV3Attn, p0_spans, 13u, &pca, sizeof(pca), cnt, slot_wgs, 1u, true) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        // Phase 2a: Full-sequence GQA FlashAttention Pass 1 in <= 16,384-row slices -> L.attn_out_full
        const std::uint32_t gqa_ratio  = Hq / Hkv;
        const std::uint32_t bm_q       = 64u / gqa_ratio;
        const std::uint32_t vid_toks   = ctx.sizes[MAGI2_MOD_VIDEO];
        const std::uint32_t n_vblks    = vid_toks >> 6u;
        const std::uint32_t keep_vblks = std::max<std::uint32_t>(3u, (n_vblks * 2u + 4u) / 5u);
        const bool          run_spark  = layer_uses_spark(layer_idx, ctx);

        if (run_spark && n_vblks > 0u) {
            BufferSpan pool_spans[6] = {L.k_full, L.dummy_span, L.k_cent_full, L.dummy_span, L.inv_perm_full, L.mod_full};
            PushV3Util ppc{};
            ppc.op_mode        = 4u;
            ppc.rows_or_tokens = ctx.valid;
            ppc.cols_or_dim    = vid_toks;
            ppc.param_a        = 0u;
            ppc.param_b        = Hkv;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, pool_spans, 6u, &ppc, sizeof(ppc), n_vblks, Hkv, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        static constexpr std::uint32_t kLongAttnSlice = 16384u;
        for (std::uint32_t r0 = 0u; r0 < T; r0 += kLongAttnSlice) {
            const std::uint32_t r_cnt = std::min(kLongAttnSlice, T - r0);
            const std::uint32_t q_wgs = (r_cnt + bm_q - 1u) / bm_q;
            if (!vk_ctx_.begin_batch()) return false;
            bool need_bar = false;
            if (run_spark) {
                BufferSpan sel_spans[6] = {L.q_full, L.k_cent_full, L.spark_tbl_chunk, L.g_full, L.inv_perm_full, L.mod_full};
                PushV3Util spc{};
                spc.op_mode        = 5u;
                spc.rows_or_tokens = ctx.valid;
                spc.cols_or_dim    = vid_toks;
                spc.param_a        = Hq;
                spc.param_b        = Hkv;
                spc.param_c        = keep_vblks;
                spc.param_d        = r0;
                spc.param_e        = 1u;
                if (!vk_ctx_.record_dispatch(kPipeV3Comm, sel_spans, 6u, &spc, sizeof(spc), q_wgs, Hkv, 1u, false)) {
                    return false;
                }
                need_bar = true;
            }
            BufferSpan p1_spans[13] = {
                run_spark ? L.spark_tbl_chunk : ws_scratch_a_,
                q_n->gpu_span,
                k_n->gpu_span,
                L.rope_full,
                snk_t->gpu_span,
                L.g_full,
                L.perm_full,
                L.inv_perm_full,
                L.mod_full,
                L.q_full,
                L.k_full,
                L.v_full,
                L.attn_out_full,
            };
            PushAttn pca{};
            pca.seq_total     = T;
            pca.seq_valid     = ctx.valid;
            pca.num_heads_q   = Hq;
            pca.num_heads_kv  = Hkv;
            pca.num_modality  = num_modality | (rope_half << 8u) | (run_spark ? 0x10000u : 0u);
            pca.pass_mode     = 1u | (r0 << 8u);
            pca.rms_eps       = 1.0e-6f;
            pca.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
            if (!vk_ctx_.record_dispatch(kPipeV3Attn, p1_spans, 13u, &pca, sizeof(pca), q_wgs, Hkv, 1u, need_bar) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        // Phase 2b: Chunked prj_w + Overlapped SP+TP Ring All-Reduce + mHC.post
        const bool use_q4_w = layer_uses_q4_wire(layer_idx, is_moe, ctx);
        const std::size_t qsz_rb = static_cast<std::size_t>(Qsz) * 2u;
        const std::size_t br_rb  = static_cast<std::size_t>(C) * 2u;
        for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
            const auto & ch = L.chunks[ci];
            const bool ok_ch = run_long_chunk_sp_allreduce(
                L, ch, num_modality, vid_toks, use_q4_w, /*is_tr2=*/false, prof,
                [&](std::uint32_t sub_off, std::uint32_t sub_cnt, bool bar_in) -> bool {
                    if (sub_cnt == 0u) return true;
                    const BufferSpan mi_sl = sub_span_rows(L.attn_out_full, ch.sr0 + sub_off, sub_cnt, qsz_rb);
                    const BufferSpan bo_sl = sub_span_rows(L.br_chunk,      sub_off,          sub_cnt, br_rb);
                    if (prj_rot && ((Qsz & 255u) == 0u)) {
                        return record_v3_convrot256(mi_sl, mi_sl, sub_cnt * Qsz, false, bar_in) &&
                               record_v3_linear_slice(*prj_w, nullptr, C, Qsz, ch.sr0 + sub_off, sub_cnt, num_modality,
                                                      mi_sl, bo_sl, 0u, true, true, true, true, true, 0u, true, kTrkAttnPrj);
                    }
                    return record_v3_linear_slice(*prj_w, nullptr, C, Qsz, ch.sr0 + sub_off, sub_cnt, num_modality,
                                                  mi_sl, bo_sl, 0u, true, true, true, bar_in, false, 0u, prj_rot, kTrkAttnPrj);
                });
            if (!ok_ch) return false;
        }
        return true;
    }

    bool run_long_video_dense_mlp_block(
        const LongVideoWorkspaceLayout & L,
        std::uint32_t                    layer_idx,
        std::uint32_t                    num_modality,
        const ForwardContext &           ctx,
        V5TransitionProfile &            prof
    ) noexcept {
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * gu_w  = find_tensor(pfx + "gate_up_proj.weight");
        const TensorView * dn_w  = find_tensor(pfx + "down_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !gu_w || !dn_w) return false;

        const std::uint32_t C        = hdr_.hidden_size;
        const std::uint32_t F        = hdr_.intermediate_size;
        const std::uint32_t vid_toks = ctx.sizes[MAGI2_MOD_VIDEO];
        const bool          use_q4_w = layer_uses_q4_wire(layer_idx, false, ctx);
        const bool          gu_rot   = (gu_w->meta.dtype == MAGI2_DTYPE_W3A8 || gu_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool          dn_rot   = (dn_w->meta.dtype == MAGI2_DTYPE_W3A8 || dn_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool          fuse_rn  = gu_rot && ((C & 255u) == 0u);
        const std::size_t   br_rb    = static_cast<std::size_t>(C) * 2u;
        const std::size_t   f_rb     = static_cast<std::size_t>(F) * 2u;

        if (L.full_dense_gu) {
            if (gu_rot) {
                if (!vk_ctx_.begin_batch() ||
                    !record_v3_unpack_trunk(*gu_w, 2u * F, C, num_modality, 0u, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
            }
            for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
                const auto & ch = L.chunks[ci];
                const BufferSpan br_sl = sub_span_rows(L.br_chunk,      0u,     ch.cnt, br_rb);
                const BufferSpan xn_sl = sub_span_rows(L.xnorm_chunk,   0u,     ch.cnt, br_rb);
                const BufferSpan gu_sl = sub_span_rows(L.dense_gu_span, ch.sr0, ch.cnt, f_rb);
                if (!vk_ctx_.begin_batch() ||
                    !record_v3_mhc_slice(0u, ch.sr0, ch.cnt, C, num_modality, ch.str_span, mhc_m_w, mhc_m_b, br_sl, 1u | 2u, false) ||
                    !record_v3_mhc_slice(fuse_rn ? 3u : 2u, ch.sr0, ch.cnt, C, num_modality, br_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true) ||
                    (gu_rot && !fuse_rn && !record_v3_convrot256(xn_sl, xn_sl, ch.cnt * C, false, true)) ||
                    !record_v3_linear_slice(*gu_w, nullptr, 2u * F, C, ch.sr0, ch.cnt, num_modality, xn_sl, gu_sl, 1u, true, true, true, true, gu_rot, 0u, gu_rot, 0u) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
            }
            if (dn_rot) {
                if (!vk_ctx_.begin_batch() ||
                    !record_v3_unpack_trunk(*dn_w, C, F, num_modality, 0u, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    return false;
                }
            }
            for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
                const auto & ch = L.chunks[ci];
                const bool ok_ch = run_long_chunk_sp_allreduce(
                    L, ch, num_modality, vid_toks, use_q4_w, /*is_tr2=*/true, prof,
                    [&](std::uint32_t sub_off, std::uint32_t sub_cnt, bool bar_in) -> bool {
                        if (sub_cnt == 0u) return true;
                        const BufferSpan gu_sl = sub_span_rows(L.dense_gu_span, ch.sr0 + sub_off, sub_cnt, f_rb);
                        const BufferSpan bo_sl = sub_span_rows(L.br_chunk,      sub_off,          sub_cnt, br_rb);
                        if (dn_rot && ((F & 255u) == 0u)) {
                            return record_v3_convrot256(gu_sl, gu_sl, sub_cnt * F, false, bar_in) &&
                                   record_v3_linear_slice(*dn_w, nullptr, C, F, ch.sr0 + sub_off, sub_cnt, num_modality,
                                                          gu_sl, bo_sl, 0u, true, true, true, true, true, 0u, true, 0u);
                        }
                        return record_v3_linear_slice(*dn_w, nullptr, C, F, ch.sr0 + sub_off, sub_cnt, num_modality,
                                                      gu_sl, bo_sl, 0u, true, true, true, bar_in, false, 0u, dn_rot, 0u);
                    });
                if (!ok_ch) return false;
            }
            return true;
        }

        for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
            const auto & ch = L.chunks[ci];
            const BufferSpan br_sl = sub_span_rows(L.br_chunk,      0u, ch.cnt, br_rb);
            const BufferSpan xn_sl = sub_span_rows(L.xnorm_chunk,   0u, ch.cnt, br_rb);
            const BufferSpan gu_sl = sub_span_rows(L.dense_gu_span, 0u, ch.cnt, f_rb);
            if (!vk_ctx_.begin_batch() ||
                !record_v3_mhc_slice(0u, ch.sr0, ch.cnt, C, num_modality, ch.str_span, mhc_m_w, mhc_m_b, br_sl, 1u | 2u, false) ||
                !record_v3_mhc_slice(fuse_rn ? 3u : 2u, ch.sr0, ch.cnt, C, num_modality, br_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true) ||
                (gu_rot && !fuse_rn && !record_v3_convrot256(xn_sl, xn_sl, ch.cnt * C, false, true)) ||
                !record_v3_linear_slice(*gu_w, nullptr, 2u * F, C, ch.sr0, ch.cnt, num_modality, xn_sl, gu_sl, 1u, true, true, true, true, gu_rot, 0u, false, 0u) ||
                (dn_rot && !record_v3_unpack_trunk(*dn_w, C, F, num_modality, 0u, false)) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
            const bool ok_ch = run_long_chunk_sp_allreduce(
                L, ch, num_modality, vid_toks, use_q4_w, /*is_tr2=*/true, prof,
                [&](std::uint32_t sub_off, std::uint32_t sub_cnt, bool bar_in) -> bool {
                    if (sub_cnt == 0u) return true;
                    const BufferSpan gu_sub = sub_span_rows(L.dense_gu_span, sub_off, sub_cnt, f_rb);
                    const BufferSpan bo_sub = sub_span_rows(L.br_chunk,      sub_off, sub_cnt, br_rb);
                    if (dn_rot && ((F & 255u) == 0u)) {
                        return record_v3_convrot256(gu_sub, gu_sub, sub_cnt * F, false, bar_in) &&
                               record_v3_linear_slice(*dn_w, nullptr, C, F, ch.sr0 + sub_off, sub_cnt, num_modality,
                                                      gu_sub, bo_sub, 0u, true, true, true, true, true, 0u, true, 0u);
                    }
                    return record_v3_linear_slice(*dn_w, nullptr, C, F, ch.sr0 + sub_off, sub_cnt, num_modality,
                                                  gu_sub, bo_sub, 0u, true, true, true, bar_in, false, 0u, dn_rot, 0u);
                });
            if (!ok_ch) return false;
        }
        return true;
    }

    bool run_long_video_moe_block(
        const LongVideoWorkspaceLayout & L,
        std::uint32_t                    layer_idx,
        std::uint32_t                    num_modality,
        std::uint32_t                    next_moe_layer,
        const ForwardContext &           ctx,
        std::uint64_t                    entry_seq[5],
        std::uint64_t                    next_entry_seq[5],
        V5TransitionProfile &            prof
    ) noexcept {
        for (std::uint32_t i = 0u; i < 5u; ++i) next_entry_seq[i] = 0u;
        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_m_w = find_tensor(lpfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(lpfx + "mhc_mlp.bias");
        const std::string pfx = lpfx + "mlp.";
        const TensorView * pre_n   = find_tensor(pfx + "pre_norm.weight");
        const TensorView * split_w = find_tensor(pfx + "split_linear.weight");
        const TensorView * merge_w = find_tensor(pfx + "merge_linear.weight");
        const TensorView * rtr_w   = find_tensor(pfx + "moe_mlp.router.weight");
        const TensorView * rtr_b   = find_tensor(pfx + "moe_mlp.router.expert_bias");
        const TensorView * s_gu    = find_tensor(pfx + "shared_gate_up_proj.weight");
        const TensorView * s_dn    = find_tensor(pfx + "shared_down_proj.weight");
        const TensorView * m_gu    = find_tensor(pfx + "modality_gate_up_proj.weight");
        const TensorView * m_dn    = find_tensor(pfx + "modality_down_proj.weight");
        if (!mhc_m_w || !mhc_m_b || !pre_n || !split_w || !merge_w || !rtr_w || !rtr_b ||
            !s_gu || !s_dn || !m_gu || !m_dn) {
            return false;
        }
        if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return false;
        const Magi2MoeBundleHeader & mhdr = moe_readers_[layer_idx].header();
        if (mhdr.dtype != MAGI2_DTYPE_W3A8) return false;

        const std::uint32_t C        = hdr_.hidden_size;
        const std::uint32_t mid      = hdr_.split_merge_size;
        const std::uint32_t H        = hdr_.moe_num_heads;
        const std::uint32_t E        = hdr_.moe_experts_per_head;
        const std::uint32_t K        = hdr_.moe_top_k;
        const std::uint32_t d        = mid / H;
        const std::uint32_t f_shr    = hdr_.shared_expert_interm;
        const std::uint32_t f_mod    = hdr_.modality_expert_interm;
        const std::uint32_t nr       = L.active_moe_rings;
        const std::uint32_t vid_toks = ctx.sizes[MAGI2_MOD_VIDEO];
        const std::size_t   br_rb    = static_cast<std::size_t>(C) * 2u;
        const std::size_t   mid_rb   = static_cast<std::size_t>(mid) * 2u;
        const std::size_t   lut_slot = static_cast<std::size_t>(1u + (layer_idx - hdr_.layer_start));
        const BufferSpan    cb_span  = make_span(gpu_moe_luts_, lut_slot * MAGI2_QTIP_LUTS_BYTES, 64u);

        // Unpack all 6 MoE trunk weights into ws_v3_buf_ once for the layer
        if (!vk_ctx_.begin_batch() ||
            !record_v3_unpack_trunk(*split_w, mid,        C,     1u,                   kTrkMoeSplit, false) ||
            !record_v3_unpack_trunk(*s_gu,    2u * f_shr, C,     1u,                   kTrkMoeSGu,   false) ||
            !record_v3_unpack_trunk(*m_gu,    2u * f_mod, C,     MAGI2_NUM_MODALITIES, kTrkMoeMGu,   false) ||
            !record_v3_unpack_trunk(*s_dn,    C,          f_shr, 1u,                   kTrkMoeSDn,   false) ||
            !record_v3_unpack_trunk(*m_dn,    C,          f_mod, MAGI2_NUM_MODALITIES, kTrkMoeMDn,   false) ||
            !record_v3_unpack_trunk(*merge_w, C,          mid,   1u,                   kTrkMoeMerge, false) ||
            !vk_ctx_.submit_and_wait()) {
            return false;
        }

        const bool split_rot = (split_w->meta.dtype == MAGI2_DTYPE_W3A8 || split_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool sgu_rot   = (s_gu->meta.dtype == MAGI2_DTYPE_W3A8 || s_gu->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool sdn_rot   = (s_dn->meta.dtype == MAGI2_DTYPE_W3A8 || s_dn->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool mdn_rot   = (m_dn->meta.dtype == MAGI2_DTYPE_W3A8 || m_dn->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool merge_rot = (merge_w->meta.dtype == MAGI2_DTYPE_W3A8 || merge_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        const bool fuse_rn   = split_rot && ((C & 255u) == 0u);

        // Pass A: Chunked mHC.pre + PreNorm + split_w + Router GEMM + GPU Router Top-K + ConvRot256(split_full)
        for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
            const auto & ch = L.chunks[ci];
            const BufferSpan br_sl   = sub_span_rows(L.br_chunk,          0u,     ch.cnt, br_rb);
            const BufferSpan xn_sl   = sub_span_rows(L.xnorm_chunk,       0u,     ch.cnt, br_rb);
            const BufferSpan sp_sl   = sub_span_rows(L.split_full,        ch.sr0, ch.cnt, mid_rb);
            const BufferSpan rlog_sl = sub_span_rows(ws_moe_interm_,      0u,     ch.cnt, static_cast<std::size_t>(H) * E * 4u);
            const BufferSpan reid_sl = sub_span_rows(L.router_eids_full,  ch.sr0, ch.cnt, static_cast<std::size_t>(H) * K * 4u);
            const BufferSpan rprb_sl = sub_span_rows(L.router_probs_full, ch.sr0, ch.cnt, static_cast<std::size_t>(H) * K * 4u);
            const BufferSpan mod_sl  = sub_span_rows(L.mod_full,          ch.sr0, ch.cnt, 4u);

            if (!vk_ctx_.begin_batch() ||
                !record_v3_mhc_slice(0u, ch.sr0, ch.cnt, C, num_modality, ch.str_span, mhc_m_w, mhc_m_b, br_sl, 1u | 2u, false) ||
                !record_v3_mhc_slice(fuse_rn ? 3u : 2u, ch.sr0, ch.cnt, C, MAGI2_NUM_MODALITIES, br_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true) ||
                (split_rot && !fuse_rn && !record_v3_convrot256(xn_sl, xn_sl, ch.cnt * C, false, true)) ||
                !record_v3_linear_slice(*split_w, nullptr, mid, C, ch.sr0, ch.cnt, 1u, xn_sl, sp_sl, 0u, true, true, true, true, split_rot, 0u, split_rot, kTrkMoeSplit) ||
                !record_v3_linear_slice(*rtr_w, nullptr, H * E, d, ch.sr0, ch.cnt, 1u, sp_sl, rlog_sl, 0u, true, false, false, true, false, H, false, kTrkAux)) {
                return false;
            }
            BufferSpan rspans[6] = {rlog_sl, rtr_b->gpu_span, reid_sl, rprb_sl, L.dummy_span, mod_sl};
            PushV3Util rpc{};
            rpc.op_mode        = 6u;
            rpc.rows_or_tokens = ch.cnt;
            rpc.cols_or_dim    = E;
            rpc.param_a        = H;
            rpc.param_b        = layer_router_param_b(layer_idx, ctx);
            std::memcpy(&rpc.param_d, &hdr_.moe_route_scale, sizeof(std::uint32_t));
            std::uint32_t rgx = 0u, rgy = 0u;
            split_wg_2d((ch.cnt * H * 16u + 255u) >> 8u, rgx, rgy);
            if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, rspans, 6u, &rpc, sizeof(rpc), rgx, rgy, 1u, true) ||
                !record_v3_convrot256(sp_sl, sp_sl, ch.cnt * mid, false, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        // Pass B: HEAD-OUTER (h = 0 .. H-1) Single-NVMe-Read & Single-Unpack across ALL chunks!
        std::uint64_t head_io_seq[16]{};
        const std::uint32_t n_ent = std::min<std::uint32_t>(H, nr);
        for (std::uint32_t h = 0u; h < n_ent; ++h) {
            if (entry_seq[h] != 0u) {
                head_io_seq[h] = entry_seq[h];
                entry_seq[h]   = 0u;
            } else {
                if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(layer_idx, h, nullptr, true), &head_io_seq[h])) {
                    return false;
                }
            }
        }

        auto wait_head_io = [&](std::uint32_t nh) -> bool {
            if (nh >= 16u || head_io_seq[nh] == 0u) return true;
            if (vk_ctx_.is_current_slot_busy() && !vk_ctx_.wait_current_slot()) return false;
            const bool gpu_busy_t0 = vk_ctx_.is_gpu_busy();
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = moe_prefetcher_.wait_seq(head_io_seq[nh]);
            const auto t1 = std::chrono::steady_clock::now();
            if (!vk_ctx_.is_gpu_busy()) {
                const auto dt_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
                prof.nvme_wait_us += dt_us;
                if (!gpu_busy_t0) prof.nvme_both_idle_us += dt_us;
            }
            head_io_seq[nh] = 0u;
            return ok;
        };

        const BufferSpan slot_out_span = sub_span_bytes(ws_scratch_a_, 0u, align256(static_cast<std::size_t>(L.Tc) * K * d * 2u));
        ws_router_eids_  = L.router_eids_full;
        ws_router_probs_ = L.router_probs_full;
        ws_scratch_b_    = L.heads_out_full;
        if (moe_plans_long_chunks_.size() < L.num_chunks) {
            moe_plans_long_chunks_.resize(L.num_chunks);
        }

        for (std::uint32_t h = 0u; h < H; ++h) {
            global_cpu_parallel_team().parallel_for(L.num_chunks, [&](std::uint32_t wid, std::uint32_t c0, std::uint32_t c1) noexcept {
                for (std::uint32_t ci = c0; ci < c1; ++ci) {
                    bucket_v5_head_slice(h, L.chunks[ci].sr0, L.chunks[ci].cnt, /*full_span=*/true,
                                         wid, moe_plans_long_chunks_[ci], /*identity_slots=*/true);
                }
            });

            if (!wait_head_io(h)) {
                (void)vk_ctx_.wait_submitted();
                (void)moe_prefetcher_.wait();
                return false;
            }

            // Unpack Head h (ring[h % nr] -> ws_moe_unpack_buf_[0]) immediately so ring[h % nr] is freed for Head h+nr / Next Layer!
            const V5MoeHeadPlan empty_hp{};
            if (!vk_ctx_.begin_batch() ||
                !record_v5_moe_head_slice(layer_idx, h, 0u, 0u, empty_hp, 0u,
                                          L.split_full, slot_out_span, cb_span, mhdr,
                                          vk_ctx_.has_in_flight(), /*unpack_all_identity=*/true,
                                          /*reuse_unpacked=*/false, /*upk_bank=*/0u) ||
                !vk_ctx_.submit_and_wait()) {
                (void)moe_prefetcher_.wait();
                return false;
            }

            const std::uint32_t rslot = h % nr;
            if (h + nr < H) {
                if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(layer_idx, h + nr, nullptr, true), &head_io_seq[h + nr])) {
                    (void)moe_prefetcher_.wait();
                    return false;
                }
            } else if (next_moe_layer != UINT32_MAX && rslot < H && rslot < 5u) {
                if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(next_moe_layer, rslot, nullptr, true), &next_entry_seq[rslot])) {
                    (void)moe_prefetcher_.wait();
                    return false;
                }
            }

            // Stream all chunks c = 0 .. N_chunks-1 reusing unpacked Head h in bank[0] with 2-slot async GPU ping-pong!
            for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
                const std::uint32_t mslot = ci & 1u;
                if (vk_ctx_.is_current_slot_busy() && !vk_ctx_.wait_current_slot()) {
                    (void)vk_ctx_.wait_submitted();
                    (void)moe_prefetcher_.wait();
                    return false;
                }
                copy_v5_moe_meta(moe_plans_long_chunks_[ci], mslot);
                const bool bar_ci = vk_ctx_.has_in_flight();
                if (!vk_ctx_.begin_batch() ||
                    !record_v5_moe_head_slice(layer_idx, h, L.chunks[ci].sr0, L.chunks[ci].cnt,
                                              moe_plans_long_chunks_[ci], mslot,
                                              L.split_full, slot_out_span, cb_span, mhdr,
                                              bar_ci, /*unpack_all_identity=*/false,
                                              /*reuse_unpacked=*/true, /*upk_bank=*/0u) ||
                    !vk_ctx_.submit_async()) {
                    (void)vk_ctx_.wait_submitted();
                    (void)moe_prefetcher_.wait();
                    return false;
                }
            }
            if (!vk_ctx_.wait_submitted()) {
                (void)moe_prefetcher_.wait();
                return false;
            }
        }

        // Pass C: Chunked Shared + Modality + Fused 3-Way merge_w + Overlapped SP+TP Ring All-Reduce + mHC.post
        const bool          use_q4_w   = layer_uses_q4_wire(layer_idx, true, ctx);
        const bool          fuse_rn_sm = sgu_rot && ((C & 255u) == 0u);
        const std::size_t   s_tmp_b    = align256(static_cast<std::size_t>(L.Tc) * f_shr * 2u);
        const std::size_t   m_tmp_b    = align256(static_cast<std::size_t>(L.Tc) * f_mod * 2u);
        const BufferSpan    s_tmp_base = sub_span_bytes(ws_scratch_a_, 0u,      s_tmp_b);
        const BufferSpan    m_tmp_base = sub_span_bytes(ws_scratch_a_, s_tmp_b, m_tmp_b);

        for (std::uint32_t ci = 0u; ci < L.num_chunks; ++ci) {
            const auto & ch = L.chunks[ci];
            const bool ok_ch = run_long_chunk_sp_allreduce(
                L, ch, num_modality, vid_toks, use_q4_w, /*is_tr2=*/true, prof,
                [&](std::uint32_t sub_off, std::uint32_t sub_cnt, bool /*bar_in*/) -> bool {
                    if (sub_cnt == 0u) return true;
                    const std::uint32_t g_sr0 = ch.sr0 + sub_off;
                    const BufferSpan str_sub  = sub_span_rows(ch.str_span,       sub_off, sub_cnt, static_cast<std::size_t>(hdr_.num_streams) * C * 2u);
                    const BufferSpan bo_sub   = sub_span_rows(L.br_chunk,        sub_off, sub_cnt, br_rb);
                    const BufferSpan xn_sub   = sub_span_rows(L.xnorm_chunk,     sub_off, sub_cnt, br_rb);
                    const BufferSpan sc_sub   = sub_span_rows(L.shared_dn_chunk, sub_off, sub_cnt, br_rb);
                    const BufferSpan sd_sub   = sub_span_rows(L.mod_dn_chunk,    sub_off, sub_cnt, br_rb);
                    const BufferSpan st_sub   = sub_span_rows(s_tmp_base,        sub_off, sub_cnt, static_cast<std::size_t>(f_shr) * 2u);
                    const BufferSpan mt_sub   = sub_span_rows(m_tmp_base,        sub_off, sub_cnt, static_cast<std::size_t>(f_mod) * 2u);
                    const BufferSpan ho_sub   = sub_span_rows(L.heads_out_full,  g_sr0,   sub_cnt, mid_rb);

                    if (!record_v3_mhc_slice(0u, g_sr0, sub_cnt, C, num_modality, str_sub, mhc_m_w, mhc_m_b, bo_sub, 1u | 2u, false) ||
                        !record_v3_mhc_slice(fuse_rn_sm ? 3u : 2u, g_sr0, sub_cnt, C, MAGI2_NUM_MODALITIES, bo_sub, pre_n, nullptr, xn_sub, 1u | 2u | 4u, true) ||
                        (sgu_rot && !fuse_rn_sm && !record_v3_convrot256(xn_sub, xn_sub, sub_cnt * C, false, true)) ||
                        !record_v3_linear_slice(*s_gu, nullptr, 2u * f_shr, C, g_sr0, sub_cnt, 1u, xn_sub, st_sub, 1u, true, true, true, true, sgu_rot, 0u, sgu_rot, kTrkMoeSGu) ||
                        !record_v3_linear_slice(*m_gu, nullptr, 2u * f_mod, C, g_sr0, sub_cnt, MAGI2_NUM_MODALITIES, xn_sub, mt_sub, 1u, true, true, true, !sgu_rot, sgu_rot, 0u, sgu_rot, kTrkMoeMGu)) {
                        return false;
                    }
                    bool bar_dn = true;
                    if (sdn_rot && ((f_shr & 255u) == 0u)) {
                        if (!record_v3_convrot256(st_sub, st_sub, sub_cnt * f_shr, false, bar_dn)) return false;
                        bar_dn = false;
                    }
                    if (mdn_rot && ((f_mod & 255u) == 0u)) {
                        if (!record_v3_convrot256(mt_sub, mt_sub, sub_cnt * f_mod, false, bar_dn)) return false;
                        bar_dn = false;
                    }
                    const bool sdn_pre = sdn_rot && ((f_shr & 255u) == 0u);
                    const bool mdn_pre = mdn_rot && ((f_mod & 255u) == 0u);
                    if (!record_v3_linear_slice(*s_dn, nullptr, C, f_shr, g_sr0, sub_cnt, 1u, st_sub, sc_sub, 0u, true, true, true, (sdn_pre || mdn_pre) ? true : bar_dn, sdn_pre, 0u, sdn_rot, kTrkMoeSDn) ||
                        !record_v3_linear_slice(*m_dn, nullptr, C, f_mod, g_sr0, sub_cnt, MAGI2_NUM_MODALITIES, mt_sub, sd_sub, 0u, true, true, true, !mdn_rot, mdn_pre, 0u, mdn_rot, kTrkMoeMDn)) {
                        return false;
                    }

                    if (merge_rot && ((mid & 255u) == 0u)) {
                        const bool fuse_3way = ((mid & 31u) == 0u) && (mid >= 32u);
                        if (!record_v3_convrot256(ho_sub, ho_sub, sub_cnt * mid, false, false) ||
                            !record_v3_linear_slice(*merge_w, nullptr, C, mid, g_sr0, sub_cnt, 1u,
                                                    ho_sub, bo_sub, 0u, true, true, true, true, true, 0u, true, kTrkMoeMerge,
                                                    fuse_3way ? &sc_sub : nullptr, fuse_3way ? &sd_sub : nullptr)) {
                            return false;
                        }
                        if (fuse_3way) return true;
                    } else {
                        if (!record_v3_linear_slice(*merge_w, nullptr, C, mid, g_sr0, sub_cnt, 1u,
                                                    ho_sub, bo_sub, 0u, true, true, true, true, false, 0u, merge_rot, kTrkMoeMerge)) {
                            return false;
                        }
                    }
                    BufferSpan cspans[6] = {bo_sub, sc_sub, bo_sub, L.dummy_span, sd_sub, L.mod_full};
                    PushV3Util cpc{};
                    cpc.op_mode        = 5u;
                    cpc.rows_or_tokens = (sub_cnt * C) >> 1u;
                    std::uint32_t cgx = 0u, cgy = 0u;
                    split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
                    return vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, true);
                });
            if (!ok_ch) return false;
        }
        return true;
    }

    bool run_long_video_owned_layers_gpu(
        const LongVideoWorkspaceLayout & L,
        const ForwardContext &           ctx
    ) noexcept {
        const std::uint32_t T = L.T;
        if (L.active_moe_rings < n_moe_rings_) {
            if (!moe_prefetcher_.wait()) return false;
            if (prefetched_moe_entry_rings_ > L.active_moe_rings) {
                prefetched_moe_entry_layer_ = UINT32_MAX;
                prefetched_moe_entry_rings_ = 0u;
                for (auto & s : prefetched_moe_entry_seq_) s = 0u;
            }
        }
        if (ctx.cache_sig == 0ull || ws_long_ctx_uploaded_sig_ != ctx.cache_sig) {
            std::memcpy(L.perm_full.ptr,     ctx.perm.data(),       static_cast<std::size_t>(T) * sizeof(std::int32_t));
            std::memcpy(L.inv_perm_full.ptr, ctx.inv_perm.data(),   static_cast<std::size_t>(T) * sizeof(std::int32_t));
            std::memcpy(L.mod_full.ptr,      ctx.mod_sorted.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
            std::memcpy(L.rope_full.ptr,     ctx.rope_seq.data(),   static_cast<std::size_t>(T) * hdr_.head_dim * sizeof(float));
            ws_long_ctx_uploaded_sig_ = ctx.cache_sig;
        }

        struct ScopedLongVideoState {
            Magi2Engine & self;
            BufferSpan    h_post, h_res, perm, inv_perm, mod, rope, dummy, rot_x, scratch_b;
            BufferSpan    r_eids, r_probs, wire_tx, wire_rx, wire_rx_ag;
            BufferSpan    trk_i8[kTrkSlotCnt]{};
            BufferSpan    trk_sc[kTrkSlotCnt]{};
            std::uint32_t nb, nr;
            bool          fg, cq4, nf3;

            explicit ScopedLongVideoState(Magi2Engine & e, const LongVideoWorkspaceLayout & lv, const ForwardContext & c) noexcept
                : self(e),
                  h_post(e.ws_h_post_), h_res(e.ws_h_res_), perm(e.ws_perm_), inv_perm(e.ws_inv_perm_),
                  mod(e.ws_mod_), rope(e.ws_rope_), dummy(e.ws_dummy_), rot_x(e.ws_rot_x_), scratch_b(e.ws_scratch_b_),
                  r_eids(e.ws_router_eids_), r_probs(e.ws_router_probs_),
                  wire_tx(e.ws_wire_tx_), wire_rx(e.ws_wire_rx_), wire_rx_ag(e.ws_wire_rx_ag_),
                  nb(e.n_moe_banks_), nr(e.n_moe_rings_),
                  fg(e.active_fast_gemm_), cq4(e.active_compact_q4_), nf3(e.active_nf3_wire_) {
                for (std::uint32_t s = 0u; s < kTrkSlotCnt; ++s) {
                    trk_i8[s] = e.ws_trk_i8_[s];
                    trk_sc[s] = e.ws_trk_sc_[s];
                }
                e.ws_h_post_      = lv.h_post_full;
                e.ws_h_res_       = lv.h_res_full;
                e.ws_perm_        = lv.perm_full;
                e.ws_inv_perm_    = lv.inv_perm_full;
                e.ws_mod_         = lv.mod_full;
                e.ws_rope_        = lv.rope_full;
                e.ws_dummy_       = lv.dummy_span;
                e.ws_rot_x_       = lv.rot_x_chunk;
                e.ws_wire_tx_     = lv.wire_tx_chunk;
                e.ws_wire_rx_     = lv.wire_rx_chunk;
                e.ws_wire_rx_ag_  = lv.wire_rx_ag_chunk;
                e.n_moe_banks_    = 1u;
                e.n_moe_rings_    = lv.active_moe_rings;
                e.active_fast_gemm_  = c.use_fast_gemm;
                e.active_compact_q4_ = c.compact_q4_scale;
                e.active_nf3_wire_   = c.use_nf3_wire_step;
            }
            ~ScopedLongVideoState() noexcept {
                self.ws_h_post_      = h_post;
                self.ws_h_res_       = h_res;
                self.ws_perm_        = perm;
                self.ws_inv_perm_    = inv_perm;
                self.ws_mod_         = mod;
                self.ws_rope_        = rope;
                self.ws_dummy_       = dummy;
                self.ws_rot_x_       = rot_x;
                self.ws_scratch_b_   = scratch_b;
                self.ws_router_eids_ = r_eids;
                self.ws_router_probs_= r_probs;
                self.ws_wire_tx_     = wire_tx;
                self.ws_wire_rx_     = wire_rx;
                self.ws_wire_rx_ag_  = wire_rx_ag;
                for (std::uint32_t s = 0u; s < kTrkSlotCnt; ++s) {
                    self.ws_trk_i8_[s] = trk_i8[s];
                    self.ws_trk_sc_[s] = trk_sc[s];
                }
                self.n_moe_banks_         = nb;
                self.n_moe_rings_         = nr;
                self.active_fast_gemm_    = fg;
                self.active_compact_q4_   = cq4;
                self.active_nf3_wire_     = nf3;
                self.ws_ctx_uploaded_sig_ = 0ull;
            }
        } lv_guard(*this, L, ctx);

        auto find_next_moe = [&](std::uint32_t from_l) noexcept -> std::uint32_t {
            for (std::uint32_t nl = from_l; nl <= hdr_.layer_end_inclusive; ++nl) {
                if (nl < moe_readers_.size() && moe_readers_[nl].is_open() &&
                    moe_readers_[nl].header().dtype == MAGI2_DTYPE_W3A8) {
                    return nl;
                }
            }
            return UINT32_MAX;
        };

        std::uint64_t carry_moe_seq[5]{};
        const std::uint32_t first_moe_l = find_next_moe(hdr_.layer_start);
        if (first_moe_l != UINT32_MAX && hdr_.moe_num_heads > 0u) {
            const std::uint32_t n0 = std::min<std::uint32_t>(hdr_.moe_num_heads, L.active_moe_rings);
            if (prefetched_moe_entry_layer_ == first_moe_l && prefetched_moe_entry_rings_ == n0) {
                for (std::uint32_t h = 0u; h < n0 && h < 5u; ++h) {
                    carry_moe_seq[h] = prefetched_moe_entry_seq_[h];
                }
            } else {
                if (!moe_prefetcher_.wait()) return false;
                for (std::uint32_t h = 0u; h < n0 && h < 5u; ++h) {
                    if (!moe_prefetcher_.enqueue(make_v5_moe_prefetch_req(first_moe_l, h, nullptr, true), &carry_moe_seq[h])) {
                        (void)moe_prefetcher_.wait();
                        return false;
                    }
                }
            }
            prefetched_moe_entry_layer_ = UINT32_MAX;
            prefetched_moe_entry_rings_ = 0u;
            for (auto & s : prefetched_moe_entry_seq_) s = 0u;
        }

        V5TransitionProfile step_prof{};
        vk_ctx_.reset_step_gpu_profile(ctx.profile_kernels);
        struct ScopedDetailReset {
            Magi2VulkanContext & vk;
            bool                 active;
            ~ScopedDetailReset() noexcept {
                if (active) vk.set_detail_kernels(false);
            }
        } detail_guard{vk_ctx_, ctx.profile_kernels};

        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            ++step_prof.layers;
            active_nf3_wire_ = ctx.use_nf3_wire_step ||
                (ctx.nf3_partial_landing && hdr_.num_layers_total >= 16u && (l + 2u < hdr_.num_layers_total));
            if (active_layer_ctr_) active_layer_ctr_->store(l, std::memory_order_relaxed);
            const std::string pfx = "block.layers." + std::to_string(l) + ".";
            const TensorView * mhc_a_w = find_tensor(pfx + "mhc_attn.proj.weight");
            if (!mhc_a_w) {
                (void)moe_prefetcher_.wait();
                return false;
            }
            const std::uint32_t num_modality = (mhc_a_w->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
            const bool is_moe = (find_tensor(pfx + "mlp.split_linear.weight") != nullptr);

            if (!run_long_video_attention_block(L, l, num_modality, is_moe, ctx, step_prof)) {
                (void)moe_prefetcher_.wait();
                if (last_err_[0] == '\0') {
                    std::snprintf(last_err_, sizeof(last_err_), "lv_attn_L%u:%s", l, vk_ctx_.last_error());
                }
                return false;
            }
            if (is_moe) {
                std::uint64_t next_seq[5]{};
                const std::uint32_t next_moe_l = (l + 1u <= hdr_.layer_end_inclusive) ? find_next_moe(l + 1u) : UINT32_MAX;
                if (!run_long_video_moe_block(L, l, num_modality, next_moe_l, ctx, carry_moe_seq, next_seq, step_prof)) {
                    (void)moe_prefetcher_.wait();
                    if (last_err_[0] == '\0') {
                        std::snprintf(last_err_, sizeof(last_err_), "lv_moe_L%u:%s", l, vk_ctx_.last_error());
                    }
                    return false;
                }
                for (std::uint32_t i = 0u; i < 5u; ++i) carry_moe_seq[i] = next_seq[i];
            } else {
                if (!run_long_video_dense_mlp_block(L, l, num_modality, ctx, step_prof)) {
                    (void)moe_prefetcher_.wait();
                    if (last_err_[0] == '\0') {
                        std::snprintf(last_err_, sizeof(last_err_), "lv_dense_L%u:%s", l, vk_ctx_.last_error());
                    }
                    return false;
                }
            }
        }

        (void)vk_ctx_.wait_submitted();
        (void)moe_prefetcher_.wait();
        {
            const GpuStepTimestampProfile gprof = vk_ctx_.snapshot_step_gpu_profile();
            std::lock_guard<std::mutex> lk(gpu_prof_mtx_);
            last_gpu_prof_ = gprof;
        }
        if (ctx.profile_kernels) {
            detail_guard.active = false;
            vk_ctx_.set_detail_kernels(false);
        }
        if (step_prof.layers > 0u) {
            last_tr1_rs_gpu_us_.store(step_prof.tr1_rs_gpu_us, std::memory_order_relaxed);
            last_tr1_rs_wait_us_.store(step_prof.tr1_rs_wait_us, std::memory_order_relaxed);
            last_tr1_ag_gpu_us_.store(step_prof.tr1_ag_gpu_us, std::memory_order_relaxed);
            last_tr1_ag_wait_us_.store(step_prof.tr1_ag_wait_us, std::memory_order_relaxed);
            last_tr2_rs_gpu_us_.store(step_prof.tr2_rs_gpu_us, std::memory_order_relaxed);
            last_tr2_rs_wait_us_.store(step_prof.tr2_rs_wait_us, std::memory_order_relaxed);
            last_tr2_ag_gpu_us_.store(step_prof.tr2_ag_gpu_us, std::memory_order_relaxed);
            last_tr2_ag_wait_us_.store(step_prof.tr2_ag_wait_us, std::memory_order_relaxed);
            last_nvme_wait_us_.store(step_prof.nvme_wait_us, std::memory_order_relaxed);
            last_nvme_both_idle_us_.store(step_prof.nvme_both_idle_us, std::memory_order_relaxed);
            last_prof_layers_.store(step_prof.layers, std::memory_order_relaxed);
        }
        return true;
    }

    bool run_owned_layers_gpu_ptr(
        const ForwardContext & ctx,
        float *                hidden_sorted_ptr
    ) noexcept {
        const std::uint32_t T = ctx.total;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        LongVideoWorkspaceLayout lv_run{};
        if (reinterpret_cast<const std::uint8_t *>(hidden_sorted_ptr) == ws_streams_.ptr &&
            can_use_long_video_gpu(T, &lv_run)) {
            return run_long_video_owned_layers_gpu(lv_run, ctx);
        }
        if (!ensure_gpu_workspace(T)) {
            std::snprintf(last_err_, sizeof(last_err_), "ensure_gpu_workspace(T=%u)_failed", T);
            return false;
        }
        const bool v3 = use_v3_gpu();
        struct ScopedFastGemm {
            bool & flag;
            bool & cq4_flag;
            bool & nf3_flag;
            explicit ScopedFastGemm(bool & f, bool v, bool & cf, bool cv, bool & nf, bool nv) noexcept
                : flag(f), cq4_flag(cf), nf3_flag(nf) {
                flag     = v;
                cq4_flag = cv;
                nf3_flag = nv;
            }
            ~ScopedFastGemm() noexcept {
                flag     = false;
                cq4_flag = false;
                nf3_flag = false;
            }
        } fg_guard(active_fast_gemm_, v3 && ctx.use_fast_gemm,
                   active_compact_q4_, v3 && ctx.compact_q4_scale,
                   active_nf3_wire_,   v3 && ctx.use_nf3_wire_step);

        if (ctx.cache_sig == 0ull || ws_ctx_uploaded_sig_ != ctx.cache_sig) {
            std::memcpy(ws_perm_.ptr,     ctx.perm.data(),       T * sizeof(std::int32_t));
            std::memcpy(ws_inv_perm_.ptr, ctx.inv_perm.data(),   T * sizeof(std::int32_t));
            std::memcpy(ws_mod_.ptr,      ctx.mod_sorted.data(), T * sizeof(std::int32_t));
            std::memcpy(ws_rope_.ptr,     ctx.rope_seq.data(),   static_cast<std::size_t>(T) * hdr_.head_dim * sizeof(float));
            ws_ctx_uploaded_sig_ = ctx.cache_sig;
        }
        const bool in_place_uma = (reinterpret_cast<std::uint8_t *>(hidden_sorted_ptr) == ws_streams_.ptr);
        const bool str_bf16 = streams_v3_bf16();
        if (!in_place_uma) {
            if (str_bf16) {
                auto * dst_u16 = reinterpret_cast<std::uint16_t *>(ws_streams_.ptr);
                const std::size_t n_el = static_cast<std::size_t>(T) * W;
                for (std::size_t i = 0u; i < n_el; ++i) dst_u16[i] = magi2_fp32_to_bf16(hidden_sorted_ptr[i]);
            } else {
                std::memcpy(ws_streams_.ptr, hidden_sorted_ptr, static_cast<std::size_t>(T) * W * sizeof(float));
            }
        }

        const bool v5_ov = v3 && can_v5_overlap_tp2(T);
        const std::uint32_t v5_T_0 = ((T / 2u) + 63u) & ~63u;
        V10OverlapCarry v10_carry{};
        if (v5_ov) {
            if (prefetched_moe_entry_layer_ == UINT32_MAX) {
                (void)prefetch_first_moe_layer_entry();
            }
            v10_carry.io_prefetched_layer = prefetched_moe_entry_layer_;
            if (prefetched_moe_entry_layer_ != UINT32_MAX) {
                const std::uint32_t ent_n = (n_moe_banks_ >= 3u && hdr_.moe_num_heads >= 8u) ? std::min<std::uint32_t>(5u, n_moe_rings_) : 3u;
                const std::uint32_t n0 = std::min<std::uint32_t>(hdr_.moe_num_heads, ent_n);
                v10_carry.entry_io_mask = (n0 > 0u) ? ((1u << n0) - 1u) : 0u;
                for (std::uint32_t h = 0u; h < 5u; ++h) {
                    v10_carry.entry_io_seq[h] = prefetched_moe_entry_seq_[h];
                }
            }
            prefetched_moe_entry_layer_ = UINT32_MAX;
            for (auto & s : prefetched_moe_entry_seq_) s = 0u;
        }
        V5TransitionProfile step_prof{};
        vk_ctx_.reset_step_gpu_profile(ctx.profile_kernels);
        struct ScopedDetailKernelsReset {
            Magi2VulkanContext & vk;
            bool                 active;
            ~ScopedDetailKernelsReset() noexcept {
                if (active) vk.set_detail_kernels(false);
            }
        } detail_prof_guard{vk_ctx_, ctx.profile_kernels};

        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            active_nf3_wire_ = v3 && (ctx.use_nf3_wire_step ||
                (ctx.nf3_partial_landing && hdr_.num_layers_total >= 16u && (l + 2u < hdr_.num_layers_total)));
            if (active_layer_ctr_) active_layer_ctr_->store(l, std::memory_order_relaxed);
            const std::string pfx = "block.layers." + std::to_string(l) + ".";
            const TensorView * mhc_a_w = find_tensor(pfx + "mhc_attn.proj.weight");
            if (!mhc_a_w) {
                (void)moe_prefetcher_.wait();
                return false;
            }
            const std::uint32_t num_modality = (mhc_a_w->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
            const bool is_moe = (find_tensor(pfx + "mlp.split_linear.weight") != nullptr);

            if (v5_ov) {
                const bool has_next = (l + 1u <= hdr_.layer_end_inclusive);
                std::uint32_t next_num_modality = 1u;
                if (has_next) {
                    const TensorView * next_mhc_a = find_tensor("block.layers." + std::to_string(l + 1u) + ".mhc_attn.proj.weight");
                    if (!next_mhc_a) {
                        (void)moe_prefetcher_.wait();
                        return false;
                    }
                    next_num_modality = (next_mhc_a->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
                }
                if (!run_v5_overlapped_layer(l, num_modality, is_moe, has_next, next_num_modality,
                                             v5_T_0, ctx, v10_carry, step_prof)) {
                    (void)moe_prefetcher_.wait();
                    return false;
                }
            } else if (is_moe) {
                const bool moe_ok = v3 ? run_v3_moe_layer(l, num_modality, ctx)
                                       : run_gpu_moe_layer(l, num_modality, ctx);
                if (!moe_ok) return false;
            } else if (v3) {
                if (!vk_ctx_.begin_batch() ||
                    !record_v3_attention_block(l, num_modality, ctx, true) ||
                    !vk_ctx_.submit_and_wait()) {
                    if (last_err_[0] == '\0') {
                        std::snprintf(last_err_, sizeof(last_err_), "v3_dense_attn_L%u:%s", l, vk_ctx_.last_error());
                    }
                    return false;
                }
                if (!vk_ctx_.begin_batch() ||
                    !record_v3_dense_mlp_block(l, num_modality, ctx) ||
                    !vk_ctx_.submit_and_wait()) {
                    if (last_err_[0] == '\0') {
                        std::snprintf(last_err_, sizeof(last_err_), "v3_dense_mlp_L%u:%s", l, vk_ctx_.last_error());
                    }
                    return false;
                }
            } else {
                if (!vk_ctx_.begin_batch() ||
                    !record_gpu_attention_block(l, num_modality, ctx, true) ||
                    !vk_ctx_.submit_and_wait()) {
                    std::snprintf(last_err_, sizeof(last_err_), "dense_attn_L%u:%s", l, vk_ctx_.last_error());
                    return false;
                }
                if (!vk_ctx_.begin_batch() ||
                    !record_gpu_dense_mlp_block(l, num_modality, ctx) ||
                    !vk_ctx_.submit_and_wait()) {
                    std::snprintf(last_err_, sizeof(last_err_), "dense_mlp_L%u:%s", l, vk_ctx_.last_error());
                    return false;
                }
            }
        }

        (void)vk_ctx_.wait_submitted();
        {
            const GpuStepTimestampProfile gprof = vk_ctx_.snapshot_step_gpu_profile();
            std::lock_guard<std::mutex> lk(gpu_prof_mtx_);
            last_gpu_prof_ = gprof;
        }
        if (ctx.profile_kernels) {
            detail_prof_guard.active = false;
            vk_ctx_.set_detail_kernels(false);
        }
        if (v5_ov && step_prof.layers > 0u) {
            last_tr1_rs_gpu_us_.store(step_prof.tr1_rs_gpu_us, std::memory_order_relaxed);
            last_tr1_rs_wait_us_.store(step_prof.tr1_rs_wait_us, std::memory_order_relaxed);
            last_tr1_ag_gpu_us_.store(step_prof.tr1_ag_gpu_us, std::memory_order_relaxed);
            last_tr1_ag_wait_us_.store(step_prof.tr1_ag_wait_us, std::memory_order_relaxed);
            last_tr2_rs_gpu_us_.store(step_prof.tr2_rs_gpu_us, std::memory_order_relaxed);
            last_tr2_rs_wait_us_.store(step_prof.tr2_rs_wait_us, std::memory_order_relaxed);
            last_tr2_ag_gpu_us_.store(step_prof.tr2_ag_gpu_us, std::memory_order_relaxed);
            last_tr2_ag_wait_us_.store(step_prof.tr2_ag_wait_us, std::memory_order_relaxed);
            last_nvme_wait_us_.store(step_prof.nvme_wait_us, std::memory_order_relaxed);
            last_nvme_both_idle_us_.store(step_prof.nvme_both_idle_us, std::memory_order_relaxed);
            last_prof_layers_.store(step_prof.layers, std::memory_order_relaxed);
        }
        if (!in_place_uma) {
            if (str_bf16) {
                const auto * src_u16 = reinterpret_cast<const std::uint16_t *>(ws_streams_.ptr);
                const std::size_t n_el = static_cast<std::size_t>(T) * W;
                for (std::size_t i = 0u; i < n_el; ++i) hidden_sorted_ptr[i] = magi2_bf16_to_fp32(src_u16[i]);
            } else {
                std::memcpy(hidden_sorted_ptr, ws_streams_.ptr, static_cast<std::size_t>(T) * W * sizeof(float));
            }
        }
        return true;
    }
#endif

    // ---------------- CPU Reference / Mini-Fixture Fallback Path ----------------
    static void dequant_weight_row(
        int                  dtype,
        const std::uint8_t * row_ptr,
        std::uint32_t        cols,
        float *              out_f32
    ) noexcept {
        switch (dtype) {
            case MAGI2_DTYPE_F32:
                std::memcpy(out_f32, row_ptr, cols * sizeof(float));
                break;
            case MAGI2_DTYPE_F16: {
                const auto * h = reinterpret_cast<const std::uint16_t *>(row_ptr);
                for (std::uint32_t j = 0; j < cols; ++j) out_f32[j] = magi2_fp16_to_fp32(h[j]);
                break;
            }
            case MAGI2_DTYPE_BF16: {
                const auto * b = reinterpret_cast<const std::uint16_t *>(row_ptr);
                for (std::uint32_t j = 0; j < cols; ++j) out_f32[j] = magi2_bf16_to_fp32(b[j]);
                break;
            }
            case MAGI2_DTYPE_Q4_0:
                magi2_dequantize_row_q4_0(reinterpret_cast<const magi2_block_q4_0 *>(row_ptr), out_f32, cols);
                break;
            case MAGI2_DTYPE_Q8_0:
                magi2_dequantize_row_q8_0(reinterpret_cast<const magi2_block_q8_0 *>(row_ptr), out_f32, cols);
                break;
            case MAGI2_DTYPE_IQ4_XS:
                magi2_dequantize_row_iq4_xs(reinterpret_cast<const magi2_block_iq4_xs *>(row_ptr), out_f32, cols);
                break;
            case MAGI2_DTYPE_IQ2_XS:
                magi2_dequantize_row_iq2_xs(reinterpret_cast<const magi2_block_iq2_xs *>(row_ptr), out_f32, cols);
                break;
            default:
                std::memset(out_f32, 0, cols * sizeof(float));
                break;
        }
    }

    static std::size_t row_byte_stride(int dtype, std::uint32_t cols) noexcept {
        switch (dtype) {
            case MAGI2_DTYPE_F32:    return static_cast<std::size_t>(cols) * 4u;
            case MAGI2_DTYPE_F16:
            case MAGI2_DTYPE_BF16:   return static_cast<std::size_t>(cols) * 2u;
            case MAGI2_DTYPE_Q4_0:   return static_cast<std::size_t>(cols / 32u) * sizeof(magi2_block_q4_0);
            case MAGI2_DTYPE_Q8_0:   return static_cast<std::size_t>(cols / 32u) * sizeof(magi2_block_q8_0);
            case MAGI2_DTYPE_IQ4_XS: return static_cast<std::size_t>(cols / 256u) * sizeof(magi2_block_iq4_xs);
            case MAGI2_DTYPE_IQ2_XS: return static_cast<std::size_t>(cols / 256u) * sizeof(magi2_block_iq2_xs);
            default:                 return 0;
        }
    }

    static void linear_one_row(
        const TensorView &   w,
        std::uint32_t        out_features,
        std::uint32_t        in_features,
        const float *        x,
        float *              y,
        const float *        bias,
        std::vector<float> & scratch
    ) noexcept {
        if (scratch.size() < in_features) scratch.resize(in_features);
        const std::size_t rb = row_byte_stride(static_cast<int>(w.meta.dtype), in_features);
        for (std::uint32_t o = 0; o < out_features; ++o) {
            const float * w_row = nullptr;
            if (w.meta.dtype == MAGI2_DTYPE_F32) {
                w_row = reinterpret_cast<const float *>(w.data + static_cast<std::size_t>(o) * rb);
            } else {
                dequant_weight_row(static_cast<int>(w.meta.dtype), w.data + static_cast<std::size_t>(o) * rb,
                                   in_features, scratch.data());
                w_row = scratch.data();
            }
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            std::uint32_t j = 0;
            for (; j + 3u < in_features; j += 4u) {
                acc0 += x[j + 0u] * w_row[j + 0u];
                acc1 += x[j + 1u] * w_row[j + 1u];
                acc2 += x[j + 2u] * w_row[j + 2u];
                acc3 += x[j + 3u] * w_row[j + 3u];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3) + (bias ? bias[o] : 0.0f);
            for (; j < in_features; ++j) {
                acc += x[j] * w_row[j];
            }
            y[o] = acc;
        }
    }

    static void grouped_linear(
        const TensorView &     w,
        std::uint32_t          out_features,
        std::uint32_t          in_features,
        std::uint32_t          num_modality,
        const ForwardContext & ctx,
        const float *          x_sorted,
        float *                y_sorted,
        bool                   bf16_round_out
    ) noexcept {
        const std::uint32_t T = ctx.total;
        if (w.meta.dtype == MAGI2_DTYPE_W3A8 || w.meta.dtype == MAGI2_DTYPE_W4_INT8) {
            const int bits = (w.meta.dtype == MAGI2_DTYPE_W3A8) ? 3 : 4;
            const std::size_t total_w_rows = static_cast<std::size_t>(num_modality) * out_features;
            const auto * cb = reinterpret_cast<const float *>(w.data);
            const std::size_t q_stride = (bits == 3) ? ((static_cast<std::size_t>(in_features) * 3u) / 8u)
                                                     : (static_cast<std::size_t>(in_features) / 2u);
            const std::size_t sr_stride = static_cast<std::size_t>(in_features) / 16u;
            const std::uint8_t * q_base = w.data + MAGI2_PLANAR_CB_BYTES;
            const std::uint8_t * sr_base = q_base + total_w_rows * q_stride;
            const auto * sc_base = reinterpret_cast<const float *>(sr_base + total_w_rows * sr_stride);

            std::vector<float> x_rot(static_cast<std::size_t>(T) * in_features);
            std::memcpy(x_rot.data(), x_sorted, x_rot.size() * sizeof(float));
            for (std::uint32_t r = 0; r < T; ++r) {
                float * rr = x_rot.data() + static_cast<std::size_t>(r) * in_features;
                magi2_convrot256_inplace(rr, in_features);
                for (std::uint32_t j = 0; j < in_features; ++j) {
                    rr[j] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(rr[j]));
                }
            }
            std::vector<std::int8_t> w_i8(in_features);
            for (std::uint32_t m = 0; m < num_modality; ++m) {
                std::uint32_t r_begin = 0;
                std::uint32_t r_end = T;
                if (num_modality > 1u) {
                    for (std::uint32_t pm = 0; pm < m; ++pm) r_begin += ctx.sizes[pm];
                    r_end = r_begin + ctx.sizes[m];
                }
                if (r_begin >= r_end) continue;
                const std::size_t mod_row_off = static_cast<std::size_t>(m) * out_features;
                for (std::uint32_t o = 0; o < out_features; ++o) {
                    const std::size_t wr = mod_row_off + o;
                    magi2_unpack_row_int_grid(bits, q_base + wr * q_stride, sr_base + wr * sr_stride,
                                              cb, in_features, w_i8.data());
                    const float sc = sc_base[wr];
                    for (std::uint32_t r = r_begin; r < r_end; ++r) {
                        const float * xr = x_rot.data() + static_cast<std::size_t>(r) * in_features;
                        double acc = 0.0;
                        for (std::uint32_t j = 0; j < in_features; ++j) {
                            acc += static_cast<double>(xr[j]) * static_cast<double>(w_i8[j]);
                        }
                        float v = static_cast<float>(acc) * sc;
                        if (bf16_round_out) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
                        y_sorted[static_cast<std::size_t>(r) * out_features + o] = v;
                    }
                }
            }
            return;
        }

        const std::size_t rb = row_byte_stride(static_cast<int>(w.meta.dtype), in_features);
        std::vector<float> w_row_buf(in_features);

        for (std::uint32_t m = 0; m < num_modality; ++m) {
            std::uint32_t r_begin = 0;
            std::uint32_t r_end = T;
            if (num_modality > 1u) {
                for (std::uint32_t pm = 0; pm < m; ++pm) r_begin += ctx.sizes[pm];
                r_end = r_begin + ctx.sizes[m];
            }
            if (r_begin >= r_end) continue;
            const std::size_t mod_row_off = static_cast<std::size_t>(m) * out_features;

            for (std::uint32_t o = 0; o < out_features; ++o) {
                const std::uint8_t * raw_r = w.data + (mod_row_off + o) * rb;
                const float * wf = nullptr;
                if (w.meta.dtype == MAGI2_DTYPE_F32) {
                    wf = reinterpret_cast<const float *>(raw_r);
                } else {
                    dequant_weight_row(static_cast<int>(w.meta.dtype), raw_r, in_features, w_row_buf.data());
                    wf = w_row_buf.data();
                }
                for (std::uint32_t r = r_begin; r < r_end; ++r) {
                    const float * xr = x_sorted + static_cast<std::size_t>(r) * in_features;
                    double acc = 0.0;
                    for (std::uint32_t j = 0; j < in_features; ++j) {
                        acc += static_cast<double>(xr[j]) * static_cast<double>(wf[j]);
                    }
                    float v = static_cast<float>(acc);
                    if (bf16_round_out) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
                    y_sorted[static_cast<std::size_t>(r) * out_features + o] = v;
                }
            }
        }
    }

    static void rms_norm_modality(
        const float *          x,
        const TensorView *     weight,
        std::uint32_t          rows,
        std::uint32_t          dim,
        std::uint32_t          num_modality,
        const std::int32_t *   mod_sorted,
        float                  eps,
        bool                   bf16_round_out,
        float *                out
    ) noexcept {
        const float * wf = weight ? reinterpret_cast<const float *>(weight->data) : nullptr;
        for (std::uint32_t r = 0; r < rows; ++r) {
            const float * xr = x + static_cast<std::size_t>(r) * dim;
            float * yr = out + static_cast<std::size_t>(r) * dim;
            double sq = 0.0;
            for (std::uint32_t j = 0; j < dim; ++j) sq += static_cast<double>(xr[j]) * xr[j];
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / dim) + eps);
            const std::uint32_t m = (num_modality > 1u && mod_sorted) ? static_cast<std::uint32_t>(mod_sorted[r]) : 0u;
            const float * wm = wf ? (wf + static_cast<std::size_t>(m) * dim) : nullptr;
            for (std::uint32_t j = 0; j < dim; ++j) {
                float v = xr[j] * inv_rms * (wm ? wm[j] : 1.0f);
                if (bf16_round_out) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
                yr[j] = v;
            }
        }
    }

    static void swiglu7_chunked(
        const float * gate_up,
        std::uint32_t rows,
        std::uint32_t interm,
        bool          bf16_round_out,
        float *       out
    ) noexcept {
        for (std::uint32_t r = 0; r < rows; ++r) {
            const float * gu = gate_up + static_cast<std::size_t>(r) * (2u * interm);
            float * dst = out + static_cast<std::size_t>(r) * interm;
            for (std::uint32_t j = 0; j < interm; ++j) {
                const float g = std::min(gu[j], 7.0f);
                const float u = std::max(-7.0f, std::min(gu[interm + j], 7.0f));
                const float sig = 1.0f / (1.0f + std::exp(-1.702f * g));
                float v = g * sig * (u + 1.0f);
                if (bf16_round_out) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
                dst[j] = v;
            }
        }
    }

    void mhc_pre(
        const TensorView &     proj_w,
        const TensorView &     proj_b,
        std::uint32_t          num_modality,
        const ForwardContext & ctx,
        const float *          streams,
        std::vector<float> &   h_post,
        std::vector<float> &   h_res,
        std::vector<float> &   branch_x
    ) const noexcept {
        const std::uint32_t T = ctx.total;
        const std::uint32_t N = hdr_.num_streams;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t W = N * C;
        const std::uint32_t P = 2u * N + N * N;

        std::vector<float> s_norm(static_cast<std::size_t>(T) * W);
        rms_norm_modality(streams, nullptr, T, W, 1u, nullptr, 1e-6f, false, s_norm.data());

        std::vector<float> logits(static_cast<std::size_t>(T) * P);
        grouped_linear(proj_w, P, W, num_modality, ctx, s_norm.data(), logits.data(), false);
        const auto * bias = reinterpret_cast<const float *>(proj_b.data);

        h_post.resize(static_cast<std::size_t>(T) * N);
        h_res.resize(static_cast<std::size_t>(T) * N * N);
        branch_x.assign(static_cast<std::size_t>(T) * C, 0.0f);

        for (std::uint32_t t = 0; t < T; ++t) {
            float * lg = logits.data() + static_cast<std::size_t>(t) * P;
            for (std::uint32_t k = 0; k < P; ++k) lg[k] += bias[k];

            float pre_sig[4];
            for (std::uint32_t i = 0; i < N; ++i) {
                const float ps = 1.0f / (1.0f + std::exp(-lg[i]));
                pre_sig[i] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(ps));
                const float po = 2.0f / (1.0f + std::exp(-lg[N + i]));
                h_post[t * N + i] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(po));
            }

            float mat[16];
            for (std::uint32_t r = 0; r < N; ++r) {
                float rmax = lg[2u * N + r * N];
                for (std::uint32_t c = 1; c < N; ++c) rmax = std::max(rmax, lg[2u * N + r * N + c]);
                float rsum = 0.0f;
                for (std::uint32_t c = 0; c < N; ++c) {
                    const float e = std::exp(lg[2u * N + r * N + c] - rmax);
                    mat[r * N + c] = e;
                    rsum += e;
                }
                for (std::uint32_t c = 0; c < N; ++c) {
                    mat[r * N + c] = mat[r * N + c] / rsum + 1e-12f;
                }
            }
            for (int it = 0; it < 20; ++it) {
                for (std::uint32_t c = 0; c < N; ++c) {
                    float csum = 1e-12f;
                    for (std::uint32_t r = 0; r < N; ++r) csum += mat[r * N + c];
                    for (std::uint32_t r = 0; r < N; ++r) mat[r * N + c] /= csum;
                }
                for (std::uint32_t r = 0; r < N; ++r) {
                    float rsum = 1e-12f;
                    for (std::uint32_t c = 0; c < N; ++c) rsum += mat[r * N + c];
                    for (std::uint32_t c = 0; c < N; ++c) mat[r * N + c] /= rsum;
                }
            }
            for (std::uint32_t idx = 0; idx < N * N; ++idx) {
                h_res[t * N * N + idx] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(mat[idx]));
            }

            const float * st = streams + static_cast<std::size_t>(t) * W;
            float * bx = branch_x.data() + static_cast<std::size_t>(t) * C;
            for (std::uint32_t c = 0; c < C; ++c) {
                float mix = 0.0f;
                for (std::uint32_t i = 0; i < N; ++i) {
                    mix += pre_sig[i] * st[i * C + c];
                }
                bx[c] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(mix));
            }
        }
    }

    void mhc_post(
        std::uint32_t              T,
        const std::vector<float> & branch_out,
        const std::vector<float> & h_post,
        const std::vector<float> & h_res,
        std::vector<float> &       streams
    ) const noexcept {
        const std::uint32_t N = hdr_.num_streams;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t W = N * C;
        std::vector<float> old_s(W);

        for (std::uint32_t t = 0; t < T; ++t) {
            float * st = streams.data() + static_cast<std::size_t>(t) * W;
            std::memcpy(old_s.data(), st, W * sizeof(float));
            const float * bo = branch_out.data() + static_cast<std::size_t>(t) * C;
            const float * hp = h_post.data() + static_cast<std::size_t>(t) * N;
            const float * hr = h_res.data() + static_cast<std::size_t>(t) * N * N;

            for (std::uint32_t i = 0; i < N; ++i) {
                for (std::uint32_t c = 0; c < C; ++c) {
                    float acc = hp[i] * bo[c];
                    for (std::uint32_t j = 0; j < N; ++j) {
                        acc += hr[i * N + j] * old_s[j * C + c];
                    }
                    st[i * C + c] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(acc));
                }
            }
        }
    }

    bool run_attention_cpu(
        std::uint32_t              layer_idx,
        std::uint32_t              num_modality,
        const ForwardContext &     ctx,
        const std::vector<float> & x_in,
        std::vector<float> &       attn_out
    ) const noexcept {
        const std::string pfx = "block.layers." + std::to_string(layer_idx) + ".attention.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * lin_g = find_tensor(pfx + "linear_g.weight");
        const TensorView * qkv_w = find_tensor(pfx + "linear_qkv.weight");
        const TensorView * prj_w = find_tensor(pfx + "linear_proj.weight");
        const TensorView * q_n   = find_tensor(pfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(pfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(pfx + "sinks");
        if (!pre_n || !lin_g || !qkv_w || !prj_w || !q_n || !k_n || !snk_t) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t Hq = hdr_.num_heads_q;
        const std::uint32_t Hkv = hdr_.num_heads_kv;
        const std::uint32_t D = hdr_.head_dim;
        const std::uint32_t Qsz = Hq * D;
        const std::uint32_t KVsz = Hkv * D;
        const std::uint32_t QKVsz = Qsz + 2u * KVsz;

        std::vector<float> x_norm(static_cast<std::size_t>(T) * C);
        rms_norm_modality(x_in.data(), pre_n, T, C, num_modality, ctx.mod_sorted.data(), 1e-6f, true, x_norm.data());

        std::vector<float> g_sorted(static_cast<std::size_t>(T) * Hq);
        grouped_linear(*lin_g, Hq, C, num_modality, ctx, x_norm.data(), g_sorted.data(), false);

        std::vector<float> qkv_sorted(static_cast<std::size_t>(T) * QKVsz);
        grouped_linear(*qkv_w, QKVsz, C, num_modality, ctx, x_norm.data(), qkv_sorted.data(), true);

        std::vector<float> q_seq(static_cast<std::size_t>(T) * Qsz, 0.0f);
        std::vector<float> k_seq(static_cast<std::size_t>(T) * KVsz, 0.0f);
        std::vector<float> v_seq(static_cast<std::size_t>(T) * KVsz, 0.0f);
        const auto * qnw = reinterpret_cast<const float *>(q_n->data);
        const auto * knw = reinterpret_cast<const float *>(k_n->data);
        const std::uint32_t g_hq = global_num_heads_q();
        const std::uint32_t rope_dim = (g_hq > 0u && (C % g_hq) == 0u) ? (C / g_hq) : D;
        const std::uint32_t half_r = rope_dim / 2u;

        for (std::uint32_t sr = 0; sr < T; ++sr) {
            const std::uint32_t seq_r = static_cast<std::uint32_t>(ctx.perm[sr]);
            const std::uint32_t m = (num_modality > 1u) ? static_cast<std::uint32_t>(ctx.mod_sorted[sr]) : 0u;
            const float * qkv_r = qkv_sorted.data() + static_cast<std::size_t>(sr) * QKVsz;
            const float * rp = ctx.rope_seq.data() + static_cast<std::size_t>(seq_r) * D;

            for (std::uint32_t h = 0; h < Hq; ++h) {
                const float * qh = qkv_r + h * D;
                double sq = 0.0;
                for (std::uint32_t d = 0; d < D; ++d) sq += static_cast<double>(qh[d]) * qh[d];
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / D) + 1e-6f);
                float * dst = q_seq.data() + (static_cast<std::size_t>(seq_r) * Hq + h) * D;
                for (std::uint32_t d = 0; d < half_r; ++d) {
                    const float x1 = qh[d] * inv_rms * qnw[m * D + d];
                    const float x2 = qh[half_r + d] * inv_rms * qnw[m * D + half_r + d];
                    const float sn = rp[d];
                    const float cs = rp[half_r + d];
                    dst[d]          = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x1 * cs - x2 * sn));
                    dst[half_r + d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x2 * cs + x1 * sn));
                }
                for (std::uint32_t d = 2u * half_r; d < D; ++d) {
                    dst[d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(qh[d] * inv_rms * qnw[m * D + d]));
                }
            }
            for (std::uint32_t h = 0; h < Hkv; ++h) {
                const float * kh = qkv_r + Qsz + h * D;
                double sq = 0.0;
                for (std::uint32_t d = 0; d < D; ++d) sq += static_cast<double>(kh[d]) * kh[d];
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / D) + 1e-6f);
                float * kdst = k_seq.data() + (static_cast<std::size_t>(seq_r) * Hkv + h) * D;
                for (std::uint32_t d = 0; d < half_r; ++d) {
                    const float x1 = kh[d] * inv_rms * knw[m * D + d];
                    const float x2 = kh[half_r + d] * inv_rms * knw[m * D + half_r + d];
                    const float sn = rp[d];
                    const float cs = rp[half_r + d];
                    kdst[d]          = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x1 * cs - x2 * sn));
                    kdst[half_r + d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x2 * cs + x1 * sn));
                }
                for (std::uint32_t d = 2u * half_r; d < D; ++d) {
                    kdst[d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(kh[d] * inv_rms * knw[m * D + d]));
                }
                const float * vh = qkv_r + Qsz + KVsz + h * D;
                float * vdst = v_seq.data() + (static_cast<std::size_t>(seq_r) * Hkv + h) * D;
                std::memcpy(vdst, vh, D * sizeof(float));
            }
        }

        const auto * sinks = reinterpret_cast<const float *>(snk_t->data);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const std::uint32_t gqa_ratio = Hq / Hkv;
        std::vector<float> gated_sorted(static_cast<std::size_t>(T) * Qsz, 0.0f);
        std::vector<float> acc_d(D);

        for (std::uint32_t seq_r = 0; seq_r < ctx.valid; ++seq_r) {
            const std::uint32_t sr = static_cast<std::uint32_t>(ctx.inv_perm[seq_r]);
            for (std::uint32_t h = 0; h < Hq; ++h) {
                const std::uint32_t kvh = h / gqa_ratio;
                const float * qh = q_seq.data() + (static_cast<std::size_t>(seq_r) * Hq + h) * D;
                float m_i = -1.0e30f;
                float l_i = 0.0f;
                std::memset(acc_d.data(), 0, D * sizeof(float));

                for (std::uint32_t kv_r = 0; kv_r < ctx.valid; ++kv_r) {
                    const float * kh = k_seq.data() + (static_cast<std::size_t>(kv_r) * Hkv + kvh) * D;
                    const float * vh = v_seq.data() + (static_cast<std::size_t>(kv_r) * Hkv + kvh) * D;
                    double dot = 0.0;
                    for (std::uint32_t d = 0; d < D; ++d) dot += static_cast<double>(qh[d]) * kh[d];
                    const float score = static_cast<float>(dot) * sm_scale;
                    const float m_new = std::max(m_i, score);
                    const float alpha = std::exp(m_i - m_new);
                    const float p = std::exp(score - m_new);
                    l_i = l_i * alpha + p;
                    for (std::uint32_t d = 0; d < D; ++d) {
                        acc_d[d] = acc_d[d] * alpha + p * vh[d];
                    }
                    m_i = m_new;
                }

                const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                const float lse = m_i + std::log(std::max(l_i, 1.0e-30f));
                const float sink_w = 1.0f / (1.0f + std::exp(-(lse - sinks[h])));
                const float gv = g_sorted[static_cast<std::size_t>(sr) * Hq + h];
                const float gate_sig = 1.0f / (1.0f + std::exp(-gv));

                float * dst = gated_sorted.data() + (static_cast<std::size_t>(sr) * Hq + h) * D;
                for (std::uint32_t d = 0; d < D; ++d) {
                    const float out_bf16 = magi2_bf16_to_fp32(magi2_fp32_to_bf16(acc_d[d] * inv_l * sink_w));
                    dst[d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(out_bf16 * gate_sig));
                }
            }
        }

        attn_out.resize(static_cast<std::size_t>(T) * C);
        grouped_linear(*prj_w, C, Qsz, num_modality, ctx, gated_sorted.data(), attn_out.data(), true);
        return true;
    }

    bool run_dense_mlp_cpu(
        std::uint32_t              layer_idx,
        std::uint32_t              num_modality,
        const ForwardContext &     ctx,
        const std::vector<float> & x_in,
        std::vector<float> &       mlp_out
    ) const noexcept {
        const std::string pfx = "block.layers." + std::to_string(layer_idx) + ".mlp.";
        const TensorView * pre_n = find_tensor(pfx + "pre_norm.weight");
        const TensorView * gu_w  = find_tensor(pfx + "gate_up_proj.weight");
        const TensorView * dn_w  = find_tensor(pfx + "down_proj.weight");
        if (!pre_n || !gu_w || !dn_w) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t F = hdr_.intermediate_size;

        std::vector<float> x_norm(static_cast<std::size_t>(T) * C);
        rms_norm_modality(x_in.data(), pre_n, T, C, num_modality, ctx.mod_sorted.data(), 1e-6f, true, x_norm.data());

        std::vector<float> gu(static_cast<std::size_t>(T) * 2u * F);
        grouped_linear(*gu_w, 2u * F, C, num_modality, ctx, x_norm.data(), gu.data(), true);

        std::vector<float> act(static_cast<std::size_t>(T) * F);
        swiglu7_chunked(gu.data(), T, F, true, act.data());

        mlp_out.resize(static_cast<std::size_t>(T) * C);
        grouped_linear(*dn_w, C, F, num_modality, ctx, act.data(), mlp_out.data(), true);
        return true;
    }

    bool run_moe_mlp_cpu(
        std::uint32_t              layer_idx,
        const ForwardContext &     ctx,
        const std::vector<float> & x_in,
        std::vector<float> &       mlp_out
    ) noexcept {
        const std::string pfx = "block.layers." + std::to_string(layer_idx) + ".mlp.";
        const TensorView * pre_n   = find_tensor(pfx + "pre_norm.weight");
        const TensorView * split_w = find_tensor(pfx + "split_linear.weight");
        const TensorView * merge_w = find_tensor(pfx + "merge_linear.weight");
        const TensorView * rtr_w   = find_tensor(pfx + "moe_mlp.router.weight");
        const TensorView * rtr_b   = find_tensor(pfx + "moe_mlp.router.expert_bias");
        const TensorView * s_gu    = find_tensor(pfx + "shared_gate_up_proj.weight");
        const TensorView * s_dn    = find_tensor(pfx + "shared_down_proj.weight");
        const TensorView * m_gu    = find_tensor(pfx + "modality_gate_up_proj.weight");
        const TensorView * m_dn    = find_tensor(pfx + "modality_down_proj.weight");
        if (!pre_n || !split_w || !merge_w || !rtr_w || !rtr_b || !s_gu || !s_dn || !m_gu || !m_dn) return false;
        if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t mid = hdr_.split_merge_size;
        const std::uint32_t H = hdr_.moe_num_heads;
        const std::uint32_t E = hdr_.moe_experts_per_head;
        const std::uint32_t K = hdr_.moe_top_k;
        const std::uint32_t d = mid / H;
        const std::uint32_t f_exp = hdr_.moe_expert_interm;
        const std::uint32_t f_shr = hdr_.shared_expert_interm;
        const std::uint32_t f_mod = hdr_.modality_expert_interm;

        std::vector<float> x_norm(static_cast<std::size_t>(T) * C);
        rms_norm_modality(x_in.data(), pre_n, T, C, MAGI2_NUM_MODALITIES, ctx.mod_sorted.data(), 1e-6f, true, x_norm.data());

        std::vector<float> s_gu_buf(static_cast<std::size_t>(T) * 2u * f_shr);
        grouped_linear(*s_gu, 2u * f_shr, C, 1u, ctx, x_norm.data(), s_gu_buf.data(), true);
        std::vector<float> s_act(static_cast<std::size_t>(T) * f_shr);
        swiglu7_chunked(s_gu_buf.data(), T, f_shr, true, s_act.data());
        std::vector<float> shared_out(static_cast<std::size_t>(T) * C);
        grouped_linear(*s_dn, C, f_shr, 1u, ctx, s_act.data(), shared_out.data(), true);

        std::vector<float> m_gu_buf(static_cast<std::size_t>(T) * 2u * f_mod);
        grouped_linear(*m_gu, 2u * f_mod, C, MAGI2_NUM_MODALITIES, ctx, x_norm.data(), m_gu_buf.data(), true);
        std::vector<float> m_act(static_cast<std::size_t>(T) * f_mod);
        swiglu7_chunked(m_gu_buf.data(), T, f_mod, true, m_act.data());
        std::vector<float> mod_out(static_cast<std::size_t>(T) * C);
        grouped_linear(*m_dn, C, f_mod, MAGI2_NUM_MODALITIES, ctx, m_act.data(), mod_out.data(), true);

        std::vector<float> split_x(static_cast<std::size_t>(T) * mid);
        grouped_linear(*split_w, mid, C, 1u, ctx, x_norm.data(), split_x.data(), true);

        std::vector<float> heads_out(static_cast<std::size_t>(T) * mid, 0.0f);
        const auto * router_w = reinterpret_cast<const float *>(rtr_w->data);
        const auto * router_b = reinterpret_cast<const float *>(rtr_b->data);
        const DirectMoeBundleReader & reader = moe_readers_[layer_idx];
        const Magi2MoeBundleHeader & mhdr = reader.header();
        const int exp_dtype = static_cast<int>(mhdr.dtype);
        const bool is_qtip = (exp_dtype == MAGI2_DTYPE_QTIP_2BIT);
        const bool is_w3a8 = (exp_dtype == MAGI2_DTYPE_W3A8);
        const bool need_rot = (is_qtip || is_w3a8);
        const float * qtip_gu_lut = is_qtip ? reader.qtip_luts() : nullptr;
        const float * qtip_dn_lut = is_qtip ? (reader.qtip_luts() + MAGI2_QTIP_LUT_FLOATS) : nullptr;
        const float * w3_gu_cb = is_w3a8 ? reader.w3a8_codebooks() : nullptr;
        const float * w3_dn_cb = (is_w3a8 && w3_gu_cb) ? (w3_gu_cb + 8u) : nullptr;
        const std::size_t gu_rb = need_rot ? 0u : row_byte_stride(exp_dtype, d);
        const std::size_t dn_rb = need_rot ? 0u : row_byte_stride(exp_dtype, f_exp);

        struct Assignment {
            std::uint32_t tok;
            float         prob;
        };
        std::vector<std::vector<Assignment>> buckets(E);
        std::vector<std::pair<float, std::uint32_t>> cand(E);
        std::vector<float> raw_scores(E);
        std::vector<float> w_row_d(d);
        std::vector<float> w_row_f(f_exp);
        std::vector<std::int8_t> i8_d(d);
        std::vector<std::int8_t> i8_f(f_exp);
        std::vector<float> exp_hidden(f_exp);
        std::vector<float> xh_rot(d);

        std::uint32_t ring_idx = 0;
        for (std::uint32_t h = 0; h < H; ++h) {
            for (auto & b : buckets) b.clear();

            for (std::uint32_t s = 0; s < T; ++s) {
                const float * xh = split_x.data() + static_cast<std::size_t>(s) * mid + h * d;
                for (std::uint32_t e = 0; e < E; ++e) {
                    const float * rw = router_w + static_cast<std::size_t>(h * E + e) * d;
                    double dot = 0.0;
                    for (std::uint32_t j = 0; j < d; ++j) dot += static_cast<double>(xh[j]) * rw[j];
                    const float sc = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
                    raw_scores[e] = sc;
                    cand[e] = {sc + router_b[h * E + e], e};
                }
                std::partial_sort(cand.begin(), cand.begin() + K, cand.end(),
                                  [](const auto & a, const auto & b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                float l1 = 0.0f;
                for (std::uint32_t k = 0; k < K; ++k) l1 += raw_scores[cand[k].second];
                const float inv_l1 = hdr_.moe_route_scale / std::max(l1, 1e-12f);
                for (std::uint32_t k = 0; k < K; ++k) {
                    const std::uint32_t eid = cand[k].second;
                    buckets[eid].push_back({s, raw_scores[eid] * inv_l1});
                }
            }

            for (std::uint32_t e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                AlignedBuffer & slot = moe_ring_[ring_idx & 1u];
                ++ring_idx;
                if (!reader.read_expert_span(h * E + e, 1u, slot)) {
                    return false;
                }
                const std::uint8_t * gu_base = slot.data();
                const std::uint8_t * dn_base = slot.data() + mhdr.gate_up_bytes;

                for (const Assignment & asg : buckets[e]) {
                    const float * xh = split_x.data() + static_cast<std::size_t>(asg.tok) * mid + h * d;
                    const float * x_use = xh;
                    if (need_rot) {
                        std::memcpy(xh_rot.data(), xh, d * sizeof(float));
                        magi2_convrot256_inplace(xh_rot.data(), d);
                        for (float & v : xh_rot) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
                        x_use = xh_rot.data();
                    }

                    for (std::uint32_t o = 0; o < f_exp; ++o) {
                        if (is_qtip) {
                            const std::size_t gu_rows = 2u * f_exp;
                            const std::size_t r_pk = d >> 2u;
                            const std::size_t r_sr = d >> 6u;
                            const auto * sc_arr = reinterpret_cast<const float *>(gu_base + gu_rows * (r_pk + r_sr));
                            magi2_dequantize_row_qtip_2bit(
                                gu_base + o * r_pk, gu_base + gu_rows * r_pk + o * r_sr,
                                sc_arr[o], qtip_gu_lut, d, w_row_d.data());
                        } else if (is_w3a8) {
                            const std::size_t gu_rows = 2u * f_exp;
                            const std::size_t r_q = (static_cast<std::size_t>(d) * 3u) >> 3u;
                            const std::size_t r_sr = d >> 4u;
                            const auto * sc_arr = reinterpret_cast<const float *>(gu_base + gu_rows * (r_q + r_sr));
                            magi2_unpack_row_int_grid(3, gu_base + o * r_q, gu_base + gu_rows * r_q + o * r_sr,
                                                      w3_gu_cb, d, i8_d.data());
                            for (std::uint32_t j = 0; j < d; ++j) w_row_d[j] = static_cast<float>(i8_d[j]) * sc_arr[o];
                        } else {
                            dequant_weight_row(exp_dtype, gu_base + static_cast<std::size_t>(o) * gu_rb, d, w_row_d.data());
                        }
                        double g_acc = 0.0;
                        for (std::uint32_t j = 0; j < d; ++j) g_acc += static_cast<double>(x_use[j]) * w_row_d[j];

                        if (is_qtip) {
                            const std::size_t gu_rows = 2u * f_exp;
                            const std::size_t r_pk = d >> 2u;
                            const std::size_t r_sr = d >> 6u;
                            const std::size_t r2 = f_exp + o;
                            const auto * sc_arr = reinterpret_cast<const float *>(gu_base + gu_rows * (r_pk + r_sr));
                            magi2_dequantize_row_qtip_2bit(
                                gu_base + r2 * r_pk, gu_base + gu_rows * r_pk + r2 * r_sr,
                                sc_arr[r2], qtip_gu_lut, d, w_row_d.data());
                        } else if (is_w3a8) {
                            const std::size_t gu_rows = 2u * f_exp;
                            const std::size_t r_q = (static_cast<std::size_t>(d) * 3u) >> 3u;
                            const std::size_t r_sr = d >> 4u;
                            const std::size_t r2 = f_exp + o;
                            const auto * sc_arr = reinterpret_cast<const float *>(gu_base + gu_rows * (r_q + r_sr));
                            magi2_unpack_row_int_grid(3, gu_base + r2 * r_q, gu_base + gu_rows * r_q + r2 * r_sr,
                                                      w3_gu_cb, d, i8_d.data());
                            for (std::uint32_t j = 0; j < d; ++j) w_row_d[j] = static_cast<float>(i8_d[j]) * sc_arr[r2];
                        } else {
                            dequant_weight_row(exp_dtype, gu_base + static_cast<std::size_t>(f_exp + o) * gu_rb, d, w_row_d.data());
                        }
                        double u_acc = 0.0;
                        for (std::uint32_t j = 0; j < d; ++j) u_acc += static_cast<double>(x_use[j]) * w_row_d[j];

                        const float g = std::min(static_cast<float>(g_acc), 7.0f);
                        const float u = std::max(-7.0f, std::min(static_cast<float>(u_acc), 7.0f));
                        const float sig = 1.0f / (1.0f + std::exp(-1.702f * g));
                        exp_hidden[o] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(g * sig * (u + 1.0f)));
                    }

                    if (need_rot) {
                        magi2_convrot256_inplace(exp_hidden.data(), f_exp);
                        for (float & v : exp_hidden) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
                    }

                    float * yh = heads_out.data() + static_cast<std::size_t>(asg.tok) * mid + h * d;
                    for (std::uint32_t o = 0; o < d; ++o) {
                        if (is_qtip) {
                            const std::size_t dn_rows = d;
                            const std::size_t r_pk = f_exp >> 2u;
                            const std::size_t r_sr = f_exp >> 6u;
                            const auto * sc_arr = reinterpret_cast<const float *>(dn_base + dn_rows * (r_pk + r_sr));
                            magi2_dequantize_row_qtip_2bit(
                                dn_base + o * r_pk, dn_base + dn_rows * r_pk + o * r_sr,
                                sc_arr[o], qtip_dn_lut, f_exp, w_row_f.data());
                        } else if (is_w3a8) {
                            const std::size_t dn_rows = d;
                            const std::size_t r_q = (static_cast<std::size_t>(f_exp) * 3u) >> 3u;
                            const std::size_t r_sr = f_exp >> 4u;
                            const auto * sc_arr = reinterpret_cast<const float *>(dn_base + dn_rows * (r_q + r_sr));
                            magi2_unpack_row_int_grid(3, dn_base + o * r_q, dn_base + dn_rows * r_q + o * r_sr,
                                                      w3_dn_cb, f_exp, i8_f.data());
                            for (std::uint32_t j = 0; j < f_exp; ++j) w_row_f[j] = static_cast<float>(i8_f[j]) * sc_arr[o];
                        } else {
                            dequant_weight_row(exp_dtype, dn_base + static_cast<std::size_t>(o) * dn_rb, f_exp, w_row_f.data());
                        }
                        double d_acc = 0.0;
                        for (std::uint32_t j = 0; j < f_exp; ++j) d_acc += static_cast<double>(exp_hidden[j]) * w_row_f[j];
                        const float out_bf16 = magi2_bf16_to_fp32(magi2_fp32_to_bf16(static_cast<float>(d_acc)));
                        yh[o] += asg.prob * out_bf16;
                    }
                }
            }
        }

        for (float & v : heads_out) v = magi2_bf16_to_fp32(magi2_fp32_to_bf16(v));
        std::vector<float> routed_out(static_cast<std::size_t>(T) * C);
        grouped_linear(*merge_w, C, mid, 1u, ctx, heads_out.data(), routed_out.data(), true);

        mlp_out.resize(static_cast<std::size_t>(T) * C);
        for (std::size_t i = 0; i < mlp_out.size(); ++i) {
            const float sm = magi2_bf16_to_fp32(magi2_fp32_to_bf16(shared_out[i] + mod_out[i]));
            mlp_out[i] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(routed_out[i] + sm));
        }
        return true;
    }

    bool cpu_tp2_allreduce_f32(std::vector<float> & branch_out) const noexcept {
        if (!is_tp2()) return true;
        if (!tp_comm_.exchange) return false;
        const std::size_t n = branch_out.size();
        const std::size_t half = n / 2u;
        const std::size_t own_off  = (hdr_.tp_rank == 0u) ? 0u : half;
        const std::size_t send_off = (hdr_.tp_rank == 0u) ? half : 0u;

        std::vector<std::uint16_t> loc_bf16(n);
        for (std::size_t i = 0; i < n; ++i) loc_bf16[i] = magi2_fp32_to_bf16(branch_out[i]);
        std::vector<std::uint16_t> rx_bf16(half);
        if (!tp_comm_.exchange(tp_comm_.user, loc_bf16.data() + send_off, rx_bf16.data(), half * sizeof(std::uint16_t))) {
            return false;
        }
        for (std::size_t i = 0; i < half; ++i) {
            const float s = magi2_bf16_to_fp32(loc_bf16[own_off + i]) + magi2_bf16_to_fp32(rx_bf16[i]);
            loc_bf16[own_off + i] = magi2_fp32_to_bf16(s);
        }
        if (!tp_comm_.exchange(tp_comm_.user, loc_bf16.data() + own_off, loc_bf16.data() + send_off, half * sizeof(std::uint16_t))) {
            return false;
        }
        for (std::size_t i = 0; i < n; ++i) branch_out[i] = magi2_bf16_to_fp32(loc_bf16[i]);
        return true;
    }

    bool run_single_layer_cpu(
        std::uint32_t          layer_idx,
        const ForwardContext & ctx,
        std::vector<float> &   streams
    ) noexcept {
        if (active_layer_ctr_) active_layer_ctr_->store(layer_idx, std::memory_order_relaxed);
        const std::string pfx = "block.layers." + std::to_string(layer_idx) + ".";
        const TensorView * mhc_a_w = find_tensor(pfx + "mhc_attn.proj.weight");
        const TensorView * mhc_a_b = find_tensor(pfx + "mhc_attn.bias");
        const TensorView * mhc_m_w = find_tensor(pfx + "mhc_mlp.proj.weight");
        const TensorView * mhc_m_b = find_tensor(pfx + "mhc_mlp.bias");
        if (!mhc_a_w || !mhc_a_b || !mhc_m_w || !mhc_m_b) return false;

        const std::uint32_t num_modality = (mhc_a_w->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
        const bool is_moe = (find_tensor(pfx + "mlp.split_linear.weight") != nullptr);

        std::vector<float> h_post, h_res, branch_in, branch_out;
        mhc_pre(*mhc_a_w, *mhc_a_b, num_modality, ctx, streams.data(), h_post, h_res, branch_in);
        if (!run_attention_cpu(layer_idx, num_modality, ctx, branch_in, branch_out)) return false;
        if (!cpu_tp2_allreduce_f32(branch_out)) return false;
        mhc_post(ctx.total, branch_out, h_post, h_res, streams);

        mhc_pre(*mhc_m_w, *mhc_m_b, num_modality, ctx, streams.data(), h_post, h_res, branch_in);
        if (is_moe) {
            if (!run_moe_mlp_cpu(layer_idx, ctx, branch_in, branch_out)) return false;
        } else {
            if (!run_dense_mlp_cpu(layer_idx, num_modality, ctx, branch_in, branch_out)) return false;
        }
        if (!cpu_tp2_allreduce_f32(branch_out)) return false;
        mhc_post(ctx.total, branch_out, h_post, h_res, streams);
        return true;
    }

    std::string                        runtime_dir_;
    Magi2TrunkHeader                   hdr_{};
    std::vector<AlignedBuffer>         banks_;
    std::vector<std::uint64_t>         bank_used_;
    std::vector<TensorView>            tensors_;
    std::vector<DirectMoeBundleReader> moe_readers_;
    StripedMoeStore                    moe_stripe_store_;
    std::atomic<std::uint32_t>         stripe_build_progress_{0u};
    AlignedBuffer                      moe_ring_[2];
    Magi2VulkanContext                 vk_ctx_;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
    struct MoeCacheSlot {
        std::uint32_t layer_idx = UINT32_MAX;
        std::uint32_t head_idx  = UINT32_MAX;
        std::uint32_t bank_idx  = 0u;
        std::size_t   byte_off  = 0u;
        std::size_t   byte_len  = 0u;
        std::size_t   lead_off  = 0u;
        bool          populated = false;
    };
    enum TrunkUnpackSlot : std::uint32_t {
        kTrkDefault  = 0u,
        kTrkMoeSplit = 1u,
        kTrkMoeSGu   = 2u,
        kTrkMoeMGu   = 3u,
        kTrkMoeSDn   = 4u,
        kTrkMoeMDn   = 5u,
        kTrkMoeMerge = 6u,
        kTrkAttnQkv  = 7u,
        kTrkAttnPrj  = 8u,
        kTrkAux      = 9u,
        kTrkSlotCnt  = 10u,
    };
    std::vector<UmaBuffer>             gpu_banks_;
    UmaBuffer                          gpu_moe_ring_[5];
    std::size_t                        gpu_moe_ring_lead_[5]{};
    UmaBuffer                          gpu_moe_luts_;
    std::vector<UmaBuffer>             gpu_moe_cache_banks_;
    std::vector<MoeCacheSlot>          gpu_moe_cache_slots_;
    UmaBuffer                          ws_streams_buf_;
    UmaBuffer                          ws_branch_buf_;
    UmaBuffer                          ws_scratch_a_buf_;
    UmaBuffer                          ws_scratch_c_buf_;
    UmaBuffer                          ws_scratch_bcd_buf_;
    UmaBuffer                          ws_moe_buf_;
    UmaBuffer                          ws_v3_buf_;
    UmaBuffer                          ws_moe_unpack_buf_[4];
    UmaBuffer                          ws_tp_wire_buf_;
    UmaBuffer                          ws_host_rb_buf_;
    std::uint32_t                      n_moe_banks_ = 2u;
    std::uint32_t                      n_moe_rings_ = 3u;
    bool                               ws_half_moe_interm_ = false;
    std::uint32_t                      ws_cap_tokens_ = 0;
    std::uint64_t                      ws_ctx_uploaded_sig_ = 0ull;
    std::uint64_t                      ws_long_ctx_uploaded_sig_ = 0ull;
    std::uint32_t                      prefetched_moe_entry_layer_ = UINT32_MAX;
    std::uint32_t                      prefetched_moe_entry_rings_ = 0u;
    std::uint64_t                      prefetched_moe_entry_seq_[5]{};
    BufferSpan                         ws_streams_{};
    BufferSpan                         ws_branch_in_{};
    BufferSpan                         ws_branch_out_{};
    BufferSpan                         ws_x_norm_{};
    BufferSpan                         ws_h_post_{};
    BufferSpan                         ws_h_res_{};
    BufferSpan                         ws_perm_{};
    BufferSpan                         ws_inv_perm_{};
    BufferSpan                         ws_mod_{};
    BufferSpan                         ws_rope_{};
    BufferSpan                         ws_dummy_{};
    BufferSpan                         ws_scratch_a_{};
    BufferSpan                         ws_scratch_b_{};
    BufferSpan                         ws_scratch_c_{};
    BufferSpan                         ws_scratch_d_{};
    BufferSpan                         ws_mod_out_{};
    BufferSpan                         ws_moe_interm_{};
    BufferSpan                         ws_attn_out_{};
    BufferSpan                         ws_dense_gu_{};
    BufferSpan                         ws_moe_idx_{};
    BufferSpan                         ws_moe_slots_{};
    BufferSpan                         ws_moe_probs_{};
    BufferSpan                         ws_moe_idx_2_[5]{};
    BufferSpan                         ws_moe_slots_2_[5]{};
    BufferSpan                         ws_moe_probs_2_[5]{};
    BufferSpan                         ws_w_i8_{};
    BufferSpan                         ws_w_sc_{};
    BufferSpan                         ws_trk_i8_[kTrkSlotCnt]{};
    BufferSpan                         ws_trk_sc_[kTrkSlotCnt]{};
    BufferSpan                         ws_moe_gu_i8_[4]{};
    BufferSpan                         ws_moe_dn_i8_[4]{};
    BufferSpan                         ws_moe_gu_sc_[4]{};
    BufferSpan                         ws_moe_dn_sc_[4]{};
    BufferSpan                         ws_rot_x_{};
    BufferSpan                         ws_router_eids_{};
    BufferSpan                         ws_router_probs_{};
    BufferSpan                         ws_pa_rb_{};
    BufferSpan                         ws_wire_tx_{};
    BufferSpan                         ws_wire_rx_{};
    BufferSpan                         ws_wire_rx_ag_{};
    BufferSpan                         ws_k_cent_{};
    BufferSpan                         ws_spark_tbl_{};
    AsyncMoePrefetcher                 moe_prefetcher_;
    std::vector<V5MoeHeadPlan>         moe_plans_full_;
    std::vector<V5MoeHeadPlan>         moe_plans_own_;
    std::vector<V5MoeHeadPlan>         moe_plans_peer_;
    std::vector<V5MoeHeadPlan>         moe_plans_mid_own_;
    std::vector<V5MoeHeadPlan>         moe_plans_mid_peer_;
    std::vector<V5MoeHeadPlan>         moe_plans_tr2_own_;
    std::vector<V5MoeHeadPlan>         moe_plans_tr2_peer_;
    std::vector<V5MoeHeadPlan>         moe_plans_tr2_peer1_;
    std::vector<V5MoeHeadPlan>         moe_plans_tr2_peer2_;
    std::vector<V5MoeHeadPlan>         moe_plans_long_chunks_;
    std::vector<std::uint32_t>         moe_cnt_scratch_[4];
    std::vector<std::uint32_t>         moe_cur_scratch_[4];
    std::vector<V5MoeAsg>              moe_flat_asg_scratch_[4];
    std::vector<std::uint32_t>         moe_tok_fill_scratch_[4];
    bool                               active_fast_gemm_  = false;
    bool                               active_compact_q4_ = false;
    bool                               active_nf3_wire_   = false;
#endif
    std::uint64_t                      pa_cache_ctx_sig_ = 0ull;
    std::uint64_t                      pa_cache_sig_ = 0ull;
    ForwardContext                     pa_cache_ctx_{};
    std::vector<std::uint32_t>         pa_cache_seq_to_tidx_;
    std::vector<float>                 pa_cache_text_;
    TpCommChannel                      tp_comm_{};
    std::atomic<std::uint64_t>         last_tr1_rs_gpu_us_{0};
    std::atomic<std::uint64_t>         last_tr1_rs_wait_us_{0};
    std::atomic<std::uint64_t>         last_tr1_ag_gpu_us_{0};
    std::atomic<std::uint64_t>         last_tr1_ag_wait_us_{0};
    std::atomic<std::uint64_t>         last_tr2_rs_gpu_us_{0};
    std::atomic<std::uint64_t>         last_tr2_rs_wait_us_{0};
    std::atomic<std::uint64_t>         last_tr2_ag_gpu_us_{0};
    std::atomic<std::uint64_t>         last_tr2_ag_wait_us_{0};
    std::atomic<std::uint64_t>         last_nvme_wait_us_{0};
    std::atomic<std::uint64_t>         last_nvme_both_idle_us_{0};
    std::atomic<std::uint32_t>         last_prof_layers_{0};
    mutable std::mutex                 gpu_prof_mtx_;
    GpuStepTimestampProfile            last_gpu_prof_{};
    std::atomic<std::uint32_t> *       active_layer_ctr_ = nullptr;
    MemoryBudgetReport                 budget_{};
    char                               last_err_[192] = {};
    std::uint32_t                      test_long_cap_tokens_ = 0u;
    bool                               loaded_ = false;
};

} // namespace magi2
