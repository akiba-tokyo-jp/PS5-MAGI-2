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
    bool                       use_spark_step = false;
    std::vector<std::int32_t>  perm;       // [total] seq_idx = perm[sorted_idx]
    std::vector<std::int32_t>  inv_perm;   // [total] sorted_idx = inv_perm[seq_idx]
    std::vector<std::int32_t>  mod_sorted; // [total] modality in sorted order
    std::vector<float>         rope_seq;   // [total * head_dim] ([sin | cos]) in seq order
};

struct TpCommChannel {
    using ExchangeFn = bool (*)(void * user, const void * tx_buf, void * rx_buf, std::size_t nbytes) noexcept;
    using WaitFn     = bool (*)(void * user) noexcept;
    ExchangeFn exchange    = nullptr;
    ExchangeFn begin_async = nullptr;
    WaitFn     wait_async  = nullptr;
    void *     user        = nullptr;
    int        wire_dtype  = MAGI2_DTYPE_Q8_0;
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
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready()) {
            const std::size_t head_ring_bytes = static_cast<std::size_t>(max_eph) * max_stride;
            if (!vk_ctx_.alloc_uma_buffer(head_ring_bytes, gpu_moe_ring_[0]) ||
                !vk_ctx_.alloc_uma_buffer(head_ring_bytes, gpu_moe_ring_[1])) {
                return false;
            }
            ring_budget = gpu_moe_ring_[0].size + gpu_moe_ring_[1].size;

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

            // Optional persistent Direct-RAM MoE Head Cache across denoising steps ONLY when total Direct-RAM stays <= 10.0 GiB
            std::uint64_t trunk_sum = 0;
            for (std::uint64_t b : bank_used_) trunk_sum += b;
            static constexpr std::uint64_t kPs5SafeDirectBudget = 10240ull << 20; // Proven 10.0 GiB PS5 BigApp Direct-RAM ceiling
            const std::uint64_t hw_heap = vk_ctx_.device_local_heap_bytes();
            const std::uint64_t eff_cap = (hw_heap > 0u) ? std::min<std::uint64_t>(hw_heap, kPs5SafeDirectBudget)
                                                         : kPs5SafeDirectBudget;
            const std::uint64_t est_v3_ws_bytes = (hdr_.tp_degree == 2u) ? (3900ull << 20) : (4600ull << 20);
            static constexpr std::uint64_t kSafeFloorBytes = 512ull << 20;
            if (hdr_.num_layers_total >= 20u && head_ring_bytes > 0u &&
                trunk_sum + ring_budget + est_v3_ws_bytes + kSafeFloorBytes + head_ring_bytes <= eff_cap) {
                const std::uint64_t spare = eff_cap - (trunk_sum + ring_budget + est_v3_ws_bytes + kSafeFloorBytes);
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
            // Pre-allocate full 15,360-token (640x352 5s @ 12.5fps) GPU workspace upfront on 482B runtime load!
            if (hdr_.num_layers_total >= 20u && can_use_gpu_layers()) {
                if (!ensure_gpu_workspace(15360u)) {
                    return false;
                }
            }
        }
#endif

        budget_ = evaluate_ps5_memory_budget(
            bank_used_.data(),
            static_cast<std::uint32_t>(bank_used_.size()),
            ring_budget,
            768ull << 20);
        loaded_ = budget_.within_ps5_limits;
        return loaded_;
    }

    bool                       is_loaded() const noexcept { return loaded_; }
    const Magi2TrunkHeader &   header() const noexcept { return hdr_; }
    const MemoryBudgetReport & budget() const noexcept { return budget_; }
    const VulkanDeviceInfo &   vulkan_info() const noexcept { return vk_ctx_.info(); }
    const char *               last_error() const noexcept { return last_err_; }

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
        out_ctx = build_forward_context(mod_seq, total, valid);
        out_ctx.rope_seq.resize(static_cast<std::size_t>(total) * hdr_.head_dim);
        const std::uint32_t g_hq = global_num_heads_q();
        const std::uint32_t rope_dim = (g_hq > 0u && (hdr_.hidden_size % g_hq) == 0u)
                                           ? (hdr_.hidden_size / g_hq)
                                           : hdr_.head_dim;
        compute_fourier_rope(
            coords_seq, total, coord_cols, hdr_.head_dim, true, out_ctx.rope_seq.data(), rope_dim);

        const TensorView * vw = find_tensor("pre_adapter.video_embedder.weight");
        const TensorView * vb = find_tensor("pre_adapter.video_embedder.bias");
        const TensorView * aw = find_tensor("pre_adapter.audio_embedder.weight");
        const TensorView * ab = find_tensor("pre_adapter.audio_embedder.bias");
        const TensorView * tw = find_tensor("pre_adapter.text_embedder.weight");
        const TensorView * tb = find_tensor("pre_adapter.text_embedder.bias");
        if (!vw || !vb || !aw || !ab || !tw || !tb) return false;

        std::uint32_t n_text = out_ctx.sizes[MAGI2_MOD_TEXT];
        std::vector<std::uint32_t> seq_to_text_idx(total, 0u);
        {
            std::uint32_t tc = 0;
            for (std::uint32_t r = 0; r < total; ++r) {
                if (mod_seq[r] == MAGI2_MOD_TEXT) {
                    seq_to_text_idx[r] = tc++;
                }
            }
        }

        // GPU-accelerate BF16/IQ4_XS/W4_INT8 text_embedder ([24576, 5120]) using ws_moe_interm_ as output so ws_streams_ is safe
        std::vector<float> precomputed_text;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready() && n_text > 0 && ensure_gpu_workspace(std::max(total, n_text))) {
            const std::size_t tx_bytes = static_cast<std::size_t>(n_text) * hdr_.text_in_channels * sizeof(float);
            const std::size_t ty_bytes = static_cast<std::size_t>(n_text) * W * sizeof(float);
            if (tx_bytes <= ws_scratch_a_.range && ty_bytes <= ws_moe_interm_.range &&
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
                    precomputed_text.resize(static_cast<std::size_t>(n_text) * W);
                    std::memcpy(precomputed_text.data(), ws_moe_interm_.ptr, ty_bytes);
                }
            }
        }
#endif

        const std::uint32_t n_thr = (total >= 128u) ? 4u : 1u;
        auto worker = [&](std::uint32_t sr_begin, std::uint32_t sr_end) {
            std::vector<float> row_w(hdr_.text_in_channels > 256 ? hdr_.text_in_channels : 256);
            for (std::uint32_t sr = sr_begin; sr < sr_end; ++sr) {
                const std::uint32_t r = static_cast<std::uint32_t>(out_ctx.perm[sr]);
                const std::int32_t m = mod_seq[r];
                float * dst = dst_sorted + static_cast<std::size_t>(sr) * W;
                std::memset(dst, 0, W * sizeof(float));
                if (m == MAGI2_MOD_TEXT) {
                    const std::uint32_t tidx = seq_to_text_idx[r];
                    if (!precomputed_text.empty()) {
                        std::memcpy(dst, precomputed_text.data() + static_cast<std::size_t>(tidx) * W, W * sizeof(float));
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
                for (std::uint32_t c = 0; c < W; ++c) {
                    dst[c] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(dst[c]));
                }
            }
        };

        if (n_thr == 1u) {
            worker(0u, total);
        } else {
            std::thread thrs[4];
            for (std::uint32_t ti = 0; ti < n_thr; ++ti) {
                const std::uint32_t b0 = (total * ti) / n_thr;
                const std::uint32_t b1 = (total * (ti + 1u)) / n_thr;
                thrs[ti] = std::thread(worker, b0, b1);
            }
            for (std::uint32_t ti = 0; ti < n_thr; ++ti) thrs[ti].join();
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
        if (use_v3_gpu() && (W % 64u) == 0u && ensure_gpu_workspace(T) &&
            can_gpu_linear_dtype(fv->meta.dtype, W) && can_gpu_linear_dtype(fa->meta.dtype, W)) {
            const std::size_t row_w_b = static_cast<std::size_t>(W) * sizeof(float);
            std::uint32_t chunk = static_cast<std::uint32_t>(ws_scratch_a_.range / row_w_b);
            if (chunk > 2048u) chunk = 2048u;
            if (chunk >= 64u) chunk &= ~63u;
            const std::size_t vid_b = align256(static_cast<std::size_t>( std::max(chunk, 1u) ) * vc * sizeof(float));
            const std::size_t aud_b = align256(static_cast<std::size_t>( std::max(chunk, 1u) ) * ac * sizeof(float));
            if (chunk > 0u && (vid_b + aud_b) <= ws_moe_interm_.range) {
                if (reinterpret_cast<const std::uint8_t *>(hidden_sorted_ptr) != ws_streams_.ptr) {
                    std::memcpy(ws_streams_.ptr, hidden_sorted_ptr, static_cast<std::size_t>(T) * row_w_b);
                }
                std::memcpy(ws_inv_perm_.ptr, ctx.inv_perm.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
                BufferSpan vid_span{ws_moe_interm_.buffer, ws_moe_interm_.offset, vid_b, ws_moe_interm_.ptr};
                BufferSpan aud_span{ws_moe_interm_.buffer, ws_moe_interm_.offset + vid_b, aud_b, ws_moe_interm_.ptr + vid_b};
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

        const std::uint32_t n_thr = (T >= 128u) ? 4u : 1u;
        auto worker = [&](std::uint32_t r0, std::uint32_t r1) {
            std::vector<float> normed(W);
            std::vector<float> scratch_w(W);
            for (std::uint32_t seq_r = r0; seq_r < r1; ++seq_r) {
                const std::uint32_t sr = static_cast<std::uint32_t>(ctx.inv_perm[seq_r]);
                const std::int32_t m = mod_seq_opt ? mod_seq_opt[seq_r] : ctx.mod_sorted[sr];
                if (m != MAGI2_MOD_VIDEO && m != MAGI2_MOD_AUDIO) continue;

                const float * src = hidden_sorted_ptr + static_cast<std::size_t>(sr) * W;
                double sq = 0.0;
                for (std::uint32_t j = 0; j < W; ++j) sq += static_cast<double>(src[j]) * src[j];
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / W) + 1e-6f);
                for (std::uint32_t j = 0; j < W; ++j) normed[j] = src[j] * inv_rms;

                float * dst = out_velocity.data() + static_cast<std::size_t>(seq_r) * out_dim;
                if (m == MAGI2_MOD_VIDEO) {
                    linear_one_row(*fv, vc, W, normed.data(), dst, nullptr, scratch_w);
                } else {
                    linear_one_row(*fa, ac, W, normed.data(), dst, nullptr, scratch_w);
                }
            }
        };

        if (n_thr == 1u) {
            worker(0u, T);
        } else {
            std::thread thrs[4];
            for (std::uint32_t ti = 0; ti < n_thr; ++ti) {
                thrs[ti] = std::thread(worker, (T * ti) / n_thr, (T * (ti + 1u)) / n_thr);
            }
            for (std::uint32_t ti = 0; ti < n_thr; ++ti) thrs[ti].join();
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

private:
    static std::size_t align256(std::size_t v) noexcept {
        return (v + 255u) & ~static_cast<std::size_t>(255u);
    }

    void release_gpu_buffers() noexcept {
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready()) {
            vk_ctx_.free_uma_buffer(ws_streams_buf_);
            vk_ctx_.free_uma_buffer(ws_branch_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_a_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_bcd_buf_);
            vk_ctx_.free_uma_buffer(ws_moe_buf_);
            vk_ctx_.free_uma_buffer(ws_v3_buf_);
            vk_ctx_.free_uma_buffer(ws_tp_wire_buf_);
            vk_ctx_.free_uma_buffer(gpu_moe_luts_);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[0]);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[1]);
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
        ws_cap_tokens_ = 0;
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
        if (T_req <= ws_cap_tokens_ && ws_streams_buf_.mapped && ws_branch_buf_.mapped &&
            ws_scratch_a_buf_.mapped && ws_scratch_bcd_buf_.mapped && ws_moe_buf_.mapped &&
            (!v3 || ws_v3_buf_.mapped)) {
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
        const std::size_t eb = v3 ? 2u : 4u; // v3 packs branch/GEMM/Attention/MoE activations in 16-bit (2 B/elem)

        const std::size_t sz_streams = align256(T * W * 4u);

        std::size_t off_br = 0;
        const std::size_t o_br_in    = off_br; off_br += align256(T * C * eb);
        const std::size_t o_br_out   = off_br; off_br += align256(T * C * eb);
        const std::size_t o_xnorm    = off_br; off_br += align256(T * C * eb);
        const std::size_t o_hpost    = off_br; off_br += align256(T * 4u * 4u);
        const std::size_t o_hres     = off_br; off_br += align256(T * 16u * 4u);
        const std::size_t o_perm     = off_br; off_br += align256(T * 4u);
        const std::size_t o_invperm  = off_br; off_br += align256(T * 4u);
        const std::size_t o_mod      = off_br; off_br += align256(T * 4u);
        const std::size_t o_rope     = off_br; off_br += align256(T * hdr_.head_dim * 4u);
        const std::size_t o_dummy    = off_br; off_br += align256(4096u);

        const std::size_t cap_a = std::max({
            align256(T * QKVsz * eb),
            align256(T * F * eb),
            align256(T * mid * eb) + (v3 ? align256(T * K * d_head * 2u) : 0u) + align256(T * K * d_head * 4u),
            align256(T * mid * eb) + align256(T * f_shr * eb) + align256(T * f_mod * eb),
            align256(T * f_shr * eb),
            align256(T * f_mod * eb),
            align256(std::min<std::size_t>(T, 512u) * static_cast<std::size_t>(hdr_.text_in_channels) * 4u),
        });
        const std::size_t cap_b = align256(T * std::max(Qsz, mid) * eb);
        const std::size_t cap_c = align256(T * C * eb);
        const std::size_t cap_d = std::max(
            2u * align256(T * KVsz * eb) + align256(T * static_cast<std::size_t>(hdr_.num_heads_q) * 4u),
            align256(T * C * eb));

        const std::size_t cap_interm = align256(std::max({
            T * K * f_exp * eb,
            T * std::max<std::size_t>(tot_exp, 64u) * 4u,
            T * Qsz * eb,
            std::min<std::size_t>(T, 512u) * W * 4u,
        }));
        const std::size_t max_tiles = (T * K) / 32u + E + 16u;
        const std::size_t cap_idx   = align256((E + max_tiles * 4u + T * K) * 4u);
        const std::size_t cap_slots = align256(T * K * 4u);
        const std::size_t cap_probs = align256(T * K * 4u);

        std::size_t off_bcd = 0;
        const std::size_t o_sb = off_bcd; off_bcd += cap_b;
        const std::size_t o_sc = off_bcd; off_bcd += cap_c;
        const std::size_t o_sd = off_bcd; off_bcd += cap_d;

        std::size_t off_moe = 0;
        const std::size_t o_interm = off_moe; off_moe += cap_interm;
        const std::size_t o_idx    = off_moe; off_moe += cap_idx;
        const std::size_t o_slots  = off_moe; off_moe += cap_slots;
        const std::size_t o_probs  = off_moe; off_moe += cap_probs;

        if (sz_streams > MAGI2_MAX_BANK_BYTES || off_br > MAGI2_MAX_BANK_BYTES ||
            cap_a > MAGI2_MAX_BANK_BYTES || off_bcd > MAGI2_MAX_BANK_BYTES || off_moe > MAGI2_MAX_BANK_BYTES) {
            return false;
        }
        auto free_ws_only = [&]() noexcept {
            vk_ctx_.free_uma_buffer(ws_streams_buf_);
            vk_ctx_.free_uma_buffer(ws_branch_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_a_buf_);
            vk_ctx_.free_uma_buffer(ws_scratch_bcd_buf_);
            vk_ctx_.free_uma_buffer(ws_moe_buf_);
            vk_ctx_.free_uma_buffer(ws_v3_buf_);
            vk_ctx_.free_uma_buffer(ws_tp_wire_buf_);
            ws_cap_tokens_ = 0;
        };
        free_ws_only();
        if (!vk_ctx_.alloc_uma_buffer(sz_streams, ws_streams_buf_) ||
            !vk_ctx_.alloc_uma_buffer(off_br, ws_branch_buf_) ||
            !vk_ctx_.alloc_uma_buffer(cap_a, ws_scratch_a_buf_) ||
            !vk_ctx_.alloc_uma_buffer(off_bcd, ws_scratch_bcd_buf_) ||
            !vk_ctx_.alloc_uma_buffer(off_moe, ws_moe_buf_)) {
            free_ws_only();
            return false;
        }

        if (v3) {
            std::size_t max_w_elems = E * (2u * f_exp) * d_head;
            std::size_t max_w_rows  = E * (2u * f_exp);
            for (const auto & tv : tensors_) {
                if (tv.meta.dtype == MAGI2_DTYPE_W3A8 || tv.meta.dtype == MAGI2_DTYPE_W4_INT8) {
                    std::size_t r = 1u;
                    for (std::uint32_t di = 0; di + 1u < tv.meta.ndim; ++di) r *= static_cast<std::size_t>(tv.meta.shape[di]);
                    const std::size_t k = static_cast<std::size_t>(tv.meta.shape[tv.meta.ndim - 1u]);
                    max_w_elems = std::max(max_w_elems, r * k);
                    max_w_rows  = std::max(max_w_rows, r);
                }
            }
            const std::size_t max_rot_cols = std::max({C, F, Qsz, mid, f_shr, f_mod, static_cast<std::size_t>(hdr_.text_in_channels)});
            std::size_t off_v3 = 0;
            const std::size_t cap_wi8  = align256(max_w_elems);
            const std::size_t cap_wsc  = align256(max_w_rows * 4u);
            const std::size_t cap_rotx = align256(T * max_rot_cols * 2u);
            const std::size_t cap_reid = align256(T * H * K * 4u);
            const std::size_t cap_rprb = align256(T * H * K * 4u);
            const std::size_t cap_wire = (hdr_.tp_degree == 2u) ? (align256(((T * C) / 64u) * 64u) + 512u) : 0u;
            const std::size_t gqa_r    = (hdr_.num_heads_kv > 0u) ? (hdr_.num_heads_q / hdr_.num_heads_kv) : 1u;
            const std::size_t bm_q     = std::max<std::size_t>(1u, 64u / std::max<std::size_t>(1u, gqa_r));
            const std::size_t max_vblk = (T + 63u) / 64u + 2u;
            const std::size_t max_qwgs = (std::min<std::size_t>(T, 4096u) + bm_q - 1u) / bm_q + 2u;
            const std::size_t cap_kcnt = align256(max_vblk * std::max<std::size_t>(1u, hdr_.num_heads_kv) * 64u * 4u);
            const std::size_t cap_spkt = align256(max_qwgs * std::max<std::size_t>(1u, hdr_.num_heads_kv) * 512u * 4u);
            const std::size_t o_wi8  = off_v3; off_v3 += cap_wi8;
            const std::size_t o_wsc  = off_v3; off_v3 += cap_wsc;
            const std::size_t o_rotx = off_v3; off_v3 += cap_rotx;
            const std::size_t o_reid = off_v3; off_v3 += cap_reid;
            const std::size_t o_rprb = off_v3; off_v3 += cap_rprb;
            const std::size_t o_kcnt = off_v3; off_v3 += cap_kcnt;
            const std::size_t o_spkt = off_v3; off_v3 += cap_spkt;
            if (off_v3 > MAGI2_MAX_BANK_BYTES || !vk_ctx_.alloc_uma_buffer(off_v3, ws_v3_buf_)) {
                free_ws_only();
                return false;
            }
            if (cap_wire > 0u) {
                // Dedicated physical UmaBuffer for TP=2 full-duplex wire I/O so CPU async LAN transfers never collide with GPU scratch!
                if ((2u * cap_wire) > MAGI2_MAX_BANK_BYTES || !vk_ctx_.alloc_uma_buffer(2u * cap_wire, ws_tp_wire_buf_)) {
                    free_ws_only();
                    return false;
                }
                ws_wire_tx_ = make_span(ws_tp_wire_buf_, 0u,       cap_wire);
                ws_wire_rx_ = make_span(ws_tp_wire_buf_, cap_wire, cap_wire);
            } else {
                ws_wire_tx_ = make_span(ws_scratch_a_buf_, 0u, 256u);
                ws_wire_rx_ = make_span(ws_scratch_a_buf_, 0u, 256u);
            }
            ws_w_i8_         = make_span(ws_v3_buf_, o_wi8,  cap_wi8);
            ws_w_sc_         = make_span(ws_v3_buf_, o_wsc,  cap_wsc);
            ws_rot_x_        = make_span(ws_v3_buf_, o_rotx, cap_rotx);
            ws_router_eids_  = make_span(ws_v3_buf_, o_reid, cap_reid);
            ws_router_probs_ = make_span(ws_v3_buf_, o_rprb, cap_rprb);
            ws_k_cent_       = make_span(ws_v3_buf_, o_kcnt, cap_kcnt);
            ws_spark_tbl_    = make_span(ws_v3_buf_, o_spkt, cap_spkt);
        }

        ws_streams_    = make_span(ws_streams_buf_, 0u,      T * W * 4u);
        ws_branch_in_  = make_span(ws_branch_buf_, o_br_in,  T * C * eb);
        ws_branch_out_ = make_span(ws_branch_buf_, o_br_out, T * C * eb);
        ws_x_norm_     = make_span(ws_branch_buf_, o_xnorm,  T * C * eb);
        ws_h_post_     = make_span(ws_branch_buf_, o_hpost,  T * 16u);
        ws_h_res_      = make_span(ws_branch_buf_, o_hres,   T * 64u);
        ws_perm_       = make_span(ws_branch_buf_, o_perm,   T * 4u);
        ws_inv_perm_   = make_span(ws_branch_buf_, o_invperm,T * 4u);
        ws_mod_        = make_span(ws_branch_buf_, o_mod,    T * 4u);
        ws_rope_       = make_span(ws_branch_buf_, o_rope,   T * hdr_.head_dim * 4u);
        ws_dummy_      = make_span(ws_branch_buf_, o_dummy,  4096u);

        ws_scratch_a_  = make_span(ws_scratch_a_buf_,   0u,       cap_a);
        ws_scratch_b_  = make_span(ws_scratch_bcd_buf_, o_sb,     cap_b);
        ws_scratch_c_  = make_span(ws_scratch_bcd_buf_, o_sc,     cap_c);
        ws_scratch_d_  = make_span(ws_scratch_bcd_buf_, o_sd,     cap_d);
        ws_moe_interm_ = make_span(ws_moe_buf_,         o_interm, cap_interm);
        ws_moe_idx_    = make_span(ws_moe_buf_,         o_idx,    cap_idx);
        ws_moe_slots_  = make_span(ws_moe_buf_,         o_slots,  cap_slots);
        ws_moe_probs_  = make_span(ws_moe_buf_,         o_probs,  cap_probs);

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
        bool               barrier_before = true
    ) noexcept {
        if (r_cnt == 0u) return true;
        BufferSpan spans[7] = {
            buf_in_or_streams,
            weight ? weight->gpu_span : ws_dummy_,
            bias   ? bias->gpu_span   : ws_dummy_,
            buf_branch_or_out,
            sub_span_rows(ws_h_post_, r_off, r_cnt, 16u),
            sub_span_rows(ws_h_res_,  r_off, r_cnt, 64u),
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
        pc.bf16_round   = bf16_flags;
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
        bool               w_already_unpacked = false
    ) noexcept {
        if (r_cnt == 0u) return true;
        const std::uint32_t dt = w.meta.dtype;
        const bool is_planar_rot = (dt == MAGI2_DTYPE_W3A8 || dt == MAGI2_DTYPE_W4_INT8);
        const BufferSpan mod_sp = sub_span_rows(ws_mod_, r_off, r_cnt, 4u);
        BufferSpan eff_x = x_span;
        bool eff_x_bf16 = x_is_bf16;
        bool need_bar = barrier_before;

        if (is_planar_rot) {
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
                const std::uint32_t total_w_rows = num_modality * out_features;
                const std::uint32_t bits = (dt == MAGI2_DTYPE_W3A8) ? 3u : 4u;
                const std::uint32_t total_items = total_w_rows * (in_features >> 3u);
                BufferSpan uspans[6] = {w.gpu_span, ws_dummy_, ws_w_i8_, ws_w_sc_, ws_dummy_, mod_sp};
                PushV3Util upc{};
                upc.op_mode        = 0u;
                upc.rows_or_tokens = total_w_rows;
                upc.cols_or_dim    = in_features;
                upc.param_a        = bits;
                std::uint32_t ugx = 0u, ugy = 0u;
                split_wg_2d((total_items + 255u) >> 8u, ugx, ugy);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc), ugx, ugy, 1u, need_bar)) {
                    return false;
                }
                need_bar = true;
            }

            BufferSpan gspans[6] = {
                ws_w_i8_,
                ws_w_sc_,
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
            gpc.weight_dtype = 0u; // INT8_UNPACKED
            gpc.op_mode      = op_mode;
            gpc.flags        = (eff_x_bf16 ? 1u : 0u) | (y_is_bf16 ? 2u : 0u) |
                               ((bias != nullptr) ? 4u : 0u) | (bf16_round_f32_out ? 8u : 0u) |
                               (head_blocks << 8u);
            const std::uint32_t gx = (op_mode == 1u) ? (((out_features >> 1u) + 63u) >> 6u) : ((out_features + 127u) >> 7u);
            const std::uint32_t gy = (r_cnt + 63u) >> 6u;
            return vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc), gx, gy, 1u, need_bar);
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
            const std::uint32_t gx = (op_mode == 1u) ? (((out_features >> 1u) + 63u) >> 6u) : ((out_features + 127u) >> 7u);
            const std::uint32_t gy = (r_cnt + 63u) >> 6u;
            return vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc), gx, gy, 1u, need_bar);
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

    bool can_v4_overlap_tp2(std::uint32_t T) const noexcept {
        if (!use_v3_gpu() || !is_tp2()) return false;
        if (!tp_comm_.begin_async || !tp_comm_.wait_async) return false;
        if (tp_comm_.wire_dtype == MAGI2_DTYPE_BF16 || tp_comm_.wire_dtype == MAGI2_DTYPE_F32) return false;
        if ((hdr_.hidden_size % 64u) != 0u || T < 65u) return false;
        const std::uint32_t T_A = ((T / 2u) + 63u) & ~63u;
        return (T_A > 0u && T_A < T);
    }

    bool record_v3_unpack_planar_weight(
        const TensorView & w,
        std::uint32_t      out_features,
        std::uint32_t      in_features,
        std::uint32_t      num_modality,
        bool               barrier_before
    ) noexcept {
        const std::uint32_t dt = w.meta.dtype;
        const std::uint32_t total_w_rows = num_modality * out_features;
        const std::uint32_t bits = (dt == MAGI2_DTYPE_W3A8) ? 3u : 4u;
        const std::uint32_t total_items = total_w_rows * (in_features >> 3u);
        BufferSpan uspans[6] = {w.gpu_span, ws_dummy_, ws_w_i8_, ws_w_sc_, ws_dummy_, ws_mod_};
        PushV3Util upc{};
        upc.op_mode        = 0u;
        upc.rows_or_tokens = total_w_rows;
        upc.cols_or_dim    = in_features;
        upc.param_a        = bits;
        std::uint32_t ugx = 0u, ugy = 0u;
        split_wg_2d((total_items + 255u) >> 8u, ugx, ugy);
        return vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc), ugx, ugy, 1u, barrier_before);
    }

    template <typename FnProdB, typename FnStage1A, typename FnStage2A, typename FnAllB>
    bool run_v4_tp2_overlapped_pipeline(
        BufferSpan &  branch_full,
        std::uint32_t T,
        std::uint32_t T_A,
        std::uint32_t C,
        std::uint32_t num_modality_cur,
        FnProdB &&    produce_B,
        FnStage1A &&  next_stage1_A,
        FnStage2A &&  next_stage2_A,
        FnAllB &&     next_all_B,
        bool          has_stage2_A
    ) noexcept {
        const std::uint32_t T_B = T - T_A;
        const std::uint32_t W = hdr_.num_streams * C;
        const bool is_q4 = (tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0);
        const std::uint32_t q_flag    = is_q4 ? 1u : 0u;
        const std::size_t   blk_bytes = is_q4 ? 20u : 36u;

        const std::uint32_t half_blocks_A = ((T_A * C) >> 5u) >> 1u;
        const std::uint32_t half_u32_A    = half_blocks_A * 16u;
        const std::uint32_t own_u32_A     = (hdr_.tp_rank == 0u) ? 0u : half_u32_A;
        const std::uint32_t send_u32_A    = (hdr_.tp_rank == 0u) ? half_u32_A : 0u;
        const std::size_t   pkt_A         = static_cast<std::size_t>(half_blocks_A) * blk_bytes;

        const std::uint32_t half_blocks_B = ((T_B * C) >> 5u) >> 1u;
        const std::uint32_t half_u32_B    = half_blocks_B * 16u;
        const std::uint32_t own_u32_B     = (hdr_.tp_rank == 0u) ? 0u : half_u32_B;
        const std::uint32_t send_u32_B    = (hdr_.tp_rank == 0u) ? half_u32_B : 0u;
        const std::size_t   pkt_B         = static_cast<std::size_t>(half_blocks_B) * blk_bytes;

        const std::size_t wire_off_B = align256(pkt_A);
        BufferSpan br_A = sub_span_rows(branch_full, 0u,  T_A, static_cast<std::size_t>(C) * 2u);
        BufferSpan br_B = sub_span_rows(branch_full, T_A, T_B, static_cast<std::size_t>(C) * 2u);
        BufferSpan tx_A = sub_span_bytes(ws_wire_tx_, 0u,         pkt_A);
        BufferSpan tx_B = sub_span_bytes(ws_wire_tx_, wire_off_B, pkt_B);
        BufferSpan rx_A = sub_span_bytes(ws_wire_rx_, 0u,         pkt_A);
        BufferSpan rx_B = sub_span_bytes(ws_wire_rx_, wire_off_B, pkt_B);

        std::uint32_t bgx_A = 0u, bgy_A = 0u, bgx_B = 0u, bgy_B = 0u;
        split_wg_2d((half_blocks_A + 255u) >> 8u, bgx_A, bgy_A);
        split_wg_2d((half_blocks_B + 255u) >> 8u, bgx_B, bgy_B);

        // 1. Fuse Half-A send-half Q8/Q4 encode onto current open batch & submit
        {
            BufferSpan enc_spans[6] = {br_A, ws_dummy_, tx_A, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util epc{};
            epc.op_mode        = 0u;
            epc.rows_or_tokens = half_blocks_A;
            epc.param_a        = send_u32_A;
            epc.param_e        = q_flag;
            if (!vk_ctx_.record_dispatch(kPipeV3Comm, enc_spans, 6u, &epc, sizeof(epc), bgx_A, bgy_A, 1u, true) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        // 2. Async RS(A) on 1GbE || GPU produce_B() + Encode(br_B -> tx_B)
        errno = 0;
        if (!tp_comm_.begin_async(tp_comm_.user, tx_A.ptr, rx_A.ptr, pkt_A)) {
            std::snprintf(last_err_, sizeof(last_err_), "v4_rsA_begin_failed(errno=%d)", errno);
            return false;
        }
        bool gpu_ok = vk_ctx_.begin_batch() && produce_B();
        if (gpu_ok) {
            BufferSpan enc_spans[6] = {br_B, ws_dummy_, tx_B, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util epc{};
            epc.op_mode        = 0u;
            epc.rows_or_tokens = half_blocks_B;
            epc.param_a        = send_u32_B;
            epc.param_e        = q_flag;
            gpu_ok = vk_ctx_.record_dispatch(kPipeV3Comm, enc_spans, 6u, &epc, sizeof(epc), bgx_B, bgy_B, 1u, true) &&
                     vk_ctx_.submit_and_wait();
        } else {
            (void)vk_ctx_.submit_and_wait();
        }
        errno = 0;
        const bool rsA_ok = tp_comm_.wait_async(tp_comm_.user);
        if (!gpu_ok || !rsA_ok) {
            if (!rsA_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v4_rsA_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        // 3. GPU RS_Sum + Re-Encode(A) -> tx_A
        {
            BufferSpan rs_spans[6] = {rx_A, br_A, br_A, tx_A, ws_inv_perm_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 1u;
            rpc.rows_or_tokens = half_blocks_A;
            rpc.param_a        = own_u32_A;
            rpc.param_b        = 1u;
            rpc.param_c        = 1u;
            rpc.param_e        = q_flag;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx_A, bgy_A, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        // 4. Async AG(A) on 1GbE
        errno = 0;
        if (!tp_comm_.begin_async(tp_comm_.user, tx_A.ptr, rx_A.ptr, pkt_A) ||
            !tp_comm_.wait_async(tp_comm_.user)) {
            std::snprintf(last_err_, sizeof(last_err_), "v4_agA_failed(errno=%d)", errno);
            return false;
        }

        // 5. Async RS(B) on 1GbE || GPU AG_Decode(A) + mHC.post(A) + next_stage1_A()
        errno = 0;
        if (!tp_comm_.begin_async(tp_comm_.user, tx_B.ptr, rx_B.ptr, pkt_B)) {
            std::snprintf(last_err_, sizeof(last_err_), "v4_rsB_begin_failed(errno=%d)", errno);
            return false;
        }
        {
            BufferSpan ag_spans[6] = {rx_A, ws_dummy_, br_A, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util apc{};
            apc.op_mode        = 1u;
            apc.rows_or_tokens = half_blocks_A;
            apc.param_a        = send_u32_A;
            apc.param_b        = 0u;
            apc.param_c        = 0u;
            apc.param_e        = q_flag;
            const BufferSpan str_A = sub_span_rows(ws_streams_, 0u, T_A, static_cast<std::size_t>(W) * 4u);
            gpu_ok = vk_ctx_.begin_batch() &&
                     vk_ctx_.record_dispatch(kPipeV3Comm, ag_spans, 6u, &apc, sizeof(apc), bgx_A, bgy_A, 1u, false) &&
                     record_v3_mhc_slice(1u, 0u, T_A, C, num_modality_cur, str_A, nullptr, nullptr, br_A, 1u | 2u, true) &&
                     next_stage1_A() &&
                     vk_ctx_.submit_and_wait();
            if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
        }
        errno = 0;
        const bool rsB_ok = tp_comm_.wait_async(tp_comm_.user);
        if (!gpu_ok || !rsB_ok) {
            if (!rsB_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v4_rsB_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        // 6. GPU RS_Sum + Re-Encode(B) -> tx_B
        {
            BufferSpan rs_spans[6] = {rx_B, br_B, br_B, tx_B, ws_inv_perm_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 1u;
            rpc.rows_or_tokens = half_blocks_B;
            rpc.param_a        = own_u32_B;
            rpc.param_b        = 1u;
            rpc.param_c        = 1u;
            rpc.param_e        = q_flag;
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, rs_spans, 6u, &rpc, sizeof(rpc), bgx_B, bgy_B, 1u, false) ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }

        // 7. Async AG(B) on 1GbE || GPU next_stage2_A()
        errno = 0;
        if (!tp_comm_.begin_async(tp_comm_.user, tx_B.ptr, rx_B.ptr, pkt_B)) {
            std::snprintf(last_err_, sizeof(last_err_), "v4_agB_begin_failed(errno=%d)", errno);
            return false;
        }
        if (has_stage2_A) {
            gpu_ok = vk_ctx_.begin_batch() && next_stage2_A() && vk_ctx_.submit_and_wait();
            if (!gpu_ok) (void)vk_ctx_.submit_and_wait();
        } else {
            gpu_ok = true;
        }
        errno = 0;
        const bool agB_ok = tp_comm_.wait_async(tp_comm_.user);
        if (!gpu_ok || !agB_ok) {
            if (!agB_ok && last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v4_agB_wait_failed(errno=%d)", errno);
            }
            return false;
        }

        // 8. GPU AG_Decode(B) + mHC.post(B) + next_all_B()
        {
            BufferSpan ag_spans[6] = {rx_B, ws_dummy_, br_B, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util apc{};
            apc.op_mode        = 1u;
            apc.rows_or_tokens = half_blocks_B;
            apc.param_a        = send_u32_B;
            apc.param_b        = 0u;
            apc.param_c        = 0u;
            apc.param_e        = q_flag;
            const BufferSpan str_B = sub_span_rows(ws_streams_, T_A, T_B, static_cast<std::size_t>(W) * 4u);
            if (!vk_ctx_.begin_batch() ||
                !vk_ctx_.record_dispatch(kPipeV3Comm, ag_spans, 6u, &apc, sizeof(apc), bgx_B, bgy_B, 1u, false) ||
                !record_v3_mhc_slice(1u, T_A, T_B, C, num_modality_cur, str_B, nullptr, nullptr, br_B, 1u | 2u, true) ||
                !next_all_B() ||
                !vk_ctx_.submit_and_wait()) {
                return false;
            }
        }
        return true;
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

        const BufferSpan str_sl  = sub_span_rows(ws_streams_,   r_off, r_cnt, static_cast<std::size_t>(W) * 4u);
        const BufferSpan brin_sl = sub_span_rows(ws_branch_in_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan xn_sl   = sub_span_rows(ws_x_norm_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan g_sl    = sub_span_rows(g_span,        r_off, r_cnt, static_cast<std::size_t>(Hq) * 4u);
        const BufferSpan qkv_sl  = sub_span_rows(ws_scratch_a_, r_off, r_cnt, static_cast<std::size_t>(QKVsz) * 2u);

        const bool eff_reuse = reuse_qkv_w &&
                               (lin_g->meta.dtype != MAGI2_DTYPE_W3A8 && lin_g->meta.dtype != MAGI2_DTYPE_W4_INT8);
        return record_v3_mhc_slice(0u, r_off, r_cnt, C, num_modality, str_sl, mhc_a_w, mhc_a_b, brin_sl, 1u | 2u, !first_in_batch) &&
               record_v3_mhc_slice(2u, r_off, r_cnt, C, num_modality, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true) &&
               record_v3_linear_slice(*lin_g, nullptr, Hq, C, r_off, r_cnt, num_modality, xn_sl, g_sl, 0u, true, false, false, true) &&
               record_v3_linear_slice(*qkv_w, nullptr, QKVsz, C, r_off, r_cnt, num_modality, xn_sl, qkv_sl, 0u, true, true, true, true, false, 0u, eff_reuse);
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
            ws_moe_interm_,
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
        const BufferSpan str_sl  = sub_span_rows(ws_streams_,   r_off, r_cnt, static_cast<std::size_t>(W) * 4u);
        const BufferSpan brin_sl = sub_span_rows(ws_branch_in_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan xn_sl   = sub_span_rows(ws_x_norm_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan gu_sl   = sub_span_rows(ws_scratch_a_, r_off, r_cnt, static_cast<std::size_t>(F) * 2u);

        return record_v3_mhc_slice(0u, r_off, r_cnt, C, num_modality, str_sl, mhc_m_w, mhc_m_b, brin_sl, 1u | 2u, !first_in_batch) &&
               record_v3_mhc_slice(2u, r_off, r_cnt, C, num_modality, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true) &&
               record_v3_linear_slice(*gu_w, nullptr, 2u * F, C, r_off, r_cnt, num_modality, xn_sl, gu_sl, 1u, true, true, true, true, false, 0u, reuse_gu_w);
    }

    bool record_v4_moe_pre_stage1_slice(
        std::uint32_t layer_idx,
        std::uint32_t num_modality,
        std::uint32_t T,
        std::uint32_t r_off,
        std::uint32_t r_cnt,
        bool          first_in_batch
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

        const BufferSpan str_sl  = sub_span_rows(ws_streams_,   r_off, r_cnt, static_cast<std::size_t>(W) * 4u);
        const BufferSpan brin_sl = sub_span_rows(ws_branch_in_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan xn_sl   = sub_span_rows(ws_x_norm_,    r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        const BufferSpan rx_sl   = sub_span_rows(ws_rot_x_,     r_off, r_cnt, static_cast<std::size_t>(C) * 2u);

        if (!record_v3_mhc_slice(0u, r_off, r_cnt, C, num_modality, str_sl, mhc_m_w, mhc_m_b, brin_sl, 1u | 2u, !first_in_batch) ||
            !record_v3_mhc_slice(2u, r_off, r_cnt, C, MAGI2_NUM_MODALITIES, brin_sl, pre_n, nullptr, xn_sl, 1u | 2u | 4u, true)) {
            return false;
        }
        const bool xnorm_rot = (s_gu->meta.dtype == MAGI2_DTYPE_W3A8 || s_gu->meta.dtype == MAGI2_DTYPE_W4_INT8);
        if (xnorm_rot && !record_v3_convrot256(xn_sl, rx_sl, r_cnt * C, false, true)) {
            return false;
        }
        const BufferSpan & x_for_s = xnorm_rot ? rx_sl : xn_sl;
        return record_v3_linear_slice(*split_w, nullptr, mid, C, r_off, r_cnt, 1u, x_for_s,
                                      sub_span_rows(split_span, r_off, r_cnt, static_cast<std::size_t>(mid) * 2u),
                                      0u, true, true, true, true, xnorm_rot) &&
               record_v3_linear_slice(*s_gu, nullptr, 2u * f_shr, C, r_off, r_cnt, 1u, x_for_s,
                                      sub_span_rows(s_tmp_span, r_off, r_cnt, static_cast<std::size_t>(f_shr) * 2u),
                                      1u, true, true, true, true, xnorm_rot) &&
               record_v3_linear_slice(*m_gu, nullptr, 2u * f_mod, C, r_off, r_cnt, MAGI2_NUM_MODALITIES, x_for_s,
                                      sub_span_rows(m_tmp_span, r_off, r_cnt, static_cast<std::size_t>(f_mod) * 2u),
                                      1u, true, true, true, true, xnorm_rot);
    }

    bool record_v4_moe_pre_stage2_slice(
        std::uint32_t layer_idx,
        std::uint32_t T,
        std::uint32_t r_off,
        std::uint32_t r_cnt,
        bool          barrier_before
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
        const BufferSpan rlog_sl = sub_span_rows(ws_moe_interm_,   r_off, r_cnt, static_cast<std::size_t>(H) * E * 4u);
        const BufferSpan reid_sl = sub_span_rows(ws_router_eids_,  r_off, r_cnt, static_cast<std::size_t>(H) * K * 4u);
        const BufferSpan rprb_sl = sub_span_rows(ws_router_probs_, r_off, r_cnt, static_cast<std::size_t>(H) * K * 4u);

        if (!record_v3_linear_slice(*s_dn, nullptr, C, f_shr, r_off, r_cnt, 1u,
                                    sub_span_rows(s_tmp_span, r_off, r_cnt, static_cast<std::size_t>(f_shr) * 2u),
                                    sub_span_rows(ws_scratch_c_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u),
                                    0u, true, true, true, barrier_before) ||
            !record_v3_linear_slice(*m_dn, nullptr, C, f_mod, r_off, r_cnt, MAGI2_NUM_MODALITIES,
                                    sub_span_rows(m_tmp_span, r_off, r_cnt, static_cast<std::size_t>(f_mod) * 2u),
                                    sub_span_rows(ws_scratch_d_, r_off, r_cnt, static_cast<std::size_t>(C) * 2u),
                                    0u, true, true, true, true) ||
            !record_v3_linear_slice(*rtr_w, nullptr, H * E, d, r_off, r_cnt, 1u,
                                    sp_sl, rlog_sl, 0u, true, false, false, true, false, H)) {
            return false;
        }
        BufferSpan rspans[6] = {rlog_sl, rtr_b->gpu_span, reid_sl, rprb_sl, ws_dummy_, ws_mod_};
        PushV3Util rpc{};
        rpc.op_mode        = 6u;
        rpc.rows_or_tokens = r_cnt;
        rpc.cols_or_dim    = E;
        rpc.param_a        = H;
        rpc.param_b        = K;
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
        const BufferSpan sd_sl = sub_span_rows(ws_scratch_d_,  r_off, r_cnt, static_cast<std::size_t>(C) * 2u);
        BufferSpan cspans[6] = {br_sl, sc_sl, br_sl, ws_dummy_, sd_sl, ws_mod_};
        PushV3Util cpc{};
        cpc.op_mode        = 5u;
        cpc.rows_or_tokens = (r_cnt * C) >> 1u;
        std::uint32_t cgx = 0u, cgy = 0u;
        split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
        return vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, barrier_before);
    }

    bool run_v4_overlapped_layer(
        std::uint32_t          layer_idx,
        std::uint32_t          num_modality,
        bool                   is_moe,
        bool                   has_next,
        std::uint32_t          next_num_modality,
        std::uint32_t          T_A,
        const ForwardContext & ctx,
        bool &                 attn_precomputed
    ) noexcept {
        const std::uint32_t T   = ctx.total;
        const std::uint32_t T_B = T - T_A;
        const std::uint32_t C   = hdr_.hidden_size;
        const std::uint32_t Hq  = hdr_.num_heads_q;
        const std::uint32_t Hkv = hdr_.num_heads_kv;
        const std::uint32_t D   = hdr_.head_dim;
        const std::uint32_t Qsz = Hq * D;
        const std::uint32_t KVsz = Hkv * D;

        const std::string lpfx = "block.layers." + std::to_string(layer_idx) + ".";
        const std::string apfx = lpfx + "attention.";
        const TensorView * prj_w = find_tensor(apfx + "linear_proj.weight");
        const TensorView * q_n   = find_tensor(apfx + "q_norm.weight");
        const TensorView * k_n   = find_tensor(apfx + "k_norm.weight");
        const TensorView * snk_t = find_tensor(apfx + "sinks");
        if (!prj_w || !q_n || !k_n || !snk_t) return false;

        bool head0_io_ok = true;
        std::thread head0_thr;
        int h0_cache_idx = -1;
        if (is_moe) {
            if (layer_idx >= moe_readers_.size() || !moe_readers_[layer_idx].is_open()) return false;
            if (moe_readers_[layer_idx].header().dtype != MAGI2_DTYPE_W3A8) return false;
            const std::uint32_t E = hdr_.moe_experts_per_head;
            h0_cache_idx = find_moe_cache_slot(layer_idx, 0u);
            if (h0_cache_idx >= 0) {
                MoeCacheSlot & cs = gpu_moe_cache_slots_[static_cast<std::size_t>(h0_cache_idx)];
                if (!cs.populated) {
                    head0_thr = std::thread([&, bank_i = cs.bank_idx, boff = cs.byte_off, blen = cs.byte_len, E]() {
                        head0_io_ok = moe_readers_[layer_idx].read_expert_span_raw(0u, E, gpu_moe_cache_banks_[bank_i].mapped + boff, blen);
                    });
                }
            } else {
                head0_thr = std::thread([&, E]() {
                    head0_io_ok = moe_readers_[layer_idx].read_expert_span_raw(0u, E, gpu_moe_ring_[0].mapped, gpu_moe_ring_[0].size);
                });
            }
        }
        auto join_head0 = [&]() {
            if (head0_thr.joinable()) head0_thr.join();
        };

        // 1. Attention Pre-QKV + Pass 0 (skipped if overlapped behind Layer l-1 Exit!) + Pass 1 FlashAttention + prj_w(Half A)
        if (!vk_ctx_.begin_batch()) {
            join_head0();
            return false;
        }
        bool batch_has_work = false;
        if (!attn_precomputed) {
            if (!record_v4_attn_qkv_slice(layer_idx, num_modality, T, 0u, T, true, false) ||
                !record_v4_attn_pass0_slice(layer_idx, num_modality, ctx, 0u, T, true)) {
                join_head0();
                return false;
            }
            batch_has_work = true;
        }

        const std::uint32_t g_hq = global_num_heads_q();
        const std::uint32_t rope_dim  = (g_hq > 0u && (C % g_hq) == 0u) ? (C / g_hq) : D;
        const std::uint32_t rope_half = rope_dim >> 1u;
        const std::size_t kv_bytes = align256(static_cast<std::size_t>(T) * KVsz * 2u);
        const std::size_t g_bytes  = align256(static_cast<std::size_t>(T) * Hq * 4u);
        BufferSpan k_span = sub_span_bytes(ws_scratch_d_, 0u,           kv_bytes);
        BufferSpan v_span = sub_span_bytes(ws_scratch_d_, kv_bytes,     kv_bytes);
        BufferSpan g_span = sub_span_bytes(ws_scratch_d_, 2u * kv_bytes, g_bytes);

        BufferSpan attn_spans[13] = {
            ws_scratch_a_, q_n->gpu_span, k_n->gpu_span, ws_rope_, snk_t->gpu_span, g_span,
            ws_perm_, ws_inv_perm_, ws_mod_, ws_scratch_b_, k_span, v_span, ws_moe_interm_,
        };
        PushAttn pca{};
        pca.seq_total     = T;
        pca.seq_valid     = ctx.valid;
        pca.num_heads_q   = Hq;
        pca.num_heads_kv  = Hkv;
        pca.num_modality  = num_modality | (rope_half << 8u);
        pca.rms_eps       = 1.0e-6f;
        pca.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

        const std::uint32_t gqa_ratio = Hq / Hkv;
        const std::uint32_t bm_q = 64u / gqa_ratio;
        static constexpr std::uint32_t kV3AttnRowChunk = 4096u;
        const std::uint32_t vid_toks   = ctx.sizes[MAGI2_MOD_VIDEO];
        const std::uint32_t n_vblks    = vid_toks >> 6u;
        const std::uint32_t total_blks = (ctx.valid + 63u) >> 6u;
        const bool is_mid_layer = (hdr_.num_layers_total >= 8u)
                                      ? (layer_idx >= 2u && layer_idx + 2u < hdr_.num_layers_total)
                                      : (layer_idx > 0u && layer_idx + 1u < hdr_.num_layers_total);
        const std::uint32_t keep_vblks = std::max<std::uint32_t>(3u, (n_vblks * 2u + 4u) / 5u);
        const bool run_spark = ctx.use_spark_step && ctx.video_prefix_contiguous &&
                               is_mid_layer && n_vblks > keep_vblks && total_blks <= 510u;

        if (run_spark) {
            BufferSpan pool_spans[6] = {k_span, ws_dummy_, ws_k_cent_, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util ppc{};
            ppc.op_mode        = 4u;
            ppc.rows_or_tokens = ctx.valid;
            ppc.cols_or_dim    = vid_toks;
            ppc.param_b        = Hkv;
            if (!vk_ctx_.record_dispatch(kPipeV3Comm, pool_spans, 6u, &ppc, sizeof(ppc), n_vblks, Hkv, 1u, batch_has_work)) {
                join_head0();
                return false;
            }
            batch_has_work = true;
            attn_spans[0] = ws_spark_tbl_;
            pca.num_modality |= 0x10000u;
        }

        auto record_pass1_chunk = [&](std::uint32_t r0, std::uint32_t r_cnt, bool need_bar) -> bool {
            const std::uint32_t q_wgs = (r_cnt + bm_q - 1u) / bm_q;
            if (run_spark) {
                BufferSpan sel_spans[6] = {ws_scratch_b_, ws_k_cent_, ws_spark_tbl_, ws_dummy_, ws_inv_perm_, ws_mod_};
                PushV3Util spc{};
                spc.op_mode        = 5u;
                spc.rows_or_tokens = ctx.valid;
                spc.cols_or_dim    = vid_toks;
                spc.param_a        = Hq;
                spc.param_b        = Hkv;
                spc.param_c        = keep_vblks;
                spc.param_d        = r0;
                if (!vk_ctx_.record_dispatch(kPipeV3Comm, sel_spans, 6u, &spc, sizeof(spc), q_wgs, Hkv, 1u, need_bar)) {
                    return false;
                }
                need_bar = true;
            }
            pca.pass_mode = 1u | (r0 << 8u);
            return vk_ctx_.record_dispatch(kPipeV3Attn, attn_spans, 13u, &pca, sizeof(pca), q_wgs, Hkv, 1u, need_bar);
        };

        if (T <= kV3AttnRowChunk) {
            if (!record_pass1_chunk(0u, T, batch_has_work)) {
                join_head0();
                return false;
            }
            batch_has_work = true;
        } else {
            if (batch_has_work && !vk_ctx_.submit_and_wait()) {
                join_head0();
                return false;
            }
            for (std::uint32_t r0 = 0u; r0 < T; r0 += kV3AttnRowChunk) {
                const std::uint32_t r_cnt = std::min(kV3AttnRowChunk, T - r0);
                if (!vk_ctx_.begin_batch() ||
                    !record_pass1_chunk(r0, r_cnt, false) ||
                    !vk_ctx_.submit_and_wait()) {
                    join_head0();
                    return false;
                }
            }
            if (!vk_ctx_.begin_batch()) {
                join_head0();
                return false;
            }
            batch_has_work = false;
        }

        const bool prj_rot = (prj_w->meta.dtype == MAGI2_DTYPE_W3A8 || prj_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
        if (prj_rot) {
            if (!record_v3_convrot256(ws_moe_interm_, ws_rot_x_, T * Qsz, false, batch_has_work) ||
                !record_v3_linear_slice(*prj_w, nullptr, C, Qsz, 0u, T_A, num_modality,
                                        sub_span_rows(ws_rot_x_, 0u, T_A, static_cast<std::size_t>(Qsz) * 2u),
                                        sub_span_rows(ws_branch_out_, 0u, T_A, static_cast<std::size_t>(C) * 2u),
                                        0u, true, true, true, true, true, 0u, false)) {
                join_head0();
                return false;
            }
        } else {
            if (!record_v3_linear_slice(*prj_w, nullptr, C, Qsz, 0u, T_A, num_modality,
                                        sub_span_rows(ws_moe_interm_, 0u, T_A, static_cast<std::size_t>(Qsz) * 2u),
                                        sub_span_rows(ws_branch_out_, 0u, T_A, static_cast<std::size_t>(C) * 2u),
                                        0u, true, true, true, batch_has_work)) {
                join_head0();
                return false;
            }
        }

        // 2. Transition 1: Attention Exit TP=2 All-Reduce overlapped with prj_w(Half B) + Layer l Dense/MoE Pre!
        const BufferSpan & prj_x_src = prj_rot ? ws_rot_x_ : ws_moe_interm_;
        auto produce_attn_B = [&]() -> bool {
            return record_v3_linear_slice(*prj_w, nullptr, C, Qsz, T_A, T_B, num_modality,
                                          sub_span_rows(prj_x_src, T_A, T_B, static_cast<std::size_t>(Qsz) * 2u),
                                          sub_span_rows(ws_branch_out_, T_A, T_B, static_cast<std::size_t>(C) * 2u),
                                          0u, true, true, true, false, prj_rot, 0u, prj_rot);
        };

        bool tr1_ok = false;
        if (is_moe) {
            tr1_ok = run_v4_tp2_overlapped_pipeline(
                ws_branch_out_, T, T_A, C, num_modality,
                produce_attn_B,
                [&]() { return record_v4_moe_pre_stage1_slice(layer_idx, num_modality, T, 0u, T_A, false); },
                [&]() { return record_v4_moe_pre_stage2_slice(layer_idx, T, 0u, T_A, false); },
                [&]() {
                    return record_v4_moe_pre_stage1_slice(layer_idx, num_modality, T, T_A, T_B, false) &&
                           record_v4_moe_pre_stage2_slice(layer_idx, T, T_A, T_B, true);
                },
                true);
        } else {
            tr1_ok = run_v4_tp2_overlapped_pipeline(
                ws_branch_out_, T, T_A, C, num_modality,
                produce_attn_B,
                [&]() { return record_v4_dense_mlp_gu_slice(layer_idx, num_modality, 0u, T_A, false, false); },
                []() { return true; },
                [&]() { return record_v4_dense_mlp_gu_slice(layer_idx, num_modality, T_A, T_B, false, true); },
                false);
        }
        if (!tr1_ok) {
            join_head0();
            if (last_err_[0] == '\0') {
                std::snprintf(last_err_, sizeof(last_err_), "v4_tr1_L%u:%s", layer_idx, vk_ctx_.last_error());
            }
            return false;
        }

        // 3. Layer l Mid-Body + Half-A Exit + Transition 2 (overlapped with Half-B Exit & Layer l+1 Attention Pre-QKV + Pass 0!)
        auto next_attn_s1_A = [&]() -> bool {
            return has_next ? record_v4_attn_qkv_slice(layer_idx + 1u, next_num_modality, T, 0u, T_A, false, false) : true;
        };
        auto next_attn_s2_A = [&]() -> bool {
            return has_next ? record_v4_attn_pass0_slice(layer_idx + 1u, next_num_modality, ctx, 0u, T_A, false) : true;
        };
        auto next_attn_all_B = [&]() -> bool {
            if (!has_next) return true;
            return record_v4_attn_qkv_slice(layer_idx + 1u, next_num_modality, T, T_A, T_B, false, true) &&
                   record_v4_attn_pass0_slice(layer_idx + 1u, next_num_modality, ctx, T_A, T_B, true);
        };

        if (!is_moe) {
            const TensorView * dn_w = find_tensor(lpfx + "mlp.down_proj.weight");
            if (!dn_w || !vk_ctx_.begin_batch()) return false;
            const std::uint32_t F = hdr_.intermediate_size;
            const bool dn_rot = (dn_w->meta.dtype == MAGI2_DTYPE_W3A8 || dn_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
            if (dn_rot) {
                if (!record_v3_convrot256(ws_scratch_a_, ws_rot_x_, T * F, false, false) ||
                    !record_v3_linear_slice(*dn_w, nullptr, C, F, 0u, T_A, num_modality,
                                            sub_span_rows(ws_rot_x_, 0u, T_A, static_cast<std::size_t>(F) * 2u),
                                            sub_span_rows(ws_branch_out_, 0u, T_A, static_cast<std::size_t>(C) * 2u),
                                            0u, true, true, true, true, true, 0u, false)) {
                    return false;
                }
            } else {
                if (!record_v3_linear_slice(*dn_w, nullptr, C, F, 0u, T_A, num_modality,
                                            sub_span_rows(ws_scratch_a_, 0u, T_A, static_cast<std::size_t>(F) * 2u),
                                            sub_span_rows(ws_branch_out_, 0u, T_A, static_cast<std::size_t>(C) * 2u),
                                            0u, true, true, true, false)) {
                    return false;
                }
            }
            const BufferSpan & dn_x_src = dn_rot ? ws_rot_x_ : ws_scratch_a_;
            const bool tr2_ok = run_v4_tp2_overlapped_pipeline(
                ws_branch_out_, T, T_A, C, num_modality,
                [&]() {
                    return record_v3_linear_slice(*dn_w, nullptr, C, F, T_A, T_B, num_modality,
                                                  sub_span_rows(dn_x_src, T_A, T_B, static_cast<std::size_t>(F) * 2u),
                                                  sub_span_rows(ws_branch_out_, T_A, T_B, static_cast<std::size_t>(C) * 2u),
                                                  0u, true, true, true, false, dn_rot, 0u, dn_rot);
                },
                next_attn_s1_A, next_attn_s2_A, next_attn_all_B, has_next);
            if (!tr2_ok) {
                if (last_err_[0] == '\0') {
                    std::snprintf(last_err_, sizeof(last_err_), "v4_dense_tr2_L%u:%s", layer_idx, vk_ctx_.last_error());
                }
                return false;
            }
            attn_precomputed = has_next;
            return true;
        }

        // Routed MoE 8-head loop (MoE Pre already completed during Transition 1!)
        join_head0();
        if (!head0_io_ok) {
            std::snprintf(last_err_, sizeof(last_err_), "v4_moe_h0_io_L%u_failed", layer_idx);
            return false;
        }
        if (h0_cache_idx >= 0) {
            gpu_moe_cache_slots_[static_cast<std::size_t>(h0_cache_idx)].populated = true;
        }

        const TensorView * merge_w = find_tensor(lpfx + "mlp.merge_linear.weight");
        if (!merge_w) return false;
        const std::uint32_t mid   = hdr_.split_merge_size;
        const std::uint32_t H     = hdr_.moe_num_heads;
        const std::uint32_t E     = hdr_.moe_experts_per_head;
        const std::uint32_t K     = hdr_.moe_top_k;
        const std::uint32_t d     = mid / H;
        const std::uint32_t f_exp = hdr_.moe_expert_interm;
        const DirectMoeBundleReader & reader = moe_readers_[layer_idx];
        const Magi2MoeBundleHeader &  mhdr   = reader.header();
        const std::size_t lut_slot = static_cast<std::size_t>(1u + (layer_idx - hdr_.layer_start));
        const BufferSpan  cb_span  = make_span(gpu_moe_luts_, lut_slot * MAGI2_QTIP_LUTS_BYTES, 64u);

        const std::size_t split_bytes    = align256(static_cast<std::size_t>(T) * mid * 2u);
        const std::size_t sorted_x_bytes = align256(static_cast<std::size_t>(T) * K * d * 2u);
        const std::size_t slot_out_bytes = align256(static_cast<std::size_t>(T) * K * d * 4u);
        const BufferSpan split_span    = sub_span_bytes(ws_scratch_a_, 0u, split_bytes);
        const BufferSpan sorted_x_span = sub_span_bytes(ws_scratch_a_, split_bytes, sorted_x_bytes);
        const BufferSpan slot_out_span = sub_span_bytes(ws_scratch_a_, split_bytes + sorted_x_bytes, slot_out_bytes);

        struct V3HeadPlan {
            std::vector<std::uint32_t> active_experts;
            std::vector<std::uint32_t> tiles;
            std::vector<std::uint32_t> tok_ids;
            std::vector<float>         probs;
            std::vector<std::uint32_t> tok_slots;
            std::uint32_t              e_min = UINT32_MAX;
            std::uint32_t              e_max = 0;
        };
        std::vector<V3HeadPlan> plans(H);
        const auto * top_eids  = reinterpret_cast<const std::uint32_t *>(ws_router_eids_.ptr);
        const auto * top_probs = reinterpret_cast<const float *>(ws_router_probs_.ptr);

        struct Asg {
            std::uint32_t tok;
            float         prob;
        };
        auto bucket_range = [&](std::uint32_t h0, std::uint32_t h1) {
            std::vector<std::vector<Asg>> buckets(E);
            std::vector<std::uint32_t> tok_fill(T);
            for (std::uint32_t h = h0; h < h1; ++h) {
                for (auto & b : buckets) b.clear();
                for (std::uint32_t s = 0; s < T; ++s) {
                    const std::size_t base = (static_cast<std::size_t>(s) * H + h) * K;
                    for (std::uint32_t k = 0; k < K; ++k) {
                        const std::uint32_t eid = top_eids[base + k];
                        if (eid < E) buckets[eid].push_back({s, top_probs[base + k]});
                    }
                }
                V3HeadPlan & hp = plans[h];
                std::fill(tok_fill.begin(), tok_fill.end(), 0u);
                hp.tok_ids.reserve(static_cast<std::size_t>(T) * K);
                hp.probs.reserve(static_cast<std::size_t>(T) * K);
                hp.tok_slots.assign(static_cast<std::size_t>(T) * K, 0u);
                hp.active_experts.reserve(E);
                hp.tiles.reserve(((static_cast<std::size_t>(T) * K) / 64u + E + 4u) * 4u);
                for (std::uint32_t e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    if (e < hp.e_min) hp.e_min = e;
                    if (e > hp.e_max) hp.e_max = e;
                }
                const bool full_span = (h == 0u || find_moe_cache_slot(layer_idx, h) >= 0);
                const std::uint32_t base_e = full_span ? 0u : hp.e_min;
                for (std::uint32_t e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    const std::uint32_t active_slot = static_cast<std::uint32_t>(hp.active_experts.size());
                    hp.active_experts.push_back(e - base_e);
                    const std::uint32_t exp_a0  = static_cast<std::uint32_t>(hp.tok_ids.size());
                    const std::uint32_t exp_cnt = static_cast<std::uint32_t>(buckets[e].size());
                    for (const auto & asg : buckets[e]) {
                        const std::uint32_t flat_idx = static_cast<std::uint32_t>(hp.tok_ids.size());
                        hp.tok_ids.push_back(asg.tok);
                        hp.probs.push_back(asg.prob);
                        hp.tok_slots[static_cast<std::size_t>(asg.tok) * K + tok_fill[asg.tok]++] = flat_idx;
                    }
                    for (std::uint32_t off = 0u; off < exp_cnt; off += 64u) {
                        hp.tiles.push_back(active_slot);
                        hp.tiles.push_back(exp_a0 + off);
                        hp.tiles.push_back(std::min(64u, exp_cnt - off));
                        hp.tiles.push_back(0u);
                    }
                }
            }
        };
        if (H >= 4u && T >= 64u) {
            std::thread b_thrs[4];
            for (std::uint32_t ti = 0; ti < 4u; ++ti) {
                b_thrs[ti] = std::thread(bucket_range, (H * ti) / 4u, (H * (ti + 1u)) / 4u);
            }
            for (std::uint32_t ti = 0; ti < 4u; ++ti) b_thrs[ti].join();
        } else {
            bucket_range(0u, H);
        }

        auto stream_v3_head = [&](std::uint32_t h_idx) -> bool {
            const V3HeadPlan & hp = plans[h_idx];
            if (hp.e_min > hp.e_max) return true;
            const int cidx = find_moe_cache_slot(layer_idx, h_idx);
            if (cidx >= 0) {
                MoeCacheSlot & cs = gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)];
                if (cs.populated) return true;
                const bool ok = reader.read_expert_span_raw(
                    h_idx * E, E, gpu_moe_cache_banks_[cs.bank_idx].mapped + cs.byte_off, cs.byte_len);
                if (ok) cs.populated = true;
                return ok;
            }
            const std::uint32_t span_cnt = hp.e_max - hp.e_min + 1u;
            UmaBuffer & dst_ring = gpu_moe_ring_[h_idx & 1u];
            return reader.read_expert_span_raw(h_idx * E + hp.e_min, span_cnt, dst_ring.mapped, dst_ring.size);
        };

        for (std::uint32_t h = 0; h < H; ++h) {
            bool next_ok = true;
            std::thread prefetch_thr;
            if (h + 1u < H) {
                prefetch_thr = std::thread([&, next_h = h + 1u]() {
                    next_ok = stream_v3_head(next_h);
                });
            }

            const V3HeadPlan & hp = plans[h];
            const std::uint32_t n_act      = static_cast<std::uint32_t>(hp.active_experts.size());
            const std::uint32_t n_asg_head = static_cast<std::uint32_t>(hp.tok_ids.size());
            const std::uint32_t num_tiles  = static_cast<std::uint32_t>(hp.tiles.size() >> 2u);
            const std::size_t act_bytes    = n_act * sizeof(std::uint32_t);
            const std::size_t tiles_bytes  = hp.tiles.size() * sizeof(std::uint32_t);
            if (num_tiles > 0 && n_asg_head > 0 && n_act > 0) {
                std::memcpy(ws_moe_idx_.ptr, hp.active_experts.data(), act_bytes);
                std::memcpy(ws_moe_idx_.ptr + act_bytes, hp.tiles.data(), tiles_bytes);
                std::memcpy(ws_moe_idx_.ptr + act_bytes + tiles_bytes, hp.tok_ids.data(), n_asg_head * sizeof(std::uint32_t));
                std::memcpy(ws_moe_probs_.ptr, hp.probs.data(), n_asg_head * sizeof(float));
            }
            if (!hp.tok_slots.empty()) {
                std::memcpy(ws_moe_slots_.ptr, hp.tok_slots.data(), hp.tok_slots.size() * sizeof(std::uint32_t));
            }

            if (!vk_ctx_.begin_batch()) {
                if (prefetch_thr.joinable()) prefetch_thr.join();
                return false;
            }

            bool need_bar = false;
            if (num_tiles > 0 && n_asg_head > 0 && n_act > 0 && hp.e_min <= hp.e_max) {
                const int cidx = find_moe_cache_slot(layer_idx, h);
                const BufferSpan src_ring = (cidx >= 0)
                    ? make_span(gpu_moe_cache_banks_[gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)].bank_idx],
                                gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)].byte_off,
                                gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)].byte_len)
                    : make_span(gpu_moe_ring_[h & 1u]);
                const BufferSpan act_span   = sub_span_bytes(ws_moe_idx_, 0u, act_bytes);
                const BufferSpan tiles_span = sub_span_bytes(ws_moe_idx_, act_bytes, tiles_bytes);
                const std::uint32_t tok_ids_u32_off = static_cast<std::uint32_t>((act_bytes + tiles_bytes) >> 2u);

                {
                    BufferSpan pspans[6] = {split_span, ws_moe_idx_, sorted_x_span, ws_dummy_, ws_dummy_, ws_mod_};
                    PushV3Util ppc{};
                    ppc.op_mode        = 3u;
                    ppc.rows_or_tokens = n_asg_head;
                    ppc.cols_or_dim    = d;
                    ppc.param_a        = h;
                    ppc.param_b        = H;
                    ppc.param_e        = tok_ids_u32_off;
                    std::uint32_t pgx = 0u, pgy = 0u;
                    split_wg_2d((n_asg_head * (d >> 3u) + 255u) >> 8u, pgx, pgy);
                    if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, pspans, 6u, &ppc, sizeof(ppc), pgx, pgy, 1u, false)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }
                {
                    BufferSpan uspans[6] = {src_ring, cb_span, ws_w_i8_, ws_w_sc_, act_span, ws_mod_};
                    PushV3Util upc{};
                    upc.op_mode        = 1u;
                    upc.rows_or_tokens = 2u * f_exp;
                    upc.cols_or_dim    = d;
                    upc.param_a        = 3u;
                    upc.param_b        = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                    upc.param_c        = 0u;
                    upc.param_d        = n_act;
                    upc.param_e        = 0u;
                    const std::uint32_t items_gu = (2u * f_exp) * (d >> 3u);
                    if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc),
                                                 (items_gu + 255u) >> 8u, n_act, 1u, false)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }
                {
                    BufferSpan gspans[6] = {ws_w_i8_, ws_w_sc_, sorted_x_span, ws_moe_interm_, tiles_span, ws_moe_probs_};
                    PushV3Gemm gpc{};
                    gpc.num_rows            = num_tiles;
                    gpc.in_features         = d;
                    gpc.out_features        = f_exp;
                    gpc.weight_dtype        = 0u;
                    gpc.op_mode             = 2u;
                    gpc.flags               = 1u | 2u;
                    gpc.moe_rows_per_expert = 2u * f_exp;
                    if (!vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc),
                                                 (f_exp + 63u) >> 6u, num_tiles, 1u, true)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }
                if (!record_v3_convrot256(ws_moe_interm_, ws_moe_interm_, n_asg_head * f_exp, false, true)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
                {
                    BufferSpan uspans[6] = {src_ring, cb_span, ws_w_i8_, ws_w_sc_, act_span, ws_mod_};
                    PushV3Util upc{};
                    upc.op_mode        = 1u;
                    upc.rows_or_tokens = d;
                    upc.cols_or_dim    = f_exp;
                    upc.param_a        = 3u;
                    upc.param_b        = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                    upc.param_c        = 8u;
                    upc.param_d        = n_act;
                    upc.param_e        = static_cast<std::uint32_t>(mhdr.gate_up_bytes);
                    const std::uint32_t items_dn = d * (f_exp >> 3u);
                    if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc),
                                                 (items_dn + 255u) >> 8u, n_act, 1u, false)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }
                {
                    BufferSpan gspans[6] = {ws_w_i8_, ws_w_sc_, ws_moe_interm_, slot_out_span, tiles_span, ws_moe_probs_};
                    PushV3Gemm gpc{};
                    gpc.num_rows            = num_tiles;
                    gpc.in_features         = f_exp;
                    gpc.out_features        = d;
                    gpc.weight_dtype        = 0u;
                    gpc.op_mode             = 3u;
                    gpc.flags               = 1u;
                    gpc.moe_rows_per_expert = d;
                    if (!vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc),
                                                 (d + 127u) >> 7u, num_tiles, 1u, true)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }
                need_bar = true;
            }

            {
                BufferSpan gspans[6] = {slot_out_span, ws_moe_slots_, ws_scratch_b_, ws_dummy_, ws_dummy_, ws_mod_};
                PushV3Util gpc{};
                gpc.op_mode        = 4u;
                gpc.rows_or_tokens = T;
                gpc.cols_or_dim    = d;
                gpc.param_a        = h;
                gpc.param_b        = H;
                gpc.param_e        = (num_tiles > 0 && n_asg_head > 0 && n_act > 0) ? K : 0u;
                std::uint32_t ggx = 0u, ggy = 0u;
                split_wg_2d((T * (d >> 1u) + 255u) >> 8u, ggx, ggy);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, gspans, 6u, &gpc, sizeof(gpc), ggx, ggy, 1u, need_bar)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
            }

            if (h + 1u < H) {
                const bool gpu_ok = vk_ctx_.submit_and_wait();
                if (prefetch_thr.joinable()) prefetch_thr.join();
                if (!gpu_ok || !next_ok) {
                    std::snprintf(last_err_, sizeof(last_err_), "v4_moe_H%u_L%u:gpu=%d(%s)_io=%d",
                                  h, layer_idx, gpu_ok ? 1 : 0, vk_ctx_.last_error(), next_ok ? 1 : 0);
                    return false;
                }
            } else {
                if (prefetch_thr.joinable()) prefetch_thr.join();
                const bool merge_rot = (merge_w->meta.dtype == MAGI2_DTYPE_W3A8 || merge_w->meta.dtype == MAGI2_DTYPE_W4_INT8);
                if (merge_rot) {
                    if (!record_v3_convrot256(ws_scratch_b_, ws_rot_x_, T * mid, false, true) ||
                        !record_v3_linear_slice(*merge_w, nullptr, C, mid, 0u, T_A, 1u,
                                                sub_span_rows(ws_rot_x_, 0u, T_A, static_cast<std::size_t>(mid) * 2u),
                                                sub_span_rows(ws_branch_out_, 0u, T_A, static_cast<std::size_t>(C) * 2u),
                                                0u, true, true, true, true, true, 0u, false)) {
                        return false;
                    }
                } else {
                    if (!record_v3_linear_slice(*merge_w, nullptr, C, mid, 0u, T_A, 1u,
                                                sub_span_rows(ws_scratch_b_, 0u, T_A, static_cast<std::size_t>(mid) * 2u),
                                                sub_span_rows(ws_branch_out_, 0u, T_A, static_cast<std::size_t>(C) * 2u),
                                                0u, true, true, true, true)) {
                        return false;
                    }
                }
                if (!record_v4_3way_combine_slice(0u, T_A, C, true)) {
                    return false;
                }
                const BufferSpan & mrg_x_src = merge_rot ? ws_rot_x_ : ws_scratch_b_;
                const bool tr2_ok = run_v4_tp2_overlapped_pipeline(
                    ws_branch_out_, T, T_A, C, num_modality,
                    [&]() {
                        return record_v3_linear_slice(*merge_w, nullptr, C, mid, T_A, T_B, 1u,
                                                      sub_span_rows(mrg_x_src, T_A, T_B, static_cast<std::size_t>(mid) * 2u),
                                                      sub_span_rows(ws_branch_out_, T_A, T_B, static_cast<std::size_t>(C) * 2u),
                                                      0u, true, true, true, false, merge_rot, 0u, merge_rot) &&
                               record_v4_3way_combine_slice(T_A, T_B, C, true);
                    },
                    next_attn_s1_A, next_attn_s2_A, next_attn_all_B, has_next);
                if (!tr2_ok) {
                    if (last_err_[0] == '\0') {
                        std::snprintf(last_err_, sizeof(last_err_), "v4_moe_tr2_L%u:%s", layer_idx, vk_ctx_.last_error());
                    }
                    return false;
                }
                attn_precomputed = has_next;
            }
        }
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
            ws_moe_interm_, // out_sorted (BF16)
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
        static constexpr std::uint32_t kV3AttnRowChunk = 4096u;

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
                BufferSpan sel_spans[6] = {ws_scratch_b_, ws_k_cent_, ws_spark_tbl_, ws_dummy_, ws_inv_perm_, ws_mod_};
                PushV3Util spc{};
                spc.op_mode        = 5u;
                spc.rows_or_tokens = ctx.valid;
                spc.cols_or_dim    = vid_toks;
                spc.param_a        = Hq;
                spc.param_b        = Hkv;
                spc.param_c        = keep_vblks;
                spc.param_d        = r0;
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

        if (!record_v3_linear(*prj_w, nullptr, C, Qsz, T, num_modality, ws_moe_interm_, ws_branch_out_, 0u, true, true, true, true)) return false;
        if (!record_v3_tp2_allreduce_and_mhc_post(ws_branch_out_, T, C, num_modality)) return false;
        return true;
    }

    bool record_v3_tp2_allreduce_and_mhc_post(
        BufferSpan &  branch_bf16,
        std::uint32_t T,
        std::uint32_t C,
        std::uint32_t num_modality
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
            if (!vk_ctx_.submit_and_wait()) return false;
            if (!tp_comm_.exchange(tp_comm_.user, branch_bf16.ptr + send_u32 * 4u, ws_wire_rx_.ptr, pkt_bytes)) {
                return false;
            }
            BufferSpan sum_spans[6] = {ws_wire_rx_, branch_bf16, branch_bf16, ws_dummy_, ws_inv_perm_, ws_mod_};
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

        // Fast GPU Aligned-Q8 (36 B/blk) or Aligned-Q4 (20 B/blk) Full-Duplex Ring All-Reduce with 100% bit-identical TP0/TP1 sync
        const bool is_q4 = (tp_comm_.wire_dtype == MAGI2_DTYPE_Q4_0);
        const std::uint32_t q_flag    = is_q4 ? 1u : 0u;
        const std::size_t   blk_bytes = is_q4 ? 20u : 36u;
        const std::size_t   pkt_bytes = static_cast<std::size_t>(half_blocks) * blk_bytes;
        std::uint32_t bgx = 0u, bgy = 0u;
        split_wg_2d((half_blocks + 255u) >> 8u, bgx, bgy);

        // Phase 1a: Fuse send-half Q8/Q4 encode onto current open batch before submit
        {
            BufferSpan enc_spans[6] = {branch_bf16, ws_dummy_, ws_wire_tx_, ws_dummy_, ws_inv_perm_, ws_mod_};
            PushV3Util epc{};
            epc.op_mode        = 0u;
            epc.rows_or_tokens = half_blocks;
            epc.param_a        = send_u32;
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
        if (!record_v3_linear(*gu_w, nullptr, 2u * F, C, T, num_modality, ws_x_norm_, ws_scratch_a_, 1u, true, true, true, true)) return false;
        if (!record_v3_linear(*dn_w, nullptr, C, F, T, num_modality, ws_scratch_a_, ws_branch_out_, 0u, true, true, true, true)) return false;
        if (!record_v3_tp2_allreduce_and_mhc_post(ws_branch_out_, T, C, num_modality)) return false;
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
        if (mhdr.dtype != MAGI2_DTYPE_W3A8) return false;

        const std::size_t lut_slot = static_cast<std::size_t>(1u + (layer_idx - hdr_.layer_start));
        const BufferSpan cb_span = make_span(gpu_moe_luts_, lut_slot * MAGI2_QTIP_LUTS_BYTES, 64u);

        // 1. Launch async 4-thread O_DIRECT prefetch of Head 0 BEFORE Attention so Head-0 SSD I/O is 100% hidden!
        bool head0_io_ok = true;
        std::thread head0_thr;
        const int h0_cache_idx = find_moe_cache_slot(layer_idx, 0u);
        if (h0_cache_idx >= 0) {
            MoeCacheSlot & cs = gpu_moe_cache_slots_[static_cast<std::size_t>(h0_cache_idx)];
            if (!cs.populated) {
                head0_thr = std::thread([&, bank_i = cs.bank_idx, boff = cs.byte_off, blen = cs.byte_len]() {
                    head0_io_ok = reader.read_expert_span_raw(0u, E, gpu_moe_cache_banks_[bank_i].mapped + boff, blen);
                });
            }
        } else {
            head0_thr = std::thread([&]() {
                head0_io_ok = reader.read_expert_span_raw(0u, E, gpu_moe_ring_[0].mapped, gpu_moe_ring_[0].size);
            });
        }

        // 2. Run Attention block on GPU while 4 CPU threads stream Head 0 from NVMe in parallel
        if (!vk_ctx_.begin_batch() ||
            !record_v3_attention_block(layer_idx, num_modality, ctx, true) ||
            !vk_ctx_.submit_and_wait()) {
            if (head0_thr.joinable()) head0_thr.join();
            std::snprintf(last_err_, sizeof(last_err_), "v3_moe_attn_L%u:%s", layer_idx, vk_ctx_.last_error());
            return false;
        }

        // 3. Batch 1b: mHC.pre + pre_norm + rotate(x_norm) ONCE + Shared + Modality + Split + Router GEMM + GPU Router Top-K + ConvRot(split)
        const std::size_t split_bytes    = align256(static_cast<std::size_t>(T) * mid * 2u);
        const std::size_t sorted_x_bytes = align256(static_cast<std::size_t>(T) * K * d * 2u);
        const std::size_t slot_out_bytes = align256(static_cast<std::size_t>(T) * K * d * 4u);
        const BufferSpan split_span{ws_scratch_a_.buffer, ws_scratch_a_.offset, split_bytes, ws_scratch_a_.ptr};
        const BufferSpan sorted_x_span{
            ws_scratch_a_.buffer,
            ws_scratch_a_.offset + split_bytes,
            sorted_x_bytes,
            ws_scratch_a_.ptr + split_bytes,
        };
        const BufferSpan slot_out_span{
            ws_scratch_a_.buffer,
            ws_scratch_a_.offset + split_bytes + sorted_x_bytes,
            slot_out_bytes,
            ws_scratch_a_.ptr + split_bytes + sorted_x_bytes,
        };

        if (!vk_ctx_.begin_batch()) {
            if (head0_thr.joinable()) head0_thr.join();
            return false;
        }
        if (!record_v3_mhc(0u, T, C, num_modality, ws_streams_, mhc_m_w, mhc_m_b, ws_branch_in_, 1u | 2u, false) ||
            !record_v3_mhc(2u, T, C, MAGI2_NUM_MODALITIES, ws_branch_in_, pre_n, nullptr, ws_x_norm_, 1u | 2u | 4u, true)) {
            if (head0_thr.joinable()) head0_thr.join();
            return false;
        }

        // Rotate ws_x_norm_ -> ws_rot_x_ ONCE and dispatch split_w + s_gu + m_gu into disjoint scratch slices before s_dn/m_dn!
        const bool xnorm_rot = (s_gu->meta.dtype == MAGI2_DTYPE_W3A8 || s_gu->meta.dtype == MAGI2_DTYPE_W4_INT8);
        if (xnorm_rot && !record_v3_convrot256(ws_x_norm_, ws_rot_x_, T * C, false, true)) {
            if (head0_thr.joinable()) head0_thr.join();
            return false;
        }
        const BufferSpan & x_for_s = xnorm_rot ? ws_rot_x_ : ws_x_norm_;
        const std::size_t s_tmp_bytes = align256(static_cast<std::size_t>(T) * f_shr * 2u);
        const std::size_t m_tmp_bytes = align256(static_cast<std::size_t>(T) * f_mod * 2u);
        const BufferSpan s_tmp_span{
            ws_scratch_a_.buffer,
            ws_scratch_a_.offset + split_bytes,
            s_tmp_bytes,
            ws_scratch_a_.ptr + split_bytes,
        };
        const BufferSpan m_tmp_span{
            ws_scratch_a_.buffer,
            ws_scratch_a_.offset + split_bytes + s_tmp_bytes,
            m_tmp_bytes,
            ws_scratch_a_.ptr + split_bytes + s_tmp_bytes,
        };

        if (!record_v3_linear(*split_w, nullptr, mid, C, T, 1u, x_for_s, split_span, 0u, true, true, true, true, xnorm_rot) ||
            !record_v3_linear(*s_gu, nullptr, 2u * f_shr, C, T, 1u, x_for_s, s_tmp_span, 1u, true, true, true, true, xnorm_rot) ||
            !record_v3_linear(*m_gu, nullptr, 2u * f_mod, C, T, MAGI2_NUM_MODALITIES, x_for_s, m_tmp_span, 1u, true, true, true, true, xnorm_rot) ||
            !record_v3_linear(*s_dn, nullptr, C, f_shr, T, 1u, s_tmp_span, ws_scratch_c_, 0u, true, true, true, true) ||
            !record_v3_linear(*m_dn, nullptr, C, f_mod, T, MAGI2_NUM_MODALITIES, m_tmp_span, ws_scratch_d_, 0u, true, true, true, true) ||
            !record_v3_linear(*rtr_w, nullptr, H * E, d, T, 1u, split_span, ws_moe_interm_, 0u, true, false, false, true, false, H)) {
            if (head0_thr.joinable()) head0_thr.join();
            return false;
        }

        // GPU Router Sigmoid + Biased Top-K Selection (op_mode = 6) + In-place ConvRot-256 of split_span (op_mode = 2)!
        {
            BufferSpan rspans[6] = {ws_moe_interm_, rtr_b->gpu_span, ws_router_eids_, ws_router_probs_, ws_dummy_, ws_mod_};
            PushV3Util rpc{};
            rpc.op_mode        = 6u;
            rpc.rows_or_tokens = T;
            rpc.cols_or_dim    = E;
            rpc.param_a        = H;
            rpc.param_b        = K;
            std::memcpy(&rpc.param_d, &hdr_.moe_route_scale, sizeof(std::uint32_t));
            std::uint32_t rgx = 0u, rgy = 0u;
            split_wg_2d((T * H * 16u + 255u) >> 8u, rgx, rgy);
            if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, rspans, 6u, &rpc, sizeof(rpc), rgx, rgy, 1u, true) ||
                !record_v3_convrot256(split_span, split_span, T * mid, false, false)) {
                if (head0_thr.joinable()) head0_thr.join();
                return false;
            }
        }

        const bool pre_gpu_ok = vk_ctx_.submit_and_wait();
        if (head0_thr.joinable()) head0_thr.join();
        if (!pre_gpu_ok || !head0_io_ok) {
            std::snprintf(last_err_, sizeof(last_err_), "v3_moe_pre_L%u:gpu=%d(%s)_io=%d",
                          layer_idx, pre_gpu_ok ? 1 : 0, vk_ctx_.last_error(), head0_io_ok ? 1 : 0);
            return false;
        }
        if (h0_cache_idx >= 0) {
            gpu_moe_cache_slots_[static_cast<std::size_t>(h0_cache_idx)].populated = true;
        }

        // 4. Bucket precomputed GPU Top-K winners (< 2 ms across 4 threads, zero exp() or partial_sort on CPU!)
        struct V3HeadPlan {
            std::vector<std::uint32_t> active_experts; // relative expert index in ring/cache
            std::vector<std::uint32_t> tiles;          // 4 uint32s per 64-row tile: {active_slot, a0, cnt, 0}
            std::vector<std::uint32_t> tok_ids;
            std::vector<float>         probs;
            std::vector<std::uint32_t> tok_slots;
            std::uint32_t              e_min = UINT32_MAX;
            std::uint32_t              e_max = 0;
        };
        std::vector<V3HeadPlan> plans(H);
        const auto * top_eids  = reinterpret_cast<const std::uint32_t *>(ws_router_eids_.ptr);
        const auto * top_probs = reinterpret_cast<const float *>(ws_router_probs_.ptr);

        struct Asg {
            std::uint32_t tok;
            float         prob;
        };

        auto bucket_range = [&](std::uint32_t h0, std::uint32_t h1) {
            std::vector<std::vector<Asg>> buckets(E);
            std::vector<std::uint32_t> tok_fill(T);
            for (std::uint32_t h = h0; h < h1; ++h) {
                for (auto & b : buckets) b.clear();
                for (std::uint32_t s = 0; s < T; ++s) {
                    const std::size_t base = (static_cast<std::size_t>(s) * H + h) * K;
                    for (std::uint32_t k = 0; k < K; ++k) {
                        const std::uint32_t eid = top_eids[base + k];
                        if (eid < E) {
                            buckets[eid].push_back({s, top_probs[base + k]});
                        }
                    }
                }
                V3HeadPlan & hp = plans[h];
                std::fill(tok_fill.begin(), tok_fill.end(), 0u);
                hp.tok_ids.reserve(static_cast<std::size_t>(T) * K);
                hp.probs.reserve(static_cast<std::size_t>(T) * K);
                hp.tok_slots.assign(static_cast<std::size_t>(T) * K, 0u);
                hp.active_experts.reserve(E);
                hp.tiles.reserve(((static_cast<std::size_t>(T) * K) / 64u + E + 4u) * 4u);

                for (std::uint32_t e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    if (e < hp.e_min) hp.e_min = e;
                    if (e > hp.e_max) hp.e_max = e;
                }
                const bool full_span = (h == 0u || find_moe_cache_slot(layer_idx, h) >= 0);
                const std::uint32_t base_e = full_span ? 0u : hp.e_min;

                for (std::uint32_t e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    const std::uint32_t active_slot = static_cast<std::uint32_t>(hp.active_experts.size());
                    hp.active_experts.push_back(e - base_e);
                    const std::uint32_t exp_a0  = static_cast<std::uint32_t>(hp.tok_ids.size());
                    const std::uint32_t exp_cnt = static_cast<std::uint32_t>(buckets[e].size());
                    for (const auto & asg : buckets[e]) {
                        const std::uint32_t flat_idx = static_cast<std::uint32_t>(hp.tok_ids.size());
                        hp.tok_ids.push_back(asg.tok);
                        hp.probs.push_back(asg.prob);
                        hp.tok_slots[static_cast<std::size_t>(asg.tok) * K + tok_fill[asg.tok]++] = flat_idx;
                    }
                    for (std::uint32_t off = 0u; off < exp_cnt; off += 64u) {
                        hp.tiles.push_back(active_slot);
                        hp.tiles.push_back(exp_a0 + off);
                        hp.tiles.push_back(std::min(64u, exp_cnt - off));
                        hp.tiles.push_back(0u);
                    }
                }
            }
        };

        if (H >= 4u && T >= 64u) {
            std::thread b_thrs[4];
            for (std::uint32_t ti = 0; ti < 4u; ++ti) {
                b_thrs[ti] = std::thread(bucket_range, (H * ti) / 4u, (H * (ti + 1u)) / 4u);
            }
            for (std::uint32_t ti = 0; ti < 4u; ++ti) b_thrs[ti].join();
        } else {
            bucket_range(0u, H);
        }

        auto stream_v3_head = [&](std::uint32_t h_idx) -> bool {
            const V3HeadPlan & hp = plans[h_idx];
            if (hp.e_min > hp.e_max) return true;
            const int cidx = find_moe_cache_slot(layer_idx, h_idx);
            if (cidx >= 0) {
                MoeCacheSlot & cs = gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)];
                if (cs.populated) return true;
                const bool ok = reader.read_expert_span_raw(
                    h_idx * E, E, gpu_moe_cache_banks_[cs.bank_idx].mapped + cs.byte_off, cs.byte_len);
                if (ok) cs.populated = true;
                return ok;
            }
            const std::uint32_t span_cnt = hp.e_max - hp.e_min + 1u;
            UmaBuffer & dst_ring = gpu_moe_ring_[h_idx & 1u];
            return reader.read_expert_span_raw(h_idx * E + hp.e_min, span_cnt, dst_ring.mapped, dst_ring.size);
        };

        // 5. Execute all 16 heads with Unpack-Once INT8 + Pre-Gather + 64x64 FP16-LDS GEMM + overlapped 4-thread O_DIRECT
        for (std::uint32_t h = 0; h < H; ++h) {
            bool next_ok = true;
            std::thread prefetch_thr;
            if (h + 1u < H) {
                prefetch_thr = std::thread([&, next_h = h + 1u]() {
                    next_ok = stream_v3_head(next_h);
                });
            }

            const V3HeadPlan & hp = plans[h];
            const std::uint32_t n_act      = static_cast<std::uint32_t>(hp.active_experts.size());
            const std::uint32_t n_asg_head = static_cast<std::uint32_t>(hp.tok_ids.size());
            const std::uint32_t num_tiles  = static_cast<std::uint32_t>(hp.tiles.size() >> 2u);

            const std::size_t act_bytes   = n_act * sizeof(std::uint32_t);
            const std::size_t tiles_bytes = hp.tiles.size() * sizeof(std::uint32_t);
            if (num_tiles > 0 && n_asg_head > 0 && n_act > 0) {
                std::memcpy(ws_moe_idx_.ptr, hp.active_experts.data(), act_bytes);
                std::memcpy(ws_moe_idx_.ptr + act_bytes, hp.tiles.data(), tiles_bytes);
                std::memcpy(ws_moe_idx_.ptr + act_bytes + tiles_bytes, hp.tok_ids.data(), n_asg_head * sizeof(std::uint32_t));
                std::memcpy(ws_moe_probs_.ptr, hp.probs.data(), n_asg_head * sizeof(float));
            }
            if (!hp.tok_slots.empty()) {
                std::memcpy(ws_moe_slots_.ptr, hp.tok_slots.data(), hp.tok_slots.size() * sizeof(std::uint32_t));
            }

            if (!vk_ctx_.begin_batch()) {
                if (prefetch_thr.joinable()) prefetch_thr.join();
                return false;
            }

            bool need_bar = false;
            if (num_tiles > 0 && n_asg_head > 0 && n_act > 0 && hp.e_min <= hp.e_max) {
                const int cidx = find_moe_cache_slot(layer_idx, h);
                const BufferSpan src_ring = (cidx >= 0)
                    ? make_span(gpu_moe_cache_banks_[gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)].bank_idx],
                                gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)].byte_off,
                                gpu_moe_cache_slots_[static_cast<std::size_t>(cidx)].byte_len)
                    : make_span(gpu_moe_ring_[h & 1u]);

                const BufferSpan act_span{ws_moe_idx_.buffer, ws_moe_idx_.offset, act_bytes, ws_moe_idx_.ptr};
                const BufferSpan tiles_span{
                    ws_moe_idx_.buffer,
                    ws_moe_idx_.offset + act_bytes,
                    tiles_bytes,
                    ws_moe_idx_.ptr + act_bytes,
                };
                const std::uint32_t tok_ids_u32_off = static_cast<std::uint32_t>((act_bytes + tiles_bytes) >> 2u);

                // (a) Pre-Gather split_span -> contiguous sorted_x_span (128-bit BF16 bursts)
                {
                    BufferSpan pspans[6] = {split_span, ws_moe_idx_, sorted_x_span, ws_dummy_, ws_dummy_, ws_mod_};
                    PushV3Util ppc{};
                    ppc.op_mode        = 3u;
                    ppc.rows_or_tokens = n_asg_head;
                    ppc.cols_or_dim    = d;
                    ppc.param_a        = h;
                    ppc.param_b        = H;
                    ppc.param_e        = tok_ids_u32_off;
                    std::uint32_t pgx = 0u, pgy = 0u;
                    split_wg_2d((n_asg_head * (d >> 3u) + 255u) >> 8u, pgx, pgy);
                    if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, pspans, 6u, &ppc, sizeof(ppc), pgx, pgy, 1u, false)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }

                // (b) Unpack-Once Active MoE W_gate_up -> (ws_w_i8_, ws_w_sc_) (parallel with Pre-Gather, no barrier before!)
                {
                    BufferSpan uspans[6] = {src_ring, cb_span, ws_w_i8_, ws_w_sc_, act_span, ws_mod_};
                    PushV3Util upc{};
                    upc.op_mode        = 1u;
                    upc.rows_or_tokens = 2u * f_exp;
                    upc.cols_or_dim    = d;
                    upc.param_a        = 3u;
                    upc.param_b        = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                    upc.param_c        = 0u; // gu_cb offset in floats
                    upc.param_d        = n_act;
                    upc.param_e        = 0u; // gate_up byte offset
                    const std::uint32_t items_gu = (2u * f_exp) * (d >> 3u);
                    if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc),
                                                 (items_gu + 255u) >> 8u, n_act, 1u, false)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }

                // (c) 64x64 Pure GEMM W_gate_up + Fused SwiGLU7 -> ws_moe_interm_ (BF16)
                {
                    BufferSpan gspans[6] = {ws_w_i8_, ws_w_sc_, sorted_x_span, ws_moe_interm_, tiles_span, ws_moe_probs_};
                    PushV3Gemm gpc{};
                    gpc.num_rows            = num_tiles;
                    gpc.in_features         = d;
                    gpc.out_features        = f_exp;
                    gpc.weight_dtype        = 0u;
                    gpc.op_mode             = 2u;
                    gpc.flags               = 1u | 2u; // x_bf16 | y_bf16
                    gpc.moe_rows_per_expert = 2u * f_exp;
                    if (!vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc),
                                                 (f_exp + 63u) >> 6u, num_tiles, 1u, true)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }

                // (d) In-place Wave64 ConvRot-256 on ws_moe_interm_ + Unpack-Once Active MoE W_down -> (ws_w_i8_, ws_w_sc_)
                if (!record_v3_convrot256(ws_moe_interm_, ws_moe_interm_, n_asg_head * f_exp, false, true)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
                {
                    BufferSpan uspans[6] = {src_ring, cb_span, ws_w_i8_, ws_w_sc_, act_span, ws_mod_};
                    PushV3Util upc{};
                    upc.op_mode        = 1u;
                    upc.rows_or_tokens = d;
                    upc.cols_or_dim    = f_exp;
                    upc.param_a        = 3u;
                    upc.param_b        = static_cast<std::uint32_t>(mhdr.expert_stride_bytes);
                    upc.param_c        = 8u; // dn_cb offset in floats
                    upc.param_d        = n_act;
                    upc.param_e        = static_cast<std::uint32_t>(mhdr.gate_up_bytes);
                    const std::uint32_t items_dn = d * (f_exp >> 3u);
                    if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, uspans, 6u, &upc, sizeof(upc),
                                                 (items_dn + 255u) >> 8u, n_act, 1u, false)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }

                // (e) 64x64 Pure GEMM W_down -> slot_out_span (FP32 prob-scaled)
                {
                    BufferSpan gspans[6] = {ws_w_i8_, ws_w_sc_, ws_moe_interm_, slot_out_span, tiles_span, ws_moe_probs_};
                    PushV3Gemm gpc{};
                    gpc.num_rows            = num_tiles;
                    gpc.in_features         = f_exp;
                    gpc.out_features        = d;
                    gpc.weight_dtype        = 0u;
                    gpc.op_mode             = 3u;
                    gpc.flags               = 1u; // x_bf16, y_f32
                    gpc.moe_rows_per_expert = d;
                    if (!vk_ctx_.record_dispatch(kPipeV3Gemm, gspans, 6u, &gpc, sizeof(gpc),
                                                 (d + 127u) >> 7u, num_tiles, 1u, true)) {
                        if (prefetch_thr.joinable()) prefetch_thr.join();
                        return false;
                    }
                }
                need_bar = true;
            }

            // (f) Deterministic Top-K Gather-Sum -> heads_out (ws_scratch_b_ BF16)
            {
                BufferSpan gspans[6] = {slot_out_span, ws_moe_slots_, ws_scratch_b_, ws_dummy_, ws_dummy_, ws_mod_};
                PushV3Util gpc{};
                gpc.op_mode        = 4u;
                gpc.rows_or_tokens = T;
                gpc.cols_or_dim    = d;
                gpc.param_a        = h;
                gpc.param_b        = H;
                gpc.param_e        = (num_tiles > 0 && n_asg_head > 0 && n_act > 0) ? K : 0u;
                std::uint32_t ggx = 0u, ggy = 0u;
                split_wg_2d((T * (d >> 1u) + 255u) >> 8u, ggx, ggy);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, gspans, 6u, &gpc, sizeof(gpc), ggx, ggy, 1u, need_bar)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
            }

            // (g) Fuse merge_linear + 3-Way BF16 Combine [+ TP=2 Ring All-Reduce] + mHC.post onto final head's submit
            if (h + 1u == H) {
                if (!record_v3_linear(*merge_w, nullptr, C, mid, T, 1u, ws_scratch_b_, ws_branch_out_, 0u, true, true, true, true)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
                BufferSpan cspans[6] = {ws_branch_out_, ws_scratch_c_, ws_branch_in_, ws_dummy_, ws_scratch_d_, ws_mod_};
                PushV3Util cpc{};
                cpc.op_mode        = 5u;
                cpc.rows_or_tokens = (T * C) >> 1u;
                std::uint32_t cgx = 0u, cgy = 0u;
                split_wg_2d((cpc.rows_or_tokens + 255u) >> 8u, cgx, cgy);
                if (!vk_ctx_.record_dispatch(kPipeV3UnpackRot, cspans, 6u, &cpc, sizeof(cpc), cgx, cgy, 1u, true)) {
                    if (prefetch_thr.joinable()) prefetch_thr.join();
                    return false;
                }
                if (prefetch_thr.joinable()) prefetch_thr.join();
                if (!record_v3_tp2_allreduce_and_mhc_post(ws_branch_in_, T, C, num_modality)) {
                    return false;
                }
            }

            const bool gpu_ok = vk_ctx_.submit_and_wait();
            if (prefetch_thr.joinable()) prefetch_thr.join();
            if (!gpu_ok || !next_ok) {
                std::snprintf(last_err_, sizeof(last_err_), "v3_moe_H%u_L%u:gpu=%d(%s)_io=%d",
                              h, layer_idx, gpu_ok ? 1 : 0, vk_ctx_.last_error(), next_ok ? 1 : 0);
                return false;
            }
        }
        return true;
    }

    bool run_owned_layers_gpu_ptr(
        const ForwardContext & ctx,
        float *                hidden_sorted_ptr
    ) noexcept {
        const std::uint32_t T = ctx.total;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        if (!ensure_gpu_workspace(T)) {
            std::snprintf(last_err_, sizeof(last_err_), "ensure_gpu_workspace(T=%u)_failed", T);
            return false;
        }
        const bool v3 = use_v3_gpu();

        std::memcpy(ws_perm_.ptr,     ctx.perm.data(),       T * sizeof(std::int32_t));
        std::memcpy(ws_inv_perm_.ptr, ctx.inv_perm.data(),   T * sizeof(std::int32_t));
        std::memcpy(ws_mod_.ptr,      ctx.mod_sorted.data(), T * sizeof(std::int32_t));
        std::memcpy(ws_rope_.ptr,     ctx.rope_seq.data(),   static_cast<std::size_t>(T) * hdr_.head_dim * sizeof(float));
        const bool in_place_uma = (reinterpret_cast<std::uint8_t *>(hidden_sorted_ptr) == ws_streams_.ptr);
        if (!in_place_uma) {
            std::memcpy(ws_streams_.ptr, hidden_sorted_ptr, static_cast<std::size_t>(T) * W * sizeof(float));
        }

        const bool v4_ov = v3 && can_v4_overlap_tp2(T);
        const std::uint32_t v4_T_A = ((T / 2u) + 63u) & ~63u;
        bool v4_attn_precomputed = false;

        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            if (active_layer_ctr_) active_layer_ctr_->store(l, std::memory_order_relaxed);
            const std::string pfx = "block.layers." + std::to_string(l) + ".";
            const TensorView * mhc_a_w = find_tensor(pfx + "mhc_attn.proj.weight");
            if (!mhc_a_w) return false;
            const std::uint32_t num_modality = (mhc_a_w->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
            const bool is_moe = (find_tensor(pfx + "mlp.split_linear.weight") != nullptr);

            if (v4_ov) {
                const bool has_next = (l + 1u <= hdr_.layer_end_inclusive);
                std::uint32_t next_num_modality = 1u;
                if (has_next) {
                    const TensorView * next_mhc_a = find_tensor("block.layers." + std::to_string(l + 1u) + ".mhc_attn.proj.weight");
                    if (!next_mhc_a) return false;
                    next_num_modality = (next_mhc_a->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
                }
                if (!run_v4_overlapped_layer(l, num_modality, is_moe, has_next, next_num_modality, v4_T_A, ctx, v4_attn_precomputed)) {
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

        if (!in_place_uma) {
            std::memcpy(hidden_sorted_ptr, ws_streams_.ptr, static_cast<std::size_t>(T) * W * sizeof(float));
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
    AlignedBuffer                      moe_ring_[2];
    Magi2VulkanContext                 vk_ctx_;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
    struct MoeCacheSlot {
        std::uint32_t layer_idx = UINT32_MAX;
        std::uint32_t head_idx  = UINT32_MAX;
        std::uint32_t bank_idx  = 0u;
        std::size_t   byte_off  = 0u;
        std::size_t   byte_len  = 0u;
        bool          populated = false;
    };
    std::vector<UmaBuffer>             gpu_banks_;
    UmaBuffer                          gpu_moe_ring_[2];
    UmaBuffer                          gpu_moe_luts_;
    std::vector<UmaBuffer>             gpu_moe_cache_banks_;
    std::vector<MoeCacheSlot>          gpu_moe_cache_slots_;
    UmaBuffer                          ws_streams_buf_;
    UmaBuffer                          ws_branch_buf_;
    UmaBuffer                          ws_scratch_a_buf_;
    UmaBuffer                          ws_scratch_bcd_buf_;
    UmaBuffer                          ws_moe_buf_;
    UmaBuffer                          ws_v3_buf_;
    UmaBuffer                          ws_tp_wire_buf_;
    std::uint32_t                      ws_cap_tokens_ = 0;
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
    BufferSpan                         ws_moe_interm_{};
    BufferSpan                         ws_moe_idx_{};
    BufferSpan                         ws_moe_slots_{};
    BufferSpan                         ws_moe_probs_{};
    BufferSpan                         ws_w_i8_{};
    BufferSpan                         ws_w_sc_{};
    BufferSpan                         ws_rot_x_{};
    BufferSpan                         ws_router_eids_{};
    BufferSpan                         ws_router_probs_{};
    BufferSpan                         ws_wire_tx_{};
    BufferSpan                         ws_wire_rx_{};
    BufferSpan                         ws_k_cent_{};
    BufferSpan                         ws_spark_tbl_{};
#endif
    TpCommChannel                      tp_comm_{};
    std::atomic<std::uint32_t> *       active_layer_ctr_ = nullptr;
    MemoryBudgetReport                 budget_{};
    char                               last_err_[192] = {};
    bool                               loaded_ = false;
};

} // namespace magi2
