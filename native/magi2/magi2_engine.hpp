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
    std::vector<std::int32_t>  perm;       // [total] seq_idx = perm[sorted_idx]
    std::vector<std::int32_t>  inv_perm;   // [total] sorted_idx = inv_perm[seq_idx]
    std::vector<std::int32_t>  mod_sorted; // [total] modality in sorted order
    std::vector<float>         rope_seq;   // [total * head_dim] ([sin | cos]) in seq order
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
    float *       out_rope
) {
    const std::uint32_t num_bands = head_dim / 8u;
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
            // Slots 1..owned_count: per-layer [gu_lut | dn_lut] QTIP codebooks
            for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
                if (l < moe_readers_.size() && moe_readers_[l].is_open() && moe_readers_[l].qtip_luts()) {
                    const std::size_t slot_off = static_cast<std::size_t>(1u + (l - hdr_.layer_start)) * MAGI2_QTIP_LUTS_BYTES;
                    std::memcpy(gpu_moe_luts_.mapped + slot_off, moe_readers_[l].qtip_luts(), MAGI2_QTIP_LUTS_BYTES);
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

    float * acquire_streams_ptr(std::uint32_t total, std::vector<float> & cpu_fallback) noexcept {
        if (!loaded_ || total == 0u) return nullptr;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (can_use_gpu_layers() && ensure_gpu_workspace(total) && ws_streams_.ptr != nullptr) {
            return reinterpret_cast<float *>(ws_streams_.ptr);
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
        compute_fourier_rope(
            coords_seq, total, coord_cols, hdr_.head_dim, true, out_ctx.rope_seq.data());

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

        // GPU-accelerate BF16/IQ4_XS text_embedder ([24576, 5120]) using ws_moe_interm_ as output so ws_streams_ is safe
        std::vector<float> precomputed_text;
#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
        if (vk_ctx_.is_ready() && n_text > 0 && ensure_gpu_workspace(std::max(total, n_text))) {
            const std::size_t tx_bytes = static_cast<std::size_t>(n_text) * hdr_.text_in_channels * sizeof(float);
            const std::size_t ty_bytes = static_cast<std::size_t>(n_text) * W * sizeof(float);
            if (tx_bytes <= ws_scratch_a_.range && ty_bytes <= ws_moe_interm_.range &&
                can_gpu_linear_dtype(tw->meta.dtype, hdr_.text_in_channels)) {
                std::memcpy(ws_scratch_a_.ptr, text_rows, tx_bytes);
                if (vk_ctx_.begin_batch() &&
                    record_gpu_linear(*tw, tb, W, hdr_.text_in_channels, n_text, 1u,
                                      ws_scratch_a_, ws_moe_interm_, 0u, false, false) &&
                    vk_ctx_.submit_and_wait()) {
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

    // Tail exit (pointer version, 4-thread parallelized)
    bool run_unsort_and_post_adapter_ptr(
        const ForwardContext & ctx,
        const float *          hidden_sorted_ptr,
        const std::int32_t *   mod_seq_opt,
        std::vector<float> &   out_velocity
    ) const noexcept {
        const TensorView * fv = find_tensor("post_adapter.final_linear_video.weight");
        const TensorView * fa = find_tensor("post_adapter.final_linear_audio.weight");
        if (!fv || !fa || !hidden_sorted_ptr) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        const std::uint32_t out_dim = std::max(hdr_.video_in_channels, hdr_.audio_in_channels);
        out_velocity.assign(static_cast<std::size_t>(T) * out_dim, 0.0f);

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
                    linear_one_row(*fv, hdr_.video_in_channels, W, normed.data(), dst, nullptr, scratch_w);
                } else {
                    linear_one_row(*fa, hdr_.audio_in_channels, W, normed.data(), dst, nullptr, scratch_w);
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
    ) const noexcept {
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
            vk_ctx_.free_uma_buffer(gpu_moe_luts_);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[0]);
            vk_ctx_.free_uma_buffer(gpu_moe_ring_[1]);
            for (auto & b : gpu_banks_) {
                vk_ctx_.free_uma_buffer(b);
            }
        }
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
            case MAGI2_DTYPE_F32:    return true;
            case MAGI2_DTYPE_BF16:   return true;
            case MAGI2_DTYPE_Q8_0:   return true;
            case MAGI2_DTYPE_IQ4_XS: return (cols % 256u) == 0u;
            default:                 return false;
        }
    }

    bool can_use_gpu_layers() const noexcept {
        if (!vk_ctx_.is_ready()) return false;
        if (hdr_.head_dim != 128u || hdr_.num_streams != 4u) return false;
        if (hdr_.num_heads_kv == 0u || (hdr_.num_heads_q % hdr_.num_heads_kv) != 0u ||
            (hdr_.num_heads_q / hdr_.num_heads_kv) > 8u) {
            return false;
        }
        const std::uint32_t d_head = hdr_.split_merge_size / (hdr_.moe_num_heads > 0 ? hdr_.moe_num_heads : 1u);
        for (const auto & r : moe_readers_) {
            if (r.is_open()) {
                const auto dt = r.header().dtype;
                if (dt != MAGI2_DTYPE_IQ2_XS && dt != MAGI2_DTYPE_QTIP_2BIT) return false;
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
        if (T_req <= ws_cap_tokens_ && ws_streams_buf_.mapped && ws_branch_buf_.mapped &&
            ws_scratch_a_buf_.mapped && ws_scratch_bcd_buf_.mapped && ws_moe_buf_.mapped) {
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
        const std::size_t d_head = mid / (hdr_.moe_num_heads > 0 ? hdr_.moe_num_heads : 1u);
        const std::size_t K = hdr_.moe_top_k > 0 ? hdr_.moe_top_k : 8u;
        const std::size_t E = hdr_.moe_experts_per_head > 0 ? hdr_.moe_experts_per_head : 16u;
        const std::size_t f_exp = hdr_.moe_expert_interm > 0 ? hdr_.moe_expert_interm : 256u;
        const std::size_t f_shr = hdr_.shared_expert_interm;
        const std::size_t f_mod = hdr_.modality_expert_interm;
        const std::size_t tot_exp = static_cast<std::size_t>(hdr_.moe_num_heads) * hdr_.moe_experts_per_head;

        // 5 UMA Direct-RAM banks (each strictly <= 1.987 GiB up to T = 21,703 tokens; ~1.40 GiB max at 5.0s 640x352)
        const std::size_t sz_streams = align256(T * W * 4u);

        std::size_t off_br = 0;
        const std::size_t o_br_in    = off_br; off_br += align256(T * C * 4u);
        const std::size_t o_br_out   = off_br; off_br += align256(T * C * 4u);
        const std::size_t o_xnorm    = off_br; off_br += align256(T * C * 4u);
        const std::size_t o_hpost    = off_br; off_br += align256(T * 4u * 4u);
        const std::size_t o_hres     = off_br; off_br += align256(T * 16u * 4u);
        const std::size_t o_perm     = off_br; off_br += align256(T * 4u);
        const std::size_t o_invperm  = off_br; off_br += align256(T * 4u);
        const std::size_t o_mod      = off_br; off_br += align256(T * 4u);
        const std::size_t o_rope     = off_br; off_br += align256(T * hdr_.head_dim * 4u);
        const std::size_t o_dummy    = off_br; off_br += align256(4096u);

        const std::size_t cap_a = std::max({
            align256(T * QKVsz * 4u),
            align256(T * F * 4u),
            align256(T * mid * 4u) + align256(T * K * d_head * 4u),
            align256(T * f_shr * 4u),
            align256(T * f_mod * 4u),
            align256(T * static_cast<std::size_t>(hdr_.text_in_channels) * 4u),
        });
        const std::size_t cap_b = align256(T * std::max(Qsz, mid) * 4u);
        const std::size_t cap_c = align256(T * C * 4u);
        const std::size_t cap_d = std::max(
            2u * align256(T * KVsz * 4u) + align256(T * static_cast<std::size_t>(hdr_.num_heads_q) * 4u),
            align256(T * C * 4u));

        const std::size_t cap_interm = align256(std::max({
            T * K * f_exp,
            T * std::max<std::size_t>(tot_exp, 64u),
            T * Qsz,
            std::min<std::size_t>(T, 512u) * W,
        }) * 4u);
        const std::size_t max_tiles = (T * K) / 32u + E + 16u;
        const std::size_t cap_idx   = align256((max_tiles * 4u + T * K) * 4u);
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
        if (!vk_ctx_.alloc_uma_buffer(sz_streams, ws_streams_buf_) ||
            !vk_ctx_.alloc_uma_buffer(off_br, ws_branch_buf_) ||
            !vk_ctx_.alloc_uma_buffer(cap_a, ws_scratch_a_buf_) ||
            !vk_ctx_.alloc_uma_buffer(off_bcd, ws_scratch_bcd_buf_) ||
            !vk_ctx_.alloc_uma_buffer(off_moe, ws_moe_buf_)) {
            return false;
        }

        ws_streams_    = make_span(ws_streams_buf_, 0u,      T * W * 4u);
        ws_branch_in_  = make_span(ws_branch_buf_, o_br_in,  T * C * 4u);
        ws_branch_out_ = make_span(ws_branch_buf_, o_br_out, T * C * 4u);
        ws_x_norm_     = make_span(ws_branch_buf_, o_xnorm,  T * C * 4u);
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

        std::memcpy(ws_perm_.ptr,     ctx.perm.data(),       T * sizeof(std::int32_t));
        std::memcpy(ws_inv_perm_.ptr, ctx.inv_perm.data(),   T * sizeof(std::int32_t));
        std::memcpy(ws_mod_.ptr,      ctx.mod_sorted.data(), T * sizeof(std::int32_t));
        std::memcpy(ws_rope_.ptr,     ctx.rope_seq.data(),   static_cast<std::size_t>(T) * hdr_.head_dim * sizeof(float));
        const bool in_place_uma = (reinterpret_cast<std::uint8_t *>(hidden_sorted_ptr) == ws_streams_.ptr);
        if (!in_place_uma) {
            std::memcpy(ws_streams_.ptr, hidden_sorted_ptr, static_cast<std::size_t>(T) * W * sizeof(float));
        }

        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            const std::string pfx = "block.layers." + std::to_string(l) + ".";
            const TensorView * mhc_a_w = find_tensor(pfx + "mhc_attn.proj.weight");
            if (!mhc_a_w) return false;
            const std::uint32_t num_modality = (mhc_a_w->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
            const bool is_moe = (find_tensor(pfx + "mlp.split_linear.weight") != nullptr);

            if (is_moe) {
                if (!run_gpu_moe_layer(l, num_modality, ctx)) return false;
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
            double acc = bias ? static_cast<double>(bias[o]) : 0.0;
            for (std::uint32_t j = 0; j < in_features; ++j) {
                acc += static_cast<double>(x[j]) * static_cast<double>(w_row[j]);
            }
            y[o] = static_cast<float>(acc);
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
        const std::uint32_t half_d = D / 2u;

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
                for (std::uint32_t d = 0; d < half_d; ++d) {
                    const float x1 = qh[d] * inv_rms * qnw[m * D + d];
                    const float x2 = qh[half_d + d] * inv_rms * qnw[m * D + half_d + d];
                    const float sn = rp[d];
                    const float cs = rp[half_d + d];
                    dst[d]          = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x1 * cs - x2 * sn));
                    dst[half_d + d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x2 * cs + x1 * sn));
                }
            }
            for (std::uint32_t h = 0; h < Hkv; ++h) {
                const float * kh = qkv_r + Qsz + h * D;
                double sq = 0.0;
                for (std::uint32_t d = 0; d < D; ++d) sq += static_cast<double>(kh[d]) * kh[d];
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / D) + 1e-6f);
                float * kdst = k_seq.data() + (static_cast<std::size_t>(seq_r) * Hkv + h) * D;
                for (std::uint32_t d = 0; d < half_d; ++d) {
                    const float x1 = kh[d] * inv_rms * knw[m * D + d];
                    const float x2 = kh[half_d + d] * inv_rms * knw[m * D + half_d + d];
                    const float sn = rp[d];
                    const float cs = rp[half_d + d];
                    kdst[d]          = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x1 * cs - x2 * sn));
                    kdst[half_d + d] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(x2 * cs + x1 * sn));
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
        const float * qtip_gu_lut = is_qtip ? reader.qtip_luts() : nullptr;
        const float * qtip_dn_lut = is_qtip ? (reader.qtip_luts() + MAGI2_QTIP_LUT_FLOATS) : nullptr;
        const std::size_t gu_rb = is_qtip ? 0u : row_byte_stride(exp_dtype, d);
        const std::size_t dn_rb = is_qtip ? 0u : row_byte_stride(exp_dtype, f_exp);

        struct Assignment {
            std::uint32_t tok;
            float         prob;
        };
        std::vector<std::vector<Assignment>> buckets(E);
        std::vector<std::pair<float, std::uint32_t>> cand(E);
        std::vector<float> raw_scores(E);
        std::vector<float> w_row_d(d);
        std::vector<float> w_row_f(f_exp);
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
                    if (is_qtip) {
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

                    if (is_qtip) {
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

    bool run_single_layer_cpu(
        std::uint32_t          layer_idx,
        const ForwardContext & ctx,
        std::vector<float> &   streams
    ) noexcept {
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
        mhc_post(ctx.total, branch_out, h_post, h_res, streams);

        mhc_pre(*mhc_m_w, *mhc_m_b, num_modality, ctx, streams.data(), h_post, h_res, branch_in);
        if (is_moe) {
            if (!run_moe_mlp_cpu(layer_idx, ctx, branch_in, branch_out)) return false;
        } else {
            if (!run_dense_mlp_cpu(layer_idx, num_modality, ctx, branch_in, branch_out)) return false;
        }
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
    std::vector<UmaBuffer>             gpu_banks_;
    UmaBuffer                          gpu_moe_ring_[2];
    UmaBuffer                          gpu_moe_luts_;
    UmaBuffer                          ws_streams_buf_;
    UmaBuffer                          ws_branch_buf_;
    UmaBuffer                          ws_scratch_a_buf_;
    UmaBuffer                          ws_scratch_bcd_buf_;
    UmaBuffer                          ws_moe_buf_;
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
#endif
    MemoryBudgetReport                 budget_{};
    char                               last_err_[192] = {};
    bool                               loaded_ = false;
};

} // namespace magi2
