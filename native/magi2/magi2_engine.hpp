// SPDX-License-Identifier: MIT
// Native C++20 MAGI-2 Inference Engine (4-Stream mHC, Sinkhorn-20, 4-Axis FourierRoPE,
// GQA Sink-Attention, Clamped SwiGLU7, 16-Head x 256-Expert O_DIRECT MoE, Shifted Euler).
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
#include <vector>

namespace magi2 {

struct TensorView {
    Magi2TensorEntry     meta{};
    const std::uint8_t * data = nullptr;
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
    // Stable sort by modality (VIDEO=0, AUDIO=1, TEXT=2) matching torch.argsort(modality, stable=True)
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

// 4-axis (10-col) or 3-axis (9-col) FourierRoPE matching FourierRope.forward in transformer.py
inline void compute_fourier_rope(
    const float * coords,
    std::uint32_t total,
    std::uint32_t coord_cols, // 10 for multimodal 4-axis, 9 for 3-axis
    std::uint32_t head_dim,   // 128 -> num_bands = 16 -> 4 axes * 16 * 2 = 128
    bool          multimodal,
    float *       out_rope    // [total, head_dim]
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

// 1D sinusoidal time embedding matching sequence.py::sinusoidal_embedding_1d
inline void compute_sinusoidal_time_1d(
    const float * raw_t,
    std::uint32_t total,
    std::uint32_t valid,
    std::uint32_t dim, // 64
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
    ~Magi2Engine() = default;

    Magi2Engine(const Magi2Engine &) = delete;
    Magi2Engine & operator=(const Magi2Engine &) = delete;

    bool load_runtime(const std::string & dir_path, bool try_vulkan = true) noexcept {
        runtime_dir_ = dir_path;
        if (try_vulkan) {
            vk_ctx_.init();
        }
        // Locate trunk file (head, tail, or standalone)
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

        // Open per-layer 4096-aligned O_DIRECT MoE bundles for layers owned by this node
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

        // Pre-allocate double-buffered 4096-aligned O_DIRECT MoE expert slots
        std::size_t max_stride = 1048576;
        for (const auto & r : moe_readers_) {
            if (r.is_open() && r.header().expert_stride_bytes > max_stride) {
                max_stride = static_cast<std::size_t>(r.header().expert_stride_bytes);
            }
        }
        if (!moe_ring_[0].allocate(max_stride, MAGI2_O_DIRECT_ALIGN) ||
            !moe_ring_[1].allocate(max_stride, MAGI2_O_DIRECT_ALIGN)) {
            return false;
        }

        budget_ = evaluate_ps5_memory_budget(
            bank_used_.data(),
            static_cast<std::uint32_t>(banks_.size()),
            moe_ring_[0].size() + moe_ring_[1].size(),
            256ull << 20);
        loaded_ = budget_.within_ps5_limits;
        return loaded_;
    }

    bool                     is_loaded() const noexcept { return loaded_; }
    const Magi2TrunkHeader & header() const noexcept { return hdr_; }
    const MemoryBudgetReport & budget() const noexcept { return budget_; }
    const VulkanDeviceInfo & vulkan_info() const noexcept { return vk_ctx_.info(); }

    // Head entry: PreAdapter + time_features overwrite + sort into ctx.perm order
    bool run_pre_adapter_and_sort(
        const float *          x_seq,       // [L, 64]
        const float *          text_rows,   // [n_text, text_in_channels]
        const float *          coords_seq,  // [L, coord_cols]
        std::uint32_t          coord_cols,
        const std::int32_t *   mod_seq,     // [L]
        const float *          time_seq,    // [L, 64]
        std::uint32_t          time_dim,    // 64
        std::uint32_t          total,
        std::uint32_t          valid,
        ForwardContext &       out_ctx,
        std::vector<float> &   out_hidden_sorted // [total, 4 * hidden_size]
    ) const noexcept {
        if (!loaded_) return false;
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

        std::vector<float> hidden_seq(static_cast<std::size_t>(total) * W, 0.0f);
        std::uint32_t text_cursor = 0;
        std::vector<float> row_w(hdr_.text_in_channels > 256 ? hdr_.text_in_channels : 256);

        for (std::uint32_t r = 0; r < total; ++r) {
            const std::int32_t m = mod_seq[r];
            float * dst = hidden_seq.data() + static_cast<std::size_t>(r) * W;
            if (m == MAGI2_MOD_TEXT) {
                const float * tx = text_rows + static_cast<std::size_t>(text_cursor) * hdr_.text_in_channels;
                ++text_cursor;
                linear_one_row(*tw, static_cast<std::uint32_t>(W), hdr_.text_in_channels, tx, dst,
                               reinterpret_cast<const float *>(tb->data), row_w);
            } else if (m == MAGI2_MOD_AUDIO) {
                const float * ax = x_seq + static_cast<std::size_t>(r) * 64u;
                linear_one_row(*aw, static_cast<std::uint32_t>(W), hdr_.audio_in_channels, ax, dst,
                               reinterpret_cast<const float *>(ab->data), row_w);
            } else if (m == MAGI2_MOD_VIDEO) {
                const float * vx = x_seq + static_cast<std::size_t>(r) * 64u;
                linear_one_row(*vw, static_cast<std::uint32_t>(W), hdr_.video_in_channels, vx, dst,
                               reinterpret_cast<const float *>(vb->data), row_w);
            }
            // Match upstream BF16 storage quantization + time_features[:, :time_dim] overwrite
            for (std::uint32_t c = 0; c < time_dim && c < W; ++c) {
                dst[c] = time_seq[static_cast<std::size_t>(r) * time_dim + c];
            }
            for (std::uint32_t c = 0; c < W; ++c) {
                dst[c] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(dst[c]));
            }
        }

        out_hidden_sorted.resize(static_cast<std::size_t>(total) * W);
        for (std::uint32_t sr = 0; sr < total; ++sr) {
            const std::uint32_t seq_r = static_cast<std::uint32_t>(out_ctx.perm[sr]);
            std::memcpy(
                out_hidden_sorted.data() + static_cast<std::size_t>(sr) * W,
                hidden_seq.data() + static_cast<std::size_t>(seq_r) * W,
                W * sizeof(float));
        }
        return true;
    }

    // Run owned layer slice [hdr_.layer_start .. hdr_.layer_end_inclusive] in-place on modality-sorted 4-stream residual
    bool run_owned_layers(
        const ForwardContext & ctx,
        std::vector<float> &   hidden_sorted
    ) noexcept {
        if (!loaded_) return false;
        for (std::uint32_t l = hdr_.layer_start; l <= hdr_.layer_end_inclusive; ++l) {
            if (!run_single_layer(l, ctx, hidden_sorted)) {
                return false;
            }
        }
        return true;
    }

    // Tail exit: unsort via ctx.inv_perm + PostAdapter -> [L, out_dim] FP32 velocity
    bool run_unsort_and_post_adapter(
        const ForwardContext &     ctx,
        const std::vector<float> & hidden_sorted,
        const std::int32_t *       mod_seq_opt, // optional; derived from mod_sorted[inv_perm] if null
        std::vector<float> &       out_velocity // [total, max(video_c, audio_c)]
    ) const noexcept {
        const TensorView * fv = find_tensor("post_adapter.final_linear_video.weight");
        const TensorView * fa = find_tensor("post_adapter.final_linear_audio.weight");
        if (!fv || !fa) return false;

        const std::uint32_t T = ctx.total;
        const std::uint32_t W = hdr_.num_streams * hdr_.hidden_size;
        const std::uint32_t out_dim = std::max(hdr_.video_in_channels, hdr_.audio_in_channels);
        out_velocity.assign(static_cast<std::size_t>(T) * out_dim, 0.0f);

        std::vector<float> normed(W);
        std::vector<float> scratch_w(W);
        for (std::uint32_t seq_r = 0; seq_r < T; ++seq_r) {
            const std::uint32_t sr = static_cast<std::uint32_t>(ctx.inv_perm[seq_r]);
            const std::int32_t m = mod_seq_opt ? mod_seq_opt[seq_r] : ctx.mod_sorted[sr];
            if (m != MAGI2_MOD_VIDEO && m != MAGI2_MOD_AUDIO) continue;

            const float * src = hidden_sorted.data() + static_cast<std::size_t>(sr) * W;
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
        return true;
    }

private:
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

        // Compute exact Direct-RAM bank footprints (each guaranteed <= 1.987 GiB)
        bank_used_.assign(hdr_.num_banks, 0);
        for (const auto & e : entries) {
            if (e.bank_index >= hdr_.num_banks) {
                ::close(fd);
                return false;
            }
            const std::uint64_t aligned = (bank_used_[e.bank_index] + 63ull) & ~63ull;
            bank_used_[e.bank_index] = aligned + e.byte_length;
            if (bank_used_[e.bank_index] > MAGI2_MAX_BANK_BYTES) {
                ::close(fd);
                return false;
            }
        }

        banks_.clear();
        banks_.resize(hdr_.num_banks);
        for (std::uint32_t b = 0; b < hdr_.num_banks; ++b) {
            if (!banks_[b].allocate(static_cast<std::size_t>(bank_used_[b]), MAGI2_O_DIRECT_ALIGN)) {
                ::close(fd);
                return false;
            }
        }

        tensors_.clear();
        tensors_.reserve(entries.size());
        std::vector<std::uint64_t> cursors(hdr_.num_banks, 0);
        for (const auto & e : entries) {
            const std::uint64_t off_in_bank = (cursors[e.bank_index] + 63ull) & ~63ull;
            std::uint8_t * dst = banks_[e.bank_index].data() + off_in_bank;
            if (!pread_exact(fd, dst, static_cast<std::size_t>(e.byte_length), e.file_offset)) {
                ::close(fd);
                return false;
            }
            cursors[e.bank_index] = off_in_bank + e.byte_length;
            TensorView tv;
            tv.meta = e;
            tv.data = dst;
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

    // GroupedLinear over modality-sorted rows: weight [num_modality * out_features, in_features]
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
        const float * gate_up, // [rows, 2 * interm]
        std::uint32_t rows,
        std::uint32_t interm,
        bool          bf16_round_out,
        float *       out      // [rows, interm]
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
        const float *          streams, // [T, 4 * C]
        std::vector<float> &   h_post,  // [T, 4]
        std::vector<float> &   h_res,   // [T, 16]
        std::vector<float> &   branch_x // [T, C]
    ) const noexcept {
        const std::uint32_t T = ctx.total;
        const std::uint32_t N = hdr_.num_streams; // 4
        const std::uint32_t C = hdr_.hidden_size;
        const std::uint32_t W = N * C;
        const std::uint32_t P = 2u * N + N * N; // 24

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

    bool run_attention(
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

        // QK-Norm in modality order -> unsort via inv_perm (i.e. sorted row sr goes to seq_r = perm[sr]) -> RoPE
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

        // Online GQA FlashAttention with Attention Sinks + Sigmoid Gate + Resort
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

    bool run_dense_mlp(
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

    bool run_moe_mlp(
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

        // MoELayer.pre_norm always uses NUM_MODALITY = 3
        std::vector<float> x_norm(static_cast<std::size_t>(T) * C);
        rms_norm_modality(x_in.data(), pre_n, T, C, MAGI2_NUM_MODALITIES, ctx.mod_sorted.data(), 1e-6f, true, x_norm.data());

        // 1. Shared expert (num_modality = 1)
        std::vector<float> s_gu_buf(static_cast<std::size_t>(T) * 2u * f_shr);
        grouped_linear(*s_gu, 2u * f_shr, C, 1u, ctx, x_norm.data(), s_gu_buf.data(), true);
        std::vector<float> s_act(static_cast<std::size_t>(T) * f_shr);
        swiglu7_chunked(s_gu_buf.data(), T, f_shr, true, s_act.data());
        std::vector<float> shared_out(static_cast<std::size_t>(T) * C);
        grouped_linear(*s_dn, C, f_shr, 1u, ctx, s_act.data(), shared_out.data(), true);

        // 2. Modality-specific expert (num_modality = 3)
        std::vector<float> m_gu_buf(static_cast<std::size_t>(T) * 2u * f_mod);
        grouped_linear(*m_gu, 2u * f_mod, C, MAGI2_NUM_MODALITIES, ctx, x_norm.data(), m_gu_buf.data(), true);
        std::vector<float> m_act(static_cast<std::size_t>(T) * f_mod);
        swiglu7_chunked(m_gu_buf.data(), T, f_mod, true, m_act.data());
        std::vector<float> mod_out(static_cast<std::size_t>(T) * C);
        grouped_linear(*m_dn, C, f_mod, MAGI2_NUM_MODALITIES, ctx, m_act.data(), mod_out.data(), true);

        // 3. Split -> Multi-Head Sigmoid Router -> O_DIRECT Expert Streaming -> Merge
        std::vector<float> split_x(static_cast<std::size_t>(T) * mid);
        grouped_linear(*split_w, mid, C, 1u, ctx, x_norm.data(), split_x.data(), true);

        std::vector<float> heads_out(static_cast<std::size_t>(T) * mid, 0.0f);
        const auto * router_w = reinterpret_cast<const float *>(rtr_w->data);
        const auto * router_b = reinterpret_cast<const float *>(rtr_b->data);
        const DirectMoeBundleReader & reader = moe_readers_[layer_idx];
        const Magi2MoeBundleHeader & mhdr = reader.header();
        const int exp_dtype = static_cast<int>(mhdr.dtype);
        const std::size_t gu_rb = row_byte_stride(exp_dtype, d);
        const std::size_t dn_rb = row_byte_stride(exp_dtype, f_exp);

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

            // Stream only active experts via 4096-aligned O_DIRECT pread into double-buffered ring slot
            for (std::uint32_t e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                AlignedBuffer & slot = moe_ring_[ring_idx & 1u];
                ++ring_idx;
                if (!reader.read_expert_span(h * E + e, 1u, slot)) {
                    return false;
                }
                const std::uint8_t * gu_base = slot.data();
                const std::uint8_t * dn_base = slot.data() + mhdr.gate_up_bytes;

                // Dequantize expert once for all tokens routed to (h, e)
                for (const Assignment & asg : buckets[e]) {
                    const float * xh = split_x.data() + static_cast<std::size_t>(asg.tok) * mid + h * d;
                    for (std::uint32_t o = 0; o < f_exp; ++o) {
                        dequant_weight_row(exp_dtype, gu_base + static_cast<std::size_t>(o) * gu_rb, d, w_row_d.data());
                        double g_acc = 0.0;
                        for (std::uint32_t j = 0; j < d; ++j) g_acc += static_cast<double>(xh[j]) * w_row_d[j];

                        dequant_weight_row(exp_dtype, gu_base + static_cast<std::size_t>(f_exp + o) * gu_rb, d, w_row_d.data());
                        double u_acc = 0.0;
                        for (std::uint32_t j = 0; j < d; ++j) u_acc += static_cast<double>(xh[j]) * w_row_d[j];

                        const float g = std::min(static_cast<float>(g_acc), 7.0f);
                        const float u = std::max(-7.0f, std::min(static_cast<float>(u_acc), 7.0f));
                        const float sig = 1.0f / (1.0f + std::exp(-1.702f * g));
                        exp_hidden[o] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(g * sig * (u + 1.0f)));
                    }

                    float * yh = heads_out.data() + static_cast<std::size_t>(asg.tok) * mid + h * d;
                    for (std::uint32_t o = 0; o < d; ++o) {
                        dequant_weight_row(exp_dtype, dn_base + static_cast<std::size_t>(o) * dn_rb, f_exp, w_row_f.data());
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

    bool run_single_layer(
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

        // Detect mm_layer dynamically from mhc_attn.proj.weight row count (24 vs 72)
        const std::uint32_t num_modality = (mhc_a_w->meta.shape[0] > 24u) ? MAGI2_NUM_MODALITIES : 1u;
        const bool is_moe = (find_tensor(pfx + "mlp.split_linear.weight") != nullptr);

        std::vector<float> h_post, h_res, branch_in, branch_out;
        mhc_pre(*mhc_a_w, *mhc_a_b, num_modality, ctx, streams.data(), h_post, h_res, branch_in);
        if (!run_attention(layer_idx, num_modality, ctx, branch_in, branch_out)) return false;
        mhc_post(ctx.total, branch_out, h_post, h_res, streams);

        mhc_pre(*mhc_m_w, *mhc_m_b, num_modality, ctx, streams.data(), h_post, h_res, branch_in);
        if (is_moe) {
            if (!run_moe_mlp(layer_idx, ctx, branch_in, branch_out)) return false;
        } else {
            if (!run_dense_mlp(layer_idx, num_modality, ctx, branch_in, branch_out)) return false;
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
    MemoryBudgetReport                 budget_{};
    bool                               loaded_ = false;
};

} // namespace magi2
