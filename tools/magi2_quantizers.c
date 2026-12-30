// SPDX-License-Identifier: MIT
// Multi-threaded host quantization & DMD2 LoRA fusion C library for PS5-MAGI-2.

#include "../native/magi2/magi2_format.h"
#include "../native/magi2/magi2_quants.h"

#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

#if defined(_WIN32)
#define MAGI2_EXPORT __declspec(dllexport)
#else
#define MAGI2_EXPORT __attribute__((visibility("default")))
#endif

MAGI2_EXPORT size_t magi2_row_bytes(int dtype, int64_t cols) {
    if (cols <= 0) return 0;
    switch (dtype) {
        case MAGI2_DTYPE_F32:    return (size_t)cols * 4u;
        case MAGI2_DTYPE_F16:
        case MAGI2_DTYPE_BF16:   return (size_t)cols * 2u;
        case MAGI2_DTYPE_Q4_0:   return (cols % 32 == 0)  ? (size_t)(cols / 32)  * sizeof(magi2_block_q4_0)   : 0;
        case MAGI2_DTYPE_Q8_0:   return (cols % 32 == 0)  ? (size_t)(cols / 32)  * sizeof(magi2_block_q8_0)   : 0;
        case MAGI2_DTYPE_IQ4_XS: return (cols % 256 == 0) ? (size_t)(cols / 256) * sizeof(magi2_block_iq4_xs) : 0;
        case MAGI2_DTYPE_IQ2_XS: return (cols % 256 == 0) ? (size_t)(cols / 256) * sizeof(magi2_block_iq2_xs) : 0;
        default:                 return 0;
    }
}

static int quantize_single_row(int dtype, const float * src, uint8_t * dst, int64_t cols) {
    switch (dtype) {
        case MAGI2_DTYPE_F32:
            memcpy(dst, src, (size_t)cols * sizeof(float));
            return 0;
        case MAGI2_DTYPE_F16: {
            uint16_t * h = (uint16_t *)dst;
            for (int64_t j = 0; j < cols; ++j) h[j] = magi2_fp32_to_fp16(src[j]);
            return 0;
        }
        case MAGI2_DTYPE_BF16: {
            uint16_t * b = (uint16_t *)dst;
            for (int64_t j = 0; j < cols; ++j) b[j] = magi2_fp32_to_bf16(src[j]);
            return 0;
        }
        case MAGI2_DTYPE_Q4_0:
            if (cols % 32 != 0) return -1;
            magi2_quantize_row_q4_0(src, (magi2_block_q4_0 *)dst, cols);
            return 0;
        case MAGI2_DTYPE_Q8_0:
            if (cols % 32 != 0) return -1;
            magi2_quantize_row_q8_0(src, (magi2_block_q8_0 *)dst, cols);
            return 0;
        case MAGI2_DTYPE_IQ4_XS:
            if (cols % 256 != 0) return -1;
            magi2_quantize_row_iq4_xs(src, (magi2_block_iq4_xs *)dst, cols);
            return 0;
        case MAGI2_DTYPE_IQ2_XS:
            if (cols % 256 != 0) return -1;
            magi2_quantize_row_iq2_xs(src, (magi2_block_iq2_xs *)dst, cols);
            return 0;
        default:
            return -1;
    }
}

typedef struct {
    int             dtype;
    const float   * f32_src;
    const uint16_t* bf16_src;
    uint8_t       * dst;
    int64_t         row_begin;
    int64_t         row_end;
    int64_t         cols;
    size_t          out_row_bytes;
    int             failed;
} magi2_quant_task_t;

static void * magi2_quant_worker(void * arg) {
    magi2_quant_task_t * t = (magi2_quant_task_t *)arg;
    float * row_buf = NULL;
    if (t->bf16_src) {
        row_buf = (float *)malloc((size_t)t->cols * sizeof(float));
        if (!row_buf) {
            t->failed = 1;
            return NULL;
        }
    }
    for (int64_t r = t->row_begin; r < t->row_end; ++r) {
        const float * src_row = NULL;
        if (t->bf16_src) {
            const uint16_t * bs = t->bf16_src + (size_t)r * (size_t)t->cols;
            for (int64_t j = 0; j < t->cols; ++j) {
                row_buf[j] = magi2_bf16_to_fp32(bs[j]);
            }
            src_row = row_buf;
        } else {
            src_row = t->f32_src + (size_t)r * (size_t)t->cols;
        }
        if (quantize_single_row(t->dtype, src_row, t->dst + (size_t)r * t->out_row_bytes, t->cols) != 0) {
            t->failed = 1;
            break;
        }
    }
    free(row_buf);
    return NULL;
}

static size_t magi2_quantize_dispatch(
    int dtype,
    const float * f32_src,
    const uint16_t * bf16_src,
    void * dst,
    int64_t nrows,
    int64_t cols
) {
    if ((!f32_src && !bf16_src) || !dst || nrows <= 0 || cols <= 0) return 0;
    const size_t rb = magi2_row_bytes(dtype, cols);
    if (rb == 0) return 0;

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 4;
    if (ncpu > 16) ncpu = 16;
    if (nrows < 32) ncpu = 1;
    if ((int64_t)ncpu > nrows) ncpu = (long)nrows;

    if (ncpu == 1) {
        magi2_quant_task_t task = {
            dtype, f32_src, bf16_src, (uint8_t *)dst, 0, nrows, cols, rb, 0
        };
        magi2_quant_worker(&task);
        return task.failed ? 0 : (size_t)nrows * rb;
    }

    pthread_t threads[16];
    magi2_quant_task_t tasks[16];
    const int64_t base = nrows / (int64_t)ncpu;
    const int64_t rem  = nrows % (int64_t)ncpu;
    int64_t cur = 0;
    int spawned = 0;
    for (long i = 0; i < ncpu; ++i) {
        const int64_t cnt = base + (i < rem ? 1 : 0);
        tasks[i].dtype = dtype;
        tasks[i].f32_src = f32_src;
        tasks[i].bf16_src = bf16_src;
        tasks[i].dst = (uint8_t *)dst;
        tasks[i].row_begin = cur;
        tasks[i].row_end = cur + cnt;
        tasks[i].cols = cols;
        tasks[i].out_row_bytes = rb;
        tasks[i].failed = 0;
        cur += cnt;
        if (pthread_create(&threads[i], NULL, magi2_quant_worker, &tasks[i]) != 0) {
            tasks[i].failed = 1;
            break;
        }
        ++spawned;
    }
    int failed = (spawned != (int)ncpu);
    for (int i = 0; i < spawned; ++i) {
        pthread_join(threads[i], NULL);
        if (tasks[i].failed) failed = 1;
    }
    return failed ? 0 : (size_t)nrows * rb;
}

MAGI2_EXPORT size_t magi2_matrix_bytes(int dtype, int64_t nrows, int64_t cols) {
    if (nrows <= 0 || cols <= 0) return 0;
    if (dtype == MAGI2_DTYPE_W3A8 || dtype == MAGI2_DTYPE_W4_INT8) {
        return magi2_planar_matrix_bytes(dtype, nrows, cols, 1);
    }
    const size_t rb = magi2_row_bytes(dtype, cols);
    return (rb > 0) ? ((size_t)nrows * rb) : 0;
}

typedef struct {
    int           bits;
    const float * f32_src;
    const float * cb;
    uint8_t     * q_base;
    uint8_t     * sr_base;
    float       * sc_base;
    int64_t       row_begin;
    int64_t       row_end;
    int64_t       cols;
    int           apply_convrot;
    int           failed;
} magi2_planar_task_t;

static void * magi2_planar_quant_worker(void * arg) {
    magi2_planar_task_t * t = (magi2_planar_task_t *)arg;
    const size_t cols = (size_t)t->cols;
    const size_t q_stride = (t->bits == 3) ? ((cols * 3u) / 8u) : (cols / 2u);
    const size_t sr_stride = cols / 16u;
    float * rot_buf = (float *)malloc(cols * sizeof(float));
    if (!rot_buf) {
        t->failed = 1;
        return NULL;
    }
    for (int64_t r = t->row_begin; r < t->row_end; ++r) {
        memcpy(rot_buf, t->f32_src + (size_t)r * cols, cols * sizeof(float));
        if (t->apply_convrot) {
            magi2_convrot256_inplace(rot_buf, (uint32_t)cols);
        }
        magi2_quantize_rotated_row_int_grid(
            t->bits,
            rot_buf,
            (uint32_t)cols,
            t->cb,
            t->q_base + (size_t)r * q_stride,
            t->sr_base + (size_t)r * sr_stride,
            t->sc_base + (size_t)r);
    }
    free(rot_buf);
    return NULL;
}

static size_t magi2_quantize_planar_f32(
    int dtype,
    const float * f32_src,
    void * dst,
    int64_t nrows,
    int64_t cols,
    int apply_convrot
) {
    if (!f32_src || !dst || nrows <= 0 || cols <= 0 || (cols % 256) != 0) return 0;
    const int bits = (dtype == MAGI2_DTYPE_W3A8) ? 3 : ((dtype == MAGI2_DTYPE_W4_INT8) ? 4 : 0);
    if (bits == 0) return 0;
    const size_t total_bytes = magi2_planar_matrix_bytes(dtype, nrows, cols, 1);
    uint8_t * base = (uint8_t *)dst;
    memset(base, 0, MAGI2_PLANAR_CB_BYTES);
    const float * cb = (bits == 3) ? magi2_kcb_w3a8_8 : magi2_kcb_w4_16;
    memcpy(base, cb, ((bits == 3) ? 8u : 16u) * sizeof(float));

    const size_t q_bytes = (size_t)nrows * ((bits == 3) ? ((size_t)cols * 3u / 8u) : ((size_t)cols / 2u));
    const size_t sr_bytes = (size_t)nrows * ((size_t)cols / 16u);
    uint8_t * q_base = base + MAGI2_PLANAR_CB_BYTES;
    uint8_t * sr_base = q_base + q_bytes;
    float * sc_base = (float *)(sr_base + sr_bytes);

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 4;
    if (ncpu > 16) ncpu = 16;
    if (nrows < 32) ncpu = 1;
    if ((int64_t)ncpu > nrows) ncpu = (long)nrows;

    pthread_t threads[16];
    magi2_planar_task_t tasks[16];
    const int64_t bsz = nrows / (int64_t)ncpu;
    const int64_t rem = nrows % (int64_t)ncpu;
    int64_t cur = 0;
    int spawned = 0;
    for (long i = 0; i < ncpu; ++i) {
        const int64_t cnt = bsz + (i < rem ? 1 : 0);
        tasks[i].bits = bits;
        tasks[i].f32_src = f32_src;
        tasks[i].cb = cb;
        tasks[i].q_base = q_base;
        tasks[i].sr_base = sr_base;
        tasks[i].sc_base = sc_base;
        tasks[i].row_begin = cur;
        tasks[i].row_end = cur + cnt;
        tasks[i].cols = cols;
        tasks[i].apply_convrot = apply_convrot;
        tasks[i].failed = 0;
        cur += cnt;
        if (ncpu == 1) {
            magi2_planar_quant_worker(&tasks[i]);
            return tasks[i].failed ? 0 : total_bytes;
        }
        if (pthread_create(&threads[i], NULL, magi2_planar_quant_worker, &tasks[i]) != 0) {
            tasks[i].failed = 1;
            break;
        }
        ++spawned;
    }
    int failed = (spawned != (int)ncpu);
    for (int i = 0; i < spawned; ++i) {
        pthread_join(threads[i], NULL);
        if (tasks[i].failed) failed = 1;
    }
    return failed ? 0 : total_bytes;
}

MAGI2_EXPORT size_t magi2_quantize_f32_rows(
    int dtype,
    const float * src,
    void * dst,
    int64_t nrows,
    int64_t cols
) {
    if (dtype == MAGI2_DTYPE_W3A8 || dtype == MAGI2_DTYPE_W4_INT8) {
        return magi2_quantize_planar_f32(dtype, src, dst, nrows, cols, 1);
    }
    return magi2_quantize_dispatch(dtype, src, NULL, dst, nrows, cols);
}

MAGI2_EXPORT size_t magi2_quantize_bf16_rows(
    int dtype,
    const uint16_t * bf16_src,
    void * dst,
    int64_t nrows,
    int64_t cols
) {
    return magi2_quantize_dispatch(dtype, NULL, bf16_src, dst, nrows, cols);
}

MAGI2_EXPORT int magi2_dequantize_rows(
    int dtype,
    const void * src,
    float * dst,
    int64_t nrows,
    int64_t cols
) {
    if (!src || !dst || nrows <= 0 || cols <= 0) return -1;
    if (dtype == MAGI2_DTYPE_W3A8 || dtype == MAGI2_DTYPE_W4_INT8) {
        if ((cols % 256) != 0) return -1;
        const int bits = (dtype == MAGI2_DTYPE_W3A8) ? 3 : 4;
        const uint8_t * base = (const uint8_t *)src;
        const float * cb = (const float *)base;
        const size_t q_stride = (bits == 3) ? ((size_t)cols * 3u / 8u) : ((size_t)cols / 2u);
        const size_t sr_stride = (size_t)cols / 16u;
        const uint8_t * q_base = base + MAGI2_PLANAR_CB_BYTES;
        const uint8_t * sr_base = q_base + (size_t)nrows * q_stride;
        const float * sc_base = (const float *)(sr_base + (size_t)nrows * sr_stride);
        int8_t * i8_buf = (int8_t *)malloc((size_t)cols);
        if (!i8_buf) return -1;
        for (int64_t r = 0; r < nrows; ++r) {
            float * dr = dst + (size_t)r * (size_t)cols;
            magi2_unpack_row_int_grid(
                bits,
                q_base + (size_t)r * q_stride,
                sr_base + (size_t)r * sr_stride,
                cb,
                (uint32_t)cols,
                i8_buf);
            const float sc = sc_base[r];
            for (int64_t j = 0; j < cols; ++j) {
                dr[j] = (float)i8_buf[j] * sc;
            }
            // Inverse ConvRot-256 (H_256 is symmetric & involutory: H_256 @ H_256 = I)
            magi2_convrot256_inplace(dr, (uint32_t)cols);
        }
        free(i8_buf);
        return 0;
    }
    const size_t rb = magi2_row_bytes(dtype, cols);
    if (rb == 0) return -1;
    const uint8_t * s = (const uint8_t *)src;
    for (int64_t r = 0; r < nrows; ++r) {
        const uint8_t * sr = s + (size_t)r * rb;
        float * dr = dst + (size_t)r * (size_t)cols;
        switch (dtype) {
            case MAGI2_DTYPE_F32:
                memcpy(dr, sr, (size_t)cols * sizeof(float));
                break;
            case MAGI2_DTYPE_F16: {
                const uint16_t * h = (const uint16_t *)sr;
                for (int64_t j = 0; j < cols; ++j) dr[j] = magi2_fp16_to_fp32(h[j]);
                break;
            }
            case MAGI2_DTYPE_BF16: {
                const uint16_t * b = (const uint16_t *)sr;
                for (int64_t j = 0; j < cols; ++j) dr[j] = magi2_bf16_to_fp32(b[j]);
                break;
            }
            case MAGI2_DTYPE_Q4_0:
                magi2_dequantize_row_q4_0((const magi2_block_q4_0 *)sr, dr, cols);
                break;
            case MAGI2_DTYPE_Q8_0:
                magi2_dequantize_row_q8_0((const magi2_block_q8_0 *)sr, dr, cols);
                break;
            case MAGI2_DTYPE_IQ4_XS:
                magi2_dequantize_row_iq4_xs((const magi2_block_iq4_xs *)sr, dr, cols);
                break;
            case MAGI2_DTYPE_IQ2_XS:
                magi2_dequantize_row_iq2_xs((const magi2_block_iq2_xs *)sr, dr, cols);
                break;
            default:
                return -1;
        }
    }
    return 0;
}
