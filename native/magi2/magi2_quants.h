// SPDX-License-Identifier: MIT
// Self-contained Q4_0, Q8_0, IQ4_XS, and IQ2_XS block structures, LUTs, and
// bit-exact quantize/dequantize primitives shared by host packer and PS5 runtime.
#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAGI2_QK_32  32
#define MAGI2_QK_256 256

#pragma pack(push, 1)

typedef struct magi2_block_q4_0 {
    uint16_t d;      // IEEE-754 binary16 delta
    uint8_t  qs[16]; // 32 x 4-bit unsigned nibbles (val - 8)
} magi2_block_q4_0;

typedef struct magi2_block_q8_0 {
    uint16_t d;      // IEEE-754 binary16 delta
    int8_t   qs[32]; // 32 x int8 quants
} magi2_block_q8_0;

typedef struct magi2_block_iq4_xs {
    uint16_t d;           // IEEE-754 binary16 super-block scale
    uint16_t scales_h;    // 8 x 2-bit high bits of 6-bit sub-block scales
    uint8_t  scales_l[4]; // 8 x 4-bit low bits of 6-bit sub-block scales
    uint8_t  qs[128];     // 256 x 4-bit non-linear indices into kvalues_iq4nl
} magi2_block_iq4_xs;

typedef struct magi2_block_iq2_xs {
    uint16_t d;         // IEEE-754 binary16 super-block scale
    uint16_t qs[32];    // low 9 bits: 512-entry lattice index; high 7 bits: 7 signs + odd-parity 8th sign
    uint8_t  scales[8]; // 16 x 4-bit sub-scales (16 elements per nibble)
} magi2_block_iq2_xs;

#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(magi2_block_q4_0) == 18, "q4_0 block must be 18 bytes");
static_assert(sizeof(magi2_block_q8_0) == 34, "q8_0 block must be 34 bytes");
static_assert(sizeof(magi2_block_iq4_xs) == 136, "iq4_xs block must be 136 bytes");
static_assert(sizeof(magi2_block_iq2_xs) == 74, "iq2_xs block must be 74 bytes");
#endif

static const int8_t magi2_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Official 512-entry 8D E8-inspired 2-bit lattice codebook (each 2 bits -> {1, 3, 5, 7})
static const uint16_t magi2_kgrid_2bit_512[512] = {
        0,     2,     5,     8,    10,    17,    20,    22,    25,    32,    34,    37,    40,    65,    68,    70,
       73,    80,    82,    85,    88,    97,   100,   128,   130,   133,   136,   145,   148,   153,   160,   257,
      260,   262,   265,   272,   274,   277,   280,   282,   289,   292,   320,   322,   325,   328,   337,   340,
      352,   360,   385,   388,   400,   512,   514,   517,   520,   529,   532,   544,   577,   580,   592,   597,
      640,   650,  1025,  1028,  1030,  1033,  1040,  1042,  1045,  1048,  1057,  1060,  1088,  1090,  1093,  1096,
     1105,  1108,  1110,  1120,  1153,  1156,  1168,  1280,  1282,  1285,  1288,  1297,  1300,  1312,  1345,  1348,
     1360,  1377,  1408,  1537,  1540,  1552,  1574,  1600,  1602,  1668,  2048,  2050,  2053,  2056,  2058,  2065,
     2068,  2080,  2085,  2113,  2116,  2128,  2136,  2176,  2208,  2218,  2305,  2308,  2320,  2368,  2433,  2441,
     2560,  2592,  2600,  2710,  2720,  4097,  4100,  4102,  4105,  4112,  4114,  4117,  4120,  4129,  4132,  4160,
     4162,  4165,  4168,  4177,  4180,  4192,  4202,  4225,  4228,  4240,  4352,  4354,  4357,  4360,  4369,  4372,
     4384,  4417,  4420,  4432,  4480,  4500,  4502,  4609,  4612,  4614,  4624,  4672,  4704,  5120,  5122,  5125,
     5128,  5137,  5140,  5152,  5185,  5188,  5193,  5200,  5220,  5248,  5377,  5380,  5392,  5440,  5632,  5652,
     5705,  6145,  6148,  6160,  6162,  6208,  6228,  6278,  6400,  6405,  6502,  6737,  6825,  8192,  8194,  8197,
     8200,  8202,  8209,  8212,  8224,  8257,  8260,  8272,  8320,  8352,  8449,  8452,  8464,  8512,  8520,  8549,
     8704,  8738,  8832,  8872,  9217,  9220,  9232,  9257,  9280,  9472,  9537,  9554,  9625,  9729,  9754,  9894,
    10240, 10248, 10250, 10272, 10325, 10376, 10402, 10600, 10640, 10760, 10784, 10882, 10888, 10890, 16385, 16388,
    16390, 16393, 16400, 16402, 16405, 16408, 16417, 16420, 16448, 16450, 16453, 16456, 16458, 16465, 16468, 16480,
    16485, 16513, 16516, 16528, 16640, 16642, 16645, 16648, 16657, 16660, 16672, 16705, 16708, 16720, 16768, 16773,
    16802, 16897, 16900, 16912, 16914, 16937, 16960, 17408, 17410, 17413, 17416, 17425, 17428, 17433, 17440, 17473,
    17476, 17488, 17536, 17556, 17665, 17668, 17680, 17700, 17728, 17818, 17920, 17930, 17988, 18000, 18433, 18436,
    18448, 18496, 18501, 18516, 18530, 18688, 18705, 18756, 18768, 18793, 18948, 20480, 20482, 20485, 20488, 20497,
    20500, 20512, 20520, 20545, 20548, 20560, 20608, 20737, 20740, 20752, 20757, 20800, 20802, 20992, 21060, 21162,
    21505, 21508, 21520, 21537, 21568, 21600, 21633, 21665, 21760, 21768, 21888, 21896, 22049, 22120, 22177, 22528,
    22548, 22593, 22608, 22681, 22810, 22848, 22850, 23173, 24577, 24580, 24592, 24640, 24660, 24674, 24710, 24745,
    24832, 25124, 25162, 25234, 25600, 25622, 25872, 25920, 25925, 26020, 26625, 26730, 26917, 27142, 27220, 27234,
    32768, 32770, 32773, 32776, 32785, 32788, 32800, 32810, 32833, 32836, 32848, 32896, 32898, 32936, 32938, 33025,
    33028, 33030, 33040, 33088, 33105, 33113, 33280, 33312, 33408, 33410, 33440, 33448, 33793, 33796, 33808, 33810,
    33813, 33856, 33888, 33929, 34048, 34116, 34213, 34328, 34410, 34816, 34824, 34853, 34906, 34944, 34946, 34984,
    35078, 35362, 35456, 35464, 35478, 35496, 36865, 36868, 36880, 36928, 36950, 36996, 37120, 37154, 37220, 37462,
    37513, 37888, 37893, 37956, 37968, 37976, 38185, 38288, 38290, 38465, 38993, 39078, 39241, 39445, 39520, 40960,
    40962, 40968, 40970, 40992, 41002, 41120, 41297, 41305, 41382, 41472, 41474, 41480, 41514, 41600, 41632, 42048,
    42133, 42597, 42648, 43018, 43040, 43042, 43048, 43168, 43176, 43268, 43396, 43398, 43560, 43562, 43665, 43690
};

static inline float magi2_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const uint32_t scale_bits = 0x7800000u;
    float exp_scale = 0.0f;
    memcpy(&exp_scale, &scale_bits, sizeof(float));
    const uint32_t norm_bits = (two_w >> 4) + exp_offset;
    float normalized = 0.0f;
    memcpy(&normalized, &norm_bits, sizeof(float));
    normalized *= exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const uint32_t denorm_bits = (two_w >> 17) | magic_mask;
    float denormalized = 0.0f;
    memcpy(&denormalized, &denorm_bits, sizeof(float));
    denormalized -= magic_bias;
    const uint32_t denorm_cutoff = 1u << 27;
    uint32_t res = 0;
    if (two_w < denorm_cutoff) {
        memcpy(&res, &denormalized, sizeof(uint32_t));
    } else {
        memcpy(&res, &normalized, sizeof(uint32_t));
    }
    res |= sign;
    float out = 0.0f;
    memcpy(&out, &res, sizeof(float));
    return out;
}

static inline uint16_t magi2_fp32_to_fp16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(uint32_t));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        uint32_t m = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | m);
    } else if (exp >= 31) {
        if (exp == 143 && mant != 0) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    mant = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (mant & 0x00800000u) {
        mant = 0;
        ++exp;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float magi2_bf16_to_fp32(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline uint16_t magi2_fp32_to_bf16(float f) {
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(uint32_t));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    bits += 0x00007FFFu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static inline uint32_t magi2_popcount7(uint32_t v) {
    v &= 0x7Fu;
    v = v - ((v >> 1) & 0x55u);
    v = (v & 0x33u) + ((v >> 2) & 0x33u);
    return (v + (v >> 4)) & 0x0Fu;
}

// ---------------- Q8_0 (32 elements -> 34 bytes) ----------------
static inline void magi2_quantize_row_q8_0(const float * x, magi2_block_q8_0 * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_32;
    for (int64_t i = 0; i < nb; ++i) {
        const float * xb = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float ax = fabsf(xb[j]);
            if (ax > amax) amax = ax;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = magi2_fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int32_t q = (int32_t)roundf(xb[j] * id);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            y[i].qs[j] = (int8_t)q;
        }
    }
}

static inline void magi2_dequantize_row_q8_0(const magi2_block_q8_0 * x, float * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = magi2_fp16_to_fp32(x[i].d);
        float * yb = y + i * 32;
        for (int j = 0; j < 32; ++j) {
            yb[j] = d * (float)x[i].qs[j];
        }
    }
}

// ---------------- Q4_0 (32 elements -> 18 bytes) ----------------
static inline void magi2_quantize_row_q4_0(const float * x, magi2_block_q4_0 * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_32;
    for (int64_t i = 0; i < nb; ++i) {
        const float * xb = x + i * 32;
        float maxv = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float ax = fabsf(xb[j]);
            if (ax > amax) {
                amax = ax;
                maxv = xb[j];
            }
        }
        const float d = maxv / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = magi2_fp32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int32_t q0 = (int32_t)(xb[j] * id + 8.5f);
            int32_t q1 = (int32_t)(xb[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            y[i].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static inline void magi2_dequantize_row_q4_0(const magi2_block_q4_0 * x, float * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = magi2_fp16_to_fp32(x[i].d);
        float * yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = x[i].qs[j];
            yb[j]      = d * ((int32_t)(q & 0x0Fu) - 8);
            yb[j + 16] = d * ((int32_t)(q >> 4)    - 8);
        }
    }
}

// ---------------- IQ4_XS (256 elements -> 136 bytes) ----------------
static inline uint8_t magi2_nearest_iq4nl(float v) {
    uint8_t best = 0;
    float best_err = fabsf(v - (float)magi2_kvalues_iq4nl[0]);
    for (uint8_t i = 1; i < 16; ++i) {
        const float err = fabsf(v - (float)magi2_kvalues_iq4nl[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return best;
}

static inline void magi2_quantize_row_iq4_xs(const float * x, magi2_block_iq4_xs * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_256;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 256;
        float sub_max[8];
        float super_amax = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            float m = 0.0f;
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = xb[ib * 32 + j];
                const float av = fabsf(v);
                if (av > am) {
                    am = av;
                    m = v;
                }
            }
            sub_max[ib] = (m >= 0.0f) ? (am / 113.0f) : (-am / -127.0f);
            if (sub_max[ib] > super_amax) super_amax = sub_max[ib];
        }
        memset(&y[b], 0, sizeof(magi2_block_iq4_xs));
        if (super_amax == 0.0f) {
            for (int j = 0; j < 128; ++j) y[b].qs[j] = 0x88u; // index 8 -> +1 * 0 = 0
            continue;
        }
        const float d = super_amax / 31.0f;
        y[b].d = magi2_fp32_to_fp16(d);
        const float d_eff = magi2_fp16_to_fp32(y[b].d);
        const float id_eff = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint16_t scales_h = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const float * xs = xb + ib * 32;
            int best_ls = 32;
            float best_loss = 1e30f;
            int ls_est = 32 + (int)roundf(sub_max[ib] * id_eff);
            if (ls_est < 0) ls_est = 0;
            if (ls_est > 63) ls_est = 63;
            const int lo = (ls_est > 2) ? (ls_est - 2) : 0;
            const int hi = (ls_est < 61) ? (ls_est + 2) : 63;
            for (int ls = lo; ls <= hi; ++ls) {
                const float dl = d_eff * (float)(ls - 32);
                if (dl == 0.0f) {
                    float l0 = 0.0f;
                    for (int j = 0; j < 32; ++j) l0 += xs[j] * xs[j];
                    if (l0 < best_loss) { best_loss = l0; best_ls = ls; }
                    continue;
                }
                const float idl = 1.0f / dl;
                float loss = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t q = magi2_nearest_iq4nl(xs[j] * idl);
                    const float diff = xs[j] - dl * (float)magi2_kvalues_iq4nl[q];
                    loss += diff * diff;
                }
                if (loss < best_loss) {
                    best_loss = loss;
                    best_ls = ls;
                }
            }
            const uint8_t sl = (uint8_t)(best_ls & 0x0F);
            const uint16_t sh = (uint16_t)((best_ls >> 4) & 0x03);
            if ((ib & 1) == 0) {
                y[b].scales_l[ib >> 1] = sl;
            } else {
                y[b].scales_l[ib >> 1] |= (uint8_t)(sl << 4);
            }
            scales_h |= (uint16_t)(sh << (2 * ib));

            const float dl = d_eff * (float)(best_ls - 32);
            const float idl = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
            uint8_t * qdst = y[b].qs + ib * 16;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q0 = (dl != 0.0f) ? magi2_nearest_iq4nl(xs[j] * idl) : 8u;
                const uint8_t q1 = (dl != 0.0f) ? magi2_nearest_iq4nl(xs[j + 16] * idl) : 8u;
                qdst[j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
        y[b].scales_h = scales_h;
    }
}

static inline void magi2_dequantize_row_iq4_xs(const magi2_block_iq4_xs * x, float * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = magi2_fp16_to_fp32(x[i].d);
        const uint8_t * qs = x[i].qs;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((x[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                           (((x[i].scales_h >> (2 * ib)) & 0x03) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j]      = dl * (float)magi2_kvalues_iq4nl[qs[j] & 0x0Fu];
                y[j + 16] = dl * (float)magi2_kvalues_iq4nl[qs[j] >> 4];
            }
            y  += 32;
            qs += 16;
        }
    }
}

// ---------------- IQ2_XS (256 elements -> 74 bytes) ----------------
static inline void magi2_unpack_iq2xs_grid_entry(uint16_t grid_idx, float out8[8]) {
    const uint16_t code = magi2_kgrid_2bit_512[grid_idx & 511u];
    for (int j = 0; j < 8; ++j) {
        out8[j] = (float)(1u + 2u * ((code >> (2 * j)) & 3u));
    }
}

static inline uint16_t magi2_encode_iq2xs_8(const float target8[8], float inv_db) {
    float abs_v[8];
    uint32_t sign7 = 0;
    int min_idx = 0;
    float min_abs = 1e30f;
    for (int j = 0; j < 8; ++j) {
        const float s = target8[j] * inv_db;
        const float a = fabsf(s);
        abs_v[j] = a;
        if (a < min_abs) {
            min_abs = a;
            min_idx = j;
        }
        if (s < 0.0f && j < 7) {
            sign7 |= (1u << j);
        }
    }
    // Enforce 8-bit sign parity invariant: bit 7 negative iff popcount(sign7) is odd
    const int want_neg7 = (target8[7] * inv_db < 0.0f) ? 1 : 0;
    const int have_neg7 = (int)(magi2_popcount7(sign7) & 1u);
    int flipped_idx = -1;
    if (want_neg7 != have_neg7) {
        flipped_idx = min_idx;
        if (min_idx < 7) {
            sign7 ^= (1u << min_idx);
        }
    }

    uint16_t best_g = 0;
    float best_err = 1e30f;
    for (uint16_t g = 0; g < 512; ++g) {
        const uint16_t code = magi2_kgrid_2bit_512[g];
        float err = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float gv = (float)(1u + 2u * ((code >> (2 * j)) & 3u));
            const float tv = (j == flipped_idx) ? -abs_v[j] : abs_v[j];
            const float diff = tv - gv;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_g = g;
        }
    }
    return (uint16_t)(best_g | ((uint16_t)sign7 << 9));
}

static inline void magi2_quantize_row_iq2_xs(const float * x, magi2_block_iq2_xs * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_256;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 256;
        float sub16_amax[16];
        float max_amax = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float am = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float a = fabsf(xb[s * 16 + j]);
                if (a > am) am = a;
            }
            sub16_amax[s] = am;
            if (am > max_amax) max_amax = am;
        }
        memset(&y[b], 0, sizeof(magi2_block_iq2_xs));
        if (max_amax == 0.0f) {
            continue;
        }
        // Analytical least-squares sub-scale search + final superblock d projection
        // In kgrid_2bit_512, not all 8 dims can be 7 simultaneously; typical peak grid coord is ~5.4
        const float d_init = max_amax / 21.0f;
        y[b].d = magi2_fp32_to_fp16(d_init);
        const float d_eff = magi2_fp16_to_fp32(y[b].d);
        if (d_eff == 0.0f) {
            continue;
        }
        float u_vec[256];
        for (int s = 0; s < 16; ++s) {
            const float * xs = xb + s * 16;
            int best_sc = 0;
            float best_loss = 1e30f;
            uint16_t best_q0 = 0, best_q1 = 0;
            float best_u16[16];
            memset(best_u16, 0, sizeof(best_u16));

            // Evaluate candidate 4-bit sub-scales around analytical estimate
            float sc_f = (sub16_amax[s] / (d_eff * 5.2f) - 0.125f) * 4.0f;
            int sc_est = (int)roundf(sc_f);
            if (sc_est < 0) sc_est = 0;
            if (sc_est > 15) sc_est = 15;
            const int lo = (sc_est > 3) ? (sc_est - 3) : 0;
            const int hi = (sc_est < 12) ? (sc_est + 3) : 15;

            for (int cand = lo; cand <= hi; ++cand) {
                const float mult = 0.125f + 0.25f * (float)cand;
                const float db = d_eff * mult;
                const float inv_db = 1.0f / db;
                const uint16_t q0 = magi2_encode_iq2xs_8(xs, inv_db);
                const uint16_t q1 = magi2_encode_iq2xs_8(xs + 8, inv_db);
                float loss = 0.0f;
                float cur_u16[16];
                for (int half = 0; half < 2; ++half) {
                    const uint16_t q = (half == 0) ? q0 : q1;
                    float g8[8];
                    magi2_unpack_iq2xs_grid_entry(q & 511u, g8);
                    const uint32_t s7 = q >> 9;
                    const uint32_t s8 = s7 | ((magi2_popcount7(s7) & 1u) << 7);
                    for (int j = 0; j < 8; ++j) {
                        const float sg = (s8 & (1u << j)) ? -g8[j] : g8[j];
                        cur_u16[half * 8 + j] = mult * sg;
                        const float diff = xs[half * 8 + j] - d_eff * cur_u16[half * 8 + j];
                        loss += diff * diff;
                    }
                }
                if (loss < best_loss) {
                    best_loss = loss;
                    best_sc = cand;
                    best_q0 = q0;
                    best_q1 = q1;
                    memcpy(best_u16, cur_u16, sizeof(best_u16));
                }
            }
            if ((s & 1) == 0) {
                y[b].scales[s >> 1] = (uint8_t)best_sc;
            } else {
                y[b].scales[s >> 1] |= (uint8_t)(best_sc << 4);
            }
            y[b].qs[2 * s + 0] = best_q0;
            y[b].qs[2 * s + 1] = best_q1;
            memcpy(u_vec + s * 16, best_u16, sizeof(best_u16));
        }

        // Exact analytical least-squares superblock scale d* = (x . u) / (u . u)
        double sum_xu = 0.0;
        double sum_uu = 0.0;
        for (int j = 0; j < 256; ++j) {
            sum_xu += (double)xb[j] * (double)u_vec[j];
            sum_uu += (double)u_vec[j] * (double)u_vec[j];
        }
        if (sum_uu > 0.0 && sum_xu > 0.0) {
            y[b].d = magi2_fp32_to_fp16((float)(sum_xu / sum_uu));
        }
    }
}

static inline void magi2_dequantize_row_iq2_xs(const magi2_block_iq2_xs * x, float * y, int64_t k) {
    const int64_t nb = k / MAGI2_QK_256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = magi2_fp16_to_fp32(x[i].d);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.125f + 0.25f * (float)(x[i].scales[ib32] & 0x0Fu));
            const float db1 = d * (0.125f + 0.25f * (float)(x[i].scales[ib32] >> 4));
            for (int l = 0; l < 4; ++l) {
                const float db = (l < 2) ? db0 : db1;
                const uint16_t q = x[i].qs[4 * ib32 + l];
                const uint16_t code = magi2_kgrid_2bit_512[q & 511u];
                const uint32_t s7 = q >> 9;
                const uint32_t s8 = s7 | ((magi2_popcount7(s7) & 1u) << 7);
                for (int j = 0; j < 8; ++j) {
                    const float gv = (float)(1u + 2u * ((code >> (2 * j)) & 3u));
                    y[j] = db * ((s8 & (1u << j)) ? -gv : gv);
                }
                y += 8;
            }
        }
    }
}

// ---------------- QTIP TCQ 2-Bit (L=10, S=64, V=2, R=2 + ConvRot-256) ----------------
static inline float magi2_fp8_e4m3_to_fp32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 15u && man == 7u) {
        return 0.0f;
    }
    if (exp == 0u) {
        return sign * ((float)man * (1.0f / 512.0f));
    }
    return sign * ldexpf((float)(8u + man), (int)exp - 10);
}

// Convert non-negative float [0 .. 448] to nearest IEEE-like FP8 E4M3fn byte (0x00 .. 0x7E; 0x7F is NaN)
static inline uint8_t magi2_fp32_to_fp8_e4m3(float v) {
    uint8_t sign = 0u;
    if (v < 0.0f) {
        sign = 0x80u;
        v = -v;
    }
    if (!(v > 0.0f)) return sign;
    if (v >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    uint8_t best = 0u;
    float best_err = v;
    for (uint32_t code = 1u; code <= 0x7Eu; ++code) {
        const float cand = magi2_fp8_e4m3_to_fp32((uint8_t)code);
        const float err = fabsf(v - cand);
        if (err < best_err) {
            best_err = err;
            best = (uint8_t)code;
        }
    }
    return (uint8_t)(sign | best);
}

// Gaussian-optimal ConvRot-256 codebooks matching AtomicChat/MAGI-2-W3A8 (8-entry) & LatentFlow W4A8 (16-entry)
static const float magi2_kcb_w3a8_8[8] = {
    -0.92397499f, -0.59457201f, -0.33634701f, -0.10914500f,
     0.10914500f,  0.33634701f,  0.59457201f,  0.92397499f
};

static const float magi2_kcb_w4_16[16] = {
    -0.98060203f, -0.79452902f, -0.63816500f, -0.50098598f,
    -0.37732100f, -0.26318699f, -0.15521000f, -0.05072000f,
     0.05254100f,  0.15698500f,  0.26528400f,  0.37953299f,
     0.50263602f,  0.63895297f,  0.79487598f,  0.98067099f
};

static inline size_t magi2_planar_matrix_bytes(int dtype, int64_t nrows, int64_t cols, int with_cb_hdr) {
    if (nrows <= 0 || cols <= 0 || (cols % 256) != 0) return 0;
    const size_t hdr = with_cb_hdr ? 64u : 0u;
    const size_t r = (size_t)nrows;
    const size_t k = (size_t)cols;
    if (dtype == 8 /* MAGI2_DTYPE_W3A8 */) {
        return hdr + r * ((k * 3u) / 8u + (k / 16u) + 4u);
    }
    if (dtype == 9 /* MAGI2_DTYPE_W4_INT8 */) {
        return hdr + r * ((k / 2u) + (k / 16u) + 4u);
    }
    return 0;
}

static inline int8_t magi2_clamp_i8_rn(float x) {
    int32_t lv = (int32_t)rintf(x);
    if (lv < -127) lv = -127;
    if (lv >  127) lv =  127;
    return (int8_t)lv;
}

// Exact W3A8 / W4_INT8 single-row integer-grid unpacker (matches Atomic integer_grid & v3 Unpack-Once shader)
static inline void magi2_unpack_row_int_grid(
    int             bits,
    const uint8_t * q_row,
    const uint8_t * sr_row,
    const float *   cb,
    uint32_t        cols,
    int8_t *        out_i8
) {
    if (bits == 3) {
        const uint32_t hi_off = cols >> 2u;
        for (uint32_t j = 0; j < cols; ++j) {
            const uint32_t lo = (q_row[j >> 2u] >> (2u * (j & 3u))) & 3u;
            const uint32_t hi = (q_row[hi_off + (j >> 3u)] >> (j & 7u)) & 1u;
            const float mag = magi2_fp8_e4m3_to_fp32(sr_row[j >> 4u]);
            out_i8[j] = magi2_clamp_i8_rn(mag * cb[lo | (hi << 2u)]);
        }
    } else {
        for (uint32_t j = 0; j < cols; ++j) {
            const uint32_t code = (q_row[j >> 1u] >> (4u * (j & 1u))) & 15u;
            const float mag = magi2_fp8_e4m3_to_fp32(sr_row[j >> 4u]);
            out_i8[j] = magi2_clamp_i8_rn(mag * cb[code]);
        }
    }
}

// Quantize one ConvRot-256-rotated row [cols] into W3A8 (bits=3) or W4_INT8 (bits=4) planar slices
static inline void magi2_quantize_rotated_row_int_grid(
    int           bits,
    const float * w_rot,
    uint32_t      cols,
    const float * cb,
    uint8_t *     q_row,
    uint8_t *     sr_row,
    float *       out_sc
) {
    const uint32_t n_codes = (bits == 3) ? 8u : 16u;
    const float cb_top = fabsf(cb[n_codes - 1u]);
    const size_t q_bytes = (bits == 3) ? ((size_t)cols * 3u / 8u) : ((size_t)cols / 2u);
    memset(q_row, 0, q_bytes);
    memset(sr_row, 0, cols / 16u);

    float amax = 0.0f;
    for (uint32_t j = 0; j < cols; ++j) {
        const float a = fabsf(w_rot[j]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        *out_sc = 0.0f;
        return;
    }

    // Target max FP8 E4M3 group scale = 128.0 (0x70) so 128.0 * cb_top <= 125.5 <= 127
    const float sc_init = amax / (128.0f * cb_top);
    const float inv_sc = 1.0f / sc_init;
    const uint32_t n_grp = cols >> 4u;
    const uint32_t hi_off = cols >> 2u;

    double sum_wl = 0.0;
    double sum_ll = 0.0;

    for (uint32_t g = 0; g < n_grp; ++g) {
        const float * wg = w_rot + g * 16u;
        float g_amax = 0.0f;
        for (uint32_t k = 0; k < 16u; ++k) {
            const float a = fabsf(wg[k]);
            if (a > g_amax) g_amax = a;
        }
        const float target_sr = fminf(128.0f, (g_amax * inv_sc) / cb_top);
        const uint8_t est_fp8 = magi2_fp32_to_fp8_e4m3(target_sr);
        const int c_lo = (est_fp8 > 1u) ? ((int)est_fp8 - 1) : 0;
        const int c_hi = (est_fp8 < 0x70u) ? ((int)est_fp8 + 1) : 0x70;

        uint8_t best_sr = est_fp8;
        float best_loss = 1e30f;
        uint8_t best_codes[16];
        int8_t best_lvls[16];
        memset(best_codes, 0, sizeof(best_codes));
        memset(best_lvls, 0, sizeof(best_lvls));

        for (int cand = c_lo; cand <= c_hi; ++cand) {
            const float mag = magi2_fp8_e4m3_to_fp32((uint8_t)cand);
            int8_t cand_tbl[16];
            for (uint32_t c = 0; c < n_codes; ++c) {
                cand_tbl[c] = magi2_clamp_i8_rn(mag * cb[c]);
            }
            float loss = 0.0f;
            uint8_t cur_c[16];
            int8_t cur_l[16];
            for (uint32_t k = 0; k < 16u; ++k) {
                const float target_l = wg[k] * inv_sc;
                uint8_t bc = 0u;
                float berr = fabsf(target_l - (float)cand_tbl[0]);
                for (uint32_t c = 1u; c < n_codes; ++c) {
                    const float err = fabsf(target_l - (float)cand_tbl[c]);
                    if (err < berr) {
                        berr = err;
                        bc = (uint8_t)c;
                    }
                }
                cur_c[k] = bc;
                cur_l[k] = cand_tbl[bc];
                loss += berr * berr;
            }
            if (loss < best_loss) {
                best_loss = loss;
                best_sr = (uint8_t)cand;
                memcpy(best_codes, cur_c, 16u);
                memcpy(best_lvls, cur_l, 16u);
            }
        }
        sr_row[g] = best_sr;
        for (uint32_t k = 0; k < 16u; ++k) {
            const uint32_t j = g * 16u + k;
            const uint8_t code = best_codes[k];
            if (bits == 3) {
                q_row[j >> 2u] |= (uint8_t)((code & 3u) << (2u * (j & 3u)));
                q_row[hi_off + (j >> 3u)] |= (uint8_t)(((code >> 2u) & 1u) << (j & 7u));
            } else {
                q_row[j >> 1u] |= (uint8_t)((code & 15u) << (4u * (j & 1u)));
            }
            sum_wl += (double)wg[k] * (double)best_lvls[k];
            sum_ll += (double)best_lvls[k] * (double)best_lvls[k];
        }
    }
    *out_sc = (sum_ll > 0.0 && sum_wl > 0.0) ? (float)(sum_wl / sum_ll) : sc_init;
}

// In-place 4-stage radix-4 ConvRot-256 (_H4^{\otimes 4} / 16) matching rotate_groups(x, 256)
static inline void magi2_convrot256_inplace(float * x, uint32_t total_floats) {
    const uint32_t nblk = total_floats / 256u;
    const uint32_t strides[4] = {1u, 4u, 16u, 64u};
    for (uint32_t b = 0; b < nblk; ++b) {
        float * blk = x + (size_t)b * 256u;
        for (int st = 0; st < 4; ++st) {
            const uint32_t s = strides[st];
            for (uint32_t tid = 0; tid < 64u; ++tid) {
                const uint32_t grp = tid / s;
                const uint32_t rem = tid - grp * s;
                const uint32_t i0 = grp * (4u * s) + rem;
                const float v0 = blk[i0];
                const float v1 = blk[i0 + s];
                const float v2 = blk[i0 + 2u * s];
                const float v3 = blk[i0 + 3u * s];
                const float sm = v0 + v1 + v2 + v3;
                blk[i0]          = sm - 2.0f * v3;
                blk[i0 + s]      = sm - 2.0f * v2;
                blk[i0 + 2u * s] = sm - 2.0f * v1;
                blk[i0 + 3u * s] = sm - 2.0f * v0;
            }
        }
        for (uint32_t j = 0; j < 256u; ++j) {
            blk[j] *= 0.0625f;
        }
    }
}

static inline void magi2_dequantize_row_qtip_2bit(
    const uint8_t * pk_row,
    const uint8_t * sr_row,
    float           sc_val,
    const float *   lut_1024x2,
    uint32_t        cols,
    float *         out_f32
) {
    const uint32_t nb = cols >> 2u;
    uint32_t prev_b = 0u;
    for (uint32_t j = 0; j < nb; ++j) {
        const uint32_t cur_b = pk_row[j];
        const uint32_t b_even = cur_b & 0x0Fu;
        const uint32_t b_odd  = (cur_b >> 4u) & 0x0Fu;
        const uint32_t p_even = prev_b & 0x0Fu;
        const uint32_t p_odd  = (prev_b >> 4u) & 0x0Fu;
        const uint32_t e_even = ((p_even & 0x03u) << 8u) | (p_odd << 4u) | b_even;
        const uint32_t e_odd  = ((p_odd  & 0x03u) << 8u) | (b_even << 4u) | b_odd;
        const float scale = magi2_fp8_e4m3_to_fp32(sr_row[(j * 4u) >> 6u]) * sc_val;
        out_f32[j * 4u + 0u] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(lut_1024x2[e_even * 2u + 0u] * scale));
        out_f32[j * 4u + 1u] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(lut_1024x2[e_even * 2u + 1u] * scale));
        out_f32[j * 4u + 2u] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(lut_1024x2[e_odd  * 2u + 0u] * scale));
        out_f32[j * 4u + 3u] = magi2_bf16_to_fp32(magi2_fp32_to_bf16(lut_1024x2[e_odd  * 2u + 1u] * scale));
        prev_b = cur_b;
    }
}

#ifdef __cplusplus
}
#endif
