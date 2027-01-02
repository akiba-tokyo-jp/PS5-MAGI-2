// SPDX-License-Identifier: MIT
// Isolated Binary Storage & Dual-PS5 Wire Protocol Format for PS5-MAGI-2
// (Title PPSA99196, HTTP :8090, Head<->Tail RPC :8091).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Isolated file & RPC magics (never overlap PPSA99195 / PS5-MuseGlimmer-1.5)
#define MAGI2_TRUNK_MAGIC_STR   "MG2TRK01"
#define MAGI2_MOE_MAGIC_STR     "MG2MOE21"
#define MAGI2_STRIPE_MAGIC_STR  "MG2STRP1"
#define MAGI2_RPC_REQ_MAGIC     0x5132474Du // "MG2Q" little-endian
#define MAGI2_RPC_RESP_MAGIC    0x5232474Du // "MG2R" little-endian

#define MAGI2_O_DIRECT_ALIGN    4096u
#define MAGI2_PS5_PAGE_ALIGN    16384u        // PS5 FreeBSD 16 KiB (0x4000) hardware O_DIRECT DMA page alignment
#define MAGI2_NUM_MOE_STRIPES   8u            // 8 independent stripe files/vnodes matching PS5's 8 physical Zen 2 cores
#define MAGI2_MAX_MOE_LAYERS    64u
#define MAGI2_MAX_BANK_BYTES    2133525504ull // <= 1.987 GiB PS5 Direct-RAM suballocation cap
#define MAGI2_MIN_DIRECT_FLOOR  1073741824ull // >= 1,024 MiB Direct RAM floor
#define MAGI2_MIN_FLEX_FLOOR    276824064ull  // >= 264 MiB Flexible RAM floor
#define MAGI2_MAX_SPIRV_BYTES   32768u        // < 32 KiB RDNA 2 SQC I-cache limit

// Tensor quantization type IDs
enum Magi2DType {
    MAGI2_DTYPE_F32       = 0,
    MAGI2_DTYPE_F16       = 1,
    MAGI2_DTYPE_BF16      = 2,
    MAGI2_DTYPE_Q4_0      = 3,
    MAGI2_DTYPE_Q8_0      = 4,
    MAGI2_DTYPE_IQ4_XS    = 5,
    MAGI2_DTYPE_IQ2_XS    = 6,
    MAGI2_DTYPE_QTIP_2BIT = 7, // Official QTIP TCQ 2-bit (L=10, S=64, V=2, R=2 + ConvRot-256)
    MAGI2_DTYPE_W3A8      = 8, // Atomic W3A8 3-bit integer-grid (2+1 bitplanes, FP8 E4M3 group-16, FP32 sc, 8-entry cb + ConvRot-256)
    MAGI2_DTYPE_W4_INT8   = 9, // v3 Trunk 4-bit integer-grid (4-bit nibbles, FP8 E4M3 group-16, FP32 sc, 16-entry cb + ConvRot-256)
    MAGI2_DTYPE_Q4_HYBRID = 10,// v7 Hybrid Wire Schedule: FWHT-32 Hadamard-NF4 (20 B/blk) on middle MoE layers (Steps 1..N-1) + exact Q8_0 (36 B/blk) on edge layers & final Step N
};

#define MAGI2_QTIP_LUT_FLOATS   2048u // [1024, 2] floats = 8,192 B per matrix (gate_up + down = 16,384 B)
#define MAGI2_QTIP_LUTS_BYTES   16384u
#define MAGI2_W3A8_CB_PAGE_BYTES 4096u // [gu_cb(8 floats) | dn_cb(8 floats) | zero pad] = 4,096 B page in .mg2moe
#define MAGI2_PLANAR_CB_BYTES   64u    // 64-byte aligned codebook header at offset 0 of planar W3A8 / W4_INT8 trunk tensors

// Pipeline roles
enum Magi2PipelineRole {
    MAGI2_ROLE_STANDALONE = 0,
    MAGI2_ROLE_HEAD       = 1, // PP=2 PreAdapter + Layers [0..19]
    MAGI2_ROLE_TAIL       = 2, // PP=2 Layers [20..39] + PostAdapter
    MAGI2_ROLE_TP0        = 3, // TP=2 Full-40L Tensor+Head-Parallel Rank 0 (HTTP coordinator + rank 0 shard)
    MAGI2_ROLE_TP1        = 4, // TP=2 Full-40L Tensor+Head-Parallel Rank 1 (RPC lockstep peer + rank 1 shard)
};

// Modalities matching upstream sand-ai/MAGI-2
enum Magi2Modality {
    MAGI2_MOD_VIDEO = 0,
    MAGI2_MOD_AUDIO = 1,
    MAGI2_MOD_TEXT  = 2,
    MAGI2_NUM_MODALITIES = 3,
};

#pragma pack(push, 1)

// 128-byte GDDR6-resident trunk header ("MG2TRK01")
typedef struct Magi2TrunkHeader {
    char     magic[8];            // "MG2TRK01"
    uint32_t version;             // 1
    uint32_t role;                // Magi2PipelineRole
    uint32_t num_layers_total;    // 40 (or mini-config count)
    uint32_t layer_start;         // 0 for Head, 20 for Tail
    uint32_t layer_end_inclusive; // 19 for Head, 39 for Tail
    uint32_t hidden_size;         // 6144
    uint32_t head_dim;            // 128
    uint32_t num_heads_q;         // 64
    uint32_t num_heads_kv;        // 8
    uint32_t num_streams;         // 4 (mHC)
    uint32_t intermediate_size;   // 16384 (dense layers)
    uint32_t split_merge_size;    // 8192
    uint32_t moe_num_heads;       // 16
    uint32_t moe_experts_per_head;// 256
    uint32_t moe_top_k;           // 8
    float    moe_route_scale;     // 5.16f
    uint32_t moe_expert_interm;   // 2048
    uint32_t shared_expert_interm;// 2048
    uint32_t modality_expert_interm;// 2048
    uint32_t video_in_channels;   // 48
    uint32_t audio_in_channels;   // 64
    uint32_t text_in_channels;    // 5120
    uint32_t num_tensors;         // count of Magi2TensorEntry records following header
    uint32_t num_banks;           // count of <= 1.987 GiB Direct-RAM banks
    uint64_t data_section_offset; // 4096-byte aligned start of raw tensor data
    uint64_t total_file_bytes;
    uint8_t  dmd2_lora_fused;     // 1 if 4-6 step DMD2 LoRA is pre-baked
    uint8_t  tp_degree;           // 0 or 1 = PP/Standalone, 2 = TP=2 full-40L parallel
    uint8_t  tp_rank;             // 0 or 1 when tp_degree == 2
    uint8_t  reserved[5];
} Magi2TrunkHeader;

// 128-byte tensor directory entry inside MG2TRK01
typedef struct Magi2TensorEntry {
    char     name[72];            // null-terminated upstream tensor name
    uint32_t dtype;               // Magi2DType
    uint32_t ndim;                // 1..3
    uint64_t shape[3];            // [d0, d1, d2], unused dims = 1
    uint32_t bank_index;          // Direct-RAM bank index (0..3), each bank <= 1.987 GiB
    uint32_t reserved_pad;        // 8-byte alignment padding -> exact 128 B record
    uint64_t file_offset;         // 64-byte aligned absolute offset in .mg2trk
    uint64_t byte_length;         // exact payload byte length
} Magi2TensorEntry;

// 4096-byte O_DIRECT per-layer MoE bundle header ("MG2MOE21")
// In full MAGI-2:
//   d_head = 512 (2 IQ2_XS superblocks = 148 B/row), f_expert = 2048 (8 IQ2_XS superblocks = 592 B/row)
//   gate_up [2*f, d] = 4096 * 148 = 606,208 B
//   down    [d, f]   =  512 * 592 = 303,104 B
//   expert_stride    = 909,312 B == exact 222 * 4096 B O_DIRECT sectors (0 padding bytes!)
typedef struct Magi2MoeBundleHeader {
    char     magic[8];            // "MG2MOE21"
    uint32_t version;             // 1
    uint32_t layer_index;         // 2..37
    uint32_t dtype;               // MAGI2_DTYPE_IQ2_XS (or MAGI2_DTYPE_IQ4_XS / F32 in mini fixtures)
    uint32_t num_heads;           // 16
    uint32_t experts_per_head;    // 256
    uint32_t total_experts;       // 4096
    uint32_t d_head;              // 512
    uint32_t expert_interm;       // 2048
    uint64_t gate_up_bytes;       // bytes of W_gate_up [2*expert_interm, d_head] per expert
    uint64_t down_bytes;          // bytes of W_down [d_head, expert_interm] per expert
    uint64_t expert_stride_bytes; // 4096-aligned stride per expert (909,312 B for full IQ2_XS)
    uint64_t experts_base_offset; // 4096 (start of expert 0)
    uint64_t total_file_bytes;    // 4096 + total_experts * expert_stride_bytes
    uint8_t  reserved[4016];      // pad header to exact 4096 B O_DIRECT page
} Magi2MoeBundleHeader;

// 16384-byte PS5 16 KiB-page O_DIRECT 8-way striped MoE store header ("MG2STRP1")
typedef struct Magi2MoeStripeHeader {
    char     magic[8];              // "MG2STRP1"
    uint32_t version;               // 1
    uint32_t stripe_index;          // 0..7
    uint32_t num_stripes;           // 8
    uint32_t dtype;                 // Magi2DType (e.g. MAGI2_DTYPE_W3A8)
    uint32_t num_layers_total;      // 40
    uint32_t num_heads_per_layer;   // 8 (TP=2) or 16 (PP=2)
    uint32_t experts_per_head;      // 256
    uint32_t total_head_ordinals;   // e.g. 36 * 8 = 288
    uint64_t expert_stride_bytes;   // 1,396,736 B for W3A8
    uint64_t raw_head_bytes;        // experts_per_head * expert_stride_bytes (357,564,416 B = 341.00 MiB)
    uint64_t slice_bytes;           // 16384-aligned per-stripe slice (44,695,552 B = 2,728 x 16 KiB)
    uint64_t data_base_offset;      // 16384
    uint64_t total_file_bytes;      // 16384 + total_head_ordinals * slice_bytes
    int32_t  layer_first_ordinal[MAGI2_MAX_MOE_LAYERS]; // -1 if non-MoE, else base head ordinal
    uint8_t  reserved[16384 - 80 - (4 * MAGI2_MAX_MOE_LAYERS)];
} Magi2MoeStripeHeader;

// Dual-PS5 Head <-> Tail / TP0 <-> TP1 Binary RPC Commands (:8091 TCP_NODELAY)
enum Magi2RpcCommand {
    MAGI2_RPC_PING_STATUS   = 1,
    MAGI2_RPC_INIT_SESSION  = 2, // Uploads static per-generation context (modality, perm, inv_perm, rope, valid)
    MAGI2_RPC_FORWARD_TAIL  = 3, // PP=2: Streams quantized [L, 4*hidden] after Layer 19 -> returns [L, out_dim] FP32 velocity
    MAGI2_RPC_CLOSE_SESSION = 4,
    MAGI2_RPC_TP_STEP       = 5, // TP=2: Lockstep 40-layer single step with full-duplex Ring All-Reduces
    MAGI2_RPC_TP_LOOP       = 6, // TP=2: Lockstep 40-layer N-step shifted Euler loop with full-duplex Ring All-Reduces
    MAGI2_RPC_OPEN_RX_LANE  = 7, // v12 A-1: Opens dedicated unidirectional Tail->Head TCP socket on :8091 (zero inpcb lock contention)
    MAGI2_RPC_WARMUP_IO     = 8, // v12 A-7: Pre-warms GPU workspace & Layer 2 Heads 0..2 NVMe DMA while host encodes cold prompt
};

typedef struct Magi2RpcReqHeader {
    uint32_t magic;               // MAGI2_RPC_REQ_MAGIC ("MG2Q")
    uint16_t cmd;                 // Magi2RpcCommand
    uint16_t wire_dtype;          // MAGI2_DTYPE_Q4_0 or MAGI2_DTYPE_Q8_0 or MAGI2_DTYPE_F32
    uint32_t session_id;
    uint32_t step_index;
    uint32_t seq_total;           // L (padded sequence rows)
    uint32_t seq_valid;           // valid active tokens
    uint32_t wide_hidden;         // num_streams * hidden_size (24576)
    uint32_t payload_bytes;
} Magi2RpcReqHeader;

typedef struct Magi2RpcRespHeader {
    uint32_t magic;               // MAGI2_RPC_RESP_MAGIC ("MG2R")
    uint16_t status;              // 0 = OK, non-zero = error
    uint16_t wire_dtype;          // MAGI2_DTYPE_F32 (or F16)
    uint32_t session_id;
    uint32_t step_index;
    uint32_t seq_total;           // L
    uint32_t out_channels;        // 64 (max(video_in_channels=48, audio_in_channels=64))
    uint32_t payload_bytes;
    uint32_t tail_compute_us;     // Tail GPU + NVMe O_DIRECT latency telemetry
} Magi2RpcRespHeader;

#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(Magi2TrunkHeader) == 128, "Magi2TrunkHeader must be 128 bytes");
static_assert(sizeof(Magi2TensorEntry) == 128, "Magi2TensorEntry must be 128 bytes");
static_assert(sizeof(Magi2MoeBundleHeader) == 4096, "Magi2MoeBundleHeader must be 4096 bytes");
static_assert(sizeof(Magi2MoeStripeHeader) == 16384, "Magi2MoeStripeHeader must be 16384 bytes");
static_assert(sizeof(Magi2RpcReqHeader) == 32, "Magi2RpcReqHeader must be 32 bytes");
static_assert(sizeof(Magi2RpcRespHeader) == 32, "Magi2RpcRespHeader must be 32 bytes");
#endif

#ifdef __cplusplus
}

namespace magi2 {

// v13 Runtime-Toggleable Loop Flags packed into MG2L `has_first_frame` uint32_t (100% backward-compatible: 0 = exact):
//   bit 0       : has_first_frame (I2V first-frame payload attached)
//   bit 1       : legacy enable_spark (all steps after 20% warmup)
//   bits 2..5   : spark_early_steps (0 = off; N = run Spark on early steps [0 .. N-1], Full-Attn on [N .. steps-1])
//   bits 6..9   : video_early_steps (0 = off; N = run Video-only Top-K pruning on early steps [0 .. N-1])
//   bits 10..13 : video_early_topk  (0 or >=8 = off; 2..7 = Video Top-K cap during video_early_steps)
//   bits 14..17 : fast_edge_steps   (0 = off; N = allow edge layers 0,1,38,39 to use q4_hybrid Video wire on steps [0 .. N-1])
//   bits 18..22 : q8_landing_cfg    (0 = default 10 tail layers; 1 + M = upgrade M tail layers [0..16] on final step)
//   bit 23      : use_fast_gemm     (1 = dispatch high-occupancy BM=64 + 256-elem v_pk_fma_f16 kPipeV3GemmFast)
//   bit 24      : profile_kernels   (1 = enable per-dispatch Vulkan GPU timestamp breakdown in /health)
//   bit 25      : compact_q4_scale  (1 = group 4x32 Video FWHT-NF4 blocks with UFP8-E5M3x4 scale = 17.0 B/blk, -15% 1GbE LAN wire traffic)
//   bits 26..29 : nf3_early_steps   (0 = off; N = use 13.0 B/blk Quad-UFP8 FWHT-32 NF3 Video wire on early steps [0 .. N-1])
struct LoopRuntimeTradeoffFlags {
    bool     has_first_frame   = false;
    bool     legacy_spark      = false;
    bool     use_fast_gemm     = false;
    bool     profile_kernels   = false;
    bool     compact_q4_scale  = false;
    uint32_t spark_early_steps = 0u;
    uint32_t video_early_steps = 0u;
    uint32_t video_early_topk  = 0u;
    uint32_t fast_edge_steps   = 0u;
    uint32_t q8_landing_tail   = 10u;
    uint32_t nf3_early_steps   = 0u;

    static LoopRuntimeTradeoffFlags decode(uint32_t raw) noexcept {
        LoopRuntimeTradeoffFlags f{};
        f.has_first_frame   = (raw & 1u) != 0u;
        f.legacy_spark      = (raw & 2u) != 0u;
        f.spark_early_steps = (raw >> 2u) & 0xFu;
        f.video_early_steps = (raw >> 6u) & 0xFu;
        f.video_early_topk  = (raw >> 10u) & 0xFu;
        f.fast_edge_steps   = (raw >> 14u) & 0xFu;
        const uint32_t q8_cfg = (raw >> 18u) & 0x1Fu;
        f.q8_landing_tail   = (q8_cfg > 0u) ? ((q8_cfg - 1u <= 16u) ? (q8_cfg - 1u) : 16u) : 10u;
        f.use_fast_gemm     = ((raw >> 23u) & 1u) != 0u;
        f.profile_kernels   = ((raw >> 24u) & 1u) != 0u;
        f.compact_q4_scale  = ((raw >> 25u) & 1u) != 0u;
        f.nf3_early_steps   = (raw >> 26u) & 0xFu;
        return f;
    }
};

} // namespace magi2
#endif
