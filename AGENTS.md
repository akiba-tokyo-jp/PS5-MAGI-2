# PS5-MAGI-2 Native Development & Safety Contract (`AGENTS.md`)

This repository implements **`PS5-MAGI-2`** (`Title PPSA99196`), a native Dual-PlayStation 5 distributed Direct-Vulkan (`gfx1013` Wave64) + Gen4 NVMe `O_DIRECT` runtime for Sand AI's 482B-parameter joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`, ~28B active parameters/token, 40 layers).

## 1. Strict Sibling Title & Port Isolation

`PS5-MAGI-2` MUST remain 100% isolated from sibling PS5 titles (specifically `PS5-MuseGlimmer-1.5` / `PPSA99195`):

| Resource | `PS5-MuseGlimmer-1.5` (DO NOT TOUCH) | `PS5-MAGI-2` (This Repo) |
|---|---|---|
| Title ID | `PPSA99195` | `PPSA99196` |
| HTTP Control / API Port | `:8088` | `:8090` |
| Dual-PS5 Binary RPC Port | `:8089` | `:8091` |
| Runtime Directory | `/app0/glimmer15-runtime` | `/app0/magi2-runtime` & `/data/magi2-runtime` |
| Binary Magic Headers | `MGEMQ801` / `MGPXSSD1` / `MGD2` | `MG2TRK01` / `MG2MOE21` / `MG2STRP1` / `MG2Q` / `MG2R` |
| `RADV_PS5_PROFILE_CACHE_ID` | Glimmer-scoped digest | `c9a47e21b6084f3d91e52a70c48b19f6` |

Never edit, overwrite, or kill processes belonging to `PS5-MuseGlimmer-1.5`.

## 2. Canonical Dual-PS5 Topology (`SP + TP`, Full-40L `TP=2`)

- **Canonical Production Mode (`--parallel-mode tp2`)**:
  - All 40 layers (`0..39`) are sharded **50/50 across both PS5 consoles** (`TP0` Head + `TP1` Tail): each console owns `32/64` Q heads (`4/8` KV heads), `50%` of Dense/Shared/Modality MLP channels, and **`8/16` Routed MoE heads (`2,048` of `4,096` experts/layer)** across all 36 MoE layers (`layers 2..37`), while Sequence Parallelism (`SP + TP`) splits 16-bit `BF16` 4-stream `mHC` residuals across token halves `T_0` / `T_1`.
  - Trunk weights (`W4_INT8` + `FP32/BF16`, `~5.5 GiB` per PS5 in `TP=2`) stay resident in Direct-RAM banks; Routed MoE weights (`W3A8` + Hadamard `ConvRot-256`, `~96 GiB` per PS5) stream from internal Gen4 NVMe SSDs via Step-Start `Layer 2` prefetching (`/v1/magi2/warmup`) plus a `4+4` balanced per-head sequence-tracked streaming FIFO prefetcher (`enqueue` / `wait_seq`) into **4-slot rings (`moe_rings: 4`)**, backed by a lifetime-disjoint **3-bank MoE INT8 unpack arena (`moe_unpack_banks: 3`, `864 MiB × 3`, `4,242 MiB` = `4,448,124,928 B` compressed GPU workspace)**, **2-slot double-buffered `VulkanContext` (`submit_async()` ping-pong + `VK_QUERY_TYPE_TIMESTAMP` hardware GPU profiler)**, **8-core persistent `CpuParallelTeam` MoE bucketing**, **0-ULP GPU `PreAdapter` (`op_mode == 7`)**, **zero-reallocation multi-bank RAM-chunked long-video mode (`fast_workspace_tokens: 15360`, `max_sequence_tokens: 46272`, `Tc = 7,680`-row chunks across up to 4 boot UMA banks with Head-Outer single-NVMe-read/single-unpack MoE streaming for seam-free `10.0s` `640×352` = `28,782` tokens in `1,273.42s` up to `~16.0s` @ `640×352` / `~24.6s` @ `512×288` without SSD swap)**, and **PS5 RADV Onion WB `VK_MEMORY_PROPERTY_HOST_CACHED_BIT` separated `ws_wire_rx_` / `ws_wire_rx_ag_` wire & CPU-readback buffers** within PS5 RADV's `11.125 GiB` Vulkan UMA ceiling.
  - Wire synchronization defaults to `--wire-quant q4_hybrid` over **dedicated unidirectional 2-socket Full-Duplex TCP (`tx_fd_` + `rx_fd_` on `:8091`, `MAGI2_RPC_OPEN_RX_LANE`)** with **2-slot async ping-pong 6-chunk (`12.5% + 18.75%×2 + 25% + 12.5%×2` `Tr1 RS` with async `Heads 0..1` unpack overlap) and 4-chunk (`12.5% + 37.5% + 25% + 25%` slim-first `Tr2 RS`) streaming pre-send** (including single-CB execution of all 5 `Heads 3..7 (Own)` + `merge_w` + pre-unpacking `Layer l+1`'s `QKV`, `AttnProj`, and all 6 MoE trunk tensors inside `Tr2 RS`), **2-chunk async `RS_Sum` (`25%` immediate `AG` TX start)**, **`25% → 50% → 75% → 100%` 4-stage `Tr2 AG` (`wait_rx_bytes`) with symmetric `75% Split-KV` Online-Softmax** (and `Tr1 AG` 50% Chunk-0 MoE overlap), and **Quad-Block `UFP8-E5M3` `FWHT-32 NF3 (13.0 B/blk) -> NF4 (17.0 B/blk)` Video wire quantization** (while **Audio and Text suffix blocks ALWAYS use `Q8_0` `36.0 B/blk` across all steps and layers**), and also supports `q8_0`, `q4_0`, `bf16`, and `f32`. The client pipeline defaults to `--preset balanced` (**6 steps, 100% Exact Full-Attention and 100% full `Top-8` MoE across all 6 steps and 40 layers**, plus fused `RMSNorm+ConvRot-256` (`32,264 B`), 16-weight `dwordx4` `W3A8`/`W4_INT8` unpack (`30,932 B`), 4-WG/WGP conflict-free `s_kv` + 2-row merged `s_p4` + full-unrolled `Q @ K^T` & `P @ V` `v_pk_fma_f16` FlashAttention (`31,524 B`, `19.08s` = `8.01 TFLOPS/PS5`), `--fast-gemm` `BM=64 × BN=128` (`4×8` register-blocked, `2.67 FMA/LDS`, `28,612 B`) 256-elem `v_pk_fma_f16` with `!is_moe` `GROUP_Y=4` GL2 band swizzling + fused `merge_w + 3-Way` residual combine, persistent full-duplex RPC threads for zero-restart continuous clip generation, and `--compact-q4-scale --nf3-early-steps 6 --fast-edge-steps 5 --q8-landing-layers 0`, running in **`418.05s` / `6m 58.0s` = `1.742s/layer` avg** and **`1.728–1.745s/layer`** across Steps 1–5), while `--preset exact` (`--no-fast-gemm --no-compact-q4-scale --nf3-early-steps 0`) uses `BM=64 × BN=128` + 32-element FP32 flush (`32,184 B`, `80.07–82.96s` 1-step landing = `2.002–2.074s/layer`, verified `max_abs = 0.0` bit-identical to `v17 exact`, `v16 exact`, `v15 exact`, and `BM=128 exact` on 1-step 40L including zero-restart live revert after `balanced`). Per-request runtime flags in `MG2L` (`LoopRuntimeTradeoffFlags`: `--preset {exact,balanced,turbo}`, `--fast-gemm`/`--no-fast-gemm`, `--compact-q4-scale`/`--no-compact-q4-scale`, `--nf3-early-steps`, `--profile-kernels`, `--spark-steps`, `--video-early-topk`, `--video-early-steps`, `--fast-edge-steps`, `--q8-landing-layers`) can be toggled ON/OFF dynamically without restarting PS5 or re-packing weights.
- **Legacy Compatibility**:
  - Asymmetric `20+20` Pipeline Parallelism (`PP=2`, `MAGI2_ROLE_HEAD` `0..19` / `MAGI2_ROLE_TAIL` `20..39`) and legacy `IQ4_XS` / `IQ2_XS` / `QTIP_2BIT` weight formats remain supported for backward compatibility and unit-test coverage, but are **not** the active Dual-PS5 production topology.

## 3. PS5 Hardware, OS & Vulkan Invariants

1. **Memory & HTTP Safety Bounds**:
   - Preserve `>= 1,024 MiB` (`1,073,741,824 B`) free Direct RAM and `>= 264 MiB` (`276,824,064 B`) free Flexible RAM at all times.
   - Every Direct-RAM `VkDeviceMemory` / UMA bank suballocation MUST be `<= 1.987 GiB` (`2,133,525,504 B`).
   - Every child `pthread` on PS5 MUST specify an explicit `>= 8 MiB` stack (`Orbis` default is `64 KiB`).
   - HTTP `:8090` and Dual-PS5 RPC `:8091` MUST enforce bounded headers (`<= 16 KiB`) and bounded payloads (`Content-Length <= 128 MiB`, rejecting oversized bodies with HTTP `413 Payload Too Large` before allocation).
2. **No File-Backed Model `mmap` & `16 KiB` `O_DIRECT` DMA**:
   - All 36 Routed MoE expert bundles (`layers 2..37` on both `TP0` and `TP1`) are streamed via `16,384`-byte (`16 KiB` PS5 FreeBSD hardware page) aligned `QD=8` `O_DIRECT` `pread` directly into 4-slot mapped `VkDeviceMemory` rings (`moe_rings: 4`, `+8,192 B` `VkBuffer` lead-offset view, or 8-file `MG2STRP1` stripes) at `~2,365 MiB/s` (`~2.31 GiB/s`).
3. **RDNA 2 (`gfx1013`) Wave64 Compute Shaders (9 Pipelines `< 32 KiB`)**:
   - Every compiled `.spv` binary (all 9 shaders, including `ps5_magi2_v3_gemm_fast.comp`) MUST stay strictly `< 32,768 B` (`32 KiB` RDNA 2 SQC instruction cache ceiling) and validate cleanly with `spirv-val`.
   - Use standard Vulkan 1.2 / SPIR-V compute mechanisms supported by the shared PS5 RADV `cumulative-compute-gl2-cache` profile (no MFMA/WMMA or unadvertised desktop extensions).
4. **Non-Destructive Console Operations**:
   - Never invoke `kill`, `ptrace`, GPU reset, system reboot, firmware modification, Kraken, or AMPR/APR/PFS hardware bypasses.
   - Committed `config/development.json` MUST keep `console_operations_enabled`, `deployment_enabled`, `console_validation_enabled`, and `validation_deployment_enabled` set to `false`.
   - Live uploads or title launches on Head/Tail PS5 targets require explicit owner authorization and verifying zero active conflicting `eboot.bin` GPU titles first.
5. **Repository Hygiene**:
   - Do not add GitHub Actions workflows or CI pipelines, and never commit private LAN IPs or local host filesystem paths.
   - Keep all build artifacts, `.spv` outputs, SELF binaries, downloaded checkpoints, and packed `.mg2trk` / `.mg2moe` bundles outside the Git repository.
