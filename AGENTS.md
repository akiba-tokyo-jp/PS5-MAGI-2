# PS5-MAGI-2 Native Development & Safety Contract (`AGENTS.md`)

This repository implements **`PS5-MAGI-2`** (`Title PPSA99196`), a native Dual-PlayStation 5 distributed Direct-Vulkan (`gfx1013` Wave64) + Gen4 NVMe `O_DIRECT` runtime for Sand AI's 482B-parameter joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`, ~27B active parameters/token, 40 layers).

## 1. Strict Sibling Title & Port Isolation

`PS5-MAGI-2` MUST remain 100% isolated from sibling PS5 titles (specifically `PS5-MuseGlimmer-1.5` / `PPSA99195`):

| Resource | `PS5-MuseGlimmer-1.5` (DO NOT TOUCH) | `PS5-MAGI-2` (This Repo) |
|---|---|---|
| Title ID | `PPSA99195` | `PPSA99196` |
| HTTP Control / API Port | `:8088` | `:8090` |
| Dual-PS5 Binary RPC Port | `:8089` | `:8091` |
| Runtime Directory | `/app0/glimmer15-runtime` | `/app0/magi2-runtime` & `/data/magi2-runtime` |
| Binary Magic Headers | `MGEMQ801` / `MGPXSSD1` / `MGD2` | `MG2TRK01` / `MG2MOE21` / `MG2Q` / `MG2R` |
| `RADV_PS5_PROFILE_CACHE_ID` | Glimmer-scoped digest | `c9a47e21b6084f3d91e52a70c48b19f6` |

Never edit, overwrite, or kill processes belonging to `PS5-MuseGlimmer-1.5`.

## 2. PS5 Hardware, OS & Vulkan Invariants

1. **Memory Safety Floors**:
   - Preserve `>= 1,024 MiB` (`1,073,741,824 B`) free Direct RAM at all times.
   - Preserve `>= 264 MiB` (`276,824,064 B`) free Flexible RAM at all times.
   - Every Direct-RAM `VkDeviceMemory` / UMA bank suballocation MUST be `<= 1.987 GiB` (`2,133,525,504 B`). Resident `IQ4_XS` + `FP32/BF16` trunk weights (`~5.6 GiB` per PS5) are partitioned across up to 4 bounded Direct-RAM banks.
2. **No File-Backed Model `mmap`**:
   - All 36 Routed MoE expert banks (`layers 2..19` on Head `.70`, `layers 20..37` on Tail `.74`) are streamed via `4096`-byte aligned `O_DIRECT` `pread` into bounded double-buffered ring slots (`909,312 B` = exact `222 × 4096 B` sectors per `IQ2_XS` expert).
3. **RDNA 2 (`gfx1013`) Wave64 Compute Shaders**:
   - Every compiled `.spv` binary MUST stay strictly `< 32,768 B` (`32 KiB` RDNA 2 SQC instruction cache ceiling) and validate cleanly with `spirv-val`.
   - Use standard Vulkan 1.2 / SPIR-V compute mechanisms supported by the shared PS5 RADV `cumulative-compute-gl2-cache` profile (no MFMA/WMMA or unadvertised desktop extensions).
4. **Non-Destructive Console Operations**:
   - Never invoke `kill`, `ptrace`, GPU reset, system reboot, firmware modification, Kraken, or AMPR/APR/PFS hardware bypasses.
   - Committed `config/development.json` MUST keep `console_operations_enabled`, `deployment_enabled`, `console_validation_enabled`, and `validation_deployment_enabled` set to `false`.
   - Live uploads or title launches on Head/Tail PS5 targets require explicit owner authorization and verifying zero active conflicting `eboot.bin` GPU titles first.
5. **Repository Hygiene**:
   - Do not add GitHub Actions workflows or CI pipelines.
   - Keep all build artifacts, `.spv` outputs, SELF binaries, downloaded checkpoints, and packed `.mg2trk` / `.mg2moe` bundles outside the Git repository.
