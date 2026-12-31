# PS5-MAGI-2 — Dual-PlayStation 5 Native 482B Joint Audio-Video DiT Engine

**[日本語](#概要-japanese) | [English](#overview-english)**

---

## 概要 (Japanese)

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、Dual-PS5 RPC: `:8091`）は、Sand AI の **482B パラメータ（トークンあたり約 28B アクティブ）40層 音声・映像同時生成 Diffusion Transformer `sand-ai/MAGI-2`** を、1GbE LAN 上の **PlayStation 5 × 2台（`TP0` Head ノード / `TP1` Tail ノード）** でネイティブ分散推論するための C++20 + Direct-Vulkan（RDNA 2 `gfx1013` Wave64）＋内蔵 Gen4 NVMe `O_DIRECT` ストリーミング実装です。

### アーキテクチャ特徴 (Extreme `TP=2` v6)

1. **全40層 50/50 Tensor Parallel + Sequence Parallel (`SP+TP`) `6/8` ヘッド通信×MoE 重複パイプライン**:
   - **PS5 #1 Head (`TP0`, `<HEAD_PS5_IP>`, `:8090` / `:8091`)** と **PS5 #2 Tail (`TP1`, `<TAIL_PS5_IP>`, `:8090` / `:8091`)** の両方に全 40 層の正確に半分（Attention `24Q / 6KV` ヘッド、Dense MLP 半幅、Multi-Head MoE `8` ヘッド/台 × `256` エキスパート）を配置し、2台の GPU（合計 `20.56 TFLOPS FP16`・`896 GB/s GDDR6`）と内蔵 Gen4 NVMe SSD を常時 100% 同時稼働します（レガシー `20L + 20L` パイプライン並列 `--parallel-mode pp2` も互換維持）。
   - **非対称 2パケット (`Reduce-Scatter` + `All-Gather`) `SP+TP` × `6/8` MoE ヘッド重複 (`3 + 2 + 3`)**: 4ストリーム `mHC`・`RMSNorm`・Euler 更新をトークン前半 `T_0` / 後半 `T_1` で Sequence Parallel 分割して通信量を半減しつつ、3バッファ MoE メタデータとゼロアロケーション O(N) 2パス計数ソートにより、1GbE LAN 全二重転送の真裏で **8個中6個のルーティング MoE ヘッド（75.0%：`Tr1 AG` 裏で Heads 0..2、`Tr2 RS` 裏で Heads 5..7）** を並列実行します。
2. **PS5 `16 KiB` ページ境界 `QD=8` ゼロコピー `O_DIRECT` NVMe ストリーミング (`2.37 GiB/s`) & 3リング連続先読み**:
   - **再書込ゼロ `16 KiB` 境界 `O_DIRECT` Lead-Offset DMA**: PS5 FreeBSD カーネルの `16,384 B` ページ境界 `O_DIRECT` 要件に対し、既存の `.mg2moe`（`head_bytes = 357,564,416 B = 21,824 × 16,384 B`・先頭 `8,192 B`）から `16 KiB` 境界で直接 `VkDeviceMemory` へ 8コア `QD=8` ゼロコピー DMA し、`VkBuffer` 記述子側で `+8,192 B` オフセット参照（オプションの 8ファイル分割 `MG2STRP1` ストライプストアも内蔵）。実機コールドリード実効帯域を **`~615 MiB/s → 2,365.6 MiB/s`（`3.85×`）** へ引き上げ、3スロットリング（`gpu_moe_ring_[3]`）による 2ヘッド先読み＋層間 `Tr2 AG` 裏先読みで NVMe 読込時間（約 `41s/step`）を GPU 演算裏に完全隠蔽します。
   - **DMD2 6ステップ蒸留 LoRA 事前融合 & `W4_INT8` + Hadamard `W3A8` + `BF16 mHC`**: `magi2_dmd2_v3_4-6step_WIP_g0042` を FP32 事前融合して CFG 不要の 6ステップシフト Euler サンプリングを実現。`BF16` 4ストリーム `mHC` 残差と Direct-RAM MoE キャッシュ（`682 MiB`/台）を PS5 安全メモリフロア（`<= 1.987 GiB`/バンク）内に収め、`uvec4`/`uvec2` + `ds_read_b64` 化した `BM=128 × BN=64` ワイド GEMM で駆動します。
3. **`BM_Q=64 × BN_KV=32` レジスタタイル (`ds_read_b64` + `uvec4`) FlashAttention + `Spark` Sparse Attention**:
   - 全 8 本の Wave64 シェーダを `spirv-opt -O` SSA レジスタ昇格込みで RDNA 2 `32 KiB` SQC 命令キャッシュ上限未満（`< 32,768 B`）に維持しつつ、`BM_Q=64 × BN_KV=32` タイル（`30.75 KiB` LDS = `8 Wave64/WGP`）、`128-bit uvec4` グローバル転送、`64-bit f16vec4 (ds_read_b64)` による `2×4` `Q@K^T` / `4×2` `P@V` レジスタタイリングへ刷新し、**FlashAttention 単体を約 `3.9×` 高速化（Full-Attn `~72.0s → ~18.4s`、`Spark` `~28.8s → ~8.5s`）**。
   - ウォームアップ後の中間層ではライブ出力ゲート重み付き `Spark` KV ブロック選択により、エッジ層・音声・テキスト・Attention Sinks を 100% 厳密維持したまま無劣化で演算量を削減します。
4. **スタンドアロン ホスト前後ブリッジ（`diffusers` / `flash_attn` 不要）**:
   - 482B DiT 本体の 6ステップ推論ループは **100% PS5 × 2台のネイティブランタイム** で完結。前段の層別ストリーミング `Qwen3.5-27B`（W4A8 + SHA-256 プロンプト特徴キャッシュ）と、後段の `MAGI-2-TurboVAED`（映像）× `EAR_VAE`（44.1 kHz ステレオ音声、推論裏プリロード＆CPU/GPU 並列デコード）を `tools/magi2_client_pipeline.py` から連携します。

### 実機ベンチマーク推移（`640×352`・`5.0秒`・`12.5 fps`・`6 steps`・`15,273 tokens`・44.1 kHz ステレオ音声付）

| 世代 | 構成概要 | `Spark` Step 1層秒数 | Full-Attn Step 1層秒数 | PS5 × 2台 6step 合計 | ホスト前後処理（Prompt + 映像/音声 VAE） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v2.1** | `20L+20L PP`, `IQ4_XS` Trunk + `IQ2_XS` MoE | `73.88s / layer` | `73.88s / layer` | `4h 55m 30s` (`17,730s`) | `~8m 50s` |
| **v3** | 全40層 `TP=2`, `W4_INT8` + `W3A8` Unpack-Once | `10.17s / layer` | `10.17s / layer` | `40m 41.6s` (`2,441.6s`) | `~8m 50s` |
| **v4** | 非同期 4パケット Ring All-Reduce + `Spark` | `4.85s / layer` | `5.91s / layer` | `20m 53.7s` (`1,253.7s`) | `~8m 50s` |
| **v5** | `SP+TP` 2パケット×`3/8` MoE 重複 + `BM=128` GEMM + `BF16 mHC` | `4.80s / layer` (`192.15s/step`) | `5.88s / layer` (`235.34s/step`) | `20m 47.2s` (`1,247.2s`) | 初回 `1m 28.7s` / キャッシュ時 `11.5s` |
| **v6** | **`16 KiB O_DIRECT` (`2.37 GiB/s`) + 3-Ring 先読み + `64×32 ds_read_b64` FlashAttn + `6/8` MoE 重複** | **`4.01s / layer`** (`160.47s/step`) | **`4.14–4.26s / layer`** (`165.4–170.5s/step`) | **`16m 18.0s`** (`977.99s`, **v2.1比 `18.1×`**) | 初回 **`1m 28.7s`** / キャッシュ時 **`11.0s`** |

> Full-Attention 基準（v3）に対する v6 出力潜在テンソル一致度: **`video_cos = 0.9613`** / **`audio_cos = 0.9984`**（v5 比: `video_cos = 0.9713` / `audio_cos = 0.9953`）。

### クイックスタート (Quickstart)

```bash
# 1. 検証スイート実行 (分離契約・全8シェーダ SPIR-V < 32 KiB・Vulkan GPU TP=2 SP+TP 重複パリティ検証)
python3 -B -m unittest discover -s tests -v

# 2. モデルアセットの並列ダウンロード (Git リポジトリ外の高速ストレージへ保存)
python3 tools/download_magi2_assets.py \
  --out-dir /path/to/magi2-models \
  --moe-source w3a8 \
  --workers 16

# 3. 6ステップ蒸留 DMD2 LoRA 事前融合 & TP=2 (全40層 50/50 分割) W4_INT8 + W3A8 パッキング
python3 tools/convert_magi2.py \
  --models-dir /path/to/magi2-models \
  --out-dir /path/to/magi2-packed-w3a8 \
  --trunk-dtype w4_int8 \
  --moe-source w3a8 \
  --parallel-mode tp2

# 4. Wave64 SPIR-V シェーダ・ホスト検証サーバー・PS5 静的 RADV 署名済み FSELF (PPSA99196/eboot.bin) ビルド
python3 tools/build_magi2_ps5_server.py --out /path/to/magi2-build

# 5. Head (TP0) / Tail (TP1) 両 PS5 用のステージングディレクトリ生成
python3 tools/stage_magi2_runtime.py \
  --stage-dir /path/to/magi2-stage \
  --build-dir /path/to/magi2-build \
  --converted-dir /path/to/magi2-packed-w3a8 \
  --tail-ip <TAIL_PS5_IP> \
  --wire-quant q8_0

# 6. Dual-PS5 6ステップ音声・映像同時生成 (640x352・5.0秒・12.5fps・44.1 kHz ステレオ MP4 出力)
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 --steps 6 \
  --wire-quant q8_0 --host-device auto \
  --out /path/to/output.mp4
```

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~28B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (`gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `16 KiB`-page aligned `QD=8` zero-copy Gen4 NVMe `O_DIRECT` expert streaming (`2.37 GiB/s` measured on-console).

### Key Highlights (Extreme `TP=2` v6)

- **40-Layer 50/50 Tensor Parallel + Sequence Parallel (`SP+TP`) `6/8`-Head MoE-Overlapped Pipeline**:
  Both PS5 consoles (`TP0` Head & `TP1` Tail) execute half of every single layer (`24Q / 6KV` attention heads, half-width Dense `SwiGLU7` MLP, and `8` of `16` Multi-Head MoE heads × `256` experts per console). Asymmetric 2-packet (`Reduce-Scatter` + `All-Gather`) `Q8_0`/`Q4_0` full-duplex transitions shard 4-stream `mHC` + `RMSNorm` across token halves `T_0` / `T_1`, halving LAN wire volume while triple-buffered MoE metadata and an O(N) 2-pass flat counting-sort tile builder overlap **6 of 8 routed MoE heads (`3 + 2 + 3` = 75.0%)** directly behind 1GbE transfers.
- **Zero-Rewrite `16 KiB`-Page `QD=8` `O_DIRECT` NVMe DMA (`2,365.6 MiB/s`) & 3-Ring Continuous Prefetch**:
  Satisfies PS5 FreeBSD's `16,384`-byte VM page `O_DIRECT` alignment directly on existing `.mg2moe` bundles (`head_bytes = 357,564,416 B = 21,824 × 16,384 B`) via zero-copy `QD=8` DMA straight into `VkDeviceMemory` with a `+8,192 B` `VkBuffer` descriptor lead-in offset (plus optional 8-file `MG2STRP1` striped storage), lifting cold PS5 NVMe throughput **`3.85×` (`~615 → 2,365.6 MiB/s`)**. A 3-slot ring (`gpu_moe_ring_[3]`) with 2-head lookahead and cross-layer `Tr2 AG` prefetch hides the entire `~41s/step` NVMe transfer behind GPU compute.
- **Pre-Fused 6-Step DMD2 LoRA + `W4_INT8` Trunk + Hadamard `W3A8` MoE + `uvec4`/`ds_read_b64` `BM=128` GEMM**:
  Mathematically pre-fuses `magi2_dmd2_v3_4-6step_WIP_g0042` in FP32 for CFG-free 6-step shifted Euler denoising (`video_shift=7.0`, `audio_shift=3.0`). Packed 16-bit `BF16` 4-stream residuals save `910 MiB` of Direct-RAM, pinning `682 MiB` of hot MoE heads alongside the `~5.5 GiB` resident trunk within strict PS5 memory floors (`<= 1.987 GiB` per bank), driven by `uvec4`/`uvec2` + `ds_read_b64` `BM=128 × BN=64` hybrid `f16vec2 → FP32` wide-row GEMM.
- **`BM_Q=64 × BN_KV=32` Register-Tiled (`ds_read_b64` + `uvec4`) FlashAttention + Output-Gate-Weighted `Spark`**:
  Upgrades GQA shared-KV FlashAttention to a `BM_Q=64 × BN_KV=32` tile (`30.75 KiB` LDS = `8 Wave64/WGP`) with `128-bit uvec4` global transfers, `64-bit f16vec4` (`ds_read_b64`) `2×4` `Q@K^T` / `4×2` `P@V` register tiling, 8-lane cooperative Softmax, and `spirv-opt -O` SSA promotion—accelerating FlashAttention Pass 1 by **`~3.9×` (`~72.0s → ~18.4s` Full-Attn, `~28.8s → ~8.5s` `Spark`)** while preserving `video_cos = 0.9613` and `audio_cos = 0.9984` vs the full-attention baseline.
- **Zero-Dependency Host Encoder/Decoder Bridge**:
  Layer-streamed `Qwen3.5-27B` W4A8 prompt encoding with deterministic SHA-256 disk caching (`< 1 ms` cache hit) plus background-preloaded concurrent `MAGI-2-TurboVAED` (video) and `EAR_VAE` (44.1 kHz stereo audio) decoding (`11.0s` total decode + MP4 mux).

### Dual-PS5 Benchmark Evolution (`640×352` · `5.0s` · `12.5 fps` · `6 steps` · `15,273 tokens` · 44.1 kHz Stereo Audio)

| Generation | Architecture | Per-Layer (`Spark` Steps 3–6) | Per-Layer (Full-Attn Steps 1–2) | 6-Step Dual-PS5 Total | Host Pre/Post (Prompt + A/V VAE) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v2.1** | `20L+20L PP`, `IQ4_XS` + `IQ2_XS` | `73.88s / layer` | `73.88s / layer` | `4h 55m 30s` (`17,730s`) | `~8m 50s` |
| **v3** | `40L TP=2`, `W4_INT8` + `W3A8` Unpack-Once | `10.17s / layer` | `10.17s / layer` | `40m 41.6s` (`2,441.6s`) | `~8m 50s` |
| **v4** | Async 4-Packet Ring All-Reduce + `Spark` | `4.85s / layer` | `5.91s / layer` | `20m 53.7s` (`1,253.7s`) | `~8m 50s` |
| **v5** | `SP+TP` 2-Packet × `3/8` MoE Overlap + `BM=128` GEMM + `BF16 mHC` | `4.80s / layer` (`192.15s/step`) | `5.88s / layer` (`235.34s/step`) | `20m 47.2s` (`1,247.2s`) | `1m 28.7s` cold / `11.5s` cached |
| **v6** | **`16 KiB O_DIRECT` (`2.37 GiB/s`) + 3-Ring Prefetch + `64×32 ds_read_b64` FlashAttn + `6/8` MoE Overlap** | **`4.01s / layer`** (`160.47s/step`) | **`4.14–4.26s / layer`** (`165.4–170.5s/step`) | **`16m 18.0s`** (`977.99s`, **`18.1×` vs v2.1**) | **`1m 28.7s`** cold / **`11.0s`** cached |

### Repository Layout

- `config/` — Isolated Title `PPSA99196` configuration (`:8090` HTTP / `:8091` RPC), committed console-ops safety flags (`development.json`), memory safety floors (`>= 1,024 MiB` Direct / `>= 264 MiB` Flexible RAM), and exact MAGI-2 geometry (`magi2_geometry.json`).
- `native/shaders/` — 8 RDNA 2 `gfx1013` Wave64 GLSL compute shaders, all `spirv-opt -O` optimized and verified `< 32,768 B` SQC I-cache ceiling:
  - `ps5_magi2_v3_gemm.comp` — `BM=128 × BN=64` (`SwiGLU7=32`) `uvec4`/`uvec2` + `ds_read_b64` wide-row hybrid `f16vec2 → FP32` trunk & MoE GEMM (`31,876 B`).
  - `ps5_magi2_v3_flash_attn.comp` — Modality QK-RMSNorm + 4-axis FourierRoPE + `BM_Q=64 × BN_KV=32` `uvec4`/`ds_read_b64` `4×2` register-tiled 8-lane cooperative-Softmax GQA FP16 FlashAttention (`26,624 B`).
  - `ps5_magi2_rmsnorm_mhc.comp` — 16-bit `BF16` / FP32 4-stream `mHC` (1-pass 24-logit fused `mHC.pre` + Sinkhorn-20 `mHC.post`) & modality `RMSNorm` (`25,048 B`).
  - `ps5_magi2_v3_unpack_rot.comp` — Unpack-Once `W3A8`/`W4_INT8` → `INT8`, Wave64 Walsh-Hadamard `ConvRot-256`, GPU Router Top-K, `BF16` MoE Pre-Gather & Slot Gather-Sum (`20,248 B`).
  - `ps5_magi2_v3_tp_comm.comp` — Aligned `Q8_0`/`Q4_0` `SP+TP` `Reduce-Scatter`/`All-Gather` wire codec, `BF16` `PostAdapter` unsort+norm, and `BM_Q=64` output-gate-weighted `Spark` block selector (`22,776 B`).
  - `ps5_magi2_rope_sink_gqa.comp`, `ps5_magi2_swiglu7_iq4.comp`, `ps5_magi2_moe_iq2.comp` — Legacy v2.1 `IQ4_XS` / `IQ2_XS` / `QTIP` compatibility shaders.
- `native/magi2/` — C++20 Dual-PS5 runtime (`main.cpp`, `magi2_engine.hpp`, `magi2_vulkan_backend.hpp`, `magi2_direct_io.hpp` `16 KiB`-page `QD=8` zero-copy `O_DIRECT` NVMe reader, 3-ring async prefetcher & optional 8-way `MG2STRP1` stripe store, `magi2_dual_rpc.hpp` asymmetric full-duplex `SP+TP` RPC, `magi2_format.h`, `magi2_quants.h`).
- `tools/` — C quantization core (`magi2_quantizers.c`), resumable parallel downloader (`download_magi2_assets.py`), streaming DMD2-fusing `PP=2`/`TP=2` packer (`convert_magi2.py`), PS5 static-RADV FSELF builder (`build_magi2_ps5_server.py`), runtime stager (`stage_magi2_runtime.py`), standalone `MAGI-2-TurboVAED` (`turbo_vaed_standalone.py`) & 44.1 kHz stereo `EAR_VAE` (`ear_vae_standalone.py`), and end-to-end client pipeline (`magi2_client_pipeline.py`).
- `tests/` — 8-test `unittest` suite (`test_ps5_magi2.py`) validating isolation & memory contracts, all 8 Wave64 SPIR-V shaders `< 32 KiB`, quantizer fidelity, live Dual-Process RPC & Vulkan GPU `TP=2` (`SP+TP` MoE-overlapped `Q8_0` & lossless `BF16`) numerical parity (`cos > 0.999`) against the upstream MAGI-2 PyTorch reference.

### License

Source code in this repository is MIT-licensed (`LICENSE`). Upstream `sand-ai/MAGI-2` model weights and generated outputs are subject to the **Sand AI MAGI Model Community License Agreement v1.0** (Non-Commercial; see `NOTICE`).
