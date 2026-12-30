# PS5-MAGI-2 — Dual-PlayStation 5 Native 482B Joint Audio-Video DiT Engine

**[日本語](#概要-japanese) | [English](#overview-english)**

---

## 概要 (Japanese)

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、Dual-PS5 RPC: `:8091`）は、Sand AI の **482B パラメータ（トークンあたり約 27B アクティブ）40層 音声・映像同時生成 Diffusion Transformer `sand-ai/MAGI-2`** を、1GbE LAN 上の **PlayStation 5 × 2台（Head ノード / Tail ノード）** でネイティブ分散推論するための Direct-Vulkan（RDNA 2 `gfx1013` Wave64）＋内蔵 Gen4 NVMe `O_DIRECT` ストリーミング実装です。

### アーキテクチャ特徴
1. **非対称 20L + 20L Dual-PS5 パイプライン分割**:
   - **PS5 #1 Head (`<HEAD_PS5_IP>`, `:8090` / `:8091`)**: `PreAdapter` + Layers `0–1`（3モダリティ Dense SwiGLU7）+ Layers `2–19`（16ヘッド × 256エキスパート Multi-Head MoE）。
   - **PS5 #2 Tail (`<TAIL_PS5_IP>`, `:8091`)**: Layers `20–37`（Multi-Head MoE）+ Layers `38–39`（3モダリティ Dense SwiGLU7）+ `PostAdapter`（映像・音声同時速度場出力）。
2. **DMD2 6ステップ蒸留 LoRA 事前融合 & ハイブリッド量子化（1台あたり約 68 GiB）**:
   - `magi2_dmd2_v3_4-6step_WIP_g0042` 蒸留 LoRA を変換時に FP32 で数学的に事前融合し、CFG 不要の **6ステップ Euler シフトサンプリング**（`video_shift=7.0`, `audio_shift=3.0`）を実現。
   - **GDDR6 常駐トランク（`MG2TRK01`, 約 5.6 GiB/台）**: `Pre/PostAdapter`・4ストリーム `mHC`（Sinkhorn-20 二重確率行列混合）・`RMSNorm`・`sinks`・`linear_g`・MoE ルータは **無劣化 FP32/BF16**、Attention QKV/Proj・Dense MLP・Split/Merge・Shared/Modality エキスパートは **Wave64 0-LDS `IQ4_XS`（4.25-bit）** として `<= 1.987 GiB` 境界の Direct-RAM バンクに常駐。
   - **NVMe `O_DIRECT` ストリーミング MoE（`MG2MOE21`, 62.44 GiB/台）**: 各層 4,096 個のルーティングエキスパート（`W_gate_up [4096, 512]`, `W_down [512, 2048]`）を **`IQ2_XS`（2.31-bit）** に量子化。1エキスパートあたり **`909,312 B` ＝ 厳密に `222 × 4096 B` セクタ（パディング無駄 0 バイト）** に整列し、内蔵 Gen4 NVMe SSD からダブルバッファ `O_DIRECT` で並列プリフェッチします。
3. **1GbE LAN `Q8_0` / `Q4_0` 量子化 4ストリーム残差 RPC**:
   - 層19→層20境界の 4ストリーム `mHC` 残差 `[T, 4, 6144]`（`24,576` 次元）をデフォルト `Q8_0`（FP32比 **-73.4%**、数値一致 **`cos = 0.999973`**）または `Q4_0`（**-85.9%**）に圧縮し、`TCP_NODELAY` パイプラインで GPU 演算の裏に通信時間を隠蔽します。
4. **Phase 1 ホスト前後ブリッジ（`diffusers` / `flash_attn` 不要）**:
   - 482B DiT 本体の 6ステップ推論ループは **100% PS5 × 2台のネイティブランタイム** で完結し、前段のストリーミング `Qwen3.5-27B`（W4A8）テキスト埋め込みと後段のスタンドアロン `MAGI-2-TurboVAED`（映像）＋ `EAR_VAE`（44.1 kHz ステレオ音声）デコード・MP4合成を `tools/magi2_client_pipeline.py` から連携します。

### クイックスタート (Quickstart)

```bash
# 1. オフライン検証スイート実行 (分離契約・SPIR-V < 32 KiB・Dual-PS5 RPC 数値一致検証)
python3 -B -m unittest discover -s tests -v

# 2. モデルアセットの16並列ダウンロード (Git リポジトリ外の高速 NVMe へ保存)
python3 tools/download_magi2_assets.py --out-dir /path/to/magi2-models --moe-source w4a8 --workers 16

# 3. 6ステップ蒸留 DMD2 LoRA 事前融合 & Head/Tail ハイブリッド量子化パッキング (IQ4_XS + O_DIRECT IQ2_XS)
python3 tools/convert_magi2.py --models-dir /path/to/magi2-models --out-dir /path/to/magi2-packed

# 4. Wave64 SPIR-V シェーダ・ホストサーバー・PS5 静的 RADV 署名済み FSELF (PPSA99196/eboot.bin) ビルド
python3 tools/build_magi2_ps5_server.py --out /path/to/magi2-build

# 5. Head / Tail 両 PS5 用のステージングディレクトリ (/app0 + /data/magi2-runtime) 生成
python3 tools/stage_magi2_runtime.py \
  --stage-dir /path/to/magi2-stage \
  --build-dir /path/to/magi2-build \
  --converted-dir /path/to/magi2-packed \
  --tail-ip <TAIL_PS5_IP>

# 6. Dual-PS5 6ステップ音声・映像同時生成 (44.1 kHz ステレオ MP4 出力)
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "Dynamic 2D Japanese anime action scene with crisp sword clashes and dramatic orchestral score" \
  --out /path/to/output.mp4
```

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~27B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (`gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `4096`-byte aligned Gen4 NVMe `O_DIRECT` expert streaming.

### Repository Layout
- `config/` — Isolated Title `PPSA99196` configuration, memory safety floors (`>= 1,024 MiB` Direct / `>= 264 MiB` Flexible RAM), and exact MAGI-2 geometry (`magi2_geometry.json`).
- `native/shaders/` — RDNA 2 `gfx1013` Wave64 GLSL compute shaders (`mHC` Sinkhorn-20 + RMSNorm, 4-axis FourierRoPE + GQA FlashAttention with Sinks & Sigmoid Gate, `IQ4_XS` clamped `SwiGLU7` GEMM, and `IQ2_XS` 16-head Multi-Head MoE).
- `native/magi2/` — C++20 Dual-PS5 runtime (Head `:8090`/`:8091`, Tail `:8091`), Direct-Vulkan compute dispatcher, double-buffered `O_DIRECT` MoE streamer, and `Q4_0`/`Q8_0` 4-stream residual wire codec.
- `tools/` — C quantization core (`magi2_quantizers.c`), streaming shard-by-shard DMD2-fusing converter (`convert_magi2.py`), PS5 RADV SELF builder (`build_magi2_ps5_server.py`), runtime stager (`stage_magi2_runtime.py`), and Phase 1 host encoder/decoder bridge (`magi2_client_pipeline.py`).
- `tests/` — Offline `unittest` verification suite covering isolation invariants, SPIR-V compilation & `< 32 KiB` I-cache bounds, bit/numerical parity (`cos > 0.995`) against the upstream MAGI-2 PyTorch reference, and cross-build packaging checks.

### License
Source code in this repository is MIT-licensed (`LICENSE`). Upstream `sand-ai/MAGI-2` model weights and generated outputs are subject to the **Sand AI MAGI Model Community License Agreement v1.0** (Non-Commercial; see `NOTICE`).
