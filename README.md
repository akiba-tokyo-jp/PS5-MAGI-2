# PS5-MAGI-2 — Dual-PlayStation 5 Native 482B Joint Audio-Video DiT Engine

**[日本語](#概要-japanese) | [English](#overview-english)**

---

## 概要 (Japanese)

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、Dual-PS5 RPC: `:8091`）は、Sand AI の **482B パラメータ（トークンあたり約 27B アクティブ）40層 音声・映像同時生成 Diffusion Transformer `sand-ai/MAGI-2`** を、1GbE LAN 上の **PlayStation 5 × 2台（Head ノード / Tail ノード）** でネイティブ分散推論するための Direct-Vulkan（RDNA 2 `gfx1013` Wave64）＋内蔵 Gen4 NVMe `O_DIRECT` ストリーミング実装です。

### アーキテクチャ特徴 (Extreme `TP=2` v5)
1. **全40層 50/50 Tensor Parallel + Sequence Parallel (`SP+TP`) 通信×MoE 重複パイプライン**:
   - **PS5 #1 Head (`TP0`, `<HEAD_PS5_IP>`, `:8090` / `:8091`)** と **PS5 #2 Tail (`TP1`, `<TAIL_PS5_IP>`, `:8090` / `:8091`)** の両方に全 40 層の正確に半分（Attention 24Q/6KV ヘッド、Dense MLP 半幅、Multi-Head MoE 8ヘッド/台）を配置し、2台の GPU（合計 `20.56 TFLOPS FP16`・`896 GB/s GDDR6`）と内蔵 Gen4 NVMe SSD（合計 `~11 GB/s`）を 100% 同時稼働。
   - **非対称 2パケット (`Reduce-Scatter` + `All-Gather`) `SP+TP` 重複**: `mHC`・`RMSNorm`・Euler 更新をトークン前半 `T_0` / 後半 `T_1` で Sequence Parallel 分割することで旧 `All-Reduce` の通信量を半減しつつ、1GbE LAN 転送の真裏で **8個中3個のルーティング MoE ヘッド（37.5%）のアンパック＆GEMM** を並列実行して通信待ちを隠蔽。
2. **DMD2 6ステップ蒸留 LoRA 事前融合 & `W4_INT8` + Hadamard `W3A8` 量子化**:
   - `magi2_dmd2_v3_4-6step_WIP_g0042` 蒸留 LoRA を変換時に FP32 で数学的に事前融合し、CFG 不要の **6ステップ Euler シフトサンプリング**（`video_shift=7.0`, `audio_shift=3.0`）を実現。
   - **GDDR6 常駐トランク（約 5.0 GiB/台）+ Direct-RAM MoE ヘッドキャッシュ（682 MiB/台）**: 16-bit `BF16` 4ストリーム `mHC` 残差（1パス 24-logit `mHC.pre` 融合射影）により Direct-RAM ワークスペースを `-910 MiB` 削減し、`<= 1.987 GiB` バンク制限・`<= 10.0 GiB` 上限内で MoE ヘッドを常駐ピン留め。
   - **常駐スレッドプール Gen4 NVMe `O_DIRECT` 非同期プリフェッチ + Unpack-Once `BM=128` ワイド GEMM**: 各エキスパートを Walsh-Hadamard 回転付き `W3A8`（3.25-bit）で保持し、アクティブエキスパートのみ GPU 上で `INT8` 展開後、`BM=128 × BN=64`（`12.125 KiB` LDS = `20 Wave64/WGP`）ハイブリッド `f16vec2 → FP32` GEMM で重み GDDR6 帯域を半減。
3. **対称 `32×32` 協調 Softmax FlashAttention + 出力ゲート重み付き `Spark` Sparse Attention**:
   - `20.25 KiB` LDS（`3 WG/WGP = 12 Wave64/WGP`）の対称 `BM_Q=32 × BN_KV=32` タイルと 8レーン `subgroupShuffleXor` 協調 Softmax により `v_exp_f32` を **21分の1**、`s_kv` LDS 読込を **8分の1** に削減。終盤ステップでは出力ゲートエネルギー重み付き `Spark` ブロック選択により精度劣化ゼロで KV ブロックを厳選。
4. **ホスト前後ブリッジ（SHA-256 プロンプトキャッシュ & 非同期並列映像・音声 VAE デコード）**:
   - 482B DiT 本体の 6ステップ推論ループは **100% PS5 × 2台のネイティブランタイム** で完結し、前段の `Qwen3.5-4B`（W4A8 + SHA-256 ディスクキャッシュ）テキスト埋め込みと後段の `MAGI-2-TurboVAED`（映像）× `EAR_VAE`（44.1 kHz ステレオ音声、CPU 並列デコード）を `tools/magi2_client_pipeline.py` から連携します。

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
