# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる専用推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC 側はテキストエンコードと最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB という限られた統合メモリと 1GbE LAN 環境のなかで実用的な速度を引き出すため、PS5 の RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に使い切る設計になっています。

---

## 実機での生成速度（現行版）

標準ベンチマーク条件（解像度 **`640×352`**・長さ **`5.0秒`**・**`12.5 fps`**・**`6ステップ`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**）における、PS5 × 2台の実測値は以下のとおりです。

| 項目 | 実測値 | 備考 |
| :--- | :--- | :--- |
| **PS5 × 2台 推論時間（6ステップ合計）** | **`16分18.0秒`**（`977.99秒`） | 初期構成（約4時間55分）から **約 18.1倍** に高速化 |
| **1レイヤーあたりの処理時間（`Spark` 時）** | **`4.01秒 / レイヤー`** | Steps 3〜6（1ステップあたり約 `160.5秒`） |
| **1レイヤーあたりの処理時間（Full-Attention 時）** | **`4.14〜4.26秒 / レイヤー`** | Steps 1〜2（1ステップあたり `165.4〜170.5秒`） |
| **PS5 内蔵 NVMe SSD 実測読込速度** | **`約 2,365 MiB/s`**（`2.37 GiB/s`） | 全36層 MoE バンドルを 16KiB 境界 `O_DIRECT` でゼロコピー転送 |
| **ホスト前後処理（テキスト特徴抽出＋映像・音声デコード）** | **キャッシュ時 `11.0秒`**（初回 `1分28.7秒`） | プロンプトキャッシュ＋GPU/CPU 並列 VAE デコード＋MP4 結合 |
| **出力精度（Full-Attention 基準とのコサイン類似度）** | **映像 `0.9613` ／ 音声 `0.9984`** | 量子化・スパース化後も基準出力と高い一致度を維持 |

---

## 主な仕組みと改修内容

初期のパイプライン分割構成から現行版に至るまでに積み重ねた、主な設計と高速化のポイントです。

### 1. 全40層の 50/50 並列分割と、LAN 通信裏への計算オーバーラップ
前半20層と後半20層を別々の PS5 に分けて順番待ちする方式ではなく、**全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置する Tensor Parallel 構成**を採っています。これにより、2台の GPU（合計 `20.56 TFLOPS FP16`・`896 GB/s GDDR6`）と 2台の内蔵 SSD が最初から最後まで同時にフル稼働します。

さらに、4ストリーム残差（`mHC`）と正規化処理をトークン前半・後半で分担する **Sequence Parallel（`SP + TP`）** を組み合わせることで、1GbE LAN 上の `Q8_0` / `Q4_0` 通信量を半減させました。加えて、全二重 LAN 通信（`Reduce-Scatter` / `All-Gather`）を行っている待ち時間の裏で **8ヘッド中6ヘッド（75%）のルーティング MoE 計算を同時進行** させることで、ネットワーク転送の待ち時間をほぼ隠蔽しています。

### 2. PS5 の 16KiB ページ境界に合わせたゼロコピー `O_DIRECT` SSD ストリーミング
1台あたり約 96 GiB ある MoE エキスパート重みは PS5 のメモリに常駐できないため、内蔵 Gen4 NVMe SSD から毎ステップ読み出す必要があります。PS5（FreeBSD ベース）のハードウェア `O_DIRECT` は `16,384 バイト（16 KiB）` 境界が必須となるため、通常の 4KiB 単位の読み込みでは OS のバッファキャッシュ経由にフォールバックし、実効速度が約 `615 MiB/s` で頭打ちになっていました。

現行版では、既存の `.mg2moe` バンドルの 1ヘッド分（`357,564,416 B`）が厳密に `16 KiB` の整数倍である性質を活かし、**ファイルを再構築することなく `16 KiB` 境界で GPU 可視メモリ（`VkDeviceMemory`）へ全8コア並列（`QD=8`）のゼロコピー DMA を行い、Vulkan バッファ記述子側で `+8,192 B` オフセット参照する仕組み**を実装しています（8ファイル分割ストライプ形式 `MG2STRP1` もサポート）。

これにより PS5 実機でのコールドリード速度が **約 `615 MiB/s` → 約 `2,365 MiB/s`（約 3.85倍）** に跳ね上がり、さらに **3スロットのリングバッファによる連続先読み**（2ヘッド先読み＋通信裏での次レイヤー先頭3ヘッド先読み）と組み合わせることで、1ステップ約41秒分の SSD 読み込みをすべて GPU 演算の裏へ隠蔽しました。

### 3. RDNA 2 Wave64 専用シェーダ最適化（FlashAttention 約3.9倍高速化・ワイド GEMM）
PS5 の RDNA 2 GPU（`gfx1013`）の特性に合わせ、8種類すべてのコンピュートシェーダを **`32 KiB` の命令キャッシュ（SQC I-cache）上限未満**に収めた Wave64 専用シェーダ（`spirv-opt -O` によるレジスタ昇格済）として実装しています。

* **レジスタタイル化 GQA FlashAttention**：タイルサイズを `BM_Q=64 × BN_KV=32`（`30.75 KiB` LDS）へ拡大し、グローバルメモリの 128bit ベクトル転送（`uvec4`）、64bit LDS 読み出し（`ds_read_b64`）による `2×4` / `4×2` レジスタタイリング、8レーン協調 Softmax を導入したことで、**FlashAttention 単体の処理時間を約 72秒 → 約 18.4秒（`Spark` 時は約 28.8秒 → 約 8.5秒、約 3.9倍）** に短縮しました。
* **出力ゲート重み付き `Spark` スパース Attention**：ウォームアップ後のステップ（中間36層）では、出力ゲートのエネルギー寄与度が高い重要 KV ブロックと近傍ウィンドウのみを選択して計算します。先頭・末尾層や音声・テキストトークン、Attention Sinks は 100% 厳密に保持するため、画質や音質を損なわずに計算量を削減できます。
* **`128×64` ワイドタイル GEMM & O(N) バケット構築**：トランクおよび MoE の行列積を `BM=128 × BN=64`（SwiGLU7 融合時は `128×32`）のワイドタイルとハイブリッド累積（32要素単位の `f16vec2` 積和 → 外側ループで FP32 加算）で実行し、重みの GDDR6 読み込み帯域を半減させています。CPU 側の MoE タイル構築もヒープ確保ゼロの 2パス計数ソート（1ヘッド 0.12ms 未満）へ置き換えました。

### 4. 6ステップ蒸留 LoRA の事前融合と省メモリ量子化設計
* **DMD2 蒸留 LoRA 事前融合**：`magi2_dmd2_v3_4-6step_WIP_g0042` をモデル変換時に FP32 で数学的に事前融合しており、CFG（2倍計算）不要の 6ステップ・シフト Euler サンプリング（`video_shift=7.0`, `audio_shift=3.0`）で高品質な映像と効果音を生成します。
* **ハイブリッド量子化と PS5 メモリ保護**：常駐トランク重み（約 5.5 GiB/台）には `W4_INT8`、ストリーミング MoE 重みにはアダマール回転付き `W3A8`（3.25-bit）を使用し、アクティブなエキスパートだけを GPU 上で 1回だけ `INT8` に展開して使い回します。4ストリーム残差を 16-bit `BF16` 化することで約 `910 MiB` のワークスペースを節約し、PS5 の `<= 1.987 GiB`/バンク制限と OS メモリ安全フロアを守ったまま、使用頻度の高い MoE ヘッド（`682 MiB`/台）を Direct-RAM 上にキャッシュしています。

### 5. 外部フレームワーク不要の軽量ホストブリッジ
ホスト PC 側のクライアント（`tools/magi2_client_pipeline.py`）は `diffusers` や `flash_attn` に依存しないスタンドアロン構成です。
層別ストリーミング実行の `Qwen3.5-27B`（W4A8）には SHA-256 プロンプト特徴キャッシュを備え（2回目以降は 1ms 未満）、さらに PS5 が推論している裏で音声 VAE を CPU 側にプリロードし、推論完了と同時に映像（`MAGI-2-TurboVAED`）と 44.1 kHz ステレオ音声（`EAR_VAE`）を GPU / CPU 並列でデコードすることで、前後処理全体を約 11秒に短縮しています。

---

## 高速化の推移（同条件ベンチマーク比較）

すべて同一条件（`640×352`・`5.0秒`・`12.5 fps`・`6ステップ`・`seed 42`・44.1 kHz ステレオ音声付）での実機計測結果です。

| 段階 | 主な改修内容 | `Spark` 1層秒数 | Full-Attn 1層秒数 | PS5 × 2台 6step 合計 | ホスト前後処理 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **初期構成 (v2.1)** | `20層+20層` パイプライン分割、`IQ4_XS` + `IQ2_XS` | `73.88秒` | `73.88秒` | `4時間55分30秒` (`17,730s`) | 約 `8分50秒` |
| **TP=2 刷新 (v3)** | 全40層 `TP=2` 分散、`W4_INT8` + `W3A8` Unpack-Once 化 | `10.17秒` | `10.17秒` | `40分41.6秒` (`2,441.6s`) | 約 `8分50秒` |
| **通信非同期化 (v4)** | 全二重 Ring All-Reduce、協調 Softmax、`Spark` 導入 | `4.85秒` | `5.91秒` | `20分53.7秒` (`1,253.7s`) | 約 `8分50秒` |
| **SP+TP 統合 (v5)** | `SP+TP` 2パケット×MoE 重複、`BM=128` GEMM、`BF16 mHC`、並列 VAE | `4.80秒` | `5.88秒` | `20分47.2秒` (`1,247.2s`) | `11.5秒` (キャッシュ時) |
| **現行版 (v6)** | **16KiB `O_DIRECT` (`2.37 GiB/s`)、3リング先読み、`64×32` レジスタタイル FlashAttn、`6/8` MoE 重複** | **`4.01秒`** | **`4.14〜4.26秒`** | **`16分18.0秒`** (`978.0s`, **`18.1×`**) | **`11.0秒`** (キャッシュ時) |

---

## セットアップと使い方

```bash
# 1. テストスイートの実行（分離契約・全8シェーダ < 32 KiB・Vulkan GPU TP=2 パリティ検証）
python3 -B -m unittest discover -s tests -v

# 2. モデルアセットの並列ダウンロード（Git 管理外の高速ストレージを指定）
python3 tools/download_magi2_assets.py \
  --out-dir /path/to/magi2-models \
  --moe-source w3a8 \
  --workers 16

# 3. 6ステップ蒸留 DMD2 LoRA 事前融合 & 全40層 TP=2 (W4_INT8 + W3A8) パッキング
python3 tools/convert_magi2.py \
  --models-dir /path/to/magi2-models \
  --out-dir /path/to/magi2-packed-w3a8 \
  --trunk-dtype w4_int8 \
  --moe-source w3a8 \
  --parallel-mode tp2

# 4. Wave64 SPIR-V シェーダ・ホスト検証サーバー・PS5 用 FSELF (PPSA99196/eboot.bin) のビルド
python3 tools/build_magi2_ps5_server.py --out /path/to/magi2-build

# 5. Head (TP0) / Tail (TP1) 両 PS5 向けのステージングディレクトリ作成
python3 tools/stage_magi2_runtime.py \
  --stage-dir /path/to/magi2-stage \
  --build-dir /path/to/magi2-build \
  --converted-dir /path/to/magi2-packed-w3a8 \
  --tail-ip <TAIL_PS5_IP> \
  --wire-quant q8_0

# 6. PS5 × 2台による音声・映像同時生成（640×352・5.0秒・12.5fps・44.1 kHz ステレオ MP4 出力）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 --steps 6 \
  --wire-quant q8_0 --host-device auto \
  --out /path/to/output.mp4
```

---

## ディレクトリ構成

* `config/` — 専用 Title ID `PPSA99196` のポート・メモリ安全上限（Direct `>= 1,024 MiB` / Flexible `>= 264 MiB` 空き維持）・モデル構造定義。
* `native/shaders/` — RDNA 2 `gfx1013` Wave64 向け GLSL コンピュートシェーダ（全8本すべて `< 32,768 B` 命令キャッシュ上限内）：
  * `ps5_magi2_v3_gemm.comp` — `BM=128 × BN=64`（SwiGLU7 融合時 `128×32`）`uvec4`/`uvec2` + `ds_read_b64` ハイブリッド累積ワイド GEMM（`31,876 B`）。
  * `ps5_magi2_v3_flash_attn.comp` — モダリティ別 QK-RMSNorm + 4軸 FourierRoPE + `BM_Q=64 × BN_KV=32` レジスタタイル化 8レーン協調 Softmax GQA FlashAttention（`26,624 B`）。
  * `ps5_magi2_rmsnorm_mhc.comp` — `BF16` / FP32 4ストリーム `mHC`（24-logit 融合射影 + Sinkhorn-20 混合）およびモダリティ `RMSNorm`（`25,048 B`）。
  * `ps5_magi2_v3_unpack_rot.comp` — `W3A8` / `W4_INT8` → `INT8` 展開、Wave64 アダマール回転 `ConvRot-256`、GPU Router Top-K、MoE Gather/Scatter（`20,248 B`）。
  * `ps5_magi2_v3_tp_comm.comp` — `Q8_0` / `Q4_0` `SP+TP` 通信コーデック、`PostAdapter` 出力正規化、出力ゲート重み付き `Spark` ブロック選択（`22,776 B`）。
  * `ps5_magi2_rope_sink_gqa.comp`, `ps5_magi2_swiglu7_iq4.comp`, `ps5_magi2_moe_iq2.comp` — 旧 `IQ4_XS` / `IQ2_XS` / `QTIP` 互換シェーダ。
* `native/magi2/` — C++20 ネイティブ推論サーバー本体（`main.cpp`, `magi2_engine.hpp`, `magi2_vulkan_backend.hpp`, 16KiB 境界 `QD=8` ゼロコピー `O_DIRECT` 読込＆3リング先読み `magi2_direct_io.hpp`, 非対称全二重 RPC `magi2_dual_rpc.hpp`, `magi2_format.h`, `magi2_quants.h`）。
* `tools/` — C 量子化コア（`magi2_quantizers.c`）、並列ダウンローダ（`download_magi2_assets.py`）、DMD2 事前融合パッカー（`convert_magi2.py`）、PS5 FSELF ビルダ（`build_magi2_ps5_server.py`）、ステージャ（`stage_magi2_runtime.py`）、スタンドアロン映像/音声 VAE（`turbo_vaed_standalone.py`, `ear_vae_standalone.py`）、クライアントパイプライン（`magi2_client_pipeline.py`）。
* `tests/` — 分離契約・シェーダサイズ・量子化精度・Dual-PS5 RPC および Vulkan GPU `TP=2` 数値パリティ（`cos > 0.999`）を検証する単体テストスイート（`test_ps5_magi2.py`）。

## ライセンス

本リポジトリのソースコードは MIT ライセンス（`LICENSE`）で公開しています。上流モデル `sand-ai/MAGI-2` の重みおよび生成物には **Sand AI MAGI Model Community License Agreement v1.0**（非商用・詳細は `NOTICE`）が適用されます。

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~28B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (`gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `16 KiB`-page aligned `QD=8` zero-copy Gen4 NVMe `O_DIRECT` expert streaming.

### Measured Performance (`640×352` · `5.0s` · `12.5 fps` · `6 steps` · `15,273 tokens` · 44.1 kHz Stereo Audio)

* **6-Step Dual-PS5 Denoising Time**: **`16m 18.0s`** (`977.99s` total — **`18.1×` faster** than the initial `4h 55m 30s` pipeline baseline).
* **Per-Layer Latency**: **`4.01s / layer`** on `Spark` Steps 3–6 (`160.47s / step`) and **`4.14–4.26s / layer`** on Full-Attention Steps 1–2 (`165.4–170.5s / step`).
* **On-Console Cold NVMe Throughput**: **`2,365.6 MiB/s`** (`2.37 GiB/s`, `3.85×` faster than 4KiB fallback) across all 36 MoE layers via zero-rewrite `16 KiB`-page `QD=8` `O_DIRECT` DMA into `VkDeviceMemory` (`+8,192 B` `VkBuffer` lead offset) with 3-ring continuous prefetching.
* **Host Pre/Post Bridge**: **`11.0s`** with prompt SHA-256 cache (`1m 28.7s` cold) via concurrent GPU `MAGI-2-TurboVAED` + preloaded CPU `EAR_VAE` 44.1 kHz stereo decoding.
* **Numerical Fidelity**: **`video_cos = 0.9613`** and **`audio_cos = 0.9984`** against the full-attention baseline.

### Core Architecture

1. **40-Layer 50/50 `SP + TP` Pipeline with `6/8`-Head MoE Overlap**: Shards every layer 50/50 across both PS5 consoles while splitting 4-stream `BF16` `mHC` residuals across token halves `T_0` / `T_1`, overlapping **6 of 8 routed MoE heads (75%)** directly behind full-duplex `Q8_0`/`Q4_0` `Reduce-Scatter` and `All-Gather` transfers.
2. **Zero-Rewrite `16 KiB` `QD=8` `O_DIRECT` NVMe Streaming & 3-Ring Lookahead**: Streams `W3A8` MoE bundles straight into mapped UMA rings at `2.37 GiB/s` with 2-head intra-layer lookahead and cross-layer `All-Gather` prefetch, hiding the `~41s/step` SSD transfer behind GPU compute.
3. **Wave64 `BM_Q=64 × BN_KV=32` Register-Tiled FlashAttention & `BM=128` Wide GEMM**: Combines `128-bit uvec4` loads, `64-bit ds_read_b64` `2×4` / `4×2` register tiling, 8-lane cooperative Softmax, and post-warmup output-gate-weighted `Spark` sparse KV selection (`~3.9×` faster FlashAttention), alongside `128×64` hybrid `f16vec2 → FP32` wide-row GEMM and pre-fused 6-step DMD2 LoRA weights.
