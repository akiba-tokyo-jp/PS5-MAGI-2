# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる専用推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC 側はテキストエンコードと最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB という限られた統合メモリと 1GbE LAN 環境のなかで実用的な速度を引き出すため、PS5 の RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に使い切る設計になっています。

---

## 実機での生成速度（現行版 v7）

標準ベンチマーク条件（解像度 **`640×352`**・長さ **`5.0秒`**・**`12.5 fps`**・**`6ステップ`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**・`--wire-quant q4_hybrid`）における、PS5 × 2台の実測値は以下のとおりです。

| 項目 | 実測値 | 備考 |
| :--- | :--- | :--- |
| **PS5 × 2台 推論時間（6ステップ合計）** | **`13分14.9秒`**（`794.88秒`） | 初期構成（約4時間55分）から **約 22.3倍** に高速化 |
| **1レイヤーあたりの処理時間（`Spark` + `Hadamard-NF4` 時）** | **`3.04秒 / レイヤー`** | Steps 3〜5（1ステップあたり `121.74秒`） |
| **1レイヤーあたりの処理時間（Full-Attention 時）** | **`3.36〜3.39秒 / レイヤー`** | Steps 1〜2（1ステップあたり `134.38〜135.6秒`） |
| **1レイヤーあたりの処理時間（最終 Step 6 全層 `Q8_0` 時）** | **`3.99秒 / レイヤー`** | Step 6（最終着地ステップは全40層を `Q8_0` で高精度同期） |
| **PS5 内蔵 NVMe SSD 実測読込速度** | **`約 2,365 MiB/s`**（`約 2.31 GiB/s`） | 全36層 MoE バンドルを 16KiB 境界 `O_DIRECT` でゼロコピー転送 |
| **ホスト前後処理（テキスト特徴抽出＋映像・音声デコード）** | **キャッシュ時 `約 11.1秒`**（初回 `1分28.7秒`） | プロンプトキャッシュ＋GPU/CPU 並列 VAE デコード＋MP4 結合 |
| **量子化済 Full-Attention 基準（v3）との潜在コサイン類似度** | **映像 `0.9664` ／ 音声 `0.9980`** | 同一量子化重み下での `Spark` + `q4_hybrid` 近似誤差（元の無圧縮 `BF16` 比ではない点に注意。詳細は後述） |

---

## 主な仕組みと改修内容

初期のパイプライン分割構成から現行版（v7）に至るまでに積み重ねた、主な設計と高速化のポイントです。

### 1. 全40層の 50/50 並列分割（`SP + TP`）と単一展開 MoE 再利用
前半20層と後半20層を別々の PS5 に分けて順番待ちする旧方式ではなく、**全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置する Tensor Parallel 構成**を採っています。これにより、2台の GPU（2台合計 **`20.56 TFLOPS (FP32)` ／ `41.12 TFLOPS (FP16)`**・`896 GB/s GDDR6`）と 2台の内蔵 SSD が最初から最後まで同時にフル稼働します。

さらに、4ストリーム残差（`mHC`）と正規化処理をトークン前半・後半で分担する **Sequence Parallel（`SP + TP`）** を組み合わせ、全二重 LAN 通信（`Reduce-Scatter` / `All-Gather`）の裏へ Attention 出力・MLP のアダマール回転（`ConvRot-256`）および境界 MoE ヘッドの計算を重ねています。
また、トランク用とは独立した **`773 MiB` の MoE 専用展開バンク（`W_gate_up` + `W_down` 同時常駐）** を確保することで、通信境界で前半・後半トークンに分割される MoE ヘッドでも **重みの `INT8` 展開を 1回だけに抑えて後半スライスでそのまま再利用**し、全8ヘッドの重複アンパックを排除しました。

### 2. Wave64 8レーン協調 `FWHT-32 Hadamard-NF4` とハイブリッド通信スケジュール（`q4_hybrid`）
1GbE LAN 上のノード間同期では、32要素ブロック単位で `subgroupShuffleXor` による **8レーン協調 32点高速ウォルシュ・アダマール変換（`FWHT-32`、LDS 使用ゼロ・2のべき乗スケーリング `0.25 × 0.125 × 32 = 1.0`）** を適用してから、回転後のガウス分布に合わせた **16段階対称ミッドライザー `NF4`（`20 B / 32要素`）** で量子化しています。これにより外れ値スパイクを平坦化しつつ、`Q8_0`（`36 B / 32要素`）比で **LAN パケットサイズを 44.4% 削減（1パケット `53.08 MB → 29.49 MB`、転送時間 `約 474 ms → 約 263 ms`）** しました。

さらに `--wire-quant q4_hybrid` では、以下の **ステップ×レイヤーのハイブリッド通信スケジュール** を自動適用します。
* **先頭・末尾のマルチモーダル層（Layers `0, 1, 38, 39`）**：全ステップで常に高精度な **`Q8_0`（`36 B/blk`）** を使用。
* **中間36層の MoE レイヤー（Layers `2..37`）**：大局構造を作る Steps `1..N-1` では高速な **`Hadamard-NF4`（`20 B/blk`）** を使用し、細部を確定させる **最終ステップ（Step `N`）では全40層すべてを自動的に `Q8_0` へ切り替えて着地** させることで、4-bit 通信の量子化フロアを残さずに速度と品質を両立しています（`--wire-quant q8_0` で全層・全ステップ `Q8_0` 固定も選択可能です）。

### 3. PS5 の 16KiB ページ境界に合わせたゼロコピー `O_DIRECT` SSD ストリーミング
1台あたり約 96 GiB ある MoE エキスパート重みは PS5 のメモリに常駐できないため、内蔵 Gen4 NVMe SSD から毎ステップ読み出す必要があります。PS5（FreeBSD ベース）のハードウェア `O_DIRECT` は `16,384 バイト（16 KiB）` 境界が必須となるため、通常の 4KiB 単位の読み込みでは OS のバッファキャッシュ経由にフォールバックし、実効速度が約 `615 MiB/s` で頭打ちになっていました。

現行版では、既存の `.mg2moe` バンドルの 1ヘッド分（`357,564,416 B`）が厳密に `16 KiB` の整数倍である性質を活かし、**ファイルを再構築することなく `16 KiB` 境界で GPU 可視メモリ（`VkDeviceMemory`）へ全8コア並列（`QD=8`）のゼロコピー DMA を行い、Vulkan バッファ記述子側で `+8,192 B` オフセット参照する仕組み**を実装しています（8ファイル分割ストライプ形式 `MG2STRP1` もサポート）。

これにより PS5 実機でのコールドリード速度が **約 `615 MiB/s` → 約 `2,365 MiB/s`（約 `2.31 GiB/s`、約 3.85倍）** に向上し、**3スロットのリングバッファによる連続先読み**（2ヘッド先読み＋通信裏での次レイヤー先頭3ヘッド先読み）と組み合わせることで、1ステップ約41秒分の SSD 読み込みをすべて GPU 演算の裏へ隠蔽しました。

### 4. RDNA 2 Wave64 専用シェーダ最適化（FlashAttention 約3.9倍高速化・ワイド GEMM）
PS5 の RDNA 2 GPU（`gfx1013`）の特性に合わせ、8種類すべてのコンピュートシェーダを **`32 KiB` の命令キャッシュ（SQC I-cache）上限未満**に収めた Wave64 専用シェーダ（`spirv-opt -O` によるレジスタ昇格済）として実装しています。

* **レジスタタイル化 GQA FlashAttention**：タイルサイズを `BM_Q=64 × BN_KV=32`（`30.75 KiB` LDS）へ拡大し、グローバルメモリの 128bit ベクトル転送（`uvec4`）、64bit LDS 読み出し（`ds_read_b64`）による `2×4` / `4×2` レジスタタイリング、8レーン協調 Softmax を導入し、FlashAttention 単体の処理時間を約 3.9倍高速化しました。
* **出力ゲート重み付き `Spark` スパース Attention**：ウォームアップ後のステップ（中間36層）では、出力ゲートのエネルギー寄与度が高い重要 KV ブロックと近傍ウィンドウのみを選択して計算します。先頭・末尾層や音声・テキストトークン、Attention Sinks は 100% 厳密に保持します。
* **`128×64` ワイドタイル GEMM・LDS コードブック展開・128bit Top-K Gather**：行列積を `BM=128 × BN=64`（SwiGLU7 融合時は `128×32`）のワイドタイルとハイブリッド累積（32要素単位の `f16vec2` 積和 → 外側ループで FP32 加算）で実行し、重み展開時の LDS コードブック先読みおよび `128-bit`（8要素 `BF16` 一括）MoE Top-K 加算によってメモリアクセス効率を高めています。

### 5. 6ステップ蒸留 LoRA の事前融合・メモリ安全保護・HTTP 上限防御
* **DMD2 蒸留 LoRA 事前融合**：`magi2_dmd2_v3_4-6step_WIP_g0042` をモデル変換時に FP32 で事前融合し、CFG 不要の 6ステップ・シフト Euler サンプリング（`video_shift=7.0`, `audio_shift=3.0`）で映像と効果音を生成します。
* **PS5 メモリフロア＆ネットワーク防御**：1バンク `<= 1.987 GiB` 制限および OS メモリ安全フロア（Direct RAM 空き `>= 1,024 MiB`、Flexible RAM 空き `>= 264 MiB`）を起動時に実ワークスペース容量込みで検証します。また、HTTP サーバー（`:8090`）およびノード間 RPC（`:8091`）ではヘッダ長（`<= 16 KiB`）と `Content-Length` / ペイロード上限（`<= 128 MiB`）を厳格に検証し、過大なリクエストはメモリ確保前に `413 Payload Too Large`（不正値は `400 Bad Request`）で安全に拒否します。

---

## 高速化の推移（同条件ベンチマーク比較）

すべて同一条件（`640×352`・`5.0秒`・`12.5 fps`・`6ステップ`・`seed 42`・44.1 kHz ステレオ音声付）での実機計測結果です。

| 段階 | 主な改修内容 | `Spark` 1層秒数 | Full-Attn 1層秒数 | PS5 × 2台 6step 合計 | ホスト前後処理 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **初期構成 (v2.1)** | `20層+20層` パイプライン分割、`IQ4_XS` + `IQ2_XS` | `73.88秒` | `73.88秒` | `4時間55分30秒` (`17,730s`) | 約 `8分50秒` |
| **TP=2 刷新 (v3)** | 全40層 `TP=2` 分散、`W4_INT8` + `W3A8` Unpack-Once 化 | `10.17秒` | `10.17秒` | `40分41.6秒` (`2,441.6s`) | 約 `8分50秒` |
| **通信非同期化 (v4)** | 全二重 Ring All-Reduce、協調 Softmax、`Spark` 導入 | `4.85秒` | `5.91秒` | `20分53.7秒` (`1,253.7s`) | 約 `8分50秒` |
| **SP+TP 統合 (v5)** | `SP+TP` 2パケット×MoE 重複、`BM=128` GEMM、`BF16 mHC`、並列 VAE | `4.80秒` | `5.88秒` | `20分47.2秒` (`1,247.2s`) | `11.5秒` (キャッシュ時) |
| **SSD/Attn 刷新 (v6)** | 16KiB `O_DIRECT` (`2.31 GiB/s`)、3リング先読み、`64×32` FlashAttn | `4.01秒` | `4.14〜4.26秒` | `16分18.0秒` (`978.0s`, `18.1×`) | `11.0秒` (キャッシュ時) |
| **現行版 (v7)** | **MoE 専用バンク単一展開再利用、`ConvRot` 通信裏隠蔽、`FWHT-32 Hadamard-NF4` (`q4_hybrid`)** | **`3.04秒`** | **`3.36〜3.39秒`** | **`13分14.9秒`** (`794.9s`, **`22.3×`**) | **`11.1秒`** (キャッシュ時) |

---

## 品質比較の根拠と再現測定手順

本リポジトリで記載している潜在表現（`v_lat` / `a_lat`）のコサイン類似度・RMSE は、**同一の量子化重み（`W4_INT8` トランク ＋ `W3A8` MoE ＋ 事前融合 DMD2 LoRA）を用いた Full-Attention + `Q8_0` 実行（v3）を基準（`--ref`）とした場合の、`Spark` スパース Attention や `q4_hybrid` 通信圧縮による追加近似誤差**を測定した値です。

* **元の無圧縮 `BF16`（482B・約 964 GB）との比較について**：482B 無圧縮 `BF16` モデル単体での推論には約 1 TB クラスの GPU メモリを要するため、本環境（コンシューマ PC + PS5 × 2台）では無圧縮 `BF16` フルモデルの潜在出力との直接比較は行っていません。なお、重み量子化（`W4_INT8` / `W3A8`）自体の単体テンソル復元精度および 4層ミニ構成での `FP32`/`BF16` 参照実装とのエンドツーエンド一致度（`cos > 0.99`）は `tests/test_ps5_magi2.py`（`test_03` / `test_07` / `test_08`）で検証しています。
* **実機チェックポイント同士の再現測定**：`tools/magi2_client_pipeline.py` は推論完了時に `<出力名>.latents.pt`（`v_lat` `[48, 17, 22, 40]`・`a_lat` `[224, 64]`）を自動保存します。同梱の `tools/compare_magi2_latents.py` で FP64 精度のコサイン類似度・RMSE・MAE・PSNR をそのまま再現できます。

```bash
# 例: Full-Attention + Q8_0 基準 (v3) と現行版 Spark + q4_hybrid (v7) の潜在一致度を比較
python3 tools/compare_magi2_latents.py \
  --ref /path/to/ps5_magi2_v3_full_attn_q8.latents.pt \
  --cand /path/to/ps5_magi2_v7_q4_hybrid.latents.pt
# => Video : cosine=0.966384  rmse=0.289692  mae=0.183394  psnr=26.447 dB
# => Audio : cosine=0.998027  rmse=0.055039  mae=0.038508  psnr=36.632 dB
# （参考: v6 Spark + Q8_0 対 v3 は Video cosine=0.961302 / Audio cosine=0.998375）
```

---

## セットアップと使い方

```bash
# 1. テストスイートの実行（分離契約・全8シェーダ < 32 KiB・TP=2 パリティ・HTTP 413 上限保護・潜在比較 CLI 検証）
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
  --wire-quant q4_hybrid

# 6. PS5 × 2台による音声・映像同時生成（640×352・5.0秒・12.5fps・44.1 kHz ステレオ MP4 出力）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 --steps 6 \
  --wire-quant q4_hybrid --host-device auto \
  --out /path/to/output.mp4
```

---

## ディレクトリ構成

* `config/` — 専用 Title ID `PPSA99196` の全40層 `SP+TP`（`TP=2`）トポロジ・ポート・HTTP ボディ上限（`128 MiB`）・メモリ安全上限（Direct `>= 1,024 MiB` / Flexible `>= 264 MiB` 空き維持）・モデル構造定義。
* `native/shaders/` — RDNA 2 `gfx1013` Wave64 向け GLSL コンピュートシェーダ（全8本すべて `< 32,768 B` 命令キャッシュ上限内）：
  * `ps5_magi2_v3_gemm.comp` — `BM=128 × BN=64`（SwiGLU7 融合時 `128×32`）`uvec4`/`uvec2` + `ds_read_b64` ハイブリッド累積ワイド GEMM（`31,876 B`）。
  * `ps5_magi2_v3_tp_comm.comp` — 8レーン協調 `Q8_0` / `FWHT-32 Hadamard-NF4`（16段階対称ミッドライザー）`SP+TP` 通信コーデック、`PostAdapter` 出力正規化、出力ゲート重み付き `Spark` ブロック選択（`30,084 B`）。
  * `ps5_magi2_v3_flash_attn.comp` — モダリティ別 QK-RMSNorm + 4軸 FourierRoPE + `BM_Q=64 × BN_KV=32` レジスタタイル化 8レーン協調 Softmax GQA FlashAttention（`26,624 B`）。
  * `ps5_magi2_rmsnorm_mhc.comp` — `BF16` / FP32 4ストリーム `mHC`（24-logit 融合射影 + Sinkhorn-20 混合）およびモダリティ `RMSNorm`（`25,048 B`）。
  * `ps5_magi2_v3_unpack_rot.comp` — LDS コードブック先読み＆恒等スロット対応 `W3A8` / `W4_INT8` → `INT8` 展開、Wave64 `ConvRot-256`、GPU Router Top-K、128-bit MoE Gather/Scatter（`24,972 B`）。
  * `ps5_magi2_rope_sink_gqa.comp`, `ps5_magi2_swiglu7_iq4.comp`, `ps5_magi2_moe_iq2.comp` — 旧 `IQ4_XS` / `IQ2_XS` / `QTIP` 互換シェーダ。
* `native/magi2/` — C++20 ネイティブ推論サーバー本体（`main.cpp`, `magi2_engine.hpp`, `magi2_vulkan_backend.hpp`, 16KiB 境界 `QD=8` ゼロコピー `O_DIRECT` 読込＆3リング先読み `magi2_direct_io.hpp`, 非対称全二重 RPC `magi2_dual_rpc.hpp`, `magi2_format.h`, `magi2_quants.h`）。
* `tools/` — C 量子化コア（`magi2_quantizers.c`）、並列ダウンローダ（`download_magi2_assets.py`）、DMD2 事前融合パッカー（`convert_magi2.py`）、PS5 FSELF ビルダ（`build_magi2_ps5_server.py`）、ステージャ（`stage_magi2_runtime.py`）、スタンドアロン映像/音声 VAE（`turbo_vaed_standalone.py`, `ear_vae_standalone.py`）、クライアントパイプライン（`magi2_client_pipeline.py`）、潜在一致度比較ツール（`compare_magi2_latents.py`）。
* `tests/` — 分離契約・シェーダサイズ・量子化精度・Dual-PS5 RPC・Vulkan GPU `TP=2`（`q8_0` / `q4_hybrid`）・HTTP `413` 防御を検証する単体テストスイート（`test_ps5_magi2.py`）。

## ライセンス

本リポジトリのソースコードは MIT ライセンス（`LICENSE`）で公開しています。上流モデル `sand-ai/MAGI-2` の重みおよび生成物には **Sand AI MAGI Model Community License Agreement v1.0**（非商用・詳細は `NOTICE`）が適用されます。

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~28B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (`gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `16 KiB`-page aligned `QD=8` zero-copy Gen4 NVMe `O_DIRECT` expert streaming.

### Measured Performance (v7 · `640×352` · `5.0s` · `12.5 fps` · `6 steps` · `15,273 tokens` · 44.1 kHz Stereo Audio · `q4_hybrid`)

* **6-Step Dual-PS5 Denoising Time**: **`13m 14.9s`** (`794.88s` total — **`22.3×` faster** than the initial `4h 55m 30s` pipeline baseline, and `-3m 03.1s` faster than v6).
* **Per-Layer Latency**: **`3.04s / layer`** on `Spark` + `Hadamard-NF4` Steps 3–5 (`121.74s / step`), **`3.36–3.39s / layer`** on Full-Attention Steps 1–2 (`134.38–135.6s / step`), and **`3.99s / layer`** on the final all-layer `Q8_0` landing Step 6 (`159.66s / step`).
* **On-Console Cold NVMe Throughput**: **`2,365.6 MiB/s`** (`~2.31 GiB/s`, `3.85×` faster than 4KiB fallback) across all 36 MoE layers via zero-rewrite `16 KiB`-page `QD=8` `O_DIRECT` DMA into `VkDeviceMemory` (`+8,192 B` `VkBuffer` lead offset) with 3-ring continuous prefetching.
* **Host Pre/Post Bridge**: **`~11.1s`** with prompt SHA-256 cache (`1m 28.7s` cold) via concurrent GPU `MAGI-2-TurboVAED` + preloaded CPU `EAR_VAE` 44.1 kHz stereo decoding.
* **Approximation Parity (vs Quantized Full-Attention `Q8_0` Baseline v3)**: **`video_cos = 0.9664`** (`RMSE = 0.2897`, `PSNR = 26.45 dB`) and **`audio_cos = 0.9980`** (`RMSE = 0.0550`, `PSNR = 36.63 dB`), reproducibly measured via `python3 tools/compare_magi2_latents.py --ref <v3.latents.pt> --cand <v7.latents.pt>`. Note that this compares two runs sharing the same quantized (`W4_INT8` trunk + `W3A8` MoE) weights to isolate `Spark` and `q4_hybrid` wire compression drift, rather than comparing against the ~964 GB uncompressed `BF16` upstream checkpoint.

### Core Architecture

1. **40-Layer 50/50 `SP + TP` Pipeline (`20.56 TFLOPS FP32` / `41.12 TFLOPS FP16` Combined) with Single-Unpack MoE Reuse**: Shards every layer 50/50 across both PS5 consoles while splitting 16-bit `BF16` 4-stream `mHC` residuals across token halves `T_0` / `T_1`. A dedicated `773 MiB` co-resident MoE unpacked INT8 bank (`W_gate_up` + `W_down`) eliminates double unpacking across split boundary MoE heads while hiding `Own-Half` `ConvRot-256` rotations behind full-duplex `Reduce-Scatter` transfers.
2. **Wave64 8-Lane Cooperative `FWHT-32 Hadamard-NF4` (`q4_hybrid`)**: Applies a zero-LDS 32-point Walsh-Hadamard rotation (`0.25 × 0.125 × 32 = 1.0`) followed by 16-level symmetric mid-riser `NF4` (`20 B / 32 elems`, `-44.4%` LAN traffic) on middle MoE layers (`2..37`) during Steps `1..N-1`, while keeping edge multimodal layers (`0, 1, 38, 39`) and all 40 layers of the final landing Step `N` in exact `Q8_0` (`36 B / 32 elems`).
3. **Zero-Rewrite `16 KiB` `QD=8` `O_DIRECT` NVMe Streaming, Wave64 Register-Tiled FlashAttention & HTTP Safety**: Streams `W3A8` MoE bundles into 3-slot UMA rings at `~2.31 GiB/s`, pairs `BM_Q=64 × BN_KV=32` register-tiled GQA FlashAttention + post-warmup `Spark` sparse KV selection with `128×64` wide GEMM, and enforces strict PS5 memory floors alongside bounded `<= 128 MiB` HTTP/RPC payload checks (`413 Payload Too Large`).
