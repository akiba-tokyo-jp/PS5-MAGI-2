# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC は初回のテキスト特徴抽出と最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB の統合メモリと 1GbE LAN 環境のなかで、RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に稼働させる設計としています。

---

## 実機での生成速度

標準条件（解像度 **`640×352`**・**`5.0秒`**・**`12.5 fps`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**・`seed 42`）における PS5 × 2台の実測値です。リクエスト単位の CLI オプション（`--preset balanced` / `exact` / `fast`）により、PS5 の再起動や重みの再パックなしでモードを切り替えられます。

| 項目 | **既定 `--preset balanced`**（6 step） | 厳密基準 `--preset exact`（6 step） | ラフ高速 `--preset fast`（5 step） |
| :--- | :--- | :--- | :--- |
| **PS5 × 2台 推論時間（`q4_hybrid`）** | **`7分50.7秒`**（`470.65秒`） | 約 `8分10秒〜8分43.6秒`（着地1step `82.16秒`） | **`6分40.8秒`**（`400.76秒`） |
| **エンドツーエンド総計（キャッシュ時・MP4結合込）** | **`約 7分57.3秒`**（`477.28秒`） | 約 `8分17秒〜8分50秒` | **`約 6分47秒`**（`407.4秒`） |
| **1レイヤー処理時間（序盤〜中盤 / 着地）** | **`1.917〜1.955秒`** ／ 着地 **`2.078秒`** | `< 1.99秒` ／ 着地 **`2.048〜2.063秒`** | **`約 1.929秒`** ／ 着地 `2.122秒` |
| **1レイヤー処理時間（全ステップ平均）** | **`1.961秒 / レイヤー`** | 約 `2.01〜2.18秒 / レイヤー` | **`2.004秒 / レイヤー`** |
| **Attention / MoE 構成** | 全6step **100% Full-Attn & フル `Top-8`** | 全6step **100% Full-Attn & フル `Top-8`** | 序盤3step `Spark`+`Top-4` → 後半2step Full-Attn & `Top-8` |
| **GEMM 累積精度** | `BM=64`・256要素 `v_pk_fma_f16` → FP32 | `BM=64`・32要素ごと FP32 フラッシュ | `BM=64`・256要素 `v_pk_fma_f16` → FP32 |

* ホスト前後処理：新規プロンプトの初回 `Qwen3.5-27B`（W4A8）抽出は **`18.8〜25.2秒`**（2回目以降はキャッシュで `0.01秒`）、PS5 推論裏での VAE 事前ロードによりデコード＋MP4 書き出しは **`約 6.6秒`** です。

---

## アーキテクチャの要点

### 1. 全40層 `SP + TP` 分散と通信・計算の重畳
* **全40層の 50/50 並列分割**：全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置（Q 32/64・KV 4/8・MoE 8/16 ヘッド）し、2台の GPU（合計 **`20.56 TFLOPS (FP32)` ／ `41.12 TFLOPS (FP16)`**）と内蔵 SSD を常時同時稼働させます。
* **低遅延通信パイプライン**：送受信バッファと CPU 読み出しバッファを PS5 RADV のキャッシュコヒーレント領域（Onion WB `VK_MEMORY_PROPERTY_HOST_CACHED_BIT`）に配置し、`:8091` の送受信独立 2ソケット TCP 上で 2スロット非同期ピンポン 4チャンク先行送信 `Reduce-Scatter`（`Tr2 RS` は先頭 `12.5%` 先行送信）および `50% → 75% → 100%` 多段階受信 `All-Gather` を行います。
* **通信待ち裏での GPU 計算重畳**：`Tr1 AG` 裏で `Peer Chunk 0` の MoE、`Tr2 RS` の通信待ち裏で単一コマンドバッファによる `Heads 3..7 (Own)` 5ヘッド連続実行＋次層トランク重み7本の先行展開、`Tr2 AG` 裏で Head/Tail 両機対称の 50% `Split-KV` Phase A を実行します。

### 2. モダリティ認識ハイブリッド通信（`q4_hybrid`）
* **映像トークン**：`subgroupShuffleXor` による 8レーン協調 32点高速ウォルシュ・アダマール変換（`FWHT-32`）で外れ値を平坦化した上で、16段階対称 `NF4`（`20 B / 32要素`）に量子化して LAN 転送量を `Q8_0` 比 44.4% 削減します。
* **音声・テキスト＆着地保護**：全トークンの約 2.0% を占める音声・テキスト領域は **全ステップ・全40層で常に `Q8_0`（`36 B / 32要素`）** で伝送します。最終ステップでは先頭・末尾層（既定 `balanced` で端4層、`exact` で先頭2層＋末尾10層）の映像ブロックも `Q8_0` に引き上げて着地させます（全層固定 `--wire-quant q8_0` も指定可能）。

### 3. 16KiB 境界ゼロコピー `O_DIRECT` SSD ストリーミング
* 1台あたり約 96 GiB ある MoE 重み（`W3A8`）を、PS5（FreeBSD）のハードウェアページ境界である **`16,384 B（16 KiB）` アラインメント・全8コア並列（`QD=8`）のゼロコピー `O_DIRECT` DMA** で GPU 可視メモリへ直接読み込み、実機コールドリード **`約 2,365 MiB/s`（`約 2.31 GiB/s`）** を引き出します。
* ワークスペース圧縮により確保した **4面 MoE ストリーミングリング（`341.1 MiB × 4`、`4+4` 均等先行プリフェッチ）** と **3面 MoE `INT8` 展開バンク（`769 MiB × 3`）** を組み合わせ、定常ステップの露出 SSD 待ちを **`0.012 ms / レイヤー`（`0.47〜0.50 ms / 40層`）** に抑えています。

### 4. RDNA 2 Wave64 専用シェーダ（全9本 `< 32 KiB`）
すべてのコンピュートシェーダを RDNA 2（`gfx1013`）の **`32 KiB` 命令キャッシュ上限未満** に収めた Wave64 専用コードとして実装しています。
* **`BM=64` デュアル累積＆GL2 バンドスイズリング GEMM（`26,004 B`）**：トランク GEMM に `GROUP_Y = 4`（256行 ＝ `3.0 MiB < 4 MiB` GL2 キャッシュ）の 2D スイズリングを適用して重みタイルの GL2 再利用と GDDR6 読込削減（`-73.4%`）を両立し、`merge_w` エピローグに 3経路 BF16 残差加算を融合しています。実行時フラグで高速 256要素 `v_pk_fma_f16` 累積（`balanced`）と厳密 32要素 FP32 フラッシュ（`exact`、`BM=128` 基準と 1ステップ 40層で `max_abs = 0.0` ビット一致）を切り替えられます。
* **Wave64 ゼロバリア `Pass 0` ＆ `v_pk_fma_f16` FlashAttention（`32,612 B`）**：`Pass 0`（QK-RMSNorm + 4軸 FourierRoPE）を Wave64 シャッフルのみで完結させてバリア・LDS を排除し、分岐なしフルタイル高速パス・`Q @ K^T` 128要素一括 `v_pk_fma_f16` 累積・KV レジスタ先読み・`exp2` Online-Softmax により 100% Full-Attention を高速実行します。
* **融合カーネル＆GPU タイムスタンプ計測**：16重み一括 `dwordx4` `W3A8 / W4_INT8 → INT8` 展開＆完全 GPU `PreAdapter`（`30,932 B`）、ゼロバリア `mHC`＋`RMSNorm + ConvRot-256` 融合（`32,264 B`）に加え、Vulkan ハードウェアタイムスタンプ（`--profile-kernels`）で8カテゴリの GPU 実稼働時間を `/health` から取得できます（40層実測 `cb_active = 69.88s`：トランク GEMM `27.53s`、MoE GEMM `25.06s`、Attention `21.48s`、mHC/Norm/Rot `3.31s`、展開ほか `3.01s`）。

### 5. 蒸留 LoRA 事前融合・メモリ＆HTTP 安全保護
* **6ステップ蒸留 LoRA**：モデル変換時に `magi2_dmd2_v3_4-6step_WIP_g0042` を FP32 で事前融合し、CFG 不要の 6ステップ Euler サンプリング（`video_shift=7.0`, `audio_shift=3.0`）で生成します。
* **システム保護**：PS5 の 1バンク `<= 1.987 GiB` 制限と OS 空きメモリ安全フロア（Direct `>= 1,024 MiB` / Flexible `>= 264 MiB`）を起動時に検証します。HTTP（`:8090`）および RPC（`:8091`）はヘッダ長 `<= 16 KiB`・`Content-Length <= 128 MiB` を強制し、過大なリクエストはメモリ確保前に `413 Payload Too Large` で拒否します。

---

## 品質検証と再現測定

* **実機潜在比較（同一量子化重み `W4_INT8` + `W3A8` 基準）**：6ステップ完走後の潜在表現（`v_lat` / `a_lat`）において、既定 `--preset balanced`（`470.65秒`）は `--preset exact` 基準比で **映像 `cos = 0.9303`（`PSNR = 23.31 dB`）・音声 `cos = 0.9792`（`PSNR = 26.76 dB`）**、`--preset exact` は全ステップ `Q8_0` 通信基準（`911.45秒`）比で **映像 `cos = 0.9162`・音声 `cos = 0.9606`** です。また `--preset fast` 実行直後に PS5 を再起動せず `--preset exact` へ戻した 1ステップ検証では、映像・音声とも **`cosine = 1.000000`・`max_abs = 0.000000`（`PSNR = inf dB`）** で元の `exact` 出力に完全一致することを確認しています。
* **離散 `Top-8` MoE ルーティングの感度と固定ルーティング精度**：MAGI-2 は 36層の MoE 層それぞれに **4,096 個（16ヘッド × 256個）** のエキスパートを持ち、6ステップで 1トークンあたり **3,456 回の `Top-8` 選択（計 27,648 枠）** を行うため、微小な丸め差でも境界順位（8位/9位）の分岐により動きのタイミングが数フレーム前後します。エキスパート選択を固定した 6層×6ステップ制御実験（`tests/test_ps5_magi2.py` `test_10`）では、対 `BF16` 参照で `exact` が `cos > 0.9995`、`--fast-gemm` 経路でも `cos > 0.9990` を満たします（無圧縮 482B `BF16` フルモデル［約 964 GB］との直接比較はメモリ制約上対象外とし、単体量子化精度とミニ構成パリティを単体テストで検証しています）。
* **再現測定コマンド**：推論時に自動保存される `.latents.pt` 同士を以下のツールで比較できます。

```bash
python3 tools/compare_magi2_latents.py \
  --ref /path/to/reference.latents.pt \
  --cand /path/to/candidate.latents.pt
```

---

## セットアップと使い方

```bash
# 1. 単体テストスイートの実行（分離契約・全9シェーダ < 32 KiB・TP=2 パリティ・ON→OFF 完全復元・HTTP 413 防御）
python3 -B -m unittest discover -s tests -v

# 2. モデルアセットの並列ダウンロード（Git 管理外のストレージを指定）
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
  --tail-ip <TAIL_PS5_IP>

# 6. PS5 × 2台による音声・映像同時生成（既定: --preset balanced / 厳密: --preset exact / ラフ高速: --preset fast）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 \
  --host-device auto \
  --out /path/to/output.mp4
```

---

## ディレクトリ構成

* `config/` — Title ID `PPSA99196` の全40層 `SP+TP`（`TP=2`）トポロジ、ポート（`:8090` / `:8091`）、HTTP ボディ上限（`128 MiB`）、メモリ安全フロア定義。
* `native/shaders/` — RDNA 2 `gfx1013` Wave64 コンピュートシェーダ一式（全9本 `< 32,768 B`：`gemm_fast`, `gemm`, `flash_attn`, `tp_comm`, `unpack_rot`, `rmsnorm_mhc`, および旧形式互換3本）。
* `native/magi2/` — C++20 ネイティブ推論サーバー本体（Direct-Vulkan 2スロット非同期ランタイム、16KiB `QD=8` `O_DIRECT` 4リング SSD ストリーマ、単方向2ソケット全二重 RPC）。
* `tools/` — C 量子化コア、ダウンローダ、DMD2 融合コンバータ、PS5 FSELF ビルダ、ステージャ、映像/音声 VAE、クライアントパイプライン、潜在比較 CLI。
* `tests/` — 分離契約・シェーダサイズ・量子化精度・Vulkan `TP=2` パリティ・プリセット切り替え復元・HTTP `413` 防御の単体テストスイート。

## ライセンス

ソースコードは MIT ライセンス（`LICENSE`）で公開しています。上流モデル `sand-ai/MAGI-2` の重みおよび生成物には **Sand AI MAGI Model Community License Agreement v1.0**（非商用・詳細は `NOTICE`）が適用されます。

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~28B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (9 `gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `16 KiB`-page aligned `QD=8` zero-copy Gen4 NVMe `O_DIRECT` streaming (`~2,365 MiB/s` / `~2.31 GiB/s`).

* **Performance (`640×352` · `5.0s` · `12.5 fps` · `15,273 tokens` · 44.1 kHz Stereo Audio)**:
  * **Default `--preset balanced` (6 steps, 100% Exact Full-Attention & Full `Top-8` MoE)**: **`7m 50.7s`** (`470.65s` Dual-PS5 denoising, **`1.961s / layer`** average, **`1.917–1.955s / layer`** on Steps 1–5; **`~7m 57.3s`** cached end-to-end with `~6.6s` pre-warmed host VAE decode & MP4 mux).
  * **Strict `--preset exact` (6 steps, 32-elem FP32-flush `BM=64` GEMM, bit-identical `max_abs = 0.0` to `BM=128` on 1-step 40L)**: **`2.048–2.063s / layer`** on `Q8_0` landing steps (`< 1.99s / layer` on `q4_hybrid` steps).
  * **Draft `--preset fast` (5 steps, early `Spark` + `Top-4` -> Full-Attention & `Top-8` landing)**: **`6m 40.8s`** (`400.76s` Dual-PS5; runtime-toggleable back to `exact` with `max_abs = 0.0` without rebooting PS5).
* **Key Design**: Full-40L 50/50 `SP + TP` sharding (`20.56 TFLOPS FP32` / `41.12 TFLOPS FP16` combined), Onion WB `HOST_CACHED` wire/readback buffers over unidirectional 2-socket TCP with 2-slot async ping-pong 4-chunk `RS`/`AG` & single-CB `Tr2 RS` overlap, modality-aware `FWHT-32 Hadamard-NF4` video wire sync with 100% `Q8_0` audio/text preservation, `4+4` balanced 4-ring NVMe streaming (`0.012 ms/layer` steady-state exposed wait) + 3-bank MoE unpack arena (`4,576 MiB` workspace), `GROUP_Y=4` GL2 band-swizzled `BM=64` GEMM (`-73.4%` Trunk GDDR6 traffic), Wave64 zero-barrier `Pass 0` & branchless `v_pk_fma_f16` FlashAttention, and bounded `128 MiB` HTTP/RPC `413` protection.
