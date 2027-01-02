# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC は初回のテキスト特徴抽出と最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB の統合メモリと 1GbE LAN 環境のなかで、RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に稼働させる設計としています。

---

## 実機での生成速度

標準条件（解像度 **`640×352`**・**`5.0秒`**・**`12.5 fps`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**・`seed 42`）における PS5 × 2台の実測値です。リクエスト単位の CLI オプション（`--preset balanced` / `exact` / `turbo`）により、PS5 の再起動や重みの再パックなしでモードを切り替えられます。

| 項目 | **既定 `--preset balanced`**（6 step） | 厳密基準 `--preset exact`（6 step） |
| :--- | :--- | :--- |
| **PS5 × 2台 推論時間（`q4_hybrid`）** | **`6分58.0秒`**（`418.05秒`） | 約 `7分55秒〜8分20秒`（着地1step `80.07〜82.96秒`） |
| **エンドツーエンド総計（キャッシュ時・MP4結合込）** | **`約 7分05.0秒`**（`424.98秒`） | 約 `8分02秒〜8分27秒` |
| **1レイヤー処理時間（序盤〜中盤 / 着地）** | **`1.728〜1.745秒`** ／ 着地 **`1.758〜1.760秒`** | `< 1.96秒` ／ 着地 **`2.002〜2.074秒`** |
| **1レイヤー処理時間（全ステップ平均）** | **`1.742秒 / レイヤー`**（1step平均 `69.67秒`） | 約 `1.98〜2.08秒 / レイヤー` |
| **Attention / MoE 構成** | 全6step **100% Full-Attn & フル `Top-8`** | 全6step **100% Full-Attn & フル `Top-8`** |
| **GEMM 累積精度** | `BM=64×BN=128`・256要素 `v_pk_fma_f16` → FP32 | `BM=64×BN=128`・32要素ごと FP32 フラッシュ |

* ホスト前後処理：新規プロンプトの初回 `Qwen3.5-27B`（W4A8）抽出は **`17.3〜25.2秒`**（2回目以降はキャッシュで `< 0.01秒`）、PS5 推論裏での VAE 事前ロードによりデコード＋MP4 書き出しは **`約 6.9秒`** です（構図確認用の 4ステップ高速プリセット `--preset turbo` も指定可能）。
* **単一パス長尺連続生成モード（`15,361〜46,272 トークン`・SSD スワップなし）**：`15,360 トークン`（`640×352`・`5.0秒`）以下のクリップは上記の高速経路（`6分58.0秒`）でそのまま処理し、これを超える長尺指定時は起動済みの GPU メモリ（`4,242 MiB`）を再確保ゼロでマルチバンク分割（`Tc = 7,680` 行チャンク）して **1本の連続した映像・ステレオ音声（カットつなぎ目なし）** として生成します。`640×352 @ 12.5 fps` では **`10.0秒`（有効 `28,782 トークン`・6 step `balanced`）を PS5 × 2台で `21分13.4秒`（`1,273.42秒`、1step平均 `212.24秒`、露出 SSD 待ち `0.31〜0.32 ms / 40層`）** で完走し、最大 **`約 16.0秒`（`640×352`）** ／ **`約 24.6秒`（`512×288`）** まで PS5 再起動なしで連続切り替え可能です。

---

## アーキテクチャの要点

### 1. 全40層 `SP + TP` 分散と通信・計算の重畳
* **全40層の 50/50 並列分割**：全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置（Q 32/64・KV 4/8・MoE 8/16 ヘッド）し、2台の GPU（合計 **`20.56 TFLOPS (FP32)` ／ `41.12 TFLOPS (FP16)`**）と内蔵 SSD を常時同時稼働させます。
* **多段階非同期通信パイプライン**：送受信バッファ（`ws_wire_rx_` / `ws_wire_rx_ag_` 分離）と CPU 読み出しバッファを PS5 RADV のキャッシュコヒーレント領域（Onion WB `VK_MEMORY_PROPERTY_HOST_CACHED_BIT`）に配置し、`:8091` の送受信独立 2ソケット TCP 上で 6チャンク先行送信 `Tr1 RS`（`12.5% + 18.75%×2 + 25% + 12.5%×2`）・先頭 `12.5%` 先行送信 `Tr2 RS`・2チャンク非同期 `RS_Sum`（先頭 `25%` 完了直後に `AG` 送信開始）・4段階受信 `Tr2 AG`（`25% → 50% → 75% → 100%`）を駆動します。
* **通信待ち裏での GPU/CPU 計算重畳**：`Tr1 RS` 裏で `Heads 0..1` 非同期先行展開、`Tr1 AG` 50% 到達時点で `Peer Chunk 0` の `Heads 0..2` MoE、8コア常駐ワーカー（`CpuParallelTeam`）による残ヘッド並列バケッティング、`Tr2 RS` 裏で単一コマンドバッファによる `Heads 3..7 (Own)` 5ヘッド連続実行＋次層トランク重み7本の先行展開、`Tr2 AG` 裏で Head/Tail 両機対称の `75% Split-KV` Phase A を実行し、40層あたりの露出通信待ちを `1.18〜1.75秒`（着地 `2.45秒`）まで圧縮しています。

### 2. モダリティ認識ハイブリッド通信（`q4_hybrid`）
* **映像トークン（4ブロック共有 `UFP8-E5M3` ＆ `FWHT-32 NF3 / NF4`）**：`subgroupShuffleXor`（ハードウェア `ds_swizzle_b32` 展開）による 8レーン協調 32点高速ウォルシュ・アダマール変換（`FWHT-32`）で外れ値を平坦化し、128要素（4ブロック）単位の `UFP8-E5M3×4` 共有スケールと組み合わせます。既定 `balanced` では射影不偏 8値対称 `NF3`（**`13.0 B / 32要素`**、`Q8_0` 比 `-63.9%`）を用い、最終ステップの出力直前 Dense 層（Layers 38–39）を 16値 `NF4`（**`17.0 B / 32要素`**、`Q8_0` 比 `-52.8%`）へ引き上げて着地させます。
* **音声・テキスト＆厳密着地保護**：全トークンの約 2.0% を占める音声・テキスト領域は **全ステップ・全40層で常に `Q8_0`（`36.0 B / 32要素`）** で伝送します。`--preset exact` では `20 B / 32要素` `FWHT-32 NF4`（FP32 スケール）に加え、最終ステップの先頭2層＋末尾10層の映像ブロックも `Q8_0` に引き上げて着地させます（全層固定 `--wire-quant q8_0` も指定可能）。

### 3. 16KiB 境界ゼロコピー `O_DIRECT` SSD ストリーミング
* 1台あたり約 96 GiB ある MoE 重み（`W3A8`）を、PS5（FreeBSD）のハードウェアページ境界である **`16,384 B（16 KiB）` アラインメント・全8コア並列（`QD=8`）のゼロコピー `O_DIRECT` DMA** で GPU 可視メモリへ直接読み込み、実機コールドリード **`約 2,365 MiB/s`（`約 2.31 GiB/s`）** を引き出します。
* ワークスペース圧縮（合計 **`4,242 MiB` = `4,448,124,928 B`**）により確保した **4面 MoE ストリーミングリング（`moe_rings: 4`、`4+4` 均等先行プリフェッチ）** と **3面 MoE `INT8` 展開バンク（`864 MiB × 3`）** を組み合わせ、定常ステップの露出 SSD 待ちを最小化しています。さらに `> 15,360` トークンの長尺生成時は、追加の `VkDeviceMemory` 確保を一切行わずに既存の複数 UMA バッファ（最大 `46,272` トークン）へ 4ストリーム残差をストライピング配置し、MoE ヘッド外ループ（1ヘッドにつき SSD 読込1回・展開1回で全チャンクを処理）により SSD スワップなしで `0.3 ms` 台の露出 I/O 待ちを維持します。

### 4. RDNA 2 Wave64 専用シェーダ（全9本 `< 32 KiB`）
すべてのコンピュートシェーダを RDNA 2（`gfx1013`）の **`32 KiB` 命令キャッシュ上限未満** に収めた Wave64 専用コードとして実装しています。
* **`BM=64 × BN=128`（`4×8` レジスタブロッキング）＆GL2 スイズリング GEMM（`28,612 B` / 厳密版 `32,184 B`）**：出力タイル幅を倍化した `4×8` レジスタブロッキングにより LDS 読込あたりの演算密度を `2.67 FMA / ds_read_b64` へ引き上げて従来の `50.0%` 天井を突破（`QKV` `11.00 TFLOPS = 53.5%`・`Dense GU` `11.04 TFLOPS = 53.7%`・MoE `W_down` `9.54 TFLOPS = 46.4%`）しつつ、活性 `X` 読込・MoE 間接参照・バリア数を半減しています。トランク GEMM の `GROUP_Y = 4` 2D GL2 スイズリングと `merge_w` 3経路 BF16 残差加算融合を備え、実行時フラグで高速 256要素 `v_pk_fma_f16` 累積（`balanced`）と厳密 32要素 FP32 フラッシュ（`exact`、`BM=128` 基準と 1ステップ 40層で `max_abs = 0.0` ビット一致を確認）を切り替えられます。
* **4-WG/WGP バンク競合ゼロ＆完全アンロール `v_pk_fma_f16` FlashAttention（`31,524 B`）**：RDNA 2 WGP（128 KiB LDS）上で `4 WGs/WGP`（`16 Wave64/WGP`、108 VGPR）を維持しつつ、`s_kv` の2方向バンク競合解消と転置 `f16vec4 s_p4` の2行一括読込（`P @ V` 重み LDS 読込 `-50%`）、`Q @ K^T` および `P @ V` の両ホットループ完全アンロールにより Attention 実行時間を `19.08s`（`8.01 TFLOPS / PS5`）へ短縮しています。
* **融合カーネル・連続生成＆サブカテゴリ別 GPU タイムスタンプ計測**：8レーン協調 `FWHT-32 NF3 / NF4 / Q8_0` 通信量子化（`29,064 B`）、16重み一括 `dwordx4` `W3A8 / W4_INT8 → INT8` 展開＆完全 GPU `PreAdapter`（`30,932 B`）、ゼロバリア `mHC`＋`RMSNorm + ConvRot-256` 融合（`32,264 B`）、送受信スレッド常駐化による PS5 再起動なしの連続クリップ生成に加え、Vulkan ハードウェアタイムスタンプ（`--profile-kernels`）でトランク種類別・MoE・Attention の GPU 実稼働時間を `/health` から分離計測できます。

### 5. 蒸留 LoRA 事前融合・メモリ＆HTTP 安全保護
* **6ステップ蒸留 LoRA**：モデル変換時に `magi2_dmd2_v3_4-6step_WIP_g0042` を FP32 で事前融合し、CFG 不要の 6ステップ Euler サンプリング（`video_shift=7.0`, `audio_shift=3.0`）で生成します。
* **システム保護**：PS5 の 1バンク `<= 1.987 GiB` 制限と OS 空きメモリ安全フロア（Direct `>= 1,024 MiB` / Flexible `>= 264 MiB`）を起動時に検証します。HTTP（`:8090`）および RPC（`:8091`）はヘッダ長 `<= 16 KiB`・`Content-Length <= 128 MiB` を強制し、過大なリクエストはメモリ確保前に `413 Payload Too Large` で拒否します。

---

## 品質検証と再現測定

* **実機潜在比較（同一量子化重み `W4_INT8` + `W3A8` 基準）**：6ステップ完走後の潜在表現（`v_lat` / `a_lat`）において、既定 `--preset balanced`（`418.05秒`）は `--preset exact` 基準比で **映像 `cos = 0.9131`（`PSNR = 22.40 dB`）・音声 `cos = 0.9703`（`PSNR = 25.26 dB`）**、`--preset exact` は全ステップ `Q8_0` 通信基準（`911.45秒`）比で **映像 `cos = 0.9162`・音声 `cos = 0.9606`** です。また `--preset balanced` 6ステップ実行直後に PS5 を再起動せず `--preset exact` へ戻した 1ステップ検証では、映像・音声とも **`cosine = 1.000000`・`max_abs = 0.000000`（`PSNR = inf dB`）** で元の `exact` 出力にビット一致することを確認しています。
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

# 6. PS5 × 2台による音声・映像同時生成（既定: --preset balanced / 厳密: --preset exact / 4step確認: --preset turbo）
#    --seconds 10.0 等の長尺指定（最大 46,272 トークン: 640x352 で約16秒 / 512x288 で約24秒）も単一パスで連続生成可能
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
  * **Default `--preset balanced` (6 steps, 100% Exact Full-Attention & Full `Top-8` MoE)**: **`6m 58.0s`** (`418.05s` Dual-PS5 denoising, **`1.742s / layer`** average, **`1.728–1.745s / layer`** on Steps 1–5 & **`1.758–1.760s / layer`** landing; **`~7m 05.0s`** cached end-to-end with `~6.9s` pre-warmed host VAE decode & MP4 mux).
  * **Strict `--preset exact` (6 steps, 32-elem FP32-flush `BM=64×BN=128` GEMM, verified bit-identical `max_abs = 0.0` on 1-step 40L including live zero-restart revert after `balanced`)**: **`2.002–2.074s / layer`** on `Q8_0` landing steps (`< 1.96s / layer` on `q4_hybrid` steps).
  * **Single-Pass Continuous Long-Video Mode (`15,361..46,272 tokens`, zero SSD swap, zero runtime `VkDeviceMemory` reallocation)**: Clips `<= 15,360` tokens stay on the untouched `6m 58.0s` fast path; longer requests automatically stripe 4-stream BF16 residuals across already-allocated boot UMA banks in `Tc = 7,680`-row chunks with Head-Outer single-read/single-unpack MoE streaming (**`10.0s` continuous `640×352 @ 12.5 fps` = `28,782` tokens in `21m 13.4s` / `1,273.42s`, `0.31–0.32 ms` exposed NVMe wait across 40 layers**; supports up to **`~16.0s` at `640×352`** and **`~24.6s` at `512×288`** with zero-restart switching between short and long clips).
* **Key Design**: Full-40L 50/50 `SP + TP` sharding (`20.56 TFLOPS FP32` / `41.12 TFLOPS FP16` combined), persistent full-duplex RPC threads for zero-restart continuous clip generation, Onion WB `HOST_CACHED` separated RX/AG wire buffers over unidirectional 2-socket TCP with 6-chunk zero-starvation `Tr1 RS`, 2-chunk async `RS_Sum`, 4-stage `25%→50%→75%→100%` `Tr2 AG` (`75% Split-KV`), 8-core `CpuParallelTeam` bucketing, modality-aware Quad-Block `UFP8-E5M3` `FWHT-32 NF3 (13.0 B/blk) -> NF4 (17.0 B/blk)` video wire sync with 100% `Q8_0 (36.0 B/blk)` audio/text preservation, `4+4` balanced 4-ring NVMe streaming + 3-bank MoE unpack arena (`4,242 MiB` workspace), `BM=64 × BN=128` (`4×8` register-blocked, `2.67 FMA/LDS`) `GROUP_Y=4` GL2 band-swizzled GEMM (`53.5–53.7%` peak Trunk utilization), conflict-free 4-WG/WGP unrolled `Q@K^T` & `P@V` `v_pk_fma_f16` FlashAttention (`31,524 B`, `8.01 TFLOPS/PS5`), execution-isolated per-sub-category Vulkan GPU timestamp profiling, and bounded `128 MiB` HTTP/RPC `413` protection.
