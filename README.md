# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる専用推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC 側はテキストエンコードと最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB という限られた統合メモリと 1GbE LAN 環境のなかで実用的な速度を引き出すため、PS5 の RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に使い切る設計になっています。

---

## 実機での生成速度（現行版 v9）

標準ベンチマーク条件（解像度 **`640×352`**・長さ **`5.0秒`**・**`12.5 fps`**・**`6ステップ`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**・**全6ステップ 100% 厳密 Full-Attention（`Spark` オフ）**・フル `Top-8` MoE）における、PS5 × 2台の実測値は以下のとおりです。

| 項目 | 実測値 | 備考 |
| :--- | :--- | :--- |
| **PS5 × 2台 推論時間（`q4_hybrid`・6ステップ合計）** | **`11分26.5秒`**（`686.50秒`） | **全ステップ 100% Full-Attention** で v8.1 `Spark` 版（`682.93秒`）と同等速度を達成（初期構成比 **約 25.8倍**、Full-Step-6 全40層 `Q8_0` 時は `11分54.5秒` / `714.48秒`） |
| **1レイヤーあたりの処理時間（Full-Attention・Steps 1〜5）** | **`2.77〜2.85秒 / レイヤー`**（最速 `2.773秒`） | 100% 厳密 Full-Attention 時（`110.94〜113.89秒 / step`、v7 Full-Attn `3.36〜3.39秒` 比 **`-0.58秒 / レイヤー`**） |
| **1レイヤーあたりの処理時間（最終 Step 6 要所 `Q8_0` 着地時）** | **`3.13秒 / レイヤー`** | Step 6（`125.02秒`、100% Full-Attention ＋ 先頭2層・最終10層 `Q8_0`） |
| **PS5 × 2台 推論時間（全ステップ完全 `q8_0`・Full-Attention 時）** | **`15分11.4秒`**（`911.45秒`・**`3.80秒 / レイヤー`**） | 全240層すべて `Q8_0` 通信＋Full-Attention（v3 基準 `26分58.6秒` / `1,618.58秒` から **約 1.78倍** 高速化） |
| **PS5 内蔵 NVMe SSD 実測読込速度** | **`約 2,365 MiB/s`**（`約 2.31 GiB/s`） | 全36層 MoE バンドルを 16KiB 境界 `O_DIRECT` でゼロコピー転送 |
| **ホスト前後処理（テキスト特徴抽出＋映像・音声デコード）** | **キャッシュ時 `約 11.1秒`**（初回 `1分28.7秒`） | プロンプトキャッシュ＋GPU/CPU 並列 VAE デコード＋MP4 結合 |
| **量子化済 Full-Attention 基準（v3）との潜在コサイン類似度** | **映像 `0.9428` ／ 音声 `0.9935`** | 同一量子化重み・100% Full-Attention・音声/テキスト常時 `Q8_0` 下での 4,096 エキスパート離散 `Top-8` 軌道差を含む実測値（前半音声区間は `0.9982〜0.9992` 一致。無圧縮 `BF16` 比ではない点に注意） |

---

## 主な仕組みと改修内容

初期のパイプライン分割構成から現行版（v9）に至るまでに積み重ねた、主な設計と高速化のポイントです。

### 1. 全40層の 50/50 並列分割（`SP + TP`）と 100% 厳密 Full-Attention デフォルト化
前半20層と後半20層を別々の PS5 に分けて順番待ちする旧方式ではなく、**全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置する Tensor Parallel 構成**を採っています。これにより、2台の GPU（2台合計 **`20.56 TFLOPS (FP32)` ／ `41.12 TFLOPS (FP16)`**・`896 GB/s GDDR6`）と 2台の内蔵 SSD が最初から最後まで同時にフル稼働します。

さらに v9 では、トランク事前展開・デュアル MoE 展開バンク・Pre-Gather 融合の無劣化高速化によって浮いた時間を活かし、**近似スパース Attention（`Spark`）をデフォルトでオフにして全6ステップ・全40層を 100% 厳密な Full-Attention で実行**します（`--enable-spark` 指定時のみ有効化可能）。1レイヤー4回（`Q4` 時合計約 `1.06秒`、`Q8_0` 時合計約 `1.90秒`）発生する全二重 LAN 通信の裏には以下の GPU 演算・事前展開を重ねています（なお、全層 `q8_0` 実行時は `3.80秒 / レイヤー` と `q4_hybrid` 比で約 `+0.99秒 / レイヤー` 増えることから分かるとおり、通信時間はまだ完全には隠蔽し切れておらず `/health` の `v5_last_step_profile` で4区間それぞれの `wait_async` 露出待ち時間を個別計測できます）。
* **`Transition 1 RS` 裏（順方向完全一致 Split-Query FlashAttention ＋ 全6種 MoE トランク事前展開）**：通信前は `Peer-Half` の FlashAttention のみを計算し、`Own-Half` の Full-Attention（`T <= 16,384` では KV 順序を反転させない順方向一括 Pass 1 で `3.84 GB/step` の中間 GDDR6 読み書きを削減、超長尺時は Split-KV マージ）＋`ConvRot-256(Own)`＋出力射影 `prj_w(Own)` に加え、**既存の `288 MiB` 展開領域を分割した 10スロット・トランク展開アリーナ（追加メモリ `+0 B`）へ当該層の MoE トランク重み6本すべて（`split_w`, `s_gu`, `m_gu`, `s_dn`, `m_dn`, `merge_w`）を事前展開**します。これにより露出したトランク展開と重複再展開を 100% 排除しています。
* **`Transition 1 AG` / `Transition 2 RS` 裏（デュアル MoE 展開バンク単一展開＆早期 SSD 先読み）**：**`769 MiB × 2面` の MoE 専用展開バンク（`ws_moe_unpack_buf_[0..1]`）** を常駐させ、`Q4` 通信時でも `Tr1 AG` 裏で **2ヘッド（`Head 0 -> bank 0`, `Head 1 -> bank 1`）** を先行実行・保持したまま、空いた `ring[0..1]` へ即座に **`Heads 3, 4` の NVMe SSD DMA を前倒し発行**します。直後に `Heads 0(Peer) + 1(Peer) + 2(Full)` を単一 Vulkan バッチで一括実行し、終盤は `Heads 5, 6` 実行裏で `Head 7` の DMA を完了させつつ `Head 6 (bank 0)` と `Head 7 (bank 1)` の両方を `Tr2 RS` 裏へ再利用することで、**全8ヘッドの重複アンパックと SSD 待ちバブルを完全にゼロ**にしています。
* **`Transition 2 AG` 裏（次層 Attention 先行計算 ＋ `prj_w` 事前展開）**：次レイヤーの `Own-Half` QKV 射影・RoPE と同時に、**次レイヤーの出力射影 `prj_w` を専用スロットへ事前展開**します（`T > 16,384` の超長尺時は加えて Split-KV Phase A を先行実行します）。

### 2. モダリティ認識 `FWHT-32 Hadamard-NF4` ＋ 音声・テキスト常時 `Q8_0` ハイブリッド通信（`q4_hybrid`）
1GbE LAN 上のノード間同期では、映像トークン領域に対し 32要素ブロック単位で `subgroupShuffleXor` による **8レーン協調 32点高速ウォルシュ・アダマール変換（`FWHT-32`、LDS 使用ゼロ・2のべき乗スケーリング `0.25 × 0.125 × 32 = 1.0`）** を適用してから、回転後のガウス分布に合わせた **16段階対称ミッドライザー `NF4`（`20 B / 32要素`）** で量子化しています。これにより外れ値スパイクを平坦化しつつ、`Q8_0`（`36 B / 32要素`）比で **映像ブロックの LAN パケットサイズを 44.4% 削減** しました。

さらに v9 の `--wire-quant q4_hybrid` では、全ステップ・全レイヤーで **MoE エキスパート選択を 100% フル `Top-8`・Attention を 100% Full-Attention のまま維持** しつつ、モダリティ認識ハイブリッド通信を適用します。
* **音声・テキストトークン（常時 100% 厳密 `Q8_0`）**：全トークンの約 2.0%（`313 / 15,273` トークン）を占める音声・テキストブロックは、通信時間への影響が `+0.4%` 未満である点を活かし、**全ステップ・全40層のすべての通信で常に高精度な `Q8_0`（`36 B/blk`）で伝送**して 4bit 量子化ノイズの混入を防ぎます。
* **先頭・末尾のマルチモーダル層（Layers `0, 1, 38, 39`）および最終着地ステップ（Step 6）**：先頭・末尾層は映像も含め全ステップで **`Q8_0`** を使用し、最終 Step 6 では **先頭2層（`0, 1`）＋最終10層（`30..39`）の映像ブロックも自動的に `Q8_0` へ引き上げて高精度着地** させます（全層・全ステップ完全 `Q8_0` 固定の `--wire-quant q8_0` も選択可能です）。

### 3. PS5 の 16KiB ページ境界に合わせたゼロコピー `O_DIRECT` SSD ストリーミング
1台あたり約 96 GiB ある MoE エキスパート重みは PS5 のメモリに常駐できないため、内蔵 Gen4 NVMe SSD から毎ステップ読み出す必要があります。PS5（FreeBSD ベース）のハードウェア `O_DIRECT` は `16,384 バイト（16 KiB）` 境界が必須となるため、通常の 4KiB 単位の読み込みでは OS のバッファキャッシュ経由にフォールバックし、実効速度が約 `615 MiB/s` で頭打ちになっていました。

現行版では、既存の `.mg2moe` バンドルの 1ヘッド分（`357,564,416 B`）が厳密に `16 KiB` の整数倍である性質を活かし、**ファイルを再構築することなく `16 KiB` 境界で GPU 可視メモリ（`VkDeviceMemory`）へ全8コア並列（`QD=8`）のゼロコピー DMA を行い、Vulkan バッファ記述子側で `+8,192 B` オフセット参照する仕組み**を実装しています（8ファイル分割ストライプ形式 `MG2STRP1` もサポート）。

これにより PS5 実機でのコールドリード速度が **約 `615 MiB/s` → 約 `2,365 MiB/s`（約 `2.31 GiB/s`、約 3.85倍）** に向上し、**3スロットのリングバッファによる連続先読み**（`Head 0` 実行前の早期 `Head 3` 先読み＋通信裏での次レイヤー先頭3ヘッド先読み）と組み合わせることで、1ステップ約41秒分の SSD 読み込みをすべて GPU 演算の裏へ隠蔽しました。

### 4. RDNA 2 Wave64 専用シェーダ最適化（レジスタ先読みソフトウェアパイプライン GEMM・FlashAttention）
PS5 の RDNA 2 GPU（`gfx1013`）の特性に合わせ、8種類すべてのコンピュートシェーダを **`32 KiB` の命令キャッシュ（SQC I-cache）上限未満**に収めた Wave64 専用シェーダ（`spirv-opt -O` によるレジスタ昇格済）として実装しています。

* **100% 厳密 GQA FlashAttention（オプション `--enable-spark` 対応）**：タイルサイズ `BM_Q=64 × BN_KV=32`（`30.75 KiB` LDS）、128bit ベクトル転送（`uvec4`）、64bit LDS 読み出し（`ds_read_b64`）による `2×4` / `4×2` レジスタタイリング、8レーン協調 Softmax、通信裏隠蔽用 Split-Query / Split-KV を備え、デフォルトで全トークン・全層 100% 厳密な Full-Attention を実行します（`--enable-spark` 指定時のみ出力ゲート重み付き `Spark` スパース Attention を選択可能）。
* **MoE `Pre-Gather` 直接融合・ソフトウェアパイプライン `128×64` GEMM＆SGPR 空行スキップ**：`W_gate_up`（`op_mode == 2`）内部で `tok_ids` から `split_linear` 出力を LDS へ直接ギャザーする **Direct `Pre-Gather` 融合**により、中間 `sorted_x` バッファ（`-118.5 MiB`）と `1層あたり約 2.0 GB` の GDDR6 読み書きおよび 8回のディスパッチ/バリアを削減しています。さらに、`k0 + 32` のレジスタ先読みと `k0` の LDS 積和（`v_pk_fma_f16` → 外側 FP32 加算）を重ねるソフトウェアパイプライニングと、少トークン MoE タイル（`< 128` 行）での **Wave 分岐ゼロの SGPR 16行サブタイル早期スキップ**を実装しています。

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
| **単一展開+NF4 (v7)** | MoE 専用バンク単一展開再利用、`ConvRot` 隠蔽、`FWHT-32 Hadamard-NF4` | `3.04秒` | `3.36〜3.39秒` | `13分14.9秒` (`794.9s`, `22.3×`) | `11.1秒` (キャッシュ時) |
| **Split-KV+SW-GEMM (v8.1)** | Split-KV/Query 通信隠蔽、SW パイプライン GEMM、`Head 7` SSD 裏隠蔽 | `2.74〜2.82秒` | `2.87〜2.88秒` | `11分22.9秒` (`682.9s`, `26.0×`) | `11.1秒` (キャッシュ時) |
| **現行版 (v9)** | **10スロットトランク事前展開、2面 MoE 展開バンク＋早期 `Heads 3,4` 先読み、`Pre-Gather` GEMM 融合、音声/テキスト常時 `Q8_0`、全ステップ 100% Full-Attention デフォルト化** | *(オフ / 100% Full-Attn)* | **`2.77〜2.85秒`** | **`11分26.5秒`** (`686.5s`, **`25.8×`**) | **`11.1秒`** (キャッシュ時) |

---

## 品質比較の根拠と再現測定手順

本リポジトリで記載している潜在表現（`v_lat` / `a_lat`）のコサイン類似度・RMSE は、**同一の量子化重み（`W4_INT8` トランク ＋ `W3A8` MoE ＋ 事前融合 DMD2 LoRA・フル `Top-8` MoE）を用いた初期 Full-Attention + `Q8_0` 実行（v3、FP32 累積 GEMM）を基準（`--ref`）とした場合の、ハイブリッド `f16vec2 -> FP32` GEMM 累積・`q4_hybrid` 通信および 4,096 エキスパート離散 `Top-8` ルーティング軌道差を含めた実測比較値**です。

* **離散 `Top-8` MoE ルーティングの軌道感度と無劣化性検証**：MAGI-2 は 36層の MoE 層それぞれに 4,096 個（**16ヘッド × 256個**）のエキスパートを持ち、6ステップ合計で 1トークンあたり **3,456 回の離散 `Top-8` 選択（合計 27,648 エキスパート枠）** を行います。エキスパート選択の切り替わりを固定した6層・6ステップ制御実験（`tests/test_ps5_magi2.py` の `test_10_v9_6layer_6step_overlapped_parity_and_defaults`：`E=8, K=8`・16ヘッド）では、v9 のオーバーラップ実行（`Q8_0`）と非オーバーラップ `BF16` 参照実行の潜在一致度は **映像 `cos = 0.9998` ／ 音声 `cos = 0.9998`** と実質一致します。一方、実機40層・4,096 エキスパート環境では `1e-4` 未満の丸め差でも境界順位（8位と9位）のエキスパート選択が分岐し、刀を振る瞬間などのアクション・効果音タイミングが数フレーム前後するため、固定時刻同士の点対点比較では映像 `cos ≈ 0.943`・音声 `cos ≈ 0.9935`（抜刀前の環境音区間 `0〜2秒` では `audio_cos = 0.9982〜0.9992`）となります。
* **元の無圧縮 `BF16`（482B・約 964 GB）との比較について**：482B 無圧縮 `BF16` モデル単体での推論には約 1 TB クラスの GPU メモリを要するため、本環境（コンシューマ PC + PS5 × 2台）では無圧縮 `BF16` フルモデルの潜在出力との直接比較は行っていません。なお、重み量子化（`W4_INT8` / `W3A8`）自体の単体テンソル復元精度および 4〜6層ミニ構成での `FP32`/`BF16` 参照実装とのエンドツーエンド一致度（`cos > 0.998`）は `tests/test_ps5_magi2.py`（`test_03` / `test_07` / `test_08` / `test_10`）で検証しています。
* **実機チェックポイント同士の再現測定**：`tools/magi2_client_pipeline.py` は推論完了時に `<出力名>.latents.pt`（`v_lat` `[48, 17, 22, 40]`・`a_lat` `[224, 64]`）を自動保存します。同梱の `tools/compare_magi2_latents.py` で FP64 精度のコサイン類似度・RMSE・MAE・PSNR をそのまま再現できます。

```bash
# 例: 初期 Full-Attention + Q8_0 基準 (v3) と現行版 v9 (100% Full-Attention + モダリティ認識 q4_hybrid) の潜在一致度を比較
python3 tools/compare_magi2_latents.py \
  --ref /path/to/ps5_magi2_v3_full_attn_q8.latents.pt \
  --cand /path/to/ps5_magi2_v9_full_attn_q4_hybrid.latents.pt
# => Video : cosine=0.942775  rmse=0.377565  psnr=24.147 dB
# => Audio : cosine=0.993516  rmse=0.099624  psnr=31.478 dB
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

# 5. Head (TP0) / Tail (TP1) 両 PS5 向けのステージングディレクトリ作成（既定 --wire-quant q4_hybrid）
python3 tools/stage_magi2_runtime.py \
  --stage-dir /path/to/magi2-stage \
  --build-dir /path/to/magi2-build \
  --converted-dir /path/to/magi2-packed-w3a8 \
  --tail-ip <TAIL_PS5_IP>

# 6. PS5 × 2台による音声・映像同時生成（既定: 100% Full-Attention + q4_hybrid、640×352・5.0秒・12.5fps・44.1 kHz ステレオ MP4 出力）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 --steps 6 \
  --host-device auto \
  --out /path/to/output.mp4
```

---

## ディレクトリ構成

* `config/` — 専用 Title ID `PPSA99196` の全40層 `SP+TP`（`TP=2`）トポロジ・ポート・HTTP ボディ上限（`128 MiB`）・メモリ安全上限（Direct `>= 1,024 MiB` / Flexible `>= 264 MiB` 空き維持）・モデル構造定義。
* `native/shaders/` — RDNA 2 `gfx1013` Wave64 向け GLSL コンピュートシェーダ（全8本すべて `< 32,768 B` 命令キャッシュ上限内）：
  * `ps5_magi2_v3_gemm.comp` — Direct MoE `Pre-Gather` 融合・レジスタ先読みソフトウェアパイプライン＋SGPR 空行スキップ対応 `BM=128 × BN=64`（SwiGLU7 融合時 `128×32`）ワイド GEMM（`32,184 B`）。
  * `ps5_magi2_v3_tp_comm.comp` — モダリティ認識（映像 `FWHT-32 Hadamard-NF4` ＋ 音声/テキスト常時 `Q8_0`）8レーン協調 `SP+TP` 通信コーデック、`PostAdapter` 出力正規化、オプション `Spark` ブロック選択（`30,976 B`）。
  * `ps5_magi2_v3_flash_attn.comp` — モダリティ別 QK-RMSNorm + 4軸 FourierRoPE + Split-KV 2フェーズ Online-Softmax マージ対応 `BM_Q=64 × BN_KV=32` レジスタタイル化 GQA FlashAttention（`30,280 B`）。
  * `ps5_magi2_v3_unpack_rot.comp` — LDS コードブック先読み＆恒等スロット対応 `W3A8` / `W4_INT8` → `INT8` 展開、Wave64 `ConvRot-256`、映像 `Top-6` 動的枝刈り対応 GPU Router Top-K、128-bit MoE Gather/Scatter（`25,980 B`）。
  * `ps5_magi2_rmsnorm_mhc.comp` — `BF16` / FP32 4ストリーム `mHC`（24-logit 融合射影 + Sinkhorn-20 混合）およびモダリティ `RMSNorm`（`25,048 B`）。
  * `ps5_magi2_rope_sink_gqa.comp`, `ps5_magi2_swiglu7_iq4.comp`, `ps5_magi2_moe_iq2.comp` — 旧 `IQ4_XS` / `IQ2_XS` / `QTIP` 互換シェーダ。
* `native/magi2/` — C++20 ネイティブ推論サーバー本体（`main.cpp`, `magi2_engine.hpp`, `magi2_vulkan_backend.hpp`, 16KiB 境界 `QD=8` ゼロコピー `O_DIRECT` 読込＆3リング先読み `magi2_direct_io.hpp`, 非対称全二重 RPC `magi2_dual_rpc.hpp`, `magi2_format.h`, `magi2_quants.h`）。
* `tools/` — C 量子化コア（`magi2_quantizers.c`）、並列ダウンローダ（`download_magi2_assets.py`）、DMD2 事前融合パッカー（`convert_magi2.py`）、PS5 FSELF ビルダ（`build_magi2_ps5_server.py`）、ステージャ（`stage_magi2_runtime.py`）、スタンドアロン映像/音声 VAE（`turbo_vaed_standalone.py`, `ear_vae_standalone.py`）、クライアントパイプライン（`magi2_client_pipeline.py`）、潜在一致度比較ツール（`compare_magi2_latents.py`）。
* `tests/` — 分離契約・シェーダサイズ・量子化精度・Dual-PS5 RPC・Vulkan GPU `TP=2`（Split-KV / `q8_0` / `q4_hybrid` / `Top-8` 動的枝刈り）・HTTP `413` 防御を検証する単体テストスイート（`test_ps5_magi2.py`）。

## ライセンス

本リポジトリのソースコードは MIT ライセンス（`LICENSE`）で公開しています。上流モデル `sand-ai/MAGI-2` の重みおよび生成物には **Sand AI MAGI Model Community License Agreement v1.0**（非商用・詳細は `NOTICE`）が適用されます。

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~28B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (`gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `16 KiB`-page aligned `QD=8` zero-copy Gen4 NVMe `O_DIRECT` expert streaming.

### Measured Performance (v9 · `640×352` · `5.0s` · `12.5 fps` · `6 steps` · `15,273 tokens` · 44.1 kHz Stereo Audio · 100% Exact Full-Attention · `q4_hybrid` · Full `Top-8` MoE)

* **6-Step Dual-PS5 Denoising Time (`100% Exact Full-Attention`)**: **`11m 26.5s`** (`686.50s` total on `q4_hybrid` — **`25.8×` faster** than the initial `4h 55m 30s` pipeline baseline, matching v8.1's `Spark` sparse-attention runtime `682.93s` within `0.5%` while running **100% Exact Full-Attention across all 6 steps**; **`15m 11.4s` / `911.45s` (`3.80s / layer`)** in pure all-step `--wire-quant q8_0` mode, `1.78×` faster than v3's `1,618.58s`).
* **Per-Layer Latency (`100% Exact Full-Attention`)**: **`2.77–2.85s / layer`** (`2.773s / layer` / `110.94s` fastest Full-Attention step, down from `3.36–3.39s / layer` in v7 and `2.87–2.88s / layer` in v8.1) across Steps 1–5, and **`3.13s / layer`** (`125.02s`) on targeted `Q8_0` landing Step 6 (`11m 54.5s` / `714.48s` when upgrading all 40 layers of Step 6 to `Q8_0`).
* **On-Console Cold NVMe Throughput**: **`2,365.6 MiB/s`** (`~2.31 GiB/s`, `3.85×` faster than 4KiB fallback) across all 36 MoE layers via zero-rewrite `16 KiB`-page `QD=8` `O_DIRECT` DMA into `VkDeviceMemory` (`+8,192 B` `VkBuffer` lead offset) with 3-ring continuous prefetching (early `Heads 3, 4` NVMe DMA launched inside `Tr1 AG` + fused `Heads 5, 6` GPU batch hiding `Head 7` NVMe DMA).
* **Host Pre/Post Bridge**: **`~11.1s`** with prompt SHA-256 cache (`1m 28.7s` cold) via concurrent GPU `MAGI-2-TurboVAED` + preloaded CPU `EAR_VAE` 44.1 kHz stereo decoding.
* **Trajectory & Approximation Parity**: With discrete `Top-8` expert switching held fixed (`E=8, K=8`, 16 heads), v9's overlapped engine matches lossless non-overlapped `BF16` at **`video_cos = 0.9998` / `audio_cos = 0.9998`** across 6 layers and 6 steps (`test_10_v9_6layer_6step_overlapped_parity_and_defaults` in `tests/test_ps5_magi2.py`). Across the full 40-layer, 4,096-expert/layer (**16 heads × 256 experts/head**, `3,456` discrete `Top-8` selections = **`27,648` expert slots/token** across 6 steps) Dual-PS5 run, comparing against the initial FP32-accumulated `v3` checkpoint yields **`video_cos = 0.9428`** (`RMSE = 0.3776`) and **`audio_cos = 0.9935`** (`RMSE = 0.0996`, with pre-slash ambient audio chunks matching at `audio_cos = 0.9982–0.9992`), reproducibly measured via `python3 tools/compare_magi2_latents.py`.

### Core Architecture

1. **40-Layer 50/50 `SP + TP`, 10-Slot Trunk Pre-Unpack Arena (`+0 B` RAM) & Dual Co-Resident MoE Banks**: Shards all 40 layers 50/50 across both PS5 consoles with **100% Exact Full-Attention by default** (`--enable-spark` optional), partially overlapping the 4 full-duplex LAN windows per layer (with per-window `wait_async` vs GPU overlap microseconds exposed in `/health` `v5_last_step_profile`). Pre-unpacks all 6 MoE trunk matrices into a 10-slot partition of `ws_w_i8_` behind `Tr1 RS` alongside forward-order Split-Query `Own-Half` Full-Attention, pre-unpacks Layer `l+1`'s `prj_w` behind `Tr2 AG`, and uses **two `769 MiB` co-resident MoE INT8 banks (`ws_moe_unpack_buf_[0..1]`)** to overlap 2 MoE heads inside `Tr1 AG` (freeing `ring[0..1]` early for `Heads 3, 4` NVMe DMA) and reuse both `Heads 6, 7` across `Tr2 RS` with zero duplicate unpacks.
2. **Modality-Aware `FWHT-32 Hadamard-NF4` (`q4_hybrid`) with Always-Exact `Q8_0` Audio & Text (`100% Full Top-8 MoE`)**: Applies zero-LDS 32-point Walsh-Hadamard rotation + 16-level symmetric mid-riser `NF4` (`20 B / 32 elems`, `-44.4%` LAN traffic) only to Video prefix blocks on middle MoE layers while keeping **100% of Audio and Text blocks in exact `Q8_0` (`36 B / 32 elems`) across every step and every layer**, plus edge-layer (`0, 1, 38, 39`) and final-step (`0, 1, 30..39`) `Q8_0` video landing.
3. **Direct `Pre-Gather` Software-Pipelined `128×64` GEMM, Zero-Stall `16 KiB` `QD=8` `O_DIRECT` NVMe Streaming & HTTP Safety**: Fuses MoE `tok_ids` gathering directly into `W_gate_up` (`-118.5 MiB` workspace RAM, `-2.0 GB/layer` GDDR6 R+W), overlaps register-prefetched VMEM loads (`k0 + 32`) with LDS `v_pk_fma_f16` VALU (`k0`) plus divergence-free SGPR 16-row sub-tile skipping, and enforces PS5 memory floors alongside bounded `<= 128 MiB` HTTP/RPC payload checks (`413 Payload Too Large`).
