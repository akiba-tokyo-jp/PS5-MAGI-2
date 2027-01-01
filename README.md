# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる専用推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC 側はテキストエンコードと最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB という限られた統合メモリと 1GbE LAN 環境のなかで実用的な速度を引き出すため、PS5 の RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に使い切る設計になっています。

---

## 実機での生成速度（現行版 v11）

標準ベンチマーク条件（解像度 **`640×352`**・長さ **`5.0秒`**・**`12.5 fps`**・**`6ステップ`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**・**全6ステップ 100% 厳密 Full-Attention（`Spark` オフ）**・フル `Top-8` MoE）における、PS5 × 2台の実測値は以下のとおりです。

| 項目 | 実測値 | 備考 |
| :--- | :--- | :--- |
| **PS5 × 2台 推論時間（`q4_hybrid`・6ステップ合計）** | **`9分20.1秒`**（`560.06秒`） | **v10 `581.34秒` 比 `-21.3秒` 短縮、v9 `686.50秒` 比 `-126.4秒`（`-18.4%`）短縮**（初期構成比 **約 31.7倍**。v10 との 1ステップ実機比較で映像 `cos 0.9993`・音声 `cos 0.9993` を確認） |
| **エンドツーエンド総所要時間（ホスト前後処理・MP4 結合込）** | **キャッシュ時 `約 9分31秒` ／ 初回 `約 9分52秒`** | **キャッシュなしの新規プロンプト初回実行でも 10分未満で完結**（初回プロンプト抽出 `18.8〜21.1秒` ＋ PS5 × 2台 `560.1秒` ＋ 並列 VAE デコード＆MP4 結合 `約 10.7秒`） |
| **1レイヤーあたりの処理時間（Full-Attention・Steps 1〜5）** | **`2.240〜2.299秒 / レイヤー`** | 1ステップ実測 **`2.240秒 / レイヤー`**（`89.58秒 / step` で 90秒切り）、6ステップ Steps 1〜5 平均 **`2.299秒 / レイヤー`**（全240層平均 **`2.334秒 / レイヤー`**） |
| **1レイヤーあたりの処理時間（最終 Step 6 要所 `Q8_0` 着地時）** | **`2.503秒 / レイヤー`**（`100.14秒`） | Step 6（100% Full-Attention ＋ 先頭2層・最終10層 `Q8_0`、v10 `2.553秒` 比 **`-0.05秒 / レイヤー`**、v9 `3.13秒` 比 **`-0.63秒 / レイヤー`**） |
| **露出通信待ち / NVMe SSD 待ち（1ステップ40層平均・Head 実測）** | **通信待ち `0.322秒 / 層` ／ SSD 待ち `0.015秒 / 層`** | 通信裏 GPU 重畳が `0.722` (v9) → `1.165` (v10) → **`1.302秒 / 層`**（v9 比 **`+80.2%`**）へ拡大し、露出 LAN 待ちを v10 比 **`-40.3%`**（v9 比 **`-62.3%`**、Tail 側も **`0.317秒 / 層`** で両機均衡）まで圧縮 |
| **PS5 内蔵 NVMe SSD 実測読込速度** | **`約 2,365 MiB/s`**（`約 2.31 GiB/s`） | 全36層 MoE バンドルを 16KiB 境界 `O_DIRECT` でゼロコピー転送＋1ヘッド単位ストリーミング FIFO 先読み |
| **ホスト前後処理（テキスト特徴抽出＋映像・音声デコード）** | **キャッシュ時 `約 10.7秒` ／ 初回 `約 29.5〜31.8秒`** | **初回 `Qwen3.5-27B` W4A8 特徴抽出を `1分28.7秒 → 18.8〜21.1秒`（約 `4.2〜4.7倍`）へ高速化**（GPU 常駐 LUT `BF16` 逆量子化＋1層先行非同期 SSD 先読み＋ROCm AOTriton SDPA） |
| **完全 `Q8_0` Full-Attention 実行（`911.45秒`）との潜在コサイン類似度** | **映像 `0.9159〜0.9551` ／ 音声 `0.9748〜0.9936`** | 全層 `Q8_0` 基準との6ステップ比較（v11: 映像 `0.9159`・音声 `0.9748`、v10 比では映像 `0.9126`・音声 `0.9800`。無圧縮 `BF16` 比ではない点に注意） |

---

## 主な仕組みと改修内容

初期のパイプライン分割構成から現行版（v11）に至るまでに積み重ねた、主な設計と高速化のポイントです。

### 1. 全40層の 50/50 並列分割（`SP + TP`）、`Tr1`/`Tr2` 2チャンク先行送信通信＆両機対称 `Split-KV`
前半20層と後半20層を別々の PS5 に分けて順番待ちする旧方式ではなく、**全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置する Tensor Parallel 構成**を採っています。これにより、2台の GPU（2台合計 **`20.56 TFLOPS (FP32)` ／ `41.12 TFLOPS (FP16)`**・`896 GB/s GDDR6`）と 2台の内蔵 SSD が最初から最後まで同時にフル稼働します。

近似スパース Attention（`Spark`）はデフォルトでオフとし、**全6ステップ・全40層を 100% 厳密な Full-Attention・フル `Top-8` MoE で実行**します（`--enable-spark` 指定時のみ有効化可能）。v11 では `/health` の 4区間個別プロファイラ（`v5_last_step_profile`）による実測に基づき、残っていた 1GbE LAN 通信待ちバブルをさらに 3 箇所から削り込みました（Head 実測で 1層あたりの通信裏 GPU 重畳量が `722.2 ms` (v9) → `1,165.4 ms` (v10) → **`1,301.6 ms`** へ **`+579.4 ms / レイヤー`** 拡大し、露出 LAN 待ちが `854.2 ms → 539.8 ms → 322.1 ms`、Tail 側も `846.3 ms → 492.2 ms → 317.3 ms` と両機 `4.8 ms / 層` 以内で完全均衡しています）。
* **`Transition 1 RS` ＆ `Transition 2 RS` 両対応の 2チャンク先行送信 ＋ `Tr1 AG` マイルストーン裏 MoE 重畳**：`Tr1 RS`（Attention 出力射影）に加えて **`Tr2 RS`（Dense `dn_w` および MoE 最終 `Head 7`＋`merge_w`＋3経路結合）でも `Peer-Half` を対称 `50/50` の 2チャンクに分割**し、`Heads 4..6 (Full Peer)` を `Head 7` の NVMe DMA 裏で完了させた直後に前半チャンクのみ先行計算して 1GbE NIC への非同期送信（`begin_async_staged`）を開始、その転送裏で後半チャンクの `Head 7 + merge_w + Wire Encode` を実行します。また `Tr1 AG` では前半チャンク到着マイルストーン（`wait_rx_milestone`）で `MoE_Pre(Peer Chunk 0)` に続けて **`Heads 0..2 (Peer Chunk 0)` の MoE GEMM まで `Tr1 AG` 後半の通信待ち裏へ前倒し重畳**し、`Tr1 AG` の露出待ちを `115.7 ms → 44.7 ms / 層`（`-61.3%`）へ圧縮しました。
* **`Transition 1 RS` 裏（順方向 Split-KV 後半結合 ＋ 全6種 MoE トランク＆`Heads 0..2` 先行展開）**：`Own-Half` の FlashAttention Pass 1＋`ConvRot-256(Own)`＋`prj_w(Own)`＋MoE トランク重み6本（`split_w`, `s_gu`, `m_gu`, `s_dn`, `m_dn`, `merge_w`）の事前展開を先に GPU 実行して `Heads 0..2` の SSD 転送完了と完全に重ねた直後、同じ `Tr1 RS` 通信待ち裏で **`Heads 0..2` の `W3A8 -> INT8` 展開まで完了させ、`Tr1 AG` が始まる前に空いた `ring[0..2]` へ `Heads 3..5` の NVMe DMA を前倒し投入**します。
* **生存期間排他エイリアシング 3面 MoE バンク（`-106 MiB` 省メモリ）＆ 先行アンパック即リング解放**：PS5 RADV の Vulkan 利用可能ヒープ上限（Device-Local `7.625 GiB` ＋ Host-Visible `3.50 GiB` ＝ 計 `11.125 GiB`）に余裕をもって収めるため、生存期間が重ならないバッファ同士のエイリアシング（`ws_branch_in_ = ws_branch_out_`、`ws_x_norm_ = ws_scratch_c_`、`bank[1]` への Dense 用 `slot 0` 相乗り、`bank[2]` への `ws_rot_x_ + QKV/Prj` 相乗り、半トークン `ws_moe_interm_`）により、GPU ワークスペース総量を従来の 2面バンク構成（`4,680 MiB`）より **`106 MiB` 小さい `4,574 MiB`** に抑えながら **`769 MiB × 3面` の MoE 展開バンク（`moe_unpack_banks: 3`）** を常駐化しました。さらに `Own ∪ Peer`（`Head 7` は `Peer0 ∪ Peer1 ∪ Own` 3集合）のアクティブエキスパート和集合による単一展開再利用と、**先行アンパック即リング解放（`Head 0 Peer1 + Head 3 展開` 直後に `Head 6`、`Head 4 展開` 直後に `Head 7` の SSD DMA を即座に連続投入）** により、`Tr1 AG` 裏で **3ヘッド（`Heads 0..2`）**・`Tr2 RS` 裏で **4ヘッド（`Heads 4..7`）** を重畳しつつ、露出 SSD 待ち（`nvme_wait_us`）を Head `15.0 ms / 層`・Tail `19.1 ms / 層` に抑えています。また次層の `Heads 0..2` 先読みは `Tr2 RS` 完了直後（`on_rs_done`）に発行し、`Tr2 RS` 全二重 TCP 通信と NVMe DMA のバス競合を回避しています。
* **`Transition 2 AG` 裏（Head / Tail 両機対称 50% `Split-KV` Phase A ＋ 次層 QKV / `prj_w` 先行計算）**：`Tr2 AG` 通信待ちバブルを活用し、次レイヤーの QKV 射影・RoPE・`prj_w` 事前展開に加えて、**Head（`TP0`: 前半 KV `[0 .. T_0)`）だけでなく Tail（`TP1`: 自機常駐の後半 KV `[T_0 .. valid)`）でも `during_tr2_ag_own` と `50%` 受信マイルストーンの両方で `Split-KV` Phase A を即時実行**します。中間状態として `l_A` で割る前の非正規化 FP32 アキュムレータ `(acc_A, m_A, l_A)` を保存し、次層 `Tr1 RS`（Phase B）で残りの半分と厳密結合することで、Tail 側の `Tr2 AG` 通信待ちを `219.0 ms → 98.1 ms / 層`（`-55.2%`）へ半減させました。

### 2. モダリティ認識 `FWHT-32 Hadamard-NF4` ＋ 音声・テキスト常時 `Q8_0` ハイブリッド通信（`q4_hybrid`）
1GbE LAN 上のノード間同期では、映像トークン領域に対し 32要素ブロック単位で `subgroupShuffleXor` による **8レーン協調 32点高速ウォルシュ・アダマール変換（`FWHT-32`、LDS 使用ゼロ・2のべき乗スケーリング `0.25 × 0.125 × 32 = 1.0`）** を適用してから、回転後のガウス分布に合わせた **16段階対称ミッドライザー `NF4`（`20 B / 32要素`）** で量子化しています。これにより外れ値スパイクを平坦化しつつ、`Q8_0`（`36 B / 32要素`）比で **映像ブロックの LAN パケットサイズを 44.4% 削減** しました。

さらに v9 の `--wire-quant q4_hybrid` では、全ステップ・全レイヤーで **MoE エキスパート選択を 100% フル `Top-8`・Attention を 100% Full-Attention のまま維持** しつつ、モダリティ認識ハイブリッド通信を適用します。
* **音声・テキストトークン（常時 100% 厳密 `Q8_0`）**：全トークンの約 2.0%（`313 / 15,273` トークン）を占める音声・テキストブロックは、通信時間への影響が `+0.4%` 未満である点を活かし、**全ステップ・全40層のすべての通信で常に高精度な `Q8_0`（`36 B/blk`）で伝送**して 4bit 量子化ノイズの混入を防ぎます。
* **先頭・末尾のマルチモーダル層（Layers `0, 1, 38, 39`）および最終着地ステップ（Step 6）**：先頭・末尾層は映像も含め全ステップで **`Q8_0`** を使用し、最終 Step 6 では **先頭2層（`0, 1`）＋最終10層（`30..39`）の映像ブロックも自動的に `Q8_0` へ引き上げて高精度着地** させます（全層・全ステップ完全 `Q8_0` 固定の `--wire-quant q8_0` も選択可能です）。

### 3. PS5 の 16KiB ページ境界に合わせたゼロコピー `O_DIRECT` SSD ストリーミング
1台あたり約 96 GiB ある MoE エキスパート重みは PS5 のメモリに常駐できないため、内蔵 Gen4 NVMe SSD から毎ステップ読み出す必要があります。PS5（FreeBSD ベース）のハードウェア `O_DIRECT` は `16,384 バイト（16 KiB）` 境界が必須となるため、通常の 4KiB 単位の読み込みでは OS のバッファキャッシュ経由にフォールバックし、実効速度が約 `615 MiB/s` で頭打ちになっていました。

現行版では、既存の `.mg2moe` バンドルの 1ヘッド分（`357,564,416 B`）が厳密に `16 KiB` の整数倍である性質を活かし、**ファイルを再構築することなく `16 KiB` 境界で GPU 可視メモリ（`VkDeviceMemory`）へ全8コア並列（`QD=8`）のゼロコピー DMA を行い、Vulkan バッファ記述子側で `+8,192 B` オフセット参照する仕組み**を実装しています（8ファイル分割ストライプ形式 `MG2STRP1` もサポート）。

これにより PS5 実機でのコールドリード速度が **約 `615 MiB/s` → 約 `2,365 MiB/s`（約 `2.31 GiB/s`、約 3.85倍）** に向上し、**1ヘッド単位完了通知のストリーミング FIFO プリフェッチャ（`enqueue` / `wait_seq`）＋先行アンパック即リング解放**と組み合わせることで、1ステップあたり約41秒分の SSD 読み込みをほぼ 100%（Head 側の露出待ち `33.3 ms / 40層` ＝ **`99.9%` 以上隠蔽**）GPU 演算と通信の裏へ重ね切りました。

### 4. RDNA 2 Wave64 専用シェーダ最適化（レジスタ先読みソフトウェアパイプライン GEMM・FlashAttention）
PS5 の RDNA 2 GPU（`gfx1013`）の特性に合わせ、8種類すべてのコンピュートシェーダを **`32 KiB` の命令キャッシュ（SQC I-cache）上限未満**に収めた Wave64 専用シェーダ（`spirv-opt -O` によるレジスタ昇格済）として実装しています。

* **100% 厳密 GQA FlashAttention（オプション `--enable-spark` 対応）**：タイルサイズ `BM_Q=64 × BN_KV=32`（`30.75 KiB` LDS）、128bit ベクトル転送（`uvec4`）、64bit LDS 読み出し（`ds_read_b64`）による `2×4` / `4×2` レジスタタイリング、8レーン協調 Softmax、通信裏隠蔽用 Split-Query / Split-KV を備え、デフォルトで全トークン・全層 100% 厳密な Full-Attention を実行します（`--enable-spark` 指定時のみ出力ゲート重み付き `Spark` スパース Attention を選択可能）。
* **MoE `Pre-Gather` 直接融合・ソフトウェアパイプライン `128×64` GEMM＆SGPR 空行スキップ**：`W_gate_up`（`op_mode == 2`）内部で `tok_ids` から `split_linear` 出力を LDS へ直接ギャザーする **Direct `Pre-Gather` 融合**により、中間 `sorted_x` バッファ（`-118.5 MiB`）と `1層あたり約 2.0 GB` の GDDR6 読み書きおよび 8回のディスパッチ/バリアを削減しています。さらに、`k0 + 32` のレジスタ先読みと `k0` の LDS 積和（`v_pk_fma_f16` → 外側 FP32 加算）を重ねるソフトウェアパイプライニングと、少トークン MoE タイル（`< 128` 行）での **Wave 分岐ゼロの SGPR 16行サブタイル早期スキップ**を実装しています。

### 5. ホスト初回プロンプト抽出高速化・6ステップ蒸留 LoRA 事前融合・メモリ＆HTTP 防御
* **GPU 常駐 LUT 逆量子化＆1層先行 SSD 先読みによる初回プロンプト抽出高速化**：ホスト側の `Qwen3.5-27B`（W4A8・62層）初回テキスト特徴抽出において、従来の PCIe 往復（GPU → CPU → GPU）と `int64` インデックス生成を廃止し、**GPU 常駐 `256×2` バイトペア LUT による直接 `BF16` 展開＆アダマール回転（`_dequant_w4a8_to_bf16_on_dev`）＋ バックグラウンドスレッドによる 1層先行 `safetensors` 非同期先読み ＋ ROCm AOTriton Flash/Mem-Efficient SDPA** を実装しました。これにより新規プロンプトの初回抽出時間を **`1分28.7秒〜1分45.6秒` → `18.8〜21.1秒`（約 `4.2〜5.6倍` 高速化）** へ短縮しています（2回目以降は SHA-256 キャッシュで `0.01秒`）。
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
| **100% Full-Attn 化 (v9)** | 10スロットトランク事前展開、2面 MoE バンク、`Pre-Gather` GEMM 融合、音声/テキスト常時 `Q8_0`、Full-Attn 既定化 | *(オフ / 100% Full-Attn)* | `2.77〜2.85秒` | `11分26.5秒` (`686.5s`, `25.8×`) | `11.1秒` (キャッシュ時) |
| **3面バンク+Split-KV (v10)** | 省メモリ3面エイリアス MoE バンク（`-106 MiB`・`Tr1 AG` 3H＋`Tr2 RS` 4H 重畳）、先行展開即リング解放＋FIFO SSD 先読み、2チャンク `Tr1 RS`/マイルストーン `AG`、順方向 `Split-KV` | *(オフ / 100% Full-Attn)* | `2.396秒` (平均 `2.422秒`) | `9分41.3秒` (`581.34s`, `30.5×`) | `10.7秒` (初回 `1分39秒`) |
| **現行版 (v11)** | **`Tr2 RS` 2チャンク先行送信、`Tr1 AG` マイルストーン裏 `Peer Chunk 0` MoE 重畳、Head/Tail 両機対称 50% `Split-KV`、ホスト GPU 常駐 LUT 逆量子化＋非同期先読み（初回抽出 `4.2〜5.6×`）** | *(オフ / 100% Full-Attn)* | **`2.240〜2.299秒`** (平均 `2.334秒`) | **`9分20.1秒`** (`560.06s`, **`31.7×`**) | **`10.7秒`** (初回込み総計 `9分52秒`) |

---

## 品質比較の根拠と再現測定手順

本リポジトリで記載している潜在表現（`v_lat` / `a_lat`）のコサイン類似度・RMSE は、**同一の量子化重み（`W4_INT8` トランク ＋ `W3A8` MoE ＋ 事前融合 DMD2 LoRA・フル `Top-8` MoE）を用いた Full-Attention + 全層 `Q8_0` 実行（`911.45秒`）および初期 FP32 累積 GEMM 実行（v3 `1,618.58秒`）を基準（`--ref`）とした場合の、`q4_hybrid` 通信・ハイブリッド `f16vec2 -> FP32` GEMM 累積および 4,096 エキスパート離散 `Top-8` ルーティング軌道差を含めた実測比較値**です。

* **v9 → v10 → v11 高速化の 1ステップ実機比較と制御実験**：実機40層・482B モデル上での同一プロンプトキャッシュ 1ステップ出力において、v9 フェーズ0（`111.08秒`）と v10（`96.08秒`）は `tools/compare_magi2_latents.py` で **映像・音声とも `cosine = 1.000000`（`max_abs = 0.000000`, `PSNR = inf dB`）** とビット一致を確認しています。さらに Tail（`TP1`）側にも後半 KV `[T_0 .. valid)` からの対称 `Split-KV`（FP32 Online-Softmax タイル加算順序 `[T_0..N) + [0..T_0)`）を導入した v11（`89.84秒` / Tail GPU `89.58秒`）と v10（`96.08秒`）の 1ステップ実機比較では、**映像 `cosine = 0.999278`（`RMSE = 0.038264`, `PSNR = 38.62 dB`）・音声 `cosine = 0.999311`（`RMSE = 0.022934`, `PSNR = 44.33 dB`）** となります。また、エキスパート選択の切り替わりを固定した6層・6ステップ制御実験（`tests/test_ps5_magi2.py` の `test_10_v9_6layer_6step_overlapped_parity_and_defaults`：`E=8, K=8`・16ヘッド）では、v11 のフルオーバーラップ実行（`Q8_0`）と `BF16` 参照実行の潜在一致度は **映像 `cos = 0.9998` ／ 音声 `cos = 0.9998`**、40層単一デバイス参照とのパリティ検証（`test_08`）も通過しています。
* **離散 `Top-8` MoE ルーティングの軌道感度**：MAGI-2 は 36層の MoE 層それぞれに 4,096 個（**16ヘッド × 256個**）のエキスパートを持ち、6ステップ合計で 1トークンあたり **3,456 回の離散 `Top-8` 選択（合計 27,648 エキスパート枠）** を行います。実機40層・4,096 エキスパート環境では `1e-4` 未満の FP32 加算順丸め差や ROCm Flash-SDPA プロンプト特徴（`cos = 0.999913`）の微小差でも境界順位（8位と9位）のエキスパート選択が分岐し、抜刀の瞬間などの動き・効果音タイミングが数フレーム前後するため、6ステップ完走後の点対点比較では全層 `Q8_0` 基準（`911.45秒`）比で v10 が映像 `cos = 0.9551`・音声 `cos = 0.9936`、v11（`560.06秒`・コールド抽出プロンプト込み）が **映像 `cos = 0.9159`（`PSNR = 20.91 dB`）・音声 `cos = 0.9748`（`PSNR = 26.75 dB`）**（v10 比では映像 `cos = 0.9126`・音声 `cos = 0.9800`）となります。
* **元の無圧縮 `BF16`（482B・約 964 GB）との比較について**：482B 無圧縮 `BF16` モデル単体での推論には約 1 TB クラスの GPU メモリを要するため、本環境（コンシューマ PC + PS5 × 2台）では無圧縮 `BF16` フルモデルの潜在出力との直接比較は行っていません。なお、重み量子化（`W4_INT8` / `W3A8`）自体の単体テンソル復元精度および 4〜6層ミニ構成での `FP32`/`BF16` 参照実装とのエンドツーエンド一致度（`cos > 0.998`）は `tests/test_ps5_magi2.py`（`test_03` / `test_07` / `test_08` / `test_10`）で検証しています。
* **実機チェックポイント同士の再現測定**：`tools/magi2_client_pipeline.py` は推論完了時に `<出力名>.latents.pt`（`v_lat` `[48, 17, 22, 40]`・`a_lat` `[224, 64]`）を自動保存します。同梱の `tools/compare_magi2_latents.py` で FP64 精度のコサイン類似度・RMSE・MAE・PSNR をそのまま再現できます。

```bash
# 例: 全ステップ完全 Q8_0 + Full-Attention 基準 (911.45s) と現行版 v10 (581.34s, q4_hybrid) の潜在一致度を比較
python3 tools/compare_magi2_latents.py \
  --ref /path/to/ps5_magi2_full_attn_q8.latents.pt \
  --cand /path/to/ps5_magi2_v10_full_attn_q4_hybrid.latents.pt
# => Video : cosine=0.955057  rmse=0.332399  psnr=23.654 dB
# => Audio : cosine=0.993642  rmse=0.098348  psnr=32.747 dB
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
  * `ps5_magi2_v3_tp_comm.comp` — モダリティ認識（映像 `FWHT-32 Hadamard-NF4` ＋ 音声/テキスト常時 `Q8_0`）2チャンク分割・サブパケットオフセット対応 8レーン協調 `SP+TP` 通信コーデック、`PostAdapter` 出力正規化、オプション `Spark` ブロック選択（`31,032 B`）。
  * `ps5_magi2_v3_flash_attn.comp` — モダリティ別 QK-RMSNorm + 4軸 FourierRoPE + 非正規化 FP32 中間状態を保持する 0-ULP 順方向 `Split-KV` 2フェーズ Online-Softmax マージ対応 `BM_Q=64 × BN_KV=32` レジスタタイル化 GQA FlashAttention（`30,240 B`）。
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

### Measured Performance (v11 · `640×352` · `5.0s` · `12.5 fps` · `6 steps` · `15,273 tokens` · 44.1 kHz Stereo Audio · 100% Exact Full-Attention · `q4_hybrid` · Full `Top-8` MoE)

* **6-Step Dual-PS5 Denoising Time (`100% Exact Full-Attention`)**: **`9m 20.1s`** (`560.06s` total on `q4_hybrid`, **`~9m 31s` end-to-end cached** and **`~9m 52s` end-to-end even with cold first-time `Qwen3.5-27B` prompt extraction** — **`31.7×` faster** than the initial `4h 55m 30s` pipeline baseline, **`-21.3s` faster** than v10's `581.34s`, and **`-126.4s` (`-18.4%`) faster** than v9's `686.50s`).
* **Per-Layer Latency (`100% Exact Full-Attention`)**: **`2.240s / layer`** (`89.58s` Tail GPU / `89.84s` HTTP) on a 1-step `q4_hybrid` hardware run (breaking the `90s / step` barrier), **`2.299s / layer`** (`91.97s / step`) averaged across Steps 1–5 of the 6-step run, **`2.503s / layer`** (`100.14s`) on targeted `Q8_0` landing Step 6, and **`2.334s / layer`** (`93.34s / step`) averaged across all 240 layer-executions.
* **4-Window LAN & NVMe Overlap Telemetry (`/health` `v5_last_step_profile`, 1-Step `q4_hybrid` Average)**: Overlapped GPU compute hidden behind the 4 LAN windows rose from `722.2 ms/layer` (v9) and `1,165.4 ms/layer` (v10) to **`1,301.6 ms/layer` (`+80.2%` vs v9)** on Head (`TP0`), cutting exposed LAN `wait_async` by **`-40.3%` vs v10 (`-62.3%` vs v9)** on Head (`854.2 -> 539.8 -> 322.1 ms/layer`) and **`-35.5%` vs v10 (`-62.5%` vs v9)** on Tail (`846.3 -> 492.2 -> 317.3 ms/layer`, balanced to within `4.8 ms/layer`), with exposed NVMe wait at `15.0 ms/layer` (Head) and `19.1 ms/layer` (Tail).
* **On-Console Cold NVMe Throughput**: **`2,365.6 MiB/s`** (`~2.31 GiB/s`, `3.85×` faster than 4KiB fallback) across all 36 MoE layers via zero-rewrite `16 KiB`-page `QD=8` `O_DIRECT` DMA into `VkDeviceMemory` (`+8,192 B` `VkBuffer` lead offset) paired with a per-head sequence-tracked streaming FIFO prefetcher (`enqueue` / `wait_seq`) and Early-Unpack Ring-Release.
* **Host Pre/Post Bridge (`4.2–5.6×` Cold Prompt Speedup)**: **`~10.7s`** with prompt SHA-256 cache, and **`18.8–21.1s` cold first-time `Qwen3.5-27B` W4A8 prompt extraction** (down from `88.7–105.6s`) via GPU-resident `256×2` byte-pair LUT `BF16` dequantization (`_dequant_w4a8_to_bf16_on_dev`), 1-layer-ahead async `safetensors` disk prefetching, and ROCm AOTriton Flash/Mem-Efficient SDPA, paired with concurrent GPU `MAGI-2-TurboVAED` + preloaded CPU `EAR_VAE` 44.1 kHz stereo decoding.
* **1-Step Hardware Parity & Multi-Step Trajectory Verification**: Across a full 40-layer, 482B-parameter Dual-PS5 1-step run (`15,273 tokens`, cached prompt), v10 (`96.08s`) matched v9 (`111.08s`) bit-identically (`max_abs = 0.0`), and v11 (`89.84s`, introducing symmetric `TP1` `[T_0..N) + [0..T_0)` `Split-KV` Online-Softmax) matches v10 at **`video_cos = 0.999278` (`PSNR = 38.62 dB`)** and **`audio_cos = 0.999311` (`PSNR = 44.33 dB`)**. With discrete `Top-8` expert switching held fixed (`E=8, K=8`, 16 heads), v11 matches `BF16` at **`video_cos = 0.9998` / `audio_cos = 0.9998`** across 6 layers × 6 steps (`test_10`). Across the full 6-step 40-layer run (**16 heads × 256 experts/head**, `3,456` discrete `Top-8` selections = **`27,648` expert slots/token**), v11 (`560.06s`, cold prompt) compares against pure all-step `Q8_0` (`911.45s`) at **`video_cos = 0.9159`** / **`audio_cos = 0.9748`** (and **`video_cos = 0.9126`** / **`audio_cos = 0.9800`** vs v10 `581.34s`), reproducibly measured via `python3 tools/compare_magi2_latents.py`.

### Core Architecture

1. **Lifetime-Disjoint 3-Bank MoE Arena (`-106 MiB` Below 2-Bank), `Own ∪ Peer` Union Single-Unpack & Early-Unpack Ring-Release**: Fits comfortably inside PS5 RADV's `11.125 GiB` allocatable Vulkan UMA ceiling (`7.625 GiB` Device-Local + `3.50 GiB` Host-Visible) by aliasing lifetime-disjoint buffers (`ws_branch_in_ = ws_branch_out_`, `ws_x_norm_ = ws_scratch_c_`, Dense `slot 0` in `bank[1]`, `ws_rot_x_ + QKV/Prj` in `bank[2]`, half-token `ws_moe_interm_`), shrinking `gpu_workspace_bytes` to **`4,573.7 MiB` (`-106 MiB` smaller than 2-bank)** while keeping **three `769 MiB` co-resident MoE INT8 banks (`moe_unpack_banks: 3`)**. Pre-unpacks `Heads 0..2` behind `Tr1 RS` (launching `Heads 3..5` NVMe DMA before `Tr1 AG`), runs `Heads 0..2 (Peer Chunk 0)` behind `Tr1 AG`'s post-milestone LAN tail, overlaps `Heads 4..6 (Full Peer)` with `Head 7` NVMe DMA, splits `Head 7 + merge_w` into 2-chunk pre-send `Tr2 RS`, and overlaps all 4 `Heads 4..7 (Own)` inside `Tr2 RS`.
2. **2-Chunk Pipelined Pre-Send `Tr1`/`Tr2 RS`, Sub-Packet Milestone `AG` & Symmetric `TP0`/`TP1` `Split-KV` Online-Softmax**: Splits `Peer-Half` into two symmetric `50/50` pipelined chunks across both `Tr1 RS` and `Tr2 RS`, beginning 1GbE transmission of Chunk 0 while Chunk 1 finishes on GPU and waking the peer GPU at the sub-packet RX milestone (`wait_rx_milestone`). Inside `Tr2 AG`'s idle bubble, both `TP0` (`[0 .. T_0)`) and `TP1` (`[T_0 .. valid)`) immediately precompute Layer `l+1`'s `Split-KV` Phase A storing unnormalized FP32 `(acc_A, m_A, l_A)` and merge the remaining half in Phase B via exact `acc_A * exp(m_A - m_final)` rescaling.
3. **Modality-Aware `FWHT-32 Hadamard-NF4` (`q4_hybrid`), Direct `Pre-Gather` Software-Pipelined `128×64` GEMM & HTTP Safety**: Keeps **100% of Audio and Text blocks in exact `Q8_0` (`36 B / 32 elems`) across every step and every layer** alongside edge (`0, 1, 38, 39`) and final-step (`0, 1, 30..39`) `Q8_0` video landing, fuses MoE `tok_ids` gathering into software-pipelined `W_gate_up`, and enforces PS5 memory floors plus bounded `<= 128 MiB` HTTP/RPC payload checks (`413 Payload Too Large`).
