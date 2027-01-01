# PS5-MAGI-2

**[日本語](#概要) | [English](#overview-english)**

PlayStation 5 × 2台（1GbE LAN 接続）を使って、482B パラメータの音声・映像同時生成モデル **`sand-ai/MAGI-2`** をネイティブ分散推論する C++20 / Direct-Vulkan（RDNA 2 Wave64）実装です。

---

## 概要

**`PS5-MAGI-2`**（専用 Title ID: `PPSA99196`、HTTP API: `:8090`、ノード間通信: `:8091`）は、Sand AI の 40層・総パラメータ数 482B（1トークンあたり約 28B アクティブ）のマルチモーダル Diffusion Transformer **`MAGI-2`** を、**2台の PlayStation 5 のみで動作させる専用推論エンジン**です。

482B DiT 本体の推論ループは 100% PS5 × 2台の上で完結し、ホスト PC 側はテキストエンコードと最終的な映像・音声 VAE デコード（MP4 書き出し）のみを担当します。1台あたり 16 GB という限られた統合メモリと 1GbE LAN 環境のなかで実用的な速度を引き出すため、PS5 の RDNA 2 GPU・内蔵 Gen4 NVMe SSD・ネットワーク通信のすべてを並列に使い切る設計になっています。

---

## 実機での生成速度（現行版 v15）

標準ベンチマーク条件（解像度 **`640×352`**・長さ **`5.0秒`**・**`12.5 fps`**・有効 **`15,273 トークン`**・**`44.1 kHz` ステレオ音声同時生成**）における、PS5 × 2台の実測値は以下のとおりです。クライアント既定（正）は **全6ステップ 100% 厳密 Full-Attention・フル `Top-8` MoE を維持したまま `v15` の 4面 MoE リング SSD 待ち解消（`0.012 ms / 層`）・2スロット非同期ピンポン投入・`Tr2 RS` 裏への次層重み事前展開・`--fast-gemm`・端層/着地通信最適化を有効にした `--preset balanced`（PS5 推論 `7分52.3秒`・全体平均 `1.968秒 / 層`・定常 `1.915〜1.948秒 / 層`、ホスト後処理込み総計でも `7分58.9秒` とエンドツーエンド8分切りを達成、v14 と全6ステップ 240層で `max_abs = 0.0` ビット一致）** です。さらに厳密基準モード `--preset exact`（② 全てオフ）も **`BM=64` ＋ 32要素ごと FP32 フラッシュ版 GEMM（従来の `BM=128 exact` と 1ステップ 40層で `max_abs = 0.0` ビット一致を確認済、`q4_hybrid` ステップ `1.989秒 / 層`）** へ刷新されており、リクエスト単位の CLI パラメータ（PS5 再起動・重み再パック不要）で `--preset exact` / `balanced` / `fast` や `--profile-kernels`（Vulkan GPU ハードウェアタイムスタンプ内訳取得）へ自在に切り替えられます。

| 項目 | **既定（正） `--preset balanced`**（Full-Attn & `Top-8` 維持・6 step・v15） | 厳密基準 `--preset exact`（② 全てオフ・6 step 基準 / v15 `BM=64+flush32`） | ラフ高速 `--preset fast`（② 全てオン・5 step） |
| :--- | :--- | :--- | :--- |
| **PS5 × 2台 推論時間（`q4_hybrid`）** | **`7分52.3秒`**（`472.30秒`、初期比 **`37.5倍`**） | `8分43.6秒`（`523.55秒` v13実測 / v15 1step `84.68s`） | **`6分40.8秒`**（`400.76秒`、初期比 `44.2倍`） |
| **エンドツーエンド総所要時間（ホスト前後処理・MP4 結合込）** | **キャッシュ時 `約 7分58.9秒`（`478.9秒`）** | キャッシュ時 `約 8分50秒`（`530.1秒` v13実測） | **キャッシュ時 `約 6分47秒`（`407.4秒`）** |
| **1レイヤーあたりの処理時間（序盤〜中盤ステップ）** | **`1.915〜1.948秒 / レイヤー`**（Steps 1〜4、Step 5 `1.986s`） | **v15 `1.989秒 / レイヤー`**（v13 `2.118〜2.138秒`） | **`約 1.929秒 / レイヤー`**（Steps 1〜3） |
| **1レイヤーあたりの処理時間（最終着地ステップ / 全体平均）** | **`2.078〜2.084秒`**（全体平均 **`1.968秒 / 層`**） | **v15 着地 `2.111秒`**（v13 平均 `2.181秒 / 層`） | **`2.122秒`**（全体平均 **`2.004秒 / 層`**） |
| **Attention / MoE 構成** | 全6step **100% Full-Attn & フル `Top-8`**（`v15` 4リング＋`fast_gemm`＋通信最適化） | 全6step **100% Full-Attn & フル `Top-8`**（`BM=64` 32要素FP32フラッシュ） | 序盤3step `Spark`+`Top-4` → 後半2step Full-Attn & `Top-8` |
| **潜在コサイン類似度（再現測定値）** | **対 v14 `balanced`: 映像・音声とも `1.000000`（`max_abs = 0.0`, 全6stepビット一致）**<br>対 v13 `exact`: 映像 `0.9303`（`23.31 dB`）・音声 `0.9792`（`26.76 dB`） | **v15 `BM=64+flush32` 対 `BM=128 exact`: 1step `max_abs = 0.0` ビット一致**<br>対 v12: 映像 `0.9641`・音声 `0.9951` | 対 v13 `exact`: 映像 `0.8769`（`20.85 dB`）・音声 `0.9637`（`24.39 dB`） |

---

## 主な仕組みと改修内容

初期のパイプライン分割構成から現行版（v15）に至るまでに積み重ねた、主な設計と高速化のポイントです。

### 1. 全40層の 50/50 並列分割（`SP + TP`）、`HOST_CACHED` 単方向2ソケット TCP・4チャンク先行送信 `RS`・多段階受信 `AG`・2面非同期 Vulkan コマンド＆完全 GPU `PreAdapter`
前半20層と後半20層を別々の PS5 に分けて順番待ちする旧方式ではなく、**全40層の重みを 2台の PS5（`TP0` Head / `TP1` Tail）に半分ずつ配置する Tensor Parallel 構成**を採っています。これにより、2台の GPU（2台合計 **`20.56 TFLOPS (FP32)` ／ `41.12 TFLOPS (FP16)`**・`896 GB/s GDDR6`）と 2台の内蔵 SSD が最初から最後まで同時にフル稼働します。

近似スパース Attention（`Spark`）はデフォルトでオフとし、**全6ステップ・全40層を 100% 厳密な Full-Attention・フル `Top-8` MoE で実行**します（`--enable-spark` 指定時のみ有効化可能）。v12 では計算式や量子化精度を一切変更しない（v11 との 1ステップ・6ステップ実機比較で `max_abs = 0.0` ビット一致）システム層の未並列区間とメモリ属性ボトルネックを徹底的に解消し、露出 LAN 待ちを Head `854.2 ms (v9) → 539.8 ms (v10) → 322.1 ms (v11) → 251.5 ms / 層`、Tail 側も `846.3 ms → 492.2 ms → 317.3 ms → 251.8 ms / 層`（両機差 `0.3 ms / 層`）まで削り込みました。
* **RADV Onion WB `HOST_CACHED` 通信/リードバックメモリ ＆ `:8091` 単方向2ソケット全二重 TCP（`A-1`）**：従来 Write-Combined（`WC`、CPU 読み出し約 `300 MB/s`）に割り当てられていた 1GbE 送受信バッファ（`ws_tp_wire_buf_`）および CPU 読み出し用 Router / PostAdapter バッファ（`ws_host_rb_buf_`）を PS5 RADV の Onion Write-Back キャッシュコヒーレント領域（`VK_MEMORY_PROPERTY_HOST_CACHED_BIT`、`20+ GB/s`）へ移行し、`send()` カーネルコピーおよび MoE バケット構築の CPU 読み出しストールを解消しました。さらに `:8091` に送信用 `tx_fd_` と受信用 `rx_fd_` の独立2ソケット（`MAGI2_RPC_OPEN_RX_LANE`、`512 KiB` チャンク）を張り、FreeBSD `inpcb` ソケットロック競合を排除しています。
* **`Tr1 RS` / `Tr2 RS` 4チャンク（`25% × 4`）2スロット非同期ピンポン先行送信 ＋ `Head 7` 3分割（`25% + 25% + 50%`）NIC 飢餓解消 ＋ `Tr2 RS` 裏への次層重み7本一括展開 ＋ `50% → 75% → 100%` 多段階受信マイルストーン `AG`（`A-2` / `v13 ①-C` / `v14 A-4` / `v15`）**：`Tr1 RS`（Attention 出力射影）および `Tr2 RS`（Dense `dn_w` / MoE 最終 `Head 7`＋融合 `merge_w`）の `Peer-Half` を **`25% × 4` チャンク** に細分化し、`v15` ではチャンク `idx + 1` の GPU コマンドを `submit_async()` で裏スロットへ先行投入してから現スロットを `wait_current_slot()` する **2スロット非同期ピンポン実行**（バッチ数を `1,160 → 1,124 / step` へ削減）としました。さらに `Tr2 RS` の `Head 7` MoE を **`25% + 25% + 50%` の3スライス和集合プラン（`build_v14_union4_moe_plans`）** に分割し、`Tr2 RS` の通信待ちバブル（約 `71 ms / 層`）の裏で次層の `next_qkv_w`・`next_prj_w` および 6本の MoE トランク重み（`kTrkMoeSplit..Merge`）をすべて先行展開することで、定常 Step 2 の露出通信待ち合計を **Head / Tail とも `131.5 ms / 層`（`5.26秒 / 40層`）**、コマンドバッファ間の真の GPU ハードウェア空き時間（`inter_cb_gap_us`）を **`10.60秒 → 5.76秒 / step`（`144.0 ms / 層`、うち非通信ギャップわずか `12.5 ms / 層`）** まで圧縮しました。
* **省メモリ 4面 MoE ストリーミングリング（`moe_rings: 4`、正味 `-130.9 MiB` 削減）・2面ダブルバッファ `VulkanContext`・SSD 露出待ちほぼ完全ゼロ化（`A-4` / `A-5` / `A-6` / `v14 A-3` / `v15`）**：`SP+TP` 時に `ws_scratch_a_` 内の `slot_out_span` が半トークン分（`T/2 + 128` 行）しか同時使用しない性質を活かし、ワークスペースを **`-472.0 MiB` 圧縮（`4,574.6 MiB`）** して **`341.1 MiB × 4面` の MoE ストリーミングリング（`gpu_moe_ring_[0..3]`, 正味 `-130.9 MiB` 省メモリ）** を確保しました。これにより `during_tr1_rs_own` 中に `Heads 0..2` 全3面を先行アンパックして `Tr1 AG` 開始前に `Heads 3..6` 全4ヘッドの NVMe DMA を一括キュー投入し、`Head 7` も `e01` 完了直後に即座に起動できるため、40層あたりの露出 SSD 待ち（`nvme_wait_us`）は **`約 53〜105 ms / 層`（v14）→ 定常 `0.012 ms / 層`（`0.46〜0.49 ms / 40層`、GPU/SSD 同時アイドル `0.001 ms / 層`）** と実質ゼロになりました。
* **Vulkan GPU ハードウェアタイムスタンプ計測（`VK_QUERY_TYPE_TIMESTAMP`、`/health` `gpu_kernel_profile`）**：通常走行時はコマンドバッファ先頭/末尾の2クエリのみ（オーバーヘッド `0.00秒`）で実稼働時間 `cb_active_us`（`70.14〜70.53秒 / step`）と CB 間アイドルギャップ `inter_cb_gap_us` を常時計測し、`--profile-kernels` 指定時には全 `8,575` ディスパッチを8カテゴリ（40層実測：トランク GEMM `28.00s`、MoE GEMM `25.17s`、FlashAttention `21.70s`、mHC/Norm/ConvRot `3.32s`、MoE 展開 `2.47s`、Router/Gather `0.25s`、トランク展開 `0.17s`、通信コーデック `0.14s`）へ分解して `/health` に公開します。
* **`PreAdapter` 完全 GPU シェーダ化（`op_mode == 7`）＋ Step-0 `FourierRoPE` キャッシュ ＋ Step先頭 `Layer 2` SSD 先読み（`A-3`）**：毎ステップ CPU 上で約 `2.0秒` を要していた `PreAdapter`（3モダリティ入力射影・時刻埋め込み上書き・`perm` 並び替え・4ストリーム `BF16` 展開）を 4-way FP32 加算順まで一致させた単一 GPU シェーダ（`ps5_magi2_v3_unpack_rot.comp` `op_mode == 7`、約 `5 ms`）へ移行しました。さらに `ForwardContext`（4軸 `FourierRoPE` cos/sin・`perm`/`inv_perm`）と `text_embedder` の FNV-1a 署名キャッシュ、`step > 0` での `static_x` 再転送省略、および各ステップ開始直後の `Layer 2 Heads 0..2` NVMe 先読み（ホストプロンプト抽出中の `/v1/magi2/warmup` 事前ウォームアップ対応）により、Steps 1〜5 を `85.78秒 / step`（`2.144秒 / 層`）で均一に走行します。
* **生存期間排他エイリアシング 3面 MoE バンク（`-106 MiB` 省メモリ）＆ 両機対称 50% `Split-KV`**：PS5 RADV の Vulkan 利用可能ヒープ上限（`11.125 GiB`）内で生存期間排他エイリアシングによりワークスペースを **`4,574 MiB`** に抑えつつ **`769 MiB × 3面` の MoE 展開バンク（`moe_unpack_banks: 3`）** を常駐化し、`Own ∪ Peer` 和集合の単一展開再利用と先行アンパック即リング解放を行います。また `Tr2 AG` 裏では Head（`TP0`）と Tail（`TP1`）の双方が次層の `Split-KV` Phase A（非正規化 FP32 `(acc_A, m_A, l_A)`）を対称に先行計算します。

### 2. モダリティ認識 `FWHT-32 Hadamard-NF4` ＋ 音声・テキスト常時 `Q8_0` ハイブリッド通信（`q4_hybrid`）
1GbE LAN 上のノード間同期では、映像トークン領域に対し 32要素ブロック単位で `subgroupShuffleXor` による **8レーン協調 32点高速ウォルシュ・アダマール変換（`FWHT-32`、LDS 使用ゼロ・2のべき乗スケーリング `0.25 × 0.125 × 32 = 1.0`）** を適用してから、回転後のガウス分布に合わせた **16段階対称ミッドライザー `NF4`（`20 B / 32要素`）** で量子化しています。これにより外れ値スパイクを平坦化しつつ、`Q8_0`（`36 B / 32要素`）比で **映像ブロックの LAN パケットサイズを 44.4% 削減** しました。

さらに v9 の `--wire-quant q4_hybrid` では、全ステップ・全レイヤーで **MoE エキスパート選択を 100% フル `Top-8`・Attention を 100% Full-Attention のまま維持** しつつ、モダリティ認識ハイブリッド通信を適用します。
* **音声・テキストトークン（常時 100% 厳密 `Q8_0`）**：全トークンの約 2.0%（`313 / 15,273` トークン）を占める音声・テキストブロックは、通信時間への影響が `+0.4%` 未満である点を活かし、**全ステップ・全40層のすべての通信で常に高精度な `Q8_0`（`36 B/blk`）で伝送**して 4bit 量子化ノイズの混入を防ぎます。
* **先頭・末尾のマルチモーダル層（Layers `0, 1, 38, 39`）および最終着地ステップ（Step 6）**：先頭・末尾層は映像も含め全ステップで **`Q8_0`** を使用し、最終 Step 6 では **先頭2層（`0, 1`）＋最終10層（`30..39`）の映像ブロックも自動的に `Q8_0` へ引き上げて高精度着地** させます（全層・全ステップ完全 `Q8_0` 固定の `--wire-quant q8_0` も選択可能です）。

### 3. PS5 の 16KiB ページ境界に合わせたゼロコピー `O_DIRECT` SSD ストリーミング
1台あたり約 96 GiB ある MoE エキスパート重みは PS5 のメモリに常駐できないため、内蔵 Gen4 NVMe SSD から毎ステップ読み出す必要があります。PS5（FreeBSD ベース）のハードウェア `O_DIRECT` は `16,384 バイト（16 KiB）` 境界が必須となるため、通常の 4KiB 単位の読み込みでは OS のバッファキャッシュ経由にフォールバックし、実効速度が約 `615 MiB/s` で頭打ちになっていました。

現行版では、既存の `.mg2moe` バンドルの 1ヘッド分（`357,564,416 B`）が厳密に `16 KiB` の整数倍である性質を活かし、**ファイルを再構築することなく `16 KiB` 境界で GPU 可視メモリ（`VkDeviceMemory`）へ全8コア並列（`QD=8`）のゼロコピー DMA を行い、Vulkan バッファ記述子側で `+8,192 B` オフセット参照する仕組み**を実装しています（8ファイル分割ストライプ形式 `MG2STRP1` もサポート）。

これにより PS5 実機でのコールドリード速度が **約 `615 MiB/s` → 約 `2,365 MiB/s`（約 `2.31 GiB/s`、約 3.85倍）** に向上し、**4面 MoE ストリーミングリング（`moe_rings: 4`）＋1ヘッド単位完了通知のストリーミング FIFO プリフェッチャ（`enqueue` / `wait_seq`）＋先行アンパック即リング解放**と組み合わせることで、1ステップあたり約41秒分の SSD 読み込みをほぼ 100%（定常ステップの露出待ち `0.46〜0.49 ms / 40層` ＝ **`0.012 ms / 層`、`99.998%` 以上隠蔽**）GPU 演算と通信の裏へ重ね切りました。

### 4. RDNA 2 Wave64 専用シェーダ最適化（全9本 `< 32 KiB`・`Q@K^T` 一括 `v_pk_fma_f16` 化・16要素 `dwordx4` W3A8 展開・`RMSNorm+ConvRot-256` / `merge_w+3Way` 融合）
PS5 の RDNA 2 GPU（`gfx1013`、ハードウェア `v_dot4_i32_i8` 非搭載・`v_pk_fma_f16` 2倍速パック FP16 演算器搭載）の特性に合わせ、9種類すべてのコンピュートシェーダを **`32 KiB` の命令キャッシュ（SQC I-cache）上限未満**に収めた Wave64 専用シェーダ（`spirv-opt -O` によるレジスタ昇格済）として実装しています。

* **`Q @ K^T` 128要素一括 `v_pk_fma_f16` 累積 ＋ KV レジスタ先読み ＆ 単一命令 `exp2` 基底 100% 厳密 GQA FlashAttention（`v13 ①-B` / `v14 A-1`）**：タイルサイズ `BM_Q=64 × BN_KV=32`（`30.75 KiB` LDS、`32,580 B` SPIR-V）において、QK-RMSNorm で正規化済みの `D=128` 内積（`Q @ K^T`）を 32要素ごとの中間 FP32 フラッシュなしに **`u4 = 0..31` 一括 `f16vec2`（`v_pk_fma_f16`）で累積してタイル境界のみ FP32 `exp2` Online-Softmax へ足し込む設計**（`P @ V` は FP32 状態維持）とし、KV レジスタ先読みソフトウェアパイプラインと組み合わせることで、100% Full-Attention のまま Attention 演算時間をさらに短縮しました。
* **16重み一括 `dwordx4` `W3A8 / W4_INT8 → INT8` 展開 ＋ `RMSNorm + ConvRot-256` 融合 ＋ `merge_w + 3-Way` 残差結合融合（`v13 ①-A` / `v14 A-2`）**：① `ps5_magi2_v3_unpack_rot.comp`（`30,932 B`）の `op_mode 0 / 1` を 1スレッドあたり **16重み（12 B 3-bit / 16 B 4-bit + 16bit 符号マスク）一括展開＆128-bit `uvec4`（`dwordx4`）コアレス書き込み**へ刷新し、1ステップ約 576 回の重み展開帯域効率を引き上げました。② `ps5_magi2_rmsnorm_mhc.comp`（`32,264 B`、ゼロバリア `subgroupShuffleXor mHC` 搭載）に **`mode == 3`（モダリティ `RMSNorm` ＋ Wave64 LDS `ConvRot-256` アダマール回転 ＋ `linear_g` 用非回転 BF16 同時出力）** を融合し、Attention / Dense / MoE 入り口の GDDR6 往復とバリアを削減しました。③ `ps5_magi2_v3_gemm_fast.comp`（`25,132 B`）に **`flags & 32u`（`merge_w` 出力射影エピローグでの Shared / Modality Expert 3経路 BF16 残差加算融合）** を追加し、独立した `3-way combine` ディスパッチと `90 MiB` 読み書き往復を排除しています。
* **MoE `Pre-Gather` 直接融合・高占有 `BM=64` デュアル累積モード GEMM（`32`要素 FP32 フラッシュ `exact` ビット一致モード ／ `256`要素 `v_pk_fma_f16` `balanced` 高速モード）：** `v15` では `ps5_magi2_v3_gemm_fast.comp`（`25,268 B < 32 KiB`）に **`flags & 64u`（32要素ごと FP32 フラッシュ切り替え）** を実装しました。これにより厳密基準 `--preset exact`（`--no-fast-gemm`）でも従来の `BM=128`（`ps5_magi2_v3_gemm.comp`）と同一の K 軸加算順を保ったまま高占有 `BM=64`・`64` 行 MoE バケット・`merge_w + 3-Way` 残差結合融合を利用でき、**実機40層 1ステップで `BM=128 exact` と映像・音声ともに完全ビット一致（`max_abs = 0.000000`, `PSNR = inf dB`）** を保ちつつ `q4_hybrid` ステップを **`1.989秒 / 層`** へ高速化しました。さらに既定（正）の **`--preset balanced`** では全6ステップ **100% Full-Attention・フル `Top-8` MoE** を維持したまま 256要素連続 `v_pk_fma_f16` 累積（`--fast-gemm`）および Steps 1〜5 端層 `q4_hybrid`＋最終 Step 6 端4層 `Q8_0` 着地（`--fast-edge-steps 5 --q8-landing-layers 2`、音声・テキストは全ステップ `Q8_0`）を有効化し、**PS5 × 2台 `7分52.3秒`（`472.30秒`、全体平均 `1.968秒 / 層`、定常 Steps 1〜4 `1.915〜1.948秒 / 層`、ホスト後処理込み総計 `7分58.9秒`）** を達成しています。リクエスト単位の `MG2L` 実行時フラグにより、PS5 を再起動せず `--preset exact` / `balanced` / `fast` を即座に切り替え可能です。

### 5. ホスト前後処理オーバーラップ高速化・6ステップ蒸留 LoRA 事前融合・メモリ＆HTTP 防御
* **GPU 常駐 LUT 逆量子化・独立ハンドル先読み・PS5 推論裏 VAE 事前ウォームアップ（`A-7`）**：ホスト側の `Qwen3.5-27B`（W4A8・62層）初回テキスト特徴抽出では、**GPU 常駐 `256×2` バイトペア LUT による直接 `BF16` 展開＆アダマール回転（`_dequant_w4a8_to_bf16_on_dev`）＋ 独立 `safe_open` スレッドによる 1層先行非同期 SSD 先読み ＋ ROCm AOTriton Flash/Mem-Efficient SDPA** に加え、抽出と並列に両 PS5 の `/v1/magi2/warmup` と初期ノイズ生成を先行実行します（新規プロンプト初回抽出 `18.8〜25.2秒`、2回目以降は SHA-256 キャッシュで `0.01秒`）。さらに PS5 推論中にホスト側で GPU `MAGI-2-TurboVAED`（ROCm MIOpen 3D-Conv 事前ウォームアップ込）と CPU `EAR_VAE` のロードを裏で完了させ、タイル毎の `empty_cache()` 同期廃止および `.latents.pt` 非同期保存と組み合わせることで、デコード＋MP4 書き出し後処理を **`10.7秒 → 6.83秒`** へ短縮しました。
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
| **対称Split-KV+2分割RS (v11)** | `Tr2 RS` 2チャンク先行送信、`Tr1 AG` マイルストーン裏 `Peer Chunk 0` MoE 重畳、Head/Tail 両機対称 50% `Split-KV`、ホスト GPU 常駐 LUT 逆量子化＋非同期先読み | *(オフ / 100% Full-Attn)* | `2.240〜2.299秒` (平均 `2.334秒`) | `9分20.1秒` (`560.06s`, `31.7×`) | `10.7秒` (初回込み総計 `9分52秒`) |
| **システム全並列化 (v12)** | `HOST_CACHED` 通信/RB＋単方向2本TCP、4チャンク先行送信 `RS`、2面非同期コマンド＋CPUバケット裏重畳、完全GPU `PreAdapter`＋RoPEキャッシュ＋Step先頭SSD先読み、推論裏VAE事前ウォームアップ | *(オフ / 100% Full-Attn)* | `2.139〜2.144秒` (平均 `2.185秒`) | `8分44.3秒` (`524.34s`, `33.8×`) | `6.8秒` (キャッシュ時総計 `8分51秒`) |
| **厳密基準 `exact` (v13 ①)** | ゼロバリア `subgroupShuffleXor mHC`、KV先読み＋`exp2` FlashAttn、`50%→75%→100%` 多段階受信 `AG`（② トレードオフ全てオフ・6step） | *(オフ / 100% Full-Attn)* | `2.118〜2.138秒` (平均 `2.181秒`) | `8分43.6秒` (`523.55s`, `33.9×`) | `6.6秒` (キャッシュ時総計 `8分50秒`) |
| **品質維持 `balanced` (v13)** | `--preset balanced`（全6step 100% Full-Attn & フル `Top-8` 維持＋`BM=64` 256要素 `v_pk_fma_f16` GEMM＋端層/着地通信最適化） | *(オフ / 100% Full-Attn)* | `2.018〜2.105秒` (平均 `2.037秒`) | `8分08.9秒` (`488.86s`, `36.3×`) | `6.7秒` (キャッシュ時総計 `8分16秒`) |
| **ラフ高速 `fast` (v13 ①+②)** | `--preset fast`（5step＋`BM=64` GEMM＋序盤3step `Spark`/`Top-4`/端層 `q4_hybrid`＋後半2step 100% Full-Attn & `Top-8` 着地） | `約 1.929秒` (序盤3step) | `2.122秒` (着地Step 5 / 平均 `2.004秒`) | `6分40.8秒` (`400.76s`, `44.2×`) | `6.6秒` (キャッシュ時総計 `6分47秒`) |
| **品質維持 `balanced` (v14)** | `Q@K^T` 一括 `v_pk_fma_f16`、16要素 `dwordx4` W3A8 展開、`RMSNorm+ConvRot` / `merge_w+3Way` 融合、`Head 3+4` 同時展開 SSD 前倒し、`Head 7` 3分割 `Tr2 RS`（全6step 100% Full-Attn & `Top-8`） | *(オフ / 100% Full-Attn)* | `1.983〜2.061秒` (平均 `1.997秒`) | `7分59.3秒` (`479.32s`, `37.0×`) | `6.5秒` (キャッシュ時総計 `8分05.9秒`) |
| **現行版 既定 `balanced` (v15)** | **省メモリ4面 MoE リング（`-130.9 MiB`・SSD待ち `0.012 ms/層`）、2スロット非同期ピンポン投入、`Tr2 RS` 裏次層重み7本展開、`BM=64+32要素FP32` ビット一致 `exact` GEMM、Vulkan GPU タイムスタンプ計測（v14と全6step `max_abs = 0.0` ビット一致）** | *(オフ / 100% Full-Attn)* | **`1.915〜2.081秒`** (全体平均 **`1.968秒`**) | **`7分52.3秒`** (`472.30s`, **`37.5×`**) | **`6.55秒`** (キャッシュ時総計 **`7分58.9秒`**) |

---

## 品質比較の根拠と再現測定手順

本リポジトリで記載している潜在表現（`v_lat` / `a_lat`）のコサイン類似度・RMSE は、**同一の量子化重み（`W4_INT8` トランク ＋ `W3A8` MoE ＋ 事前融合 DMD2 LoRA・フル `Top-8` MoE）を用いた Full-Attention + 全層 `Q8_0` 実行（`911.45秒`）および初期 FP32 累積 GEMM 実行（v3 `1,618.58秒`）を基準（`--ref`）とした場合の、`q4_hybrid` 通信・ハイブリッド `f16vec2 -> FP32` GEMM 累積および 4,096 エキスパート離散 `Top-8` ルーティング軌道差を含めた実測比較値**です。

* **v9 → v10 → v11 → v12 → v13 → v14 → v15 高速化の 1ステップ・全ステップ実機比較と `ON → OFF` 完全復元検証**：実機40層・482B モデル上での同一プロンプトキャッシュ比較において、v9 フェーズ0（`111.08秒`）と v10（`96.08秒`）は 1ステップで `max_abs = 0.000000`、v12（6ステップ `524.34秒`）と v11（6ステップ `560.06秒`）も全240層で `max_abs = 0.000000`、さらに **現行版 v15 既定 `--preset balanced`（6ステップ `472.30秒`）と v14 `balanced`（`479.32秒`）も全6ステップ・240層で映像・音声とも `cosine = 1.000000`・`max_abs = 0.000000`（`PSNR = inf dB`）の完全ビット一致** を確認しています。また **v15 `--preset exact`（`BM=64` ＋ 32要素ごと FP32 フラッシュ版 GEMM、`84.68秒` / 1step）も従来の `BM=128 exact`（`86.02秒` / 1step）に対し 1ステップ実機40層で映像・音声とも `cosine = 1.000000`・`max_abs = 0.000000`（`PSNR = inf dB`）の完全ビット一致** を確認しています。v15 既定 `--preset balanced` は v13 `balanced`（`488.86秒`）比で **映像 `cos = 0.9503`（`PSNR = 24.36 dB`）・音声 `cos = 0.9961`（`PSNR = 33.84 dB`）**、v13 `exact`（`523.55秒`、② 全てオフ）比で **映像 `cos = 0.9303`（`PSNR = 23.31 dB`）・音声 `cos = 0.9792`（`PSNR = 26.76 dB`）** を維持しています。また v13 `exact` は v12 比で **1ステップ映像 `cos = 0.9992`（`PSNR = 38.18 dB`）・音声 `cos = 0.9992`（`PSNR = 43.77 dB`）、6ステップ映像 `cos = 0.9641`（`PSNR = 25.64 dB`）・音声 `cos = 0.9951`（`PSNR = 33.61 dB`）**、全層 `Q8_0` 基準（`911.45秒`）比で **映像 `cos = 0.9162`・音声 `cos = 0.9606`** となります。一方、ラフ確認用 **`--preset fast`（5ステップ `400.76秒`、② 全てオン）** は v13 `exact` 比で **映像 `cos = 0.8769`（`PSNR = 20.85 dB`）・音声 `cos = 0.9637`（`PSNR = 24.39 dB`）** となり、さらに **実機上で `--preset fast` 実行直後に PS5 を再起動せず `--preset exact` へ戻した 1ステップ比較では映像・音声とも `cosine = 1.000000`・`max_abs = 0.000000`（`PSNR = inf dB`）と 1ビットの狂いもなく元の `exact` 出力へ復元されること** を実機および `test_10` の双方で検証しています。また、エキスパート選択を固定した6層・6ステップ制御実験（`test_10`：`E=8, K=8`・16ヘッド）では `exact`（`Q8_0` vs `BF16`）が映像・音声とも `cos > 0.9995`、`--fast-gemm`＋融合カーネル経路でも対 `BF16` `cos > 0.9990` を通過しています。
* **離散 `Top-8` MoE ルーティングの軌道感度**：MAGI-2 は 36層の MoE 層それぞれに 4,096 個（**16ヘッド × 256個**）のエキスパートを持ち、6ステップ合計で 1トークンあたり **3,456 回の離散 `Top-8` 選択（合計 27,648 エキスパート枠）** を行います。実機40層・4,096 エキスパート環境では `1e-4` 未満の FP32 加算順丸め差や ROCm Flash-SDPA プロンプト特徴（`cos = 0.999913`）の微小差でも境界順位（8位と9位）のエキスパート選択が分岐し、抜刀の瞬間などの動き・効果音タイミングが数フレーム前後するため、6ステップ完走後の点対点比較では全層 `Q8_0` 基準（`911.45秒`）比で v10 が映像 `cos = 0.9551`・音声 `cos = 0.9936`、v11 / v12（`524.34秒`・コールド抽出プロンプト込み、v11 と `max_abs = 0.0` 一致）が **映像 `cos = 0.9159`（`PSNR = 20.91 dB`）・音声 `cos = 0.9748`（`PSNR = 26.75 dB`）** となります。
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
# 1. テストスイートの実行（分離契約・全9シェーダ < 32 KiB・TP=2 パリティ・② ON→OFF 完全復元・HTTP 413 上限保護・潜在比較 CLI 検証）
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

# 6a. PS5 × 2台による音声・映像同時生成（既定 --preset balanced: 全6step 100% Full-Attention & フル Top-8 維持＋v15 4リング/非同期最適化・7分52.3秒）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 \
  --host-device auto \
  --out /path/to/output.mp4

# 6b. 厳密基準モード（--preset exact: ② トレードオフ全てオフ・6ステップ・8分43.6秒）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 \
  --preset exact --host-device auto \
  --out /path/to/output_exact.mp4

# 6c. ラフ確認用高速モード（--preset fast: ② 全てオン・5ステップ・6分40.8秒、PS5 再起動不要でいつでも exact/balanced に戻せます）
python3 tools/magi2_client_pipeline.py \
  --head-url http://<HEAD_PS5_IP>:8090 \
  --models-dir /path/to/magi2-models \
  --prompt "2D Japanese anime action scene, cel-shaded sakuga animation, blazing blue katana slash on a rain-soaked neon rooftop at night" \
  --width 640 --height 352 --seconds 5.0 --fps 12.5 \
  --preset fast --host-device auto \
  --out /path/to/output_fast.mp4
```

---

## ディレクトリ構成

* `config/` — 専用 Title ID `PPSA99196` の全40層 `SP+TP`（`TP=2`）トポロジ・ポート・HTTP ボディ上限（`128 MiB`）・メモリ安全上限（Direct `>= 1,024 MiB` / Flexible `>= 264 MiB` 空き維持）・モデル構造定義。
* `native/shaders/` — RDNA 2 `gfx1013` Wave64 向け GLSL コンピュートシェーダ（全9本すべて `< 32,768 B` 命令キャッシュ上限内）：
  * `ps5_magi2_v3_gemm.comp` — Direct MoE `Pre-Gather` 融合・レジスタ先読みソフトウェアパイプライン＋SGPR 空行スキップ対応 `BM=128 × BN=64`（SwiGLU7 融合時 `128×32`）既定ワイド GEMM（`32,184 B`）。
  * `ps5_magi2_v3_gemm_fast.comp` — 高 Wave 占有率 `BM=64 × BN=64`（`64` 行 MoE バケット対応）＋デュアル累積モード（`flags & 64u = 0` 時 `--fast-gemm` 256要素連続 `v_pk_fma_f16` 累積 ／ `flags & 64u != 0` 時 `--preset exact` 用 32要素ごと FP32 フラッシュで `BM=128` と `max_abs = 0.0` ビット一致）＋`merge_w` 3経路 BF16 残差加算融合（`flags & 32u`）対応 GEMM（`25,268 B`）。
  * `ps5_magi2_v3_tp_comm.comp` — モダリティ認識（映像 `FWHT-32 Hadamard-NF4` ＋ 音声/テキスト常時 `Q8_0`）4チャンク分割・多段階サブパケットオフセット対応 8レーン協調 `SP+TP` 通信コーデック、`PostAdapter` 出力正規化、オプション `Spark` ブロック選択（`31,032 B`）。
  * `ps5_magi2_v3_flash_attn.comp` — モダリティ別 QK-RMSNorm + 4軸 FourierRoPE + `Q @ K^T` 128要素一括 `v_pk_fma_f16` 累積 + KV レジスタ先読みソフトウェアパイプライン + 単一命令 `exp2` 基底 Online-Softmax & 順方向 `Split-KV` マージ対応 `BM_Q=64 × BN_KV=32` GQA FlashAttention（`32,580 B`）。
  * `ps5_magi2_v3_unpack_rot.comp` — 16重み一括 `dwordx4` コアレス書き込み＆LDS コードブック先読み対応 `W3A8` / `W4_INT8` → `INT8` 展開、Wave64 `ConvRot-256`、GPU Router Top-K（映像動的 `Top-K` 対応）、128-bit MoE Gather/Scatter、4-way FP32 厳密 `PreAdapter` 融合（`op_mode == 7`、`30,932 B`）。
  * `ps5_magi2_rmsnorm_mhc.comp` — ゼロバリア `subgroupShuffleXor` リダクション＆4レーン並列 Sigmoid / Row-Softmax 対応 `BF16` / FP32 4ストリーム `mHC`、モダリティ `RMSNorm`、および `RMSNorm + ConvRot-256`（＋非回転 BF16 同時出力 `mode == 3`）融合シェーダ（`32,264 B`）。
  * `ps5_magi2_rope_sink_gqa.comp`, `ps5_magi2_swiglu7_iq4.comp`, `ps5_magi2_moe_iq2.comp` — 旧 `IQ4_XS` / `IQ2_XS` / `QTIP` 互換シェーダ。
* `native/magi2/` — C++20 ネイティブ推論サーバー本体（`main.cpp`, `magi2_engine.hpp`, `magi2_vulkan_backend.hpp`, 16KiB 境界 `QD=8` ゼロコピー `O_DIRECT` 読込＆3リング先読み `magi2_direct_io.hpp`, 非対称全二重 RPC `magi2_dual_rpc.hpp`, `magi2_format.h`, `magi2_quants.h`）。
* `tools/` — C 量子化コア（`magi2_quantizers.c`）、並列ダウンローダ（`download_magi2_assets.py`）、DMD2 事前融合パッカー（`convert_magi2.py`）、PS5 FSELF ビルダ（`build_magi2_ps5_server.py`）、ステージャ（`stage_magi2_runtime.py`）、スタンドアロン映像/音声 VAE（`turbo_vaed_standalone.py`, `ear_vae_standalone.py`）、クライアントパイプライン（`magi2_client_pipeline.py`）、潜在一致度比較ツール（`compare_magi2_latents.py`）。
* `tests/` — 分離契約・シェーダサイズ・量子化精度・Dual-PS5 RPC・Vulkan GPU `TP=2`（Split-KV / `q8_0` / `q4_hybrid` / `Top-8` 動的枝刈り）・HTTP `413` 防御を検証する単体テストスイート（`test_ps5_magi2.py`）。

## ライセンス

本リポジトリのソースコードは MIT ライセンス（`LICENSE`）で公開しています。上流モデル `sand-ai/MAGI-2` の重みおよび生成物には **Sand AI MAGI Model Community License Agreement v1.0**（非商用・詳細は `NOTICE`）が適用されます。

---

## Overview (English)

**`PS5-MAGI-2`** (`Title PPSA99196`, HTTP `:8090`, Dual-PS5 RPC `:8091`) runs Sand AI's **482B-parameter (~28B active/token) 40-layer joint audio-video Diffusion Transformer (`sand-ai/MAGI-2`)** natively across two PlayStation 5 consoles over 1GbE LAN using C++20, Direct-Vulkan (9 `gfx1013` Wave64 SPIR-V shaders `< 32 KiB`), and `16 KiB`-page aligned `QD=8` zero-copy Gen4 NVMe `O_DIRECT` expert streaming.

### Measured Performance (v15 · `640×352` · `5.0s` · `12.5 fps` · `15,273 tokens` · 44.1 kHz Stereo Audio · `q4_hybrid`)

* **Default Canonical Balanced Mode (`--preset balanced`, Client Default · `6 steps` · 100% Exact Full-Attention & Full `Top-8` MoE Preserved + `v15` 4-Ring Zero-Wait NVMe / 2-Slot Async Ping-Pong / `Tr2 RS` Next-Layer Pre-Unpack)**: **`7m 52.3s`** (`472.30s` Dual-PS5 denoising — **`~7m 58.9s` (`478.9s`) total cached end-to-end including `6.55s` host VAE decode & MP4 mux, breaking the 8-minute barrier end-to-end as well!** **`-51.3s` faster** than v13 `exact`, **`37.5×` faster** than the initial baseline, and **100% bit-for-bit identical (`max_abs = 0.000000`, `PSNR = inf dB` on both Video and Audio across all 6 steps and 240 layers)** to v14 `balanced` while maintaining **`video_cos = 0.9303` (`PSNR = 23.31 dB`) / `audio_cos = 0.9792` (`PSNR = 26.76 dB`)** vs v13 `exact`), running at **`1.915–1.948s / layer`** (`76.61–77.90s / step`) across Steps 1–4 (`1.986–1.993s / layer` on Step 5), **`2.078–2.084s / layer`** (`83.11–83.36s`) on `Q8_0` landing Step 6, and **`1.968s / layer`** (`78.72s / step`) averaged across all 240 layer-executions.
* **Strict Reference Mode (`--preset exact`, ALL ② Tradeoffs OFF · `6 steps` · 100% Exact Full-Attention · Full `Top-8` MoE · `v15 BM=64 + 32-Elem FP32-Flush GEMM`)**: Upgraded in `v15` to use high-occupancy `BM=64` + 64-row MoE buckets + fused 3-way combine with **32-element FP32 flush (`flags & 64u`)**, verified **bit-for-bit identical (`max_abs = 0.000000`, `PSNR = inf dB` on 1-step 40-layer live Dual-PS5)** against `BM=128 exact` while cutting 1-step `exact` (`q8_tail=10`) from `86.02s -> 84.68s` (`2.111s / layer` compute) and non-landing `q4_hybrid` steps (`--no-fast-gemm`) to **`1.989s / layer`** (`79.54s / step`; v13 `BM=128 exact` 6-step baseline: `523.55s` / `2.181s / layer`).
* **Runtime-Toggleable Draft Fast Mode (`--preset fast`, ② All Tradeoffs ON · `5 steps` · Zero PS5 Reboot Needed)**: **`6m 40.8s`** (`400.76s` Dual-PS5 denoising; **`~6m 47s` (`407.4s`) total cached end-to-end including `6.60s` host decode & MP4 mux** — **`44.2×` faster** than the initial baseline!), running at **`~1.929s / layer`** (`~77.15s / step`) on early Steps 1–3, **`2.122s / layer`** (`84.88s`) on 100% Exact Full-Attention + Full `Top-8` landing Step 5, and **`2.004s / layer`** (`80.15s / step`) averaged across all 200 layer-executions. Toggling back to `--preset exact` on the next HTTP request restores exact mode bit-for-bit (**verified `max_abs = 0.000000`, `PSNR = inf dB` on live Dual-PS5 hardware without restarting either console**).
* **Vulkan Hardware GPU Timestamps (`VK_QUERY_TYPE_TIMESTAMP`) & 4-Window LAN/NVMe Telemetry (`/health`)**: Always-on zero-overhead CB-level hardware timestamps report `1,124` submits/step (`8,575` dispatches), `cb_active_us = 70.14–70.53s`, and true hardware GPU inter-CB idle gap **`inter_cb_gap_us = 5.76s / step` (`144.0 ms / layer` on Step 2, down `-45.7%` from `10.60s / step` in `v14`, with only `5.26s` = `131.5 ms / layer` exposed 1GbE LAN wait and `12.5 ms / layer` non-LAN gap)**; passing `--profile-kernels` breaks down all `8,575` dispatches into 8 GPU categories (`trunk_gemm = 28.00s`, `moe_gemm = 25.17s`, `attn = 21.70s`, `mhc_norm_rot = 3.32s`, `moe_unpack = 2.47s`, `router_misc = 0.25s`, `trunk_unpack = 0.17s`, `wire_comm = 0.14s`).
* **On-Console Cold NVMe Throughput & 4-Ring Zero-Wait Streaming (`moe_rings: 4`, `-130.9 MiB` Net VRAM)**: **`2,365.6 MiB/s`** (`~2.31 GiB/s`, `3.85×` faster than 4KiB fallback) across all 36 MoE layers via zero-rewrite `16 KiB`-page `QD=8` `O_DIRECT` DMA into a **4-slot `VkDeviceMemory` ring (`gpu_moe_ring_[0..3]`, enabled by `-472.0 MiB` half-token `slot_out_span` sizing)**, cutting steady-state exposed NVMe wait (`nvme_wait_us`) from `~53–105 ms/layer` down to **`0.012 ms/layer` (`0.46–0.49 ms / 40 layers`, `99.998%+` hidden)**.
* **Host Pre/Post Bridge (`~6.6s` Pre-Warmed Post-Processing)**: **`~6.57–6.60s`** post-processing + MP4 muxing by preloading GPU `MAGI-2-TurboVAED` (+ ROCm MIOpen 3D-Conv warmup) and CPU `EAR_VAE` in the background during PS5 denoising alongside async `.latents.pt` saving, paired with **`18.8–25.2s` cold first-time `Qwen3.5-27B` W4A8 prompt extraction** (`0.00–0.01s` cached) and concurrent Dual-PS5 `/v1/magi2/warmup`.
* **Quality & Live Revert Verification (`compare_magi2_latents.py` & `test_10`)**: On live 40-layer, 482B Dual-PS5 runs, v13 `--preset exact` (`523.55s`) matches v12 (`524.34s`) at **`video_cos = 0.9641` (`PSNR = 25.64 dB`) / `audio_cos = 0.9951` (`PSNR = 33.61 dB`)** (1-step `cos = 0.9992` / `0.9992`) and pure all-step `Q8_0` (`911.45s`) at **`video_cos = 0.9162` / `audio_cos = 0.9606`**; v13 `--preset fast` (`400.76s`) compares against v13 `exact` at **`video_cos = 0.8769` (`PSNR = 20.85 dB`) / `audio_cos = 0.9637` (`PSNR = 24.39 dB`)** while keeping Audio & Text 100% `Q8_0` & `Top-8` across all steps and landing Steps 4–5 in 100% Full-Attention & Full `Top-8`. In 6-layer × 6-step fixed-routing tests (`test_10`), `exact` matches `BF16` at `cos > 0.9995`, `--fast-gemm` matches `BF16` at `cos > 0.9990`, and `ON -> OFF` runtime toggling reproduces `max_abs = 0.0`.

### Core Architecture

1. **Lifetime-Disjoint 3-Bank MoE Arena, 4-Ring Zero-Wait NVMe Streaming (`-130.9 MiB` Net VRAM), Double-Buffered `VulkanContext` & GPU `PreAdapter`**: Fits comfortably inside PS5 RADV's `11.125 GiB` allocatable Vulkan UMA ceiling (`gpu_workspace_bytes = 4,574.6 MiB` + **four `341.1 MiB` MoE rings `moe_rings: 4`** + **three `769 MiB` co-resident MoE INT8 banks `moe_unpack_banks: 3`**), Onion WB `HOST_CACHED` wire/readback buffers, 2-slot double-buffered command pools/fences/descriptor sets (`submit_async()` ping-pong + `VK_QUERY_TYPE_TIMESTAMP` hardware profiler), overlapped 8-core CPU `Own` MoE bucketing during `Heads 0..2 (Own)` GPU execution, and a 0-ULP GPU `PreAdapter` (`op_mode == 7`) + Step-0 `FourierRoPE` cache.
2. **Unidirectional 2-Socket `:8091` TCP, 2-Slot Async Ping-Pong 4-Chunk (`25% × 4`) `Tr1`/`Tr2 RS`, `Tr2 RS` Next-Layer 7-Tensor Pre-Unpack, `50% → 75% → 100%` Multi-Milestone `AG` & Symmetric `TP0`/`TP1` `Split-KV`**: Eliminates FreeBSD `inpcb` lock contention via dedicated `tx_fd_` / `rx_fd_` sockets, overlaps GPU chunk `idx+1` with CPU/NIC TX of chunk `idx` across `Tr1 RS` and `Tr2 RS`, pre-unpacks `Layer l+1`'s `QKV`, `AttnProj`, and all 6 MoE trunk tensors inside `Tr2 RS`'s idle LAN bubble, wakes the peer GPU at both `50%` and `75%` RX milestones (`wait_rx_bytes`), overlaps `Heads 0..2 (Peer Chunk 0)` behind `Tr1 AG`, and runs symmetric `TP0`/`TP1` `Split-KV` Phase A inside `Tr2 AG`.
3. **9 Wave64 Shaders `< 32 KiB`, Single-Loop `v_pk_fma_f16` `Q@K^T` FlashAttention, 16-Weight `dwordx4` Unpack, Fused `RMSNorm+ConvRot-256` / `merge_w+3Way` & Dual-Accumulation `BM=64` GEMM**: Collapses `mHC` barriers from `152 -> 4` via `subgroupShuffleXor` and fuses `RMSNorm + ConvRot-256` (`32,264 B`), accumulates 128-elem RMS-normalized `Q @ K^T` in a single `v_pk_fma_f16` loop with KV prefetch & `exp2` Online-Softmax (`32,580 B`), unpacks 16 `W3A8`/`W4_INT8` weights per thread via 128-bit `dwordx4` stores (`30,932 B`), unifies `BM=64` + `merge_w + 3-Way BF16 Residual Combine` (`25,268 B`) across both **bit-exact 32-elem FP32 flush (`flags & 64u`, `exact`)** and **high-speed 256-elem `v_pk_fma_f16` (`balanced`)**, keeps **100% of Audio and Text blocks in exact `Q8_0` across every step and layer**, and lets clients toggle per-request `--preset {balanced,exact,fast,turbo}` and `--profile-kernels` dynamically over `MG2L` without restarting PS5.
