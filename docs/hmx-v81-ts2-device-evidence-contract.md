# Mode 53 証跡契約

[事前登録](hmx-v81-ts2-device-prereg.md) と
[共有ヘッダー](../host_tests/hmx_acc_residual_rpc/hmx_ts2_contract.h) を同時に凍結する。
schema 0x0C2A5015、stamp 0x0C2A6012、q=6、trials=1。

## 配置と書き込み検査

64×64 の 1 面は 8192 bytes。7 個の可変ペア行列だけで 114688 bytes を要し、
従来の 12288 bytes の VTCM 枠を超える。Mode 50 同様に DSP の静的 DDR 配列と
L2 arena を採用する。読取専用の W0/A2/NCA は 6 面、可変状態は
weight, momentum, x, gram, square, poly, next の各 2 面。
32×32 の切り出し用 ah/al/wh/wl/high/low と対角 dbeta/dneglr も静的領域に置く。

|領域|開始 offset (bytes)|内容|
|---|---|---|
|VTCM|0, 2048, 4096, 6144, 8192|act, wgt, positive, negative, recon 各 2048|
|VTCM|10240, 10496|bias 0/1 各 256|
|VTCM|10752, 10880|guard 128、untouched 1280|
|VTCM|12160, 12164|volatile uint32 P/B 完了数。専用 128 bytes|
|VTCM|12288|末尾 guard 128、総要求 12416 (Mode 53 限定)|
|L2 arena|0, 2048, 4096|alo, wlo, whi 各 2048|
|L2 arena|6144, 6272|guard 各 128、計 6400|

アドレスゲート 0x1f、guard の vector fill、sync、両端 echo 0x5A5A5A5A、
Mode 49 の scalar refill、sync、終了時の両 guard と untouched の検査を維持する。
これは要求サイズの静的検証であり、実機での割当可否は未測定。

results は 294912 個の int32。P/H/L の base は 0/98304/196608。
各面の位置は base + (t−1)·4096 + row·64 + col、各値は 0..65535 の有限な f16 ビット。
初期値は slot i ごとに [A5A5,5A5A,A55A,5AA5][i mod 4]。
単独の語との一致は拒否しない。store の 1024 セル完了後のみ volatile counter を 1 増やす。
host は 72 面すべてを個別に 4096 個の **little-endian uint32** として FNV-1a 32
(offset 2166136261、prime 16777619) に通す。初期面の 0x9FCECDC5 と一致したら拒否。
完了数は欠落した store、FNV は面全体の未着地を検出する。部分的な未着地や
同数の重複書き込みまで単独で証明する検査ではない。

## metadata と EXPECT

1024 int。0–8 は generic magic、arch 81、VTCM 12416、時間、power/lock、
実行フラグ 1、trials 1。9/12 build 二重 echo、10 selector、11 schema、13 初期面 FNV、
14–17 failure/first_bad/address/cleanup、18–22 guards/untouched/echo、
23–31 operand log と bias、32–35 restore FNV pre=post=wgt と match、
36–40 total sync/init sync/iters/completed/gate points = 70658/2/24/24/24、
41–42 coverage = 96/192。P/B 累計は 64/80、step は 96/480 起点、stride 16。
各ブロックの先頭 14 語は次表の順。残り 2 語は予約。

|field|P/step|B/step|P×24|B×24|
|---|---:|---:|---:|---:|
|MMA|280|928|6720|22272|
|cvt|176|352|4224|8448|
|store|176|352|4224|8448|
|sync|736|2208|17664|52992|
|mx|88|88|2112|2112|
|recon loops|88|176|2112|4224|
|recon vectors|1408|2816|33792|67584|
|pro tiles|0|1400|0|33600|
|pro vectors|0|22400|0|537600|
|mid tiles|0|840|0|20160|
|mid vectors|0|13440|0|322560|
|MMA plain|280|88|6720|2112|
|MMA B3|0|840|0|20160|
|coverage|4|8|96|192|

1 step の項数は 3+5·(1+1+2+2)+2=35、保存点は 1+5·4+1=22。
主積は 35·4·2=280、B3 はその 3 倍。ts-1 の 8 倍則は主積に適用する。
残差減算は保存点ごとに 4 回で 88、B MMA は 840+88=928。
sync は P が 2·280+2·88、B が 6·280+(2+2+2)·88。
両 arm で MMA 28992、cvt/store 各 12672、mx 4224、sync 70656+初期 2。
readout 完了数は HMX の store 数と別に検証する。

## 実行と独立検証

Phase B では Vibe が lineage、6 digest、全予測と oracle、タイル順序と転置、
対角 wlo、ACC 境界、カウンタ、負の対照、runner と文書を独立照合する。
DSH が結果を commit する。承認時だけ PREVALIDATION.md に独立行
`phase_b=PASS` を記録する。未記録、曖昧な端末、active run の疑い、
ステータス不明、旧 stamp、digest 不一致、予算消費済みは停止。
runner は `hexatrain-ts2`、`--min-mem 1`、identity 6 30 strict、
body 6 53 を各 1 回。session、identity、時刻、stdout、slots、meta、digest を保存。
識別子やローカルパスは公開前に除外し、skel/stub バイナリは commit しない。

RPC/capture/close、範囲、有限性または pristine 違反は HOST_CONTRACT_FAILED、
DSP metadata 契約違反は TS2_CONTRACT_FAILED。実行前停止は BLOCKED。
契約違反時に数値判定を行わず、retry 0。
Phase E は §78/§120 に従い stdout 抽出・CSV・digest を SHA-256 で三点照合し、
全ステップの relL2、枝、ceiling、収束、coverage、pristine を独立再計算する。
