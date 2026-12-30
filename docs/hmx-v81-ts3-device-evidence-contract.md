# Mode 54 証跡契約

[事前登録](hmx-v81-ts3-device-prereg.md) と
[共有ヘッダー](../host_tests/hmx_acc_residual_rpc/hmx_ts3_contract.h) を同時に凍結する。
schema 0x0C2A5016、stamp 0x0C2A6013、q=6、trials=1。

## 配置と書き込み検査

形状 0 = ffn_w1 [64,128] (wide: G = X Xᵀ、X ← aX + Bmat X)、
形状 1 = ffn_w2 [128,64] (tall: G = Xᵀ X、X ← aX + X Bmat)。
各形状の最大は 128×64 = 8192 要素。行列は ts-2 同様に DSP の静的 DDR 配列と
L2 arena に置く。読取専用 W0/A2/NCA は形状ごとに 6 面、可変状態は
t3_weight, t3_momentum, t3_x, t3_gram, t3_square, t3_poly, t3_next の各 2 面
(ts-2 の ts2_* と衝突しないよう t3_ 接頭辞)。32×32 切り出し用 ah/al/wh/wl/high/low と
対角 dbeta/dneglr も静的領域に置く。

|領域|開始 offset (bytes)|内容|
|---|---|---|
|VTCM|0, 2048, 4096, 6144, 8192|act, wgt, positive, negative, recon 各 2048|
|VTCM|10240, 10496|bias 0/1 各 256|
|VTCM|10752, 10880|guard 128、untouched 1280|
|VTCM|12160, 12164|volatile uint32 P/B 完了数。専用 128 bytes|
|VTCM|12288|末尾 guard 128、総要求 12416 (Mode 54 限定)|
|L2 arena|0, 2048, 4096|alo, wlo, whi 各 2048|
|L2 arena|6144, 6272|guard 各 128、計 6400|

アドレスゲート 0x1f、guard の vector fill、sync、両端 echo 0x5A5A5A5A、
Mode 49 の scalar refill、sync、終了時の両 guard と untouched の検査を維持する。
これは要求サイズの静的検証であり、実機での割当可否は未測定。

results は 1179648 個の int32 (2 形状 × 72 面 × 8192)。形状ブロックは
shape × 589824、面は P/H/L = 0/196608/393216 起点、各ステップは 8192 語。
各面の位置は plane_base + (t−1)·8192 + row·n + col、各値は 0..65535 の有限な f16 ビット。
初期値は slot i ごとに [A5A5,5A5A,A55A,5AA5][i mod 4]。
単独の語との一致は拒否しない。store の 1024 セル完了後のみ volatile counter を 1 増やす。
host は 144 面すべてを個別に 8192 個の **little-endian uint32** として FNV-1a 32
(offset 2166136261、prime 16777619) に通す。初期面の 0x6E80FDC5 と一致したら拒否。
完了数は欠落した store、FNV は面全体の未着地を検出する。部分的な未着地や
同数の重複書き込みまで単独で証明する検査ではない。

## metadata と EXPECT

1024 int。0–8 は generic magic、arch 81、VTCM 12416、時間、power/lock、
実行フラグ 1、trials 1。9/12 build 二重 echo、10 selector、11 schema、13 初期面 FNV、
14–17 failure/first_bad/address/cleanup、18–22 guards/untouched/echo、
23–31 operand log と bias、32–35 restore FNV pre=post=wgt と match、
36–40 total sync/init sync/iters/completed/gate points = 244226/2/24/24/24、
41–42 coverage = 384/768、43 shapes=2、44 shape_counters=1、45 total pristine=0x09929DC5。

形状ブロックは 48 + shape·488 (2 形状で 48+976=1024 語)。
各ブロックは cumP (+0、13 カウンタ + coverage)、cumB (+16、13 + coverage)、
step ブロック (+32、24 ステップ × stride 16)。step ブロックは
+0..+12 B カウンタ、+13 B coverage (16)、+14 P coverage (8)、+15 zero。
P の per-step カウンタは毎ステップ同一なので cumP (24 倍) に記録し、
step ブロックには P coverage のみを置く。

|field|s0 P/step|s0 B/step|s1 P/step|s1 B/step|合計×24|
|---|---:|---:|---:|---:|---:|
|MMA|584|1868|456|1484|105408|
|cvt|232|464|232|464|33408|
|store|232|464|232|464|33408|
|sync|1400|4200|1144|3432|244224|
|mx|116|116|116|116|11136|
|recon loops|116|232|116|232|16704|
|recon vectors|1856|3712|1856|3712|267264|
|pro tiles|0|2920|0|2280|124800|
|pro vectors|0|46720|0|36480|1996800|
|mid tiles|0|1752|0|1368|74880|
|mid vectors|0|28032|0|21888|1198080|
|MMA plain|584|116|456|116|30528|
|MMA B3|0|1752|0|1368|74880|
|coverage|8|16|8|16|384/768|

1 step の項数は 3+5·(1+1+2+2)+2=35、保存点は 1+5·4+1=22、出力タイル数は両形状とも 8、
Gram 系 4 タイル。各項の k タイル数は実際の内積長から導出:
mom (n/32, n/32, m/32)、g (tall: m/32, wide: n/32)、g2 2、bm (2,2)、
ns (n/32, tall: n/32, wide: m/32)、update (n/32, n/32)。
s0 (wide) の主積 584、s1 (tall) の主積 456。B3 はその 3 倍 (s0 1752、s1 1368)。
残差減算は保存点ごとに 1 回 (36 タイル) で MMA plain 116 (s0/s1 共通: タイル数 116)。
sync は P が 2·MMA_plain + 2·36、B が 6·MMA_B3 + 2·36 + 2·2·36。
両 arm・両形状で MMA 105408、cvt/store 各 33408、mx 11136、sync 244224+初期 2。
readout 完了数は HMX の store 数と別に検証する。

## 実行と独立検証

Phase B では独立検証者が lineage、12 digest、全予測と oracle、タイル順序と転置、
対角 wlo、ACC 境界、カウンタ、負の対照、runner と文書を独立照合する。
DSH が結果を commit する。承認時だけ PREVALIDATION.md に独立行
`phase_b=PASS` を記録する。未記録、曖昧な端末、active run の疑い、
ステータス不明、旧 stamp、digest 不一致、予算消費済みは停止。
runner は `hexatrain-ts3`、`--min-mem 1`、identity 6 30 strict、
body 6 54 を各 1 回。session、identity、時刻、stdout、slots、meta、digest、
2 秒間隔の top-resumed 記録を保存。
識別子やローカルパスは公開前に除外し、skel/stub バイナリは commit しない。

RPC/capture/close、範囲、有限性または pristine 違反は HOST_CONTRACT_FAILED、
DSP metadata 契約違反は TS3_CONTRACT_FAILED。実行前停止は BLOCKED。
契約違反時に数値判定を行わず、retry 0。