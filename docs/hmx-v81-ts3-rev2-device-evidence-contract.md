# Mode 54 rev2 証跡契約

[事前登録](hmx-v81-ts3-rev2-device-prereg.md) と
[共有ヘッダー](../host_tests/hmx_acc_residual_rpc/hmx_ts3_contract.h) を同時に凍結する。
schema 0x0C2A5017、stamp 0x0C2A6014、q=6、trials=1。

rev1 の証跡契約 ([Mode 54 証跡契約](hmx-v81-ts3-device-evidence-contract.md)) は保存し、
rev2 は以下の差分で置き換える。

## rev1 からの差分

1. **B 判定**: 各ステップ・両形状の relL2 が global に all-normal (`pred_rel_b`) か
   global に all-FTZ (`pred_rel_f`) のどちらか一方の帯内にあること。両形状を通した
   単一枝のみ受理し、ステップ間・形状間の混在は `B3_R2_RECT_TRAINSTEP_OUT_OF_BAND`。
   P は全 24 点帯内かつ t24 < 0.05 (ceiling)。
2. **契約不成立ラベル**: 契約不成立 (RPC/capture/close、範囲、有限性、pristine、metadata 契約) は
   すべて `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED` に統一する。数値解釈禁止。
3. **runner**: `scripts/run_ts3_rev2_body.sh`。所有者端末 serial を
   `ro.serialno` と `ro.boot.serialno` の両方で SHA-256 pin (ASCII、改行なし)。
   生 serial と endpoint はリポジトリ・証跡に置かない。online endpoint は所有者 1 台のみ。
   gate は未取得/他プロジェクト保持/状態不明で fail-closed。active run (アプリ・
   instrumentation・他 RPC probe) 検出で fail-closed。top-resumed は 2 秒間隔で
   timestamp と `mResumedActivity` 内容を記録し、内容欠落・連続性断絶 (>3 s) で停止。
   早期終了 (gate 取得失敗を含む) でも `run_utc.txt` / `stop_status` / `gate_status.txt` /
   `device_dir.txt` を書く。
4. **変異**: 転置欠落 (`transpose_right` / `transpose_left` を 0 にする実変異) が
   schedule mismatch として検出されることを追加する。

## 配置と書き込み検査

形状 0 = ffn_w1 [64,128] (wide: G = X Xᵀ、X ← aX + Bmat X)、
形状 1 = ffn_w2 [128,64] (tall: G = Xᵀ X、X ← aX + X Bmat)。
各形状の最大は 128×64 = 8192 要素。行列は ts-2 同様に DSP の静的 DDR 配列と
L2 arena に置く。読取専用 W0/A2/NCA は形状ごとに 6 面、可変状態は
t3_weight, t3_momentum, t3_x, t3_gram, t3_square, t3_poly, t3_next の各 2 面。
32×32 切り出し用 ah/al/wh/wl/high/low と対角 dbeta/dneglr も静的領域に置く。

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

results は 1179648 個の int32 (2 形状 × 72 面 × 8192)。形状ブロックは
shape × 589824、面は P/H/L = 0/196608/393216 起点、各ステップは 8192 語。
各面の位置は plane_base + (t−1)·8192 + row·n + col、各値は 0..65535 の有限な f16 ビット。
初期値は slot i ごとに [A5A5,5A5A,A55A,5AA5][i mod 4]。
store の 1024 セル完了後のみ volatile counter を 1 増やす。
host は 144 面すべてを個別に 8192 個の **little-endian uint32** として FNV-1a 32
(offset 2166136261、prime 16777619) に通す。初期面の 0x6E80FDC5 と一致したら拒否。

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
両 arm・両形状で MMA 105408、cvt/store 各 33408、mx 11136、sync 244224+初期 2。

## 実行と独立検証

Phase B では独立検証者が lineage、12 digest、全予測と oracle、タイル順序と転置、
対角 wlo、ACC 境界、カウンタ、負の対照、runner と文書を独立照合する。
DSH が結果を commit する。承認時だけ PREVALIDATION.md に独立行
`phase_b=PASS` を記録する。未記録、曖昧な端末、active run の疑い、
ステータス不明、旧 stamp、digest 不一致、予算消費済みは停止。
runner は `hexatrain-ts3rev2`、`--min-mem 1`、identity 6 30 strict、
body 6 54 を各 1 回。session、identity、時刻、stdout、slots、meta、digest、
2 秒間隔の top-resumed 記録 (内容 + timestamp) を保存。
識別子やローカルパスは公開前に除外し、skel/stub バイナリは commit しない。

RPC/capture/close、範囲、有限性、pristine、metadata 契約の不成立はすべて
`B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。実行前停止は BLOCKED。
契約違反時に数値判定を行わず、retry 0。