# loss-1d host-only B3/R2 NS5 replay simulator (offline)

2027-01-02 JST。capture-11 の packed fixture (`build/private-data/loss1d-fixture/`,
aggregate `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`) から、
production 忠実な B3/R2 NS5 replay を host のみで実行する simulator。device/ADB/gate/build/
prereg なし。数値帯の合否は独立 Astra の計算待ち。

## 修正履歴

- `b3b8ceb` は BLOCKED (high の丸め残差と low の和を失っていた)。`eb080ee` で 4 chains
  (G, G2, poly 2 terms SAME ACC, next 2 terms SAME ACC)、raw B3/sc、1 chain 1 split、
  physical K slice、FTZ 境界、nominal ref を実装し Astra normal relL2 と一致。
- 本コミットで scaled converter model (`hmx_ns1_read_pair`: 2 回の convert_and_read と
  `/64` RN16、その間の plain `-high*identity` MMA) を追加し、`modeled_terms` を 6/iter=30 に
  修正、DSP EXPECT カウンタを handler から導出、scaled FTZ 予測を追加。

## scaled converter model (hmx_ns1_read_pair)

`hmx_ns1_read_pair` は `hmx_rs_convert_and_read` を 2 回呼び、各回で
`hi[i] = double_to_fp16(fp16_to_double(raw) / 64.0)`、間に `hmx_ns1_plain_add(neg_hi, ident)`
の plain MMA、次いで signed residual を lo として読む。したがって:

```
R(t) = RN16( RN16(64*t) / 64 )
high = R(acc)
low  = R(acc - high)
```

を全 4 chain 境界 (G, G2, poly, next の各 split) に適用する。係数 split と入力 split は不変
(RN16 high + residual low、入力は packer の hi/lo ペア)。`R(t)` は通常値では `RN16(t)` と
同じだが、subnormal 近傍 (例 `3e-8`) では `R=0`、`RN16=5.96e-8` と異なる。

## 入力と参照

- 12 ケース (canonical wide 64×N、f16 hi/lo ペア): `x = double(hi) + double(lo)`。
- FP64 reference (decimal a=3.4445, b=-4.775, c=2.0315): 5 回の
  `G = X @ X.T; X = a*X + (b*G + c*(G@G)) @ X`。
- Astra 参照の出力 Frobenius norms: `6.7566587472736437, 6.9023137910523804,
  5.8399187558599541, 6.1865023067853784, 7.3333799280075116, 7.4785879942881062,
  6.8506114566806495, 6.8811612967079983, 6.2711129214167052, 6.5178283198421747,
  7.232606892361785, 7.2960780872589313`。

## 疑似コード (4 chains、1 chain 1 split)

```
split_coeff(c): hi = RN16(c); lo = RN16(c - hi)
G    = split(B3(X, X^T))                 # 64x64
G2   = split(B3(G, G))                   # 64x64
poly = split(sc(G,b) + sc(G2,c))         # 2 terms SAME ACC
next = split(sc(X,a) + B3(poly,X))       # 2 terms SAME ACC
scaled: split = (R(acc), R(acc - R(acc))) with R(t)=RN16(RN16(64*t)/64)
FTZ:    low = 0 if |low| < 2^-14 at every split boundary
```

## DSP EXPECT カウンタ (hmx_mode54_ts3.h / hmx_mode51_ns.h / hmx_mode50_rs.h から導出)

per output tile per chain: `clear_acc` (mx 1, sync 1); per term per K slice:
`hmx_ns1_b3_add` (prologue 5 tiles/80 vectors, midkernel 3 tiles/48 vectors, mma_b3 3, sync 6);
`read_pair` = 2 `convert_and_read` (cvt 2, store 2, sync 2, recon_loops 1, recon_vectors 16 各)
+ `plain_add` (mma_plain 1, sync 2)。

| counter | square (64×64) | wide (64×128) |
| --- | --- | --- |
| actual_output_tiles | 80 | 100 |
| actual_slices (K slices) | 240 | 440 |
| actual_read_pairs | 80 | 100 |
| plain_sub_mma | 80 | 100 |
| convert_and_read | 160 | 200 |
| mx | 80 | 100 |
| mma_b3 | 720 | 1320 |
| mma_plain | 80 | 100 |
| mma | 800 | 1420 |
| prologue_tiles / vectors | 1200 / 19200 | 2200 / 35200 |
| midkernel_tiles / vectors | 720 / 11520 | 1320 / 21120 |
| cvt | 320 | 400 |
| store | 320 | 400 |
| recon_loops | 160 | 200 |
| recon_vectors | 2560 | 3200 |
| sync | 2000 | 3340 |

semantic (modeled) counters: `modeled_chains = 4 × 5 = 20`、`modeled_terms = 6 × 5 = 30`
(G, G2, poly×2, next×2)。actual counters は simulator が model する物理カウンタで、device 実測の
EXPECT として使う。全 12 ケースで `overflow=0`、`nonfinite=0` (normal / scaled とも)。

## 12 ケースの予測 (normal と scaled、relL2 vs 同一 nominal FP64 ref)

| case | normal relL2 | Astra normal | scaled relL2 | Astra scaled |
| --- | --- | --- | --- | --- |
| step1.wq | 7.837482898e-06 | 7.837482898e-6 | 7.880497049e-06 | 7.8804970486241486e-6 |
| step1.wk | 7.131909109e-06 | 7.131909109e-6 | 7.708641763e-06 | 7.7086417630786667e-6 |
| step1.wv | 1.597770158e-05 | 1.597770158e-5 | 1.584201355e-05 | 1.5842013548067648e-5 |
| step1.wo | 1.377146819e-05 | 1.377146819e-5 | 1.371218797e-05 | 1.3712187967370093e-5 |
| step1.ffn_w1 | 6.164196830e-06 | 6.16419683e-6 | 6.280971627e-06 | 6.2809716271773282e-6 |
| step1.ffn_w2 | 7.140772280e-06 | 7.14077228e-6 | 7.239014665e-06 | 7.2390146652336894e-6 |
| step2.wq | 5.875462955e-06 | 5.875462955e-6 | 6.204988355e-06 | 6.2049883552543548e-6 |
| step2.wk | 6.450189582e-06 | 6.450189582e-6 | 6.275125622e-06 | 6.2751256217514545e-6 |
| step2.wv | 1.224901922e-05 | 1.224901922e-5 | 1.208331281e-05 | 1.2083312808915161e-5 |
| step2.wo | 1.067835194e-05 | 1.067835194e-5 | 1.070558091e-05 | 1.0705580909886559e-5 |
| step2.ffn_w1 | 6.118385516e-06 | 6.118385516e-6 | 6.026846091e-06 | 6.026846090646296e-6 |
| step2.ffn_w2 | 6.069585443e-06 | 6.069585443e-6 | 6.111206597e-06 | 6.1112065968555361e-6 |

- normal aggregate `cfeede7fe9e4397cbc9d2f86ae6a0a54f5e33c25604e672d511d7146d37877df`。
- scaled aggregate `f2981a03f40652bf48b56a9cac708e5abac463f7734273e402ba1c477a20f920`。

## 12× FTZ 予測 (scaled converter + FTZ 境界、同一 nominal FP64 ref)

| case | scaled+FTZ norm | relL2 |
| --- | --- | --- |
| step1.wq | 6.7567502226955805 | 2.962752229e-03 |
| step1.wk | 6.9013992210540396 | 3.345794075e-03 |
| step1.wv | 5.8396166710533670 | 3.921161057e-03 |
| step1.wo | 6.1866018480008416 | 3.669912043e-03 |
| step1.ffn_w1 | 7.3334042930111920 | 1.766620575e-03 |
| step1.ffn_w2 | 7.4786355587700371 | 1.515761998e-03 |
| step2.wq | 6.8504358066449837 | 2.466563438e-03 |
| step2.wk | 6.8818575249393303 | 2.878987385e-03 |
| step2.wv | 6.2711276044112481 | 3.423544269e-03 |
| step2.wo | 6.5175501931759925 | 3.209730066e-03 |
| step2.ffn_w1 | 7.2327384869376870 | 1.675441113e-03 |
| step2.ffn_w2 | 7.2956709465036980 | 1.383949136e-03 |

scaled+FTZ aggregate `b14915246a71e07120b2e820fabfd05fdc17cae6d0cc6190eb869ee452310264`。
normal+FTZ aggregate `499601ed6ef414adf07e3ccfeaa217a188f20c60e03613b68b2d81ef02ea5f8b`。

## negatives (すべて同じ nominal FP64 ref)

- 旧 ts-3 係数 FP64 relL2 範囲 0.0034971074194860233–0.0046250228408016838 (Astra 一致)。
  normal aggregate `688b7cc53c390f2eda759f35bd8aee22a499e9869cb7257ceb9d5aee29d45f91`、
  scaled `ac89488aba6741e6d64b5f3ff298f4749d1a66a42851a7b94d3f065924d09f7b`。
- lost-low: normal `2a4911ecd02e7def79400ae7c53cf24fb50ac5b8f2e3f5827811e422966d2a74`、
  scaled `a8cd13eb39c2ee50e181ad25c50b2ab3ce25a5e7840f38bc2464277220eff881`。
- FTZ: normal `499601ed…`、scaled `b1491524…`。
- いずれも normal/scaled (~6e-6–1.6e-5) より 100 倍以上大きい (cancellation 確認)。

## prereg 設計案 (まだ登録しない、独立 Astra freeze 待ち)

- 1 RPC evidence: capture-11 と同じ gated 1 session / 1 instrumentation (retry 0) の安全モデル
  (`gadb` lock pin、sticky loss、EPOCHREALTIME monitor、ownership) を再利用。1 body で 12 ケースを
  順に replay し、各ケースの出力 hi/lo を slots に置き、Frobenius norm と relL2 を host で判定。
- 12 ケースは square 6 (wq,wk,wv,wo + ffn_w1/ffn_w2 wide) と wide 2 形状を含む。1 RPC で 12
  ケース分の slots が必要: 64×128 × 2 (hi/lo) × 2 bytes = 32 KiB/case → 12 ケースは 384 KiB。
  既存 ts-3 slots は 144 planes × 8192 ints なので、loss-1d は 12 ケースを 1 case ずつ処理し
  結果のみ記録する (中間 X は VTCM に 1 ケース分のみ)。VTCM: X 64×128 hi/lo = 32 KiB +
  G/G2/poly 64×64 ×3 × 2 × 2 = 48 KiB → ts-3 の 12 KiB VTCM と同様にタイルストリーミングが
  必要 (device 実測前の仮説、feasibility は独立に検証)。
- 予測 (normal / scaled / FTZ) は上記 12× 表、帯は独立 Astra 計算後に freeze。device prereg は
  まだ行わない。
