# loss-1d host-only B3/R2 NS5 replay simulator (offline)

2027-01-02 JST。capture-11 の packed fixture (`build/private-data/loss1d-fixture/`,
aggregate `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`) から、
production 忠実な B3/R2 NS5 replay を host のみで実行する simulator。device/ADB/gate/build/
prereg なし。数値帯の合否は独立 Astra の計算待ち。

## b3b8ceb の BLOCKED と修正

独立レビューで b3b8ceb が BLOCKED: 旧実装 (L199-200/206-207) は high の丸め残差と low の和を
失っていた。hmx_mode54_ts3.h L74-116, L200-205 は 1 iteration に 4 chains (G, G2, poly は
2 terms を SAME ACC、next も 2 terms を SAME ACC)。修正版:

- `B3(A,B) = Ah@Bh + Ah@Bl + Al@Bh` (raw B3、lo*lo なし)。
- `sc(A,d) = Ah*dh + Ah*dl + Al*dh` (係数 split の対角。対角 low は matching tile のみ、
  identity low は zero)。
- 1 chain につき **1 回だけ split**: `poly = split(sc(G,b) + sc(G2,c))`、
  `next = split(sc(X,a) + B3(poly,X))`、`G = split(B3(X,X^T))`、`G2 = split(B3(G,G))`。
- 物理 32×32 K slice を各 term ごとに数える (zero diagonal tile を含む)。出力 tile ごとに
  1 read_pair (hmx_ns1_read_pair: h=RN16(ACC), ACC-h の符号付き residual を lo として読む)。
- modeled counters と actual counters を分離。
- FTZ は宣言された split 境界すべてで適用 (normal branch は subnormal low を保持)。
- すべての variant は **同じ nominal FP64 reference** (元の入力、元の係数) と比較する。

## 入力と参照

- 12 ケース (canonical wide 64×N、f16 hi/lo ペア): `x = double(hi) + double(lo)`。
- FP64 reference (decimal a=3.4445, b=-4.775, c=2.0315): 5 回の
  `G = X @ X.T; X = a*X + (b*G + c*(G@G)) @ X`。
- Astra 参照の出力 Frobenius norms (order step1 then step2、wq wk wv wo ffn_w1 ffn_w2):
  `6.7566587472736437, 6.9023137910523804, 5.8399187558599541, 6.1865023067853784,
  7.3333799280075116, 7.4785879942881062, 6.8506114566806495, 6.8811612967079983,
  6.2711129214167052, 6.5178283198421747, 7.232606892361785, 7.2960780872589313`
  (FP64 reference の再計算と 0 差で一致)。

## 疑似コード (修正後、ts-3 exact tile/pass/reconstruction semantics)

```
split_coeff(c): hi = RN16(c); lo = RN16(c - hi)      # residual low (nonzero)
b3(A,B):   ACC=0 per output tile; for each K slice: ACC += Ah@Bh + Ah@Bl + Al@Bh
           one read_pair per output tile -> (h=RN16(ACC), l=RN16(ACC-h))
sc(A,d):   matching diagonal tile: ACC += Ah@dh + Ah@dl + Al@dh  (else 0, still counted)
           identity low = 0
NS5 (5 iterations, 4 chains each):
  G    = split(B3(X, X^T))                    # 64x64
  G2   = split(B3(G, G))                      # 64x64
  poly = split(sc(G,b) + sc(G2,c))            # two terms SAME ACC
  next = split(sc(X,a) + B3(poly,X))          # two terms SAME ACC
FTZ branch: l = 0 if |l| < 2^-14 at every split boundary
```

## counters / range / overflow

`Counters`: actual — `actual_slices` (物理 32×32 K slice 総数)、`actual_b3_mma` (3/slice)、
`actual_sc_mma` (3/slice)、`actual_read_pairs`、`actual_output_tiles`; modeled —
`modeled_chains` (4 × NS_STEPS = 20)、`modeled_terms` (poly 2 + next 2 = 4 per iteration)、
`modeled_tiles`; `overflow`、`nonfinite`。全 12 ケースで `overflow=0`、`nonfinite=0`。

## 12 ケースの simulator 出力 (normal branch) と Astra 独立 normal relL2

| case | simulator norm | Astra FP64 ref | relL2 vs FP64 | Astra normal relL2 |
| --- | --- | --- | --- | --- |
| step1.wq | 6.7566589644250667 | 6.7566587472736437 | 7.837482898e-06 | 7.837482898e-6 |
| step1.wk | 6.9023130354801330 | 6.9023137910523804 | 7.131909109e-06 | 7.131909109e-6 |
| step1.wv | 5.8399186861589714 | 5.8399187558599541 | 1.597770158e-05 | 1.597770158e-5 |
| step1.wo | 6.1865043723102913 | 6.1865023067853784 | 1.377146819e-05 | 1.377146819e-5 |
| step1.ffn_w1 | 7.3333810289255030 | 7.3333799280075116 | 6.164196830e-06 | 6.16419683e-6 |
| step1.ffn_w2 | 7.4785886431144162 | 7.4785879942881062 | 7.140772280e-06 | 7.14077228e-6 |
| step2.wq | 6.8506141945626382 | 6.8506114566806495 | 5.875462955e-06 | 5.875462955e-6 |
| step2.wk | 6.8811625054826342 | 6.8811612967079983 | 6.450189582e-06 | 6.450189582e-6 |
| step2.wv | 6.2711142935205544 | 6.2711129214167052 | 1.224901922e-05 | 1.224901922e-5 |
| step2.wo | 6.5178291487655393 | 6.5178283198421747 | 1.067835194e-05 | 1.067835194e-5 |
| step2.ffn_w1 | 7.2326075390362812 | 7.2326068923617850 | 6.118385516e-06 | 6.118385516e-6 |
| step2.ffn_w2 | 7.2960792588421155 | 7.2960780872589313 | 6.069585443e-06 | 6.069585443e-6 |

- simulator normal aggregate: `cfeede7fe9e4397cbc9d2f86ae6a0a54f5e33c25604e672d511d7146d37877df`。

## negatives (すべて同じ nominal FP64 reference と比較)

- **旧 ts-3 係数** (`3.4453125, -4.7734375, 2.03125`) の FP64 relL2 範囲は
  `0.0034971074194860233` (step1.wv) 〜 `0.0046250228408016838` (step2.wk) で Astra 値と一致。
  simulator aggregate `688b7cc53c390f2eda759f35bd8aee22a499e9869cb7257ceb9d5aee29d45f91`。
- **lost-low** (plain f16 低部ゼロ): aggregate
  `2a4911ecd02e7def79400ae7c53cf24fb50ac5b8f2e3f5827811e422966d2a74`。
- **FTZ branch**: aggregate `499601ed6ef414adf07e3ccfeaa217a188f20c60e03613b68b2d81ef02ea5f8b`
  (normal branch と別)。
- いずれも normal (relL2 ~6e-6–1.6e-5) より 100 倍以上大きい (cancellation 確認)。

## DSP 実現性 (feasibility)

- 32×32 tile と 3-product B3、R2 2-convert sign separation は ts-3 (mode 54) で実証済みの
  セマンティクスであり、loss-1d の 64×N (N=64/128) は 64×64 の 2×2 タイルまたは 64×128 の
  2×4 タイルで構成できる。
- 係数は RN16 high + residual low の 2 成分、`DA` は N×N 対角 (定数)、`DB`/`DC` は 64×64 対角。
  `X` は 64×128 の hi/lo ペア = 32 KiB (f16)。VTCM に収まるかは ts-3 の 12 KiB VTCM と同様の
  タイルストリーミングで検討が必要 (device 実測前の仮説)。
- 全 12 ケースで f16 overflow / nonfinite なし。FTZ/normal の差は別 aggregate として記録。
- 本シミュレータは host の float64 ACC を使用しており、DSP の固定小数点/f32 ACC とは丸めが
  異なる。数値帯・prereg は独立 Astra の計算・freeze まで行わない。
