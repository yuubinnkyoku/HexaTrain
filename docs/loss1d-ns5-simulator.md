# loss-1d host-only B3/R2 NS5 replay simulator (offline)

2027-01-02 JST。capture-11 の packed fixture (`build/private-data/loss1d-fixture/`,
aggregate `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`) から、
production 忠実な B3/R2 NS5 replay を host のみで実行する simulator。device/ADB/gate/build/
prereg なし。数値帯の合否は独立 Astra の計算待ち。

## 入力と参照

- 12 ケース (canonical wide 64×N、f16 hi/lo ペア): `x = double(hi) + double(lo)`。
- FP64 reference (decimal a=3.4445, b=-4.775, c=2.0315): 5 回の
  `G = X @ X.T; X = a*X + (b*G + c*(G@G)) @ X`。
- Astra 参照の出力 Frobenius norms (order step1 then step2、wq wk wv wo ffn_w1 ffn_w2):
  `6.7566587472736437, 6.9023137910523804, 5.8399187558599541, 6.1865023067853784,
  7.3333799280075116, 7.4785879942881062, 6.8506114566806495, 6.8811612967079983,
  6.2711129214167052, 6.5178283198421747, 7.232606892361785, 7.2960780872589313`
  (FP64 reference の再計算と 0 差で一致)。

## 疑似コード (ts-3 exact tile/pass/reconstruction semantics)

```
split_coeff(c):  hi = RN16(c); lo = RN16(c - hi)         # residual low (nonzero)
DA = diag(a_hi, a_lo)  N x N    # right-multiply X * DA  (canonical wide)
DB = diag(b_hi, b_lo)  64 x 64  # Gram space
DC = diag(c_hi, c_lo)  64 x 64
identity operand I = (1.0, 0.0)  # explicit zero low (cross terms vanish)

b3_tile_matmul(A, B):            # A: rows x inner, B: inner x cols
  for each 32x32 output tile (ti, tj):
    ACC = 0                       # cleared per output tile
    for k in 0..inner-1:          # pass over the reduction index
      MMA x3: ahi*bhi + ahi*blo + alo*bhi   # no lo*lo
    reconstruct: h = RN16(ACC); l = RN16(ACC - h)
    FTZ branch: l = 0 if |l| < 2^-14 (normal branch keeps l)

NS5 (5 iterations):
  G  = b3_tile_matmul(X, X^T)     # 64 x 64 (X X^T)
  G2 = b3_tile_matmul(G, G)       # 64 x 64
  B  = b3_tile_matmul(G, DB) + b3_tile_matmul(G2, DC)   # 64 x 64
  X' = b3_tile_matmul(X, DA) + b3_tile_matmul(B, X)      # 64 x N
```

- 係数は RN16 high + residual low の split (`a_lo`, `b_lo`, `c_lo` は非ゼロ)。
  `a*X` は right-multiply `X * DA` (N×N 対角)、`B X` は 64×64 × 64×N。
- identity operand は explicit zero low `(1.0, 0.0)`。ts-3 mode51 の「係数が f16 厳密なので
  `hmx_ns1_zero` を使う」条件と異なり、loss-1d では係数 residual low を明示的に持つ。
- normal branch は subnormal low を保持、FTZ branch は `|l| < 2^-14` を 0 にする。

## counters / range / overflow

`B3Counters`: `tiles` (32×32 output tiles)、`passes`、`mma` (3 × inner per tile)、
`recon_loops`、`recon_vectors`、`prologue_tiles`、`midkernel_tiles`、`overflow`、
`nonfinite`。全 12 ケースで `overflow=0`、`nonfinite=0`。f16 範囲 `|v| <= 65504` を超えた
場合は overflow を記録する。

## 12 ケースの simulator 出力 (normal branch, 3.4445/-4.775/2.0315)

| case | simulator norm | Astra FP64 ref | relL2 vs FP64 |
| --- | --- | --- | --- |
| step1.wq | 6.7572384418944687 | 6.7566587472736437 | 6.619e-03 |
| step1.wk | 6.9024084042642331 | 6.9023137910523804 | 7.190e-03 |
| step1.wv | 5.8403555454120806 | 5.8399187558599541 | 1.267e-02 |
| step1.wo | 6.1868271779258412 | 6.1865023067853784 | 1.137e-02 |
| step1.ffn_w1 | 7.3323014195080658 | 7.3333799280075116 | 4.125e-03 |
| step1.ffn_w2 | 7.4790047407834832 | 7.4785879942881062 | 4.279e-03 |
| step2.wq | 6.8504844018520306 | 6.8506114566806495 | 6.023e-03 |
| step2.wk | 6.8807839389849370 | 6.8811612967079983 | 6.208e-03 |
| step2.wv | 6.2706028130759464 | 6.2711129214167052 | 1.034e-02 |
| step2.wo | 6.5184388999088467 | 6.5178283198421747 | 9.332e-03 |
| step2.ffn_w1 | 7.2331519785890404 | 7.2326068923617850 | 4.061e-03 |
| step2.ffn_w2 | 7.2977444525258157 | 7.2960780872589313 | 3.804e-03 |

- simulator aggregate: `a23c26cdd1b3bb3de3f0591697dd0779e885a2641c4c3e6497639e0a7bf16e0f`。

## negatives

- **旧 ts-3 係数** (`3.4453125, -4.7734375, 2.03125`) の FP64 relL2 範囲は
  `0.0034971074194860233` (step1.wv) 〜 `0.0046250228408016838` (step2.wk) で Astra 値と一致。
- **lost-low** (plain f16 低部ゼロ): simulator aggregate が変わる
  (`c841c425fed02264e0cce2fbbe038526df77bbbcf811b109ebae60bdb5bed264`)。
- **FTZ branch**: aggregate `577c1a81d91f050e7dfe9281193bc58d0fd8d22e5d320b2c542a98826ee4cb78`
  (normal branch と別)。

## DSP 実現性 (feasibility)

- 32×32 tile と 3-product B3、R2 2-convert sign separation は ts-3 (mode 54) で実証済みの
  セマンティクスであり、loss-1d の 64×N (N=64/128) は 64×64 の 2×2 タイルまたは 64×128 の
  2×4 タイルで構成できる。
- 係数は RN16 high + residual low の 2 成分で、`DA` は N×N 対角 (N=128 で 16384 要素 = 32 KiB
  f16 pair 相当だが、対角は定数なのでスカラーで代替可能)、`DB`/`DC` は 64×64 対角 (定数)。
- `X` は 64×128 の hi/lo ペア = 64×128×2×2 bytes = 32 KiB (f16)。VTCM に収まるかは ts-3 の
  12 KiB VTCM と同様のタイルストリーミングで検討が必要 (device 実測前の仮説)。
- 全 12 ケースで f16 overflow / nonfinite なし。FTZ/normal の差は小さいが別 aggregate として
  記録される。
- 本シミュレータは host の float64 ACC を使用しており、DSP の固定小数点/f32 ACC とは
  丸めが異なる。数値帯・prereg は独立 Astra の計算・freeze まで行わない。
