# ts-2 事前登録　64×64 閉ループの B3/R2 精度

2026-12-29 JST、段階⑤-1。親は ts-1 クローズ `dd880b52461b37492f23e2ff50f77a4a52574176`。
`codex/hmx-ts2-20261229` の新規 Mode 53、q=6、schema `0x0C2A5015`、stamp `0x0C2A6012`。
実行前は **B3_R2_REALSHAPE_TRAINSTEP_UNPROVEN**。ts-1 の公式
`B3_R2_TRAINSTEP_CONTRACT_FAILED` を含む過去の登録・判定は維持する。

## 問いと対象

64×64 を 32×32 の 4 出力タイル、各 2 個の k スライスで計算したとき、
境界誤差が勾配を介して 24 ステップで増幅し、予測帯から外れるかを調べる。
P 単保存と B ペアを同一 body 内で順に各 1 回実行する。1 seed の算術忠実度試験であり、
Muon の最適化、128 以上の形状、LLM 損失、実用速度、NS7 以降は対象外。
帯外だけから境界が原因とは断定できない。

## 入力と計算

PCG64 seed `0x5EED2027C0DE7311`。64×64 標準正規行列の最初の 2 枚を
QR 分解し、R の負対角に対応する Q の列を反転して U,V とする。
uᵢ=(i+0.5)/64、W* は U diag(0.1+0.9uᵢ) Vᵀ を Frobenius ノルム 1 に正規化。
3 枚目から同様に Q を作り、A=Q diag(0.2+0.2uᵢ) Qᵀ、A2=A A。
4 枚目をノルム 1 にした D で W0=W*+D、NCA=−W* A2。生成は double。
各配信値 v の h=RN16(v)、l=RN16(v−h)。P と B の上位は同一ビット。
[6 配列の SHA-256](evidence/ts2-body-0x0C2A6012/fixture-digests.csv) は各 8192 バイトの little-endian binary16 に対するもの。

C=W* A、損失 0.5‖W A−C‖²、勾配 W A2+NCA。buf₀=0。β=0.89990234375
(3B33)、lr=0.0200042724609375 (251F)。各ステップの保存点は次の 22 個。

1. buf ← β buf + W A2 + I NCA。X ← buf のコピー。
2. 5 回、G ← Xᵀ X、G2 ← G G、Bm ← −4.7734375 G + 2.03125 G2、
   X ← 3.4453125 X + X Bm の順に更新する。
3. W ← W − lr X。W と buf を次のステップに引き継ぐ。

各保存点で row, col を 0,32 の順に走査。出力タイルごとに ACC を一度 clear し、
式の項ごとに k=0,32 を加算してから read する。右辺は weight[j,k]=right[k,j]。
A2 の両成分は対称だが、NCA を含め全 dense 右辺に明示的な転置を適用する。
I NCA の左は対角タイルだけ ident、他と低位は zero。対角係数は β,1,−lr,a,b,c
の全てで wlo=zero。非対角タイルもゼロ項を実行する。P は 1 積、B は
hi·hi、hi·lo、lo·hi の順。P は R2 符号再構成、B は同じ ACC から hi を引いて
残差を再構成する。完全な出力を別バッファに作ってから入力を更新する。

## 予測と判定

[独立提供値](evidence/ts2-body-0x0C2A6012/vibe.json) の drift は P, B normal,
B FTZ, FP32 の列順。各 arm の FP64 oracle は配信ビットを復元して全演算を double で行う。
予測は double 積和と上記保存点での P RN16 または B hi/lo 分割。
FTZ は入力 3 配列および全保存点で subnormal の lo だけをゼロにする。
FP32 はペア起点で k 昇順の積と加算を各々 float32 に丸める参考値。
[24 行の予測](evidence/ts2-body-0x0C2A6012/pred-table.csv) と
[低位 census](evidence/ts2-body-0x0C2A6012/low-census.csv) を固定する。
t24 は順に 1.772237e−3、2.507083e−5、1.803193e−3、6.545812e−7。
B の FTZ/normal 最小比は約 71.924 倍で 9 倍を超える。
収束は ‖Wₜ−W*‖/‖W₀−W*‖ を別途報告する。指示書の oracle_B 参考値は
t8/16/24 に 0.3398/0.3828/0.2705。単調性は要求しない。

[契約](hmx-v81-ts2-device-evidence-contract.md) 成功後に限り
‖Wdev−Woracle‖F/‖Woracle‖F を各 t で [pred/3,3pred] と照合する。
P は全 24 点かつ最終値 <0.05、B は全 24 点が normal または全 24 点が FTZ。
途中の枝切替は禁止。両 arm 合格時のみ `B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND`、
帯または ceiling 違反時は `B3_R2_REALSHAPE_TRAINSTEP_OUT_OF_BAND`。

## 停止規則

予算は build/gate/session/identity/body 各 1、retry 0。登録ビルド後のソース変更は
再スタンプと再登録を要する。Phase B は Vibe が独立に確認し、DSH が
[証跡ディレクトリ](evidence/ts2-body-0x0C2A6012/README.md) に
PREVALIDATION.md を commit するまで装置接触禁止。予算の自動追加なし。
