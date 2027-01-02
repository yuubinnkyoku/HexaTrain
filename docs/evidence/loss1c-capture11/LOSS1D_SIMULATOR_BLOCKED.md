# loss-1d simulator b3b8ceb Phase B BLOCKED (記録)

2027-01-02 JST。独立レビューにより `b3b8ceb` (loss-1d host B3/R2 NS5 replay simulator) が
**BLOCKED**。指摘:

- L199-200/206-207 が high の丸め残差と low の和を失っていた。
- hmx_mode54_ts3.h L74-116, L200-205 は 1 iteration に 4 chains (G, G2, poly は 2 terms を
  SAME ACC、next も 2 terms を SAME ACC)。
- raw `B3(A,B)=Ah@Bh+Ah@Bl+Al@Bh`、`sc(A,d)=Ah*dh+Ah*dl+Al*dh`、1 chain につき 1 回 split
  (poly = split(sc(G,b)+sc(G2,c))、next = split(sc(X,a)+B3(poly,X)))。
- 物理 32×32 K slice を各 term ごとに数え (zero diagonal tile 含む)、出力 tile ごとに
  1 read_pair。modeled と actual counters を区別。
- 対角係数 low は matching tile のみ、identity low は zero。FTZ は宣言境界すべてで適用。
- 全 variant は同じ nominal FP64 reference (元の入力) と比較。

修正コミットで対応済み (docs/loss1d-ns5-simulator.md、scripts/loss1d_ns5_simulator.py、
scripts/test_loss1d_ns5_simulator.py)。device/build/prereg なし。
