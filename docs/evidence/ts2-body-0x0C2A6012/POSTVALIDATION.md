# ts-2 Phase E 独立検証 PASS

2026-12-30 JST。Vibe の独立検証を DSH が記録する。対象は Phase D
`bec7ba7bd04d1db33ce9fe94a800abe2090e7010`、Phase B `910ad3c`、
Phase A `3fce4b0`、親 `dd880b5`。詳細は Knowledge §126。

**公式 terminal は `B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND`。ts-2（段階⑤-1）はクローズ。**

Mode 53、q=6、schema 0x0C2A5015、stamp 0x0C2A6012。64×64、seed
0x5EED2027C0DE7311、P→B 各 24 ステップ、1 fixture、1 run。Phase D の
gate/session/明示 identity/body は各 1、retry 0。登録した 3 digest が一致し、
STOP_STATUS=0。Phase E の装置接触は 0。

|検証|Vibe の結果|
|---|---|
|証跡の三点照合|証跡 26 とソース 6 ファイルの blob SHA-1 が GitHub `bec7ba7` と一致。SHA-256 8 点、stdout から抽出した slots と metadata の CSV バイト一致を確認|
|凍結入力と oracle|独立再計算で fixture の digest、pair 分割のビット、oracle spot 16 点が一致|
|metadata|1024 語が契約どおり。静的語、累計と 24 ステップのカウンタ、予約語 0、coverage P/B=96/192 を確認|
|slots|294912 語、範囲 [0,44214]、非有限 0。正当な 0xA5A5 は P/H/L で 20/25/0、計 45|
|pristine|初期面との全語一致は 72 面中 0。1 面の最大一致は 3/4096 語。初期面 FNV は 0x9FCECDC5|
|relL2 と帯|P/B の全 48 値がセッションと 12 桁一致。P 24/24 が帯内、t24=1.8003118e−3 < 0.05。B t24=2.5361403e−5。normal 24/24 が帯内、FTZ 24/24 が帯外|
|収束 t8/16/24|生成時の W* を復元。P は 0.339766/0.382765/0.270513、B は 0.339773/0.382750/0.270524。DSH 報告と 6 桁一致|
|low census|L 面の 24 ステップ、ゼロ・subnormal の 48 値がセッションと一致|

登録した 64×64 タイリングの 24 ステップ閉ループで両 arm の W 軌道が
予測帯に収まった。Phase D では RPC と出力有限性を個別に確認した。
セッションの 2 秒間隔の top-resumed 記録は欠けている。
128×128 以上、実 LLM 損失への統合、実用速度は次工程の指示待ち。

[Phase D 報告](PHASE_D_RESULT.md)・[SHA-256 一覧](body-digests.csv)
