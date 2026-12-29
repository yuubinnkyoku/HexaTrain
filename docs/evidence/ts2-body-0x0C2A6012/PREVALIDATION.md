# ts-2 Phase B 前置検証 PASS

phase_b=PASS

Vibe の独立検証結果を DSH が記録する。対象は Phase A 登録
`3fce4b0ef0a4d9aef2d26da17318f8f8fa96b857` とその親の ts-1 closure
`dd880b52461b37492f23e2ff50f77a4a52574176`。GitHub 証跡のみを使用し、装置接触はゼロ。

|検証項目|Vibe の結果|
|---|---|
|lineage と fixture|親子関係、§124 の 6 SHA-256、seed からの再生成が一致|
|予測|全 96 値中 52 値が bit 一致、最大差 4.4e−16。BLAS 還元順の差で、判定帯は維持|
|handler|22 保存点、4 出力タイル×2 k スライス、対角 6 定数の wlo=zero、NCA 転置、タイルごとの ACC clear を確認|
|readout|4 語の初期化、結果の単語等値による拒否の廃止、volatile 完了数 96/192、72 面の pristine FNV 0x9FCECDC5 を確認|
|カウンタ|独立列挙の全 EXPECT が一致。P 280 MMA / 736 sync、B 928 MMA / 2208 sync。逆アセンブルでも sync の命令を確認|
|host 判定|契約違反で停止。全ステップの帯は [pred/3, 3·pred]、B の枝は全 24 点で固定、P t24 は 0.05 未満|
|検証資産|CPU 227、自己テスト 36、カウンタ監査 55、ソース語義監査 41、逆アセンブル監査 12 が PASS。負の対照と正当 A5A5 の受理を確認|
|runner|Phase B 記録の強制、hexatrain-ts2、登録 SHA-256 3 点、body 1 回・retry 0 を確認|

FIRST_BAD は 0 固定で、分類は FAILURE enum に従う。GitHub API の変更一覧は最初の
30 件で打ち切られたため、runner はファイルを直接取得して確認した。

Phase D の登録 run 1 回を許可。budgets は gate/session/identity/body 各 1、retry 0。
実行前の判定は `B3_R2_REALSHAPE_TRAINSTEP_UNPROVEN`。Phase D 受領後、Vibe が
§78/§120 の方法で Phase E を独立確認する。
