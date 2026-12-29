# ts-2 Phase A オフライン報告

2026-12-29 JST。旧 ts-1 の実機再試行なし。装置接触 0、登録 build 1、
gate/session/identity/body/retry すべて 0。Phase B は未判定。

## 数値とスケジュール

seed 0x5EED2027C0DE7311、64×64、24 steps、1 fixture、P の後に B。
[CPU 記録](cpu-gate.txt) の独立検査 227 項目で 6 配列の SHA-256、
全 96 予測値の表示桁、FP64 oracle 全要素と指定 16 点の一致を確認。
別途、C の ts2_arm と ts2_chain をそのまま抽出し、HMX プリミティブを
CPU double 積和と RN16 保存に置き換えて実行した。
P、B hi、B lo 各 98304 語の不一致は各 0。hi+lo を分割し直すと丸めにより
異なる組になり得るため、比較には保存直後の 2 成分を使用した。
この検査は転置、タイル、持越し、格納順を対象とし、実機の ACC 精度は未判定。

|CPU 収束比|t8|t16|t24|
|---|---:|---:|---:|
|oracle B|0.33977309|0.38275053|0.27052376|
|model P|0.33977704|0.38275071|0.27051184|
|model B|0.33977305|0.38275055|0.27052375|

基準は生成時の W* と各 arm の配信 W₀。oracle B の buf 最大特異値は
0.02644832–0.09826139。最終 oracle P/B gap は B 基準 0.0005784551。
B normal と FTZ の予測比は最小 71.9239 倍。指示書の概数 72 倍と
閾値 9 倍を区別した。判定帯の変更なし。

## 負の対照

|変異|検出結果|
|---|---|
|lr 符号反転|P 4.09498407、B 4.09500609、t24 上限超過で両方 REJECT|
|F1 対角 wlo=ident|6 定義と実際の B3 呼び出し引数を個別に変異、全件 DETECTED|
|readout 1 tile 削除|P/H/L 各別に t8 の右下を省略、該当 arm の coverage 95 または 191 で FAIL|
|pristine 面を混入|P/H/L 各別に t8 の 4096 語を初期化状態へ戻し、coverage 正常のまま FNV 違反で FAIL|

正当な 0xA5A5 を含む通常出力は受理。host selftest 36 項目、
counter 55 項目、source semantics 41 項目が成功した。
[逆アセンブル監査](disasm-audit.txt) は登録 skel を直接読んで 12 項目成功。
handler 内 2 arm、arm 内 6 chain 呼出箇所、chain 内 1 clear 箇所、
dense/diagonal と P/B の読出分岐を確認した。動的回数は
[契約表](../../hmx-v81-ts2-device-evidence-contract.md) を参照。

## ビルドと検証方法

- 既存 IDL と一致する生成物と未変更 stub をローカルで再利用。
  Hexagon SDK 6.6.0.0 / Tools 19.0.07、V81、非 diagnostic。
  `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6012 -Out ts2-body-r1.so`。
- Android NDK 27.2.12479018 clang、aarch64-linux-android28、
  -O2 -fPIE -pie、同 stamp、既存 RPC stub、cdsprpc、m、dl、log。
  skel 1222392 bytes、host 5186472 bytes、stub 8128 bytes。各 SHA は同ディレクトリに保存。
- CPU は `pwsh -File scripts/run_hmx_ts2_cpu.ps1`、逆アセンブルは
  Hexagon Tools を PATH に置き `python scripts/audit_hmx_ts2_disasm.py`。
  [runner](runner-preflight.txt) は PREFLIGHT_ONLY で引数検査のみ実行。
- 開発中の Fast は初回に未生成ヘッダー、次に D8 の固定代入文字列検査で停止した。
  ヘッダー生成後、D8 は Mode 53 限定の分岐と割当引数の両方を検査するよう変更。
  旧モードの割当と ABI は維持。最終結果は [Fast PASS](verify-fast-summary.txt) と [Host PASS](verify-host-summary.txt)。

既存の一部の補助 Clang 検査では警告オプションと rtlib が単一引数にまとめられ、
ビルドが失敗した。該当スクリプトの規定に従い GCC の結果で判定した。
ts-2 の CPU テストは GCC、登録ビルドは Hexagon clang と Android NDK clang で成功。
