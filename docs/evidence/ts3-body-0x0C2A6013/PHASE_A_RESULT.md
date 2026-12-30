# ts-3 Phase A オフライン報告

2026-12-30 JST。旧 ts-1 / ts-2 の実機再試行なし。装置接触 0、登録 build 1、gate/session/identity/body/retry すべて 0。
Phase B は未判定。

## 数値とスケジュール

seed 0x5EED2027C0DE7312、形状 0 = [64,128]、形状 1 = [128,64]、各 24 steps、P の後に B。
[CPU 記録](cpu-gate.txt) の独立検査で 12 配列 (2 形状 × 6) の SHA-256 と全 96 予測値、
FP64 oracle 全要素を確認。別途、C の ts3_arm と ts3_chain をそのまま抽出し、HMX プリミティブを
CPU double 積和と RN16 保存に置き換えて実行した。P、B hi、B lo 各 589824 語 (計 1179648 語) の
不一致は両形状で 0。coverage は形状別 P 192 / B 384。この検査は転置、タイル、持越し、格納順、
対角 wlo=zero を対象とし、実機の ACC 精度は未判定。

|CPU 予測 relL2|P t24|B t24|F t24|reverse B t24|
|---|---:|---:|---:|---:|
|shape 0 [64,128]|1.622669e-3|3.509385e-5|1.665136e-3|4.108569|
|shape 1 [128,64]|1.824493e-3|3.721914e-5|1.791417e-3|4.127681|

## 負の対照

|変異|検出結果|
|---|---|
|lr 符号反転|両形状で reverse B t24 > 4 (帯外)|
|F1 対角 wlo=ident|6 定義と実際の B3 呼び出し引数を個別に変異、全件 DETECTED|
|readout 1 tile 削除|P/H/L 各別に t8 の 1 tile を省略、partial plane と coverage で FAIL|
|pristine 面を混入|P/H/L 各別に t8 の 8192 語を初期化状態へ戻し、coverage 正常のまま FNV 違反で FAIL|
|正当な 0xA5A5 を含む通常出力|受理 (host selftest)|

host selftest 44 項目、counter 62 項目、source semantics 47 項目が成功した。
[逆アセンブル監査](disasm-audit.txt) は登録 skel を直接読んで 12 項目成功。
handler 内 2 arm 呼出、arm 内 6 chain 呼出箇所、chain 内 1 clear 箇所、
3 dense 経路と P/B の読出分岐を確認した。動的回数は
[契約表](../../hmx-v81-ts3-device-evidence-contract.md) を参照。

## ビルドと検証方法

- 既存 IDL と一致する生成物と未変更 stub をローカルで再利用。
  Hexagon SDK 6.6.0.0 / Tools 19.0.07、V81、非 diagnostic。
  `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6013 -Out ts3-body-r1.so`。
- Android NDK 27.2.12479018 clang、aarch64-linux-android28、-O2 -fPIE -pie、同 stamp、
  既存 RPC stub、cdsprpc、m、dl、log。skel 1440280 bytes、host 9909072 bytes、stub 8128 bytes。
  各 SHA は同ディレクトリに保存。
- CPU は `pwsh -File scripts/run_hmx_ts3_cpu.ps1`、逆アセンブルは Hexagon Tools を PATH に置き
  `python scripts/audit_hmx_ts3_disasm.py`。
  [runner](runner-preflight.txt) は PREFLIGHT_ONLY で引数検査のみ実行。
- Fast は初回 D8 の固定代入文字列検査 (abi_metadata2_vtcm) が ts-3 の 2 段 ternary で停止したため、
  該当検査を 2 行に更新して再実行し PASS。最終結果は [Fast PASS](verify-fast-summary.txt) と
  [Host PASS](verify-host-summary.txt)。