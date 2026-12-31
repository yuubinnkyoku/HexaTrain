# ts-3 rev3 Phase A オフライン報告

2026-12-31 JST。親 `e9881b6fc66c93e00a36627af02f3275dca4b6ab`、`codex/hmx-ts3-rev3-20261231`。
Mode 54、q=6、schema `0x0C2A5018`、stamp `0x0C2A6015`、trials 1。装置接触 0、登録 build 1、
gate/session/identity/body/retry すべて 0。Phase B は未判定。rev1 / rev2 / rev2.1 / rev2.2 の
登録・証跡・claim・バイナリ・履歴は保存し置換していない。

## rev2.2 Phase D 停止の修復

[rev2.2 PHASE_D_RESULT](../ts3-body-0x0C2A6014-r22/PHASE_D_RESULT.md) の停止原因は
登録済み host の DT_NEEDED が相対 Windows パス `build\n1host\libhexatrain_hmx_acc_residual.so`
だったこと。rev3 は host を `-L <stub dir> -lhexatrain_hmx_acc_residual` で再リンクし、
DT_NEEDED を bare basename 集合にした。

- 再現レシピ: `scripts/build_hmx_ts3_rev3.ps1` (skel は `build_hmx_d8_skel.ps1`、
  host は `build_hmx_ts3_host.ps1`)。stub は未変更 `build/n1host/libhexatrain_hmx_acc_residual.so`。
- ELF 監査: `scripts/audit_hmx_ts3_host_elf.py` が NDK `llvm-readelf` で
  登録 host / stub / skel を監査。ビルド前 selftest で ts2 known good を受理 (36 項目) し、
  rev1 / rev2 の bad host 2 件を拒否 (各 3 項目 fail) することを確認した。
  ビルド後 registered 監査 38 項目 PASS。
- 併せて rev2.2 Phase D 証跡の `gate.log` を `gate-log.txt` に改名した
  (tracked-binary-audit が `.log` を禁止するため。内容は同一)。

## 数値とスケジュール

凍結 fixture、予測、演算、帯は rev1/rev2 と同一。seed 0x5EED2027C0DE7312、形状 0 = [64,128]、
形状 1 = [128,64]、各 24 steps、P の後に B。
[CPU 記録](cpu-gate.txt): CPU 388 項目、schedule 1179648 bit-exact、転置欠落変異検出、
counter 62 項目、source semantics 49 項目、host selftest 51 項目が成功。
[逆アセンブル監査](disasm-audit.txt) 12 項目成功。
[ELF 監査](elf-audit.txt) 38 項目成功、[selftest](elf-audit-selftest.txt) 40 項目成功。

|CPU 予測 relL2|P t24|B t24|F t24|reverse B t24|
|---|---:|---:|---:|---:|
|shape 0 [64,128]|1.622669e-3|3.509385e-5|1.665136e-3|4.108569|
|shape 1 [128,64]|1.824493e-3|3.721914e-5|1.791417e-3|4.127681|

## ビルドと検証方法

- `scripts/build_hmx_ts3_rev3.ps1` (Hexagon SDK 6.6.0.0 / Tools 19.0.07、V81、非 diagnostic;
  Android NDK 27.2.12479018 clang、aarch64-linux-android28、-O2 -fPIE -pie、同 stamp、
  `-L build/n1host -lhexatrain_hmx_acc_residual`、cdsprpc、m、dl、log)。
  skel `d2f43ea6…` 1440280 bytes、host `fb8d31ff…` 9910008 bytes、stub `04539410…` 8128 bytes。
- CPU は `pwsh -File scripts/run_hmx_ts3_cpu.ps1`、逆アセンブルは Hexagon Tools を PATH に置き
  `python scripts/audit_hmx_ts3_disasm.py rev3`、ELF 監査は
  `python scripts/audit_hmx_ts3_host_elf.py registered|selftest`。
  [runner](runner-preflight.txt) は PREFLIGHT_ONLY、[mock harness](mock-harness.txt) は 13/13 PASS。
- 最終結果は [Fast PASS](verify-fast-summary.txt) と [Host PASS](verify-host-summary.txt)。