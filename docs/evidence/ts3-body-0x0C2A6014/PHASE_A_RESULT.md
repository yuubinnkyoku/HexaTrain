# ts-3 rev2 Phase A オフライン報告

2026-12-31 JST。親 `158df154ffc7cad8b7ce7b040c53a232aaa8160c`、`codex/hmx-ts3-rev2-20261231`。
Mode 54、q=6、schema `0x0C2A5017`、stamp `0x0C2A6014`、trials 1。装置接触 0、登録 build 1、
gate/session/identity/body/retry すべて 0。Phase B は未判定。rev1 (`0x0C2A6013`) の登録・資産・
runner・バイナリ・履歴は保存し置換していない。

## rev1 Phase B BLOCKED の修復

[rev1 PHASE_B_BLOCKED](ts3-body-0x0C2A6013/PHASE_B_BLOCKED.md) の全項目を修復した。

1. **B 判定**: host は global all-normal (`pred_rel_b`) または global all-FTZ (`pred_rel_f`) の
   単一枝のみ受理し、ステップ間・形状間の混在を `B3_R2_RECT_TRAINSTEP_OUT_OF_BAND` で拒否する。
   P は全 24 点帯内かつ t24 < 0.05。host selftest に all-normal 受理、all-FTZ 受理、
   ステップ間混在拒否、形状間混在拒否、単一ステップ帯外拒否、P ceiling 拒否を追加。
2. **契約不成立ラベル**: 契約不成立 (RPC/capture/close、範囲、有限性、pristine、metadata) は
   すべて事前登録の `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED` に統一。host と証跡契約を修正。
3. **runner**: `scripts/run_ts3_rev2_body.sh`。所有者端末 serial を `ro.serialno` と
   `ro.boot.serialno` の両方で SHA-256 pin (ASCII、改行なし、生 serial/endpoint は非掲載)。
   online endpoint は所有者 1 台のみ。gate は未取得・他プロジェクト保持・状態不明で fail-closed、
   active run 検出で fail-closed。top-resumed は 2 秒間隔で timestamp と `mResumedActivity`
   内容を記録し、内容欠落・連続性断絶 (>3 s) を停止。早期終了 (gate 失敗を含む) でも
   `run_utc.txt` / `stop_status` / `gate_status.txt` / `device_dir.txt` を書く。
4. **転置欠落変異**: `transpose_right` と `transpose_left` を 0 にする実変異を schedule check で
   実行し、両方とも mismatch として検出。source semantics 監査でも検出を確認。

## 数値とスケジュール

凍結 fixture、予測、演算、帯は rev1 と同一。seed 0x5EED2027C0DE7312、形状 0 = [64,128]、
形状 1 = [128,64]、各 24 steps、P の後に B。
[CPU 記録](cpu-gate.txt): CPU 388 項目、schedule 1179648 bit-exact、counter 62 項目、
source semantics 49 項目、host selftest 51 項目が成功。
[逆アセンブル監査](disasm-audit.txt) は登録 skel を直接読んで 12 項目成功。

|CPU 予測 relL2|P t24|B t24|F t24|reverse B t24|
|---|---:|---:|---:|---:|
|shape 0 [64,128]|1.622669e-3|3.509385e-5|1.665136e-3|4.108569|
|shape 1 [128,64]|1.824493e-3|3.721914e-5|1.791417e-3|4.127681|

## ビルドと検証方法

- Hexagon SDK 6.6.0.0 / Tools 19.0.07、V81、非 diagnostic。
  `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6014 -Out ts3-rev2-body-r1.so`。
- Android NDK 27.2.12479018 clang、aarch64-linux-android28、-O2 -fPIE -pie、同 stamp、
  既存 RPC stub、cdsprpc、m、dl、log。skel 1440280 bytes、host 9910152 bytes、stub 8128 bytes。
  各 SHA は同ディレクトリに保存。
- CPU は `pwsh -File scripts/run_hmx_ts3_cpu.ps1`、逆アセンブルは Hexagon Tools を PATH に置き
  `python scripts/audit_hmx_ts3_disasm.py rev2`。
  [runner](runner-preflight.txt) は PREFLIGHT_ONLY で引数検査のみ実行。
- 最終結果は [Fast PASS](verify-fast-summary.txt) と [Host PASS](verify-host-summary.txt)。