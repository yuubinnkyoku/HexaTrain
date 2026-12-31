# ts-3 rev4 Phase A 報告

2027-01-01 JST。親 `641d9405e9d9d7428507aadfbceff59d0b71a5a5`、`codex/hmx-ts3-rev4-20261231`。
Mode 54、q=6、schema `0x0C2A5019`、stamp `0x0C2A6016`、trials 1。装置接触 0、登録 build 1、
gate/session/identity/body/retry すべて 0。Phase B は未判定。
rev1〜rev3.1 の登録・証跡・claim・バイナリ・履歴は保存し置換していない。

## rev3.1 Phase D 停止の修復

[rev3.1 POSTMORTEM](../ts3-body-0x0C2A6015-r31/POSTMORTEM.md) の提案 1〜4 を実装した。

1. **handler の COMPLETED_ITERS 実測**: `ts3_arm` が各 step の result store 完了
   (coverage delta が P 8 / B 16 に一致) 後にのみ完了 step を数え、per-arm 完了数を
   shape block offset 416 (P) / 417 (B) に記録、global COMPLETED_ITERS は 4 arm の最小値。
   shape block 418..487 は pad 0。カウンタ・coverage・guard・restore・sync 期待値は不変。
2. **handler 生成 metadata の CPU 契約テスト**: `scripts/check_hmx_ts3_handler_contract.py`
   が実 handler ソースを CPU スタブ付きでコンパイルし `run_mode54_ts3` を実行、生成 metadata を
   `hmx_ts3_contract_check` で検査。nominal は `contract_all_ok=1 first_bad=ok
   completed=24 arms=24,24,24,24`。COMPLETED_ITERS 書込削除変異は `first_bad=iters`、
   per-arm 書込削除変異は `first_bad=arm_completed_p` で検出。
3. **負の変異テスト**: 上記 2 変異を DETECTED として記録。既存の F1・転置欠落・store 削除・
   pristine 混入の負の対照は維持 (source semantics 49、counter 62、schedule 変異 2 種)。
4. **monitor アンカー修正**: `scripts/run_ts3_rev4_body.sh` は最初の同期サンプル開始時刻
   (`FIRST_START_NS`) を 2 秒 cadence の基準にし、各サンプル開始 + 2 秒で次回をスケジュール。
   mock に `first_sample_slow` (初回 dumpsys 2 秒遅延) を追加し、rev4 は 6 サンプル・2 秒間隔で
   PASS、rev3.1 runner は 4 秒ギャップで STOP_STATUS=6 となる負の対照 (`rev31_first_slow_gap`)
   を記録。rev3.1 の全安全条件は不変 (引数検査・不変 digest・claim/gate 前と gate 内の
   commit 済み Phase B PASS・literal gate・EP/SER unset と OWNED・lock 所有権・serial pin と
   body 前再確認・digest triple + parser digest・strict identity・単回利用 session・停止証跡・
   生 dumpsys は private のみ・takeover 0・gap <= 3 秒)。

## ビルドと検証

- 再現レシピ `scripts/build_hmx_ts3_rev4.ps1` (skel: Hexagon SDK 6.6.0.0 / Tools 19.0.07、
  V81 非 diagnostic; host: Android NDK 27.2.12479018 clang、aarch64-linux-android28、
  -O2 -fPIE -pie、同 stamp、`-L build/n1host -lhexatrain_hmx_acc_residual`、cdsprpc、m、dl、log;
  stub は未変更 `build/n1host/libhexatrain_hmx_acc_residual.so`)。build 1 回のみ。
  - skel `build/d8skel/ts3-rev4-body-r1.so` 1440280 bytes SHA256 `e68f30c6…c4043ab8a7`
  - host `build/n1host/ts3rev4/hexatrain_hmx_acc_residual_test` 9910216 bytes SHA256 `ccc794eb…e3cddf29`
  - stub `04539410…5706b1` (rev3 と同一)
  - parser `scripts/ts3_top_resumed_parser.sh` `9d180edf…f34b3a9db` (rev3.1 と同一)
- CPU: `run_hmx_ts3_cpu.ps1` 全 PASS ([cpu-gate.txt](cpu-gate.txt)) — CPU 388、schedule
  1179648 bit-exact + 変異 2 種、counter 62、source semantics 49、handler contract (nominal +
  変異 2 種)、host selftest 57。
- [ELF 監査](elf-audit.txt) 38 項目 PASS (host DT_NEEDED bare basename 6 種、interpreter
  /system/bin/linker64、ts2 closure 一致、3 バイナリ digest 束縛)、
  [selftest](elf-audit-selftest.txt) 40 項目 PASS (ts2 known good 受理、bad ts3 host 2 件拒否)。
- [逆アセンブル監査](disasm-audit.txt) 12 項目 PASS (sha `e68f30c6…`)。
- [parser tests](parser-tests.txt) 49 合成テスト PASS。
- [mock harness](mock-harness.txt) 24 ケース PASS (first_sample_slow、rev31_first_slow_gap 含む)。
- [runner preflight](runner-preflight.txt) PASS (PREFLIGHT_ONLY、`6 54`)。
- 最終結果は [Fast PASS](verify-fast-summary.txt) と [Host PASS](verify-host-summary.txt)。