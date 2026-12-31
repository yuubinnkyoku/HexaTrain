# ts-3 rev4 | Vibe への引き継ぎ

2027-01-01 JST。対象は `codex/hmx-ts3-rev4-20261231` の Phase A コミット。
親 `641d9405e9d9d7428507aadfbceff59d0b71a5a5`、Mode 54、q=6、schema 0x0C2A5019、stamp 0x0C2A6016。
Phase B は未判定。装置接触 0、登録 build 1、gate/session/identity/body/retry すべて 0。
rev1〜rev3.1 の登録・証跡・claim・バイナリ・履歴は保存し置換していない。

[事前登録](../../hmx-v81-ts3-rev4-device-prereg.md)・[証跡契約](../../hmx-v81-ts3-rev4-device-evidence-contract.md)・[Phase A 報告](PHASE_A_RESULT.md)

## Phase B 独立検証の依頼記録

独立検証者は指示書から独自に確認し、DSH の計算コードを再利用せずに照合してください。

1. 親 `641d940`、履歴、登録 stamp/schema、runner の 3 バイナリ + parser digest、旧登録・
   資産の不変性を確認する。
2. fixture 12 配列、144 予測、算術・帯・閾値が rev3 と同一であることを確認する。
3. handler `hmx_mode54_ts3.h` の完了 step 計数 (coverage delta P 8 / B 16 の後のみ加算)、
   shape block offset 416/417 と pad 418..487、global COMPLETED_ITERS = 4 arm 最小値を確認する。
4. 契約 `hmx_ts3_contract.h` の追加検査 (arm_completed_p/b、shape_pad、completed_min) と
   selftest 57 項目を確認する。
5. `scripts/check_hmx_ts3_handler_contract.py` が実 handler を CPU で実行し、
   nominal PASS・COMPLETED_ITERS 削除変異 (first_bad=iters)・per-arm 削除変異
   (first_bad=arm_completed_p) を検出することを確認する。
6. `cpu-gate.txt`、`disasm-audit.txt`、`elf-audit.txt`、`elf-audit-selftest.txt`、
   `parser-tests.txt`、`mock-harness.txt` (first_sample_slow PASS と rev3.1 の
   STOP_STATUS=6 負の対照)、`runner-preflight.txt`、文書の整合を確認する。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。