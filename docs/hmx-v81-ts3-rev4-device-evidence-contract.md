# Mode 54 rev4 証跡契約

[事前登録](hmx-v81-ts3-rev4-device-prereg.md) と
[共有ヘッダー](../host_tests/hmx_acc_residual_rpc/hmx_ts3_contract.h) を同時に凍結する。
schema 0x0C2A5019、stamp 0x0C2A6016、q=6、trials=1。

rev1〜rev3.1 の証跡契約・証跡・runner・バイナリは保存し置換しない。
rev4 は rev3.1 の全安全条件を継承し、次を差分として追加する。

## rev3.1 からの差分

1. **handler の COMPLETED_ITERS 実測**: `hmx_mode54_ts3.h` の `ts3_arm` が各 step の
   result store 完了 (coverage delta が P 8 / B 16 に一致) 後にのみ完了 step を数える。
   per-arm 完了数を shape block offset 416 (P) / 417 (B) に記録し、global
   `COMPLETED_ITERS` (index 39) は 4 arm の最小値 (全 4 arm が 24 完了時のみ 24)。
   shape block 418..487 は pad で 0 を要求。契約は per-arm == 24、COMPLETED_ITERS ==
   min(4 arm) == 24、pad == 0 を検査する。カウンタ・coverage・guard・restore・sync の
   期待値と意味は不変。
2. **handler 生成 metadata の CPU 契約テスト**: `scripts/check_hmx_ts3_handler_contract.py`
   が実 handler ソースを CPU スタブとともにコンパイルし `run_mode54_ts3` を実行、
   生成 metadata を `hmx_ts3_contract_check` で検査する (nominal PASS)。
   COMPLETED_ITERS 書込削除変異 (first_bad=iters) と per-arm 書込削除変異
   (first_bad=arm_completed_p) を検出する。
3. **monitor アンカー**: runner は最初の同期サンプル開始時刻を 2 秒 cadence の基準にする。
   mock に初回サンプル 2 秒遅延ケースを追加し、rev4 は 2 秒間隔で PASS、rev3.1 runner は
   4 秒ギャップで STOP_STATUS=6 となる負の対照を記録する。
4. 監視パーサ `scripts/ts3_top_resumed_parser.sh` は rev3.1 と同一 (SHA-256
   `9d180edf…`)。runner は `EXPECT_PARSER_SHA` で束縛。
5. 3 バイナリを再ビルド (skel `e68f30c6…`、host `ccc794eb…`、stub は未変更 `04539410…`)。
   host は `-L build/n1host -lhexatrain_hmx_acc_residual` でリンクし DT_NEEDED は
   bare basename。ELF 監査 (registered 38 項目、selftest 40 項目) と disasm 監査 12 項目を実施。

## 配置と書き込み検査

rev3 証跡契約 ([Mode 54 rev3 証跡契約](hmx-v81-ts3-rev3-device-evidence-contract.md)) の
VTCM/L2 guard、results 1179648 int32、144 面 FNV、metadata 1024 語、カウンタ EXPECT を
そのまま継承する。結果・metadata の配置と値は rev3 と同一 (rev4 追加は shape block の
416/417 と pad 418..487、global COMPLETED_ITERS)。

## 実行と独立検証

Phase B では独立検証者が lineage、fixture 12 配列、144 予測、算術・帯・閾値の不変性、
handler の完了 step 計数と metadata 配置、契約検査の追加条件、CPU 契約テストと変異検出、
runner のアンカー修正と mock 結果、ELF 監査、3 バイナリ digest を独立照合する。
DSH が結果を commit する。承認時だけ PREVALIDATION.md に独立行 `phase_b=PASS` を記録する。
runner は `hexatrain-ts3rev4`、`--min-mem 1`、identity 6 30 strict、body 6 54 を各 1 回。
session、identity、時刻、stdout、slots、meta、digest、2 秒間隔の top-resumed 記録を保存。
識別子やローカルパスは公開前に除外し、skel/stub バイナリは commit しない。
契約不成立はすべて `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。実行前停止は BLOCKED。
契約違反時に数値判定を行わず、retry 0。