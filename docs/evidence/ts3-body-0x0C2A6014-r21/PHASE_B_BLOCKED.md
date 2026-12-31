# ts-3 rev2.1 Phase B 独立検証 記録 (BLOCKED)

2026-12-31 JST。対象は `codex/hmx-ts3-rev2-20261231` の rev2.1 コミット `2eb2965`。
独立検証者による Phase B の結果は **BLOCKED**。PASS ではない。
`PREVALIDATION.md` の `phase_b=PASS` は記録しない。装置接触 0、登録 build の追加なし、
登録済み資産の変更なし。rev2 凍結ファイル・証跡・runner・バイナリ・履歴は保存したまま。

## ブロッカー (runner)

1. `missing_pass` でも gate を取得し (`gate with --min-mem` は端末に触れ得る)、
   `require_committed_pass` より前に claim を消費している。mock harness もこの誤受理を
   検出していない。
2. `GATE` が環境変数 override を受けるため、本番 runner が任意の gate 経路に差し替わり得る。
3. 所有権確認前の終了で、継承した `EP` により cleanup が adb を呼び得る。
4. 最初の resumed サンプルがバックグラウンド採樣のため body 開始との競合がある。
5. gate log が停止時・成功時の双方で運用者に確実に届くとは限らない。
6. 未検証: 取得後の revoke (claim 後に Phase B PASS が無い) を独立に検証する必要がある。

## rev2.2 修復方針 (runner のみ、未実施)

- 凍結履歴と同一 3 バイナリ (stamp 0x0C2A6014 / schema 0x0C2A5017) を保存し、新 runner を登録。
  build なし、予算追加なし。
- PREFLIGHT_ONLY の後、claim と gate の前に commit 済み Phase B PASS を必ず検証し、gate 内でも再検証する。
  `missing_pass` は gate 呼出 0・claim 0・adb 0 を mock で断言する。claim 後 revoke は別ケースで検証。
- 本番 `GATE` は literal `/d/npu-gate/gate.sh` とし env override を廃止。mock は隔離一時コピー内で
  この literal のみ置換する。
- 所有権確認前の終了で継承 `EP` による cleanup adb を禁止する。
- body 前に同期で検証済みの最初の resumed サンプルを取得し、その後 2 秒間隔と最終サンプルを取得。
- gate log を停止時・成功時の双方で運用者に届くようにする。生 endpoint は commit しない。