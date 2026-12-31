# ts-3 rev2 Phase B 独立検証 記録 (BLOCKED)

2026-12-31 JST。対象は `codex/hmx-ts3-rev2-20261231` の Phase A コミット `a001291`。
独立検証者による Phase B の結果は **BLOCKED**。PASS ではない。
`PREVALIDATION.md` の `phase_b=PASS` は記録しない。装置接触 0、登録 build の追加なし、
登録済み資産の変更なし。rev1 登録・資産・runner・バイナリ・履歴は保存したまま。

## ブロッカー (runner)

1. outer が `run_utc.txt` を作成した後、inner の `require_phase_b` が同じ
   `run_utc.txt` の不在を無条件に要求するため、通常の実行経路が必ず停止する。
   outer の既存セッション除外と、inner の commit 済み Phase B PASS + 新規 claim/token 検証を
   分離する必要がある。
2. `exec gate` を使うため、gate 取得失敗時に outer の後始末 (停止証跡) が失われる。
3. gate 失敗時の status 記録と、inner 成功時の status を上書きしない扱いが必要。
4. cleanup を含め gate 外の adb 呼び出しを禁止する必要がある。
5. body 前に pin した serial の再確認が必要。
6. 欠落/null の resumed 内容を拒否し、monitor が body の開始と終了を覆うことを検証する必要がある。

## rev2.1 修復方針 (runner のみ、未実施)

- rev2 の凍結ファイル・runner・同一 3 バイナリ (stamp 0x0C2A6014 / schema 0x0C2A5017) を保存し、
  新 runner `scripts/run_ts3_rev2_1_body.sh` を別登録する。build なし、予算追加なし。
- outer は「既存セッション除外 (prior-run exclusion)」のみを行い、claim/token を発行。
  inner は commit 済み Phase B PASS + 新規 claim/token の完全一致 + 単回利用 session を検証。
- gate は子プロセスとして起動し、取得失敗時も outer が停止証跡を残す。
  gate 失敗 status は別ファイルに記録し、inner 成功 status を上書きしない。
- gate 外の adb は行わない (cleanup の device 参照も gate 内で実施)。
- body 前に serial pin を再確認し、resumed 内容の欠落/null を拒否、
  monitor が body 開始から終了までを覆うことを確認する。
- 実機・実 gate・実 evidence を使わない隔離一時 mock harness (fake gate/git/adb) で
  全制御経路を実演し、prior session / missing PASS / gate fail / inner success /
  double entry / wrong owner / missing monitor の負の対照を含める。