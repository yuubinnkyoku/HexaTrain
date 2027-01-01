# loss-1c capture-1 Phase B 静的レビュー結果 (BLOCKED)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-20270102` の capture-1 登録コミット
`75a23709d78f3aa65e01aca8cdf4dcb1f27a78c3` (親 `a29d306588791cd0f8966f110c344744f1061399`)。
独立 Phase B の静的レビューで **BLOCKED**。capture-1 の登録・runner・evidence は保存し
置換しない。device 実行・gate・ADB は行っていない。

phase_b=BLOCKED

## 指摘された blocker (capture-2 で修正)

1. **finish の device 読み**: `finish` が `run-as ls -1 no_backup/loss1c` を
   `post_capture_listing.txt` へ書いており、wrong device や identity 失敗でも device へ
   アクセスし、既存 evidence を上書きしうる。→ capture-2 では `finish` の device 読みを
   全廃 (local evidence のみ)。
2. **identity**: 両 serial pin に加え emulator 拒否 (`ro.kernel.qemu`) が必要、かつ
   instrumentation 前に identity を再検証する必要がある。
3. **active state の unknown を install 前に停止**: パッケージ不在と status file の明示的
   不在 vs run-as/transport/不正 JSON/未知 status エラーを区別し、valid JSON を parse して
   active を拒否する必要がある。`pidof` は rc 1 を absent、それ以外の rc を error とする
   必要がある。services は readable かつ non-empty を要求し、top は pinned parser (alternate
   fields 含む) で検証する必要がある。
4. **app install 失敗後に test install しない** (sequential install)。
5. **PRE_LIST / POST_LIST がコマンド失敗で空に default しない**。pre のみ明示的な
   missing-root sentinel を使い、post は成功必須。diff は安全で一意な UUID 集合、pre ⊆ post
   (previous entries の保持)、新規はちょうど 1、symlink なしを要求する。
6. **instrumentation の完了検証**: CRLF 正規化、class/method/code 行の exact anchored 検証、
   先行する monitor 失敗を先に処理する。
7. **loss1a manifest hash を gate 前に pin** する。
8. **command args と native manifest schema の互換確認** (実際の host 生成 fixture で確認)。

## 予算 (carry over)

capture-1 は Phase B BLOCKED のため未実行。gate / session / identity check / instrumentation の
使用回数は 0 で、未使用予算を capture-2 に引き継ぐ (gate 1、session 1、identity check 1、
identity recheck 1、instrumentation 1、retry 0)。
