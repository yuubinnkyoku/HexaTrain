# loss-1c capture-2 Phase B 静的レビュー結果 (BLOCKED)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-20270102` の capture-2 登録コミット
`4e387bc1324392f8c2e8e3ade0bdd06cd3871c6e` (親 `75a23709d78f3aa65e01aca8cdf4dcb1f27a78c3`)。
独立 Phase B の静的レビューで **BLOCKED**。capture-2 の登録・runner・evidence は保存し
置換しない。device 実行・gate・ADB は行っていない。

phase_b=BLOCKED

## 指摘された blocker (capture-3 で修正)

1. `pwd -W` が `D:/...` を返すため、`PAIR%%:*` がパスを `D` に切り詰める
   (`${PAIR%%:*}` は最初の `:` で切る)。→ 明示的な `check_hash FILE WANT` 関数に変更。
2. 実際の audit report は CRLF (QNN 16 CR / HVX 13 CR)。raw hash 検証後に CRLF を正規化して
   から binding 行を照合する必要がある。→ helper の `audit` 判定 (CRLF 正規化) を使用。
3. `HeadlessTestState.kt` は 4096 バイトを space padding し改行を付けないため、
   `echo RUNAS_RC=$?` が JSON に連結される。→ run-as sh 内で明示改行と
   `STATUS_PRESENT`/`STATUS_MISSING` sentinel を出力し `RUNAS_RC` を別行にする。
4. パッケージ不在は厳密な成功 `pm list packages` 出力で確立し、エラーは拒否する。
   services は認識済みヘッダとエラー文字列なしを要求する。
5. 曖昧な "not found" マッチを避け、run-as sh 内の明示的な missing-file / missing-root
   sentinel を使う。parent のアクセス可能性と symlink (root 含む) を body 前に検証する。
6. PRE entries を body 前に検証する。
7. Android の `ls -l` は `total N` ヘッダを出しうるため処理する (helper で optional ヘッダ、
   regular file のみ、厳密・一意な名前)。
8. 追加の status/final code 行 (even -1/-3) を拒否する。
9. validator の stdout も CRLF 正規化してから terminal 行を grep する。
10. 共有 pure host Python helper に判定ロジックを集約し hash pin する (decision logic の
    重複を排除)。テストは同じ production 関数を直接検証する。

## 予算 (carry over)

capture-2 は Phase B BLOCKED のため未実行。未使用予算 (gate 1、session 1、identity check 1、
identity recheck 1、instrumentation 1、retry 0) を capture-3 に引き継ぐ。
