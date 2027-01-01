# loss-1c capture-3 Phase B 静的レビュー結果 (BLOCKED)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-20270102` の capture-3 登録
(`984e5c9465a88b510d99912c84677cc6dabf7020` + `d39cab7d64ad43e3517bb6c9b2ee70a578972567`)。
独立 Phase B の静的レビューで **BLOCKED**。capture-3 の登録・runner・pinned helper・evidence は
保存し置換しない。device 実行・gate・ADB は行っていない。

phase_b=BLOCKED

## 独立 negative controls (再現済み)

- `classify_headless_status('Permission denied\nSTATUS_MISSING\nRUNAS_RC=0')` → `MISSING_STATUS`
  (誤り。stderr 行があっても missing 扱いになる)。
- `parse_root_listing('ROOT_MISSING\nLIST_RC=1\nRUNAS_RC=0', True)` → `('MISSING_ROOT', [])`
  (誤り。LIST_RC や余分行があっても missing 扱いになる)。

## その他の指摘 (capture-4 で修正)

1. missing frame は exact な 2 行 (`<SENTINEL>` + `RUNAS_RC=0`) のみ許し、body/他 marker/
   LIST_RC を拒否する。
2. status probe は `[ -f ]` else missing で、nonregular/symlink/inaccessible parent を absent
   扱いし、`cat` の rc を printf がマスクする。cwd と既存 parent の searchable/readable を
   要求し、symlink/nonregular を拒否し、missing parent は accessible parent 下で verified
   absent の場合のみ許容し、`cat` 失敗 (CAT_RC) を伝播する必要がある。
3. `no_backup` は初回起動前に実際に存在しない場合があるため、verified absent parent を PRE
   のみ許容する (PARENT_MISSING)。
4. probe の stderr を捨てない (`2>&1` で remote stdout に統合し、余分行は exact frame で拒否)。
5. private decision input への write 成功を検査する。
6. helper stdout を source 側で `sys.stdout.reconfigure(newline="\n")` により LF 化する
   (Windows の multiline CR が command substitution に残るため)。
7. 追加で発見: capture-3 helper の `diff` CLI が `len(argv) == 5` を要求しており
   (`helper diff pre post` は argv 長 4)、USAGE を返す潜在バグ (未実行のため顕在化せず)。
   capture-4 の versioned helper v2 で修正 (`len(argv) == 4`)。

## 予算 (carry over)

capture-1/2/3 は Phase B BLOCKED で未実行。未使用予算 (gate 1、session 1、identity check 1、
identity recheck 1、instrumentation 1、retry 0) を capture-4 に引き継ぐ。
