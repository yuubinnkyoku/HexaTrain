# ts-3 rev4 独立 Phase B 検証記録

2027-01-01 JST。対象は `codex/hmx-ts3-rev4-20261231` の rev4 コミット
`1b9e158d0177d7a7a1a35477a35677a39453486f` (親 `641d9405e9d9d7428507aadfbceff59d0b71a5a5`)。
独立検証者による Phase B の結果は **PASS**。
stamp `0x0C2A6016`、schema `0x0C2A5019`、mode 54、q=6、trials 1。装置接触 0、追加 build なし。

phase_b=PASS

## 独立検証で確認した項目

- lineage: `codex/hmx-ts3-rev4-20261231` HEAD `1b9e158`、親 `641d940`、origin 一致、
  worktree clean。rev1〜rev3.1 の登録・証跡・runner・バイナリ・履歴は不変
  (`.gitattributes` は rev4 用追記のみ)。
- stamp `0x0C2A6016` / schema `0x0C2A5019` / mode 54 / q=6 が contract・runner・文書で一致。
- fixture: rev4 `frozen.json` は rev3 とバイト一致 (SHA256
  `0ab17a31…7d8e8ba`、blob `13229d3d…`)。`hmx_ts3_cases.h`・`hmx_ts3_expected.h` は
  rev3.1 と同一 blob、`fixture-digests.csv` は完全一致。独立再計算の freeze 結果とも一致。
- handler: `ts3_arm` の完了 step は result store 完了 (coverage delta P 8 / B 16) 後のみ加算、
  per-arm 完了数は shape block offset 416/417、pad 418..487 は初期化 0、global
  `COMPLETED_ITERS` は 4 arm の最小値。早期失敗経路では 0 のまま。捏造なし。
- contract: `arm_completed_p/b`、`shape_pad`、`completed_min` を追加確認。
  host selftest を独立にコンパイル・実行し 57 項目 PASS。
- handler 生成 metadata の CPU 契約テストを独立に一時ツリーで実行: nominal
  `contract_all_ok=1 first_bad=ok completed=24 arms=24,24,24,24`、COMPLETED_ITERS 削除変異
  `first_bad=iters`、P arm 削除変異 `first_bad=arm_completed_p` を検出。
- 独立実行: CPU 388 PASS、tiled loop 1179648 bit-exact + 変異 2 種 DETECTED、counter 62 PASS、
  source semantics 49 PASS、ELF registered 38 PASS、ELF selftest 40 PASS、disasm 12 PASS、
  runner preflight PASS。
- 3 バイナリ + parser の SHA-256 は証跡と一致 (skel `e68f30c6…`、host `ccc794eb…`、
  stub `04539410…`、parser `9d180edf…`)。
- runner: `FIRST_START_NS` を初回同期サンプル開始時刻のアンカーにし、各サンプル開始時刻 +
  2 秒で次回をスケジュールする差分を確認。rev3.1 の全安全条件は弱められていない。
- mock harness を独立に WSL bash で再実行し 24/24 PASS を再現。`first_sample_slow` の
  top-resumed は 2 秒間隔 6 サンプル、`rev31_first_slow_gap` は 4 秒ギャップで
  STOP_STATUS=6 を確認。
  - 軽微な所見 (テストのみ): mock harness を Git Bash で実行すると `pwd -W` の Windows 形式
    PATH のため mock の `git` が実 git に解決され失敗する。Phase A の証跡は WSL bash 実行による
    もので再現可能。production runner には影響なし。
- 変更ファイルに raw serial・ローカル絶対パス・private 識別子なし。Fast/Host の証跡 (PASS) を確認。