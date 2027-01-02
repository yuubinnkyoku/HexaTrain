# loss1d-2 rev2 (85e9bc9) 独立 Phase B BLOCKED (記録)

2027-01-02 JST。独立検証者 (Astra) による rev2 (`85e9bc9`) の Phase B は **BLOCKED**。
owner away のため NO phone / ADB / gate / status / device、runner 実行なし。rev2 の登録・evidence は
保存し置換しない。

phase_b=BLOCKED

## 指摘

- runner L52 `REPORT_PARSER="$SCRIPT_DIR/loss1d2_parse_report.py"` が POSIX 形式の `SCRIPT_DIR`
  (`/d/...`) を使っている。`MSYS_NO_PATHCONV=1` のため Windows `python` は `D:\d\...` を開けず
  report の解析に失敗する。
- 独立検証: 純 Git Bash CLI で host の emulated report を処理させると Windows python が
  `D:\d\...` を開けず失敗。`pwd -W` の drive パスでは full PASS (196608/1024/12) を再現。
- 修正: verified drive `WT` (capture5 同様、POSIX fallback なし)、`REPORT_PARSER=$WT/scripts/...`、
  他の Python 引数も確認。
