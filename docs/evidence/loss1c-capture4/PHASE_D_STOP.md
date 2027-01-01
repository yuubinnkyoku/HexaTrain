# loss-1c capture-4 Phase D 停止記録 (gate 取得前、device 接触 0)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-20270102`、Phase B PASS 記録コミット
`c60f16e9e5df64233afd1b6b18d50005f77bd9f1` (親 `99f1254cf22191bdfa595bacf79ed42299395045`)。
承認済み Phase D を capture-4 runner (`scripts/run_loss1c_capture4.sh`) で **1 回だけ**実行したが、
**gate 取得前の hash preflight で停止**した (exit 92)。retry は行っていない。

## 結果

- 実行: `bash scripts/run_loss1c_capture4.sh > docs/evidence/loss1c-capture4/session.txt 2>&1`
- 終了: `RUNNER_EXIT=92` (`loss1c_runner_hash_preflight=FAIL qnn audit binding`)
- `loss1c_runner_preflight=PASS` (argument preflight は通過)
- gate 取得: **なし** (gate.log、gate-claimed、session-claimed、run_utc.txt なし)
- device/ADB 接触: **0** (adb 呼び出しなし、instrumentation なし、install なし)
- capture export: なし (`build/private-data/loss1c-device-c4` 不在)
- claims / prior run: なし

## 原因

Git Bash から起動した runner 内の `helper()` が Windows の `python` を呼び出すとき、Git Bash 形式の
パス (`/d/.../scripts/loss1c_capture_helpers_v2.py`) が MSYS のパス変換を受けずに
`D:\d\...\scripts\loss1c_capture_helpers_v2.py` として渡され、helper ファイルを開けなかった。
そのため audit binding の helper 呼び出しが失敗し、hash preflight (exit 92) で gate 前に停止した。
(Windows パス変換の設定 `MSYS_NO_PATHCONV=1` は runner 内で設定されているが、Windows `python`
への引数変換は起動側環境に依存する。)

## 予算

- gate 取得: 0 (未使用)
- session: 0 (未使用)
- identity check: 0 (未使用)
- instrumentation: 0 (未使用)
- retry: 0 (再実行しない)

## 証跡

- 生出力は ignored な `build/loss1c-capture4-private/raw-session.txt` に保存。
- committed の `session.txt` はローカル絶対パスを除去した sanitized 版。
- 数値解釈・accuracy claim は行っていない。Phase E は Astra に残す。
