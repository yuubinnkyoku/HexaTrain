# ts-2 Phase A | Vibe への引き継ぎ

2026-12-29 JST。対象は `codex/hmx-ts2-20261229` の Phase A コミット。
親 `dd880b5`、Mode 53、q=6、schema 0x0C2A5015、stamp 0x0C2A6012。
**B3_R2_REALSHAPE_TRAINSTEP_UNPROVEN**。実機データはまだない。

[事前登録](../../hmx-v81-ts2-device-prereg.md)・[証跡契約](../../hmx-v81-ts2-device-evidence-contract.md)・[Phase A 報告](PHASE_A_RESULT.md)

## Phase B 独立検証の依頼

Vibe は指示書から独自にループを実装し、DSH の計算コードを使わずに照合してください。

1. 親、履歴、登録 stamp と runner の 3 SHA、旧ラベル・資産の不変性を確認する。
2. seed から 6 配列を再構成し、`fixture-digests.csv` と比較する。
   ヘッダーは Git blob (LF) の SHA-256。配列は各 8192 bytes。
3. `vibe.json` は指示書の転記。P/B/FTZ/FP32 の全 24 点と最終 oracle 各 8 点、
   `pred-table.csv`、`low-census.csv`、生成ヘッダーを独立計算と照合する。
4. handler の全対角 wlo、NCA 転置、G=XᵀX、各保存点の clear と read、タイル境界、
   step/arm の持越し、scatter 順、guards、FNV、カウンタを独立に検査する。
5. `cpu-gate.txt` の lr 反転、F1、store 削除、pristine 混入と正当な A5A5 の受理、
   `disasm-audit.txt`、`runner-preflight.txt`、文書の整合を確認する。

Phase B 結果の repo 記録は DSH 担当。記録まで gate/session/identity/body は禁止。
`skel.sha256`、`host.sha256`、`stub.sha256` はオフライン実体への参照。
バイナリ自体は commit しない。新しいビルドでこの登録を置換しないこと。
