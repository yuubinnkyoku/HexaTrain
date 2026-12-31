# ts-3 rev2 | Vibe への引き継ぎ

2026-12-31 JST。対象は `codex/hmx-ts3-rev2-20261231` の Phase A コミット。
親 `158df154ffc7cad8b7ce7b040c53a232aaa8160c`、Mode 54、q=6、schema 0x0C2A5017、stamp 0x0C2A6014。
Phase B は未判定。装置接触 0、登録 build 1、gate/session/identity/body/retry すべて 0。
rev1 登録 (`0x0C2A6013`) とその資産・runner・バイナリ・履歴は保存し置換していない。

[事前登録](../../hmx-v81-ts3-rev2-device-prereg.md)・[証跡契約](../../hmx-v81-ts3-rev2-device-evidence-contract.md)・[Phase A 報告](PHASE_A_RESULT.md)

## Phase B 独立検証の依頼記録

独立検証者は指示書から独自にループを実装し、DSH の計算コードを使わずに照合してください。

1. 親、履歴、登録 stamp と runner の 3 SHA、rev1 登録・資産の不変性を確認する。
2. seed から 12 配列 (2 形状 × 6) を再構成し、`fixture-digests.csv` と比較する。
3. 予測の全 96 点、FP64 oracle、生成ヘッダーを独立計算と照合する。
4. host の B 判定が global all-normal または global all-FTZ の単一枝で、混在を拒否すること、
   契約不成立ラベルが `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED` であることを確認する。
5. runner の serial pin (2 プロパティ、SHA-256、生 serial なし)、gate/active-run fail-closed、
   top-resumed 内容と 2 秒連続性、早期終了証跡を確認する。
6. `cpu-gate.txt` の lr 反転、F1、store 削除、pristine 混入、転置欠落変異の検出、
   `disasm-audit.txt`、`runner-preflight.txt`、文書の整合を確認する。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。`skel.sha256`、`host.sha256`、`stub.sha256` は
オフライン実体への参照。バイナリ自体は commit しない。新しいビルドでこの登録を置換しないこと。