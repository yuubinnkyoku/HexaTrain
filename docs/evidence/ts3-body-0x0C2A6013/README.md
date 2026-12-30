# ts-3 | Vibe への引き継ぎ

2026-12-30 JST。対象は `codex/hmx-ts3-20261230` の Phase A コミット。
親 `13fc0530784a88de7f04216fe89024ffe3489309`、Mode 54、q=6、schema 0x0C2A5016、stamp 0x0C2A6013。
Phase B は未判定。装置接触 0、登録 build 1、gate/session/identity/body/retry すべて 0。

[事前登録](../../hmx-v81-ts3-device-prereg.md)・[証跡契約](../../hmx-v81-ts3-device-evidence-contract.md)・[Phase A 報告](PHASE_A_RESULT.md)

## Phase B 独立検証の依頼記録

独立検証者は指示書から独自にループを実装し、DSH の計算コードを使わずに照合してください。

1. 親、履歴、登録 stamp と runner の 3 SHA、旧ラベル・資産の不変性を確認する。
2. seed から 12 配列 (2 形状 × 6) を再構成し、`fixture-digests.csv` と比較する。
   ヘッダーは Git blob (LF) の SHA-256。配列は形状ごとに 64×128 または 128×64 の half。
3. 予測の全 96 点、FP64 oracle、生成ヘッダーを独立計算と照合する。
4. handler の全対角 wlo、NCA 転置、tall/wide の Gram (XᵀX / XXᵀ)、NS 更新
   (tall: aX+X Bmat、wide: aX+Bmat X)、各保存点の clear と read、タイル境界、
   step/arm の持越し、scatter 順、guards、FNV、カウンタを独立に検査する。
5. `cpu-gate.txt` の lr 反転、F1、store 削除、pristine 混入と正当な A5A5 の受理、
   `disasm-audit.txt`、`runner-preflight.txt`、文書の整合を確認する。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。`skel.sha256`、`host.sha256`、`stub.sha256` は
オフライン実体への参照。バイナリ自体は commit しない。新しいビルドでこの登録を置換しないこと。