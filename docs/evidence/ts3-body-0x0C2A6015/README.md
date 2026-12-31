# ts-3 rev3 | Vibe への引き継ぎ

2026-12-31 JST。対象は `codex/hmx-ts3-rev3-20261231` の Phase A コミット。
親 `e9881b6fc66c93e00a36627af02f3275dca4b6ab`、Mode 54、q=6、schema 0x0C2A5018、stamp 0x0C2A6015。
Phase B は未判定。装置接触 0、登録 build 1、gate/session/identity/body/retry すべて 0。
rev1 / rev2 / rev2.1 / rev2.2 の登録・証跡・claim・バイナリ・履歴は保存し置換していない。

[事前登録](../../hmx-v81-ts3-rev3-device-prereg.md)・[証跡契約](../../hmx-v81-ts3-rev3-device-evidence-contract.md)・[Phase A 報告](PHASE_A_RESULT.md)

## Phase B 独立検証の依頼記録

独立検証者は指示書から独自にループを実装し、DSH の計算コードを使わずに照合してください。

1. 親、履歴、登録 stamp と runner の 3 SHA、旧登録・資産の不変性を確認する。
2. seed から 12 配列 (2 形状 × 6) を再構成し、`fixture-digests.csv` と比較する。
3. 予測の全 96 点、FP64 oracle、生成ヘッダーを独立計算と照合する。
4. `elf-audit.txt` と `elf-audit-selftest.txt` を確認する: host の DT_NEEDED が
   bare basename のみ、AArch64 Android interpreter、ts2 known good との closure 一致、
   bad ts3 host 2 件の拒否、digest 束縛。
5. `cpu-gate.txt` の lr 反転、F1、store 削除、pristine 混入、転置欠落変異の検出、
   `disasm-audit.txt`、`mock-harness.txt`、`runner-preflight.txt`、文書の整合を確認する。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。`skel.sha256`、`host.sha256`、`stub.sha256` は
オフライン実体への参照。バイナリ自体は commit しない。新しいビルドでこの登録を置換しないこと。