# loss1d-2 rev2 (host-only packaging) — host build result

2027-01-02 JST。承認された 1 回限りの PC-only NDK host cross build
(`pwsh -File scripts\build_hmx_loss1d2_host_only.ps1`、host-only、0 retry、DSP rebuild なし) の結果。

## 結果: 成功 (offline)

- pinned skel (r1、再ビルドなし): `build/d8skel/loss1d2-body-r1.so` sha256
  `0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db`
- host: **built** `build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test` sha256
  `251df05145cdc2ac1bb38b3b67c460d8e3abf056ab113d3747c56f25a83f76dc` (stamp 0x0C2A6018)
- stub (unchanged): `build/n1host/libhexatrain_hmx_acc_residual.so` sha256
  `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`
- parser `scripts/loss1d2_parse_report.py` sha256
  `eb64128d0fd308ab59f3bbb672746d7ce62754911b03049de2a8f7f34a2d1481` (unchanged)

offline ELF 確認 (host): ELF64 little-endian, AArch64, type DYN (PIE), size 4669168;
DT_NEEDED `libhexatrain_hmx_acc_residual.so` (bare basename), `libcdsprpc.so`, `libm.so`,
`libdl.so`, `liblog.so`, `libc.so`; embedded reference `hmx_loss1d2_ref_embed` と
`hmx_loss1d2_report` / `loss1d2_contract` 文字列あり; `main` は aarch64 disassembly で確認。

rev2 runner `scripts/run_loss1d2_rev2_body.sh` に digests (skel/host/stub/parser/report parser)
を pin 済み。`audit_loss1d2_rev2_runner.py=PASS`、`audit_loss1d2_includes.py=PASS` (skel/host
実引数から別々に解決、host legacy flag 削除 negative が fail)、`audit_loss1d2_contract.py=PASS`、
PC テスト群 PASS。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、scheduling、Phase B PASS、Phase D は owner の明示 return まで
行わない。r1 の prereg/runner/evidence/BUILD_STOP は保存 (不変)。
