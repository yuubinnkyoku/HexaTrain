# ts-3 rev3 独立 Phase B 検証記録

2026-12-31 JST。対象は `codex/hmx-ts3-rev3-20261231` の rev3 コミット
`4ea4dfc4ff6b23f7f28176ac001a3df7bc93417d` (親 `e9881b6`)。
独立検証者 (Astra) による Phase B の結果は **PASS**。
stamp `0x0C2A6015`、schema `0x0C2A5018`、q=6、trials 1。
装置接触 0、追加 build なし。Phase D は未実行。

phase_b=PASS

## 独立検証で確認した項目

- remote parent `e9881b6` を確認。frozen blob は rev1/rev2 と同一
  (SHA256 `0AB17A31FE618234EC0844BD6571CB245E83872C89623AA5BED294FBC7D8E8BA`)。
- 既存の独立検証の 12 fixture arrays exact、144 predictions 最大相対差 4.44e-16 を
  不変の handler / cases / expected / host verdict へそのまま引き継ぐことを確認。
  契約ヘッダーの差分は schema と stamp のみ。
- カウンタ: MMA P 584 / 456、B 1868 / 1484。coverage は形状別 P 192 / B 384。
- 変異記録と mock harness 記録をレビュー。runner 差分を rev2.2 (r22) と比較して確認。
- 3 バイナリのローカルハッシュを独立に一致確認。
- `llvm-readelf` で host が AArch64、interpreter `/system/bin/linker64`、
  DT_NEEDED が ts2 と同じ正しい 6 basename (`libhexatrain_hmx_acc_residual.so`、
  `libcdsprpc.so`、`libm.so`、`libdl.so`、`liblog.so`、`libc.so`)、
  RPATH/RUNPATH なしであることを独立に確認。