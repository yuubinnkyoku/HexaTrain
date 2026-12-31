# Mode 54 rev3 証跡契約

[事前登録](hmx-v81-ts3-rev3-device-prereg.md) と
[共有ヘッダー](../host_tests/hmx_acc_residual_rpc/hmx_ts3_contract.h) を同時に凍結する。
schema 0x0C2A5018、stamp 0x0C2A6015、q=6、trials=1。

rev1 / rev2 / rev2.1 / rev2.2 の証跡契約・証跡・runner・バイナリは保存し置換しない。
rev3 は rev2.2 の全安全条件を継承し、次を差分として追加する。

## rev2.2 からの差分

1. **host リンク修正**: host を `-L <stub dir> -lhexatrain_hmx_acc_residual` でリンクし、
   DT_NEEDED を bare basename `libhexatrain_hmx_acc_residual.so` にする。
   再現レシピは `scripts/build_hmx_ts3_rev3.ps1` (skel は `build_hmx_d8_skel.ps1`、
   host は `build_hmx_ts3_host.ps1`)。
2. **fail-closed offline ELF 監査**: `scripts/audit_hmx_ts3_host_elf.py` が NDK
   `llvm-readelf` で登録 host / stub / skel を監査する。host は ELF64 AArch64 DYN、
   interpreter `/system/bin/linker64`、DT_NEEDED が期待 basename 集合と厳密一致
   (`libhexatrain_hmx_acc_residual.so`、`libcdsprpc.so`、`libm.so`、`libdl.so`、
   `liblog.so`、`libc.so`)、パス・バックスラッシュ・RPATH/RUNPATH を拒否、
   ts2 known good host と runtime closure (NEEDED 集合・interpreter) が一致、
   3 バイナリの SHA-256 を登録 digest に束縛。stub は AArch64 DYN で NEEDED が
   `libcdsprpc.so` / `libdl.so` / `libc.so`、skel は ELF32 Hexagon DYN flags 0x81。
   ビルド前に selftest で ts2 known good を受理し rev1/rev2 の bad host 2 件を拒否することを
   確認する。
3. stamp/schema を `0x0C2A6015` / `0x0C2A5018` に更新。fixture・予測・算術・閾値・
   rev2.2 runner の全安全条件 (claim/gate 前の commit 済み PASS と gate 内再検証、
   literal gate `/d/npu-gate/gate.sh` (env override なし)、EP/SER unset と OWNED、
   同期検証済み最初の resumed サンプル、2 秒間隔・最終サンプル、gate log の可視化、
   単回利用 session、serial pin 2 プロパティ、digest triple、引数検査) は同一。

## 配置と書き込み検査

rev2 証跡契約 ([Mode 54 rev2 証跡契約](hmx-v81-ts3-rev2-device-evidence-contract.md)) の
VTCM/L2 guard、results 1179648 int32、144 面 FNV、metadata 1024 語、カウンタ EXPECT を
そのまま継承する。結果・metadata の配置と値は rev2 と同一。

## 実行と独立検証

Phase B では独立検証者が lineage、12 digest、全予測と oracle、タイル順序と転置、
対角 wlo、ACC 境界、カウンタ、負の対照、ELF 監査、runner と文書を独立照合する。
DSH が結果を commit する。承認時だけ PREVALIDATION.md に独立行
`phase_b=PASS` を記録する。
runner は `hexatrain-ts3rev3`、`--min-mem 1`、identity 6 30 strict、
body 6 54 を各 1 回。session、identity、時刻、stdout、slots、meta、digest、
2 秒間隔の top-resumed 記録 (内容 + timestamp) を保存。
識別子やローカルパスは公開前に除外し、skel/stub バイナリは commit しない。

契約不成立はすべて `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。実行前停止は BLOCKED。
契約違反時に数値判定を行わず、retry 0。