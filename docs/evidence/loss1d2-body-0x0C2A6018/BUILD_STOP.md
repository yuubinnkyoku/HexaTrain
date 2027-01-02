# loss1d-2 (mode 56) planned build outcome — STOP (no retry)

2027-01-02 JST。承認された 1 回限りの planned Mode56 cross build
(`pwsh -File scripts\build_hmx_loss1d2.ps1`、1 build / 0 retry) を実行した。

## 結果: 部分成功で STOP (host 未生成、再ビルドなし)

- skel: **built** `build/d8skel/loss1d2-body-r1.so` size 1979832 sha256
  `0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db`
  (`body=1 diag=0 window=none_registered_build`)。
  offline ELF 確認: 32-bit ELF, type 3 (shared), machine 164 (Hexagon), 27 sections,
  `.hexagon.attributes` あり、`hmx_d8_diag_attr` なし、`run_mode56_loss1d2` /
  `run_mode55_loss1d1` / `l1d2_chain` シンボルあり。
- host: **compile failed** — `probe_host.c` が legacy `hmx_loss1d1_host.h` を include し、
  それが `hmx_loss1d1_cases.h` を要求するが、host clang の include path は
  `-I build\loss1d2gen` のみで `-I build\loss1d1gen` がなかった
  (`fatal error: 'hmx_loss1d1_cases.h' file not found`)。
  `build/n1host/loss1d2/hexatrain_hmx_acc_residual_test` は未生成。

## 対応方針 (次回、review 後)

- 修正は 1 行: host clang の include に `-I build\loss1d1gen` を追加 (legacy loss1d1 ヘッダは
  `gen_loss1d2_fixture.py` が生成済み)。skel は既に正しくビルドされている。
- 予算 1 build / 0 retry のため本 run では再ビルドしない。runner は `EXPECT_SHA` /
  `EXPECT_HOST_SHA` が 0 placeholder のままで gate 前 fail closed。
- device/ADB/gate/status/runner 実行・Phase B PASS・Phase D は owner return まで行わない。
