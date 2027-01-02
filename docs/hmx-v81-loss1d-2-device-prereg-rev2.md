# loss1d-2 rev2 事前登録 (FROZEN, host-only packaging): HMX B3/R2 NS5 replay (12 frozen inputs, mode 56)

2027-01-02 JST。**rev2 = host-only packaging registration。r1 の retry ではない**。
branch `codex/hmx-loss1d-2-20270102` (親 `3a2cc2a`)。r1 の prereg
([hmx-v81-loss1d-2-device-prereg.md](hmx-v81-loss1d-2-device-prereg.md))、r1 runner
(`scripts/run_loss1d2_body.sh`)、r1 evidence (`docs/evidence/loss1d2-body-0x0C2A6018/`、
BUILD_STOP 含む) は保存し置換しない。

## rev2 の内容

- **DSP skel は再ビルドしない**: r1 で成功した pinned Mode56 skel
  `build/d8skel/loss1d2-body-r1.so` sha256
  `0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db` をそのまま再利用する
  (rev2 host-only build recipe は skel の存在と sha256 を検証する)。
- **host のみ再パッケージ**: `scripts/build_hmx_loss1d2_host_only.ps1` で NDK clang により
  `probe_host.c` をビルドする。r1 host compile 失敗の原因 (host clang include に
  `-I build\loss1d1gen` がなかった) を修正済み。
- **stamp / protocol / fixtures 不変**: stamp `0x0C2A6018`、schema `0x0C2A501B`、mode 56、q=6、
  trials 1、12 cases、NS 5 steps、入力 aggregate `40c1a1df…f930b`、frozen scaled-normal 予測 12 値、
  FTZ diagnostic 12 値、contract counts (square/wide)、total sync 29362、init sync 2、coverage 128、
  completed iters 5、completed cases 12、frozen active SHA `f2981a03…f920` は r1 prereg と同一。
- **fresh rev2 パス**: evidence `docs/evidence/loss1d2-rev2-body-0x0C2A6018/`、project
  `hexatrain-loss1d2rev2`、private `build/loss1d2-rev2-private`、device dir
  `/data/local/tmp/loss1d2rev2`、host `build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test`、
  runner `scripts/run_loss1d2_rev2_body.sh`、Phase B record
  `docs/evidence/loss1d2-rev2-body-0x0C2A6018/PHASE_B.md`。
- **pins**: skel pin は r1 skel sha を runner に記入済み。host/stub/parser/report parser pin は
  成功した rev2 host build の後にのみ記入する (失敗時は zero placeholder のまま gate 前 fail closed)。
- **予算**: 1 host build / 0 retry (DSP/Android の他 target build なし)。1 gate / 1 session /
  1 identity / 1 body RPC / 0 retry の one-run protocol は r1 と同一。
- **offline checks**: 修正した `scripts/audit_loss1d2_includes.py` は skel/host の実引数から
  別々の include list を解決し、host の legacy flag を消す negative が fail することを検証。
  embedded reference (`hmx_loss1d2_ref_embed.h`) 必須・fallback なし、modes 55/56 と loop の
  symbol/macro 衝突なし、host link inputs (`-lhexatrain_hmx_acc_residual` / `-lcdsprpc` /
  stub) と flags (`-fPIE -pie`, `-DHMX_PROBE_BUILD_ID=$Stamp`) を確認。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、scheduling、Phase B PASS、Phase D は owner の明示 return まで
行わない。
