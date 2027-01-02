# loss1d-1 (mode 55) Phase A 登録 (offline のみ、device なし)

2027-01-02 JST。branch `codex/hmx-loss1d-1-20270102` (親 `d1c32ce`)。binding prereg:
[hmx-v81-loss1d-1-device-prereg.md](../../hmx-v81-loss1d-1-device-prereg.md)。
single gated HMX B3/R2 NS5 replay of 12 frozen inputs、live training なし。

## 凍結値

- input aggregate `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`。
- scaled normal predictions (Astra 独立、%.17g): `7.8804970486241486e-06, 7.7086417630786667e-06,
  1.5842013548067648e-05, 1.3712187967370093e-05, 6.2809716271773282e-06, 7.2390146652336894e-06,
  6.2049883552543548e-06, 6.2751256217514545e-06, 1.2083312808915161e-05, 1.0705580909886559e-05,
  6.026846090646296e-06, 6.1112065968555361e-06`。
- FTZ diagnostic only (決して受理しない)。
- PASS `LOSS1D_NS5_WITHIN_PREREG_BAND` は 12 ケースすべての wide 再構成 high+low の relL2 が
  `[pred/3, 3*pred]` inclusive 内。それ以外は `LOSS1D_NS5_OUT_OF_SET`。contract 不成立は
  `LOSS1D_NS5_CONTRACT_FAILED` (数値解釈禁止)。

## 実装 (Phase A)

- `host_tests/hmx_acc_residual_rpc/hmx_loss1d1_contract.h` (mode55 contract、guards、EXPECT counters)。
- `host_tests/hmx_acc_residual_rpc/hmx_mode55_loss1d1.h` (handler: 4-chain B3/R2 NS5 + scaled
  converter R(t))。
- `host_tests/hmx_acc_residual_rpc/hmx_loss1d1_host.h` (contract check + verdict)。
- `host_tests/hmx_acc_residual_rpc/probe_loss1d1_host_selftest.c` (host selftest、26 checks)。
- `scripts/gen_loss1d1_fixture.py` (fixture header + FP64 reference 生成、private 出力は ignored)。
- `scripts/run_loss1d1_body.sh` (runner: ts-3 rev4.3 safety model + loss1d-1 stamp/mode55/pins)。
- `scripts/build_hmx_loss1d1.ps1` + `scripts/build_hmx_loss1d1_skel.ps1` (1 build recipe)。
- `scripts/audit_loss1d1_contract.py`、`scripts/audit_loss1d1_runner.py` (offline audits)。
- `scripts/test_loss1d1_runner_timing.py` (pure timing/lock tests: monitor_decision 3000000us 境界、OK rc 0、takeover、regression、lock_read_field の NUL/empty/multiline/CR、gadb_precheck の sticky marker)。
- runner は ts-3 rev4.3 の安全モデルに capture-11 の sticky pins (`gadb_precheck`) と
  EPOCHREALTIME microsecond monitor (2s target / 3s max, subsecond timestamps) を移植済み。
- `probe_dsp.c` / `probe_host.c` に mode55 登録 (MODE_MAX 55、mode55 dispatch)。

## build (1 build、単一 recipe)

- skel: `build/d8skel/loss1d1-body-r1.so` sha256
  `9054f7dc7a7dcd2cfa64cba2d74f53f8ac25a5e9d0a497f6d28f17b2090a3385`
- host: `build/n1host/loss1d1/hexatrain_hmx_acc_residual_test` sha256
  `3c932a99a68aead369a9cc5b985c599e465dba7b104c662627f2dbc2ff551ad8`
- stub: unchanged `build/n1host/libhexatrain_hmx_acc_residual.so`
  `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`
- 生成 header `build/loss1d1gen/hmx_loss1d1_cases.h` と
  `build/loss1d1gen/hmx_loss1d1_expected.bin` は ignored のみ。

## 検証 (offline、runner 実行なし)

- `audit_loss1d1_contract.py`: `loss1d1_contract_audit=PASS fails=0`。
- `audit_loss1d1_runner.py`: `loss1d1_runner_audit=PASS fails=0`。
- `probe_loss1d1_host_selftest`: `loss1d1_host_selftest=PASS checks=26 fails=0`。

## gaps

- Phase B PASS は未実施 (`PHASE_B.md` なし)。runner は Phase B PASS が commit されるまで gate
  取得前に fail closed する。
- Phase D (device 実行) は未実施。device 実行・claim なし。
- 生成ヘッダ/バイナリは ignored のみ (commit しない)。
