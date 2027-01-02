# loss1d-2 (mode 56) Phase A DRAFT (offline のみ、未登録、device/build なし)

2027-01-02 JST。branch `codex/hmx-loss1d-2-20270102` (親 `c92767a`)。loss1d-1 (`81feb3c`) は
Phase B BLOCKED ([../loss1d1-body-0x0C2A6017/PHASE_B_BLOCKED.md](../loss1d1-body-0x0C2A6017/PHASE_B_BLOCKED.md))。
draft prereg: [hmx-v81-loss1d-2-device-prereg.md](../../hmx-v81-loss1d-2-device-prereg.md)。

## loss1d-1 BLOCKED の修正 (draft)

- runner `scripts/run_loss1d2_body.sh`: `CHECK_FILE` と diff guard を自身に修正、body 出力
  ラベル `loss1d2_`、skel `loss1d2-body-r1.so`、terminal ラベル `LOSS1D_NS5_*`、branch
  `codex/hmx-loss1d-2-20270102`、sticky lock + EPOCHREALTIME microsecond monitor。
- host `hmx_loss1d2_host.h`: `hmx_loss1d2_load_ref` を必ず呼び、reference FNV-1a checksum
  を検証、raw `loss1d2_slots=` / `loss1d2_meta=` と verdict を出力。
- handler `hmx_mode56_loss1d2.h`: 出力 store の実 tile coverage (square 8 / wide 16、
  合計 128)、`ns[1]` wide `transpose_right=1`、per-plane pristine/padding。
- `probe_loss1d2_tile_emul.c`: 全 tile indexing を bounds check 付き host emulation
  (非対称データ) で検証。

## 検証 (offline、PC-only、DSP build/device なし)

- `loss1d2_contract_audit=PASS`、`loss1d2_runner_audit=PASS`、
  `loss1d2_runner_timing_tests=PASS`、`loss1d2_host_selftest=PASS checks=26`、
  `loss1d2_tile_emul=PASS checks=12`。
- 生成 header/binary (`build/loss1d2gen/`) は ignored。embedded 参照ヘッダは
  `hmx_loss1d2_ref_embed.h`。report は `loss1d2_contract=` / `loss1d2_label=` を出力し
  runner と統一。probe_dsp.c/probe_host.c に mode56 登録 (mode55 維持)。
- `probe_loss1d2_report_parse` (embedded ref + scaled simulator bytes + sentinel padding で実 PASS、変異 neg を含む)、`loss1d2_parse_report.py` + `test_loss1d2_parse_report.py`、`probe_loss1d2_chain_math`
- 共有 portable loop `hmx_loss1d2_loop.h` を DSP handler と host emulation が使用。
- `probe_loss1d2_handler_emul` + `test_loss1d2_handler_emul.py`: 実 handler の case loop を host で模擬 (production slice/読出しモデル/metadata writer) し report を production parser で検証 (PASS, WITHIN_PREREG_BAND)。
- `probe_loss1d2_handler_compile` + `test_loss1d2_handler_compile.py`: 実 `hmx_mode56_loss1d2.h` を narrow shim で コンパイル検証 + committed source 検証。
- `probe_loss1d2_meta_integration` + `test_loss1d2_meta_integration.py`: production metadata writer (`hmx_loss1d2_meta.h`) を case loop の観測 counts/iterations/restore で実行し全 1024 語を contract 期待と比較、実 report を parser で検証 (missing iteration / missing case / restore failure case 11 の negative を含む)。
  (共有 index の B3 chain math emulation) を含む。

## gaps

- 未登録 draft。DSP build なし (handler は host コンパイル不可)。device/ADB/gate/status
  なし。Phase B PASS なし (`PHASE_B.md` 不在)。device 実行は owner の return notice 後まで保留。
