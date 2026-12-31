# ts-3 rev4 Phase D 実機結果

**契約 PASS** (`ts3_contract=PASS first_bad=ok`)、公式 terminal は
**`B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`**。ただし monitor 検証失敗により
**STOP_STATUS=6**。数値は契約成立時の参考値 (独立検証は Phase E で行う)。

## 実行

- 対象: `codex/hmx-ts3-rev4-20261231`、Phase B PASS `3ca81c4` (親 `1b9e158`)。
  stamp `0x0C2A6016`、schema `0x0C2A5019`、mode 54、q=6、trials 1。
- 登録 runner `scripts/run_ts3_rev4_body.sh` を 1 回だけ実行。Git Bash から literal gate
  `/d/npu-gate/gate.sh with --project hexatrain-ts3rev4 --min-mem 1` 経由。
  別 ADB なし、別 gate なし、build なし、mock 環境変数なし。retry 0。
- 実行 UTC 2026-12-31 19:07:34–19:08:13 (body 19:07:57–19:08:08)。
- 回数: gate 1、session 1、identity 1 (PASS)、body 1 (rc=0)、retry 0。
- 使用バイナリ (device digest 一致):
  - skel `e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7` (1440280 B)
  - host `ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29` (9910216 B)
  - stub `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (8128 B)
  - parser `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- 実行前検査: Phase B PASS commit 確認 (claim/gate 前と gate 内)、claim token 一致、
  lock owner `hexatrain-ts3rev4`、online endpoint 1 (所有者 serial pin SHA-256 一致)、
  active run なし、mem OK、device digest triple 一致、strict identity `IDENTITY_OK=PASS`
  (`build_id_status=MATCH`、dsp_build_id=0x0c2a6016、close_status=0)、body 前 serial pin 再確認 OK。
- gate status (lock 保持中): `lock: HELD project=hexatrain-ts3rev4`、token 発行済み、
  `MemAvailable=5 GB`。実行後に解放済み。

## 契約 (body 6 54, rc=0)

- `ts3_rpc_status=0`、`ts3_capture=1`、`ts3_contract=PASS first_bad=ok`、
  `ts3_schema=0x0c2a5019`、`ts3_selector mode=54 q_echo=6 iters=24 shapes=2`。
- guards vtcm=0x3 l2=0x3 untouched=1、guard echo 0x5a5a5a5a、failure=0、first_bad_word=0、
  address_gate=0x1f、cleanup=0。
- coverage p_tiles=384 b_tiles=768、range_ok=1、finite_ok=1、pristine_plane=-1。
- build_id dsp=0x0c2a6016 dsp2=0x0c2a6016 host_expected=0x0c2a6016。
- restore fnv_pre=fnv_post=wgt=0x871b4a45 match=1、total_sync=244226、init_sync=2。
- counts_totals は期待値一致 (mma=105408 cvt=33408 store=33408 sync=244224 mx=11136 …)。
- metadata `COMPLETED_ITERS=24`、per-arm (shape0 P/B, shape1 P/B) = 24,24,24,24。
  rev4 の handler 完了 step 計数が実機で 24 を記録した。

## 数値 (参考、Phase E で独立検証)

- `ts3_band_summary all_p_band_ok=1 b_norm_all=1 b_ftz_all=0 hard_ok=1
  p_t24_shape0=0.0016629344208 p_t24_shape1=0.00177441005532`。
- 公式 terminal: `B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`。
- k=24: shape0 P=1.662934e-3 (ok=1)、B=3.483173e-5 (ok=1)、F=3.483173e-5 (ok=0);
  shape1 P=1.774410e-3 (ok=1)、B=3.679982e-5 (ok=1)、F=3.679982e-5 (ok=0)。
- slots CSV (6044522 B, SHA256 `dd172c5531547f2fec011acc9fcc2fa9318619bb777515724e32a60b3fa3d8eb`) と
  meta CSV (4166 B, SHA256 `a4c467c21efa148bd4416baa2e761e633b31f37ee0197ea74e6c755c9d784218`) は
  stdout の `ts3_slots=` / `ts3_meta=` フィールドと一致。

## 停止理由 (STOP_STATUS=6)

- top-resumed は 6 サンプル (19:07:55, 58, 00, 03, 05, 09)、全て `OK|0`、
  focus_takeover_count=0 だが、最後の間隔 05→09 が 4 秒 (> 3 秒) で monitor 検証が失敗。
- 生 dumpsys (private、`build/ts3-rev4-private/dumpsys-raw.txt`) には 19:08:07 の
  サンプルが 7 件目として記録されている (`ResumedActivity:` で有効、パーサ受理)。
  07 のサンプルは raw ヘッダを書いた後、`top-resumed.txt` への追記前に background ループが
  `kill` されたため TR に残らず、05→09 の 4 秒ギャップとして検証に掛かった (kill と
  sample_once の競合)。body 自体は 19:07:57–19:08:08 に完走し契約 PASS。
- 予算: gate/session/identity/body 各 1、retry 0 を消費。再実行なし。Phase E は独立検証者の指示を待つ。

## 証跡

- [session.txt](session.txt) (ローカルパス・PID・一覧を除去)、[gate-log.txt](gate-log.txt) (同上)、
  [gate_status.txt](gate_status.txt) (PID `<redacted>`)、[identity.txt](identity.txt)、
  [device_dir.txt](device_dir.txt)、[run_utc.txt](run_utc.txt)、[gate_exit_rc.txt](gate_exit_rc.txt)、
  [top-resumed.txt](top-resumed.txt)、[body-stdout.txt](body-stdout.txt)、
  [body-slots.csv](body-slots.csv)、[body-meta.csv](body-meta.csv)、
  [body_start_utc.txt](body_start_utc.txt)、[body_end_utc.txt](body_end_utc.txt)。
- 生の private 原本 (sanitize 前、claim token、raw dumpsys) はローカルの
  `build/ts3-phase-d-private-rev4/` と `build/ts3-rev4-private/` に保存し、commit しない。