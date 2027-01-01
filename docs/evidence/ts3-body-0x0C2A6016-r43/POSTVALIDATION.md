# ts-3 rev4.3 Phase E 独立検証 PASS

2027-01-02 JST。独立検証者 (Astra) の独立検証を DSH が記録する。対象は Phase D
`8705c2a90e0d14ea8bf1292b476266bdf416b0e1`、Phase B `98cf40d`、Phase A `72c4152`、
親 `08a25dd`。

**公式 terminal は `B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`。ts-3 rev4.3 (Mode 54) は
この 1 seed の synthetic 結果で PASS。** 1 seed のみであり、実モデル学習の再現ではない。

Mode 54、q=6、schema 0x0C2A5019、stamp 0x0C2A6016。64×128 と 128×64 の矩形 ffn_w1 / ffn_w2、
P→B 各 24 ステップ、1 fixture、1 run。Phase D の gate/session/明示 identity/body は各 1、
retry 0。登録した 3 digest が一致し、STOP_STATUS=0、gate_exit_rc=0。Phase E の装置接触は 0。
2027-01-01 04:17–04:22 JST の gate 外 adb インシデントの 5 回の identity+body は登録証跡から
除外され、本検証の対象外。

## 独立検証で確認した内容

- remote の lineage (Phase D `8705c2a`、Phase B `98cf40d`、Phase A `72c4152`、親 `08a25dd`)。
- audit.log の `ACQUIRE 2027-01-02 01:50:31 JST` / `RELEASE 01:51:16 JST`、LOST なし。
- lock pin (`$PPID` + 固定 ownerid + project) が finish まで維持され、rc/stop 0。
- top-resumed 7 サンプルが全て有効、単一 foreground package、最大ギャップ 3 秒、body の
  開始/終了を被覆。
- identity と digest の一致。
- RPC 成功 (`ts3_rpc_status=0`)。
- metadata 1024 語すべて (time 正)、slots 1179648 語が有限・範囲内、pristine 面なし。
- 0xA5A5 は P/H/L で 13/13/0、および 14/18/0 (正当な sentinel 結果)。
- CSV は git と stdout に完全一致。stdout の private/local SHA-256 は
  `9af3e2b54ba9274fd3301668ea08bf6b16c4b4aa26a3e5034ae3bc2a9329afac`、git の SHA-256 は
  `b728cc608d99ecbb00f2baddb12b5bdaef148253c3b916bbe178231368eae8d4` (CRLF 正規化のみの差)。
- 独立 frozen FP64 oracle で 96 relL2 がセッションと rtol 5e-12 で一致、全て帯内、
  B は global normal 単一枝。
- t24: 64×128 P `0.0016629344208007734` / B `0.00003483172842349976`、収束 P
  `0.2760170959552594` / B `0.2760155185003463`; 128×64 P `0.001774410055323896` / B
  `0.000036799821954579545`、収束 P `0.2705726954950586` / B `0.27056707146540177`。
- 公式 terminal `B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND` (synthetic one seed only)。

[Phase D 報告](PHASE_D_RESULT.md)・[Phase B 記録](PREVALIDATION.md)
