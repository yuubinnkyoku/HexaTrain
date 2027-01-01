# loss-1c capture-4 独立 Phase B 検証記録 (PASS)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-20270102` の capture-4 登録コミット
`99f1254cf22191bdfa595bacf79ed42299395045` (親 `d39cab7d64ad43e3517bb6c9b2ee70a578972567`)。
独立検証者 (Astra) による Phase B の結果は **PASS**。装置接触 0、追加 build なし。

phase_b=PASS

## 独立検証で確認した項目 (静的レビューのみ)

- 独立な clean branch で remote とローカルが一致し、parent が `d39cab7` (capture-3) であること。
- 8 個の raw digest が一致: app APK `63f8b755…`、test APK `ba234c88…`、validator `e0ebc299…`、
  helper v2 `6070859a…`、monitor parser `9d180edf…`、QNN audit `58af05c2…`、HVX audit
  `240e413e…`、loss-1a manifest `d212bd25…`。
- runner の gate / lock pin / identity / active-run チェック / 単一 body / monitor /
  helper CLI をレビュー。
- 2 つの先行 negative control (`Permission denied\nSTATUS_MISSING\nRUNAS_RC=0`、
  `ROOT_MISSING\nLIST_RC=1\nRUNAS_RC=0`) が helper v2 で `ERROR` になること。
- 4096 バイト space-padded status JSON: RUNNING / STARTING が active、PASSED が terminal、
  未知 status が拒否されること。
- 60 個の exact expected filename と `ls -l` の `total N` ヘッダ付き 61 ファイル listing が
  受理されること。
- 本登録は **contract capture only** (数値の解釈・accuracy claim なし)。

承認時のみ Phase D を 1 回実行する。retry 0。
