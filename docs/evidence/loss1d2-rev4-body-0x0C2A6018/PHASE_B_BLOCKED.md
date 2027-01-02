# loss1d-2 rev4 (d82b553) 独立 Phase B BLOCKED (記録)

2027-01-02 JST。独立検証者 (Astra) による rev4 (`d82b553`) の Phase B は **BLOCKED**。
owner away のため NO phone / ADB / gate / status / device、runner 実行なし。rev4 の登録・evidence は
保存し置換しない。

phase_b=BLOCKED

## 指摘 (identity 行の誤判定)

- 独立性確認: origin parent `d75fd2d`、6 hashes、prior PID/service negatives は双方 UNKNOWN。
- **identity 成功判定が実出力と不一致**: rev4 L522 の
  `grep -c "^build_id_status=MATCH$"` は `probe_host.c:384` の出力
  `build_id=0x%08x dsp_build_id=0x%08x build_id_status=%s` の**行全体**には一致しない
  (行頭が `build_id=`)。保存済み `docs/evidence/ts3-body-0x0C2A6016-r43/identity.txt:6` の実際の
  行は `build_id=0x0c2a6016 dsp_build_id=0x0c2a6016 build_id_status=MATCH`。
- 修正方針: 共有 pure strict identity 分類器 (`scripts/loss1d2_identity_helpers.py`) で、完全な
  build 行 (両方の expected stamp 値と status MATCH) の一意性、`dsp_identity=MATCH`、
  `IDENTITY_OK=PASS`、`identity_status=0`、rc 0 を検証。矛盾/重複/欠落を拒否、CRLF 正規化。
  archived identity fixture の stamp のみ置換した positive と wrong stamp/status/conflict
  negatives を offline CLI で検証。
