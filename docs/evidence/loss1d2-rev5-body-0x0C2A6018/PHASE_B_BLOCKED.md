# loss1d-2 rev5 (ca03e16) 独立 Phase B BLOCKED (記録)

2027-01-02 JST。独立検証者 (Astra) による rev5 (`ca03e16`) の Phase B は **BLOCKED**。
owner away のため NO phone / ADB / gate / status / device、runner 実行なし。rev5 の登録・evidence は
保存し置換しない。

phase_b=BLOCKED

## 指摘 (矛盾検出の不足)

- 独立性確認: 7 hashes、bash -n、archived positive と stamp mismatch は OK。
- **矛盾検出の不足**: archived positive の identity に `identity_status=-1` を追記したもの、
  または `build_id_status=MISMATCH` を別行で追記したものが rev5 分類器で PASS のまま。
  `probe_host.c` L373 の `identity_status=%d` は signed 出力 (負値がありうる)。
- 修正方針: identity 分類器を v2 に version 化 (`scripts/loss1d2_identity_helpers_v2.py`) し、
  実際の host mode-30 identity 出力の明示 allowlist (capability/open/pd status、identity_status/
  identity_meta、build_id 行、dsp_identity、close_status、print_verdicts、exit_code) を各 1 行
  ちょうど要求。q6 mode30 arch81 revision3 を検証、負の signed 値・standalone
  `build_id_status=` トークン・重複/矛盾/未知/欠落行を拒否。CRLF 正規化。
