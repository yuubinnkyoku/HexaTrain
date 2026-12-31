# ts-3 rev3.1 Phase D 停止の独立診断 (POSTMORTEM)

2027-01-01 JST。対象は `codex/hmx-ts3-rev3-20261231` の rev3.1 Phase D
(`fbcc5f8`)。装置接触・build・gate・retry なし。新登録なし。数値解釈なし。

## 確認した事実

1. **契約失敗 (first_bad=iters) の原因は host が要求する meta[39] を handler が書かないこと。**
   - host 契約 (`hmx_ts3_contract.h`) は `HMX_TS3_META_COMPLETED_ITERS` (index 39) が
     `HMX_TS3_STEPS` (24) と等しいことを要求する。
   - ts3 handler (`hmx_mode54_ts3.h`) は `HMX_TS3_META_COMPLETED_ITERS` を一度も
     書き込まない。`HMX_TS3_META_ITERS` (38) と `HMX_TS3_META_GATE_POINTS` (40) は
     書くが、完了カウンタは書かない。ts2 handler (`hmx_mode53_ts2.h`) は各 step 後に
     `metadata[HMX_TS2_META_COMPLETED_ITERS] = step + 1` を書いていた。
   - host selftest (`probe_ts3_host_selftest.c`) は `meta[HMX_TS3_META_COMPLETED_ITERS] =
     HMX_TS3_STEPS` を偽装して埋めるため、CPU selftest 51 項目は PASS していた。
   - 実機の metadata は `meta[38:41] = 24, 0, 24` (ITERS=24, COMPLETED_ITERS=0,
     GATE_POINTS=24)。契約は `first_bad=iters` で FAIL、label は
     `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。数値解釈は行わない。

2. **monitor 検証失敗 (STOP_STATUS=6) の原因は最初のサンプル後の 4 秒ギャップ。**
   - サンプルは 16:12:06, 10, 12, 14, 17 (5 件、全て `OK|0`、focus_takeover_count=0)。
     最初の間隔 06→10 が 4 秒で 3 秒上限を超えた。
   - 同期の最初のサンプル (body 前) の dumpsys が約 2 秒かかり、background ループは
     サンプル終了後に `last_start_ns` を初期化していたため、次の期限が終了+2 秒 =
     開始+4 秒になった。ループの最初のアンカーが同期サンプルの開始時刻ではなく
     ループ開始時刻だったことが原因。mock の slow_dumpsys (0.4 秒) では検出できなかった。

3. **CSV と stdout の一致、および行末正規化。**
   - `body-slots.csv` (6044522 bytes, SHA256 `dd172c5531547f2fec011acc9fcc2fa9318619bb777515724e32a60b3fa3d8eb`) と
     `body-meta.csv` (4161 bytes, SHA256 `ce25d4577e6913125fa3fa541de5af2dfa408d576bdf698994fd3166887e3b4f`) は
     stdout の `ts3_slots=` / `ts3_meta=` フィールドとバイト一致し、git blob とも一致する。
   - `body-stdout.txt` はローカル生原本 (private) が 6051210 bytes
     SHA256 `104596ede0769be4570f2f291ebf93c29eca92e39b6c882c5a74eacd390b9c1e` (38 行 CRLF)、
     git blob は 6051172 bytes
     SHA256 `aab7268336efc4b8a94c7c4f93dfc7220aebef52e81dec59024b5896a6b15630` (38 行 LF)。
     差分は CRLF→LF 正規化のみ (38 バイト減) で内容は同一。生原本は private に保存し、
     公開用は LF 正規化版。

## 提案 (次回登録向け、未実施)

1. **完了 step を実測して公開する**: handler が両形状・両 arm (P/B) の実際の store 完了後に
   per-arm completed steps を書き、metadata に記録する。契約は「実際に完了した store」に
   基づく最小値のみを公開する (fabricated 値の流用禁止)。
2. **負の変異テスト**: COMPLETED_ITERS を書かない handler 変異を契約 CPU テストで検出する。
3. **handler 生成 metadata の完全契約 CPU テスト**: selftest が手で埋めるのではなく、
   handler が生成した metadata をそのまま契約検査に通す CPU テストを追加する。
4. **monitor アンカーの修正**: 最初の同期サンプルの開始時刻をループのアンカーにし、
   最初のサンプルに 2 秒の遅延を模擬するテストを追加する。
5. 新しい登録・build は独立検証と指示の後に行う。本メモは診断記録のみで、既存の証跡・
   登録・バイナリ・履歴は変更しない。