# ts-3 rev4 独立 Phase E 検証記録

2027-01-01 JST。対象は `codex/hmx-ts3-rev4-20261231` の rev4 Phase D コミット
`3955de33cb7f63a451d4ef05edd44983b512e190` (親 `3ca81c4d21b2fca0bf25b7b602b9a2d5aeb73716`)。
独立検証者による Phase E の結果: **数値・契約は PASS、STOP_STATUS=6 は runner 欠陥**。
stamp `0x0C2A6016`、schema `0x0C2A5019`、mode 54、q=6、trials 1。

**この rev4 セッションはクリーンな完了としては扱わない。** 登録証跡契約 (2 秒間隔
top-resumed 記録) の runner 欠陥により STOP_STATUS=6 で停止したため、fail-closed で
停止として記録する。rev4 の証跡・履歴はそのまま保存し置換しない。

## 独立検証で確認した項目 (1210 チェック、fail 0)

- fixture: 12 配列 digest は `frozen.json` / `fixture-digests.csv` と一致、144 予測は
  `hmx_ts3_expected.h` と `frozen.json` に一致 (独立再計算も一致)。
- metadata 1024 語: header・generic・累計/step カウンタ・coverage・per-arm 完了
  24,24,24,24・pad 418..487=0 を全確認。word 3 (elapsed)=9100634 は契約非拘束、
  restore FNV=0x871b4a45。
- slots 1179648 語: 範囲 [0,65535]、非有限 0、正当な 0xA5A5 は 58 個、pristine 面 0、
  slots CSV SHA256 は rev3.1 と同一 `dd172c55…`。stdout と CSV はバイト一致。
- relL2 は P/B 全 96 値が session と 12 桁一致 (最大相対差 4.39e-12)。144 帯判定行も一致。
  shape0 P_t24=1.6629344208e-3 / B_t24=3.48317284235e-5、
  shape1 P_t24=1.77441005532e-3 / B_t24=3.67998219546e-5。
  P 両形状全点帯内・t24<0.05、B normal 両形状全点帯内・FTZ 帯外、normal 単一枝。
  収束 t24: shape0 P=0.276018125 / B=0.276015519、shape1 P=0.270573779 / B=0.270567071
  (frozen 予測と整合)。
- 契約: `ts3_contract=PASS first_bad=ok`、公式 terminal
  `B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`。body rc=0、identity PASS。

## 重大な所見 (STOP_STATUS=6)

- committed `top-resumed.txt` は 6 サンプル (19:07:55, 58, 00, 03, 05, 09) で
  19:08:05→19:08:09 が 4 秒ギャップ (> 3 秒)。
- private raw (`build/ts3-rev4-private/dumpsys-raw.txt`) には 19:08:07 の 7 件目が
  存在 (`ResumedActivity:` 有効、同一ランチャー)。
- 原因: body 終了時に `kill $MON` が background の `sample_once` 実行中に走り、
  RAW 書込後 TR 追記前に殺される kill/sample 競合。
- body 自体は完走し契約 PASS だが、登録 runner の停止条件 STOP_STATUS=6 のため
  このセッションはクリーンな完了として確定しない。

## 軽微な所見

- mock harness を Git Bash で実行すると `pwd -W` の Windows 形式 PATH のため mock の
  `git` が実 git に解決され失敗する (WSL bash では 24/24 PASS)。
  rev4.1 の mock で POSIX パスに修正し、両環境で動作するようにする。

## 帰結

rev4.1 runner-only (build 0、追加実機セッション 1 回) で monitor 停止の修正を行い、
新規登録として Phase A を実施する。rev4 の証跡・`PHASE_D_RESULT.md` は変更しない。
