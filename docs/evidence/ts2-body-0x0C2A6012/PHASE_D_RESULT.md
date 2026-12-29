# ts-2 Phase D 実機結果 → Phase E 引き継ぎ

**`B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND`**。登録の契約は PASS。
P は全 24 点で帯内かつ t24 が 0.05 未満。B は全 24 点で normal 帯内。
Vibe の Phase E 独立検証待ち。

## 実行

- Phase A `3fce4b0`、親 `dd880b5`。Phase B PASS と実行許可は
  `910ad3c` に記録した。
- 64×64、PCG64 seed `0x5EED2027C0DE7311`、q=6、Mode 53、schema
  `0x0C2A5015`、stamp `0x0C2A6012`。P→B 各 24 ステップ、1 fixture、1 反復。
- 登録 build 1、gate 取得 1、session 1、明示 identity (6 30 strict) 1、body (6 53) 1、retry 0。
  body 起動時の host 組み込み identity 照合も MATCH。ゲートは `hexatrain-ts2 --min-mem 1`。
- UTC 2026-12-29 11:01:55–11:02:26。登録済み skel/host/stub のローカルと装置上の SHA-256 は全て一致。
  両 build echo は 0x0C2A6012。runner rc=0、STOP_STATUS=0。ロック保持中のゲート状態は
  [gate_status.txt](gate_status.txt)。
- 固定 QAIRT の Build ID と必須ファイルを確認した。任意項目の inventory は advisory だった。
  実行経路は登録済みのスタンドアロン FastRPC/HMX probe。セッションには
  2 秒間隔の top-resumed 記録がない。

## 契約

RPC status=0、HMX 実行フラグ=1、trials=1、close status=0。
出力の範囲と有限性は個別に PASS。readout は 294912 int、metadata は 1024 int。
guards は VTCM/L2 ともに 3、untouched=1、echo は双方 0x5A5A5A5A、
address gate は 0x1F。restore の 3 FNV は 0x871B4A45、一致。
総 sync は初期化 2 を含め 70658。全ステップのカウンタは凍結 EXPECT と一致。

readout coverage P/B は 96/192。初期面 FNV は 0x9FCECDC5、72 面すべてで
pristine 残留なし。正当な 0xA5A5 が 45 スロットに現れ、契約は PASS。

## 数値

relL2 は各 arm の FP64 oracle に対する値。比は各 t の model 予測に対する
実測 relL2 の最小–最大。

|arm|t1 relL2|t24 relL2|t24 予測|全24点の比|帯|
|---|---:|---:|---:|---:|---|
|P|2.308048e−4|1.800312e−3|1.772237e−3|0.9690–1.0298|24/24 PASS|
|B|2.380858e−6|2.536140e−5|2.507083e−5|0.9749–1.0613|normal 24/24 PASS|

B の FTZ 予測は t24 で 1.803193e−3、FP32 参照予測は 6.545812e−7。
生成時の W* と各 arm の配信 W₀ で正規化した実測収束比
‖Wₜ−W*‖F/‖W₀−W*‖F は t8/16/24 で P が
0.339766/0.382765/0.270513、B が 0.339773/0.382750/0.270524。
登録した 64×64・24 ステップの条件で両 arm の W 軌道が予測帯に収まった。

## 証跡

[stdout](body-stdout.txt) の `ts2_slots=` と `ts2_meta=` を抽出し、
LF 終端の [slots CSV](body-slots.csv) と [metadata CSV](body-meta.csv) にそれぞれ
バイト一致することを確認した。[SHA-256 一覧](body-digests.csv) は公開用の LF ファイルに対するもの。
[セッション](session.txt) とゲート状態からローカルパス、プロセス識別子、ローカル一覧を除外した。
Phase E は §78/§120 の手順で三点照合、全ステップ relL2、枝、収束、coverage と pristine を独立確認する。
