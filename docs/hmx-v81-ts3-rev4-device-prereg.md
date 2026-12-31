# ts-3 rev4 事前登録　矩形 ffn_w1 [64,128] / ffn_w2 [128,64] 閉ループの B3/R2 精度

2027-01-01 JST。親 `641d9405e9d9d7428507aadfbceff59d0b71a5a5`、`codex/hmx-ts3-rev4-20261231`。
Mode 54、q=6、schema `0x0C2A5019`、stamp `0x0C2A6016`、trials 1。実行前は
**B3_R2_RECT_TRAINSTEP_UNPROVEN**。rev1〜rev3.1 の登録・証跡・claim・バイナリ・履歴は保存し置換しない。
凍結原文は [frozen.json](evidence/ts3-body-0x0C2A6016/frozen.json)
(SHA256 `0AB17A31FE618234EC0844BD6571CB245E83872C89623AA5BED294FBC7D8E8BA`、rev1 と同一)。

rev3 / rev3.1 の Phase D は契約失敗 (first_bad=iters、COMPLETED_ITERS=0) と monitor ギャップで
停止した ([rev3.1 POSTMORTEM](evidence/ts3-body-0x0C2A6015-r31/POSTMORTEM.md))。
rev4 は fixture・予測・帯・算術・閾値を rev3 と同一に保ち、次を修正する。

1. handler `hmx_mode54_ts3.h` が各 step の全 result store 完了後に完了 step を数え、
   per-arm (2 形状 × P/B) の完了数を shape block offset 416/417 に記録、
   global `COMPLETED_ITERS` は 4 arm の最小値 (全 arm 24 完了時のみ 24)。
   既存のカウンタ・coverage・guard・restore・sync 期待値は不変。
2. CPU 契約テスト `scripts/check_hmx_ts3_handler_contract.py` が実 handler を CPU で実行し
   生成 metadata を `hmx_ts3_contract_check` に通す。COMPLETED_ITERS 書込を削除する変異と
   per-arm 書込を削除する変異を検出する。
3. runner `scripts/run_ts3_rev4_body.sh` は最初の同期サンプル開始時刻を 2 秒 cadence の
   アンカーにする (初回サンプルに 2 秒遅延があってもギャップ 4 秒にならない)。

以下は凍結原文 (2026-12-30) の転記。

---

# ts-3 Phase A 原文 2026-12-30

親 13fc0530784a88de7f04216fe89024ffe3489309。Mode 54、schema 0x0C2A5016、stamp/build 0x0C2A6013、trials 1。B3_R2_RECT_TRAINSTEP_UNPROVEN。
対象は headwise_g1_sigmoid の ffn_w1 [64,128]、ffn_w2 [128,64] の順、各 P 次いで B、各24ステップ。同一 body 内で独立初期化する。実勾配、正規化付き Original Muon、速度は対象外。

## 凍結仕様

frozen.json SHA256 0AB17A31FE618234EC0844BD6571CB245E83872C89623AA5BED294FBC7D8E8BA の先頭2件が規範。残り4件は設計診断のみ。各形状 m,n ごとに PCG64 0x5EED2027C0DE7312 を新規開始。double 標準正規 m×64,n×64,n×n の順に reduced QR、R対角負の列を反転して U,V,Q。u(k)=(arange(k)+0.5)/k。W*=U diag(.1+.9u(64)) Vᵀ をFノルム1にする。A=Q diag(.2+.2u(n)) Qᵀ、A2=A A。次の m×n 標準正規 D で W0=W*+D/‖D‖F、NCA=(−W*) A2。各値を RN16 hi と RN16(値−hi) lo、C順 little endian half としてハッシュ。

ts-2 の係数・保存点を継承。buf0=0。buf=βbuf+W A2+I_m NCA、X=buf。5回 G=XᵀX (tall) または XXᵀ (wide)、R=GG、Bmat=bG+cR、X=aX+X Bmat (tall) または aX+Bmat X (wide)。W=W−lr X。スカラー倍は右対角 n×n、G系は64×64。β=.89990234375、lr=.0200042724609375、a=3.4453125、b=−4.7734375、c=2.03125。各項の実際の内積長で32刻み、非対角ゼロも実行。ACC は出力タイルごとにclear、全項全kの後のみread。右辺は転置pack、対角loは常にzero。W,bufは静的DDRで保持。ts-2のVTCM/L2 guard契約維持。

各arm配信値からFP64 oracle。予測は各保存点でP単丸め、Bはhi·hi+hi·lo+lo·hiをdoubleで計算し再分割。Fは入力と保存点のlo subnormalのみゼロ、比較基準は通常B oracle。全96点の相対F誤差が各予測の[1/3,3]倍、両P最終<.05、Bは両形状を通し単一枝。収束は生成W*と各配信W0で正規化し別報告。lr反転Bは両形状で最終収束比>4かつ帯外を要求。数値合格は B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND、逸脱は B3_R2_RECT_TRAINSTEP_OUT_OF_BAND。契約不成立は B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED、数値解釈禁止。

## 実装契約

形状→P/H/L→step→row-major、計1179648 int32、144面各8192語。ts-2 初期パターン、各面FNV、形状別coverage P192/B384、単語一致は集計のみ。metadata 1024語の割当と全カウンタを事前固定。store削除、pristine面混入、対角lo汚染、転置欠落を実変異で検出。旧modeの意味を保存。ts-2の全安全条件と厳密runnerを継承し2秒間隔top-resumed記録の欠落を防止。

build/gate/session/identity/body 各1、retry 0。Phase Aでは装置接触禁止。独立Phase B合格記録commit前の実行禁止。停止時も証跡保全。変更時は新規登録。

## 後続

矩形合格後、実モデルの一層6行列で実勾配再生と実装通りの momentum、Nesterov、正規化、軸別LRを照合。次に全114行列のshadow更新と状態・checkpoint往復、続いて短い実損失閉ループでQNN statusと有限性、Aux Adam分割、HVX対照、bpbを検証。各実験は別登録。速度主目的のend-to-end対照と長期2 seedは所有者相談後。128角は現在の114行列に含まれず別規模試験。

---

## 実装契約の補足

- frozen.json の先頭 2 件 (s0 = [64,128]、s1 = [128,64]) を規範とし、残り 4 件は設計診断のみ。
- 結果は 1179648 int32 (形状→P/H/L→step→row-major)、144 面各 8192 語。
  初期面 FNV は `0x6E80FDC5`。
- 形状別 coverage は P 192 / B 384 (各ステップ P 8 / B 16 タイル)。
- metadata は 1024 語: 48 語ヘッダ + 2 形状 × 488 語。rev4 で shape block の
  offset 416 (P arm 完了 step)、417 (B arm 完了 step)、418..487 は pad (0) を追加。
  global COMPLETED_ITERS (index 39) は 4 arm の最小値。
- 判定: `B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND` / `_OUT_OF_BAND` /
  `_CONTRACT_FAILED` (数値解釈禁止)。
- 予算: build 1、gate / session / identity / body 各 1、retry 0。Phase A では装置接触禁止。
  Phase B は独立検証者が記録し、`PREVALIDATION.md` に `phase_b=PASS` が commit されるまで
  実行禁止。停止時も証跡保全。