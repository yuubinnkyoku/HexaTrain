# ts-3 rev4.1 Phase D 記録の訂正 (PHASE_D_RESULT.md 補足)

2027-01-02 JST。`PHASE_D_RESULT.md` (commit `f281baf`) はそのまま保存し、この文書で
記録の誤りを明示的に訂正する。ドキュメントのみの訂正であり、装置操作・再実行は行っていない。

## 訂正 1: 「別 ADB なし」は誤り

`PHASE_D_RESULT.md` の「別 ADB なし」は誤り。runner とは別に、ロック外で
`gate.sh status` を 2 回実行していた。`gate.sh status` は token と meminfo の読み取りに
adb を使う。

- 実行前: 2027-01-02 00:21:27 JST に `bash /d/npu-gate/gate.sh status` を 1 回。
- 実行後: 2027-01-02 00:22:58 JST に `bash /d/npu-gate/gate.sh status` を 1 回。
- どちらも runner の外・ロック非保持の状態で実行され、各回とも token 読み取り 1 回と
  meminfo 読み取り 1 回の adb 呼び出しを試みた。**adb 読み取りの成功は確立していない**
  (出力は `token: (none)`、`mem: 端末到達不能（adbを確認）` で、端末に到達できたとは
  言えない)。これら 2 回のロック外 status 呼び出しは、登録 runner の外での adb 試行であり
  gate 規則上の逸脱である。

## 訂正 2: 「gate 取得前停止」の表現

`PHASE_D_RESULT.md` の見出し・記述の「gate 取得前停止」は正確ではない。実際の記録は次の通り。

- gate のロックは runner の子プロセスとして取得された:
  `ACQUIRE 2027-01-02 00:21:46 JST` (project `hexatrain-ts3rev4`)
- `MEM_UNREACHABLE 00:22:41 JST` (need_kb=1048576)
- `RELEASE 00:22:41 JST`
- gate が 76 で断念したため、**内側の session / identity / body は 0 回**で、内側 runner は
  開始されていない。

つまり停止は「gate 取得前」ではなく「gate 取得試行中 (ACQUIRE 後、内側開始前) に 76 で断念」。

## MSYS_NO_PATHCONV について

- `MSYS_NO_PATHCONV=1` の export は runner スクリプト内 (行 31) にのみ存在し、runner が
  子として起動する gate に継承される。ロック外の 2 回の `gate.sh status` を実行した
  シェルでは export していなかった。
- 端末到達不能の原因がこの点によるものかは**特定できない** (確定していない)。

## 現在の状態

- 追加の装置操作は行っていない。今後の装置操作は所有者の判断待ち。単独の `gate.sh status`
  や `mem` も実行しない。
- 既存の rev4.1 登録・runner・mock・evidence は変更していない (この訂正文書の追加のみ)。
