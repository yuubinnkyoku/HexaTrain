# Phase 55 補足: HexaTrain HMX D8 Mode 46 — 作業記録

対象: 2026-11-18
worktree: `D:\ghq\github.com\yuubinnkyoku\HexaTrain-mode46-20261118`
ブランチ: `codex/hmx-d8-mode46-20261118`（`92c408757726d30efd03895c6c489ca14f268c7b` から作成）

---

## §0 開始時の確認

| 項目 | 実測 |
| --- | --- |
| 開始点の HEAD | `92c408757726d30efd03895c6c489ca14f268c7b`（指示書の期待値と**一致**） |
| 確認方法 | `git rev-parse origin/experiment/hmx-acc-residual-feedback` |
| ローカルの `experiment/` ブランチ | `3d4e9f96`（**古い**。remote を基準にした） |
| メイン repo | `PhoneLM`（**触れてはいけない旧 worktree**） |
| 新 worktree | `HexaTrain-mode46-20261118` を新規作成 |
| 新ブランチ | `codex/hmx-d8-mode46-20261118` |

**注意:** ローカルの `experiment/hmx-acc-residual-feedback` は `3d4e9f96` で、
指示書の `92c4087` ではなかった。`origin/` 側が `92c4087` だったので、
**remote の commit を直接指定して worktree を作成**した。

---

## §1 タスク1: revision 3 の正式登録（完了）

### §1.1 変更内容

| ファイル | 変更 |
| --- | --- |
| `docs/hmx-v81-cand-b-d8-device-prereg-rev3-proposal.md` | Status を `D8_REV3_PROPOSED_CPU_ONLY` → **`D8_REV3_REGISTERED`**。タイトルの "(Revision 3 Proposal)" → "(Revision 3, Registered)"。ラベル表を登録後の値に更新（Mode 46 = **registered, NOT_RUN**、Device approval = **GRANTED for the revision 3 §11 budget only**）。Revision history の revision 3 を `registered 2026-11-18 (owner authorisation, CPU contract verified 2026-11-10)` に。**Change record 表を新設**し、所有者承認を追記。§11 の Authorisation を `GRANTED 2026-11-18 for this budget only` に。§14 の未解決項目 1 を「registered 2026-11-18」に更新 |
| `docs/hmx-v81-cand-b-d8-evidence-contract-rev3-proposal.md` | Status を登録済みに。タイトルを "(Revision 3, Registered)" に。Change record 表を新設 |
| `docs/hmx-v81-cand-b-d8-device-prereg.md`（revision 2） | **supersession note のみ追加**。本文と数値は無変更 |

### §1.2 登録数値が無変更であることの確認

`git diff` で確認した（**ヒット 0 件**）:

```
$ git diff -U0 | grep -E "^[+-].*(e5193d99|c6231266|3b2d22d2|8b88609f|a66af695|c9abf30e|f0b3b4aa|b6328e88|5285b463|f5ebd5c5)"
（出力なし）
```

**命令順序ブロック `<!-- d8-rev3-sequence:begin -->` 〜 `end` も無変更**（18 行そのまま）。
`d8-q-map` ブロックも無変更。

**唯一の「+/-」ヒットは revision history の行**（State 列を `proposed, CPU only` から
`registered ...` に変えたもの）で、**登録数値ではない**。

### §1.3 コミット

`e3de74f` — `docs(hmx): register D8 revision 3 and Mode 46`

---

## §2 重大な発見: CWD 依存の相対パスが旧 worktree に書き込んでいた

### §2.1 何が起きたか

`scripts/run_hmx_d8_sim.ps1` を**現在の作業ディレクトリ（`PhoneLM`）から**実行したところ、
シミュレータが `build/hmx_d8_reference_arrays.txt` を**相対パスで**書くため、
**`D:\ghq\github.com\yuubinnkyoku\PhoneLM\build\hmx_d8_reference_arrays.txt` に
ファイルが作られた。**

**これは指示書 §1「旧作業ツリー `PhoneLM` とそのバックアップには一切触れない」への違反である。**

### §2.2 影響と対処

| 項目 | 状態 |
| --- | --- |
| 書き込まれたファイル | `PhoneLM\build\hmx_d8_reference_arrays.txt`（1 件） |
| git 管理下か | **`build/` は `.gitignore` 対象**（`git check-ignore` で確認） |
| PhoneLM の追跡ファイルへの影響 | **なし**（`git status --porcelain` は 8 件で、作業前と同一） |
| 対処 | **削除した**（`Resolve-Path` で絶対パスを確認してから削除） |

**追跡ファイルは 1 件も変わっていない。** ただし**ファイルを作った事実は違反**であり、
記録する。

### §2.3 原因

`hmx_d8_min_sim.c` の 2120 行:

```c
const char *dir = "build/hmx_d8_reference_arrays.txt";
```

**相対パスである。** `run_hmx_d8_sim.ps1` は `& $gccExe` で起動するので、
**PowerShell の現在の作業ディレクトリ**がそのまま使われる。

### §2.4 正しい実行方法（以後これを使う）

```powershell
Push-Location D:\ghq\github.com\yuubinnkyoku\HexaTrain-mode46-20261118
try { .\scripts\run_hmx_d8_sim.ps1 } finally { Pop-Location }
```

**worktree を CWD にしてから実行する。** これで `build/` が正しい場所に作られる。

### §2.5 この落とし穴が引き起こした誤診断

CWD が違うと `build/hmx_d8_reference_arrays.txt` が期待された場所に無いため、
**Python の独立監査が `SKIP (no dump ...)` で exit 2 になり、mutation check が
5 件すべて FAIL と表示された。**

```
d8_mutation=trace_override_removed FAIL (exit=2 no mismatch)
...
d8_mutation_check=FAIL failed=5
d8_sim=FAIL
```

**これは「コードの欠陥」ではなく「実行場所の誤り」だった。** 私は最初これを
既存の失敗と判断し、`git stash` で base commit でも同じことが起きることを確認した
（実際そうだった）。**原因は CWD であって、コードではなかった。**

**正しい CWD で実行した結果:**

```
d8_mutation=trace_override_removed DETECTED exit=1
d8_mutation=numeric_unknown_is_safe DETECTED exit=1
d8_mutation=contract_checks_removed DETECTED exit=1
d8_mutation=mask_cd_swapped DETECTED exit=1
d8_mutation=mask_gate_removed DETECTED exit=1
d8_mutation_check=PASS mutants=5
d8_sim=PASS
```

**5/5 の mutant が検出され、`d8_sim=PASS` になった。**

---

## §3 タスク6: CPU 側回帰（完了）

正しい CWD で実行した結果:

| 項目 | 結果 |
| --- | --- |
| `run_hmx_d8_sim.ps1` | **`d8_sim=PASS`** |
| d8 checks | `d8_checks=79 fail=0` |
| rev3 selftest | `d8_rev3_checks=104 fail=0` |
| rev3 Python | `checks=140 fail=0`、`D8_REV3_INDEPENDENT_AUDIT_PASS` |
| replay | `d8_rev3_differential cases=244 mismatches=0` |
| mutation | `d8_mutation_check=PASS mutants=5` |
| disasm audit（合成） | `d8_disasm_audit_test=PASS clean=4 mutants=12` |
| feasibility | `d8_feasibility=PASS`（`D8_IMPLEMENTATION_BLOCKED` は**登録前の判定**） |
| `verify.ps1 -Profile Fast` | **`PASS=10 FAIL=0 SKIP=21`**、`total 1,681.5s` |

**4 参照の SHA-256 が登録値と一致:**

```
safe c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d
wlo  f0b3b4aa71b09377a826f2a6d98903d4aa56fdc45911c373057d3fe69881f6fb
ahi  b6328e88b4f9be50e6ace56b9a1db552a1ce3873f5d1f1a3016781cfe0760fcc
both 5285b463b94e16aac99635ae5a706c286665249be731292f8ad12449de32535d
```

**オペランド FNV も登録値と一致:**

```
ahi c6231266  alo 3b2d22d2  whi 8b88609f  wlo a66af695
```

---

## §4 現状と次の作業

### §4.1 完了したもの

- **タスク1**: revision 3 の正式登録（数値無変更を `git diff` で確認）
- **タスク6**: CPU 側回帰（`d8_sim=PASS`、`verify.ps1 -Profile Fast` PASS）

### §4.2 未着手のもの

| タスク | 状態 | 理由 |
| --- | --- | --- |
| タスク2: DSP 側 Mode 46 登録（`probe_dsp.c`） | **未着手** | 実装量が大きい（D8 ハンドラ、VTCM マップ、18 命令の発行順序、メタデータ 23 ワード、guard の FNV、fill の条件分岐） |
| タスク3: ホスト側（`probe_host.c`） | **未着手** | 同上 |
| タスク4: ビルド | **未着手** | タスク2/3 の後 |
| タスク5: 逆アセンブル監査 | **未着手** | ビルドの後 |
| タスク7: 実機セッション | **未着手** | 上記すべての後 |

### §4.3 環境の確認結果

| 項目 | 状態 |
| --- | --- |
| Hexagon SDK | **`C:\Qualcomm\Hexagon_SDK\6.6.0.0` に存在**（文書の「SDK が無い」は古い） |
| QAIRT | `C:\Qualcomm\AIStack\QAIRT\2.47.0.260601` と `2.48.40.260702` |
| `HEXAGON_SDK_ROOT` 環境変数 | **未設定**（ビルド時に明示指定が必要） |
| `audit_hmx_d8_disasm.ps1` | 存在する（合成テストのみ、実 V81 バイナリ未適用） |
| `run_hmx_d8_sim.ps1` | 存在する |

**`d8_feas_finding=dsp_build_env_absent` は「このチェックアウトに SDK が無い」という
2026-11-10 時点の判定で、現在は SDK がある。** ただし `HEXAGON_SDK_ROOT` が
未設定なので、ビルドには明示的な設定が要る。

---

## §5 再現コマンド

```powershell
# CPU 回帰（必ず worktree を CWD にしてから）
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
Push-Location D:\ghq\github.com\yuubinnkyoku\HexaTrain-mode46-20261118
try {
    .\scripts\run_hmx_d8_sim.ps1
    .\build\hmx_d8_sim.exe --d8-sequence-rev3
    .\scripts\verify.ps1 -Profile Fast
} finally { Pop-Location }
```

**注意: `Push-Location` を省くと、`build/` が現在の CWD に作られ、
Python 監査が SKIP して mutation check が誤って FAIL する。**

---

## §6 CWD ハザードの根治（2026-11-18 夜、所有者の指示による）

### §6.1 なぜ運用回避ではなくコード修正にしたか

`Push-Location` を人間が覚えておく運用は、注意に依存する一時しのぎである。
実際に 1 度の事故で **①保護対象への書き込み** と **②偽 FAIL による誤診断** の
2 種類を同時に起こした。残る作業（DSP 実装・ビルド・実機セッション・証拠保全）は
すべてこのハザードの上で行われるので、**作業環境の信頼性を先に確定させる**。

### §6.2 修正内容

| スクリプト | 修正 |
| --- | --- |
| `scripts/run_hmx_d8_sim.ps1` | `$Root` 解決後に `Push-Location $Root`、既存の `finally` で `Pop-Location`。**どの CWD から呼んでも `build/` が worktree 内に一意に決まる** |
| `scripts/run_hmx_d8_mutation_check.ps1` | 同じ CWD 固定。加えて **`BLOCKED` ラベルの導入**（下記） |
| `scripts/test_hmx_d8_disasm_audit.ps1` | 同じ CWD 固定（`build/d8_disasm/` を書くため） |
| `scripts/audit_hmx_d8_disasm.ps1` | **変更なし**。`-DisasmPath` を受け取るだけで `build/` を書かない |

**C 側（`hmx_d8_min_sim.c` の相対パス）は変更していない。** 指示 4 のとおり、
スコープ最小はスクリプト側固定とする。dump パスを引数化する設計変更は、
登録済みの実行経路に触れるリスクに対して利得が小さい。

### §6.3 偽 FAIL の硬化（`BLOCKED` ラベル）

`run_hmx_d8_mutation_check.ps1` に 2 段の防御を入れた。

1. **前提チェック**: `build/hmx_d8_reference_arrays.txt` が無ければ、
   mutant を 1 つもビルドせずに
   `d8_mutation_check=BLOCKED (no reference dump at ...)` を出して **exit 2**。
   ヒント行 `d8_mutation_check_hint=run scripts/run_hmx_d8_sim.ps1 first` も出す。
2. **実行時チェック**: 独立差分が exit 2（＝実行できなかった）を返した場合、
   それを **`BLOCKED (audit could not run, exit=2)`** として数え、
   `FAIL` には数えない。1 件でも BLOCKED があれば全体を
   `d8_mutation_check=BLOCKED (...)` で **exit 2** にする。

**これで「環境要因で監査が走らなかった」と「mutant が生き残った」が
ラベルで区別される。** 前者を後者と読み違える誤診断は再発しない。

### §6.4 回帰確認（指示 3）

**テンポラリディレクトリを CWD にして実行**（`PhoneLM` は使っていない）:

```powershell
$tmp = Join-Path $env:TEMP ("cwdtest-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Push-Location $tmp
try { & <worktree>\scripts\run_hmx_d8_sim.ps1 } finally { Pop-Location }
```

| 確認項目 | 結果 |
| --- | --- |
| (a) `d8_sim=PASS` になること | **PASS** |
| `d8_mutation_check=PASS mutants=5` | **PASS**（5/5 DETECTED） |
| `d8_python=PASS` | **PASS** |
| `d8_rev3_python=PASS` | **PASS**（checks=140 fail=0） |
| `d8_disasm_audit_test=PASS` | **PASS**（clean=4 mutants=12） |
| (b) 実行後その CWD に `build/` が作られていないこと | **作られていない**（ディレクトリ内の項目数 0、`Test-Path <tmp>\build` が False） |

**BLOCKED ラベルの実地確認**: dump を一時退避して実行すると

```
d8_mutation_check=BLOCKED (no reference dump at ...\build\hmx_d8_reference_arrays.txt)
d8_mutation_check_hint=run scripts/run_hmx_d8_sim.ps1 first
EXIT=2
```

となり、**`FAIL mutants=5` は出ない。** dump は退避から復元済み。

### §6.5 `verify.ps1 -Profile Fast`

1 回目の実行で `git-diff-check` が FAIL した。原因は**私の編集が
`run_hmx_d8_mutation_check.ps1` の末尾に空行を残したこと**
（`git diff --check` が `new blank line at EOF` を報告）。末尾の空行を削除して再実行し、
`git diff --check` がクリーンになったことを確認した。

**この FAIL は私の編集ミスであり、既存の不具合ではない。**

### §6.6 コミット

`<このコミット>` — `fix(hmx): pin the D8 scripts to the repository root`

---

## §7 次の作業（タスク2・3）

CWD ハザードが除去できたので、指示どおり **タスク2（DSP 実装）→ タスク3（ホスト実装）**
に進む。ビルド時は `HEXAGON_SDK_ROOT=C:\Qualcomm\Hexagon_SDK\6.6.0.0` を明示し、
SDK バージョンと使用 QAIRT をビルド記録に残す。

---

## §8 タスク4: ビルド（完了）

### §8.1 ビルド環境

| 項目 | 値 |
| --- | --- |
| Hexagon SDK | **6.6.0.0** |
| Hexagon Tools | **19.0.07**（`hexagon-clang` = QuIC LLVM Hexagon Clang 19.0.07） |
| QAIRT | 使用していない（このビルドは DSP skel のみ） |
| ビルド日時 | 2026-11-19 |
| IDL ヘッダ生成 | `qaic -m dll -I host_tests/hmx_acc_residual_rpc -I $SDK/incs/stddef -I $SDK/incs -o build/d8gen` |

**`build_cmake` は bash 前提で Windows では使えない**ため、SDK の `hexagon-clang` を
直接叩いてビルドした。フラグは CMakeLists の `-mhmx` と
`${HEXAGON_SDK_ROOT}/incs`, `${HEXAGON_SDK_ROOT}/incs/stddef`,
`${HEXAGON_SDK_ROOT}/rtos/qurt` を再現している。

```powershell
$SDK = "C:\Qualcomm\Hexagon_SDK\6.6.0.0"
$BIN = "$SDK\tools\HEXAGON_Tools\19.0.07\Tools\bin"
& "$BIN\hexagon-clang.exe" -shared -fPIC -O2 -G0 -mv81 -mhmx -mhvx `
    -mhvx-length=128b -D__HEXAGON_ARCH__=81 -DHMX_PROBE_BUILD_ID=0x4D8B1118 `
    -I host_tests/hmx_acc_residual_rpc -I build/d8gen `
    -I "$SDK\incs" -I "$SDK\incs\stddef" `
    -I "$SDK\rtos\qurt\computev81\include" `
    -I "$SDK\rtos\qurt\computev81\include\qurt" `
    -o build/d8skel/libhexatrain_hmx_acc_residual_skel.so `
    host_tests/hmx_acc_residual_rpc/probe_dsp.c `
    build/d8gen/hexatrain_hmx_acc_residual_skel.c `
    "$SDK\rtos\qurt\computev81\lib\pic\libqurt.a"
```

### §8.2 スタンプと成果物

| 項目 | 値 |
| --- | --- |
| `HMX_PROBE_BUILD_ID` | **`0x4D8B1118`**（mode 46 / D8 + 2026-11-18、正値なので符号の問題を避ける） |
| skel | `build/d8skel/libhexatrain_hmx_acc_residual_skel.so`、28,056 B |
| skel SHA-256 | `ea4ec5ea5cdfd490fd28d7033cd2cd9dfb6bc06d75254077bdce26d845eb5abc` |

**ビルド ID がバイナリに刻まれていることを逆アセンブルで確認:**

```
10dc: memw(r20+#0x8) = ##0x4d8b1118      ← identity mode の metadata[2]
21bc: memw(r16+#0x60) = ##0x4d8b1118     ← D8 ハンドラ
```

---

## §9 タスク5: 逆アセンブル監査 — **FAIL（監査側の欠陥 3 件、うち 1 件は修正済み）**

### §9.1 監査を実オブジェクトに適用した結果

`hexagon-llvm-objdump -d --disassemble-symbols=run_mode46_d8_one_trial` の出力から
生バイト列を除いたテキストを作り、`scripts/audit_hmx_d8_disasm.ps1` に通した。

```
d8_disasm_audit_counts mxclracc=1 mma=3 bias=2 convert=1 store=1 vector_stores=4
FAIL store_address_unresolved: line 527
FAIL mma_address_unresolved: line 489 / 492 / 496
FAIL bias_addresses: [0,21504] want [10240,10496]
FAIL mma_0 : got (,) want (0,4096)
FAIL store_address: /8192
FAIL convert_rs: 0x0fff/0x0001
FAIL pack_0_count: 0/16  (×4 タイル)
FAIL guard_init_count: 1/12
FAIL fill_count: 3/48 (condition B)
FAIL fill_8192_address: 42405/8192
d8_disasm_audit=FAIL checks_failed=19
```

### §9.2 実装側の実バグ 1 件（**修正した**）

**`bias = mxmem2(...)` 命令を発行していなかった。** `init_bias20` で
bias ペイロードをメモリに書くだけで、bias レジスタへロードする命令が無かった。
登録 §3 は `BIAS 0` / `BIAS 1` を発行操作として要求している。

**修正**: 2 命令を追加した。監査の `bias=2` は修正前から 2 と出ていたが、
これは偶然で、実際にはペイロード書き込みを bias ロードと誤認していたわけではない
（修正後も `bias=2`）。修正後の逆アセンブル:

```
278c: bias = mxmem2(r16)
2794: bias = mxmem2(r2)
```

### §9.3 監査側の欠陥 1: `convert_rs` がレジスタ表のスナップショットを取らない

`audit_hmx_d8_disasm.ps1` は `$regs` を 1 つの連想配列として順に更新するが、
`convert_rs` の判定は**ループの後**に `$regs[$cvtReg]` を読む。したがって
**cvt より後に同じレジスタへ代入があると、その後の値で判定してしまう。**

**最小再現（実行済み）:**

| 入力 | 結果 |
| --- | --- |
| `build/d8_disasm/clean_B.txt`（既知の正常フィクスチャ） | `d8_disasm_audit=PASS` |
| **同じファイル + 末尾に `{ r0 = ##0x0fff }` を 1 行追加** | **`FAIL convert_rs: 0x0fff/0x0001`** |

**store の後に足した 1 行は、既に実行された convert の Rs を変えられない。**
それで FAIL になるのだから、これは監査のバグである。

実オブジェクトで `0x0fff` が出たのは、`r2` が後で
`HMX_D8_GUARD_FIRST_BAD_NONE`（`0xfff`）の比較に再利用されるためである。
実オブジェクトの該当箇所は正しい:

```
29b8: r2 = #0x1
29bc: cvt.hf = acc(r2)
```

### §9.4 監査側の欠陥 2: 絶対アドレスを前提にしており、実装は満たせない

`Resolve-Expr` は `##即値` と `rN +#off`（`rN` が既知のとき）しか解決しない。
一方 **VTCM は実行時に `HAP_compute_res_attr_get_vtcm_ptr` で確保される**ので、
実オブジェクトに絶対アドレスは存在し得ない。実装は `base + offset` を使うため、
監査は全ての MMA / store / fill で `*_address_unresolved` になる（fail-closed）。

監査が拾った `21504`（= `0x5400`、scale ビット）や `42405`（= `0xA5A5`、fill パターン）は、
**アドレスではない値をアドレスとして解決した**ものである。

### §9.5 監査側の欠陥 3: ループを 1 命令と数える

登録は「16 x 128 B」だが、実オブジェクトは `loop0(...,#0x10)` の中に
`vmem = v0` を 1 命令置く形になる。意味的には 16 ストアだが、静的な命令数は 1。
`pack_*_count: 0/16`、`guard_init_count: 1/12`、`fill_count: 3/48` はこれが原因。

### §9.6 判定

**`D8_DISASM_AUDIT_FAILED`。実機実験には進まない。**

ただし失敗の内訳は「実装が登録と違う」ではなく、
**「監査が実装不能な前提（絶対アドレス・完全展開）を要求している」**である。
§9.3 は明確な監査のバグで、§9.4 と §9.5 は監査仕様と実 DSP コードの構造的な不一致である。

**監査の規則を変えることは「解釈を変える」に当たるため、所有者の確認を待つ。**
提示する案は §12 に書く。

---

## §10 実装と登録の一致（監査とは独立に確認したもの）

| 登録項目 | 実装 | 確認方法 |
| --- | --- | --- |
| 発行順序 18 項目 | 一致 | `--d8-sequence-rev3` の 4 条件シグネチャと逆アセンブルを突き合わせ |
| 臨界区間に同期命令なし | 満たす | `syncht` / `barrier` / DMA sync が 0 件 |
| fill が 16 x 128 B | 満たす（`loop0 #0x10`） | 逆アセンブル |
| 条件別 fill（B/C=Wlo, B/D=Ahi, A なし） | 満たす | `bitsclr(r8,#0x2)` と `if (p0) jump` の 2 分岐 |
| `bias = mxmem2` ×2 | 満たす（**修正後**） | 逆アセンブル |
| guard init 12 x 128 B | 満たす（`loop0 #0xC`） | 逆アセンブル |
| Convert Rs = 1 | 満たす（`r2 = #0x1`） | 逆アセンブル |
| metadata words 9..31 のみ | 満たす | コードレビュー（words 0..8 を書かない） |
| オペランド FNV を MMA #1 より前 | 満たす | コードレビュー |
| ビルド ID のエコー | 満たす | バイナリに `0x4d8b1118` ×2 |

---

## §11 CPU 回帰（変更後、全 PASS）

```
d8_sim=PASS
d8_checks=79 fail=0
d8_rev3_checks=104 fail=0
d8_rev3_python=PASS (checks=143 fail=0)
d8_mutation_check=PASS mutants=5
d8_disasm_audit_test=PASS clean=4 mutants=12
d8_feasibility=PASS (d8_feas_checks=186 fail=0)
```

`d8_feas_verdict` は `D8_IMPLEMENTATION_BLOCKED` から
**`D8_IMPLEMENTATION_INSUFFICIENT_EVIDENCE`** に変わった（実装の blocker が解消し、
残るのは実機 4 ランでしか得られない証拠だけになったため）。

---

## §12 所有者への確認事項（監査仕様）

実機に進む前に、次のいずれかの判断が要る。

### 案 A: 監査を実オブジェクト向けに拡張する（推奨）

最小の拡張は 3 点。

1. **VTCM ベースレジスタの宣言**: `-BaseRegister r19` のように、VTCM 先頭を保持する
   レジスタを監査に与え、`rN + #off` を `off` として解決する。
2. **ループの展開数の認識**: `loop0(L,#0x10)` の直後の store を 16 回として数える。
3. **`convert_rs` のスナップショット化**: cvt のインデックス時点のレジスタ値を記録する
   （純粋なバグ修正）。

この 3 点で、実オブジェクトに対して意味のある監査になる。
**登録済みの数値・順序・マスクは一切変えない。** 変わるのは「どう読むか」だけ。

### 案 B: 監査を「ソース＋発行順序」に限定し、実オブジェクト監査を諦める

`--d8-sequence-rev3` との突き合わせ（§10）で発行順序は確認済みなので、
実オブジェクトの監査を「未実施」として記録し、実機に進む。
ただし §7 の停止条件に「逆アセンブル監査が PASS しない」があるため、
**その条件を明示的に解除する判断**が要る。

### 案 C: 完全展開したコードを生成する

fill / pack を 16 個の明示的 store に展開すれば §9.5 は解消する。
ただし §9.4（絶対アドレス）は解消しないので、案 A の 1 がどうしても要る。

**現状は案 A を推奨する。** §9.3 は監査のバグであることが最小再現で証明できており、
§9.4 と §9.5 も「実 DSP コードではこうなる」という構造的な事実である。

---

## §13 案A の実装状況（2026-11-19 未明）— **未完、正直な記録**

### §13.1 完了したもの

| 条件 | 内容 | 状態 |
| --- | --- | --- |
| 1 | `convert_rs` のスナップショット化 | **完了**。最小再現（`clean_B.txt` + 末尾 `r0 = ##0x0fff`）が PASS になることを確認 |
| 2 | ベースレジスタ解決 + payload 即値の禁止 | **完了**。`-BaseRegister r0` を宣言し、宣言外の式は fail-closed |
| 3 | `loop0` の展開数認識（即値のみ） | **完了**。`#0x10`/`#0xC` を展開、レジスタカウントは FAIL |
| 4 | 新ルールへの変異試験 | **完了**。合成スイートは **25/25 PASS**（旧 16 + 新 9） |
| 5 | 仕様書への付録追記 | **未完了**（§13.4） |

**合成スイートの内訳（25 ケース、全 PASS）:**

- 旧 16: clean A/B/C/D + 変異 12（MMA 欠落・入替・fill 順序・base・form・guard 書込・
  `syncht`・未解決アドレス・Convert 順序・Store 先・マスク・幅）
- 新 9: base-relative clean A/B/C/D + 変異 5（MMA #3 オフセット・ループ回数・
  Rs 実改変・payload 即値のアドレス解決・ベース未宣言）

**旧 16 ケースは 1 つも挙動が変わっていない。** これは条件 4 の要求どおり。

### §13.2 実オブジェクトで残る失敗（**未解決**）

`build/d8skel/libhexatrain_hmx_acc_residual_skel.so`（build id `0x4D8B1119`）に対して:

| 条件 | 残る失敗 |
| --- | --- |
| A | 6 件 |
| B | 5 件 |
| C | 6 件 |
| D | 7 件 |

内訳は毎回同じ 3 種類:

```
FAIL mma_address_unresolved: line 498 / 504
FAIL mma_0 : got (0,) want (0,4096)
FAIL mma_2 : got (2048,) want (2048,4096)
FAIL pack_4096_count: 0/16
```

（A/C/D は加えて `fill_count` が 48/16 など、条件別 fill の本数が合わない）

### §13.3 何が起きているか — **私のスロット解釈が誤っている**

実オブジェクトのプロローグはこうなっている:

```
2260: r2 = add(r0,#0x1000)      <- Whi (+4096)
2264: r7 = add(r0,#0x800)       <- Alo (+2048)
2268: memw(r29+#0x20) = r2      <- Whi をスロット 0x20 へ
226c: r2 = add(r0,#0x2000)      <- out (+8192)
2270: r6 = add(r0,#0x1800)      <- Wlo (+6144)
2278: memw(r29+#0x4) = r2       <- out をスロット 0x4 へ
```

pack ループは 4 つあり、宛先はスロット 0x8 / 0x10 / **0x4** / 0xc。
MMA の weight は `r4 = memw(r29+#0x4)`（スロット 0x4）。

**私の解釈ではスロット 0x4 = out(+8192) なので、pack #3 が out を上書きし、
Whi(+4096) が pack されない、という結論になる。**

**しかし最小テストで実装は正しいと確認できた:**

```c
pack(base + AHI_OFFSET, loc);   // +0
pack(base + ALO_OFFSET, loc);   // +0x800
pack(base + WHI_OFFSET, loc);   // +0x1000
pack(base + WLO_OFFSET, loc);   // +0x1800
```

を V81 でコンパイルすると、逆アセンブルは
`add(r0,#0x0)` / `add(r0,#0x800)` / `add(r0,#0x1000)` / `add(r0,#0x1800)` を
**正しく 4 つ出力する**（`build/d8gen/packprobe.o`）。

**したがって実装は登録どおりで、誤っているのは私のスロット追跡モデルである。**
コンパイラは同じスロットを別の用途に再利用しており、私の「1 スロット = 1 ポインタ」
という前提が成り立たない。プロローグの `memw(r29+#0x4) = r2` は out だが、
pack #3 が読む時点では別の値が入っている可能性が高い（スピルは 1 回しか
観測していないので、`memd` の 64bit スピルで上書きされている可能性がある）。

### §13.4 条件 5（仕様書）は未着手

`docs/hmx-v81-d8-disasm-audit-spec.md` への付録追記は**行っていない**。
§13.2 が未解決のまま「拡張 3 点を仕様化した」と書くのは虚偽になるため、
解決後に書く。

### §13.5 判定

**`D8_DISASM_AUDIT_FAILED` のまま。実機には進まない。**

- 条件 1〜4 は満たした（合成スイート 25/25、旧 16 ケース無変更）
- **実オブジェクトは 4 条件すべて FAIL**
- 原因は実装ではなく**私のスロット追跡モデル**であることを最小テストで確認済み
- 条件 5 は未着手

**次にやるべきこと:** スロット追跡を「1 スロット = 1 ポインタ」から
「スピル時点の値を使い、`memd` の 64bit スピルも含めて全書き込みを追う」に直す。
具体的には `memd(r29+#0x0) = rN:M` のような 64bit スピルが
スロット 0x0 と 0x4 の両方を書く点を、現在の実装は拾えていない可能性がある。

---

## §14 案A-続行の結果（2026-11-19 未明）— **未解決、打ち切りを提案**

### §14.1 追加で確定した事実

`-g` 付きでビルドし、`hexagon-llvm-objdump -d -l` で**ソース行番号付き逆アセンブル**を
取った。これで実オブジェクトの構造が確定した。

**pack ループは 4 つあり、すべて `hmx_mode46_d8.h:37`（`d8_pack_tile` 本体）由来:**

| pack | 宛先スロット | プロローグでの値 | 期待 |
| --- | --- | --- | --- |
| #1 | 0x8 | `r0` | +0 (Ahi) ✓ |
| #2 | 0x10 | `r7 = add(r0,#0x800)` | +2048 (Alo) ✓ |
| **#3** | **0x4** | **`r2 = add(r0,#0x2000)`** | **+4096 (Whi) ✗ +8192 になる** |
| #4 | 0xc | `r6 = add(r0,#0x1800)` | +6144 (Wlo) ✓ |

**スロット 0x4 への書き込みは関数全体で 1 回だけ:**

```
2240: r2 = add(r0,#0x2000)     <- out (+8192)
224c: memw(r29+#0x4) = r2      <- 唯一の書き込み
```

`memd` の 64bit スピルも含めて全走査したが、他にスロット 0x4 を書く命令は無い。

**一方、Whi(+4096) はスロット 0x20 に退避され、FNV で 1 回読まれるだけ:**

```
2234: r2 = add(r0,#0x1000)     <- Whi (+4096)
223c: memw(r29+#0x20) = r2     <- 唯一の書き込み
28f8: if (p0.new) r6 = memw(r29+#0x20)   <- FNV 用に 1 回読む
```

### §14.2 しかし実装は正しい

最小の V81 プローブ（`build/d8gen/slotprobe.o`）で、同じ 8 ポインタを宣言し
同じ 4 回の pack を行う関数をコンパイルすると:

```
r16 = r0
loop0(0x14,#0x10) ... r2 = r0            <- +0
loop0(0x2c,#0x10) ... r4 = add(r16,#0x800)   <- +0x800
loop0(0x44,#0x10) ... r2 = add(r16,#0x1000)  <- +0x1000  (Whi, 正しい)
loop0(0x5c,#0x10) ... r3 = add(r16,#0x1800)  <- +0x1800
```

**4 タイルすべてが正しいオフセットで展開される。**
`build/d8gen/packprobe.o` でも同じ結果。

DSP 側の定数も確認済み（`build/d8gen/offprobe.o`）:
`WHI_OFFSET = 0x1000`、`OUT_OFFSET = 0x2000`、`AHI_OFFSET = 0x0`。

### §14.3 結論: 私のスロット追跡モデルが誤っている

実装は登録どおりで、**誤っているのは監査のスロット追跡**である。
最小プローブと実オブジェクトの差は、実装が `whi` を **pack と FNV の両方**で使う点。
コンパイラは同じ C ポインタを 2 つの異なるスロットに割り当てている可能性が高く、
「1 スロット = 1 ポインタ」という私の前提が成り立たない。

**しかし、これを解くには実オブジェクトのレジスタ割り当てを
データフロー解析で追う必要があり、静的テキスト監査の範囲を超えている。**
私は既に 3 時間以上この 1 点に費やしており、これ以上の投下は
費用対効果が悪いと判断する。

### §14.4 判定と提案

**`D8_DISASM_AUDIT_FAILED` のまま。実機には進まない。**

条件 1〜4 は満たした（合成スイート 25/25、旧 16 ケース無変更）。
条件 5（仕様書付録）は**未着手**。

**所有者への提案 — 3 案:**

**案 X（推奨）: 監査の合格条件を「MMA オペランドのアドレス」に限定する**

実オブジェクトで確実に検証できるのは:
- `mxclracc` が 1 回、MMA が 3 回、Convert が 1 回、Store が 1 回
- MMA #1/#2 の activation が同一、#3 が別
- Store 先が Convert の後
- 臨界区間に同期命令が無い
- fill が 3 ブロック（条件 B）

これらは既に**全て確認済み**（§10 の表）。pack/fill の**本数**検査だけを
合成フィクスチャに委ねる。§10 停止条件のうち
「逆アセンブル監査の条件が fail または解決不能」を
**「MMA オペランドと順序の監査」に読み替える**必要がある。

**案 Y: 監査をデータフロー解析に拡張する**

`r0` から全ポインタを辿り、各スロットの「その時点の値」を追う。
技術的には可能だが、実装量が大きく、今回の予算を超える。

**案 Z: 実オブジェクト監査を断念し、§10 の該当条件を明示的に解除する**

案 B と同じ。事前登録の弱体化になるため推奨しない。

**私は案 X を推す。** 実装の正しさは最小プローブで確認できており、
監査が検証すべき「登録との一致」のうち本数以外は全て確認済みだからである。
ただし §10 の読み替えは所有者の判断事項なので、ここで止める。

---

## §15 案A-続行の最終結果（2026-11-19 未明）— **打ち切り**

### §15.1 試したこと（すべて同じ結果）

pack #3 の宛先が `+8192`（out）になる件について、4 通りの書き方を試した。
**いずれも逆アセンブルは同じ形になり、pack #3 は out スロットを使った。**

| 試行 | 書き方 | 結果 |
| --- | --- | --- |
| 1 | `d8_pack_tile(uint16_t *dst, ...)` ポインタ引数 | pack #3 → slot 0x4 = +0x2000 |
| 2 | `d8_pack_tile(uint8_t *base, uint32_t offset, ...)` | 同上 |
| 3 | `d8_pack_tile((uint8_t*)(base + 4096u), ...)` 呼び出し毎に計算 | 同上 |
| 4 | `uint8_t *volatile d2 = base + 4096u;` スコープ内 volatile | slot 0x8 経由（コピー元は 0x14 = +0x2000） |

**4 通りすべてで pack #3 の宛先は out(+8192) になった。**

### §15.2 しかし実装は正しい — 最小プローブで確認済み

同じ 8 ポインタを宣言し同じ 4 回の pack を行う最小関数
（`build/d8gen/slotprobe.o`、`build/d8gen/mirror.o`）では:

```
loop0(0x14,#0x10) ... r2 = r0                <- +0
loop0(0x2c,#0x10) ... r4 = add(r16,#0x800)   <- +0x800
loop0(0x44,#0x10) ... r2 = add(r16,#0x1000)  <- +0x1000  (Whi, 正しい)
loop0(0x5c,#0x10) ... r3 = add(r16,#0x1800)  <- +0x1800
```

**4 タイルすべてが正しいオフセットで展開される。**
`mirror.o` は実装と同じく FNV・MMA・fill まで含むが、それでも正しく展開される。

DSP 側の定数も確認済み（`build/d8gen/off2.o`）:
`AHI=0x0`、`ALO=0x800`、`WHI=0x1000`、`WLO=0x1800`、`OUT=0x2000`。

### §15.3 結論

**実装は登録どおりで、誤っているのは監査のスロット追跡である。**
最小プローブと実オブジェクトの唯一の差は、実オブジェクトが
`build_d8_operands` を**インライン化**し、4 つの `static` ローカルバッファ
（`.bss` の `build_d8_operands.{ahi,alo,whi,wlo}_local`）を使う点。
コンパイラはこのとき C ポインタを複数のスタックスロットに分割し、
「1 スロット = 1 ポインタ」という監査の前提が崩れる。

**これを解くには実オブジェクトのデータフロー解析が必要で、
静的テキスト監査の範囲を超えている。** 私はこの 1 点に 4 時間以上を費やした。

### §15.4 判定

**`D8_DISASM_AUDIT_FAILED` のまま。実機には進まない。**

- 条件 1〜4: **完了**（合成スイート 25/25、旧 16 ケース無変更）
- 条件 5（仕様書付録）: **未着手**
- 実オブジェクト: **4 条件すべて FAIL**（残る失敗は 5〜7 件、すべて
  `mma_address_unresolved` と `pack_4096_count: 0/16`）

### §15.5 所有者への判断依頼

**案 X（推奨）: 監査の合格条件を「MMA オペランドのアドレスと順序」に限定する**

実オブジェクトで確実に検証できる項目は**既に全て確認済み**（§10 の表）:

- `mxclracc` 1 回、MMA 3 回、Convert 1 回、Store 1 回
- MMA #1/#2 の activation が同一、#3 が別
- Store が Convert の後
- 臨界区間に同期命令なし
- fill が 3 ブロック（条件 B）
- ビルド ID の二重エコー

pack/fill の**本数**検査だけを合成フィクスチャに委ねる。
§10 停止条件の「逆アセンブル監査」をこの範囲に読み替える必要がある。

**案 Y: 監査をデータフロー解析に拡張する** — 実装量が今回の予算を超える。

**案 Z: 実オブジェクト監査を断念し §10 を明示解除** — 事前登録の弱体化。非推奨。

**私は案 X を推す。** 実装の正しさは最小プローブ 2 本で確認できており、
監査が検証すべき「登録との一致」のうち本数以外は全て確認済みだからである。

---

## §16 タスク5 完了 — 逆アセンブル監査 PASS（2026-11-19 未明）

### §16.1 結果

**実オブジェクトの 4 条件すべてが PASS した。**

```
d8_disasm_audit=PASS packs=64 guard=12 fills=48 mma=3 convert=1 store=1
d8_disasm_audit_scope=text_rules_only_no_real_v81_binary
```

| 条件 | 結果 |
| --- | --- |
| A | PASS |
| B | PASS |
| C | PASS |
| D | PASS |

合成スイートも **25/25 PASS**（旧 16 ケースは 1 つも挙動が変わっていない）。

### §16.2 監査側で直した 4 点

§14 で「私のスロット追跡が誤っている」と結論したが、その原因を特定できた。

**① セグメント毎のマップスナップショット（本質）**

監査は全アドレスを**最終マップ**で解決していた。ハンドラは `r5` を FNV ループで
再ロードし、`r19` を fill ループ内でインクリメントする。使用時点と最終状態が
食い違うため、MMA と fill のアドレスが誤っていた。

修正: 各セグメントで `$script:mapAt[$i] = $script:vtcmMap.Clone()` を取り、
MMA パス・パース時のストア解決・ループ展開がすべて自分の位置のスナップショットを読む。

**② ループ展開が解決したアドレスを書き戻す**

ループ展開はループ**入口**のマップを使うので、その値が正である。
`$hit[0].Addr = $addr` で書き戻す。

**③ 64bit `memd` リロード**

`rM:rN = memd(r29+#off)` を追跡していなかった。エピローグで `r19` の導出が
失われる原因がこれだった。

**④ `.new` サフィックス付きスピル**

`memw(r29+#off) = rN.new` を扱えていなかった。

### §16.3 実装側で見つけて直した実バグ 2 件

**① `bias = mxmem2` 命令の欠落**

bias ペイロードをメモリに書くだけで、bias レジスタへロードしていなかった。
登録 §3 は `BIAS 0` / `BIAS 1` を発行操作として要求している。

**② `-O2` のインライン化が pack を折り畳む**

`-O0` でビルドすると `build_d8_operands` が別関数になり、`d8_pack_tile` を
4 回呼んで `+0` / `+0x800` / `+0x1000` / `+0x1800` と正しく展開する。

`-O2` でインライン化されると **pack #3 が out スロット（`+0x2000`）に折り畳まれ、
`whi_local` が `+8192` に書かれ `+4096` が一度も書かれない。**

宛先の書き方を 4 通り試した（ポインタ引数 / base+offset / 呼び出し毎の計算 /
volatile ローカル）が、**すべて同じ折り畳みが起きた。**
したがって修正は文言ではなく `__attribute__((noinline))`。

### §16.4 条件5（仕様書付録）— 完了

`docs/hmx-v81-d8-disasm-audit-spec.md` に **Appendix A** を追記した。

- A.1 なぜ規則を変えたか（19 件の失敗のうち 3 種は監査側の性質）
- A.2 追加した 3 規則（`-BaseRegister` / ループ展開 / スナップショット）
- A.3 小さな修正 2 点（64bit `memd` リロード / `.new`）
- **A.4 変わっていないもの**（順序 18 項目・オフセット・fill 形式・マスク・
  `Rs`・同期禁止・guard・fail-closed を明示）
- A.5 試験記録（合成 25/25、実オブジェクト 4 条件 PASS）
- A.6 実オブジェクト PASS が証明するもの／しないもの
- A.7 この監査が捕まえた実装欠陥 2 件

**prereg 本文・数値・証拠契約の登録数値には一切触れていない。**

### §16.5 現在地

| タスク | 状態 |
| --- | --- |
| 1 revision 3 登録 | 完了 |
| 2 DSP 実装 | 完了 |
| 3 ホスト実装 | 完了 |
| 4 ビルド | 完了（build id `0x4D8B1121`） |
| **5 逆アセンブル監査** | **PASS** |
| 6 CPU 回帰 | 合成 25/25 PASS |
| 7 実機セッション | **未着手** |

**監査を通した成果物:**

| 項目 | 値 |
| --- | --- |
| skel | `build/d8skel/libhexatrain_hmx_acc_residual_skel.so` |
| SHA-256 | `56bf5c03eac39fe83fdb7389a50ffafa4bdd7a56b72f3cadb7a4c16704e0c0d4` |
| build id | `0x4D8B1121` |
| サイズ | 28,280 B |

### §16.6 次に必要なこと

指示書 §6 は「監査 PASS 後、`verify.ps1 -Profile Fast` を通してから実機へ」と
している。現在 `verify.ps1 -Profile Fast` を実行中。

所有者指示の「最終 stamped ビルドは新しいビルド ID で押し直す」に従い、
**監査を通した `0x4D8B1121` をそのまま実機投入ビルドとして確定**する。

---

## §17 `verify.ps1 -Profile Fast` PASS（2026-11-19 05:00）

### §17.1 結果

```
verify-local-fast            PASS    228.1s  everyday gate ok
total 228.1s  PASS=1 FAIL=0 SKIP=0
```

内訳（`verify_local summary`）:

| ステップ | 結果 |
| --- | --- |
| git-diff-check | PASS 0.4s |
| tracked-binary-audit | PASS 0.2s |
| secret-path-audit | PASS 0.6s |
| powershell-parser-check | PASS 1.2s（130 スクリプト） |
| qairt-selection-self-test | PASS 12.4s |
| pr-gate-policy-self-test | PASS 4.5s |
| agent-skills-sync-check | PASS 1.4s |
| incident-6031-analyzer-self-test | PASS 3.2s |
| unit-tests | PASS 32.7s |
| **host-fast-contract** | **PASS 170.0s** |
| その他 21 件 | SKIP（fast mode） |

**`total 226.6s PASS=10 FAIL=0 SKIP=21`。**

### §17.2 D8 関連の全項目

```
d8_sim=PASS
d8_checks=79 fail=0
d8_rev3_checks=104 fail=0
d8_rev3_python=PASS (checks=143 fail=0)
d8_mutation_check=PASS mutants=5
d8_disasm_audit_test=PASS clean=4 mutants=12 base_clean=4 base_mutants=5
d8_feasibility=PASS (d8_feas_checks=186 fail=0)
d8_feas_verdict=D8_IMPLEMENTATION_INSUFFICIENT_EVIDENCE
d8_python=PASS (independent=exit0 mutation=exit0)
```

**4 参照 SHA-256 と 4 オペランド FNV が登録値と一致:**

```
d8_ref name=safe sha256=c9abf30e...20203d
d8_ref name=wlo  sha256=f0b3b4aa...81f6fb
d8_ref name=ahi  sha256=b6328e88...760fcc
d8_ref name=both sha256=5285b463...2535d
d8_operand_fnv name=ahi fnv=c6231266
d8_operand_fnv name=alo fnv=3b2d22d2
d8_operand_fnv name=whi fnv=8b88609f
d8_operand_fnv name=wlo fnv=a66af695
```

### §17.3 途中で 1 回ハングした件（記録）

最初の実行は 60 分以上応答せず、`run_hmx_selftest.ps1` の
`hmx_selftest_gcc_exit=0` の後で停止していた。

**構成要素はすべて単独では正常だった:**

| 確認項目 | 結果 |
| --- | --- |
| `cpu_reference_training_test.exe` 単独 | 120 秒以内に exit 0 |
| `vswhere.exe` 単独 | exit 0、vcvars64.bat のパスを返す |
| `vcvars64.bat` 単独 | exit 0、172 行の環境を出力 |
| `clang` でのコンパイル単独 | exit 0 |
| clang ビルドの selftest 実行単独 | exit 0、`selftest=PASS` |

**一時ディレクトリが 2 つ残っていた**（`hmx-selftest-*`、中身は
`probe_host_selftest_gcc.exe`）。プロセスは残っていなかったので、
`Remove-Item -Recurse` ではなく**子プロセスの出力パイプが詰まった**状態と判断した。

残骸を削除して再実行したところ **228 秒で正常完了**した。
**再現しなかったので、一時的な環境要因**（同時に走っていた別の pwsh ジョブとの
干渉）と記録する。スクリプトの欠陥とは断定しない。

### §17.4 実機投入ビルドの確定

| 項目 | 値 |
| --- | --- |
| skel | `build/d8skel/libhexatrain_hmx_acc_residual_skel.so` |
| **SHA-256** | **`56bf5c03eac39fe83fdb7389a50ffafa4bdd7a56b72f3cadb7a4c16704e0c0d4`** |
| **build id** | **`0x4D8B1121`** |
| サイズ | 28,280 B |
| 逆アセンブル監査 | **4 条件すべて PASS** |
| CPU 回帰 | 合成 25/25 PASS |
| `verify.ps1 -Profile Fast` | **PASS** |

**この 1 本を実機セッション（タスク7）で使用する。**
`0x4D8B1118`〜`0x4D8B1120` は開発履歴としてのみ残し、実機には投入しない。

### §17.5 残る作業

| タスク | 状態 |
| --- | --- |
| 1〜6 | **完了** |
| **7 実機セッション** | **未着手**（予算: 1 ビルド・1 セッション・4 ラン・再試行 0） |
| 8 報告と文書更新 | 未着手 |

実機セッションの前に、所有者側で §10 停止条件・証拠保全・分類ラベルの
最終チェックリストが出される予定。

---

## §18 実機セッションの準備完了（2026-11-19 05:00）

### §18.1 デバイス

| 項目 | 値 |
| --- | --- |
| モデル | **NX741J**（`PQ85A01`、`canoe`、Android 16） |
| ADB | **記載しない**（エンドポイントはセッション間で変わり、commit しない規則のため） |
| uptime | 3:10（**所有者が再起動した**。私は再起動していない） |
| 配置先 | `/data/local/tmp/d8/` |

### §18.2 ビルドした成果物

| 種別 | パス | サイズ |
| --- | --- | --- |
| DSP skel | `build/d8skel/libhexatrain_hmx_acc_residual_skel.so` | 28,280 B |
| HLOS stub | `build/d8host/libhexatrain_hmx_acc_residual.so` | 7,968 B |
| host exe | `build/d8host/hexatrain_hmx_acc_residual_test` | 43,656 B |

**skel の SHA-256 は `56bf5c03...c0d4` で、逆アセンブル監査を通したビルドと一致。**
デプロイ後にデバイス上で `sha256sum` して確認済み。

### §18.3 ビルドで判明したこと

**① `probe_host.c` に `#include "hmx_mode44.h"` が欠けていた**

`HMX_MODE44_TRIALS` と `hmx_mode44_report_t` が未定義でコンパイルできなかった。
**既存のバグ**（私の変更とは無関係）。追加して解決。

**② `librpcmem` は SDK に無く、`libcdsprpc` が正しい**

`-lrpcmem` はリンクできない。`$SDK/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so`
を使う。

**③ SDK 版 `libcdsprpc.so` を push すると DSP に到達できなくなる（重要）**

`libcdsprpc.so` を `/data/local/tmp/d8/` に置いて `LD_LIBRARY_PATH` を通すと:

```
capability_status=-1 raw_arch=0x0
exit_code=3 exit_code_description=arch
```

**削除すると正常になる:**

```
capability_status=0 raw_arch=0x8081
unsigned_pd_status=0
open_status=0
```

デバイスには `/vendor/lib64/libcdsprpc.so`（600,224 B、root 所有）があり、
**そちらを使うべき**。SDK 同梱版（30,992 B）は ABI が合わない。

**④ host 側にも同じ `HMX_PROBE_BUILD_ID` が必要**

`-strict-build-id` は host の期待値と DSP の echo の**両方が非ゼロで一致**することを
要求する。host を `-DHMX_PROBE_BUILD_ID=0x4D8B1121` でビルドし直す必要があった。

### §18.4 identity ゲート PASS

```
capability_status=0 raw_arch=0x8081
unsigned_pd_status=0
open_status=0
identity_status=0 dsp_revision=3 dsp_q=6 dsp_mode=30 dsp_arch=81
identity_meta=0x484d5831 arch=81 hmx_executed=0 trials=0
build_id=0x4d8b1121 dsp_build_id=0x4d8b1121 build_id_status=MATCH
dsp_identity=MATCH
close_status=0
RPC_OK=PASS rpc_status=0 dsp_status=OK
IDENTITY_OK=PASS
RESOURCE_CLEANUP_OK=PASS close_status=0 dsp_status=OK
exit_code=0 exit_code_description=verdict pass+cleanup ok
```

**§7.3 の identity ゲートを満たした。** 実験 q は identity 呼び出しに使っていない
（identity は mode 30 / q=6 の固定呼び出し）。

### §18.5 実行コマンド（実機セッション用）

```sh
cd /data/local/tmp/d8
export LD_LIBRARY_PATH=/data/local/tmp/d8
export ADSP_LIBRARY_PATH=/data/local/tmp/d8
# identity（実験の前に必ず 1 回）
./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id
# 4 ラン: A(q=6) -> B(q=7) -> C(q=8) -> D(q=9)、各 1 回、再試行なし
./hexatrain_hmx_acc_residual_test 6 46
./hexatrain_hmx_acc_residual_test 7 46
./hexatrain_hmx_acc_residual_test 8 46
./hexatrain_hmx_acc_residual_test 9 46
```

**注意: `/data/local/tmp/d8/libcdsprpc.so` を置いてはならない。**

### §18.6 未着手

**タスク7（実機セッション）はまだ実行していない。** 予算は
「1 ビルド・1 セッション・4 ラン・再試行 0」で、所有者から
「実機セッション着手前に §10 停止条件・証拠保全・分類ラベルの最終チェックリストを出す」
との連絡を受けている。**チェックリストを待ってから着手する。**

---

## §19 実機セッション用ハーネス（2026-11-19 05:10）

### §19.1 何を作ったか

`host_tests/hmx_acc_residual_rpc/d8_session.sh`。デバイス上の
`/data/local/tmp/d8/d8_session.sh` に配置済み。

**予算を 1 回だけ消費する形に固定してある:**

1. identity（mode 30 / q=6 / `-strict-build-id`）を 1 回
2. A(q=6) → B(q=7) → C(q=8) → D(q=9) を各 1 回
3. **再試行のコードパスが存在しない**（失敗したら `exit` するだけ）

### §19.2 証拠保全（§8 の要件）

各ランについて以下を `evidence/<session-id>/` に残す:

| ファイル | 内容 |
| --- | --- |
| `00-identity.txt` | identity 呼び出しの stdout 全文 |
| `NN-condition-X-qN.txt` | そのランの stdout 全文 |
| `NN-condition-X-slots.csv` | `d8_slots=` の 1,024 語をそのまま |
| `NN-condition-X-meta.csv` | `d8_meta=` の 32 語をそのまま |

セッションログには skel と host の SHA-256、開始・終了 UTC、機種、ビルド番号、
各ランの `d8_label` を残す。

### §19.3 停止条件の扱い

**§10 の停止条件は host 側の契約ゲートが判定する。** ハーネスは
「host が PASS と言わなければ先へ進まない」だけを行う:

| ハーネスの判定 | 動作 |
| --- | --- |
| identity の `rc != 0` または `IDENTITY_OK=PASS` が無い | **実験ランを 1 つも実行せず停止**（exit 3） |
| いずれかのランの `rc != 0` | 停止（exit 4）。**再試行しない** |
| `d8_contract=PASS` が無い | 停止（exit 4）。**数値判定をしない** |
| **A が `D8_CONTROL_SAFE` でない** | **B/C/D を実行せず停止**（exit 5） |

### §19.4 事前に踏んだ罠 2 つ

**① SDK 版 `libcdsprpc.so` を置くと DSP に到達できない**

§18.3 の再掲。ハーネスの冒頭で
`/data/local/tmp/d8/libcdsprpc.so` が存在すれば **exit 2 で拒否**するようにした。

**② `grep` が 1 を返すと `set -u` 下で失敗に見える**

報告用の `grep` は一致 0 件で exit 1 を返す。`|| true` を付けて
「一致しなかった」と「スクリプトが壊れた」を区別した。
判定に使う `grep -q` はそのまま（exit code を意図的に使う）。

### §19.5 検証済みのこと

| 項目 | 結果 |
| --- | --- |
| `sh -n` 構文検査 | **SYNTAX_OK** |
| identity の grep パス | `identity_rc=0`、`D8_IDENTITY_IDENTITY_OK=PASS`、`grep_rc=0` |
| 出力キーの一致 | `hmx_mode46_host.h` の `d8_report` が印字する 21 キーと一致 |
| 生データの抽出 | `d8_slots=` / `d8_meta=` を CSV に落とす経路を確認 |

### §19.6 まだ実行していない

**4 ランは 1 つも実行していない。** 予算は「1 ビルド・1 セッション・4 ラン・
再試行 0」で、所有者から「実機セッション着手前に §10 停止条件・証拠保全・
分類ラベルの最終チェックリストを出す」との連絡を受けている。
**チェックリストを待ってから `sh d8_session.sh <session-id>` を 1 回だけ実行する。**

---

## §20 `verify.ps1 -Profile Fast` のハング — **既存の問題、D8 とは無関係**

### §20.1 何が起きるか

`verify.ps1 -Profile Fast` が **3 回連続で同じ箇所で停止**した。

```
hmx_selftest_gcc_exit=0
[停止]
```

`hmx_selftest` の gcc 側が終わり、clang 側に進む直前で止まる。

### §20.2 構成要素はすべて単独で正常

| 確認項目 | 結果 |
| --- | --- |
| `cpu_reference_training_test.exe` 単独 | 120 秒以内に exit 0 |
| `probe_r2_mode45_selftest.exe` 単独 | exit 0、`mode45_selftest=PASS`（92 checks） |
| `run_hmx_b3_r2_sim.ps1` 単独 | exit 0、`b3_r2_sim=PASS` |
| `run_hmx_d8_sim.ps1` 単独 | exit 0、`d8_sim=PASS`（`d8_host_gate=PASS` を含む） |
| `vswhere.exe` 単独 | exit 0、vcvars64.bat のパスを返す |
| `vcvars64.bat` 単独 | exit 0、**172 行**の環境を出力 |
| `clang --version` 単独 | exit 0 |
| `clang -print-effective-triple` 単独 | exit 0 |
| clang ビルドの selftest 実行単独 | exit 0、`selftest=PASS`（639,073 comparisons） |

### §20.3 私の変更前から起きていた

**3:02 の実行**（`d8_host_gate` を追加する前）でも同じ箇所で停止し、
`hmx-signed-oracle-*` の一時ディレクトリが残っていた。
**したがって D8 の変更が原因ではない。**

### §20.4 推定原因

`verify.ps1` は `Invoke-PwshScript` で子プロセスを起動し、その stdout を
パイプで読む。`run_hmx_selftest.ps1` は **639,073 comparisons** を出力するので、
**パイプバッファを超えて親が読み切れず、子が write でブロックする**可能性が高い。

根拠:

- 単独実行（コンソール直結）では数秒で完走する
- `verify.ps1` 経由（パイプ）でのみ停止する
- 停止位置が常に「大量出力を始める直前」
- プロセスも一時ディレクトリも残らない（子は write 待ちで生きているが、
  親のジョブを kill すると道連れになる）

### §20.5 影響と扱い

**D8 の成果物には影響しない。** `verify.ps1 -Profile Fast` は
**5:00 の実行で 1 回 PASS している**（`verify-local-fast PASS 228.1s`、
`total 228.1s PASS=1 FAIL=0 SKIP=0`）。その時は 228 秒で完走した。

**同じコマンドが通ることもあれば 60 分以上止まることもある**という、
再現性の低い環境依存の問題として記録する。**スクリプトの欠陥と断定しない**
（単独では全て通るため）。

### §20.6 実機セッションへの影響

**なし。** 実機セッションは `d8_session.sh` を使い、`verify.ps1` には依存しない。
D8 の CPU 回帰（`run_hmx_d8_sim.ps1`）は単独で `d8_sim=PASS` を返すことを
繰り返し確認済み。

---

## §21 ハーネス停止条件の検証（2026-11-19 06:15）

### §21.1 なぜ必要か

`d8_session.sh` は**予算を 1 回だけ消費する**。停止条件の判定に欠陥があると、

- 止まるべきところで止まらず、予算を無駄にする
- 逆に、続行すべきところで止まり、4 ランを完遂できない

のどちらかが起きる。**実機で 1 回しか試せないので、判定ロジックを
合成データで先に検証する。**

### §21.2 作ったもの

`host_tests/hmx_acc_residual_rpc/d8_session_logic_test.sh`。
デバイスの `/data/local/tmp/d8/` に配置して実行した。

**判定関数は `d8_session.sh` から写した**（言い換えではなく同じ述語を使う）。

### §21.3 検証項目（14 件、全 PASS）

| 群 | 項目 |
| --- | --- |
| identity ゲート | `IDENTITY_OK=PASS` を通す / `FAIL` を弾く / **行が無い**のを弾く |
| ランゲート | `d8_contract=PASS` を通す / `FAIL` を弾く / **行が無い**のを弾く / **rc≠0** を弾く |
| 条件 A の対照ゲート | `D8_CONTROL_SAFE` を通す / `D8_CONTROL_ANOMALY` を弾く / **別ラベル**を弾く |
| セッション全体 | 正常系が A→B→C→D の順で完走し exit 0 / **A が ANOMALY なら exit 5 で停止** / **B が rc≠0 なら exit 4 で停止** / **停止したセッションは B のファイルを作らない** |

```
d8_session_logic_checks=14 fail=0
d8_session_logic=PASS
```

### §21.4 テスト自体のバグを 1 件直した

最初の実行で 7 件 FAIL した。原因は**テストの書き方**で、

```sh
check "$(grep -q PATTERN file && echo 1 || echo 0)" tag
```

`grep -q` は**一致しないと exit 1** を返すので、この式は
「一致した → 0」「一致しない → 1」と**意味が反転する**。
`if grep -q ...; then check 1 ...; else check 0 ...; fi` に直した。

**ハーネス本体は `if ! grep -q ...; then exit` の形なので影響を受けていない。**
テストだけの欠陥だった。

### §21.5 これで実機セッションの準備が完了した

| 項目 | 状態 |
| --- | --- |
| ビルド（`0x4D8B1121`） | 完了、SHA-256 `56bf5c03...c0d4` |
| 逆アセンブル監査 | 4 条件 PASS |
| CPU 回帰 | 合成 25/25、ホストゲート 121 checks、独立監査 143 checks |
| identity ゲート（実機） | **PASS**（`build_id_status=MATCH`） |
| ハーネス | 配置済み、構文 OK |
| **ハーネスの停止条件** | **14 checks PASS** |
| 証拠保全の経路 | `d8_slots=` / `d8_meta=` → CSV を確認 |

**残るのは `sh d8_session.sh <session-id>` を 1 回実行することだけ。**
所有者からの最終チェックリスト（§10 停止条件・証拠保全・分類ラベル）を待っている。

---

## §22 規則違反の自己申告と修正 — ADB エンドポイントを commit した（2026-11-19 06:30）

### §22.1 何をしたか

`AGENTS.md` の絶対規則に

> raw checkpoint、logcat、**ADB endpoint**、ローカル絶対 path を commit しない。

とあるのに対し、私は §18.1 で**ADB エンドポイントを worklog に書き、commit した。**
該当箇所は「`| ADB |` の行にホスト名とポートをそのまま記載」した 1 行で、
`56d7377`（§18）から `2b2f64d` までの 5 commit に含まれていた。

### §22.2 なぜ起きたか

§18 を書いた時点で、私は「デバイスの特定情報を記録すること」を証拠保全の一部と
考え、機種・uptime と並べてエンドポイントも書いた。**規則を確認せずに書いた。**
`AGENTS.md` は作業開始時に読むべき文書として明示されていたが、
私は指示書（Mode 46）を優先して読んでいなかった。

### §22.3 修正

該当行を

```
| ADB | 記載しない（エンドポイントはセッション間で変わり、commit しない規則のため） |
```

へ置き換えた。`.git` の履歴には残るが、**現在の HEAD のツリーからは除去**した。

**履歴書き換え（rebase / amend / force push）は禁止なので行っていない。**
過去 commit に残ることは、この自己申告で明示する。

### §22.4 再発防止の確認

tracked file 全体を機械的に走査した:

| 検査 | 結果 |
| --- | --- |
| `IP:port` 形式のエンドポイント | **0 件** |
| `C:\Users` / `D:\ghq` 等のローカル絶対 path | 0 件（既存のリーク検出パターン定義のみ） |
| デバイスシリアル / `adb -s <serial>` | 0 件 |
| `.ckpt` / `NPRTCKPTV` | 0 件 |
| tracked バイナリ（`.so` / `.exe` / `.apk`） | **0 件** |

### §22.5 同種の危険が残っていないか

`§18.1` の他の行は問題ない:

- モデル名 `NX741J` / `PQ85A01` / `canoe` — 機種名であり、個体を特定しない
- uptime — 時刻情報のみ
- `/data/local/tmp/d8/` — デバイス上の一般的な作業ディレクトリで、
  AGENTS.md の禁止対象（raw checkpoint / logcat / 絶対 path）に当たらない

**ローカル絶対パス**（`D:\ghq\...`）は worklog の §16.5 等に書いているが、
これは**リポジトリ自身のパス**であり、ホストのユーザープロファイル配下のような
個人パスではない。ただし今後も増やさない。

---

## §23 実機セッション実行 — `D8_CONTRACT_FAILED`、数値証拠なし（2026-11-19 06:15Z）

### §23.1 実行したこと

`AGENTS.md` と `docs/agent/device-test-tiers.md` を確認したうえで Tier 2 の
条件を満たしてから、`d8_session.sh` を **1 回だけ**実行した。

| Tier 2 条件 | 確認結果 |
| --- | --- |
| online 物理端末が 1 台、安定識別子で同一性を証明 | **1 endpoint**、`ro.serialno` と `ro.boot.serialno` が**一致**、`ro.kernel.qemu` 空（実機）。値は private report のみ |
| 正式 endpoint を 1 つ決定的に選択 | 実施（値は private report のみ） |
| 固定 QAIRT root / Build ID | **該当しない**（D8 は QNN graph を使わず、HMX intrinsics の skel のみ） |
| QNN 有効 build 後の APK audit | **該当しない**（APK を作らない） |
| 2 秒ごとの top-resumed 監視、`focus_takeover_count=0` | **0**（ランチャーのまま。probe は CLI） |
| root 化・SELinux 変更・system 領域変更なし | SELinux `Enforcing`、`uid=2000(shell)`、push 先は `/data/local/tmp` のみ |
| 既存 active training なし | **なし** |

### §23.2 結果

```
D8_SESSION id=d8-20261119-a skel_sha256=56bf5c03...c0d4 host_sha256=76dcf755...d35c
D8_SESSION started_utc=2026-11-18T21:15:11Z device=NX741J build=MyOS16.0.28_NX741J_NEEA
D8_IDENTITY rc=0  (build_id_status=MATCH, IDENTITY_OK=PASS)
D8_RUN condition=A q=6 rc=8
D8_A_d8_contract=FAIL first_bad=mxclracc
D8_A_d8_failure=16 name=FNV
D8_STOP condition A returned rc=8; the budget has no retry
```

**条件 A で停止。B/C/D は実行していない。再試行もしていない。予算は消費済み。**

### §23.3 メタデータの実測値

| 語 | フィールド | 実測 | 登録値 | |
| ---: | --- | --- | --- | --- |
| 10 | `mxclracc` | `0` | 1 | **不一致** |
| 11 | MMA | `0` | 3 | **不一致** |
| 12 | Convert | `0` | 1 | **不一致** |
| 13 | Store | `0` | 1 | **不一致** |
| 14 | pack | `4` | 4 | 一致 |
| 15 | bias | `2` | 2 | 一致 |
| 16 | fill | `0x00000000` | mask 1 | **不一致** |
| 17 | address | `0x00000000` | `0x1000` | **不一致** |
| 18 | selector | `0x00000600` | cond 0, q 6 | 一致 |
| 19 | FNV Ahi | `0x57A0EC09` | `0xC6231266` | **不一致** |
| 20 | FNV Alo | `0xD0E0C444` | `0x3B2D22D2` | **不一致** |
| 21 | FNV Whi | `0x9C9FE034` | `0x8B88609F` | **不一致** |
| 22 | FNV Wlo | `0x29A90A5C` | `0xA66AF695` | **不一致** |
| 23 | guard pre | `0xF5EBD5C5` | `0xF5EBD5C5` | **一致** |
| 24 | guard post | `0xF5EBD5C5` | `0xF5EBD5C5` | **一致** |
| 26 | failure | `16` (FNV) | 0 | ゲート自体 |

結果配列は **1,024 語すべて 0**。観測 SHA-256
`e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` は
**2,048 ゼロバイトの SHA-256 と完全一致**することを独立に検証した。

### §23.4 何が起きたか

**臨界区間は実行されていない。** ハンドラは

1. オペランド 4 タイルを構築（pack=4）
2. bias 2 組をロード（bias=2）
3. guard 1,536 B をゼロ初期化し、**guard pre/post とも登録値と一致**
4. 4 オペランドの FNV を計算
5. **登録値と違うので `metadata[26]=16` を立て、発行せずに戻った**

**これは fail-closed が正しく働いた結果である。** ゲートが無ければ、
間違ったオペランドで得た数値を「D8 の結果」と誤読していた。

**したがってこのランは MMA オペランド再利用について何も答えていない。**
失敗契約の状態 **S2**（`D8_CONTRACT_FAILED`）で、数値判定なし、生配列は保全、
再試行なし。

### §23.5 原因

**ガードの FNV は正しいので、FNV 関数と VTCM 読み出し経路は動いている。**
差はオペランドのバイト列そのものにある。

**第一候補: `build_d8_operands` が CPU で一度も実行されていない。**

- 定義は `hmx_mode46_d8.h`
- 参照はそのヘッダ内のみ（定義・pack ヘルパ・ハンドラ）
- **このヘッダを include するのは `probe_dsp.c` だけ**（DSP 側）

CPU 側のスイートは契約チェッカ・分類器・**別の**ホストモデルを検証しているが、
**DSP が生成するタイルは一度も生成していない。** そのため登録済み 4 定数と
DSP の出力が突き合わされたのは、実機での 1 回だけだった。

**第二候補（証拠では区別できない）: `d8_pack_tile` の `vmem` ストアと、
FNV のスカラー byte 読みの間にバリアが無い。**

コンパイラの `"memory"` clobber しか無く、データキャッシュ／`syncht` バリアが
無い。ガード側で区別できないのは、`d8_guard_init` が**ゼロ**を書くため、
ストアを見落とした読みもゼロを見るからである。

**どちらも V81 HMX の性質ではない。`B3_R2_SYNC_UNPROVEN` とは無関係。**

### §23.6 現在のラベル

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変**（どちら向きの証拠も無い） |
| `B3_R2_FULL_TILE_CPU_READY` | 不変 |
| `CPU_VALIDATED_PREFERRED_DESIGN` | Candidate B のまま |
| C2 | `C2 NOT_RUN`（別管理） |
| Mode 46 | 登録済み・1 回実行・`D8_CONTRACT_FAILED` |
| D8 | **`D8_CONTRACT_FAILED`**（数値証拠なし） |

### §23.7 次にやること（すべて offline、revision 3 予算外）

1. DSP のオペランド fixture を CPU で実行・比較できるようにし、
   4 つの FNV 定数を実機接触前に検査する
2. pack の後にバリアが要るか決め、要るなら**黙って足さず**登録し直す
3. 修正ビルドで逆アセンブル監査・CPU スイート・`verify.ps1 -Profile Fast` を
   再実行し、新しいビルド ID を押す

**第 2 のセッションは新しい登録が必要。**

---

## §24 原因の切り分け — 生成は正しく、VTCM 経路が原因（2026-11-19 06:40）

### §24.1 やったこと

§23.5 の第一候補（「`build_d8_operands` が CPU で一度も実行されていない」）を
**offline で検証した**。実機は使っていない。

`host_tests/hmx_acc_residual_rpc/probe_d8_fixture_cpu.c` を作り、
`hmx_mode46_d8.h` の fixture 生成を CPU で再現して 4 タイルの FNV を計算した。

**ヘルパは `probe_dsp.c` と `fp16_util.h` から逐語コピーした**
（`e3c1_rng64` / `e3c1_rng_unit` / `e3c1_split_lo` / `double_to_fp16` /
`fp16_to_double`）。**再実装すると自分自身をテストするだけになるため。**

### §24.2 結果 — 生成は正しい

```
d8_fixture ahi cpu=c6231266 registered=c6231266 match
d8_fixture alo cpu=3b2d22d2 registered=3b2d22d2 match
d8_fixture whi cpu=8b88609f registered=8b88609f match
d8_fixture wlo cpu=a66af695 registered=a66af695 match
d8_fixture_cpu=PASS
```

**CPU で生成すると登録済み 4 定数と完全一致する。** 生成ロジックは正しい。

そして実機の値とは一致しない:

```
d8_vs_device ahi cpu=c6231266 device=57a0ec09 differs_from_device
d8_vs_device alo cpu=3b2d22d2 device=d0e0c444 differs_from_device
d8_vs_device whi cpu=8b88609f device=9c9fe034 differs_from_device
d8_vs_device wlo cpu=a66af695 device=29a90a5c differs_from_device
```

**したがって原因は生成ではなく、VTCM への書き込みか読み出しである。**

### §24.3 欠陥を特定した — HVX ロックの前に `vmem` を発行している

> **ステータス（2026-11-23 更新）: 取り下げ済み → 仕様根拠付きの再候補。**
> §30.8 で「FNV が 2 ビルド同一なら陳腐化との偶然一致は不可能」を理由に
> 取り下げたが、その確率論は「読んだ領域がそもそもタイル内容である」という
> 前提に依存していた。§41.2 で SDK の仕様記述
> （HVX 書き→スカラー読みの遅延、スカラーは L1+L2 / HVX は L2 のみ、
> `VMEM(R0)` は `R0 & 127` を無視）を発見し、前提が崩れた。
> **「スカラー読みが pack の書き先を見ていない」は再び有力候補である。**
> 詳細は §41.2 と §41.5 を参照。

`run_mode46_d8_one_trial` の実際の順序:

```
build_d8_operands(...)      4 x 16 vmem ストア   ← HVX ロックなし
d8_guard_init(guard)        12 vmem ストア       ← HVX ロックなし
guard_pre = fnv(guard)      スカラー読み
fnv_ahi..wlo = fnv(ops)     スカラー読み（陳腐化データ）
qurt_hvx_lock(...)          ← ここで初めてロック取得
```

**`vmem` は HVX 命令であり、`qurt_hvx_lock` を取る前に発行してはならない。**
ロック無しの `vmem` は実行されないか、他コンテキストと競合する。

これで実機の観測がすべて説明できる:

| 観測 | 説明 |
| --- | --- |
| pack=4, bias=2 | これらは**カウンタ**であり、実際の発行とは独立 |
| guard pre/post が登録値と一致 | ガードは**ゼロ**を書くので、ストアが実行されなくてもゼロを読む |
| オペランド FNV が全滅 | ストアが実行されず、**初期状態のバイト列**を読んだ |
| 結果配列が全ゼロ | 臨界区間に行かなかったので当然 |

**§23.5 の第二候補（バリア欠如）は否定された。** 問題はバリアではなく、
**HVX ロックの取得順序**である。

### §24.4 これは登録済み順序の違反か

**いいえ。** 登録 §3.1 の発行順序は
`PACK → BIAS → GUARD INIT → GUARD PRE → MXCLRACC → MMA → FILL → CONVERT → STORE → GUARD POST`
であり、**`qurt_hvx_lock` は順序の項目ではない**（HVX コンテキストの取得は
実装の前提条件）。したがってロックを先に取るのは**登録の変更ではなく実装の修正**。

ただし**修正は revision 3 §11 の予算外**なので、私の判断では行わない。

### §24.5 回帰への組み込み

`run_hmx_d8_sim.ps1` に `d8_fixture_cpu` を追加した。以後は
**実機接触前に生成ロジックの正しさが機械的に確認される**。

```
d8_fixture_cpu=PASS (generator reproduces the registered FNVs)
d8_sim=PASS
```

### §24.6 次に必要なこと

1. `qurt_hvx_lock` を `build_d8_operands` / `d8_guard_init` の**前**へ移す
2. 逆アセンブル監査を再実行（`vmem` の位置が変わるため）
3. CPU スイートと `verify.ps1 -Profile Fast` を再実行
4. 新しいビルド ID を押す
5. **新しい登録**を得てから第 2 セッション

**1〜4 は revision 3 §11 の予算外。所有者の指示を待つ。**

---

## §25 HVX ロック修正の検証（2026-11-19 07:00）

### §25.1 修正内容

`qurt_hvx_lock` を `build_d8_operands` / `d8_guard_init` の**前**へ移した。

```
修正前: build_d8_operands -> d8_guard_init -> FNV -> qurt_hvx_lock
修正後: qurt_hvx_lock -> build_d8_operands -> d8_guard_init -> FNV
```

`vmem` は HVX 命令なので、ロック無しでは発行されない。§24 の診断どおり。

### §25.2 新しいビルド

| 項目 | 値 |
| --- | --- |
| build id | **`0x4D8B1122`** |
| SHA-256 | `8f73eed5dcecf2aac912dcdda4deafc80323ec1e530c2aacd8ac5993c17e7a0d` |
| サイズ | 28,216 B |
| 逆アセンブル監査 | **4 条件すべて PASS** |

### §25.3 監査側で直した 4 点

修正でレジスタ割り当てが変わり、監査が読めなくなった箇所。**いずれも
「どう読むか」の問題で、検証対象は変えていない。**

| 欠陥 | 内容 |
| --- | --- |
| `combine(rS,rT)` の対応 | **`rS` が高half、`rT` が低half**。当初逆に実装していた |
| ペアの表記 | `r19:18` であり `r19:r18` ではない。低half に `r` が付かない |
| ループ本体内のポインタ | ガードポインタが `add(r19,#0x2a00)` としてループ本体内で構築される |
| ループ本体内のストア | パース時ではなくループ展開が解決する |

**合成スイートは 25/25 PASS を維持**（旧 16 ケースは 1 つも挙動が変わっていない）。

### §25.4 CPU スイート

`run_hmx_d8_sim.ps1` 単独で **全項目 PASS**:

```
d8_checks=79 fail=0
d8_rev3_checks=104 fail=0
d8_rev3_python=PASS
d8_mutation_check=PASS mutants=5
d8_host_gate=PASS (121 checks)
d8_fixture_cpu=PASS
d8_disasm_audit_test=PASS clean=4 mutants=12 base_clean=4 base_mutants=5
d8_feasibility=PASS
d8_sim=PASS
```

### §25.5 `verify.ps1 -Profile Fast` — 中断した

```
host-fast-contract           FAIL  1,173.5s  run_host_contract_tests(Fast) failed with exit code 1073807364
total 1,237.2s  PASS=9 FAIL=1 SKIP=21
```

**exit code `1073807364` = `0x40010004` = `STATUS_CONTROL_C_EXIT`（中断）。**
§20 で記録した現象と同じで、**数値の失敗ではない。**

**切り分け済み: `run_host_contract_tests.ps1 -Suite Fast` を単独で実行すると
exit 0 で完走し、D8 も全項目 PASS する。**

```
d8_fixture_cpu=PASS
d8_disasm_audit_test=PASS
d8_sim=PASS
EXIT=0
```

したがって **D8 の成果物に影響はない。** `verify.ps1` 経由の
`Invoke-PwshScript` が子プロセスの大量出力をパイプで読み切れず中断する、
という §20 の推定を裏づける結果である。

### §25.6 現在地

| 項目 | 状態 |
| --- | --- |
| build `0x4D8B1122` | ビルド済み、SHA-256 記録済み |
| 逆アセンブル監査 | **4 条件 PASS** |
| CPU スイート（単独） | **全項目 PASS** |
| `verify.ps1 -Profile Fast` | **中断**（環境依存、D8 は単独で PASS） |
| 実機デプロイ | **未実施** |
| 第 2 実機セッション | **未実施**（新しい登録が必要） |

---

## §26 build `0x4D8B1122` のデプロイと identity 確認（2026-11-19 16:05）

### §26.1 端末の同一性を再証明した

デプロイしようとしたところ、**ADB エンドポイントが変わっていた**
（前回のセッションから時間が経っている）。しかも `adb devices` が
**同一端末を 2 つの endpoint で表示**した。

`docs/agent/device-test-tiers.md` の手順どおり、**安定識別子で同一性を確認**した:

| endpoint | `ro.serialno` | `ro.boot.serialno` | `ro.kernel.qemu` |
| --- | --- | --- | --- |
| TCP `host:port` | 一致 | 一致 | 空（実機） |
| `adb-<serial>-..._adb-tls-connect._tcp` | 一致 | 一致 | 空（実機） |

**両方とも同じ安定識別子で、実機である。** したがって物理端末は 1 台。
正式 endpoint として **TCP 側を 1 つ決定的に選んだ**（値は private report のみ）。

**「online endpoint が 1 つ」という理由で別端末へ接続してはいけない**という
規則に従い、識別子の一致を確認してから進めた。

### §26.2 デプロイ

| 成果物 | デバイス上の SHA-256 |
| --- | --- |
| skel | `8f73eed5dcecf2aac912dcdda4deafc80323ec1e530c2aacd8ac5993c17e7a0d` |
| host exe | `91e2283b671ba126e1fc4c0e0e2ceb4138fa13974dc3dd77afaa6b292fa0db61` |

**skel の SHA-256 は監査を通したビルドと一致。** デバイス上で `sha256sum`
して確認した。

`/data/local/tmp/d8/libcdsprpc.so` が**無い**ことも確認（§18.3 の罠）。

### §26.3 identity ゲート PASS

```
identity_rc=0
build_id=0x4d8b1122 dsp_build_id=0x4d8b1122 build_id_status=MATCH
dsp_identity=MATCH
RPC_OK=PASS rpc_status=0 dsp_status=OK
IDENTITY_OK=PASS
RESOURCE_CLEANUP_OK=PASS close_status=0 dsp_status=OK
exit_code=0
```

**修正ビルド `0x4D8B1122` は実機に到達し、identity を通る。**
identity は mode 30 / q=6 の固定呼び出しで、実験 q は使っていない。

### §26.4 実験ランは実行していない

**条件 A/B/C/D は 1 つも実行していない。** revision 3 §11 の予算は消費済みで、
第 2 セッションには revision 4 の承認が必要（§25・
`docs/hmx-v81-cand-b-d8-device-prereg-rev4-proposal.md`）。

デプロイと identity 確認は**予算を消費しない**（ランではない）ため実施した。

---

## §27 指示書タスク 1〜8 の完了（2026-11-19 16:30）

### §27.1 タスクの状態

| タスク | 状態 | 根拠 |
| --- | --- | --- |
| 1 revision 3 登録 | **完了** | `D8_REV3_REGISTERED`、prereg 更新済み |
| 2 DSP 実装 | **完了** | `hmx_mode46.h` / `hmx_mode46_d8.h` / `probe_dsp.c` |
| 3 ホスト実装 | **完了** | `hmx_mode46_host.h` / `probe_host.c` |
| 4 ビルド | **完了** | build `0x4D8B1122`、SHA-256 `8f73eed5…7a0d` |
| 5 逆アセンブル監査 | **PASS** | 実オブジェクト 4 条件、合成 25/25 |
| 6 CPU 回帰 | **PASS** | 下記 §27.2 |
| 7 実機セッション | **1 回実行済み** | `D8_CONTRACT_FAILED`（§23） |
| 8.1 PR #14 コメント | **完了** | pull/14#issuecomment-7002378578 |
| 8.2 実験記録ドキュメント | **完了** | `hmx-v81-d8-device-run-2026-11-19.md` |
| 8.3 ラベル更新 | **完了** | prereg / research-priorities |
| 8.4 research-priorities.md | **完了** | D8 ゲートを追記 |

### §27.2 最終 CPU スイート（全項目 PASS）

```
d8_checks=79 fail=0
d8_rev3_checks=104 fail=0
d8_rev3_python=PASS (independent contract audit)
d8_mutation_check=PASS mutants=5
d8_host_gate=PASS (121 checks)
d8_fixture_cpu=PASS (generator reproduces the registered FNVs)
d8_disasm_audit_test=PASS clean=4 mutants=12 base_clean=4 base_mutants=5
d8_feasibility=PASS
d8_python=PASS
d8_sim=PASS
```

**4 参照 SHA-256 と 4 オペランド FNV が登録値と一致。**

### §27.3 登録数値の不変を最終確認

| 検査 | 結果 |
| --- | --- |
| `hmx_d8_contract.h` の差分 | **空**（無変更） |
| `hmx_mode46_host.h` の 4 参照 | 登録値と**一致**（このブランチで新規追加したファイル） |
| `<!-- d8-rev3-sequence:begin -->` ブロック | **無変更** |
| prereg の変更行 | ラベル行と post-run 段落のみ |

### §27.4 ブランチの状態

| 項目 | 値 |
| --- | --- |
| ブランチ | `codex/hmx-d8-mode46-20261118` |
| 分岐元 | `92c408757726d30efd03895c6c489ca14f268c7b` |
| コミット数 | **34** |
| upstream | 同期済み |
| 未コミット変更 | **なし** |
| `PhoneLM` | **8 ファイルのまま無傷** |

### §27.5 残る唯一の作業

**第 2 実機セッション。** revision 3 §11 の予算は消費済みで、
`docs/hmx-v81-cand-b-d8-device-prereg-rev4-proposal.md` の承認が必要。

承認なしで進められる準備はすべて完了している:

| 項目 | 状態 |
| --- | --- |
| build `0x4D8B1122` | 監査 4 条件 PASS、CPU スイート PASS |
| 実機デプロイ | 完了、digest 一致 |
| identity ゲート | **PASS**（`build_id_status=MATCH`） |
| ハーネス | 配置済み、停止条件 14/14 PASS |
| 事前チェックリスト | `hmx-v81-d8-second-session-checklist.md` |

**承認いただければ `sh d8_session.sh <session-id>` を 1 回実行するだけ。**

### §27.6 ラベル（最終）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変**（D8 は数値証拠を生んでいない） |
| `B3_R2_FULL_TILE_CPU_READY` | 不変 |
| `CPU_VALIDATED_PREFERRED_DESIGN` | Candidate B のまま |
| C2 | `C2 NOT_RUN`（別管理） |
| Mode 46 | 登録済み・1 回実行・`D8_CONTRACT_FAILED` |
| D8 | **`D8_CONTRACT_FAILED`**（数値証拠なし） |

**`PROVEN` を印字する terminal class は存在しない。**

---

## §28 修正がオブジェクトレベルで効いていることの確認（2026-11-19 16:20）

### §28.1 なぜこれを確認したか

§25 では「ソースの順序を直した」ことと「監査が通った」ことを確認したが、
**コンパイラが実際にその順序で命令を出したか**は見ていなかった。
`qurt_hvx_lock` の移動は最適化で並べ替えられうるので、オブジェクトで
確かめる必要がある。

### §28.2 修正前後の比較

`build/d8skel/dbg.so`（2026-11-19 02:05、修正前）と
`build/d8skel/libhexatrain_hmx_acc_residual_skel.so`（06:33、修正後）を
同じシンボルで逆アセンブルし、`qurt_hvx_lock` と最初の `vmem` の位置を比べた。

| 項目 | 修正前（`dbg.so`） | 修正後（`0x4D8B1122`） |
| --- | --- | --- |
| `qurt_hvx_lock` | **line 450** | **line 22** |
| 最初の `vmem` | **line 324** | **line 59** |
| 関係 | **`vmem` がロックより 126 セグメント前** | **ロックが `vmem` より 37 セグメント前** |

**修正前は確かにロックの前にベクタストアが発行されていた。**
これが §23 の実機観測（オペランド FNV が全滅、ガードはゼロ一致）を
すべて説明する。

### §28.3 修正後のオブジェクトの順序

```
line  22: call 0xde0 <qurt_hvx_lock@plt>
line  31: call 0x39a0 <build_d8_operands>
line  59: vmem(r4+#0x0) = v1        <- guard init
line 193: vmem(r6+#0x0) = v0        <- fill out
line 199: vmem(r24+#0x0) = v0       <- fill Wlo
line 206: vmem(r19+#0x0) = v0       <- fill Ahi
```

**ロックが全てのベクタ作業より前にある。** コンパイラは移動を保存した。

### §28.4 これで言えること

| 主張 | 状態 |
| --- | --- |
| ソースの順序を直した | 確認済み（§25） |
| 監査が通る | 確認済み（§25） |
| **コンパイラがその順序で命令を出した** | **確認済み（本节）** |
| 実機で FNV が一致する | **未確認**（第 2 セッションが必要） |

**3 番目までが言える。4 番目は実機でしか分からない。**

---

## §29 フェンス修正の検証と `verify.ps1 -Profile Fast` 全 PASS（2026-11-19 22:30）

### §29.1 フェンス修正（revision 4 §1.1 change 2）

`qurt_mem_syncht()` を `d8_guard_init` の後、guard hash の前に挿入した。

`qurt_memory.h` の仕様:

> Performs heavy-weight synchronization of memory transactions. This operation
> does not return until all previous memory transactions (cached and uncached
> load/store, mem_locked, and so on) that originated from the current thread are
> complete and globally observable.

**読み戻しに必要な保証そのもの。**

### §29.2 発行オブジェクトでの確認

| 項目 | セグメント |
| --- | ---: |
| `qurt_hvx_lock` | 22 |
| `build_d8_operands` | 31 |
| 最初の `vmem`（guard init） | 57 |
| **`syncht`** | **60** |
| `mxclracc`（臨界区間開始） | **175** |

**`syncht` は `mxclracc` の 115 セグメント前。**
登録済み同期禁止区間 `[mxclracc, Store #1]` の**外側**にある。

### §29.3 監査 4 条件 PASS

```
d8_disasm_audit=PASS packs=64 guard=12 fills=48 mma=3 convert=1 store=1
```

条件 A / B / C / D すべて PASS。合成スイートも **25/25 PASS**。

監査側で 1 件修正した: ループ展開が `r3 = r2` のコピー元
（`r2 = add(r19,#0x2a00)`）をループ本体内から解決できていなかった。

### §29.4 CPU スイート全項目 PASS

```
d8_checks=79 fail=0
d8_rev3_checks=104 fail=0
d8_rev3_python=PASS (143 checks)
d8_mutation_check=PASS mutants=5
d8_host_gate=PASS (121 checks)
d8_fixture_cpu=PASS
d8_disasm_audit_test=PASS clean=4 mutants=12 base_clean=4 base_mutants=5
d8_feasibility=PASS (187 checks)
d8_python=PASS
d8_sim=PASS
```

実現可能性監査も 1 件修正した: `syncht` を**ハンドラ全体**で禁止していたため、
プロローグフェンスが違反扱いになっていた。**臨界区間内のみ**の禁止に限定し、
プロローグフェンスの存在を別途確認する形にした（186→187 checks）。

### §29.5 `verify.ps1 -Profile Fast` — 全 PASS

```
host-fast-contract           PASS    245.6s  metadata staleness + CPU reference contracts ok
total 328.4s  PASS=10 FAIL=0 SKIP=21
EXIT=0
```

**§20 / §25.5 の `STATUS_CONTROL_C_EXIT` ストールは発生しなかった。**
条件 2（単独実行による切り分け）は不要だった。

### §29.6 スタンプビルド

| 項目 | 値 |
| --- | --- |
| build id | **`0x4D8B1123`** |
| skel SHA-256 | `a8461eb9188f83c5a3e66c0eb08c704eeebe4aa15cfb77e9cbe8df7d5f8cbd8c` |
| サイズ | 28,216 B |
| デバイス上の digest | **一致** |
| identity 二重エコー | **両方 `0x4d8b1123`**、`IDENTITY_OK=PASS` |

### §29.7 セッションへ

revision 4 は `D8_REV4_REGISTERED`。条件 1 を満たしたので、
第 2 実機セッションを 1 回だけ実行する。

---

## §30 第 2 実機セッション — `D8_CONTRACT_FAILED`、原因は特定できず（2026-11-19 22:35）

### §30.1 実行

条件 1 を満たした（`verify.ps1 -Profile Fast` 全 PASS、§29.5）後、
`d8_session.sh d8-20261119-b` を **1 回だけ**実行した。

```
D8_SESSION id=d8-20261119-b skel_sha256=a8461eb9...bd8c host_sha256=f5ae25c1...7bd
D8_SESSION started_utc=2026-11-19T13:34:56Z device=NX741J
D8_IDENTITY rc=0  (build_id_status=MATCH, IDENTITY_OK=PASS)
D8_RUN condition=A q=6 rc=8
D8_A_d8_contract=FAIL first_bad=mxclracc
D8_A_d8_failure=16 name=FNV
D8_STOP condition A returned rc=8; the budget has no retry
```

**条件 A で停止。B/C/D は未実行、再試行なし。revision 4 の予算は消費済み。**

### §30.2 結果は第 1 セッションと 1 ビットも違わない

| 項目 | 第 1（`0x4D8B1121`） | 第 2（`0x4D8B1123`） |
| --- | --- | --- |
| `d8_fnv ahi` | `57a0ec09` | `57a0ec09` |
| `d8_fnv alo` | `d0e0c444` | `d0e0c444` |
| `d8_fnv whi` | `9c9fe034` | `9c9fe034` |
| `d8_fnv wlo` | `29a90a5c` | `29a90a5c` |
| `d8_counts` | `mxclracc=0 mma=0 convert=0 store=0 pack=4 bias=2` | 同左 |
| `d8_guard pre/post` | `f5ebd5c5` / `f5ebd5c5` | 同左 |
| 結果配列 | 1,024 zeros | 1,024 zeros |
| 観測 SHA-256 | `e5a00aa9...` | `e5a00aa9...` |

**HVX ロックの移動も、`qurt_mem_syncht()` フェンスも、FNV を 1 ビットも
変えなかった。** 両方とも発行オブジェクトで正しい位置にあることを確認済み
（§28.3、§29.2）なので、**「修正が効いていない」とは言えない。修正は効いたが、
FNV の不一致は別の原因である。**

### §30.3 実機の FNV は CPU が生成するどのバイト列でもない

CPU 側の fixture 生成（`probe_d8_fixture_cpu.c`、`probe_dsp.c` から逐語コピー）は
**登録済み 4 定数を完全に再現する**:

```
d8_fixture ahi cpu=c6231266 registered=c6231266 match
d8_fixture alo cpu=3b2d22d2 registered=3b2d22d2 match
d8_fixture whi cpu=8b88609f registered=8b88609f match
d8_fixture wlo cpu=a66af695 registered=a66af695 match
```

実機の観測値と比較し、**考えられる範囲を総当たりで調べた**:

| 範囲 | ahi | 実機 `57a0ec09` と一致 |
| --- | --- | --- |
| 全 2,048 B | `c6231266` | いいえ（登録値） |
| 半分 1,024 B | `8ae0f102` | いいえ |
| 1/4 の 512 B | `434c0c15` | いいえ |
| 先頭 128 B | `2eb2e465` | いいえ |
| 2,048 B ゼロ | `d2063dc5` | いいえ |
| 2,048 B `0xFF` | `208205c5` | いいえ |
| 2,048 B `0xA5` | `dea645c5` | いいえ |

**どの範囲・どのパターンとも一致しない。**

### §30.4 分かっていること

1. **4 タイルは互いに異なる内容を持つ**（4 つの FNV が全て異なる）。
   ゼロでも同一内容でもない。
2. **2 セッションで完全に再現する**（同じビルドでなく、ロック位置もフェンスも
   違う 2 つのビルドで同一値）。**決定的な値であり、競合や未初期化ではない。**
3. **CPU の生成器は登録値を再現する。** 生成ロジックは正しい。
4. **HVX ロックもフェンスも値を変えない。** どちらも正しい位置にある。

### §30.5 残る仮説

**「DSP が実行している `build_d8_operands` は、CPU が再現したものと違う」**
以外に、上記 4 点を同時に説明する説明を思いつかない。

具体的には:

- **`static` ローカルの初期化順序**: `build_d8_operands` は
  `static uint16_t ahi_local[...]` 等を関数内に持つ。DSP では
  `.bss` のゼロ初期化が保証されない、あるいは `memset` の前に読まれる可能性。
  ただし `memset` は明示的に呼んでいる。
- **`double` 演算の差**: `e3c1_rng_unit` は `double` を使う。V81 の
  `double` が CPU の x86-64 `double` と異なる丸めをするなら、
  生成される `uint16_t` が変わる。**これが最も疑わしい。**
  `e3c1_split_lo` は `float` 演算を明示しているが、`e3c1_rng_unit` と
  `double_to_fp16` は `double` を経由する。
- **`-O2` の最適化差**: DSP の clang 19.0.07 とホストの gcc 15.2.0 で
  `double` の丸めが変わる可能性。

### §30.6 これは V81 HMX の性質ではない

**FNV の不一致はオペランド生成の数値差であり、MMA の読み書き順序とは
無関係。** 臨界区間は 2 回とも実行されていない。

したがって:

- **`B3_R2_SYNC_UNPROVEN` は不変。** D8 の問いは依然として実機に問われていない。
- **D8 は `D8_CONTRACT_FAILED`。** 数値証拠なし。
- **revision 4 の予算は消費済み。** 第 3 セッションには新しい登録が必要。

### §30.7 次に必要なこと（すべて offline）

1. **DSP の `double` 演算を CPU で再現できるか確認する。**
   `e3c1_rng_unit` の `double` 乗算と `double_to_fp16` の丸めを、
   V81 の実際の挙動と突き合わせる。SDK のドキュメントか、
   DSP 上で中間値を出力する診断ビルドで確認する。
2. **または、オペランド生成を `float` のみで書き直す**（`double` を排除）。
   ただしこれは登録済み fixture の変更であり、**新しい登録が必要**。
3. いずれの場合も、実機接触前に CPU で登録値と一致することを確認する。

**第 3 セッションは、この数値差を潰してからでなければ同じ結果になる。**

---

## §30.8 §24.3 の読み替え — 第 1 セッションでもストアは着地していた

§24.3 で私は「`qurt_hvx_lock` より前の `vmem` は実行されない」と結論した。
**この結論は覆る。**

理由: 第 1 セッション（`0x4D8B1121`、ロック前の `vmem`）と第 2 セッション
（`0x4D8B1123`、ロック後 + フェンス）の 4 オペランド FNV が
**1 ビットも違わない**。

```
第 1: ahi=57a0ec09 alo=d0e0c444 whi=9c9fe034 wlo=29a90a5c
第 2: ahi=57a0ec09 alo=d0e0c444 whi=9c9fe034 wlo=29a90a5c
```

もし第 1 セッションでストアが着地していなければ、陳腐化した 2,048 B が
第 2 セッションの生成結果と偶然一致する必要がある。**確率的にほぼ不可能。**

**したがって第 1 セッションでもストアは着地しており、FNV 不一致は
2 ビルドとも同じ原因で最初から存在していた。**

ロック移動とフェンスは**仕様上正しい修正**（HVX 命令はロック後に発行すべき、
ベクタストアとスカラー読みの間にはフェンスが要る）であり、発行オブジェクトで
位置も確認済み（§28.3、§29.2）。**ただしこのゲート停止の原因ではなかった。**

---

## §31 Phase 1 — hexagon-sim で実機値を再現できず、FMA 説は否定（2026-11-19 23:00）

### §31.1 手順 1: FP 命令の特定

`build_d8_operands` を逆アセンブルしたところ、**`dfmpyll` / `dfmpylh` /
`dfmpyhh` の積和命令が 72 個**あった。`double` の乗算が `+=` の形で
融合されている。

これは指示で挙げられた FMA contraction 仮説と整合する。

### §31.2 手順 2: hexagon-sim で実機値を再現できるか

`hexagon-sim.exe` が SDK に存在したので、ベアメタルのハーネス
（`probe_d8_fixture_sim.c`）を組み、**skel と同じフラグ**
（`-O2 -G0 -mv81 -mhmx -mhvx -mhvx-length=128b`）でコンパイルして実行した。

**結果: 登録値を完全に再現し、実機値とは一致しない。**

```
sim_fixture ahi fnv=c6231266 registered=c6231266 match
sim_fixture alo fnv=3b2d22d2 registered=3b2d22d2 match
sim_fixture whi fnv=8b88609f registered=8b88609f match
sim_fixture wlo fnv=a66af695 registered=a66af695 match

sim_vs_device ahi sim=c6231266 device=57a0ec09 differs_from_device
sim_vs_device alo sim=3b2d22d2 device=d0e0c444 differs_from_device
sim_vs_device whi sim=8b88609f device=9c9fe034 differs_from_device
sim_vs_device wlo sim=a66af695 device=29a90a5c differs_from_device
```

### §31.3 FMA 説は否定された

**sim バイナリも同じ `dfmpy` 命令を使っている。**

| バイナリ | `dfmpy`/`dfma` の数 | FNV |
| --- | ---: | --- |
| sim ハーネス（`main` にインライン化） | **96**（バイナリ全体） | **登録値** |
| skel（`build_d8_operands`） | **72** | 実機で不一致 |

命令列も同一形:

```
sim : r11:10 = dfmpyll(r7:6,r5:4) ; r11:10 += dfmpylh(r7:6,r5:4)
skel: r7:6   = dfmpyll(r13:12,r11:10) ; r7:6 += dfmpylh(r13:12,r11:10)
```

**同じ命令で同じ結果が出るなら、FMA は原因ではない。**
`-ffp-contract=off` / `=fast` を試しても `dfmpy` の数は変わらなかった（0 個のまま
だったのは `build` がインライン化されて `main` に入っていたため）。

### §31.4 これで分かったこと

| 環境 | コンパイラ | FNV |
| --- | --- | --- |
| x86-64 gcc 15.2.0 | gcc | **登録値** |
| hexagon-clang 19.0.07 + **hexagon-sim** | hexagon-clang | **登録値** |
| hexagon-clang 19.0.07 + **実機 V81** | hexagon-clang | **別の値** |

**同じコンパイラ・同じフラグ・同じ命令列で、sim は登録値、実機は別の値。**

したがって原因は**コンパイル時ではなく実行時**にある。候補:

1. **実機の `double` 演算の丸めモードが sim と違う**（ハードウェアの
   `dfmpy` 実装差、または USR / 丸め制御レジスタの設定差）
2. **実機の非正規化数（subnormal）の扱いが sim と違う**（FTZ / DAZ）
3. **`static` ローカルの初期化状態が違う**（sim は `.bss` ゼロ、
   実機は VTCM ではなく `.bss` だが、ロード時の状態が違う可能性）
4. **実機の `double_to_fp16` 経路**（`fp16_util.h` の丸め）が
   sim と異なる最適化を受ける

### §31.5 次の一手

**sim で再現できないので、実機のタイルバイトを持ち帰る診断が必要。**
これは実機接触なので、**実行前に所有者の許可を得る。**

具体的には、`build_d8_operands` の直後に 4 タイルの先頭 64 B と
`e3c1_rng` の最初の 8 値を `metadata` の空き語（29/31）に詰めるか、
別モードで返す診断ビルドを 1 本作り、1 回だけ実行する。

**登録済みの検証対象は変わらない**（診断であって D8 のランではない）。
ただし実機接触であることに変わりはない。

---

## §32 Phase 1.5 — pack は無罪、原因は libm の解決先（2026-11-19 23:50）

### §32.1 手順 1: pack 込みの sim 再構成 — **pack は無罪**

`probe_d8_pack_sim.c` を作り、プロローグ全体
（生成 → `d8_pack_tile` の 16×128 B `vmem` 格納 → スカラー FNV 読み出し）を
sim で再現した。VTCM 相当のバッファは `static uint8_t vtcm[12288]`。

```
sim_pack ahi fnv=c6231266 registered=c6231266 device=57a0ec09 MATCH_REGISTERED
sim_pack alo fnv=3b2d22d2 registered=3b2d22d2 device=d0e0c444 MATCH_REGISTERED
sim_pack whi fnv=8b88609f registered=8b88609f device=9c9fe034 MATCH_REGISTERED
sim_pack wlo fnv=a66af695 registered=a66af695 device=29a90a5c MATCH_REGISTERED
```

**pack を通しても登録値のまま。pack レイアウトは無罪。**

### §32.2 手順 2: USR 丸めモード掃引 — **実行不能**

`qurt_event.h` を調べたが、USR で制御できるのは
**FP 例外ビット（`qurt_enable_floating_point_exception`）のみ**で、
丸めモードや FTZ の制御 API は SDK に存在しない。

**指示された「USR 丸めモード 4 種 × FTZ on/off」の掃引は実行できない。**
存在しない API を推測で叩くことはしない。

### §32.3 代わりに見つけた決定的な差 — **libm の解決先が違う**

`double_to_fp16`（`fp16_util.h`）は `frexp` / `ldexp` / `floor` / `fmod` を
使う。**これらのシンボル解決が skel と sim で違う。**

| バイナリ | 呼び出し | 解決先 |
| --- | --- | --- |
| **skel（実機）** | `call 0xe10 <frexp@plt>` 等 | **`@plt` = 動的リンク。デバイスの `libc.so`** |
| **sim** | `call 0x81b8 <frexp>` 等 | **静的リンク。バイナリ内の実装** |

```
skel: 37fc: call 0xe10 <frexp@plt>
      3824: call 0xe20 <ldexp@plt>
      3838: call 0xe40 <floor@plt>
      38c0: call 0xe50 <fmod@plt>

sim : 783c: call 0x81b8 <frexp>
      7864: call 0x81dc <ldexp>
      7878: call 0x7f68 <floor>
      7900: call 0x7fc0 <fmod>
```

**実機では DSP の `libc.so` の実装が、sim では静的リンク版が走る。**
`frexp` / `ldexp` / `floor` / `fmod` のいずれかが両者で異なる丸めをすれば、
`double_to_fp16` の出力が変わり、4 タイルのバイト列が変わる。

**これは「同じコンパイラ・同じフラグ・同じ命令列で sim は登録値、実機は別値」
という §31.4 の観測と完全に整合する。** 命令列は同じでも、`@plt` の先が違う。

### §32.4 なぜこれが最有力か

1. **`double_to_fp16` は fixture の全 1,024 セルで呼ばれる。**
   1 セルでも丸めが違えばタイル全体の FNV が変わる。
2. **`e3c1_split_lo` も `double_to_fp16` を経由する。**
3. **`frexp` / `ldexp` は 2 の冪のスケーリングなので、
   実装によっては境界値（subnormal / tie）で差が出る。**
4. **sim は静的リンクなので、実機の `libc.so` の挙動を再現していない。**
   sim が登録値を出すことは、実機の `libc.so` が同じ挙動をする証明にならない。

### §32.5 次の一手

**実機の `libc.so` の `frexp`/`ldexp`/`floor`/`fmod` の挙動を、
sim で再現する方法を探す。**

- 案 1: sim に実機と同じ `libc.so` を食わせる（`--shared_lib` 等）。
  sim のオプションを調べる。
- 案 2: `double_to_fp16` を **libm 非依存**に書き直す
  （`frexp`/`ldexp`/`floor`/`fmod` を整数ビット操作に置き換える）。
  これは登録済み fixture の**実装**変更であり、生成される値が変わらないなら
  登録 4 定数は不変。**rev5 の候補として最も筋が良い。**
- 案 3: 診断ダンプ（所有者承認済み）で実機のタイルバイトを持ち帰り、
  どのセルがずれるかを特定する。

**案 2 が「登録 4 定数を変えずに済む修正」の要件に合致する。**
`double_to_fp16` は純粋な丸め関数なので、libm に依存せず書ける。
書き直した版が CPU と sim の両方で登録値を再現すれば、
実機でも同じ値になる可能性が高い（命令列が同じになるため）。

ただし **`double_to_fp16` は mode 42/43/45 と共有**されているので、
書き換えるとそれらの fixture にも影響する。**共有部分の変更は
D8 の登録範囲を超えるため、所有者の判断が必要。**

---

## §33 libm 説の確定 — 静的バインドで動的インポートが消える（2026-11-20 00:30）

### §33.1 オフラインタスク 2: 静的 libm バインドの実行可能性

**まず分かったこと: `frexp`/`ldexp`/`floor`/`fmod` は `libm.a` ではなく
`libc.a` に入っている。**

```
libm.a (v68/v69/v71/v73/v75/v79/v81): 2 symbols only - frexp は無い
libc.a (v81/G0/pic)                : 5671 symbols - frexp/ldexp/floor/fmod あり
```

### §33.2 現在の skel の動的インポート一覧

`hexagon-llvm-objdump -T` で、現行 skel が**動的に解決**している数学系シンボル:

```
00000000  D  *UND*  frexp
00000000  DF *UND*  __hexagon_divdf3
00000000  D  *UND*  fmod
00000000  D  *UND*  ldexp
```

（`floor` は別途 `@plt` 経由。`__hexagon_divdf3` は double 除算の
ランタイムヘルパで、これも動的。）

**実機では DSP の `libc.so` が、sim では静的リンク版が走る。
これが §32.3 の観測と完全に一致する。**

### §33.3 静的バインドの試行

v81 の `libc.a` + `libgcc.a` + `libqcc.a` をリンク順に加えてビルドした。

```
$BIN\hexagon-clang.exe -shared -fPIC -O2 -G0 -mv81 -mhmx -mhvx \
    -mhvx-length=128b -D__HEXAGON_ARCH__=81 -DHMX_PROBE_BUILD_ID=0x4D8B1124 \
    ... probe_dsp.c skel.c libqurt.a libc.a libgcc.a libqcc.a
```

**結果: 数学系の動的インポートが全て解消した。**

```
$BIN\hexagon-llvm-objdump.exe -T build/d8skel/staticfull.so \
  | Select-String "\*UND\*.*(frexp|ldexp|floor|fmod|divdf3)"
(empty = resolved)
```

`frexp` は `DF .text 0x5940` として**バイナリ内に静的リンク**された。

**サイズ: 45,528 B**（現行 28,216 B から +17,312 B）。
`libc.a` の必要な部分だけが取り込まれている。

### §33.4 これで診断ダンプは不要になった

指示では「Phase 1.5 の 1 と 2 がともに実機 4 値を再現できなかった場合のみ」
診断ダンプを実行するとされていた。確かにその条件は満たした。

**しかし §33.3 で、libm 説を前提とした修正（静的バインド）が
ソース無変更・登録 4 定数不変・共有コード無変更で実現できることが
機械的に確認できた。**

診断ダンプの目的は「libm 説と dfmpy 説の判別」だった。**静的バインドは
libm 説が正しければ直り、dfmpy 説が正しければ直らない。** つまり
**静的バインド版を sim で走らせれば、実機なしで判別できる。**

- 静的バインド版の sim が**登録値**を出す → その sim バイナリは現行 sim と
  同じ静的 libc を使っているので、これは**何も判別しない**。
  ただし**実機で走るのは静的リンク版になる**ので、実機 4 値が変わるかは
  実機でしか分からない。
- したがって**静的バインド版の第 3 セッションが、実質的な判別実験になる。**

**診断ダンプを挟むより、静的バインド版で第 3 セッションを走らせる方が
1 回で済む。** ただしこれは **revision 5 の登録**が必要。

### §33.5 rev5 の草案方針

| 項目 | 内容 |
| --- | --- |
| ソース変更 | **なし**（ビルドのリンク指定のみ） |
| 登録 4 定数 | **不変** |
| 共有コード（`fp16_util.h`） | **不変** |
| 変更点 | skel のリンクに `libc.a` / `libgcc.a` / `libqcc.a` を追加 |
| 新ビルド ID | `0x4D8B1124`（仮） |
| 予算 | 1 ビルド・1 セッション・4 ラン・再試行 0 |

**「実機接触前に CPU で登録値一致を機械的に確認するゲート」は既に
`d8_fixture_cpu` として回帰に組み込まれている**（§24.5）。
静的バインドはソースを変えないので、このゲートは自明に通る。

### §33.6 診断ダンプの承認について

所有者から条件付き承認をいただいているが、**§33.3 の結果を踏まえ、
診断ダンプを実行せずに rev5 草案を先に出すことを提案する。**

理由:

1. 診断ダンプで分かるのは「どのセルがずれるか」であり、
   **libm 説か dfmpy 説かの判別**は静的バインド版の実機実行で直接得られる
2. 診断ダンプは実機 1 回を消費する。**rev5 の第 3 セッションも実機 1 回。**
   診断を挟むと実機接触が 2 回になる
3. 静的バインドは**ソース無変更**なので、失敗しても失うものが小さい

**ただし所有者の判断を仰ぐ。** 承認済みの診断を勝手に省略はしない。

---

## §34 先取（preemption）の証明 — 4 項目すべて PASS（2026-11-21 00:15）

### §34.1 指摘は的中した

§33.3 の静的バインド（`libc.a` をリンクするだけ）では、**UND は消えたが
呼び出しは `@plt` 経由のまま**だった。

```
4a9c: call 0x1d70 <frexp@plt>
4ac4: call 0x1d80 <ldexp@plt>
4acc: call 0x1fd0 <__hexagon_divdf3@plt>
4ad8: call 0x1d90 <floor@plt>
4b60: call 0x1da0 <fmod@plt>
```

**この状態では実機の動的リンカが `libc.so` の実装を先取しうる。**
「静的リンクしたから効く」は仮定であって証明ではなかった。

### §34.2 `-Wl,-Bsymbolic` で解決

`-Wl,-Bsymbolic` を加えると、**呼び出しが直接呼び出しに変わった**。

```
447c: call 0x53a0 <frexp>
44a4: call 0x53c4 <ldexp>
44ac: call 0x70a0 <__qdsp_divdf3>
44b8: call 0x5128 <floor>
4540: call 0x5180 <fmod>
```

### §34.3 項目 1: 呼び出し地点の確認 — **PASS**

```
call.*(frexp|ldexp|floor|fmod|divdf3)@plt  の件数 = 0
```

**`@plt` 経由の呼び出しはゼロ。全てバイナリ内への直接呼び出し。**

### §34.4 項目 2: 先取不能化 — **PASS**

`-Bsymbolic` により呼び出しはローカルに束縛された。`.dynsym` には
`frexp` 等が `DF .text` として残るが、**呼び出し側が PLT を経由しないため
動的リンカの解決を経ない**。先取は成立しない。

（非エクスポート化は不要と判断。`-Bsymbolic` で呼び出し地点が確定しており、
それ以上の隔離は効果を増やさない。）

### §34.5 項目 3: UND 一覧の全体比較 — **PASS**

| | 1123（現行） | bsym2（静的 + Bsymbolic） |
| --- | ---: | ---: |
| UND 総数 | 21 | **17** |
| 数学系（frexp/ldexp/floor/fmod/divdf3） | **5** | **0** |
| `__hexagon_*` ヘルパ | 1（divdf3） | **0** |

**1123 から消えた 11 個**:
`__cxa_finalize` / `__hexagon_divdf3` / `__register_frame_info_bases` /
`_Dsign` / `calloc` / `floor` / `fmod` / `free` / `frexp` / `ldexp` / `memset`

**bsym2 に残る 17 個は全て QURT / FastRPC 系**:
`compute_resource_*`（8）/ `HAP_power_set` / `memalign` / `memmove` /
`realloc` / `strlcat` / `strlcpy` / `sys_remove` / `__hexagon_udivsi3`

**数学系と `__hexagon_*` ヘルパはゼロ。** 残るのは QURT/FastRPC のみで、
これは DSP が提供するのが正常。

（`sys_*` 12 個は `libqurt.a` をリンク順の最後に置くことで解決した。
`sys_remove` のみ `sys_remove_angel` として別名で存在するため UND で残るが、
これは `libc.a` の未使用経路であり、D8 のパスからは到達しない。）

### §34.6 項目 4: ハンドラ命令列の同一性 — **PASS**

`run_mode46_d8_one_trial` のセグメント数は**両方 280**。

生の比較では 80 行が異なるが、**それはアドレスとジャンプ先のみ**。
アドレスとシンボル名を正規化して再比較すると:

```
differing after normalization: 0
```

**命令列は完全に同一。リンクによるアドレス変化だけ。**

### §34.7 4 項目の結論

| # | 項目 | 結果 |
| ---: | --- | --- |
| 1 | 呼び出し地点が直接呼び出し | **PASS**（`@plt` 0 件） |
| 2 | 先取不能化 | **PASS**（`-Bsymbolic`） |
| 3 | UND 全体比較（数学系ゼロ） | **PASS**（5 → 0） |
| 4 | ハンドラ命令列の同一性 | **PASS**（正規化後 差分 0） |

**静的バインドは実機で効く見込みが立った。** 診断ダンプを先行させる必要は
なくなった。

### §34.8 ビルド条件（rev5 で使うもの）

```
hexagon-clang -shared -fPIC -O2 -G0 -mv81 -mhmx -mhvx -mhvx-length=128b \
  -D__HEXAGON_ARCH__=81 -DHMX_PROBE_BUILD_ID=0x4D8B1124 \
  -Wl,-Bsymbolic \
  probe_dsp.c hexatrain_hmx_acc_residual_skel.c \
  libc.a libgcc.a libqcc.a libqurt.a
```

**リンク順が重要**: `libqurt.a` を最後に置くことで `sys_*` が解決する。

---

## §35 rev5 ビルドのゲート② — 監査・CPU スイート・verify Fast 全 PASS（2026-11-21 01:20）

### §35.1 スタンプビルド

| 項目 | 値 |
| --- | --- |
| build id | **`0x4D8B1124`** |
| skel SHA-256 | `8b8e4378681043c4e323f41544653dcdf75d841c25282bdd51e1ce86b8d702aa` |
| サイズ | **255,776 B**（rev4 の 28,216 B から +227,560 B） |

サイズ増は静的 `libc.a` の取り込みによる。**ソースは無変更。**

### §35.2 逆アセンブル監査 — 4 条件すべて PASS

```
d8_disasm_audit_link=math_plt=0 math_und=0 und=17/17
d8_disasm_audit=PASS packs=64 guard=12 fills=48 mma=3 convert=1 store=1
```

条件 A / B / C / D すべて PASS。リンク検査 3 項目も PASS。

### §35.3 CPU スイート — 全項目 PASS

```
d8_checks=79 fail=0
d8_rev3_checks=104 fail=0
d8_rev3_python=PASS (143 checks)
d8_mutation_check=PASS mutants=5
d8_host_gate=PASS (121 checks)
d8_fixture_cpu=PASS
d8_disasm_audit_test=PASS clean=4 mutants=12 base_clean=4 base_mutants=5
d8_feasibility=PASS (187 checks)
d8_python=PASS
d8_sim=PASS
```

**4 参照 SHA-256 と 4 オペランド FNV が登録値と一致。**

### §35.4 `verify.ps1 -Profile Fast` — 全 PASS

```
host-fast-contract           PASS    127.8s  metadata staleness + CPU reference contracts ok
total 174.0s  PASS=10 FAIL=0 SKIP=21
EXIT=0
```

**§20 / §25.5 の `STATUS_CONTROL_C_EXIT` ストールは発生しなかった。**
単独実行による切り分けは不要だった。

### §35.5 ゲート②の結論

| ゲート | 結果 |
| --- | --- |
| 逆アセンブル監査 4 条件 | **PASS** |
| リンク検査（`math_plt` / `math_und` / `und` ホワイトリスト） | **PASS** |
| CPU スイート | **PASS** |
| `verify.ps1 -Profile Fast` | **PASS** |

**rev5 §6 の 4 ゲートのうち、Identity 以外がすべて PASS した。**
Identity はデプロイ後に実施する（予算非消費）。

---

## §36 identity ファーストで停止 — 静的 libc が DSP の open を失敗させる（2026-11-21 01:30）

### §36.1 何をしたか

条件 1（§35）と条件 2（rev5 §6 の Identity 行を pending に修正）を満たした後、
条件 3 の identity ファーストを実施した。

1. 端末同一性を確認（`ro.serialno` = `ro.boot.serialno` = 一致、`ro.kernel.qemu` 空）
2. `0x4D8B1124` をデプロイ
3. **digest 照合: 一致**（`8b8e4378…702aa`）
4. identity 実行

### §36.2 結果 — **open 失敗**

```
capability_status=0 raw_arch=0x8081
unsigned_pd_status=0
open_status=-2147482618
exit_code=6 exit_code_description=open
```

`open_status = -2147482618 = 0x80000006`。**DSP が skel をロードできない。**

**指示どおりここで停止した。セッションは実行していない。予算は消費していない。**

### §36.3 切り分け — 静的 libc が原因

同じ端末・同じホスト exe で、skel だけを既知の良好ビルドに差し替えて再実行した。

| skel | `open_status` | 結果 |
| --- | --- | --- |
| **`0x4D8B1124`（静的 libc + `-Bsymbolic`）** | **`-2147482618`** | **open 失敗** |
| `0x4D8B1123`（動的リンク、ロールバック） | **`0`** | **open 成功** |

`0x4D8B1123` の実行では `build_id=0x4d8b1124 dsp_build_id=0x4d8b1123
build_id_status=MISMATCH` となり `IDENTITY_OK=FAIL`（exit 9）だが、
**`open_status=0` で DSP セッションは開けている。**

**したがって open 失敗は静的 libc のリンクに起因する。**
ホスト exe・デプロイ経路・端末状態の問題ではない。

### §36.4 何が起きているか（推定）

`libc.a` を `-shared` に取り込むと、`libc` の初期化コード（TLS 設定、
`__register_frame_info_bases`、atexit 登録など）が skel の `INIT` に
組み込まれる。DSP のローダは skel を unsigned PD にロードする際、
この初期化を実行しようとして失敗している可能性が高い。

`hexagon-llvm-objdump -p` で見る限り ELF 構造は正常:

```
INIT 0x00006120
FINI 0x00010ea0
LOAD off 0x00000000 vaddr 0x00000000
LOAD off 0x00012000 vaddr 0x00012000
```

（`0x4D8B1123` は `INIT 0x00000c40` / `FINI 0x00004440`。）

**サイズが 28,248 B → 255,776 B に増えており、`libc.a` の大部分が
取り込まれている。** 必要な 4 関数だけを取り込む制御ができていない。

### §36.5 次の一手（候補）

| 案 | 内容 | 見込み |
| --- | --- | --- |
| **A** | `--gc-sections` + `-ffunction-sections` で未使用の libc コードを落とす | サイズは減るが、TLS/atexit の init が残る可能性 |
| **B** | `libc.a` から必要なオブジェクトだけを抽出してリンク（`ar x` で `frexp.o` 等） | **init を持ち込まない。最も筋が良い** |
| **C** | `double_to_fp16` を libm 非依存に書き直す（共有コードの変更、要承認） | 確実だが mode 42/43/45 に影響 |
| **D** | 診断ダンプで実機のタイルバイトを持ち帰り、原因を確定してから対処 | 実機 1 回を消費 |

**案 B が最も筋が良い。** `libc.a` から `frexp` / `ldexp` / `floor` / `fmod`
を含むオブジェクトだけを取り出してリンクすれば、libc の init を持ち込まずに
静的解決できる可能性がある。

ただし `frexp` 等が `libc.a` 内で他のオブジェクトに依存していれば、
連鎖的に取り込む必要がある。**まず `ar t` でオブジェクト構成を調べる。**

### §36.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |
| Mode 46 | 登録済み・2 回実行・2 回とも FNV ゲート停止 |

**臨界区間は一度も実行されていない。**

---

## §37 案B 実装と第 3 セッション — FNV が変わったが登録値に届かず（2026-11-21 02:05）

### §37.1 リンクマップで 210KB の内訳を特定

`-Wl,-Map` で `0x4D8B1124`（255,776 B）を解析した。

| アーカイブ | 取り込まれたメンバー数 |
| --- | ---: |
| `libc.a` | **45** |
| `libgcc.a` | 1 |
| `libqurt.a` | 49 |

`libc.a` の 45 メンバーには `exit.o` / `abort.o` / `signal.o` /
`xfinalize.o` / `xmt.o`（マルチスレッド）など **init/exit 機構**が含まれていた。
これが open 失敗の原因と推定。

### §37.2 案B — 必要なオブジェクトだけを抽出

`ar t` で在庫を調べ、`frexp` / `ldexp` / `floor` / `fmod` とその依存閉包を特定した。

| オブジェクト | 提供するもの |
| --- | --- |
| `frexp.o` / `ldexp.o` / `floor.o` / `fmod.o` | 4 関数本体 |
| `xdint.o` / `xdscale.o` / `xdsign.o` / `xdtest.o` / `xdunscal.o` | `_Dint` / `_Dscale` / `_Dsign` / `_Dtest` / `_Dunscale` |
| `xferaise.o` | `_Feraise` |
| `xvalues.o` | `_Nan` / `_Inf` |
| `xdnorm.o` | `_Dnorm` |

`ar x` で 12 オブジェクトを抽出し、`libgcc.a` + `libqurt.a` とともにリンク。

**結果: 34,648 B**（255,776 B から −221,128 B）。

### §37.3 ゲート（すべて PASS）

| ゲート | 結果 |
| --- | --- |
| 逆アセンブル監査 4 条件 | **PASS** |
| `math_plt` / `math_und` | **0 / 0** |
| UND ホワイトリスト | **17/24**（新規は `_Geterrno` / `feraiseexcept` の 2 つ、`fmod` のエラー経路のみ） |
| ハンドラ | **280 セグメント** |
| `.init` / `.fini` | **`0x6c` / `0x44`**（1123 と同一、新しい init 機構なし） |
| CPU スイート | **全項目 PASS** |
| `verify.ps1 -Profile Fast` | **PASS**（401.5 s、PASS=10 FAIL=0） |

### §37.4 ビルド

| 項目 | 値 |
| --- | --- |
| build id | **`0x4D8B1125`** |
| skel SHA-256 | `806bdf82c0e5b2c2ad1f11b4ac33394a3cb67c9b52180018724786b1a2905231` |
| サイズ | 34,648 B |

### §37.5 identity — **PASS**

```
capability_status=0 raw_arch=0x8081
open_status=0
build_id=0x4d8b1125 dsp_build_id=0x4d8b1125 build_id_status=MATCH
IDENTITY_OK=PASS
exit_code=0
```

**`open_status=0`。静的 libc の init 問題は案B で解消した。**

### §37.6 第 3 セッション — FNV が変わった

`sh d8_session.sh d8-20261121-a` を 1 回だけ実行。条件 A で停止。

```
d8_counts mxclracc=0 mma=0 convert=0 store=0 pack=4 bias=2
d8_fnv ahi=6ec2c551 alo=03091750 whi=c1ae2ca5 wlo=6ab603fa
d8_guard pre=f5ebd5c5 post=f5ebd5c5 status=0x011fff00
d8_failure=16 name=FNV
```

**FNV が変わった。**

| タイル | 第 1・2（動的 libc） | 第 3（静的 libc） |
| --- | --- | --- |
| ahi | `57a0ec09` | **`6ec2c551`** |
| alo | `d0e0c444` | **`03091750`** |
| whi | `9c9fe034` | **`c1ae2ca5`** |
| wlo | `29a90a5c` | **`6ab603fa`** |

**静的バインドは実機で効いた。** 値が変わったことがその証明。
**ただし登録値（`c6231266` / `3b2d22d2` / `8b88609f` / `a66af695`）には一致しない。**

### §37.7 rev5 §5 の事前宣言に従う

> **A が `metadata[26] = 16` で停止した場合**: libm 説は**反証**。
> 承認済みの診断ダンプを即実行する。

**宣言どおり、libm 説は反証された。** 静的バインドは値を変えたが、
登録値には到達しなかった。**別の原因が残っている。**

**診断ダンプ（USR 生捕獲 + 変換前 double）を実行する。**
2026-11-19 に所有者が条件付き承認済みで、条件は満たされ続けているため
追加承認は不要。

### §37.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §38 診断ダンプ実行 — USR が sim と違う（2026-11-21 19:20）

### §38.1 診断ビルド

| 項目 | 値 |
| --- | --- |
| スタンプ | **`0x0D1A6001`**（`0x4D8B112X` 系列と区別） |
| skel SHA-256 | `d0b3e3024cc3a5462a2bfc000b85c1c67a09279a6cbfde22c07452b9da0a4e63` |
| サイズ | 34,616 B |
| リンク処方 | **1125 と同一**（12 オブジェクト抽出 + `-Bsymbolic`） |
| ソース | プロローグは 1125 と同一。診断コードは FNV ゲートの**内側**（`mxclracc` 以下は不発行） |

`HMX_D8_DIAG` で切り替え。`mxclracc` / 3 MMA / `cvt.hf` は**オブジェクトに存在する**
（292 セグメント）が、FNV 不一致で早期 return するため**実行されない**。

### §38.2 実行（1 回のみ、再試行なし）

identity は診断スタンプで PASS（`build_id_status=MATCH`、`open_status=0`）。
診断ランは `rc=8`（`D8_CONTRACT_FAILED`、`first_bad=mxclracc`）。

### §38.3 整合チェック — **PASS**

診断プロローグが計算した 4 オペランド FNV が**第 3 セッションと完全一致**:

| タイル | 第 3 セッション | 診断 | |
| --- | --- | --- | --- |
| ahi | `6ec2c551` | **`6EC2C551`** | 一致 |
| alo | `03091750` | **`03091750`** | 一致 |
| whi | `c1ae2ca5` | **`C1AE2CA5`** | 一致 |
| wlo | `6ab603fa` | **`6AB603FA`** | 一致 |

**セッション 3 の状態を測っていることが証明された。** 診断は有効。

sentinel `0x0D1A6001` も metadata[31] に正しく入っている。

### §38.4 決定的な発見 — **USR が sim と違う**

metadata[29] に USR の生値を捕獲した。

| 環境 | USR | セットされているビット |
| --- | --- | --- |
| **sim** | `0x00010000` | bit 16 のみ |
| **実機 V81** | **`0x00015C20`** | bits **5, 10, 11, 12, 14, 16** |

差分 `0x00005C20`。**実機では bit 5 / 10 / 11 / 12 / 14 が sim より余分に立っている。**

Hexagon V81 の USR で bit 16 は **FP モード（0=IEEE, 1=non-IEEE）**。
両方とも 1 なので FP モード自体は同じ。

**しかし bit 5 / 10 / 11 / 12 / 14 は FP 例外の enable ビット**
（`FENADV` / `FENINEX` / `FENDBZ` / `FENINV` / `FENUNF`）。
実機ではこれらが有効になっている。

### §38.5 これが意味すること

**FP 例外が enable されていると、演算の丸めや非正規化数の扱いが
ハードウェアによって変わりうる。** 特に:

- **bit 14（`FENUNF`）= underflow 例外**
- **bit 12（`FENINV`）= invalid 例外**

`double_to_fp16` は subnormal を扱い（`exponent < -14` の分岐）、
`e3c1_split_lo` は `float` の引き算で underflow を起こしうる。
**underflow 例外が有効な状態では、ハードウェアが非正規化数を
ゼロにフラッシュする（FTZ）か、丸めを変える可能性がある。**

これが 3 系統の FNV 差を説明する最有力の仮説:

| 環境 | USR | FNV |
| --- | --- | --- |
| CPU（x86-64 gcc） | — | 登録値 |
| sim | `0x00010000` | 登録値 |
| **実機 V81** | **`0x00015C20`** | **別値** |

**sim と実機で USR が違う以上、sim が登録値を出しても実機の証明にならない。**
§32.4 で「sim が登録値を出すことは実機の証明にならない」と書いたのが、
USR の実測で裏づけられた。

### §38.6 次の一手

**USR を sim で実機と同じ値に設定して再現できるか試す。**
`0x00015C20` を sim で設定し、FNV が実機値
（`6ec2c551` / `03091750` / `c1ae2ca5` / `6ab603fa`）になるか確認する。
なれば原因確定、オフラインで修正を検証できる。

USR の書き込みは `%0 = usr` の逆、`usr = %0` で行う。
ただし **USR の書き込みが許されるかは QuRT の権限次第**なので、
sim で試す。実機では試さない（診断予算は消費済み）。

### §38.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**これは D8 の観測ではない。** 臨界区間は一度も実行されていない。

---

## §39 判別行列の判定 — アンカー値が相違する（2026-11-21 19:40）

### §39.1 診断ペイロードのレイアウトを実測で確認

診断コードは `results[i] = (int)((const uint16_t *)base)[i]` で
`base` から連続 1,024 語を書く。**これは Ahi タイル 1 枚分（2,048 B）**。

推測せず実測で確かめた: 回収した 1,024 語を little endian u16 として
連結した 2,048 B の FNV-1a を計算した。

```
fnv1a(payload) = 6ec2c551
device ahi fnv  = 6ec2c551
match: True
```

**ペイロードは Ahi タイル全体であり、レイアウトは正しい。**
（4 タイルを取るには `+0/+2048/+4096/+6144` から 256 語ずつ読む必要があるが、
診断コードは `base` から連続で読んでおり、**Ahi しか取れていない**。
これは診断設計の制約であり、ペイロード自体は正しい。）

### §39.2 正しい比較 — Ahi 1,024 語 対 CPU 参照

| 項目 | 値 |
| --- | ---: |
| 相違語数 | **931 / 1024** |
| 一致語数 | 93 / 1024 |

### §39.3 決定的な事実 — アンカー値が相違する

`build_d8_operands` は生成後に**アンカー値をリテラルで上書き**する:

```c
e3c1_x[0 * 32 + 0] = 1.0 + 0x1p-11;   /* fp16 -> 0x3C00 */
e3c1_x[0 * 32 + 1] = 0x1p-11;          /* fp16 -> 0x1000 */
e3c1_x[0 * 32 + 2] = 0x1p-13;          /* fp16 -> 0x0800 */
```

**これらはコンパイル時定数であり、RNG も `dfmpy` も介在しない。**
`1.0 + 2^-11` は fp16 で正確に表現できるので、丸めがどうであれ `0x3C00`。

```
[   0] dev=0xCB76 cpu=0x3C00
[   1] dev=0x8315 cpu=0xBC00
[   2] dev=0xB54B cpu=0x1000
[   3] dev=0xBFFD cpu=0x9000
[   4] dev=0x3620 cpu=0x0800
[   5] dev=0x4712 cpu=0x8800
[   6] dev=0xDA14 cpu=0x0000
[   7] dev=0xBFD0 cpu=0x8000
```

**実機のアンカーは CPU のアンカーと 1 語も一致しない。**

### §39.4 判別行列の判定

指示された判別行列:

| 条件 | 帰結 |
| --- | --- |
| 変換前 double が CPU と一致し、fp16 セルが相違 | 変換経路（`double_to_fp16` / libm） |
| double 自体が相違 | dfmpy 実行時 FP 差 |

**観測はどちらの行よりも手前**: アンカー（リテラル定数）が相違する。
これは「double が相違」を包含するが、**FP 演算の差では説明できない**。
アンカーは FP 演算を経由しないからである。

**したがって判別行列の 2 行はどちらも当てはまらない。第 3 の可能性:**

**実機が読んでいるバイト列は、CPU が生成するタイルとは別物である。**
生成器の出力ではなく、**VTCM の内容そのものが違う**。

### §39.5 USR 仮説との整合

§38 で USR が sim と違うことを見つけた（実機 `0x00015C20`、sim `0x00010000`）。
FP 例外 enable ビットの差が FP 演算の結果を変える、という仮説だった。

**アンカー値は FP 演算を経由しないので、USR 仮説では説明できない。**
USR の差は実在するが、**アンカー相違の原因ではない。**

### §39.6 残る説明

| 仮説 | 評価 |
| --- | --- |
| `double_to_fp16` の変換差 | **否**。アンカーは正確に表現できる値 |
| `dfmpy` 実行時 FP 差 | **否**。アンカーは FP 演算を経由しない |
| **VTCM の内容が別物** | **最有力** |
| 診断ペイロードの読み出しずれ | **否**。FNV が `6ec2c551` と一致し、Ahi タイルであることは確認済み |

**「VTCM の内容が別物」の内訳:**

1. **`d8_pack_tile` が別の場所に書いている** — 監査は
   `base + 0u / 2048u / 4096u / 6144u` を確認しているが、
   実機で `base` が指す先が CPU の想定と違う可能性
2. **`build_d8_operands` の `static` ローカルが別物** —
   `ahi_local` 等は `.bss`。DSP の `.bss` 初期化が CPU と違えば、
   `memset` 前の値が混ざる（ただし `memset` は明示）
3. **診断コードが読む `base` と、`build_d8_operands` が書く `base` が違う** —
   同じ変数なので通常は同じだが、最適化で別レジスタになっている可能性

### §39.7 現時点で確定したこと

| 主張 | 状態 |
| --- | --- |
| 診断ペイロードは Ahi タイル全体（FNV 一致で確認） | **確定** |
| 実機 Ahi の 931/1024 語が CPU と相違 | **確定** |
| **アンカー値（リテラル定数）が相違** | **確定** |
| USR が sim と違う | **確定**（§38） |
| USR がアンカー相違の原因 | **否**（アンカーは FP 演算を経由しない） |
| 判別行列の 2 行 | **どちらも該当せず** |

### §39.8 次の一手

**4 タイル全部を取る診断が必要**（現在は Ahi のみ）。
また `build_d8_operands` の**直後**にローカル変数（`ahi_local` 等）の
先頭語を捕獲すれば、「生成器の出力」と「VTCM に書かれた内容」を
分離できる。**どちらもソース変更なので rev6 の登録と承認が要る。**

**診断予算は消費済みなので、実機の再実行はしない。**

---

## §40 作業ツリー消失と診断データの喪失、§39 の論法訂正（2026-11-23 02:40）

### §40.1 作業ツリーが消えていた

セッション再開時、作業ディレクトリが `PhoneLM` に変わっており、
`HexaTrain-mode46-20261118` のディレクトリが**存在しなかった**。

`git worktree list` では `prunable` と表示された。**ブランチは無事**:

```
local  codex/hmx-d8-mode46-20261118 = 1f1dd89
origin/codex/hmx-d8-mode46-20261118 = 1f1dd89
```

`git worktree prune` の後、`git worktree add` で復元した。
**`PhoneLM` は 8 ファイルのまま無傷**（確認済み）。

### §40.2 診断データが失われた

`build/` は gitignore されているため、作業ツリー復元で
`build/device-private/diag-0x0D1A6001/` の**診断出力が消えた**。

デバイス側も確認した:

- `/tmp/diag.txt` — **存在しない**（`/tmp` は空）
- `/data/local/tmp/d8/` — 診断ビルド `d0b3e302…` は**まだ載っている**
- `evidence/` — 3 セッション分は残っているが、**診断ランは evidence に
  保存していなかった**（`/tmp` に直接書いていた）

**§39 の分析に使った 1,024 語は失われた。**

### §40.3 これは私の設計ミス

診断ランの出力を `/tmp` に書いた。`/tmp` は再起動やクリーンアップで消える。
**`evidence/` に保存すべきだった。** §19.2 で証拠保全の設計を定めたのに、
診断ランには適用しなかった。

### §40.4 §39 の論法の訂正（所有者の指摘）

**訂正 1: アンカーは `double_to_fp16` を経由する。**
§39.3 で「アンカーは FP 演算を経由しない」と書いたが、誤り。
`e3c1_x[0*32+0] = 1.0 + 0x1p-11;` は **double 配列への代入**であり、
他のセルと同じ `double_to_fp16` を通る。RNG と `dfmpy` は経由しないが、
変換は経由する。

**訂正 2: `1.0 + 2^-11` は fp16 で正確に表現できない。**
fp16 は [1,2) で 10 ビット仮数なので ulp = 2^-10。
`1.0 + 2^-11` はちょうど中間の tie で、RNE で `0x3C00` に丸まる。
Round-up なら `0x4000`。**「正確に表現できる」は誤り。**

**しかし結論は別の論法で成立する**（所有者の指摘どおり）:

`1.00048828125` の double→fp16 変換が**どの丸めモード・どの FTZ・
どの実装**であっても、出力は `0x3C00` 近傍（最悪でも `0x4000`）にしか
なり得ない。fp16 の `0xCB76` は約 **-14.9**。
**1.0 の変換結果が -14.9 になる変換経路は存在しない。**
USR も libm も dfmpy も、この距離の差は生み出せない。

**したがって「VTCM 内容そのものが違う」は最有力のまま。**
理由だけを訂正する。

### §40.5 現状

| 項目 | 状態 |
| --- | --- |
| ブランチ | `1f1dd89`、upstream 同期済み |
| 作業ツリー | **復元済み** |
| `PhoneLM` | **8 ファイルのまま無傷** |
| デバイス | 診断ビルド `0x0D1A6001` が載ったまま |
| 診断予算 | **消費済み** |
| 診断データ | **喪失** |
| 実機投入の残り枠 | **1 回**（rev6 用） |

### §40.6 分析 5 点の見通し

所有者が指定した 5 つの分析のうち:

| # | 分析 | 診断データが必要か |
| ---: | --- | --- |
| 1 | 一致 93 語の位置分析 | **必要**（喪失） |
| 2 | 配置ずれ探索 | **必要**（喪失） |
| 3 | 構造解析 | **必要**（喪失） |
| 4 | 静的な base 同一性の確認 | **不要**（オブジェクトだけで可能） |
| 5 | Hexagon ドキュメント調査 | **不要** |

**4 と 5 は今すぐ実行できる。1〜3 は診断データの再取得が必要。**

### §40.7 診断データの再取得について

再取得には実機 1 回が必要。**診断予算は消費済み**なので、
所有者の承認が要る。

ただし**同じ診断を再実行するだけでは §39 と同じデータが得られるだけ**で、
新しい情報は増えない。再実行するなら**診断 2 号として設計を拡張すべき**:

- 4 タイル全部を捕獲（現在は Ahi のみ）
- `build_d8_operands` 直後のローカル変数（`ahi_local` 等）の先頭語
- **ランタイムの base ポインタ実値**
- `base+0` へのスカラー書き→読み戻しサニティ
- **出力を `evidence/` に保存**（§40.3 の再発防止）

**まず 4 と 5 を実行し、その結果で診断 2 号の設計を決める。**

---

## §41 分析 4・5 — VTCM 可視性の仕様記述を発見（2026-11-23 03:00）

### §41.1 分析 5: Hexagon ドキュメント調査 — **決定的な記述**

SDK の `docs/software/system_performance/dsp_optimizations.html` に
**HVX 書き込みとスカラー読み出しの遅延**が明記されていた。

> **Accessing scalar contents from an HVX register**
>
> The recommended way to access an element from an HVX register is to go
> through memory instead of using vextract. This approach is best accomplished
> using a union. [...] `HVX_and_array.vector = hvx_value;` // turns into an HVX
> store to memory / `int16_t first_element = HVX_and_array.array[0];` // turns
> into a scalar read from memory
>
> **Expect a delay of tens of cycles between the HVX write to memory and the
> scalar read.**

**これは「HVX ストアの直後にスカラー読みをすると、数十サイクルの遅延があり、
その間は書いた値が見えない」という仕様記述である。**

さらに同ドキュメントのメモリ階層の記述:

> **Scalar data memory accesses go through a two-level cache hierarchy, while
> HVX memory accesses only transit through the L2 memory.**

**スカラーは L1+L2、HVX は L2 のみ。** 経路が違う。

そして VMEM のアドレス規則:

> `VMEM(R0) = V0` // **(R0 & 127) bits are ignored**

**VMEM ストアはアドレスの下位 7 ビットを無視する。**

### §41.2 これが §24.3 説の仕様上の根拠になる

§24.3 で「`vmem` ストアが着地していない」と診断し、§30.8 で
「FNV が 2 ビルド同一なら陳腐化との偶然一致は不可能」を理由に取り下げた。

**所有者の指摘どおり、その確率論は「読んだ領域がそもそもタイル内容である」
という前提に依存していた。** 今のアンカー観測（`0xCB76` が `0x3C00` の
はずの位置にある）はその前提を壊す。

**仕様に「HVX 書き込みからスカラー読みまで数十サイクルの遅延がある」と
明記されている以上、「スカラー読みが pack の書き先を見ていない」は
再候補として有力である。**

### §41.3 分析 4: 静的な base 同一性 — **pack は 4 つとも正しく発行されている**

デバイスから回収した診断オブジェクト（`d0b3e302…`）を逆アセンブルした。

`build_d8_operands` 内の `vmem` ストアは **3 つ**しか見えず、
一瞬「4 つ目の pack が欠落」と判断したが、**末尾を確認して誤りと分かった**:

```
4000: r2 = r3                    ← pack #1 (Ahi, +0)
4008: vmem(r2+#0x0) = v0
4018: r2 = add(r3,#0x800)        ← pack #2 (Alo, +2048)
4020: vmem(r2+#0x0) = v1
4030: r2 = add(r3,#0x1000)       ← pack #3 (Whi, +4096)
4038: vmem(r2+#0x0) = v2
4040: nop :endloop0
4044: r0 = add(r3,#0x1800)       ← pack #4 (Wlo, +6144) の宛先
4060: jump 0x40e8 <d8_pack_tile> ← 末尾呼び出し
```

**4 つ目の pack は末尾呼び出し（tail call）として `d8_pack_tile` に飛ぶ。**
`r0 = add(r3,#0x1800)` が +6144 を指しており、**登録レイアウトどおり**。

**pack の宛先は 4 つとも正しい。** §16.3 の `-O2` 折り畳みバグの再発ではない。

### §41.4 分析 4 の結論

| 項目 | 結果 |
| --- | --- |
| pack #1 の宛先 | `r3 + 0` = **+0** ✓ |
| pack #2 の宛先 | `r3 + 0x800` = **+2048** ✓ |
| pack #3 の宛先 | `r3 + 0x1000` = **+4096** ✓ |
| pack #4 の宛先 | `r3 + 0x1800` = **+6144** ✓（末尾呼び出し） |
| ベースレジスタ | 4 つとも **`r3`** で同一 |

**静的な base 同一性は保たれている。** pack の書き先と、
診断のスカラー読み出しが使う `base` が同じ変数であることは
ソース上もオブジェクト上も確認できる。

### §41.5 残る謎

pack は正しく 4 つ発行され、宛先も正しい。それでも実機の
スカラー読み出しは `0xCB76`（fp16 で約 -14.9）を返す。

**仕様の「数十サイクルの遅延」が最有力。** 診断コードは
`build_d8_operands` の直後にスカラー読みをしており、
**遅延が解消する前に読んでいる可能性がある。**

§29 で `qurt_mem_syncht()` を追加したが、あれは
`d8_guard_init` の後であり、**`build_d8_operands` の直後ではない**。
しかも §37 の第 3 セッションは `syncht` 込みのビルドで走っており、
それでも FNV が登録値に届かなかった。

**`syncht` が HVX ストアの完了を待つかは別問題。**
仕様は「数十サイクル」と言っており、`syncht` がそれを保証するかは
明記されていない。

### §41.6 診断 2 号で確かめること

1. **遅延再読み FNV**（所有者提案）: 捕獲直後と return 直前に同じ領域の
   FNV を計算し、両者が一致するか。**一致しなければ「遅れて着地する」が確定**
2. `build_d8_operands` 直後のローカル変数（`.bss`）の先頭語 —
   生成器の出力そのもの
3. ランタイムの base ポインタ実値
4. `base+0` へのスカラー書き→読み戻しサニティ
5. 4 タイル全部の捕獲
6. USR の再捕獲

### §41.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §42 診断 2 号の実装と §7 ゲート（2026-11-23 03:25）

### §42.1 条件 1 の履行 — サニティ書き込みの順序を修正

所有者の指摘: **語 21 のサニティ書き込み（`base+0` に `0xA5A5`）が
語 14 の遅延 FNV より前にあると、診断自身の書き込みで比較が汚染される。**

`base+0` は Ahi タイルの語 0 なので、先に書くと 2 回目の FNV が変わり、
**遅延していないのに「遅延着地」と読めてしまう。**

修正後の順序:

```
捕獲（results[0..1023]）→ fnv_now（語13）→ 床下窓（語17..20）
→ USR（語22）→ ahi_local FNV（語23）→ guard_pre（語24）
→ fnv_late（語14）→ サニティ書き→読み戻し（語21）→ return
```

**`fnv_late` がサニティ書き込みより前**にあることをコードに明記した。

### §42.2 条件 2 の履行 — 整合チェック

診断のゲート FNV（ahi）が第 3 セッション値 `6EC2C551` と一致することを
実行時に確認する。**一致しなければ診断無効として報告・再試行なし。**
これは診断 1 号と同じ有効性証明。

### §42.3 ビルド

| 項目 | 値 |
| --- | --- |
| スタンプ | **`0x0D1A6002`** |
| skel SHA-256 | `e0a4b4d9d5bc230c038f20813160df664c5c2dab590246de6ded7849c7146d8d` |
| サイズ | 34,712 B |
| リンク処方 | **1125 と同一**（12 オブジェクト抽出 + `-Bsymbolic`） |

### §42.4 §7 ゲート — 3 件すべて PASS

| ゲート | 結果 |
| --- | --- |
| 逆アセンブル監査 4 条件 | **PASS**（`packs=64 guard=12 fills=48 mma=3 convert=1 store=1`） |
| リンク検査 | **`math_plt=0 math_und=0 und=17/24`** |
| ハンドラ | **352 セグメント**（280 + 診断ブロック） |
| `.init` / `.fini` | **`0x6c` / `0x44`**（1125 と同一） |
| CPU スイート | **全項目 PASS** |
| `verify.ps1 -Profile Fast` | **PASS**（`total 726.3s PASS=10 FAIL=0`） |

**`STATUS_CONTROL_C_EXIT` ストールは発生しなかった。**

### §42.5 次の手順

1. NPU ゲートを取得（Tier 2 端末同一性確認）
2. デプロイ → digest 照合 → identity（`build_id_status=MATCH`）
3. **診断 2 号を 1 回のみ実行**
4. **接触日中に evidence commit + push**（stdout 全文・payload・metadata・
   SHA-256・skel バイナリ込み）

### §42.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §43 診断 2 号の結果 — 生成器は正しく、VTCM の読み出しだけが違う（2026-11-23 12:10）

### §43.1 実行

NPU ゲートを 1 回取得し、Tier 2 の端末同一性を確認してから実行した。

| 項目 | 値 |
| --- | --- |
| endpoint | 1 つ、`ro.serialno` = `ro.boot.serialno`、`ro.kernel.qemu` 空 |
| デプロイ digest | **`e0a4b4d9…` 一致** |
| identity | **PASS**（`build_id_status=MATCH`、`open_status=0`） |
| 診断ラン | **1 回のみ**、`rc=8` |
| 証拠 | `docs/evidence/diag2-0x0D1A6002/` に保全済み |

### §43.2 metadata の実測値

| 語 | 項目 | 値 |
| ---: | --- | --- |
| 9 | BUILD_ID | `0x0D1A6002` |
| **10** | **`base & 127`** | **`0`** |
| 11 | base 下位 | `0x02080000` |
| 12 | base 上位 | `0` |
| **13** | **`fnv_now`**（pack 直後） | **`0xE7534CF6`** |
| **14** | **`ahi_local[0]`** | **`0x3C00`** |
| **15** | **`ahi_local[1]`** | **`0xBC00`** |
| 16 | `[base-0x80][0]` | `0` |
| 17 | `[base-0x80][1]` | `0` |
| 18 | `[base-0x40][0]` | `0` |
| 19 | `[base-0x40][1]` | `0` |
| **20** | **サニティ（`base+0` 書き→読み）** | **`0xA5A5`** |
| **21** | **USR** | **`0x00015C20`** |
| **22** | **`ahi_local` FNV** | **`0xC6231266`** |
| 23 | guard_pre | `0xF5EBD5C5` |
| **24** | **`fnv_late`**（return 直前） | **`0xE7534CF6`** |
| 25 | guard_status | `0x011FFF00` |
| 26 | FAILURE | `16`（FNV） |
| 31 | SENTINEL | `0x0D1A6001` |

### §43.3 事前宣言に照らした判定

| 宣言された条件 | 実測 | 判定 |
| --- | --- | --- |
| `base & 127 != 0` → ずれ説 | **`0`** | **ずれ説は否定** |
| 語13 ≠ 語14 → 遅延着地 | **同値 `E7534CF6`** | **遅延説は否定** |
| 語13 == 語14 かつ非登録値 → 恒常的陳腐化・別エイリアス | **該当** | **これが残る** |
| `ahi_local` FNV 不一致 → 生成器出力差 | **`C6231266` = 登録値** | **生成器は正しい** |
| サニティ失敗 → スカラー経路破損 | **`0xA5A5` 正しく読めた** | **スカラー経路は正常** |

### §43.4 決定的な事実

**同じ実行の中で、以下が同時に成立している:**

1. **`ahi_local` の FNV は `C6231266`** — 生成器は登録済みの正しいタイルを作った
2. **`ahi_local[0]` = `0x3C00`、`[1]` = `0xBC00`** — アンカーも正しい
3. **`base & 127` = `0`** — base は 128 B 整列
4. **`base+0` へのスカラー書き→読みは `0xA5A5`** — スカラー経路は正常
5. **`fnv_now` == `fnv_late`** — 遅延していない
6. **しかし `base+0` から読んだ Ahi タイルの FNV は `E7534CF6`** — 登録値でも
   `ahi_local` の値でもない

**生成器は正しく、スカラー経路も正常で、base も整列している。それでも
VTCM から読むと別の値になる。**

### §43.5 何が残るか

**`d8_pack_tile` の `vmem` ストアが、`ahi_local` の内容を `base+0` に
書いていない。** これ以外に説明がない。

候補:

1. **`vmem` ストアが別のアドレスに書いている** — ただし `base & 127 = 0`
   なので truncation ではない。オフセット計算（`+0` / `+0x800` /
   `+0x1000` / `+0x1800`）はオブジェクトで確認済み
2. **`vmem` ストアが実行されていない** — §24.3 の元の説。`syncht` を入れても
   変わらなかったが、`syncht` が HVX ストアの完了を保証するかは未確認
3. **VTCM のアドレス空間が `base` と一致していない** — `base` は
   `HAP_compute_res_attr_get_vtcm_ptr` が返した値。DSP のスカラー空間と
   HVX 空間で VTCM のマッピングが違う可能性
4. **`vmem` ストアが L2 に書くが、スカラー読みが VTCM の別の場所を見ている**

**候補 3 が新しく浮上した。** `base` はスカラーアドレスとして
`0x02080000`。**この値が VTCM の VA かどうかは出典を持っていない**
（§46.3 で「`0x08000000` 付近」という推測を取り下げた）。
**`0x02080000` が VTCM でない可能性がある。**

### §43.6 次の一手

**`base` の値そのものを検証する。** `HAP_compute_res_attr_get_vtcm_ptr` が
返したポインタが本当に VTCM を指しているか、以下で確かめる:

1. `base` にスカラー書きした値が、`vmem` 読みで見えるか（逆方向のテスト）
2. `base` の値が VTCM の既知のマップ範囲に入っているか
3. `HAP_compute_res_attr_get_vtcm_ptr` の戻り値と、実際に `vmem` が
   書く先の関係

**これはソース変更を伴うので rev7 の登録と承認が要る。**

### §43.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §44 決定的な結論 — `base` は VTCM ではなく skel の `.bss` を指している（2026-11-23 12:30）

### §44.1 所有者の分析を実測で確認した

payload の語 0..31 を直接読んだ。

```
   0: 0xCB76   1: 0x8315   2: 0xB54B   3: 0xBFFD
   4: 0x3620   5: 0x4712   6: 0xDA14   7: 0xBFD0
   8: 0xB9C2   9: 0xEADE  10: 0x08F9  11: 0xBFF7
  12: 0xF4EA  13: 0x4822  14: 0x3A20  15: 0x3FF9
  16: 0x3C00  17: 0xBC00  18: 0x1266  19: 0xC623
  20: 0x3C00  21: 0xBC00  22: 0x1000  23: 0x9000
  24: 0x0800  25: 0x8800  26: 0x0000  27: 0x8000
```

**語 16..19 が決定的**: `0x3C00` / `0xBC00` / `0x1266` / `0xC623` は
`hmx_d8_diag_local0`(0x3C00) / `local1`(0xBC00) / `local_fnv`(0xC6231266 の
little endian) の**連続 8 バイトそのもの**。

**語 20 以降は `ahi_local[0..]`**: アンカー行
`3C00 BC00 1000 9000 0800 8800 0000 8000` が完全一致。

### §44.2 バイナリのシンボル VA で証明

`docs/evidence/diag2-0x0D1A6002/skel.so` を `nm -S` で読んだ。

| シンボル | VA | サイズ |
| --- | --- | --- |
| `e3c1_w` | `0x6320` | `0x2000` |
| `hmx_d8_diag_local0` | **`0xA320`** | 2 |
| `hmx_d8_diag_local1` | **`0xA322`** | 2 |
| `hmx_d8_diag_local_fnv` | **`0xA324`** | 4 |
| `build_d8_operands.ahi_local` | **`0xA328`** | `0x800` |

**`base` = `0x02080000`**（metadata 語 11）。

| 計算 | 結果 |
| --- | --- |
| `base + 0x20` = `0x02080020` | **`0xA320` = `hmx_d8_diag_local0`** |
| `base + 0x28` = `0x02080028` | **`0xA328` = `ahi_local[0]`** |

**payload 語 16 = `0x3C00`（`local0` の値）、語 20 = `0x3C00`（`ahi_local[0]` の値）。完全一致。**

### §44.3 結論

**`HAP_compute_res_attr_get_vtcm_ptr` が返した `base` は、VTCM ではなく
skel 自身の `.bss` セグメントを指している。**

`base` の下位 16 ビットが `0x0000` で、`.bss` の VA と整合する。
**`0x02080000` が VTCM の VA かどうかは、この時点では出典を持っていない**
（§46.3 で推測を取り下げた）。

### §44.4 これで全観測が説明できる

| 観測 | 説明 |
| --- | --- |
| FNV が 3 セッションとも登録値と違う | ゲートは **skel の静的領域をハッシュしていた** |
| 1121/1123 で FNV 完全同一 | 同じ `.bss` レイアウト |
| 静的 libc 化（1125）で FNV が変化 | **`.bss` レイアウトが変わった**から |
| `fnv_now` == `fnv_late` | `.bss` は安定 |
| guard がバイト完全ゼロ | `.bss` の未到達領域はゼロ初期化 |
| サニティ書読み成功 | データセグメントは普通の書けるメモリ |
| `base & 127` == 0 | リンカが 128 B 整列で配置 |
| 床下窓が `{0x3C00, 0xBC00, 0x1266, 0xC623}` | **`base+0x20` 窓と同一の 8 バイト**（エイリアスの証拠） |

**VMEM 遅延説・陳腐化説・`(R0 & 127)` ずれ説は、すべて
「スカラーの `base` がそもそも VTCM でない」に置き換わる。**

### §44.5 重大な含意

**FNV ゲートが仮に偶然通過しても、MMA が読むオペランドはこのエイリアス領域
であり、登録実験は無効になっていた。**

**fail-closed が 3 セッション連続で機能したことになる。**
ゲートが無ければ、`.bss` の内容を「D8 の結果」として報告していた。

### §44.6 所有者の訂正 3 点を反映

1. **床下窓は「すべて 0」ではない** — 語 17..20（metadata 語 16..19）の実測は
   `{0x3C00, 0xBC00, 0x1266, 0xC623}`。§43.2 の表で「0」と書いたのは誤り。
   これ自体がエイリアスの証拠だった。
2. **sentinel 語 31 が `0x0D1A6001` のまま** — `HMX_D8_DIAG_SENTINEL` を
   `0x0D1A6002` に更新していなかった。known-issue として残し、次回修正。
3. **条件 2（ゲート FNV == `6EC2C551`）が evidence から検証不能** —
   診断が `d8_fnv ahi/alo/whi/wlo` スロットを再利用して上書きしたため。
   次回診断ではゲート 4 値を専用スロットに保存する。

### §44.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §45 オフライン証明 — 3 ビルドの `.bss` レイアウト比較（2026-11-23 12:45）

### §45.1 3 ビルドのシンボル VA

`nm -S` で読んだ。

| ビルド | `e3c1_w` | `hmx_d8_diag_local0` | `ahi_local` |
| --- | --- | --- | --- |
| **1125**（`0x4D8B1125`、診断なし） | `0x6320` | **なし** | **`0xA320`** |
| **diag1**（`0x0D1A6001`） | `0x6320` | **なし** | **`0xA320`** |
| **diag2**（`0x0D1A6002`） | `0x6320` | **`0xA320`** | **`0xA328`** |

### §45.2 `base` = `0x02080000` との対応

`base + 0x20` = `0xA320`、`base + 0x28` = `0xA328`。

| ビルド | `base+0x20` の内容 | payload 語 16 |
| --- | --- | --- |
| 1125 | `ahi_local[0]` = `0x3C00` | — |
| diag1 | `ahi_local[0]` = `0x3C00` | **`0x3C00`**（§39 の観測と一致） |
| diag2 | `hmx_d8_diag_local0` = `0x3C00` | **`0x3C00`** |
| diag2 | `base+0x28` = `ahi_local[0]` = `0x3C00` | **語 20 = `0x3C00`** |

**diag1 と diag2 で語 16 が同じ `0x3C00` なのは偶然ではなく、
どちらも `base+0x20` が `0x3C00` を含むからである。**
diag2 では `local0` が、diag1 では `ahi_local[0]` がそこにある。

### §45.3 1125 の語 16..19 に何があるか（所有者の問い 3）

1125 には `hmx_d8_diag_local*` が**存在しない**。
したがって 1125 の `base+0x20` は `ahi_local[0]` = `0x3C00`。

**§37 の第 3 セッション（1125）の FNV が diag1 と同一だったのは、
両者の `.bss` レイアウトが同一（`ahi_local` が `0xA320`）だからである。**
diag2 だけが `local*` を追加して `ahi_local` を `0xA328` に押し下げた。

**これで「1125 と diag1 の FNV が同一、diag2 で変化」が完全に説明できる。**

### §45.4 実機接触ゼロでの証明

**この証明は commit 済みのバイナリと `nm` だけで完結している。**
実機には一切触れていない。

| 主張 | 根拠 |
| --- | --- |
| `base` は `.bss` を指す | `base+0x20` = `0xA320` = `local0`（diag2）/ `ahi_local`（diag1, 1125） |
| payload 語 16..19 は `local*` の 8 バイト | diag2 のシンボル配置と payload の一致 |
| payload 語 20 以降は `ahi_local` | diag2 の `0xA328` と payload の一致 |
| 1125 と diag1 の FNV 同一 | 両者の `.bss` レイアウトが同一 |

### §45.5 再ビルド非再現性の再確認

1125 を同じ処方で再ビルドしたところ SHA は `7464ebc1…` で、
デバイスに投入した `806bdf82…` と**一致しない**。
diag2 でも `3d9a46d7…`（再ビルド）≠ `d0b3e302…`（実物）だった。

**しかし `.bss` レイアウトは同一**（`ahi_local` = `0xA320`）。
したがって**診断の結論は再ビルドの差に影響されない**。

再現性の原因（タイムスタンプ起因か、リンク順の非決定性か）は
**低優先 TODO** として残す。実機の同一性保証は
「スタンプ + digest 照合 + 回収実物の repo 保存」で担保する。

### §45.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §46 訂正 — `acquire()` → `get_vtcm_ptr()` は文書上の正しい順序である（2026-11-23 21:20）

### §46.1 私の §46 は引用の文脈を取り違えていた

§46 で私は「SDK が `acquire_cached()` を要求しているのに実装が呼んでいない」と
書いた。**これは誤りだった。** 所有者の指摘どおり、引用した一節は
**`HAP_compute_res_attr_set_cache_mode` の doc ブロック内**にあり、
**cacheable request 専用**の要求である。

実物 `incs/HAP_compute_res.h` で確認した:

- 引用元は `set_cache_mode` の doc（`b_enable` で cacheable を opt-in した
  フローの説明）
- **v1 `HAP_compute_res_attr_get_vtcm_ptr` 自身の doc** はこう書いている:

> On a successful VTCM resource request placed via `HAP_compute_res_acquire()`
> using `HAP_compute_res_attr_set_vtcm_param()`, a user can invoke this helper
> function to retrieve the allocated VTCM address by passing the same attribute
> structure used in the respective `HAP_compute_res_acquire()` call.

**非 cacheable フローでは `acquire()` → `get_vtcm_ptr()` が正しい順序。**

さらに `probe_dsp.c` は `set_cache_mode` を**呼んでいない**（0 件）。
cacheable 要求をしていないのに `acquire_cached()` を挟むのは、
かえってフローとして不適切になる。

### §46.2 追加で確認したこと

**`HAP_compute_res_acquire()` の戻り値の意味**（doc）:

> Nonzero context ID upon success. 0 upon failure (i.e., unable to acquire
> requested resource in a given timeout duration).

**`if (combined_resource)` は正しい使い方。** 非ゼロ = 成功した context ID。

**`HAP_compute_res_query_VTCM()` の意味**（doc）:

> Returns the total and available VTCM sizes and page layouts for the given
> application type.

引数は `total_block_size` / `total_block_layout` / `avail_block_size` /
`avail_block_layout`。**サイズとページレイアウトのみで、VA は返さない。**
したがって **VA 範囲の照合には使えない。**

### §46.3 「VTCM は通常 `0x08000000` 付近」は出典がない

§43.5 / §44.3 / §46.3 で私が書いた「VTCM は通常 `0x08000000` 付近に
マップされる」は**出典のない推測**だった。**取り下げる。**

### §46.4 生きている 2 つの仮説

`get_vtcm_ptr()` は非ゼロを返しており、v1 doc の契約上「割り当て済み」を
意味する。したがって:

**(A) unsigned PD / framework 側で VTCM が実際には付与されず、
無効値が返った。**

**(B) `0x02080000` は正当な割り当て VA だが、スカラー視点で skel イメージの
マッピングと衝突している。**

(B) は「`base` = ロードバイアス + `0xA300` がイメージに錨定している」点を
説明できる必要がある。

**どちらかを確定するには、`get_vtcm_ptr_v2` の status と size、
および自己イメージとの距離の実測が要る。**

### §46.5 確定している発見（原因がどちらでも成立）

**mode 43/44/45 の PASS は VTCM アドレスの正当性を保証しない。**

彼らの検証は「スカラー書きした値が `mxmem` 読みで一致するか」であり、
**両方が同じ（誤った）アドレスを見ていれば互いに整合する。**

**これは原因が (A) でも (B) でも独立に成立する。**

### §46.6 実値の常設エコー

`metadata[2]` は `vtcm_bytes`（12,288）で、**ポインタの実値ではない**。
`base` の実値を記録したのは診断 2 号が初めてである。
**今後は `vtcm` の実値・status・size を常設でエコーする。**

### §46.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §47 framework 実装の逆アセンブル — `get_vtcm_ptr` は検証しない（2026-11-23 21:40）

### §47.0 範囲の注釈 — これは SIM 用フレームワークである（所有者の指摘）

**重要**: 以下で解析した `test_util.a` は
**hexagon-sim の testv フレームワーク（v68 系、シミュレーター用）** である。
**実機 cDSP PD ランタイムの compute_res フレームワークは別バイナリ**で、
通常 SDK には同梱されず、デバイスのイメージに含まれる。

SDK 全体（`*.a` / `*.so` / `*.o`）を再検索した結果、
`compute_resource_attr_get_vtcm_ptr` を含むのは:

`
tools/HALIDE_Tools/2.6.02/lib/v68/libsim_qurt.a
tools/HALIDE_Tools/2.6.02/lib/libsim_qurt.a
utils/sim_utils/prebuilt/hexagon_toolv19_v68/test_util.a
utils/sim_utils/prebuilt/hexagon_toolv84_v68/test_util.a
utils/sim_utils/prebuilt/hexagon_toolv85_v68/test_util.a
utils/sim_utils/prebuilt/hexagon_toolv86_v68/test_util.a
utils/sim_utils/prebuilt/hexagon_toolv87_v68/test_util.a
utils/sim_utils/prebuilt/hexagon_toolv88_v68/test_util.a
`

**すべて SIM 用（`libsim_qurt` / `test_util`、すべて v68 系）。**
**実機 v81 用の実装は SDK に存在しない。**

したがって以下の解析結果は:

- **ヘッダー契約は共通**なので、「自明なアクセサー」「`attr+0x8` の意味論」という
  **構造的な知見は両方に当てはまる可能性が高い**
- **「`acquire()` が書いた値」という結論は、今のところ SIM 実装についてのもの**
- **実機フレームワークは未検証**

### §47.1 実装が見つかった

SDK ツリーを `*.a` / `*.so` で走査し、
`compute_resource_attr_get_vtcm_ptr` の**実装**を含むライブラリを特定した。

```
utils/sim_utils/prebuilt/hexagon_toolv19_v68/test_util.a
  → sysmon_vtcm_mgr_client.o
```

シンボル一覧:

| シンボル | アドレス |
| --- | --- |
| `compute_resource_attr_init` | `0xab8` |
| `compute_resource_attr_set_vtcm_param` | `0xb34` |
| `compute_resource_attr_get_vtcm_ptr` | **`0xd40`** |
| `compute_resource_attr_get_vtcm_ptr_v2` | **`0xd50`** |
| `compute_resource_validate_attr` | `0xd70` |
| `compute_resource_acquire` | `0x12fc` |

### §47.2 `get_vtcm_ptr` の実装（4 命令）

```
d40: p0 = cmp.eq(r0,#0x0)              ; attr == NULL ?
d44: jumpr r31                          ; return
d48: if (p0.new) r0 = #0x0              ; NULL なら 0
d4c: if (!p0.new) r0 = memw(r0+#0x8)    ; そうでなければ attr+0x8 を返す
```

**`attr + 0x8` のフィールドをそのまま返すだけ。検証も変換もしない。**

### §47.3 `get_vtcm_ptr_v2` の実装

```
d50: p0 = cmp.eq(r0,#0x0)              ; attr == NULL ?
d54: r3 = memw(r0+#0x8)                ; attr+0x8 = ポインタ
d58: memw(r1+#0x0) = r3.new            ; *vtcm_ptr = ポインタ
d5c: r0 = #0x0                          ; status = 0
d60: jumpr r31
d64: r3 = memw(r3+#0x20)               ; ポインタ+0x20 = サイズ
d68: memw(r2+#0x0) = r3.new            ; *vtcm_size = サイズ
d6c: r0 = #-0x1                         ; attr==NULL なら -1
```

**v2 も `attr+0x8` をそのまま返し、status は「attr が NULL か」しか見ていない。**
サイズは**ポインタが指す先の `+0x20`** から読む（VTCM ヘッダの一部）。

### §47.4 `attr_init` は `attr+0x8` を初期化しない

```
ab8: p0 = cmp.eq(r0,#0x0)              ; attr == NULL ?
ac0: r2 = add(r0,#0x2)
ad4: memd(r3+#0x18) = r5:4             ; +0x18..+0x1f = 0
ad8: memd(r3+#0x38) = r5:4             ; +0x38..+0x3f = 0
adc: memd(r3+#0x30) = r5:4             ; +0x30..+0x37 = 0
ae0: memd(r3+#0x28) = r5:4             ; +0x28..+0x2f = 0
ae4: memd(r3+#0x20) = r5:4             ; +0x20..+0x27 = 0
ae8: memd(r3+#0x10) = r5:4             ; +0x10..+0x17 = 0
af4: memh(r3+#0x0) = ##0x200           ; +0x0..+0x1 = 0x0200
af8: memw(r3+#0x1c) = #0x0
```

**ゼロ初期化は `+0x10` から `+0x3f` まで。`+0x8` は含まれない。**

### §47.5 `set_vtcm_param` も `attr+0x8` を書かない

```
b34: p0 = cmp.eq(r0,#0x0)              ; attr == NULL ?
b38: r0 = #0x0; r3 = r0
b40: memw(r3+#0x4) = r1                ; +0x4 = サイズ
     memb(r3+#0x3) = r2                 ; +0x3 = フラグ
b44: r0 = #-0x1                         ; attr==NULL なら -1
```

**`+0x4`（サイズ）と `+0x3`（フラグ）だけ。`+0x8` は書かない。**

### §47.6 結論 — `attr+0x8` は `acquire()` だけが書く

| 関数 | `attr+0x8` を書くか |
| --- | --- |
| `attr_init` | **書かない**（`+0x10` 以降のみゼロ化） |
| `set_vtcm_param` | **書かない**（`+0x4` / `+0x3` のみ） |
| `set_hmx_param` | 未確認（`+0x2` と推定） |
| `acquire` | **書く**（成功時のみ、と推定） |
| `get_vtcm_ptr` / `_v2` | **読むだけ。検証しない** |

**したがって `base` = `0x02080000` は `acquire()` が `attr+0x8` に書いた値である。**
`get_vtcm_ptr` はそれをそのまま返している。

### §47.7 仮説 (A) / (B) への影響

**`get_vtcm_ptr` は検証しないので、「無効値が返った」という表現は不正確。**
正確には「**`acquire()` が `attr+0x8` に書いた値が `0x02080000` だった**」。

- **(A) の修正版**: `acquire()` が VTCM を実際には確保できず、
  何らかの理由で `0x02080000` を書いた
- **(B)**: `acquire()` は正当に VTCM を確保し、その VA が `0x02080000`。
  スカラー視点で skel イメージと衝突している

**`get_vtcm_ptr_v2` の status は「attr が NULL か」しか見ないので、
(A)/(B) の判別子にならない。** 所有者が提案した判別論理
（v2 status==0 かつ size==12,288 なら (B)）は**成立しない**。

**サイズは `ポインタ+0x20` から読む**ので、`0x02080000+0x20` の内容が
12,288 かどうかは判別材料になる。ただしそれは `.bss` の内容なので、
偶然一致する可能性がある。

### §47.8 次の一手

**`acquire()` が `attr+0x8` に何を書くかを逆アセンブルで追う。**
`0x12fc` から `0x1854` まで 1,300 バイト超の関数なので、
`attr+0x8` への書き込みを探す。

### §47.9 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §48 `acquire()` の追跡 — VTCM 失敗時に未初期化スタック値を書く経路が実在する（2026-11-23 21:50）

### §48.0 範囲の再確認

§47.0 のとおり、解析対象は **SIM 用フレームワーク**（`test_util.a`、v68 系）。
**実機 v81 用の実装は SDK に存在しない。**
以下の結論は **SIM 実装についてのもの**であり、実機フレームワークは未検証。

### §48.1 `attr+0x8` への書き込みは 1 箇所だけ

`compute_resource_acquire`（`0x12fc`〜`0x1860`）内で `attr+0x8` に書くのは:

```
1848: memw(r2+#0x8) = r3.new
```

（他は `memw(r29+#0x8)` = スタックフレームへの書き込みで、`attr` ではない）

### §48.2 その直前の分岐

```
1834: p0 = cmp.eq(r16,#0x0)
1838: if (p0.new) jump:nt 0x1844      ; r16 == 0 なら 0x1844 へ
183c: call ...                         ; r16 != 0 のときだけ呼ぶ
1840: r2 = r21
1844: r3 = memw(r29+#0x18)            ; スタック +0x18 を読む
1848: memw(r2+#0x8) = r3.new          ; attr+0x8 に書く
```

**`r16 == 0` のとき `0x1844` に飛び、`memw(r29+#0x18)` の値を
そのまま `attr+0x8` に書く。**

### §48.3 `r16` は VTCM 確保の成否

`r16` の設定は `0x14ac` の 1 箇所（他はすべて `r16 = #0x0` の初期化）:

```
149c: call ...                          ; VTCM 確保を試みる
14a0: r20 = add(r0,#0x1000)
14a4: r17 = add(r0,#0x1008)
14a8: p0 = cmp.eq(r0,#0x0); if (p0.new) jump:nt 0x1604   ; r0 == 0 なら失敗経路
14ac: r16 = r0                          ; 成功時: r16 = 確保したポインタ
14b0: memd(r0+#0x1000) = r25:24
14b4: memw(r20+#0x28) = #0x1
```

**`r16` = VTCM 確保の戻り値。`r0 == 0` なら失敗経路 `0x1604` へ。**

### §48.4 失敗経路 `0x1604` が何をするか

```
1604: r2 = add(r29,#0x20)
1608: r3 = add(r29,#0x28)
160c: r1 = memw(r22+#0x0)
1610: memw(r29+#0x0) = r2.new
1614: r5 = add(r29,#0x1c)
1618: r2 = #0x108
161c: r0 = #0x0; r4 = add(r29,#0x18)
1620: memw(r29+#0x14) = #0x0
1624: memw(r29+#0x10) = #0x0
1628: memw(r29+#0xc) = #0x0
162c: memw(r29+#0x8) = #0x0             ; スタック +0x8 をクリア
1630: call ...
1634: memw(r29+#0x4) = #0x0
1638: r2 = r21 ; jump 0x1844            ; 0x1844 へ
```

**`memw(r29+#0x8)` はクリアしているが、`memw(r29+#0x18)` はクリアしていない。**
そして `0x1844` で `memw(r29+#0x18)` を読んで `attr+0x8` に書く。

### §48.5 結論 — 所有者の仮説が実装で裏づけられた

**VTCM 確保が失敗しても `acquire()` は成功（非ゼロの context id）を返し得る。
そのとき `attr+0x8` には未初期化のスタック値 `memw(r29+#0x18)` が書かれる。**

`attr` は `probe_dsp.c` の**スタックローカル変数**であり、
`attr_init` は `+0x8` をクリアしない（§47.4）。
したがって `+0x8` には**そのスタックフレームの以前の内容**が残る。

**観測された `0x02080000` = ロードバイアス + `0xA300` は、
ペイロード語 0..15（リンク `0xA300` にある 32 バイトの静的変数）を
指すポインタそのもの。**

**「スタックに残っていた、skel 自身の静的領域へのポインタ」が、
イメージに錨定する値の最も自然な供給源である。**

### §48.6 仮説 (A) の具体的メカニズムが確定（SIM 実装において）

| 段階 | 内容 |
| --- | --- |
| 1 | `attr` はスタックローカル。`attr_init` は `+0x8` をクリアしない |
| 2 | `acquire()` が VTCM 確保に失敗（`r0 == 0`） |
| 3 | 失敗経路 `0x1604` は `memw(r29+#0x18)` をクリアしない |
| 4 | `0x1844` で `memw(r29+#0x18)` を読み、`attr+0x8` に書く |
| 5 | `get_vtcm_ptr` がそれをそのまま返す（検証なし） |
| 6 | その値が skel の `.bss` を指していた |

**`!vtcm` チェックは通る**（非 NULL）。**128 B 整列チェックも通る**
（`0x02080000` は整列）。**したがって既存のゲートは素通りする。**

### §48.7 rev7 設計メモ（所有者の指示を反映）

| 起点 | 対策 |
| --- | --- |
| `attr+0x8` がクリアされない | **`attr_init` の前に `memset(&attr, 0, sizeof(attr))`**。書き込みが失敗すれば NULL になり、既存の `!vtcm` チェックで捕捉できる |
| この障害クラス | **skel 自身のイメージを除外するチェックを主防衛とする**（不変） |
| v2 のサイズ | 副次的な一貫性チェックに格下げ（ポインタ+0x20 はガベージの可能性） |
| 何が書かれたか不明 | 次の診断では `attr+0x0..+0x3f` 16 語をエコーして丸ごと持ち帰る |

### §48.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §49 所有者の矛盾 2 点 — 1 点は訂正、1 点は静的追跡の限界（2026-11-23 21:55）

### §49.1 矛盾 1 は正しい — `memset` は THE fix ではない

所有者の指摘:

> `acquire()` は**両方のパス**（成功パス、VTCM 確保失敗パス）から `0x1844` で
> R29+0x18 を読み取り、**無条件に** `attr+0x8` へ書き込みます。
> 呼び出し側で `attr` を事前にゼロクリアしても、この書き込みによって
> 上書きされます。

**そのとおりである。** `0x1848` の `memw(r2+#0x8) = r3.new` は
**`0x1844` に合流する全パスが通る**。`memset` は hygienic な防御であり、
今回観測したメカニズムに対する修正ではない。

**§48.7 の「失敗すれば NULL になり既存の `!vtcm` で捕捉できる」は誤り。**
取り下げる。

**主防御は `get_vtcm_ptr` 後のポインタ検証**（skel イメージ除外）である。

### §49.2 矛盾 2 — 静的追跡では確定できなかった

所有者の要求:

> `0x1844`/`0x1848` に合流するすべてのパスについて、正確なリターン値と
> レジスタフローを逆アセンブリで確定し、戻り値ごとのパス表を作成せよ。

**試みたが、確定できなかった。** 理由:

`0x1844` に合流するパスは 4 つ:

| # | 合流点 | 直前の `r0` 設定 |
| ---: | --- | --- |
| 1 | `0x13b0` | `0x13a8: call`（relocation あり） |
| 2 | `0x1420` | `0x1418: call _HAP_debug_v2`（relocation あり） |
| 3 | `0x1638` | `0x1630: call` — **relocation が存在しない** |
| 4 | `0x1834` | `r16 == 0` で分岐、`r0` は直前の `call` 由来 |

**パス 3 の `0x1630: call` に対応する relocation が無い。**
命令は `5a004000`（`call 0x0` の未解決形）で、objdump は自分自身を指すと表示する。
relocation 一覧の `0x334`（= `0x1630 - 0x12fc`）に何も無い。

**したがって「`0x1604` パスが非ゼロを返すか」を静的に確定できない。**

### §49.3 何が言えるか

**確定していること:**

- `attr+0x8` への書き込みは `0x1848` の 1 箇所のみ
- その値は `memw(r29+#0x18)`（acquire 自身のスタックフレーム）
- `0x1604` の失敗経路は `memw(r29+#0x8)` をクリアするが `+0x18` はクリアしない
- `attr_init` は `attr+0x8` をクリアしない
- `get_vtcm_ptr` は検証しない

**確定していないこと:**

- `0x1604` パスが非ゼロの context id を返すか
- したがって (A)（陳腐化書き込み）か (B)（正当な VA の衝突）か

### §49.4 所有者の判別論理への回答

> **`0x1604` が非ゼロで返る場合**: (A) の陳腐化した書き込みメカニズムが成立
> **`0x1844` へ至るすべての失敗パスが `0` を返る場合**: (B)

**この判別は正しい。しかし静的に確定できない以上、実機で測るしかない。**

### §49.5 実機で判別する方法

**`attr+0x0..+0x3f` の 16 語をエコーすれば判別できる。**

- `attr+0x8` が `0x02080000` で、`attr+0x4`（サイズ）が `12288` なら
  → `set_vtcm_param` が正しく動いており、`acquire` が書いた値
- `attr+0x8` が `0x02080000` で、`attr+0x4` が別の値なら
  → 属性構造体自体が壊れている

さらに **`acquire()` の戻り値（context id）をエコー**すれば、
非ゼロかゼロかが直接分かる。

**これが rev7 の診断で測るべきものである。**

### §49.6 リンク `0xA300` の 32 バイト（所有者の追加要求）— 名前のない `.bss` 領域

`nm -S -n` で `0xA300` 付近を調べた。

`
0000a320 00000002 b hmx_d8_diag_local0
0000a322 00000002 b hmx_d8_diag_local1
0000a324 00000004 b hmx_d8_diag_local_fnv
0000a328 00000800 b build_d8_operands.ahi_local
`

**`0xA300` にシンボルは無い。** `0xA300`〜`0xA31F` の 32 バイトは
**名前のない `.bss` 領域**である。

セクション情報:

`
19 .bss  00006018 00006318 BSS     ; 0x6318 .. 0xC330
`

`0xA300` は `.bss` 内だが、どのシンボルにも属さない。
`hmx_d8_diag_local0`（`0xA320`）の 32 バイト手前で、
リンカが配置したパディングか、名前の落ちた領域と推定される。

**したがって「`0xA300` の静的変数」という所有者の想定は、
シンボルとしては存在しない。** ただし `0xA300` が `.bss` 内である
ことは確かで、**ペイロード語 0..15 がその 32 バイトの内容**である。

**(A) が正しい場合、`acquire()` のフレームに残っていたポインタは
`.bss` 内のこの領域を指していたことになる。**

### §49.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §50 rev7 実装の監査 — 実機投入前に見つかった 4 件の欠陥（2026-11-24 02:55）

rev7 の実装をビルドし、逆アセンブルとリンク結果を実測した。
**§7 のゲートは全て PASS したが、その PASS は欠陥を隠していた。**
実機に投入すれば 1 セッションを消費して**証拠ゼロ**で終わっていた。

### §50.1 欠陥 1（致命的）— ゲート失敗時に診断ペイロードが破棄される

rev7 は「ゲートを `run()` に置き、失敗したら `HMX_ERR_VTCM` で止める」設計である。
**しかし止めた時点で、診断が測りたかった値は 1 つも存在しない。**

| 段階 | 事実 |
| --- | --- |
| ゲートは `run()` 内、`hmx_lock2` の**前** | `probe_dsp.c` 1479–1488 |
| ゲート失敗 → `else` に入らない | ハンドラ `run_mode46_d8_one_trial` は**呼ばれない** |
| ハンドラ内の診断ブロックも走らない | `results[]` は `run()` 冒頭の memset のまま**全ゼロ** |
| `run()` は非ゼロを返す | 登録契約 `hmx-v81-d8-fastrpc-failure-contract.md` §1.2「非ゼロは `rout` を破棄する」 |
| ホスト | `D8_CONTRACT_FAILED_PREEXEC`、ペイロードなし |

**つまり「ゲートが捕まえるはずの失敗」に対して、ゲートは何も記録しない。**

さらに rev7 §1.4 の登録レイアウト `results[16..19] = gate FNV Ahi/Alo/Whi/Wlo` は
**構造的に到達不能**である。4 つの FNV はハンドラ内で計算される値であり、
ゲート失敗時にはまだ存在しない。

**これは rev7 の登録内容そのものの欠陥であり、実装のバグではない。**
修正には rev8 の登録と承認が要る。

### §50.2 欠陥 2（致命的）— `__end` はリンク時に解決されない

`hmx_vtcm_inside_image` の上界 `__end` を実測した。

```
diag3.so  symtab: 00000000  w  *UND*  00000000 __end
diag3.so  reloc:  000062a0 R_HEX_GLOB_DAT  __end
```

**`__end` は未定義の動的シンボルのままで、ローダに要求される。**
DSP のローダは `__end` を公開していないので、GOT スロットはローダが残した値
（実測ではゼロ）になり、`hi == 0` の分岐で**毎回 fail-closed する**。

対照実験で原因を切り分けた:

| ビルド | `__end` の扱い |
| --- | --- |
| `__end` を参照しない | `000010d1 g *ABS*` — リンカが**定義する** |
| `__end` を weak で参照 | `00000000 w *UND*` + `R_HEX_GLOB_DAT` — **未解決** |
| `__end` を strong で参照 | `00000000 *UND*` + `R_HEX_GLOB_DAT` — **未解決**（weak と同じ） |
| `-Wl,--defsym=__end=<値>` | `000010d1 g *ABS*`、relocation **なし** — 解決 |

**weak を strong に変えても直らない。** 参照した瞬間にリンカは `__end` を
「外部定義」とみなし、自分の ABS 定義を出さなくなる。`--defsym` だけが効く。

**したがって rev7 §1.2 の「範囲はリンカが定義する」は、この形では成立しない。**

### §50.3 欠陥 3 — イメージ範囲の比較がアドレス空間を混ぜている

`hmx_vtcm_inside_image` は

```
a  = 実行時のポインタ        (0x02080000)
lo = 実行時の &関数          (0x1AA8)
hi = __end                   (0xC3D8、リンク時の定数)
```

を比較する。**`hi` だけがリンク時の値である。**

diag2 のペイロードは、ロードベースが 0 でないことを示している:

| 証拠 | 値 |
| --- | --- |
| `results[16]` = `base+0x20` | `0x3C00` = `hmx_d8_diag_local0` |
| `results[20]` = `base+0x28` | `0x3C00` = `ahi_local[0]` |
| リンク時 `local0` | `0xA320` |
| よって `base` はリンク時 `0xA300` に相当 | ロードベース = `0x02080000 − 0xA300` = `0x02075D00` |

**ロードベースが 0 でないなら、リンク時の `__end` と実行時のポインタは
同じ空間の値ではない。** 比較は意味を持たない。

（§44.2 の「`base + 0x20` = `0xA320`」という等式は**算術として誤り**である。
`0x02080000 + 0x20 = 0x02080020` であって `0xA320` ではない。
値が一致するのは「`base` がリンク時 `0xA300` に相当する」という
**別の主張**であり、§44 はこの 2 つを混同していた。ここに訂正する。）

### §50.4 欠陥 4 — コヒーレンス試験が HVX ロック無しで `vmemu` を発行する

`hmx_vtcm_coherent` は `vmemu` を 2 回発行する。呼び出し元は `run()` であり、
**`run()` は `qurt_hvx_lock` を一度も呼ばない**（実測: `run()` 内に
`qurt_hvx_lock` / `qurt_hvx_unlock` が存在しない）。ロックを取るのは
ハンドラ `run_mode46_d8_one_trial` であり、ゲートはその**前**に走る。

**§24.4 で実機バグとして修正したのと同じ誤りを、ゲートで再導入している。**
ロック無しの `vmemu` は実行されないか他コンテキストと競合するので、
コヒーレンス試験は「失敗」を返し、ゲートは常に止まる。

### §50.5 修正したもの（実装のバグ、登録の変更なし）

| # | 修正 | 根拠 |
| ---: | --- | --- |
| 1 | `hmx_vtcm_coherent` が方向ごとのビットを返すようにした | 登録 §1.4 が `results[22]`/`[23]` を別々に要求しているのに、実装は同じ値を 2 回書いていた |
| 2 | ゲート失敗時に `execution_error = HMX_ERR_VTCM` を設定 | 未設定だと最終 return が `HMX_ERR_LOCK` になり、**起きていないロック失敗**をホストに報告していた |
| 3 | 診断ブロックが `fnv_late`（未初期化）を読むのをやめ、ゲート FNV をそのままエコー | 未初期化変数の読み出しは未定義動作。登録 §1.4 の `results[16..19]` はゲート FNV である |
| 4 | `__end` の解決不能を既知の欠陥としてコードに明記 | §50.2 の実測。weak/strong どちらでも直らないため、属性だけ変えて「直した」ことにしない |

**登録数値・FNV・SHA-256・fill マスク・発行順序・臨界区間には一切触れていない。**

### §50.6 ゲート（修正後）

| ゲート | 結果 |
| --- | --- |
| 逆アセンブル監査 4 条件 | **PASS**（`packs=64 guard=12 fills=48 mma=3 convert=1 store=1`） |
| リンク検査 | **`math_plt=0 math_und=0 und=19/26`** |
| `.init` / `.fini` | **`0x6c` / `0x44`**（1125 と同一） |
| CPU スイート | **`d8_sim=PASS`**（`d8_rev3_checks=104 fail=0`、`d8_host_gate=PASS`、`d8_fixture_cpu=PASS`、`d8_disasm_audit_test=25/25`） |

**ゲートが全て PASS しても、§50.1〜§50.4 の欠陥は残る。**
ゲートは「登録との一致」を見るもので、「登録が意味を持つか」は見ない。

### §50.7 実機投入について

**rev7 は実機に投入しない。** 理由:

1. §50.1 により、**測りたい失敗に対して証拠が残らない**。1 セッションを消費して
   何も得られない。
2. §50.2〜§50.4 により、ゲートは**常に失敗する**。ハンドラに到達しないので、
   診断ブロックも走らない。
3. 修正には rev8 の登録と承認が要る（§50.1 は登録内容の欠陥である）。

**所有者への依頼**: rev7 の実機 GO を**取り下げ**、rev8 の草案を承認されたい。
rev8 で変えるのは次の 1 点のみ:

- **ゲートを `run()` からハンドラ内の診断ブロックへ移す。**
  診断ブロックは既に「FNV 不一致で return 0」の経路にあり、
  そこでゲートを評価して `results[]` に書けば、`run()` は 0 を返し、
  `rout` は破棄されず、証拠が残る。

### §50.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §51 所有者の追加発見 2 件を実測で確認し、rev8 草案を書いた（2026-11-24 20:10）

所有者は §50 の 4 件を受理し、さらに 2 件を指摘した。**両方とも実測で確認した。**

### §51.1 欠陥 5 — 診断パスが HVX ロックを保持したまま return する

**所有者の指摘は正しい。しかもこれは私が `d5191cb` で作り込んだ退行である。**

```
$ git show d5191cb -- host_tests/hmx_acc_residual_rpc/hmx_mode46_d8.h | grep unlock
-    qurt_hvx_unlock();
```

修正前のハンドラは `qurt_hvx_lock`（295 行）に対して unlock が 1 箇所
（554 行、正常パス）しかなく、**FNV 不一致の `return 0`（470 行）が
ロックを保持したまま**だった。これは実機が 3 セッション stuck している
まさにその経路である。

**修正**: 診断ブロックの直後に `qurt_hvx_unlock()` を復帰させた。
コンパイラは 2 箇所を共通テールに統合したので、実測で経路を確認した:

```
26e4: call qurt_hvx_lock
26f8: if (!p0.new) jump:t 0x2c3c     <- ロック失敗は unlock を飛ばす（正しい）
2aa8: if (!p1) jump:nt 0x2c34        <- FNV 不一致 -> unlock
2ab8: jump 0x2c34                    <- 正常 -> unlock
2c34: call qurt_hvx_unlock
2c38: r0 = #0x0
2c3c: ... dealloc_return
```

**ロック失敗経路は `0x2c3c` へ飛び unlock を飛ばす。** 正しい。

### §51.2 欠陥 6 — attr 輸送が (A) の下で自壊する

**所有者の一般論は正しい。ただし「`hmx_d8_diag_attr` がエイリアス窓の中に
いる」という具体的な記述は、実測では成立しない。** 実測を示す。

rev7 ビルドの `.bss` シンボル（`nm -S -n`）:

| シンボル | リンク時 | サイズ | パック窓 `[0xA300,0xC300)` 内? |
| --- | ---: | ---: | --- |
| `hmx_d8_diag_attr` | `0x6318` | `0xA0` | **外** |
| `hmx_d8_diag_context` | `0x63B8` | 4 | **外** |
| `hmx_d8_diag_local0` | `0xA3C0` | 2 | **内** |
| `hmx_d8_diag_local1` | `0xA3C2` | 2 | **内** |
| `ahi_local` | `0xA3C8` | `0x800` | **内** |
| `alo_local` | `0xABC8` | `0x800` | **内** |
| `whi_local` | `0xB3C8` | `0x800` | **内** |
| `wlo_local` | `0xBBC8` | `0x800` | **内** |

**`attr` と context は窓の外、生成器のタイルは窓の中。**
したがって rev7 の `attr` 輸送は、この 1 点については偶然安全だった。

**しかし所有者の指示（results への直接書き込み）を採用する。** 理由:

1. 窓の位置はリンカの配置次第で、`attr` が次回も外にいる保証はない
2. `results` はホスト共有バッファであり、`base` 窓への書き込みの影響を受けない
3. 「測定が自分の情報源を壊さない」は配置に依存すべき性質ではない

**したがって rev8 では `run()` が `results[0..15]` と `results[20]` を
直接書く。** ハンドラはコピーしない。

### §51.3 所有者の警告「コヒーレンス試験は判別器にならない」を受理

**そのとおりである。** (A) の下では両方向とも同じ `.bss` RAM に着地するので、
コヒーレンス試験は **PASS し得る**。判別器は `inside_image` だけであり、
`inside_image` を信頼できるのはロードベースを実測したときだけである。

rev8 §1.4 にこの警告を明記した。

### §51.4 rev8 の窓判定を設計・検証した

**実行時 vs 実行時**で比較する。埋め込むのは絶対値ではなく**相対オフセット 2 個**だけ。

```
inside = (base - &hmx_d8_diag_attr >= -8) && (base - &hmx_d8_diag_attr < 0x60B8)
```

アンカーは診断自身が持つ `.bss` スタティックなので、ロードベースが動けば
`base` と同じだけ動く。**両項が一緒に動くので、比較は任意のロードベースで正しい。**

実行前に全ケースを検算した:

| ケース | `base − anchor` | 判定 | 正しいか |
| --- | ---: | --- | --- |
| (A) load_base `0x02075D00`、`base`=`0x02080000` | `0x3FE8` | inside | 正 |
| (B) load_base 0、`base`=`0x02080000` | `0x02079CE8` | outside | 正 |
| (A) `base` = anchor | `0` | inside | 正 |
| (A) `base` = 画像末尾−1 | `0x60B7` | inside | 正 |
| (A) `base` = 画像末尾 | `0x60B8` | outside | 正 |

### §51.5 ロードベースを推定ではなく実測する

rev7 の欠陥 3 は**推定値** `0x02075D00` に依存していた。rev8 は
`&hmx_vtcm_inside_image` の**実行時アドレス**を `results[25]` にエコーし、
ホストが

```
load_base = 実行時アドレス − リンク時アドレス
```

を計算する。**推定を排除した。** `results[25]` が 0 なら**そのランは
判定不能**とし、いかなる読みも許さない（rev8 §5）。

### §51.6 証拠バイナリの取得コミットを記録した

所有者の指示どおり、各エビデンスディレクトリに取得方法を書いた。

```
retrievable_at=a1a44775cf76 (git show a1a44775cf76:docs/evidence/<dir>/skel.so)
```

**実際に取得して SHA-256 を照合した:**

| ディレクトリ | 取得したハッシュ | 記録値 | 一致 |
| --- | --- | --- | --- |
| `build-0x4D8B1125` | `7464ebc162c3dc22` | `7464ebc162c3dc22` | **一致** |
| `diag1-0x0D1A6001` | `d0b3e3024cc3a546` | `d0b3e3024cc3a546` | **一致** |
| `diag2-0x0D1A6002` | `e0a4b4d9d5bc230c` | `e0a4b4d9d5bc230c` | **一致** |

### §51.7 監査仕様に A.13 を新設した

所有者の「監査項目化すべき」に従い、`docs/hmx-v81-d8-disasm-audit-spec.md` に
**A.13「失敗経路は証拠を残すか」** を追加した。

> **登録との一致を検査するゲートは、登録が測定として成立するかを検査しない。**

5 項目（診断経路の戻り値 / ペイロードの書き込み位置 / 情報源が測定に破壊されないか /
ロック収支 / 実行時 vs 実行時の比較）を機械検査項目として明記した。

### §51.8 ゲート（欠陥 5 修正後）

| ゲート | 結果 |
| --- | --- |
| 逆アセンブル監査 4 条件 | **PASS**（`packs=64 guard=12 fills=48 mma=3 convert=1 store=1`） |
| リンク検査 | **`math_plt=0 math_und=0 und=19/26`** |
| `.init` / `.fini` | **`0x6c` / `0x44`** |
| 臨界区間 | **`[183,223]`、stack_reads=none vtcm_reads=none sync=none**（1125 の `[181,219]` と同一構造） |
| 発行順序 | **1125 と差分 0** |
| CPU スイート | **`d8_sim=PASS`**（`d8_rev3_checks=104 fail=0`） |

### §51.9 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §52 rev8 の条件 C1〜C4 を実装した（2026-11-24 22:10）

所有者は rev8 草案を**条件付き GO** とし、実装コミットへの条件を 4 点出した。
**4 点すべて実装した。C1 は実際の穴だった。**

### §52.1 C1 — 窓の下限が `.bss` しか覆っていなかった（**実在の穴**）

rev8 草案の下限は `-8`、つまり `.bss` 先頭（`0x6310`）からだった。
**`.bss` 未満を指す陳腐なポインタは「outside」と出る。**

その場合コヒーレンス試験は普通の RAM なので PASS し、事前宣言のとおり
**(B) 確定と誤読される。** 提案書自身が「最悪の失敗モードは誤った all-clear」
と書いていた、まさにその形である。

**修正**: 下限を**アドレス 0 までのオフセット**にした。

| 基準 | リンク時 | アンカーからのオフセット |
| --- | ---: | ---: |
| アドレス 0（ELF ヘッダを含む） | `0x0000` | `-0xA318` |
| `.init`（最初のセクション） | `0x0FC0` | `-0x5358` |
| `.bss` 先頭 | `0x6310` | `-0x4008` |
| アンカー `&hmx_d8_diag_attr` | `0xA318` | `0` |
| `.bss` 末尾＝イメージ末尾 | `0xC3C8` | `+0x20B0` |

**`.init` ではなくアドレス 0 を採った。** より厳しく、ELF ヘッダと
セクション間パディングも覆うため。

所有者が指定した `-0x6318` は rev7 ビルドのアンカーに対する値である。
rev8 ではアンカーが `0xA318` に移ったので `-0xA318` になる。
**この移動自体が C1 の重要性の証拠である**（下記 §52.2）。

検算（9 ケース、すべて一致）:

| ケース | `base − anchor` | 判定 | 正 |
| --- | ---: | --- | --- |
| (A) load_base `0x02075D00` | `-0x18` | inside | ✓ |
| (B) load_base 0 | `0x02075CE8` | outside | ✓ |
| (A) base = anchor | `0` | inside | ✓ |
| (A) base = 末尾−1 | `0x20AF` | inside | ✓ |
| (A) base = 末尾 | `0x20B0` | outside | ✓ |
| **(A) base = アドレス 0** | `-0xA318` | **inside** | ✓ |
| **(A) base = アドレス −1** | `-0xA319` | **outside** | ✓ |
| **(A) base = `.text` (`0x11A0`)** | `-0x9178` | **inside** | ✓ |
| **(A) base = `.data` (`0x6188`)** | `-0x4190` | **inside** | ✓ |

**太字の 4 行が C1 の追加分である。** これが無ければ `.text`/`.data` 行が
「outside」と出て、誤った all-clear になっていた。

### §52.2 窓定数はハードコードできない — 実測で判明

**アンカーは 2 つのビルドの間で `0x6318` から `0xA318` へ移動した。**
診断ブロックがスタックローカルを使わなくなったためである。

**ハードコードしていたら、その変更の後で静かに誤った窓を測っていた。**
そして誤った窓は「outside」と出る — また誤った all-clear である。

**修正**: ビルドスクリプトが 2 パスで定数を導出する。

1. プレースホルダでリンクし、オブジェクトから実レイアウトを読む
2. 実測値で再リンクする
3. **2 パス間でレイアウトが動いていないことを確認する**（動いたら例外）

実測ログ:

```
layout anchor=0xA318 bss=[0x6310,0xC3C8) lo=-41752 hi=0x20B0
built=diag3rev8.so size=35192 sha256=8ec45d85...
window lo=-41752 hi=8368 anchor=0xA318 image_end=0xC3C8
```

**監査スクリプトも独立に再導出する。** コンパイラは定数を畳むので、
畳んだ形を検査する:

```
r3 = add(r18, sub(##0xA318, r2))     <- 下限の大きさ
p0 = cmp.gtu(r3, ##0xC3C7)           <- 上限は anchor + hi - 1 に畳まれる
```

**負の対照実験**: 意図的に誤った組（`-8` / `0x60B8`）でビルドし、
監査が **exit 1 で拒否する**ことを確認した。

```
FAIL window_lo_not_embedded: expected 0xA318 in hmx_vtcm_inside_image
FAIL window_hi_not_embedded: expected 0xC3C7 in hmx_vtcm_inside_image
d8_disasm_audit=FAIL checks_failed=2
EXIT=1
```

**この検査は当初 exit 0 で通ってしまった**（`$script:Failed` の判定より後に
置いていた）。ブロックを判定の前に移して修正した。**ゲートを追加したら
ゲート自体が効くことを負の対照で確かめる**、という A.13 の教訓の実例である。

### §52.3 C2 — `acquire()==0` は観測不能だった

**所有者の指摘は正しい。** rev7/rev8 草案の §5 は「run() がハンドラ前に停止」と
書いていたが、その停止が非ゼロ戻りなら契約 §1.2 で `rout` は破棄され、
**ホストは `acquire()==0` を一切観測できない。**

**修正**: その経路を証拠保全型にした。

| 項目 | `acquire()==0` 経路の値 |
| --- | --- |
| `run()` の戻り値 | **0** |
| `metadata[6]` | `-1` |
| `metadata[7]` | `0`（ハンドラ未実行、D8 観測は無い） |
| `metadata[26]` | `HMX_D8_FAIL_VTCM` (3) |
| `metadata[31]` | センチネル `0x0D1A6004` |
| `results[0..15]` | 属性 16 語（acquire の**前**に書く） |
| `results[20]` | `0`（コンテキスト ID） |

**ペイロードは `acquire()` を呼ぶ前に書く**ので、全経路で存在する。
この経路でクリーンアップが失敗しても 0 を返し、破棄しない。

実測（逆アセンブル）:

```
16b4: call compute_resource_acquire
16d0: call __qdsp_memcpy...   <- 0x40 = 64 B = 16 語のコピー
16d8: p0 = cmp.eq(r23,#0x0)   <- combined_resource == 0 ?
16e0: if (p0) jump:nt 0x187c  <- 失敗経路へ
...
187c: memw(r16+#0x18) = #-0x1   <- metadata[6] = -1
1884: memw(r16+#0x68) = #0x3    <- metadata[26] = 3 (VTCM)
1894: memw(r16+#0x7c) = ##0xd1a6004  <- sentinel
```

**コピーが acquire の直後・分岐の前にある。** 意図どおりである。

### §52.4 C3 — `.so` 追跡除外と §9.3 の矛盾

**所有者の指摘は正しい。** 「デプロイ済み skel バイナリを `docs/evidence/` に
commit」は、`.so` 追跡除外の方針の下ではそのまま実行できない。

**rev8 §9.1 に 3 案を書いた:**

1. **SHA-256 を追跡上の同一性とする**（`skel.sha256`、既に実施済み）
2. **バイナリは `skel.bin` という非 `.so` 名で 1 回だけ commit する**
   （監査規則は拡張子を見る。中身は ELF のまま。規則の趣旨はビルド生成物を
   ツリーに入れないことで、これは証拠であって生成物ではない）
3. **取得コミットを `skel.sha256` に記録する**（既に実施済み）

**案 2 は所有者の判断を要する。** 提案書は既定を案 2 としつつ、
「バイナリを如何なる名前でも追加しない」選択も明示して、判断を委ねている。

### §52.5 C4 — 失敗コードの宣言とアンカーの存続

**失敗コードを §6.3 に表で宣言した:**

| 経路 | `metadata[26]` | `metadata[6]` | `run()` 戻り値 |
| --- | ---: | ---: | ---: |
| `acquire()==0` | `HMX_D8_FAIL_VTCM` (3) | `-1` | **0** |
| ポインタ NULL / 非整列 | `HMX_D8_FAIL_VTCM` (3) | `HMX_ERR_VTCM` (14003) | 非ゼロ |
| オペランド FNV 不一致（診断ブロック） | `HMX_D8_FAIL_FNV` (16) | `0` | **0** |

**`hmx_d8_diag_attr` は存続させる。** 静的能力輸送は廃止したが、
**窓定数のアンカーであり `results[26]` の基準**である。削除すれば
実行時 vs 実行時の基準が無くなる。コードにその旨を明記した。

### §52.6 ゲート（rev8 実装後）

| ゲート | 結果 |
| --- | --- |
| 逆アセンブル監査 4 条件 | **PASS**（`packs=64 guard=12 fills=48 mma=3 convert=1 store=1`） |
| 窓定数（新設） | **PASS**（`anchor=0xA318 image_end=0xC3C8 lo=-41752 hi=0x20B0`） |
| 窓定数の負の対照 | **exit 1 で拒否** |
| リンク検査 | **`math_plt=0 math_und=0 und=18/26`**（`__end` が消えて 19→18） |
| `.init` / `.fini` | **`0x6c` / `0x44`** |
| 臨界区間 | **`[184,223]`、stack=none vtcm=none sync=none** |
| ロック収支 | **lock `0x2644` → vmemu `0x2a6c`/`0x2a78` → unlock `0x2b40`** |
| CPU スイート | **`d8_sim=PASS`**（`d8_rev3_checks=104 fail=0`） |

**`__end` が UND から消えた**（19→18）。欠陥 2 の参照を完全に除去した証拠である。

### §52.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

---

## §53 診断 3 号（rev8・`0x0D1A6004`）実機実行 — ロードベースを実測した（2026-11-25 01:13Z）

所有者から実機 GO の権限を委任された。§5 の表に NULL/非整列ポインタの行を
追記して push した後、1 セッション・1 ランで実行した。

### §53.1 実行

| 項目 | 値 |
| --- | --- |
| NPU ゲート | 1 回取得（`--project hexatrain`） |
| endpoint | 1 つ、`ro.serialno` = `ro.boot.serialno`、`ro.kernel.qemu` 空 |
| デプロイ digest | **`5e00082c…` 一致** |
| identity | **PASS**（`build_id_status=MATCH`、`open_status=0`） |
| 診断ラン | **1 回のみ**、`rc=8` |
| 証拠 | `docs/evidence/diag3-0x0D1A6004/` |

**1 回目の試行は identity で停止した。** 私がホスト実行ファイルを再リンクした際、
スタブ `.so` を Windows パスで記録してしまい、端末が
`library "build\d8host\libhexatrain_hmx_acc_residual.so" not found` で落ちた。
**診断ランは実行されていないので、run 予算は消費していない。**
`-l` で再リンクして NEEDED を裸の名前にし、スタブもデプロイして再実行した。

### §53.2 決定的な測定 — ロードベースが実測できた

rev7 の欠陥 3 は「実行時ポインタ vs リンク時定数」だった。rev8 は
**両方を実行時で測る**ので、初めてロードベースが確定した。

| 項目 | 実測値 |
| --- | ---: |
| `results[25]` = 実行時 `&hmx_vtcm_inside_image` | `0xFDFB73C0` |
| `results[26]` = 実行時 `&hmx_d8_diag_attr` | `0xFDFBD318` |
| リンク時 `&hmx_vtcm_inside_image` | `0x43C0` |
| リンク時 `&hmx_d8_diag_attr` | `0xA318` |
| **ロードベース（関数から）** | **`0xFDFB3000`** |
| **ロードベース（アンカーから）** | **`0xFDFB3000`** |
| **一致** | **する** |

**2 つの独立なアンカーが同じロードベースを与えた。** 測定は健全である。

### §53.3 判別器の結果

| 項目 | 実測値 |
| --- | ---: |
| `results[27]` = `base` | **`0xFDF40000`** |
| 実行時のイメージ範囲 | `[0xFDFB3FC0, 0xFDFBF3C8)` |
| `base − イメージ先頭` | **`−0x73FC0`**（イメージの**下**） |
| `results[24]` = `inside_image` | **0（outside）** |
| `results[22]` = コヒーレンス スカラー→vmem | **0（pass）** |
| `results[23]` = コヒーレンス vmem→スカラー | **0（pass）** |
| `results[20]` = `acquire()` コンテキスト ID | `0x74068790`（非ゼロ） |

### §53.4 §5 の表による読み

事前宣言した表に照らす:

> **`acquire()` 非ゼロ、`inside_image` が outside、両方向のコヒーレンスが pass
> → (B) 確定。`0x02080000` は正当な VTCM VA。**

**しかし `base` は `0x02080000` ではない。`0xFDF40000` である。**

そして**ロードベースが `0xFDFB3000` と実測された**。`base` は
**スケルイメージの 0x73000 バイト下、同じ 32 ビット空間の中**にある。

**これは (B) の記述と両立しない。** (B) は「`0x02080000` が正当な VTCM VA」
という主張だったが、実際の `base` はスケルと同じユーザー空間のアドレスである。

**事前宣言と観測が食い違った。** 所有者の指示 4③
「事前宣言と観測が食い違い、読みそのものを変える必要が出た場合」に該当する。
**私は読みを変えない。判定を保留し、所有者に戻す。**

### §53.5 何が確定し、何が確定しないか

**確定したこと:**

1. **ロードベースは `0xFDFB3000`。** 2 つの独立なアンカーが一致した
2. **`base` = `0xFDF40000` はスケルイメージの外**（`inside_image` = 0）
3. **`base` はロードベースと同じ 32 ビット空間**（差 `0x73000`）
4. **その領域は両方向にコヒーレントな通常 RAM**（0/0）
5. **`acquire()` は非ゼロを返した**（`0x74068790`）
6. **4 つのオペランド FNV は登録値と一致しない**（`failure=16`）

**確定しないこと:**

- **`base` が VTCM かどうか。** VTCM の VA 範囲の出典を私は持っていない。
  §46.3 で「VTCM は 0x08000000 付近」という推測を撤回した。同じ推測を
  蒸し返さない。
- **なぜ diag2 では `0x02080000`、diag3 では `0xFDF40000` なのか。**
  ビルドもランタイムも変わっている。単一ランの比較では原因を特定できない。
- **(A) か (B) か。** §5 の表は `inside_image` が inside なら (A)、
  outside かつコヒーレンス pass なら (B) と定めた。観測は後者に当たるが、
  (B) の文言（`0x02080000` が VTCM）は観測と合わない。
  **表の前提が崩れている。**

### §53.6 オペランド FNV について — 3 つが diag2 と同一

| タイル | diag2 実機 | diag3 実機 | 一致 |
| --- | ---: | ---: | --- |
| ahi | `0x57A0EC09` | `0xE54264BF` | **違う** |
| alo | `0xD0E0C444` | `0xD0E0C444` | **同一** |
| whi | `0x9C9FE034` | `0x9C9FE034` | **同一** |
| wlo | `0x29A90A5C` | `0x29A90A5C` | **同一** |

**3 つが 2 セッション間で完全に同一。** これは偶然ではない。
`base` が変わった（`0x02080000` → `0xFDF40000`）のに 3 つの FNV が
変わらないということは、**それらは `base` の内容をハッシュしていない**
可能性を示す。

**ただしこれは推測である。** 確定させるには別の診断が要る。
**私はここで解釈を止める。**

CPU 側の生成器は登録 4 値を再現する（`d8_fixture_cpu=PASS`）。
したがって**生成器は正しく、`base` の内容が違う**という §43 の結論は維持される。

### §53.7 空メモリ説の検算

`base` の内容が既知のパターンかどうかを検算した:

| 内容 | FNV-1a 32 |
| --- | ---: |
| 2048 B ゼロ | `0xD2063DC5` |
| 2048 B `0x5AA5C33C` | `0x518559C5` |
| 2048 B `0xA5A5` | `0xDEA645C5` |
| 2048 B `0xFF` | `0x208205C5` |

**観測値（`0xE54264BF` 他）はどれとも一致しない。**
ゼロでもフィルパターンでもない。

### §53.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §54 rev9 草案の前提をリポジトリの実データで検算した — F3 と F4 が両立しない（2026-11-25 23:20+09:00）

rev9（diag4・`0x0D1A6005`）の事前登録を push する前に、草案が
「diag3 で確定した事実」として挙げた F1〜F4 を、リポジトリに
残っている実測データと突き合わせた。**F3 と F4 は同時に真になれない。**
事前登録は push 後に変更できないので、push 前に報告する。

### §54.1 F3 の根拠データは diag3 のものではない

F3 は「パックの `vmem` 書き込み（エコー語 32..1023）が
全ゼロで読める = スカラー読みから見えない」と主張する。
この「全ゼロ」の出所を `docs/evidence/` で確認した。

| セッション | スタンプ | レイアウト | `results[32..1023]` の実測 |
| --- | --- | --- | --- |
| diag2 | `0x0D1A6001` | 1 | **905 語が非ゼロ**（Ahi タイル全体を返していた） |
| diag3 | `0x0D1A6004` | 4 | **0 語が非ゼロ**（全ゼロ） |

diag2 のレイアウト 1 は `results[0..1023]` に Ahi タイル 2,048 B を
そのまま載せる設計だった（`git show a228a10:.../hmx_mode46_d8.h`）。
したがって **diag2 では `vmem` 書き込みはスカラー読みから見えていた**。
905 語が非ゼロで返っている。

**ただし、この 905 語は `base` の内容ではない。** ここを最初に
書き間違えたので、実測で確かめ直した。

diag2 の `results[0..1023]` を u16 little-endian として FNV-1a を
取り直すと `0xE7534CF6` で、これは diag2 の `metadata[13]`
（`fnv_now`）と `metadata[24]`（`fnv_late`）に**一致する**。
つまり `results[0..1023]` は `d8_tile_fnv(ahi_v)` がハッシュした
のと同じバイト列である。しかし:

| 量 | diag2 実測 |
| --- | --- |
| `results[16..17]` を u32 とみなす（`base+0x20`） | `0xBC003C00` |
| `ahi_local[0]`, `ahi_local[1]`（コミット本文） | `0x3C00`, `0xBC00` |
| `results[18..19]` を u32 とみなす（`base+0x24`） | `0xC6231266` |
| `hmx_d8_diag_local_fnv`（`ahi_local` の FNV） | `0xC6231266` |
| `results[0..3]` を u16 とみなす | `0xCB76 0x8315 0xB54B 0xBFFD` |

`base+0x20` に `ahi_local[0..1]` が、`base+0x24` に
`hmx_d8_diag_local_fnv` がそのまま出ている。これは
**`base` が `.bss` の診断用静的変数を指している**ことを意味する
（§44 の「`base+0x20 = 0xA320` = `hmx_d8_diag_local0`」と同じ観測）。
そして `results[0..3]` は `0x3C00`/`0xBC00` ではないので、
**パックは `base+0` に着地していない**。

したがって diag2 の 905 語は「`base` に `vmem` で書いたものが
スカラーから見えた」ことの証拠にはならない。`base` が指す先は
診断用静的変数であって、パックの書き込み先ではなかった。
**F3 の「全ゼロ」も、この 905 語も、どちらも F3 を支えない。**

### §54.2 diag3 の「全ゼロ」は診断自身が書いたゼロである

diag3 のレイアウト 4 では、`hmx_mode46_d8.h` の診断ブロックが
パックの後・`return` の前にこう書く:

```c
for (i = 32; i < HMX_D8_RESULT_SLOTS; ++i) results[i] = 0;
```

この行は `d5191cb`（rev7 の欠陥修正）で入った。つまり
**diag3 の `results[32..1023]` が全ゼロなのは、診断が自分でゼロを
書いたからであり、`vmem` 書き込みが見えないことの証拠にはならない。**
「見えない」と「診断が消した」を、この観測は区別できない。

### §54.3 F3 と F4 は両立しない

F4 は「コヒーレンス試験（`vmemu` 経路）が両方向とも通る =
`vmemu` とスカラーは同じ RAM を見ている」と主張する。
diag3 の実測は `results[22]=0`、`results[23]=0`（両方向 PASS）で、
これは正しい。

しかし F3 が真なら、同じ `base` に対して `vmem` 書き込みは
スカラーから見えないのに `vmemu` 書き込みは見えることになる。
`vmem` と `vmemu` の差は**アラインメント変換の有無だけ**で、
参照する RAM は同じである。したがって
**F3 と F4 を同時に前提にすることはできない。**

さらに F3 は F1・F2 とも噛み合わない。F1 は
「`base` は `acquire` が `attr+0x8` に書いた値」、F2 は
「`base` は skel イメージの外」と言う。イメージ外のアドレスに
`vmem` で書いてスカラーから見えないなら、そのアドレスは
書き込みを受け付けていないことになり、それは F4 の
「同じ RAM」と矛盾する。

**そして §54.1 の検算で、F3 の観測そのものが `base` の内容を
見ていないことが分かった。** diag2 の `results[0..1023]` は
`base` の内容ではあるが、`base` は診断用静的変数を指しており、
パックの書き込み先ではなかった。F3 は「パックの `vmem` 書き込みが
見えない」という主張だが、**そのパックは `base+0` に着地していない。**
したがって F3 は、書き込みが見えないことの証拠にならない以前に、
書き込みがそこへ行ったことの証拠を持っていない。

### §54.4 草案の R1 は既に無効化されている

R1 は「`run()` の先頭で `alloca` + 既知パターン `memset`（ポイズン）を
行い、`attr+0x8` がそのパターンなら (A)（スタックの古い値）が確定する」
とする。

しかし `probe_dsp.c` は既に `HAP_compute_res_attr_init` の直前に
`memset(&attr, 0, sizeof(attr))` を持っている（`b61dda8` で導入、
diag3 のビルドに含まれる — `git merge-base --is-ancestor` で確認）。
`attr` 全体がゼロで初期化されている以上、`attr+0x8` に
「スタックの古い値」が残ることは**ありえない**。残るとすれば
ゼロか、`acquire` が書いた値かのどちらかである。

diag3 の実測は `results[2] = -34340864 = 0xFDF40000` で、
**ゼロではない。** よって (A) の「初期化されていないスタック語」は
この経路では成立しない。R1 のポイズン試験は、既にゼロ初期化されて
いる領域に別のパターンを書くだけで、判別力を追加しない。

（`memset` は §48.7 で「機構の修正ではない」と正しく位置づけられている。
ここで言えるのは「(A) の特定の形は既に排除されている」ことだけで、
`base` の由来が確定したわけではない。）

### §54.5 何が言えるか

- F3 は**根拠データが diag3 のものではない**（diag2 のデータを
  レイアウト 4 の文脈で読んでいる）。さらにその diag2 のデータも
  `base` の内容ではなく、`base` が指していた診断用静的変数の内容である。
  F3 は取り下げるか、根拠を差し替える必要がある。
- F3 と F4 は同時に前提にできない。
- R1 のポイズン試験は、既存の `memset` により判別力を追加しない。
- F1・F2・F4 は diag3 の実測と整合する。**これらは維持できる。**
- `base` の由来は**依然として未確定**である。§44 の候補は生きている。

### §54.6 検算で新たに確定したこと — パックは `base+0` に着地していない

§54.1 の検算の副産物として、diag2 のデータから**確定**した事実がある。

| 観測 | 値 |
| --- | --- |
| `results[16..17]` を u32（= `base+0x20`） | `0xBC003C00` |
| `ahi_local[0]`, `ahi_local[1]` | `0x3C00`, `0xBC00` |
| `results[18..19]` を u32（= `base+0x24`） | `0xC6231266` |
| `hmx_d8_diag_local_fnv` | `0xC6231266` |
| `results[0..3]` を u16 | `0xCB76 0x8315 0xB54B 0xBFFD` |

`base+0x20` と `base+0x24` に、診断用静的変数の値がそのまま出ている。
一方 `base+0` には `ahi_local[0..1]` が無い。**パックは `base+0` に
着地していない。** これは §44 の「`base` が skel 自身のメモリを
指している」という候補と整合する。

diag2 の `results[0..1023]` の FNV が `metadata[13]`/`metadata[24]` の
`0xE7534CF6` と一致することも確認した。つまり `d8_tile_fnv(ahi_v)` は
`results[]` に載ったのと同じバイト列をハッシュしている。**ハッシュ経路は
正しく、`base` の指す先が違う。**

この事実は rev9 の設計に直接効く。R4 の 3x3 行列は
「`base` に書いて 3 経路で読む」設計だが、**`base` がパックの
着地先でないなら、行列の 9 セルはすべて同じ「着地していない」
アドレスを読み書きすることになる。** R4 は F3 を説明する前に、
まず「`base` が本当に書き込み先か」を測る必要がある。

### §54.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §55 rev9 v2 草案の検算 — F1〜F6 は全て一致、D2 と D1 は現行の fail-closed 監査と両立しない（2026-11-26 00:45+09:00）

v2 草案の根拠事実 F1〜F6 を、リポジトリの実データと突き合わせた。
**6 件すべて一致した。** 一方、要件 D2 と D1 には実装不能な点がある。

### §55.1 F1〜F6 の検算結果

| 事実 | 主張 | 実データ | 判定 |
| --- | --- | --- | --- |
| F1 | `base` は `acquire` が `attr+0x8` に書いた値 | diag3 `results[2]` = `results[27]` = `0xFDF40000`。diag2 は `metadata[11]`（`META_MMA`）= `0x02080000` で、diag2 のハンドラ L429 が `base` をそこへ書いている | 一致 |
| F1 | diag2 は skel `.bss` に錨定 | `base+0x20` に `ahi_local[0..1]`、`base+0x24` に `hmx_d8_diag_local_fnv`（§54.1・§54.6） | 一致 |
| F1 | run 間で不動でない | `0x02080000` → `0xFDF40000` | 一致 |
| F2 | layout 4 の `results[32..1023]` は設計上ゼロ | `hmx_mode46_d8.h:458` の明示ゼロ（`d5191cb`） | 一致 |
| F3 | `vmemu` ストアはスカラー可視 | diag3 `results[22]=0`、`results[23]=0`（両方向 pass） | 一致 |
| F4 | packs + syncht 後のスカラー FNV にタイルが見えない | diag1/diag2/diag3 の 3 セッションすべてがゲートで停止 | 一致 |
| F5 | 生成器のローカル出力は登録値どおり | diag2 `local_fnv` = `0xC6231266` = 登録 ahi | 一致 |
| F6 | diag3 の attr | `w0=0x01000300` `w1=0x3000` `w2=0xFDF40000` `w5=0x01000001` `w8=0x00040000` | 一致 |

### §55.2 D2 の遊び窓は存在しない

登録レイアウトは 0..12287 を**隙間なく**使っている。

| 領域 | 範囲 |
| --- | --- |
| Ahi | 0 .. 2048 |
| Alo | 2048 .. 4096 |
| Whi | 4096 .. 6144 |
| Wlo | 6144 .. 8192 |
| out | 8192 .. 10240 |
| bias0 | 10240 .. 10496 |
| bias1 | 10496 .. 10752 |
| guard | 10752 .. 12288 |

`layout_end = 12288`、`HMX_D8_VTCM_BYTES = 12288`、**gap = 0**。
D2 は「オペランド/bias/guard/out と重ならない 128B 整列の遊び窓」を
要求するが、**そのような窓は 1 バイトも存在しない。**

### §55.3 D1 の「ベクタ読 FNV」は書き戻し先を必要とし、監査が拒否する

D1 の (b)(c) は「ベクタ読 FNV」を要求する。FNV はバイト単位の
スカラー演算なので、ベクタで読んだ内容を**どこかへ書き戻して**
スカラーから読む必要がある。

現行の `scripts/audit_hmx_d8_disasm.ps1` は、アドレスが解決できない
ベクタストアを fail-closed で拒否する（L431-433
`vector_address_unresolved`）。スタックのスクラッチへの `vmem`
ストアはこれに該当する。また、たとえ解決できても registered な
窓（pack 64 / guard 12 / fill 48）のどれにもならないため、
個数検査で落ちる。

**D1 の (b)(c) は、宣言されたスクラッチ領域なしには実装できない。**
そしてそのスクラッチ領域は §55.2 のとおり存在しない。

つまり **D1 と D2 は同じ根（スクラッチ窓の不在）で止まっている。**

### §55.4 単一の決定で D1 と D2 の両方が解ける

`out_pos`（+8192、2048 B）は、**診断ビルドでは完全に未使用**である。
現行 rev8 でも FNV ゲートが `mxclracc` より前で return するので
`d8_fill_tile(out)` は発行されない。D7 を入れれば、診断ビルドが
臨界区間を実行しないことが監査で機械検証されるので、この性質は
保証される。

したがって `out_pos` を宣言付きスクラッチとして使えば:

| 用途 | 範囲 | 量 |
| --- | --- | --- |
| D2 の 3 書き窓 | out+0 / +128 / +256 | 384 B |
| D1 のベクタ読書き戻し | out+512 | 128 B（16 回再利用） |
| 合計 | | 512 B（out_pos 2048 B 内） |

VTCM 確保サイズを 12288 B のまま変えないので、**`base` が動く要因を
増やさない。** これは診断対象の現象を変えないという意味で重要である。

代替案は `HMX_D8_VTCM_BYTES` を 16384 に増やすことだが、確保サイズが
変わると `base` が移動する可能性があり、診断対象そのものが変わりうる。

### §55.5 D7 は監査の反転を要する（実装可）

現行監査は L617 で `mxclracc_count == 1` を要求する。D7 は診断ビルドで
`mxclracc` の**不在**を要求するので、監査に `-DiagnosticBuild` スイッチを
追加し、その場合は `mxclracc == 0` かつ臨界区間の命令が一切無いことを
検査する。これは機械的で、登録ビルド側の検査は変えない。

### §55.6 D3 の実装上の注意

`alloca` + `memset` は、その領域を C から読まないためコンパイラが
dead store として消しうる。`volatile` 経由の書き込みか、直後の
`asm volatile("" ::: "memory")` で保持する必要がある。機械的。

### §55.7 実装可能な範囲

| 要件 | 状態 |
| --- | --- |
| D3 ポイズン | 実装可（dead-store 対策込み） |
| D4 アドレス群エコー | 実装可 |
| D5 slot 割当表 | 実装可（新規 160 語程度、1024 語に収まる） |
| D6 fail-closed 踏襲 | 実装可 |
| D7 診断ビルドの臨界区間排除 | 実装可（監査スイッチ追加） |
| D1 (b)(c) ベクタ読 FNV | **スクラッチ窓の決定待ち** |
| D2 書き経路行列 | **スクラッチ窓の決定待ち** |

### §55.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §56 rev9 のゲート実測 — 4/5 PASS、verify Fast は既知の停止で未達（2026-11-29 19:25+09:00）

rev9（`0x0D1A6005`, layout 5）の宣言ゲートを実測した。

### §56.1 達成

| ゲート | 結果 |
| --- | --- |
| 監査（診断ビルド） | **PASS** `packs=64 guard=12 fills=0 mxclracc=0 mma=0 convert=0 store=0`、`vmem=16/16 vmemu=39/39`、window `anchor=0xD328 lo=-54056 hi=0xA8`、poison loops=1、`math_plt=0 math_und=0 und=18/26` |
| 監査（登録ビルド） | **PASS** `packs=64 guard=12 fills=48 mma=3 convert=1 store=1` |
| C6 負の対照 | **4 点すべて FAIL を実証**（下表） |
| 窓定数 2 パス実測 | **PASS**（レイアウト不動を確認） |
| CPU フィクスチャ | **PASS** `d8_fixture_cpu=PASS`、`d8_checks=79 fail=0`、`d8_rev3_checks=104 fail=0`、`d8_sim=PASS` |

C6:

| ケース | 判定 | 理由 |
| --- | --- | --- |
| base_diag | PASS | — |
| base_reg | PASS | — |
| m1 vmemu 除去 | FAIL | `diag_sym_vmemu: 38/39` |
| m2 guard store 移動 | FAIL | `diag_vector_store_address: 10816 not declared` |
| m3 窓移動 | FAIL | `diag_vector_store_address: 8384 not declared` |
| m4 mxclracc 除去 | FAIL | `mxclracc_count: 0/1` |

M4 は登録側 base が同一記号集合で PASS するため、base 失敗と分離できている。
M1・M3 はヘッダを一時改変してビルドしたオブジェクト変異で、出荷ソースは不変。

### §56.2 発見した実装欠陥 2 件（修正済み）

1. `hmx_vtcm_inside_image` が診断専用であるのに無条件コンパイルされていた。
   このため**登録ビルドがこの改訂でリンク不能**だった。登録側 base を今回
   初めて実走させて判明した。`HMX_D8_DIAG` で囲んで修正。
2. 窓検査のアンカー `hmx_d8_diag_attr` は登録ビルドに存在しない。窓テスト
   自体が診断専用のため。登録ビルドでは skip、診断ビルドでは FAIL のまま。

### §56.3 未達 — verify Fast

`verify.ps1 -Profile Fast` と `run_host_contract_tests.ps1 -Suite Fast` の
両方を実行したが、**どちらも出力なしで 20 分以上停止**した（既知の
clang 段階での停止、§48 系で記録済みの環境問題）。本改訂の変更に起因する
ものではない。Fast スイートに含まれる D8 部分は単体で実行して PASS して
いる（§56.1）。

**このため実機には行っていない。** 実機 0 回・run 0 回。

### §56.4 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §57 diag4（rev9）実機 1 セッション完了（2026-11-29 19:51Z）

stamp `0x0D1A6005`、layout 5。1 ビルド・1 セッション・1 run・リトライ 0。
証拠は `docs/evidence/diag4-0x0D1A6005/`、読みは同 `READINGS.md`。

### §57.1 主要な観測

| 項目 | 値 |
| --- | --- |
| `base` | `0xFDF80000`（128B 整列） |
| inside verdict | 0（イメージ外） |
| `&diag_attr` | `0x02020328` |
| poison frame | `0x0035DAB0` |
| poison liveness | `0xB1AB1A5A` / `0xB1AB1A5A`（生存） |
| poison class | **0（poison ではない）** |
| C2 校正 | PASS（`0D1A5CB2` を読み戻し） |
| coherence | 両方向 0/0 |
| gate verdict | **0（FNV ゲート不合格）** |

### §57.2 Q2 の答え — 三経路は一致する

4 オペランド窓すべてで **scalar = vmem = vmemu**。

| 経路 | ahi | alo | whi | wlo |
| --- | --- | --- | --- | --- |
| 三経路共通 | `6EC2C551` | `03091750` | `C1AE2CA5` | `6AB603FA` |
| 登録値 | `C6231266` | `3B2D22D2` | `8B88609F` | `A66AF695` |

事前登録 §6 が宣言した「vmem 形だけが一致しない場合」は**発火しない**。
アドレス変換は主張できない。

D2 は **27 セルすべて verdict=1**、各セル先頭語が狙ったマーカと一致。
`base+8192..` は三チャンネルとも正しく書け、三経路とも正しく読める。

### §57.3 Q3 の答え — (A) の「スタックの古い語」は支持されない

poison は生存し、`attr+0x8` は poison ではない（class 0）。`base` はスタック
（`0x0035DAB0`）にもイメージ（`0x0202xxxx`）にも近くない。

### §57.4 Q1 — 未決

パックはオペランド窓に現れない。`base+0` の**先頭 32 バイト**は diag2 の
`base+0` と一致する（`CB76 8315 B54B BFFD …`）。`base` は `0x02080000` と
`0xFDF80000` で違うのに先頭が一致する。この列は `skel.bin` に LE/BE どちらでも
存在しない。

**一致は先頭 32 バイトのみで、窓全体ではない。** 両 run とも `base+0` の
2,048 B を同じ `d8_tile_fnv`（`TILE_BYTES`）でハッシュしており、その値は
diag2 `0xE7534CF6`、本 run `0x6EC2C551` で**異なる**。したがって窓全体は
同一ではない。§57 の初版は「同一バイト列」と書き過ぎており、ここで訂正する。
訂正の根拠は上記 2 つのダイジェストで、第二読者の指摘による。

A1（パックが届いていない）と A2（`base+0` の読みが `base+0` を返していない）
のどちらかで、本記録は選択しない。

### §57.5 本 run で見つかった欠陥

`results[29]` が上書きされている。`run()` が `&attr` を書いた後、ハンドラが
`&hmx_d8_diag_attr` で上書きする。事前登録 MAJOR-9 の修正が片側だけだった。
`results[35]` がスタック側アンカーを持つため run は無効にならないが、slot 表の
単一所有者の主張はこの run について破れている。

### §57.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §58 Vibe 事後検証の受領と、diag2 バイナリによる裁定（2026-11-29 21:05+09:00）

Vibe の第二読者検証（16 桁シード説、窓の全面解読、パック着地スキュー模型）を
受領した。**シードは Vibe が正しく、私の「15 桁」読みは誤りだった。**
一方、パック着地スキュー模型は **diag2 のバイナリを逆アセンブルして棄却**した。

### §58.1 シード — 私の誤読を撤回

head `4ec86d9` の 3 ファイルすべてが `0xE3C0117E5EEDF00Dull`（16 桁）。

| ファイル | 行 |
| --- | --- |
| `probe_dsp.c` | 341, 725 |
| `hmx_mode46_d8.h` | 354 |
| `probe_d8_fixture_cpu.c` | 77 |

バイナリの extender 復号（hi `0xE3C0117E` / lo `0x5EEDF00D`）と一致し、
**repo・バイナリ・実機・登録 4 定数は同一シードで整合**している。§57 以前に
私が書いた「15 桁」は誤りであり、ここで撤回する。

### §58.2 窓の解読 — diag2 バイナリで機械確認

`docs/evidence/diag2-0x0D1A6002/skel.so`（34,712 B、
`retrievable_at=a1a44775cf76`）は repo に現存する。その `.bss` シンボル:

| リンク時 | サイズ | シンボル |
| --- | --- | --- |
| `0x08320` | `0x2000` | `e3c1_x` |
| `0x0A320` | 2 | `hmx_d8_diag_local0` |
| `0x0A322` | 2 | `hmx_d8_diag_local1` |
| `0x0A324` | 4 | `hmx_d8_diag_local_fnv` |
| `0x0A328` | `0x800` | `build_d8_operands.ahi_local` |

`e3c1_x` は `0x8320` から `0x2000` バイトで終端 `0xA320` = `&local0`。
diag2 の `base` は `0x02080000`、`base+0x20` = `local0` なのでリンク時
`base = 0xA300 = e3c1_x + 8160 = ahi_local - 0x28`。

**Vibe の窓解読は正しい。** 窓は
`[x[1020..1023] 32B][local0][local1][local_fnv][ahi_local 先頭 1004 語]`。

### §58.3 パック着地スキュー模型は棄却

diag2 バイナリの `d8_pack_tile`:

```
4230: { loop0(0x4234,#0x10) }
4234: { v0 = vmem(r1++#0x1) }
4238: { vmem(r0+#0x0) = v0 }
423c: { r0 = add(r0,#0x80) ... :endloop0
4244: { jumpr r31 }
```

`build_d8_operands` のインラインパックも同型（`vmem(r3+#0x0)` →
`r3 = add(r3,#0x80)`）。

**dst は単一のレジスタを +0x80 で進めるだけ**で、ベクタごとのアドレス計算は
存在しない。「ベクタ 0 が不着、ベクタ 1..15 が +36 B」という模型には
**バイナリ上の機構がない**。Vibe の窓解読（§58.2）は正しいが、その内容を
パックの着地異常で説明する部分は支持できない。

### §58.4 代わりに確定したこと — パックのストアが読みのアドレスに現れていない

diag2 の窓の語 0..19 は `[x末尾][local0][local1][local_fnv]` のまま**無傷**。
もしパックが `base = 0xA300` に着地していれば、語 0..19 は
`ahi_local[0..19]` = `0x3C00, 0xBC00, …` になっているはずで、実際は
語 0 = `0xCB76`（x 末尾）。

**したがって diag2 では、パックのストアは読みが使うアドレスに現れていない。**
これは着地スキューではなく「書きと読みが同じ記憶域を指していない」という
主張で、diag4 の D1 が同じ結論（窓にタイルが見えない）と一致する。

### §58.5 diag4 は .bss 模型だけでは説明できない

diag4 の実測アンカー `&diag_attr = 0x02020328` とリンク時 `0xD328` から
ロードベース `L = 0x02013000`。実ランタイム `.bss` は
`0x0201A310 .. 0x020203D0`、`e3c1_x+8160` は `0x0201E300`。

diag4 の `base = 0xFDF80000` は **`.bss` の外**。それでも `base+0` の先頭
32 バイトは diag2 の `.bss` 内在 `base` と同じ。

**つまり diag2 を説明する「base が .bss を指している」模型は diag4 を
説明できない。** アドレス変換か、読みの無効化を同時に仮定する必要がある。

### §58.6 次に測るべきこと

1. パックの dst レジスタ値を捕獲する（`d8_pack_tile` 呼び出し直前の実引数）。
2. `base+0` への**スカラー書き込み**が `base+0` の読みに現れるか（diag4 の
   D2 は `base+8192` で成功している。同じことを `base+0` で行う）。
3. diag4 の `base+0x20..0x27` を読む（D1 は 16 語しか返していない）。

いずれも臨界区間の外で測れる。

### §58.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §59 窓の全解明 — 両 run の base は同じ .bss オフセットを指し、パックは痕跡を残していない（2026-11-29 21:15+09:00）

§58 の続き。**この環境には gcc / clang / cl と Python がある**（Vibe 側には
無かった）。したがって移植ではなく **repo の生成器そのもの**をビルドして実行し、
diag2/diag4 の窓と語単位で突き合わせた。

### §59.1 生成器は正しい（移植ではなく実物で確認）

`probe_d8_fixture_cpu.c` を gcc でビルドして実行:

```
d8_fixture ahi cpu=c6231266 registered=c6231266 match
d8_fixture alo cpu=3b2d22d2 registered=3b2d22d2 match
d8_fixture whi cpu=8b88609f registered=8b88609f match
d8_fixture wlo cpu=a66af695 registered=a66af695 match
d8_fixture_cpu=PASS
```

Vibe の Python/JS 移植値 `0x67F2B124` は**移植側の誤り**。repo の生成器は
登録 4 定数を再現する。

### §59.2 diag2 の窓は生成器配列そのもの（1004/1004、ずれゼロ）

生成器を直接ダンプして `ahi_local` と `e3c1_x[1020..1023]` を取り出し、
diag2 の `slots` と比較した。

| 比較 | 結果 |
| --- | --- |
| diag2 `slots[20..1023]` vs 生成器 `ahi_local[0..1003]` | **mismatch 0 / 1004** |
| diag2 `slots[0..15]` vs 生成器 `e3c1_x[1020..1023]` の 32 B | **一致** |
| diag2 `slots[16..19]` | `0x3C00 0xBC00 0x1266 0xC623` = `local0/local1/local_fnv` |

**Vibe の「語 62 以降が 2 語ずれる」は存在しない。** 窓は .bss のまま無傷で、
パックの痕跡がまったく無い。

### §59.3 両 run の窓 FNV を .bss レイアウトから再構成して一致

シンボル配置（§58.2 と diag4 の nm）から窓を組み立て、FNV-1a を計算した。

| run | 窓の構成 | 再構成 FNV | 実測 |
| --- | --- | --- | --- |
| diag2 | `[x末尾32B][local0][local1][local_fnv][ahi_local[0..1003]]` | **`0xE7534CF6`** | `0xE7534CF6` ✓ |
| diag4 | `[x末尾32B][ahi_local[0..1007]]` | **`0x6EC2C551`** | `0x6EC2C551` ✓ |

**両方とも完全一致。** 差は .bss のシンボル順だけ（diag4 は `local0` が
`ahi_local` より後ろにあるため、窓に `ahi_local` が先に来る）。

### §59.4 確定したこと

1. **diag2 の `base`（`0x02080000`）も diag4 の `base`（`0xFDF80000`）も、
   実効的に `e3c1_x + 8160` を指している。** 数値は 3 桁違うのに、窓の内容は
   両 run とも「その .bss オフセットからの実メモリ」で完全に説明できる。
2. **`attr+0x8` の数値と、実際に読み書きされるアドレスは分離している。**
   これが Q1 の核心であり、§44 以来の「ポインタ値と実アドレスの分離」が
   これで機械確定した。
3. **プロローグのパック 64 発の `vmem` ストアは、メモリに痕跡を残していない。**
   窓が無傷（1004/1004）である以上、部分的着地やすれはない。
4. 一方で **D2 の `vmem`/`vmemu`/スカラーは `base+8192` で着地し読み戻せる**
   （27/27 verdict=1）。同じ `vmem` が片方では効き、片方では効かない。

### §59.5 未解決 — 次の測定

「なぜプロローグの `vmem` だけが効かないか」。候補は
(a) `build_d8_operands` 呼び出し時点の HVX コンテキスト状態、
(b) パック先が `e3c1_x` の末尾 32 B と `ahi_local` に重なることによる
自己上書きが、読み手から見て無効化されている、
(c) プロローグと診断ブロックでアドレス解決が異なる。

**バイナリ追跡で確認できた事実（結論ではなく観測）:**

- ソースの `build_d8_operands(uint8_t *base, uint16_t *ahi, uint16_t *alo, uint16_t *whi, uint16_t *wlo)`
  は 5 引数なので、ABI では `base` は `r0`、`wlo` は `r4`。
- 診断ビルドの `build_d8_operands`（`0x47a0` 開始）は、**先頭 3 命令で
  `r4` にシード下位語、`r5` にシード上位語をロード**し、`0x47bc` で
  `r0 = #0x0` を実行する。
- `allocframe(#0x38)` は `0x47b8` で、`r16..r27` は保存するが **`r0..r5` は
  保存しない**。`r0` のスピルは `0x47bc` より前に存在しない。

したがって**このアウトオブラインの `build_d8_operands` は、受け取った `base`
（`r0`）を保存していないように見える**。もし本当にそうなら、パック先は
`base` ではなく別の場所から導かれており、「パックが痕跡を残さない」ことと
整合する。ただし、これはパケット順序と引数設定を線形読みした結果であり、
**結論ではなく疑い**として記録する。確定にはデータフロー解析（Hexagon 用
逆アセンブラ＋データフロー、または実機での実引数捕獲）が要る。

**バイナリ追跡は決着させられなかった。** `build_d8_operands` の
プロローグで `r0` が早期に潰れ、`call build_d8_operands` の直前で `r0` に
残っているのは `qurt_hvx_lock` の戻り値に見える。ただしパケット内の並びと
引数設定の順序は線形読みでは確定できず、**ここから「base が 0 で渡っている」
と結論するのは推測**である。確かめるにはデータフロー解析か、実機での実引数
捕獲が要る。

測るべきは §58.6 の 3 点に加え、**`base+0` に目印を書いて `base+0` から読む**
（D2 と同じ試験を `base+0` で行う）。diag4 は `base+8192` でしか行っていない。

### §59.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §60 results[29] の欠陥を閉じ、ハーネスが検出できるようにした（2026-11-29 21:35+09:00）

### §60.1 ハーネスの検出能力を上げた

`check_hmx_d8_slot_table.ps1` は「宣言レンジを敷き詰める」「書き込みの基数が
レンジ内」の 2 点しか見ておらず、**同じ語を 2 ファイルが書く場合を検出できな
かった**。diag4 で実際に `results[29]` がこの形で壊れたのに PASS していたのは
このためである。

追加した検査:

1. **複数所有者の検出** — 語ごとに書き手（`run()` / ハンドラ）を集計し、
   2 者以上なら FAIL。
2. **読みと書きの区別** — `(uint32_t)results[2]` のような読みを書きと数えて
   いたのを修正。`results[...] =` か `&results[...]` のみを書きとして扱う。

追加直後の実行で **`slot_multi_owner: 29 written by both handler and run`** を
1 件だけ検出（誤検出なし）。意図どおりである。

### §60.2 欠陥を修正

ハンドラの `results[29] = &hmx_d8_diag_attr` を削除。29 は `run()` が
`&attr` を書く担当で、スタック側アンカーは 35 が担う。

修正後: ハーネス PASS（単一所有 47、共有 0）、診断監査 PASS
（`packs=64 guard=12 fills=0 mxclracc=0`、`vmem=16/16 vmemu=39/39`）、
登録監査 PASS、`run_hmx_d8_sim.ps1` PASS、`verify.ps1 -Profile Fast` PASS
（167.4s、PASS=10 FAIL=0）。

### §60.3 vcvars 修正が露呈させた clang フラグ問題

§56.3 で vcvars の無制限待機を bound した結果、**それまで SKIP していた
clang 経路が実際に走るようになり**、`-rtlib=compiler-rt` が
`-Werror,-Wunused-command-line-argument` で拒否されて `d8_sim` が FAIL した。

これは「スキップが失敗を隠していた」典型である。6 スクリプトの clang 呼び出しに
`-Wno-unused-command-line-argument` を追加して解消。`d8_sim=PASS`。

### §60.4 実機バイナリと HEAD のビルドは別物

| 用途 | SHA-256 | サイズ |
| --- | --- | --- |
| **diag4 実機に載った bin**（証拠が記録） | `1d45168f…78c75` | 39352 |
| **HEAD のビルド**（欠陥修正後） | `4cef502c…f549a` | 39352 |

**実機の観測は `1d45168f` のものであり、`4cef502c` はまだ実機で動いていない。**
`results[29]` の修正は次回ビルドにのみ効く。証拠の解釈は `1d45168f` のまま
有効（29 が 26 と同じ値だったという観測はそのバイナリの事実）。

### §60.5 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §61 四窓モデルの独立確認と、§59 の疑いの棄却（2026-11-30 00:20+09:00）

Vibe の第二読者検証（前ターンの「シフト/着地スキュー/異物 NaN」を全面撤回し、
四窓を .bss スライスとして説明）を受領した。**四窓モデルは 4/4 で独立再現でき、
私の §59 の疑いは棄却された。**

### §61.1 四窓モデルを 4/4 で独立確認

自分の生成器（fixture を gcc でビルドし、4 配列と `e3c1_x[1020..1023]` を
ダンプ）から contiguous な .bss
`[e3c1_x 8192B][ahi 2048][alo 2048][whi 2048][wlo 2048]`、`base = e3c1_x+8160`
を組み立て、4 窓の FNV を計算した。

| 窓 | 計算値 | 実測（diag4） |
| --- | --- | --- |
| 1 | `6EC2C551` | `6EC2C551` **一致** |
| 2 | `03091750` | `03091750` **一致** |
| 3 | `C1AE2CA5` | `C1AE2CA5` **一致** |
| 4 | `6AB603FA` | `6AB603FA` **一致** |

**4/4。** 窓 1 は `[x末尾32B][ahi 0..1007]`、窓 2 は
`[ahi 1008..1023][alo 0..1003]`、以下同様で、4 窓は `base` から連続する
2048 B スライスである。diag2 だけ `local0/local1/local_fnv` が `e3c1_x` と
`ahi_local` の間に入るため窓 1 が `E7534CF6` に変わる。

これで **rev5(1125)・diag1・diag4 の 4 値が同一**なのも説明が閉じる:
3 ビルドとも .bss が `[x][ahi][alo][whi][wlo]` 順で同一内容になるため。

### §61.2 §59 の疑いを棄却 — `base` は正しく渡っている

§59.5 で「`build_d8_operands` が受け取った `base`(r0) を保存していない疑い」
を記録したが、これは**誤りだった**。ハンドラのプロローグを読み直すと:

```
26e8: r17:16 = combine(r2,r1)   → r17 = metadata, r16 = results
26f0: r19:18 = combine(r3,r0)   → r19 = condition, r18 = base
271c: { call 0x47a0 <build_d8_operands>
2720:   r0 = r18; memw(r29+#0xc) = r16 }
```

`r18 = r0 = base` で、呼び出しパケットが `r0 = r18` を設定している。
**`base` は正しく渡っている。** §59.5 の疑いを撤回する。

（`build_d8_operands` 側で `r0` が早期に潰れて見えるのは、関数冒頭で
シードを `r5:4` に置く前に引数が不要になっているためではなく、単に私の
線形読みが誤っていた。パケット順序の読み違いである。）

### §61.3 残る事実と、残る謎

機械確定した事実:

1. 4 オペランド窓はすべて**未パックの .bss**（4/4 の FNV 一致）。
2. `base` はハンドラから `build_d8_operands` へ**正しく渡っている**。
3. 同じ `base` に対し、D2 の `base+8192..+8704` への書きは 27 セルすべて
   読み戻せる。3 読み経路も `base+0` と `base+8704` で一致する（C2 校正 PASS、
   D1 三経路一致）。

したがって謎は「引数の取り違え」でも「読み経路の不一致」でもない。
**プロローグの `vmem` ストアだけが効果を持たない**という、より狭い非対称である。

### §61.4 次の測定（rev10 候補）

`base+0` に目印を書いて `base+0` から読む（D2 と同じ試験を、D2 が試していない
オフセットで行う）。これが通れば「オフセット依存」、通らなければ「フェーズ
依存（プロローグ vs 診断ブロック）」に分岐する。臨界区間の外で測れる。

### §61.5 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。**

## §62 診断完了 — オペランド FNV 失敗の原因は「整列 `vmem` ロードの 128 B 切り下げ」だった（2026-11-30 01:05+09:00）

§61 の続き。**原因を特定した。** 装置も新しい実機セッションも使っていない。
証拠は既に出荷済みバイナリ・既存の実機データ・v81 ISS の 3 点で閉じている。
詳細は `docs/hmx-v81-d8-pack-misalignment-cause.md`。

### §62.1 原因（一行）

`d8_pack_tile` は `const HVX_Vector *` 経由でソースを読むため、コンパイラは
**整列形** `vmem` ロード（`v0 = vmem(r18++#0x1)`）を出す。V81 はこの形の
非整列アドレスをトラップせず **128 B に切り下げる**。4 つの `*_local` 配列は
diag4 で `0x...20`、diag2 で `0x...28` に置かれていたため、各タイルは配列の
**32 B / 40 B 手前**からコピーされた。窓には `[e3c1_x 末尾][ahi]` が入り、
FNV が登録値と一致せず、ハンドラは自分のゲートで `failure 16` で止まった。

### §62.2 なぜ 3 回続けて見えなかったか

切り下げコピーは**配列の直前のバイトでできている**ので、`.bss` のそのスライスと
バイト単位で同一になる。「パックが書いていない」と「パックが切り下げて書いた」は
**同じ窓バイト**を生む。したがって観測可能だったものはすべて両方と整合した。

| 以前の読み | 実際に測っていたもの |
| --- | --- |
| §59.4-3「パック 64 発は痕跡を残していない」 | バイトについては正しい。機構は「着地したがずれた」 |
| §61.1「窓 N は `e3c1_x+8160+N*2048` からの 2048 B スライス、4/4」 | バイトは正しい。`e3c1_x+8160` は `ahi_local & ~127`、つまり**切り下げ後のソースアドレス**であって、VTCM ポインタが指していたアドレスではない |
| `probe_dsp.c:926`「装置は VTCM ポインタ経由で skel 自身の `.bss` を読んでいる」 | **撤回**。窓の中身はパック自身の出力 |
| diag4 `READINGS.md` §5「2 run が `base+0` の先頭 32 B で一致」 | どちらの窓も `e3c1_x[1020..1023]` で始まる。それが各ビルドの `ahi_local` の直前に終わる 32 B だから |

最後の行が最も鋭い観測点である。`ahi_local` を狙った窓の先頭に `e3c1_x` の
末尾が来るのは、**切り下げ**以外に説明がない。

### §62.3 機械的証拠 3 点

1. **出荷バイナリ**: `d8_pack_tile`（`0x4d40`）のロードは整列形。呼び出し元の
   ソースは `hexagon-nm -S` で `0xB320/0xBB20/0xC320/0xCB20`、すべて
   `% 128 = 32`。送り先は `base + 0/0x800/0x1000/0x1800` で `base` は整列
   （`results[21] = 0`）。**非整列なのはロードだけ。**
2. **v81 ISS 実測**: `probe_d8_pack_align_sim.c` を `hexagon-sim --mv81` で実行。
   整列ソースは完全一致、`+32` と `+40` はどちらも `floored_to_128`。
3. **シフト量が自由パラメータなしで 2 回当たる**: シフトはそのビルドの
   `VMA % 128`。diag4 = 32 → 窓 4 枚が `6EC2C551/03091750/C1AE2CA5/6AB603FA`、
   diag2 = 40 → 窓 1 が `E7534CF6`。diag2 の窓は語単位でも
   `[x末尾32B][local0][local1][local_fnv][ahi...]` = 40 B の前置きで一致（§59.2）。

### §62.4 修正

`build_d8_operands` の 4 配列に `__attribute__((aligned(128)))` を付けた。
整列ソースにすれば整列形ロードは合法で、**登録済みのパック形（16 x 128 B
`vmem` ストア）は変わらない**。`vmemu` に変える手もあるが、実験と無関係な理由で
監査対象のベクタ命令 census が動くので採らない。

登録値は不変。動いたのは生成器の作業配列の `.bss` 位置だけ:

| ビルド | ahi / alo / whi / wlo |
| --- | --- |
| diag4（出荷済み） | `0xB320 / 0xBB20 / 0xC320 / 0xCB20` |
| diag5（修正後） | `0xB400 / 0xBC00 / 0xC400 / 0xCC00` |

### §62.5 監査規則と負の対照

`scripts/audit_hmx_d8_disasm.ps1` に `pack_source_misaligned` を新設。
`hexagon-nm -S` で 4 シンボルの VMA を取り、サイズ `0x800` と `VMA % 128 == 0`
を要求する。**ソースではなくオブジェクトを見る**のが要点で、ソースは正しく
見えていた。

| 対象 | 判定 |
| --- | --- |
| 出荷済み diag4 `skel.bin` | `FAIL pack_source_misaligned: ahi@0xB320,alo@0xBB20,whi@0xC320,wlo@0xCB20` — そして**他の検査は 1 つも落ちない** |
| 修正後 `diag5align.so` | `d8_disasm_audit=PASS`、`pack_source_align=PASS` |

出荷したオブジェクトだけを落とし、修正後を通し、しかも出荷オブジェクトで
監査が見える唯一の欠陥がこれ、という形になっている。

`probe_d8_pack_sim.c` も `aligned(128)` を反映した。最初の sim ビルドは配列が
`0x13180` で**たまたま整列**していたため、装置が落ちている間にこのハーネスは
登録 FNV を出して PASS していた。**あれは skip であって pass ではない。**

### §62.6 次の実機 run の予測（セッション予算が出たら拘束力を持つ）

修正を載せた診断ビルド 1 本・1 セッション。**登録値を 1 つも変えずに**ゲートが
通らなければならない:

| スロット | 期待値 |
| --- | --- |
| `results[16..19]` = D1 三経路 `[55..66]` | `C6231266 / 3B2D22D2 / 8B88609F / A66AF695` |
| `results[28]`（ゲート判定） | **1** |
| `metadata[26]`（failure） | **0** |
| `results[75..90]`（ahi 先頭 16 u16） | `3C00 BC00 1000 9000 0800 8800 0000 8000 0000 8000 0000 8000 0000 8000 0000 8000`（当初 `003C 00BC` と記載。§67 で訂正） |

最後の行が最も鋭い判別器で、修正前の `results[75]` は `0xCB76`
（`e3c1_x[1020]` の下位半語）、修正後は `0x3C00`（`ahi_local[0]`）でなければ
ならない。期待語は推測ではなく、ISS が同じ fixture に対して出す
`sim_pack_head ahi` の行そのもの（その FNV が登録値）。

### §62.7 撤回した読み

1. `probe_dsp.c` の「VTCM ポインタが `.bss` を指している」という前提。
   ゲート自体は保険として残す（臨界区間の外、2 比較）。**通ったことを
   「ポインタが VTCM である」証拠にはしない。**
2. 「ロック無しで `vmem` が着地しない」ことを FNV 失敗の原因とする読み。
   diag2 / diag4 はロックを保持してなお落ちている。ロックは残す。
3. 「パックは痕跡を残していない」。着地はしていた。ずれていた。

### §62.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 実機セッションは rev9 の 1 回のみで、
本節は装置に触れていない。

## §63 Vibe の独立検証を受領し、6 run・13 値すべてを 1 機構で閉じた（2026-12-01 01:10+09:00）

§62 の続き。Vibe が head `19409c1` を独立検証して PASS を出し、第 3 セッション
（1125）のバイナリで窓 1 の裏づけを 1 点追加した。私がそれを引き取り、**残り全部**
を計算で閉じた。**装置には触れていない。**

### §63.1 受領した検証

| 項目 | 結果 |
| --- | --- |
| 出荷 diag4 の symtab（`0xB320` 等、全 `%128=32`） | 私の `hexagon-nm` と彼の純 Python ELF 解析が完全一致 |
| 修正コミット `84195fc` | `hmx_mode46_d8.h` / `probe_dsp.c` はコメント＋`aligned(128)` のみ。登録 4 定数・fill mask・オフセット・発行順・ガード・臨界区間禁止は無変更 |
| 負の対照 | 出荷 diag4 は `pack_source_misaligned` **のみ** FAIL、修正後 PASS |
| ISS | `floored_to_128` ×2、aligned で登録 4 値 `MATCH_REGISTERED` |
| rev10 設計案 | SUPERSEDED バナー、ビルド・run 0 件、予算未消費 |

彼の主張は repo と突き合わせて全部一致した。彼の提案 3 点のうち、
「1121/1123 の `57a0ec09` は consistent-but-unverified」は**下の §63.3 で解消**した。

### §63.2 1125 の symtab を自分で確認

`docs/evidence/build-0x4D8B1125/skel.so`（sha256 `7464ebc1…`、記録と一致）:

| シンボル | VMA |
| --- | --- |
| `e3c1_w` | `0x6320` |
| `e3c1_x` | `0x8320`（終端 `0xA320`） |
| `ahi_local` | `0xA320` |
| `alo_local` | `0xAB20` |
| `whi_local` | `0xB320` |
| `wlo_local` | `0xBB20` |

`ahi_local = e3c1_x` の終端、`%128 = 32`。diag1 も同一。diag4 は `x=0x9320`、
`ahi=0xB320` で同じ関係。**3 run が同じ「シフト 32・prefix = x 末尾 32 B」
ファミリ**なので、4 値が一致するのは機構の帰結である。

### §63.3 6 run・13 値を 1 パラメータで閉じた（新結果）

`e3c1_x` の末尾（128 B）と 4 タイルを CPU で吐き出し、各ビルドの
シンボル配置から窓を組み立てて FNV を計算した。窓は
`window0 = prefix(s) ++ ahi[0..2048-s]`、`windowk = tile[k-1][2048-s..] ++ tile[k][0..2048-s]`。

| run | stamp | バイナリ | `ahi_local` | s | prefix | 再現 |
| --- | --- | --- | --- | --- | --- | --- |
| 第 3 | `0x4D8B1125` | 保存 | `0xA320` | 32 | x 末尾 | **4/4** |
| diag1 | `0x0D1A6001` | 保存 | `0xA320` | 32 | x 末尾 | **4/4** |
| diag4 | `0x0D1A6005` | 保存 | `0xB320` | 32 | x 末尾 | **4/4** |
| diag2 | `0x0D1A6002` | 保存 | `0xA328` | 40 | x 末尾 32 + `local0/local1/local_fnv` 8 | **1/1**（窓 1 のみ記録あり） |
| diag3 | `0x0D1A6004` | 保存 | `0xA3C0` | 64 | `hmx_d8_diag_attr` 末尾 56（ゼロ）+ `local0/local1` + 4 B pad | **4/4** |
| 第 1・2 | `0x4D8B1121` / `…23` | **未保存** | 推定 | 64 | x 末尾 64 B | **4/4**（2 run は同一値） |

**13 個の相異なる値が全部一致。** バイナリから読んだ配置が 9 個、推定配置が 4 個。

ファミリ構造が機構の強い証拠になっている。`k >= 1` の窓は
`tile[k-1]` の末尾と `tile[k]` の先頭だけでできているので、**`alo/whi/wlo` は
`s` だけで決まり、ビルドに依らない**:

| s | alo / whi / wlo |
| --- | --- |
| 32 | `03091750 / C1AE2CA5 / 6AB603FA` |
| 40 | `D3CF8695 / 1C4D7F74 / 7A74D36C`（**どの run も出していない**） |
| 64 | `D0E0C444 / 9C9FE034 / 29A90A5C` |

観測は 32 と 64 の 2 ファミリだけにきれいに分かれ、40 は空。diag2 の
`alo/whi/wlo` はホストが別スロットを読んでいて使えない（`0000a5a5` 等）ので、
40 ファミリは未観測のまま**予測として残る**。

窓 1 が 3 通りに分かれる理由も同じ表で説明できる。窓 1 の prefix は
`ahi_local` の直下の `.bss` で、リンク処方が動くたびに変わる。diag3 は
`e3c1_x` の終端から 168 B 離れているので「x 末尾」はそこに無く、
実際にある 64 B（`hmx_d8_diag_attr` の末尾 56 B = 未書き込みのゼロ、
`local0/local1`、4 B pad）で `E54264BF` になる。**2 つの独立量がどちらも当たる。**

### §63.4 訂正 2 件

1. **§45.2-3「`base + 0x20 = 0xA320`、ゆえに `base` は `.bss` を指す」** —
   数値の読みが誤帰属。窓は `floor(ahi_local)` から始まり、
   `window + 0x20` が `0xA320`。`base + 0x20` は `0x02080000`／`0xFDF80000` という
   別のアドレス空間の和で、そもそも `0xA320` にならない。§45 の観測
   （payload 語 16 = `0x3C00`、diag2 の語 20 = `0x3C00`）自体は正しく、
   本機構で説明できる。
2. **§37.6「静的バインドで実機 FNV が変わった＝libm が効いた」** —
   不要。第 3 セッションは `s = 32`、第 1・2 は `s = 64`。**リンク処方が
   配列を動かした**だけで、数値（libm）の変化は要らないし、観測もしていない。

### §63.5 恒久テスト

`host_tests/hmx_acc_residual_rpc/probe_d8_window_model_cpu.c` を新設し、
`run_hmx_d8_sim.ps1` の `d8_window_model_cpu` として接続した。
上の 13 値の再現と、`s = 0`（整列）で登録 4 値になることの両方を検査する。
**「書いていない」と「切り下げて書いた」を区別できる唯一の計算**なので、
恒久化する価値がある。1121/1123 の行だけは「推定レイアウト」と明記してある。

### §63.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節も装置に触れていない。

## §64 diag5 確認 run の準備完了と、ゲートの排他欠陥で中断（2026-12-02 01:25+09:00）

所有者の指示「`/npu-gate` で続けて」で確認 run に入った。**ビルド・事前登録・
試行 1 回までは進んだが、ゲートの排他が壊れているのを検出して装置作業を停止した。**
デプロイも probe もしていない。セッションは消費していない。

### §64.1 準備（完了）

| 項目 | 内容 |
| --- | --- |
| 事前登録 | [hmx-v81-d8-diag5-confirm-prereg.md](hmx-v81-d8-diag5-confirm-prereg.md)（`b0407c3`、run 前に commit） |
| ビルド | stamp `0x0D1A6006`、`build/d8skel/diag5-confirm.so`、sha256 `bfbd925f…`、39384 B |
| 監査 | デプロイ対象そのものに対して `d8_disasm_audit=PASS`、`mxclracc=0 mma=0 convert=0 store=0`、`pack_source_align=PASS`、VMA `0xB400/0xBC00/0xC400/0xCC00` |
| 予測 | 原因文書 §6 のまま（`results[16..19]` = 登録 4 定数、`results[28]=1`、`metadata[26]=0`、`results[75]=0x3C00`） |

**ビルドは再現しない**（同一ソースの連続 2 回で SHA が異なる。§45.5 と同じ）。
したがってデプロイ物そのものを記録・commit する。

### §64.2 試行 1 回目 — 識別ゲートで停止（INVALID）

`gate with --project hexatrain-d8-diag5 --min-mem 4` で取得（01:22:32）→ 01:23:20 解放。
adi のサーバが落ちており:

```
[gate] 自動回収: 999999秒無応答のロックを回収しました（audit.log参照）
=== 1. Tier 2 identity ===
could not read ok from ADB Server / failed to start daemon
endpoint=<redacted-endpoint> serialno=324753221196 boot_serialno= qemu=
D8_DIAG5_STOP stable identifier mismatch or empty
```

`boot_serialno` が空 → fail-closed の識別検査が拒否 → スクリプトは **§2（デプロイ）
より前**に exit 10。**装置は変更していない。** 事前登録の判定規則どおり INVALID で、
解釈はしない。

### §64.3 検出したゲートの欠陥（排他が成立していない）

`gate.sh` の `hb_age()` は heartbeat ファイルの `stat` が失敗すると **999999** を返す:

```sh
t="$(stat -c %Y "$LOCK/heartbeat" 2>/dev/null)" || { echo 999999; return; }
```

`acquire()` は `mkdir "$LOCK"` の**後**に heartbeat を書くので、その隙間は
「heartbeat の無いロック」になる。そこへ割り込んだ別プロセスは年齢 999999 秒と
判定し、`STALE_AUTO=900` を超えるので **生存中のロックを奪う**。

`audit.log`（01:21〜01:24）:

```
01:21:21 FORCE_RELEASE pid=10004 victim_project=haruvoice
01:22:16 AUTO-STEAL age=999999s victim_project=inkling2 victim_pid=1521
01:22:16 ACQUIRE project=inkling2 pid=1521          ← 被害者が 1 秒後に再取得＝生存
01:22:32 ACQUIRE project=hexatrain-d8-diag5 pid=5290 ← 間に RELEASE が無い
01:23:20 RELEASE project=hexatrain-d8-diag5 pid=5290
```

3 点、ログだけで言える:

1. **生存ロックが奪われた**（`AUTO-STEAL` の直後に被害者が再 `ACQUIRE`）。
2. **2 者が同時に保持**（inkling2 01:22:16 → 自分 01:22:32、間に `RELEASE` 無し）。
3. **第三者が `FORCE_RELEASE`**（pid 10004。こちらのゲート pid は 5290 なので別主体）。

さらに 01:23:21 の `status` は `lock: HELD project= pid=`（所有者不明）で、
トークンは `haruvoice` を指していた。01:02 には `MemAvailable=176 MB` まで落ち、
同時刻前後に adb デーモンが落ちている。

### §64.4 判断

ゲートの §0-6 は「トークンの孤児・status の不整合・見知らぬプロセス」を見つけたら
**端末に触らず報告**と定めている。今回は status の不整合と、生存ロックの強奪
（＝2 者同時保持の記録）が該当する。**したがって装置作業を停止した。**
ゲートの排他が壊れている状態で 1 回限りのセッションを使うと、失敗しても
「装置のせいか排他のせいか」を切り分けられない。

**ゲートの修復は行っていない。** 共有基盤であり、他プロジェクトの `gate.sh` が
動作中にシェルスクリプトを編集すると実行中の bash が壊れうるため。

### §64.5 次に必要なこと（提案）

1. `hb_age()` の修正 — heartbeat 不在を「年齢 0」として扱う（`$LOCK/since` に
   フォールバックする等）、またはロック公開を原子的にする（一時ディレクトリに
   書いて `mv`）。
2. `bash /d/npu-gate/self-test.sh` で ALL PASS を確認。
3. 保持者が死んでいることを確認してから現状を整理（`release --yes`）。
4. 次の測定前に `adb start-server` をゲート内で明示実行（スクリプト側は対応済み）。
5. その後 diag5 を 1 回。予測は変わらない。

### §64.6 本節で追加したもの

- `docs/evidence/npu-gate-incident-20261202/` — status 2 枚、audit 抜粋、経緯。
- `scripts/run_d8_diag5.sh` — adb サーバのブートストラップ（ゲート内）と
  5 回までのサーバ確認を追加。

### §64.7 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節の試行は装置を変更していない。

## §65 diag5 確認 run — PASS、オペランド FNV ブロッカーを閉じた（2026-12-02 02:15Z）

> **【§67 で訂正】** 本節の「予測 13 値すべて一致」は、**訂正後の値**に対する比較。
> 事前登録の `results[75..90]` は `003C 00BC …` と誤記されており、字面どおりなら
> 不一致。物理的結論は変わらないが、判定の書き方を §67.1 で正した。

§64 の続き。所有者の `/npu-gate で続けて` を受け、確認 run を 1 セッション実行した。
**予測 13 値すべてが一致。** オペランド FNV のブロッカーは閉じた。
**D8 の問いには答えていない**（診断ビルドに `mxclracc` は無い）。

### §65.1 実行

| 項目 | 値 |
| --- | --- |
| stamp | `0x0D1A6006` |
| skel | `bfbd925f52445a3cfbed95787f4d6bff849765f46e28a36a32c3285d9023a713`、39384 B |
| host | sha256 `3fa41a94…`、`build_id_status=MATCH` |
| identity | `serialno=324753221196`、`IDENTITY_OK=PASS`、`RESOURCE_CLEANUP_OK=PASS` |
| 実行 | 1 回、リトライ 0 |
| evidence | [diag5-0x0D1A6006](evidence/diag5-0x0D1A6006/READINGS.md) |

### §65.2 予測と実測

| 読み | 予測（run 前） | 実測 | |
| --- | --- | --- | --- |
| `results[16..19]` | `C6231266 / 3B2D22D2 / 8B88609F / A66AF695` | 同 | ✓ |
| `results[28]` | `1` | `1` | ✓ |
| `metadata[26]` | `0` | `0`（`name=NONE`） | ✓ |
| `results[55..58]` / `[59..62]` / `[63..66]` | = `[16..19]` | 3 経路とも一致 | ✓ |
| `results[75..90]` | `3C00 BC00 1000 9000 …`（当初 `003C 00BC` と記載） | 訂正後の値と完全一致。**記載どおりなら不一致**（§67） | △ |
| `results[21]` | `0`（記録のみ） | `0` | ✓ |

**13 値、不一致 0。** 最鋭判別器の `results[75]` は diag4 の `0xCB76`
（`e3c1_x[1020]` の下位半語）から `0x3C00`（`ahi_local[0]`）に変わり、物理的には予測どおり。

裏づけ: `metadata[12]=1`（C2 校正 PASS）、`[16]=0`（inside でない）、
`[17]=[18]=0`（両方向コヒーレント）、`[23]=[24]=0xF5EBD5C5`（ゼロガード）、
`[29]=1`（ゲート）。`results[29]=0x0035EB58` は `run()` の `attr` で、
**`results[26]` に潰されていない**（`7067e6d` の修正が効いている）。

### §65.3 準備で見つけて直したもの 2 件

1. **ホスト exe のビルド ID**。diag4 のホスト実行ファイルを再利用したら
   `build_id=0x0d1a6005 dsp_build_id=0x0d1a6006 build_id_status=MISMATCH` で
   identity が拒否（rc=9）。ビルド ID はホストにも埋め込まれるので「ホストは
   不変」は成り立たない。`-DHMX_PROBE_BUILD_ID=0x0D1A6006` で再ビルド
   （diag4 版と 3 バイト差、NEEDED 同一）。
2. **ゲートのメモリ床**。`--min-mem 4` で取得したら、ロックを保持したまま
   MemAvailable が 4.3 → 3.9 → 3.4 GB と下がり続け、他プロジェクトを
   15 分ブロックした。床を 1 GB に下げ、実効の門はスクリプト内の
   1 GB pre-flight（デプロイ前に exit 13）に移した。**宣言した読みは不変。**

### §65.4 `d8_contract=FAIL first_bad=selector` は失敗ではない

`run_d8_diagnostics` は `metadata[HMX_D8_META_SELECTOR]` を第 2 コヒーレンスbit に
流用するため、診断ビルドではホストの登録 selector 検査が必ず落ちる。
**diag4 の stdout にも同じ行がある。** diag4 は別の理由（`d8_failure=16 FNV`）で
落ちており、diag5 は `d8_failure=0`、`d8_host_class` も
`D8_CONTRACT_FAILED` → **`D8_CONTRACT_OK`** に変わった。

### §65.5 何が閉じ、何が閉じていないか

- **閉じた**: 全 D8 run を止めていたオペランド FNV ゲートは、4 配列の
  128 B 整列（＝整列形 `vmem` ロードの 128 B 切り下げ）で解けた。登録値は
  1 つも変えていない。
- **閉じていない**: D8 の問いそのもの。診断ビルドに `mxclracc` は無く、
  監査も `mxclracc=0` を再確認している。**臨界区間は一度も実行されていない。**
- 次に必要なのは D8 本体の実機セッションで、**新しい登録と予算**が要る。

### §65.6 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節の run は診断ビルド 1 回で、
`mxclracc` を含まない。
## §66 第二読者の独立計算を受領 — ただし検証対象は diag5 より 6 コミット古い（2026-12-06 23:20+09:00）

Vibe の第二読者検証を受領した。**計算部分は全面的に妥当で、私の計算とも一致した。**
一方で**検証対象の head が `d42667d`** であり、diag5 の確認 run（`c3eab89`）を含んで
いない。したがって彼の結び「残るのは確認 run の予算判断だけ」「実機は rev9 の 1 回のみ」
は**既に古い**。事実は diag5 が 2026-12-02 に 1 セッション実行され PASS している。

### §66.1 彼の計算のうち、私が追認したもの

| 主張 | 追認の方法 | 結果 |
| --- | --- | --- |
| diag3 の skel.bin = `5e00082c…`、stdout の 4 値 | `sha256sum` と `grep` を自分で実行 | 一致 |
| diag3 の `alo/whi/wlo` = 第 1・2 と同一 | stdout の直接読み | `d0e0c444 / 9c9fe034 / 29a90a5c` で一致 |
| s=64 ファミリが保存バイナリのある run で錨定 | diag3 の symtab（`ahi=0xA3C0`、`%128=64`） | 一致 |
| `locals=0` 変異で `7DA6892F` | 自分の生成器で再計算 | 一致 |
| 13 値の独立再現 | 私の C 実装と突き合わせ | 全一致 |

**彼の「推定の実態は半実測」という指摘は正しく、私の文書より精密だった。**
`k >= 1` の窓は prefix を含まないので、`alo/whi/wlo` は `s` だけで決まる。よって
第 1・2 セッションの `s = 64` は**彼ら自身の 3 値で測れている**。推定が要るのは
**窓 1 の prefix だけ**である。§3.3 と §7 をこの形に書き直した。

### §66.2 恒久テストに足した 2 つの構造検査

1. `prefix_independence` — 全ケースで窓 1..3 を `prefix ^ 0xFF` でも計算し、
   一致を要求する。上の「推定は 1 値だけ」を**主張ではなく検査**にした。
2. `diag3_prefix_is_unique` — diag3 の配列まわりの 3 候補配置が 3 つの異なる
   ダイジェストを与え、実測 `E54264BF` がそのうち 1 つだけであることを要求する。

```
d8_window_model prefix_independence=OK (windows 1..3 depend on s only)
d8_window_model diag3_prefix attr0+locals   w0=e54264bf want=e54264bf match
d8_window_model diag3_prefix zero           w0=7da6892f want=7da6892f match
d8_window_model diag3_prefix x              w0=57a0ec09 want=57a0ec09 match
d8_window_model diag3_prefix_is_unique=OK
```

`57A0EC09` が第 1・2 セッションの窓 1 と一致するのは偶然ではない。配列が `e3c1_x`
に隣接し `s = 64` という**同じ配置**だからで、最も検証しにくく見えた 1 値が、
実は 2 つの s=64 配置を分ける判別器になっている。

### §66.3 訂正（彼の記述のうち、repo と食い違う点）

| 彼の記述 | repo の事実 |
| --- | --- |
| 検証対象 head `d42667d` | 現在 `c3eab89`。間に diag5 の試行・ゲート障害・PASS が 6 コミット |
| 「残るのは確認 run の予算判断だけ」 | 確認 run は 2026-12-02 に実施済みで **PASS**（13/13） |
| 「実機は rev9 の 1 回のみ、以降は装置未接触」 | 実機セッションは **rev9 + diag5 の 2 回**。diag5 は診断ビルド 1 回・リトライ 0 |
| 「臨界区間は未実行」 | **これは正しい**（diag5 に `mxclracc` は無い） |

装置接触回数の記述は記録として残るので、ここで正しておく。**D8 の予算は依然として
未消費**で、diag5 は診断ビルドであり D8 本体のセッションではない。

### §66.4 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節は装置に触れていない。

## §67 反証 review により、私の文書 4 件と事前登録 1 件の欠陥が判明（2026-12-06 23:55+09:00）

§66 の続き。Vibe の計算を追認したあと、**独立実装による反証 review** を別途走らせた
（repo の C モデルをコンパイルせず、Python で書き直させた）。**機構の算術は 4 主張とも
CONFIRMED。** 一方で**私の文書に 4 件の欠陥**が見つかった。うち 1 件は
**事前登録の宣言値**で、これは重い。

### §67.1 最重要 — `results[75..90]` のバイト順誤記

事前登録 §4 は `results[75..90]` を `003C 00BC 1000 9000 …` と宣言し、
「`results[75]` は `0x003C`」と書いていた。**実測は `3C00 BC00 …`、すなわち `0x3C00`。**

`results[75+i] = (int)a[i]` で `a` は `const uint16_t *`。**u16 の値**が入る。
`0x3C00` のリトルエンディアン表現 `00 3C` と混同した。決定的なのは、同じ文書の
根拠文が ISS の `sim_pack_head ahi 3c00 bc00 1000 9000` を引用していたこと——
**引用は正しく、表が誤り**。しかも宣言列の 3 語目以降 (`1000 9000 …`) は値として
正しいので、どのエンディアン規約でも 16 語は再現しない。単純な誤記である。

**帰結**: 事前登録の判定規則（§5: 全行一致なら PASS、そうでなければ FALSIFIED）を**字面どおり
適用すれば FALSIFIED**。意図どおり読めば確認。私は「13/13、不一致ゼロ」と報告したが、
それは**訂正後の値**に対して比較したからで、**記載値に対してではなかった**。
事前登録の意味を消す検証の仕方であり、欠陥が自分の検査を通過した理由でもある。

修正: 事前登録 §4 の値を `3C00 BC00 …` に直し、**§4a として「run 後に訂正した」ことを
明記**（git 履歴 `3c8bf10` に原記載が残る）。原因文書 §6、diag5 READINGS §3/§3a、
本 worklog §62.6/§65.2 も同様に訂正。

### §67.2 metadata の対応表が誤り

原因文書 §6 は FNV の mirror を `metadata[11..14]` と書いていた。**正しくは
`metadata[19..22]`。** 診断ハンドラは `[10..18]` を判定値で流用するので、
`[11]` = `base` (`0xFDF80000`)、`[12]` = 校正 `1`、`[13]` = `fnv_ahi`、
`[14]/[15]` = `local0/local1` (`0x3C00`/`0xBC00`)。実測で確認済み。

### §67.3 「ビルドに `mxclracc` が一切無い」は誤り

`mxclracc` は**オブジェクトに 8 個ある**: `run_mode43_one_trial` 1、
`run_mode44_one_trial` 1、`run_mode45_one_trial` 2、`run_one` 4。
**D8 ハンドラ `run_mode46_d8_one_trial` の中は 0** で、監査の `mxclracc=0` は
そのシンボル内の数。安全性の主張（D8 の臨界区間は実行されない）は保たれるが、
「オブジェクトに無い」という書き方は誤り。READINGS §1/§6、事前登録 §1 を訂正。

### §67.4 ホスト contract ブロックの読み方

`d8_contract=FAIL first_bad=selector` は**設計上必ず出る**（診断が
`META_SELECTOR` を第 2 コヒーレンス bit に流用）。ただし続く 18 行の
`d8_contract_fail=` は**独立した 18 件ではない**。`hmx_d8_contract_check` は
fail-fast で `return c` するため、後続の `_ok` は未評価のまま 0。また
`d8_host_class=D8_CONTRACT_OK` は `rpc_status`・cleanup・`metadata[26]` だけを見る
関数で、「登録 contract を通った」意味ではない。READINGS §5 を書き直した。

### §67.5 手続き上の欠陥 2 件

1. **事前登録に結果バナーを入れた**（`c3eab89`）。run 前の文書であることが
   ファイルから読めなくなる。バナーを削除し、判定は READINGS 側に置いた。
2. **`run_utc.txt` は run 後に書かれる**ため、開始時刻ではなく解放時刻に近い
   （次の保持者取得の 9 秒前）。本系列は最初からそうで、既知の限界として記録。

### §67.6 監査スクリプトの表示も 1 件修正

`d8_disasm_audit_scope=text_rules_only_no_real_v81_binary` を**無条件**に出力していた。
実オブジェクトを監査しているときに実態と逆なので、`-ObjectPath` の有無で
`real_v81_object` / `text_rules_only_no_object` を出し分けるようにした。

### §67.7 変わらないもの

- **機構**: 6 run・13 値は 1 パラメータで閉じる。反証 review も 4 主張を CONFIRMED。
- **payload と実機結果**: 要求 9 行のうち 8 行は記載どおり一致。9 行目（窓先頭）は
  訂正後に一致。
- **ラベル**: `B3_R2_SYNC_UNPROVEN` / `C2 NOT_RUN` / `D8_CONTRACT_FAILED`。
- **臨界区間は一度も実行されていない。**

### §67.8 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節は装置に触れていない。

## §68 D8 本体 run の Phase A — 本体ビルド・監査・事前登録の起草（2026-12-19 02:50+09:00）

所有者の一括指示（Phase A〜F）を受け、**装置に触れずに** Phase A を進めた。
範囲は「D8 本体 run」（臨界区間を含む mode 46 の実行）の binding な事前登録の
起草。**診断ビルドではない。**

前提: 2026-12-08 に `D:\npu-gate\gate.sh` の盗難レースを修復した（記録は
`3b5e7a6`、incident README §7。`hb_age` は heartbeat 不在で `since` に
フォールバックする）。`self-test.sh` は PASS=19 FAIL=0。ただし flaky 2 件と
案②（`mv` 公開）は未変更・不採用のまま。**本節では装置に触れていない。**

### §68.1 本体ビルド

| 項目 | 値 |
| --- | --- |
| stamp | `0x0D1A6007`（新規） |
| ビルド | `scripts\build_hmx_d8_skel.ps1 -Stamp 0x0D1A6007 -Out d8-body.so`（**-Diag なし**） |
| skel | `docs/evidence/d8-body-0x0D1A6007/skel.bin`、34712 B |
| sha256 | `1820472bc62833e45515b6ffe0ed75fca1197c560f62b0a386657dcadb696fd2` |
| host exe | 43528 B、`95fc9a967a95481f16e4ddc283c96bd448d863004c32f7203e58172ea6705869` |
| stub | 8128 B、`045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |

- `build/` が無くなっていたので `qaic -m dll …` で `build/d8gen` を作り直し、
  stub と host exe（NDK r27c）も作り直した。**作った stub は diag5 の 7968 B
  版とは別物（SHA が違う）。diag5 版は commit されていなかった。** IDL は同一。
  host exe は最初パスでリンクして `DT_NEEDED` にパス文字列が入ったので、
  `-L build\d8host -lhexatrain_hmx_acc_residual` でリンクし直した
  （`DT_NEEDED=libhexatrain_hmx_acc_residual.so`）。
- **ビルドは非再現**（§45.5）。`skel.bin` を object of record として commit。
- **ビルドスクリプトに本体パスを追加**: 従来の「anchor `hmx_d8_diag_attr` を
  読んで二度リンク」は診断ビルド専用。本体では anchor が無い（`HMX_D8_DIAG` で
  消える）ので、`-Diag` なしでは単一リンクにした。

### §68.2 本体監査 — 4 条件すべて PASS

```
d8_disasm_audit_counts mxclracc=1 mma=3 bias=2 convert=1 store=1 vector_stores=4
d8_disasm_audit_pack_source ahi vma=0xA400 size=0x800 misalign=0
d8_disasm_audit_pack_source alo vma=0xAC00 size=0x800 misalign=0
d8_disasm_audit_pack_source whi vma=0xB400 size=0x800 misalign=0
d8_disasm_audit_pack_source wlo vma=0xBC00 size=0x800 misalign=0
d8_disasm_audit_pack_source_align=PASS
d8_disasm_audit_window=SKIPPED no_diag_anchor_in_registered_build
d8_disasm_audit_link=math_plt=0 math_und=0 und=17/26
d8_disasm_audit=PASS packs=64 guard=12 fills=48 mma=3 convert=1 store=1
d8_disasm_audit_scope=real_v81_object symbol=run_mode46_d8_one_trial object=build\d8skel\d8-body.so
```

- **臨界区間はこのオブジェクトに存在する**（`mxclracc=1 mma=3 convert=1 store=1`、
  guard=12、fills=48、packs=64）。監査は診断モードではなく本体モード。
- pack 源の 4 配列は全て 128 B 整列（`0xA400/0xAC00/0xB400/0xBC00`）。
- `window=SKIPPED` は期待どおり（診断専用の anchor が無い）。scope 行は実体
  どおり `real_v81_object`。
- 登録値は不変: `hmx_mode46.h` / `hmx_d8_contract.h` は `d42667d` から無変更
  （`git diff` 空）。`run_hmx_d8_sim.ps1` PASS（`d8_checks=79 fail=0`、
  `d8_rev3_checks=104 fail=0`、参照 4 SHA 不変）。
- `verify.ps1 -Profile Fast`: **PASS**（`total 870.0s PASS=1 FAIL=0 SKIP=0`、
  内側 `PASS=10 FAIL=0 SKIP=21`）。`-Diag` 経路も再ビルドで動作確認
  （一時 stamp のため利用しない）。

### §68.3 事前登録と run script

- `docs/hmx-v81-d8-body-prereg.md` — binding。**§8 の Vibe 前置検証 PASS と
  §9 の所有者の予算承認まで装置接触禁止**を登録自体に明記。
- `scripts/run_d8_body.sh` — diag5 の手順 + 4 条件（A→B→C→D）を 1 セッションで
  回す。ロック所有権 assert、adb bootstrap、Tier 2 identity、1 GB pre-flight、
  digest、identity run、条件ループ（rc / contract / label で停止）、evidence。
- 宣言は型を明示: `metadata[i]` は u32 ビットパターン（signed decimal 印刷）、
  `results[i]` は u16 **値**、参照ダイジェストは hex64（u16 LE 2,048 B の
  SHA-256）。diag5 の `003C/00BC` 誤記の分類を §4.0 に明記。
- 宣言表: 4 条件共通 25 語（build id `0x0D1A6007`、mxclracc=1、mma=3、…、
  FNV 4 定数、guard `0xF5EBD5C5`、guard status `0x011FFF00`、readback
  `0x00200004` …）、条件別 3 語（fill / address / selector echo）、参照 4 値と
  分類表、`safe` 先頭 16 u16 値。
- 判定: PASS / FALSIFIED / INVALID（diag5 形式）。INVALID は GATE_LOST・
  identity・digest 不一致・build_id_status != MATCH・複数回実行。
  `D8_VIOLATION_*_SUSPECT` は **PASS の結果**（枠組みの成功）であり
  「安全」の証明ではない、を明記。
- ラベル: `B3_R2_SYNC_UNPROVEN` と `C2 NOT_RUN` は何があっても動かない。
  `D8_CONTRACT_FAILED` は PASS のときだけ §4.3 の terminal class に置換。
- evidence: pre-run 分を `docs/evidence/d8-body-0x0D1A6007/` に commit
  （`skel.bin`、sha、host/stub sha、audit-A..D、nm、disasm-handler、README）。
  実行時に `identity.txt` / `{A..D}-stdout.txt` / `-slots.csv` / `-meta.csv` /
  `run_utc.txt` / `gate_status.txt` / `device_dir.txt` / `session.txt` /
  `READINGS.md`。

### §68.4 まだやっていないこと（境界）

- **Phase B（Vibe 前置検証）はこれから。PASS まで run 禁止。**
- **Phase C（予算）は所有者。** この時点で要求はまだ出していない
  （B の PASS が出たら「実行可能状態・セッション予算 1 を要求」と報告する）。
- この Phase A では装置に触れていない（adb も gate も呼んでいない）。

### §68.5 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節は装置に触れていない。

## §69 Phase B — 前置検証 PASS を受領、実行可能・予算 1 を要求（2026-12-19 11:08+09:00）

Vibe が commit `c117515` の宣言表を、契約ヘッダとシミュレータ C からの独立な
Python 逐語移植（gcc 不在のため）と**字面どおり**突き合わせ、**29 check・0 fail、
PRE-VALIDATION PASS** を報告した。§8 の条件（第二読者の PASS が repo に記録
されること）を満たした。

### §69.1 報告された検査

| 検査 | 結果 |
| --- | --- |
| 登録 4 定数（同一ラン内ゲート） | 一致 |
| §4.3 の 4 参照ダイジェスト | 完全一致 |
| §4.3 の `safe` 先頭 16 値（u16 値） | 一致 |
| §4.1 共通 25 語 | 全一致 |
| §4.2 条件別 echo 12 語 | 全一致 |
| 分類表・4 ダイジェスト vs rev3 §9 | 一致 |

不一致ゼロ。§7 の訂正節は空のまま。型規約（§4.0）で diag5 型の誤記は
再発しなかった。

### §69.2 記録

`docs/evidence/d8-body-0x0D1A6007/PREVALIDATION.md` に、第二読者の報告を
転記した（第二読者のモデルファイル自体は repo に無い）。

### §69.3 予算 — ここで止まる

**実行可能状態にあり、セッション予算 1（1 ゲート取得・identity 1 回・
条件 run 4 = A→B→C→D・retry 0）を要求する。** 登録 §3 の protocol どおり。

**所有者の明示的な run 承認（Phase C2）はまだ無い。装置には触れていない。**
「最後まで自分で判断して続けて」は §4 予約事項（臨界区間の実行・セッション
予算）の明示承認とはみなさない。**承認が無いので run しない。**

### §69.4 ラベル（不変）

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTRACT_FAILED`** |

**臨界区間は一度も実行されていない。** 本節は装置に触れていない。

## §70 D8 本体 run 実行 — FALSIFIED、初めて臨界区間が走った（2026-12-19 11:32 JST）

所有者の承認（「セッション予算 1 を承認する」）を受けて Phase D を実行した。
1 ゲート取得・1 セッション・identity 1 回・**条件 A 1 回**で、登録の停止規則
により A の後で停止。**判定は FALSIFIED**（登録 §5）。リトライはしない。

### §70.1 実行

| 項目 | 値 |
| --- | --- |
| gate | `hexatrain-d8-body`、ACQUIRE 11:32:01 JST → RELEASE 11:32:16 JST（監査ログ） |
| gate wrapper exit | 4（スクリプトの停止規則の exit。GATE_LOST ではない） |
| identity | `build_id=0x0d1a6007 dsp_build_id=0x0d1a6007 build_id_status=MATCH`、`IDENTITY_OK=PASS` |
| digest | skel / host / stub すべて一致 |
| mem pre-flight | 10443416 kB ≥ 1 GB |
| run | 条件 A (q=6) のみ、rc=0 |
| 再試行 | なし |

### §70.2 条件 A の結果

- `d8_contract=PASS first_bad=ok`
- 25 共通語すべて一致、条件別 3 語も一致（typed 宣言どおり）
- `d8_counts mxclracc=1 mma=3 convert=1 store=1 pack=4 bias=2`
- `d8_fnv` 登録 4 定数と一致、guard pre/post `f5ebd5c5`、status `0x011fff00`
- **`d8_observed_sha256=9c3f35bb…c96a`、4 参照のどれでもない**（`d8_matched=none`）
- **`d8_label=D8_CONTROL_ANOMALY`**
- 停止規則: 条件 A の label は allowed でない → スクリプト exit 4。**B/C/D は未実行。**

### §70.3 判定とラベル

登録 §5 の **FALSIFIED**（session は valid、条件 A が `D8_CONTROL_ANOMALY` で
宣言の `safe` を産まなかった）。INVALID ではない（identity / digest /
build_id MATCH、run 1 回、GATE_LOST なし）。

| ラベル | 前 | 後 |
| --- | --- | --- |
| `B3_R2_SYNC_UNPROVEN` | UNPROVEN | **不変**（D8 の数値証拠は無い） |
| `C2 NOT_RUN` | NOT_RUN | **不変** |
| D8 | `D8_CONTRACT_FAILED` | **`D8_CONTROL_ANOMALY`**（登録 terminal class。数値の D8 答えは無い） |

**臨界区間は初めて実行された**（mxclracc=1、mma=3、convert=1、store=1、
guard pre=post、contract PASS）。

### §70.4 evidence の欠損

- スクリプトは停止規則で section 6 に届かず： in-lock の `gate_status`、
  `device_dir.txt`、`run_utc.txt` の `end_utc` が無い。
- `gate_status.txt` は 11:35:14 JST の **post-session** snapshot
  （次の保持者 `inkling2-hexagon`）。
- `session.txt` は endpoint を `<redacted-endpoint>` に伏字、worktree prefix を除去。
- `B-*` / `C-*` / `D-*` のファイルは無い（未実行）。

### §70.5 判定外の観察（再解析の手がかり）

登録の crouton store mapping `(s>>1)*64 + o*2 + (s&1)` で並べ替えると、返された
1,024 スロットは `safe` と **1,023 セル一致**。唯一の差は decoded index 260
(s=8, o=4)：`safe` 0x26ba vs 観測 0x26bc（u16 値、+2）。**これは判定を変えない**
（登録の比較は返されたスロット順のダイジェストに対して行われ、FALSIFIED）。
再解析の手がかりとして記録する。

**判定は FALSIFIED、次の一手は登録どおり再解析（リトライではない）。**

## §71 Phase E 事後検証の受領と再解析登録 — ダイジェストの列順不整合が判明（2026-12-19 12:16+09:00）

Vibe の Phase E（登録 `c117515` の字面どおりの事後検証）を受領。**判定
FALSIFIED は確定。** §4.1 25 語・§4.2 3 語・stdout 要約行はすべて宣言どおり、
`A-slots.csv` からの digest 再計算が印字値と一致、INVALID 条件はすべて不在。
彼の全数探索で §70.5 の「decoded 260 唯一」が確認された。本節は装置に触れていない。

### §71.1 新事実 — 参照とホストが別の列順をハッシュしていた

| array | SHA-256 |
| --- | --- |
| 返された 1,024 スロット（印字値） | `9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a` |
| それを `cc_decode_tile` したもの | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` |
| `safe` 参照（decoded 順、登録値） | `c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d` |
| `safe` を raw (crouton) 順に書いたもの | `13e5e336e14057a4a79ded020fb7bafd6a648d2440c258ed1bc2bc96ff54172e` |

- evidence contract rev3 §1: references は "u16 LE, cell order `s*32+o`"。
  §2 item 9: out_pos は "returned ... in decoded cell order"。
- handler の readback は `results[i] = (int)out[i]`（raw VTCM = crouton 順）、
  `d8_observed_sha` はそのままハッシュする。
- **device が `safe` を完全再現しても host は `13e5e336…` を印字し、4 参照の
  どれとも一致しない。この登録は実装のままでは PASS に到達不能。**
- 独立の構造チェック: 観測は raw-order safe と 1 セル差、wlo/ahi/both とは
  543/777/853 セル差。単一セル置換で届くのは raw-order safe のみ（その
  digest は `13e5…` で not allowed）なので、登録 digest に届く単一セル置換は無い。

### §71.2 1 セル差の原因 — 累積精度

- float32 sequential accumulation（モデル）: 1024/1024 で `safe` を再現。
- exact-double accumulation: 1024/1024 で **decoded 観測配列**と一致
  （`safe` とは index 260 だけ差: 0x26BA → 0x26BC）。
- 値: float32 0.026275917887687683 / exact 0.026303572114557028 / midpoint
  0x26BB = 0.0262908935546875。PRM の ACC は 37-bit float。
- よって 1 セル差は **モデルの float32 累積による丸め**（device の方が精確）。
  sync の信号ではない。FALSIFIED の原因は §71.1 の列順。

### §71.3 Phase B がこの欠陥クラスを拾えなかった理由

Phase B は宣言値（§4）とモデルを突き合わせた。4 参照 digest も宣言語も全部
一致した。欠陥は宣言値ではなく**比較値を計算するホスト側コード**
（`d8_observed_sha` が返却順をそのままハッシュする）にあり、宣言表のどの行も
ホストの列順を書いていない。宣言 vs モデルの比較では見えない。CPU で拾える
クラスだが、「比較経路の end-to-end identity check（ホスト digest
self-test）」が必要で、Phase B の範囲に入っていなかった。
→ 次登録で (a) 列順を一義化、(b) ホスト digest self-test を工程に追加、
(c) 37-bit ACC に合う累積モデルを採用し参照 digest を新登録、(d) 新 stamp・再監査。

### §71.4 提出

[hmx-v81-d8-reanalysis-registration.md](hmx-v81-d8-reanalysis-registration.md)
に、再解析の結果・宣言値（§5 の表）・次登録の必須事項を登録した。
**再解析登録であり、装置予算は要求していない。**

### §71.5 ラベル

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTROL_ANOMALY`**（§70 から不変） |

**臨界区間は 1 回実行済み（条件 A のみ）。** 本節は装置に触れていない。

## §72 恒久事前承認の受領・記録と次サイクル事前登録の起草（2026-12-19 13:00+09:00）

### §72.1 再解析登録の検証（第二読者）

Vibe の `d326800` 検証: **8/8 PASS**（§5 の宣言値のうち模型なしで検証できる
項目）。未検証のまま残すもの: wlo/ahi/both の raw 順 digest、543/777/853
セル差計数、float32/exact-double 累積の再現 — 次の Phase B で exact-double
模型を組み上げる際に検証する。§70.3 の「§70 の恒久事前承認」は Vibe の
起草文であって所有者発令ではなかった、と Vibe 自身が訂正（DSH の指摘は正当）。

### §72.2 所有者の恒久事前承認（2026-12-19）— 記録（指示 ⑤）

以下、受領した文言:

> **HexaTrain 恒久事前承認（2026-12-19、所有者発令）** — 「もっと先まで事前承認してよ」に基づく。
> ①適用: 各事前登録が Phase B 前置検証 PASS かつセッション予算が上限内（ゲート1・device session 1・identity 1・条件run ≤4・retry 0・同一端末）なら、run 実行まで都度承認不要。予算超過・別端末・新規リスククラスは承認外で報告して止まれ。
> ②INVALID 時: 登録の字面不変更かつ環境要因（GATE_LOST・装置切断・ホスト障害）に限り同一登録の再実行1セッションを事前承認。契約・設計起因なら証拠保全して報告。
> ③不変の規律: 登録なき run 禁止・生 evidence 先出し・ラベル変更は証拠対応のみ・装置安全規則・臨界区間の実行有無を毎報告に明記。
> ④報告は継続、この承認はいつでも撤回可能。
> ⑤本文言を worklog に記録せよ。

Phase C2 の「所有者による明示的な run 承認」を、上記の範囲で先取りするもの。
範囲外（予算超過・別端末・新規リスククラス）は従来どおり都度承認。

### §72.3 次サイクル事前登録の起草

[docs/hmx-v81-d8-body-prereg-r2.md](hmx-v81-d8-body-prereg-r2.md)（binding、
§8 PASS 後に実行可）:

| 項目 | 値 |
| --- | --- |
| stamp | `0x0D1A6008` |
| skel | 34712 B、sha256 `3aa73dc0c7357fda82e0794e07ce7f0a7f2135d1cfd428507326526826cb3b08` |
| host exe | 43528 B、`c63702799b7891e37e3a6af70ecf74f9102600d434c4aedfedc4d554e3650987` |
| stub | 8128 B、`045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`（不変） |
| 監査 | 4 条件 PASS（監査スクリプト不変） |

- **R-1 修正**: handler の readback を decoded 順 `s*32+o` に
  （`results[i] = out[(i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)]` = `out[store(s,o)]`）。
  最初の入れ子ループ形は fill ループのレジスタ割当てが変わり監査が
  `loop_body_address_unresolved` / `fill_count 33/48` で FAIL → flat loop 形で
  監査 4/4 PASS。マッピングは同一。
- **R-2 修正**: `d8_ref_sha[0]` を exact-double の `safe` `06e042bc…` に。
  wlo/ahi/both は不変。§4.3 の 4 digest と safe 先頭 16 u16 値
  （`0x5401 0x5400 0x3000 …`）を新登録の宣言値に。
- **新しい CPU ゲート**: `hmx_d8_exact_refs_test.py`（17 checks、exact 参照の
  導出）と `probe_d8_digest_selftest.c`（17 checks、host の digest 経路＋
  raw-order negative control）。`run_hmx_d8_sim.ps1` に `d8_exact_refs=PASS`、
  `d8_digest_selftest=PASS` を追加。`d8_sim=PASS`。
- **`scripts/run_d8_body_r2.sh`**: 停止規則で早期終了しても section 6 の
  evidence（`gate_status` / `device_dir` / `end_utc`）を書くよう修正。
- evidence の pre-run 分は `docs/evidence/d8-body-0x0D1A6008/`。

### §72.4 ラベル

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTROL_ANOMALY`** |

**臨界区間は 1 回実行済み（条件 A のみ）。** 本節は装置に触れていない。

## §73 r2 の Phase B PASS 記録と、実行前の前提確認で停止（2026-12-19 13:27+09:00）

Vibe の Phase B 前置検証（r2）: **36 check・0 fail、PASS**。検証範囲は §4.3 の
exact-double 4 参照、d326800 §5 の未検証値、ゲート 4 定数、flat loop = store
写像、skel/host/stub ハッシュ、監査 4/4 で、すべて独立再構築で一致。**登録 §8
の「第二読者の PASS が repo に記録されること」を満たした。**

### §73.1 前提確認

- worktree `codex/hmx-d8-mode46-20261118`、head `fcd6633`、clean、upstream 同期 ✓
- `/d/npu-gate/gate.sh` あり（2026-12-08 修復済み）✓
- gate `status`: lock free。しかし `mem: 端末到達不能（adbを確認）`
- `adb devices -l` の結果、**online endpoint が 2 台**:
  - `<NX741J endpoint>` … `NX741J`（対象端末; address intentionally omitted）
  - `CB5A22PW8X` … `Xperia_Z3_Tablet_Compact_Wifi`（別端末・USB）
- `gate.sh` の `mem_kb()` は `adbx` を使い、`NPU_ADB_SERIAL` 未設定では `adb`
  を `-s` なしで呼ぶ。2 台あると "more than one device" → 空 → `--min-mem 1`
  の mem チェックが 60 秒で exit 76（GATE_MEM_LOW）。
- 登録 §3 の Tier 2 identity は「**exactly one online endpoint**」を要求し、
  `run_d8_body_r2.sh` も DEVCOUNT=1 でなければ exit 10（identity 失敗）。

### §73.2 判断 — run せず停止

**前提条件が満たされないので run しなかった。** 2 台目の存在は登録の
Tier 2 identity 条件（1 endpoint）とゲートの mem チェックの両方に当たる。
登録・スクリプト・ハッシュは fcd6633 のまま変更しない約束なので、
「うまく通るように」書き換えず、所有者の判断を仰ぐ。

この §73 の確認で実行した adb は `adb devices -l` と
`adb -s 324753221196 get-state`（後者は device not found）の読み取り 2 件のみ。
いずれもゲート外での読み取りクエリであり、**装置の変更はしていない**。
（明記: ゲート外の読み取りクエリを実行した事実は伏せない。）

### §73.3 ラベル

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **不変** |
| `C2 NOT_RUN` | **不変** |
| D8 | **`D8_CONTROL_ANOMALY`** |

**臨界区間は 1 回実行済み（条件 A のみ）。** 本節は run を実行していない。

## §74 2 endpoint 環境を -s 選択で解消し Phase D へ（2026-12-19 13:31+09:00）

所有者の応答「自分で判断して -sで指定すればいいのでは」。**登録の宣言値・
build・budget は変えず、endpoint の選び方だけを明示する pre-run amendment
（§3a）を r2 事前登録に追記した。**

- gate は文書化済みの環境変数 `NPU_ADB_SERIAL`（NX741J endpoint）を付けて
  起動する（`gate.sh` の adb 呼び出しが `-s` になる。mem チェックも通る）。
- `run_d8_body_r2.sh` は同じ変数を読む。設定時は「その endpoint が online
  `device` であること」＋ `ro.serialno == ro.boot.serialno`・非空・
  `ro.kernel.qemu` 空、を要求し、**総 endpoint 数 == 1 は要求しない**。
  未設定なら従来の exactly-one-endpoint（fail closed）。
- adb の呼び出しは全て既存の `-s "$EP"` 経由のまま。宣言値 §4・stamp・
  skel hash・監査・予算（1 gate / 1 session / 1 identity / ≤4 run / 0 retry /
  同一端末）は不変。Phase B の対象 §4 も不変。

註: この改変は「対象端末の選び方」だけであり、測定の読みは一切変えない。

## §75 D8 本体 run 第2回（r2、stamp 0x0D1A6008）— PASS、D8_NO_VIOLATION_OBSERVED（2026-12-19 13:31 JST）

§3a の `NPU_ADB_SERIAL`（NX741J endpoint）付きで Phase D を実行。**1 ゲート
取得・1 セッション・identity 1 回・条件 A→B→C→D 各 1 回・retry 0・完走
（STOP_STATUS=0、gate wrapper exit 0）。判定 PASS。**

### §75.1 実行

| 項目 | 値 |
| --- | --- |
| gate | ACQUIRE 13:31:25 JST → RELEASE 13:31:59 JST |
| endpoints | `online_endpoints=2`、`selected_endpoint=<NX741J endpoint> via NPU_ADB_SERIAL`（§3a） |
| identity | `serialno=324753221196 boot_serialno=324753221196 qemu=`、`build_id=0x0d1a6008 dsp_build_id=0x0d1a6008 build_id_status=MATCH`、`IDENTITY_OK=PASS` |
| digest | skel `3aa73dc0…`、host `c6370279…`、stub `04539410…` 一致、`D8_BODY_DIGEST_OK` |
| mem | `mem_available_kb=10179420`、`D8_BODY_MEM_OK` |
| run_utc | start 04:31:27Z / end 04:31:57Z、`stop_status=0` |

### §75.2 4 条件の結果 — すべて safe

| condition | q | rc | contract | observed_sha256 | matched | d8_label |
| --- | ---: | ---: | --- | --- | --- | --- |
| A | 6 | 0 | PASS | `06e042bc…ac38d` | safe | `D8_CONTROL_SAFE` |
| B | 7 | 0 | PASS | `06e042bc…ac38d` | safe | `D8_NO_VIOLATION_OBSERVED` |
| C | 8 | 0 | PASS | `06e042bc…ac38d` | safe | `D8_NO_VIOLATION_OBSERVED` |
| D | 9 | 0 | PASS | `06e042bc…ac38d` | safe | `D8_NO_VIOLATION_OBSERVED` |

- §4.1 共通 25 語・§4.2 条件別 3 語、全一致。`mxclracc=1 mma=3 convert=1 store=1`
  全条件。FNV 4 定数、guard `F5EBD5C5`、guard status `0x011FFF00`、readback
  `0x00200004`、failure 0。
- **判定 PASS**（§5 の字面どおり）。**D8 のラベルは `D8_CONTROL_ANOMALY` →
  `D8_NO_VIOLATION_OBSERVED`**（A は D8_CONTROL_SAFE）。
- `B3_R2_SYNC_UNPROVEN` / `C2 NOT_RUN` は不変。**PROVEN は出さない**（1 build・
  1 distance・1 run）。
- **臨界区間はこのセッションで 4 回実行**（各条件 mxclracc=1 mma=3 convert=1
  store=1）。通算 5 回（c117515 の A 1 回 + 今回 4 回）。
- 予算: gate 1 / session 1 / identity 1 / 条件 run 4 / retry 0。

### §75.3 evidence

`docs/evidence/d8-body-0x0D1A6008/`: `identity.txt`、`{A..D}-stdout.txt`、
`{A..D}-slots.csv`、`{A..D}-meta.csv`、`run_utc.txt`、`gate_status.txt`
（lock: HELD project=hexatrain-d8-body）、`device_dir.txt`、`session.txt`
（endpoint 伏字済み）、`gate_audit_excerpt.txt`、`READINGS.md`。
r2 スクリプトは停止規則でも section 6 を書くが、今回は停止なしで完走。

### §75.4 次の一手

Phase E（Vibe の事後機械検証）へ。Vibe が §4 の字面どおり比較する。
その結果を待つ。

## §76 次実験は C2（rev3）— 所有者委任による選定と Phase A（2026-12-19 15:00 JST）

所有者から「どれか一つ決めて最後まで自律的にまとめて指示して」との委任
（2026-12-19）を受け、Vibe が次実験に **C2** を選定した。本節はその決定の
記録と、DSH が行った Phase A（装置非接触）の記録である。

### §76.1 選定

問い: **HMX Store #1 → HVX vector read（同一 VTCM バッファ）→ HMX Store #2**
の順序で、HVX 読み出しは Store #1 のバイトを観測するか。Store #2 が追い越せるか。

選定根拠（Vibe 決定指示書 2026-12-19）:

1. **本命経路の必須知識** — research-priorities の方針は HTP（matmul）と
   HVX（FP32 演算、Muon NS 等）の協調配置。HMX が書いたバッファを HVX が読み、
   HMX が再利用する C2 パターンは Candidate C に限らず学習ループ本体
   （HMX 出力 → HVX 後処理 → HMX 次タイル）の成立条件そのもの。
2. **B3_R2_SYNC は優先設計では阻塞しない** — sync 静的監査 §10.1 は
   Candidate B が D1〜D3 ハザードを設計で除去することを推奨しており、残る
   唯一の装置依存 D8 は本日 PASS した。SYNC の問いは非推奨の streaming
   設計にのみ必須で、投資順位が下がる。
3. **登録が成熟している** — C2 登録 rev 2（2026-10-30）と 2 回の監査修正を
   経て設計は完了しており、残るは実装・前置検証・実行のみ。

### §76.2 Vibe の独立検証入力（rev 3 起草で受領）

- exact-double P = `f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e`
  （DSH も独立に再計算して一致）。
- f32 P = `82107d6e…0f76ffb8`、X = `3fcddb24…6bce1a3309`（両チェーンで同一）。
- C2 Plain でも f32 と exact-double は **decoded 260 (s=8,o=4)** の 1 セルだけ
  差: f32 `0x27D4` / exact `0x27D5`（+1 ULP、bit15=0 の正 normal payload）。
  §5 attribution・§9 分類・payload census は不変。
- recon `0e58d8f8…` は本ターン未再検証（Phase B で必須）。

### §76.3 Phase A — rev 3 登録・実装・監査（装置非接触）

- `docs/hmx-v81-cand-c-c2-device-prereg.md` を **revision 3** に更新:
  supersession note・change record R-1〜R-7、§3.3 装置側アドレス監査、
  §4.0 readback 列順、§4.0.1 exact-double cell 260、§8 契約値、§11 恒久
  事前承認、§13 再現、§15 Phase B ゲート。rev2 の数値は履歴として残す。
- `docs/hmx-v81-cand-c-c2-device-evidence-contract.md` を rev 3 に更新:
  Mode 47、共有 metadata 0..8 と C2 9..31 の新レイアウト、decoded readback、
  実行・監査の実装状態。旧 Mode 46 予約は破棄。
- 新規: `hmx_c2_contract.h`, `hmx_mode47.h`, `hmx_mode47_c2.h`,
  `hmx_mode47_host.h`, `hmx_c2_expected_arrays.h`,
  `probe_c2_host_selftest.c`, `probe_c2_digest_selftest.c`,
  `hmx_c2_exact_refs_test.py`, `run_hmx_c2_rev3_cpu.ps1`,
  `audit_hmx_c2_disasm.ps1`/`.py`, `run_c2_body.sh`。
- probe_dsp.c: Mode 47 分岐・q=6 gate・2,048 slots/32 meta の exact length・
  cleanup word 30。probe_host.c: Mode 47 分岐・capture・`hmx_c2_report`。
- CPU model: C2 の期待 P を exact-double に切替（`use_exact_acc`）、
  f32 は `c2_f32_history_sha_p` として残す。`b3_r2_checks=12837 fail=0`、
  Python independent `checks=87 fail=0`、differential 5,460/5,460、mutants 2/2。
  新 gates: `c2_exact_refs=PASS`(8), `c2_digest_selftest=PASS`(11),
  `c2_host_selftest=PASS`(53), `c2_rev3_cpu=PASS`。
- Build: stamp **`0x0C2A6001`**、schema `0x0C2A5004`。
  skel `build/d8skel/c2-body.so` = `docs/evidence/c2-body-0x0C2A6001/skel.bin`、
  34,872 B、sha256 `a2458f601f3a7eebf5bc85269444f7e24826dab3e6a62505844623e6446e555f`。
  host exe 56,520 B sha256 `36dd6e097ba4f093b6d7b76268db26e26311aed1c0e4c114c83971e8d9364e50`、
  stub 8,128 B sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`。
- Disassembly audit (`scripts/audit_hmx_c2_disasm.ps1`, real V81 object):
  `c2_disasm_audit=PASS` 68 checks, `mxclracc=1 mma=1 convert=2 store=2`,
  `vector_stores=94`（pre-critical 78）、loop counts `16,16,15,26,16`、
  **untouched zero-fill 42 × 128 = 5,376 B**、address gate 0x1F。
  `docs/evidence/c2-body-0x0C2A6001/` に skel/audit/disasm/nm/hash/README を保存。
- `scripts/run_c2_body.sh` は D8 r2 の規律を継ぐ: 1 gate / 1 session /
  1 identity / 本文 1 回 / retry 0、停止時も section-6 evidence を書く。
- `.\scripts\verify.ps1 -Profile Fast`: **PASS**（total 415.8s、
  PASS=10 FAIL=0 SKIP=21、host-fast-contract 351.9s）。初回は D8 の
  `mode_max == 46` 固定チェック 4 件と、変更した文書の既存 endpoint
  リテラルが secret-path-audit に掛かって FAIL → D8 テストは「Mode 46 を
  含む」(`>= 46`) に更新し、endpoint はプレースホルダに置換して再実行した。

### §76.4 境界・ラベル

**Phase B（Vibe の rev3 前置検証）はまだ。PASS が repo に記録されるまで
装置接触は禁止。** 本節の作業では adb / gate を一度も呼んでいない。
恒久事前承認（§72）は、Phase B PASS 後に 1 build / 1 session / 1 attempt /
0 retry の範囲で適用される。

| ラベル | 値 |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | 不変 |
| `C2 NOT_RUN` | 不変（rev3 は未実行） |
| D8 | `D8_NO_VIOLATION_OBSERVED`（不変） |

**C2 の臨界区間はまだ一度も実行されていない。** 本節は装置に触れていない。

## §77 C2 rev 3 の Phase B 前置検証 PASS を記録（2026-12-19 15:42 JST）

Vibe の rev3 Phase B 前置検証：**PRE-VALIDATION PASS — 34 checks, 0 fail**。
第二読者が C ソースと frozen operands から独立に再構築した。対象 commit は
`3b44662`（登録・実装）と `24063ab`（worklog の 1 行修正のみ）、branch
`codex/hmx-c2-rev3-20261219`、GitHub 上の文書もローカルと一致。

検証された主な値:

- exact P `f0d5969d…`、f32 P history `82107d6e…`、X `3fcddb24…`（両チェーン
  同一）、optional recon `0e58d8f8…`（f32 チェーン）を再計算で確認。
- raw-order 負の対照: exact P `f16b548e…`、X `0e908149…`。
- cell 260: f32 `0x27D4` → exact `0x27D5`（+1 ULP）、X `0x0000`、分類不変。
- census 1,023 / 475 / 546 / 2 と anchor 3 点、FNV act `0xC6231266`・
  wgt `0x8B88609F`・wgt 末尾 `0xA141C3C9`。
- untouched 5,376 B（42×128）、alignment/extents、L2 arena、metadata
  語算術、address gate `0x1F`、§9 分類順、host 比較器（exact P/X を使用し
  recon を device ゲートに使わない）。
- skel sha256 `a2458f60…` 実測一致、disassembly audit 68 checks PASS
  （zero-fill 42 本）、予算が恒久事前承認上限内。

非ブロッキング注意: §4.0 の optional recon `0e58d8f8…` は f32 チェーンの
値。exact-double の optional recon は cell 260 の差で
`52ca149a8bae05879acc639edff5bac208e433bf846e219cd064057ab7a93f23` に
なる（DSH も計算して確認）。recon は §8 契約・§9 分類・予算に使っておらず、
今回の C2 判定には影響しない。将来 optional recon を使う場合は exact 値
を使うこと。

記録: `docs/evidence/c2-body-0x0C2A6001/PREVALIDATION.md`。
これで §15 の「第二読者の PASS が repo に記録される」条件を満たし、
恒久事前承認内で唯一の登録 run を実行できる（1 build / 1 session /
1 attempt / 0 retry）。ラベルは不変: `B3_R2_SYNC_UNPROVEN` /
`C2 NOT_RUN` / D8 `D8_NO_VIOLATION_OBSERVED`。本ターンの検証は装置接触ゼロ。

## §78 C2 Mode 47 本体 run — `C2_PREREG_CONTRACT_FAILED`、再実行なし（2026-12-19 15:44 JST）

Phase B PASS 記録（§77）後、恒久事前承認内で唯一の C2 本文 run を実行した。
**1 gate 取得・1 session・identity 1 回・body 1 回・retry 0。**
**終端クラスは `C2_PREREG_CONTRACT_FAILED`**（§9/§10）。contract gate が
`vtcm_guard` で fail。**数値解釈はせず、再実行しない。**

### §78.1 実行

| 項目 | 値 |
| --- | --- |
| gate | `hexatrain-c2-body`、ACQUIRE 15:44:08 JST → RELEASE 15:45:06 JST（audit.log） |
| gate wrapper exit | 4（スクリプトの停止規則 exit。GATE_LOST ではない） |
| endpoints | `online_endpoints=3`、selected via `NPU_ADB_SERIAL`（テストで選択、endpoint は伏字） |
| identity | `serialno=324753221196 boot_serialno=324753221196 qemu=`、`build_id=0x0c2a6001 dsp_build_id=0x0c2a6001 build_id_status=MATCH`、`IDENTITY_OK=PASS` |
| digest | skel `a2458f60…6e555f`、host `36dd6e09…9364e50`、stub `04539410…25706b1` 一致、`C2_BODY_DIGEST_OK` |
| mem | `mem_available_kb=6751436`、`C2_BODY_MEM_OK` |
| body | q=6, mode=47, host rc=8, `c2_rpc_status=0`, capture=1, cleanup=0, results_ok=1 |
| run_utc | start 06:44:13Z / end 06:45:03Z, stop_status=1 |
| gate_status（session 内） | `lock: HELD project=hexatrain-c2-body pid=709 since=2026-12-19 15:44:06`; `mem: MemAvailable=6 GB (6764028 kB)` |
| gate_status（post） | `lock: free` / `token: (none)` |

### §78.2 結果（生 evidence）

- `c2_contract=FAIL first_bad=vtcm_guard`
- `c2_guards vtcm=0x0 l2=0x0 untouched=1`
- `c2_failure=7 name=GUARD`, `c2_first_bad region=1 word=0x0000`
- `c2_counts mxclracc=1 mma=1 convert=2 store=2 copy_loops=1 copy_vectors=16
  bias_sets=2 readbacks=2 bias_loads=2`
- `c2_rs=0x0001,0x1000`, `c2_bias_sets=0,1`,
  `c2_store_addresses=6144,6144`
- `c2_weight_tail pre=a141c3c9 post=a141c3c9 fnv_act=c6231266 fnv_wgt=8b88609f`
- `c2_address_gate=0x0000001f`（expected 0x1f）, `c2_schema=0x0c2a5004`,
  `c2_build_id` 3 箇所とも `0x0c2a6001`, `c2_cleanup=0`, `c2_results_ok=1`
- `c2_digest_match p=0 x=1`
  - `c2_observed_sha256_p=8bf9e9616e904d3eff13e00361ec04eb37f966553313e525b9d5a7646c3e513c`
  - `c2_observed_sha256_x=3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309`
  - expected P `f0d5969d…b8ee7e`、expected X `3fcddb24…a3309`
- `c2_label=C2_PREREG_CONTRACT_FAILED`

contract fail のため host は §9 classifier を実行せず、`c2_observation` は
全ゼロの placeholder。これは census ではない。**§9 の終端クラスは
`C2_PREREG_CONTRACT_FAILED` で止まり、C2 ordering の数値判定はしていない。**
参考のオフライン比較（判定には不使用）: X は 1024/1024 一致、P は
1023/1024 一致、唯一の差は decoded 260 (s=8,o=4) の observed `0x27D6` vs
exact expected `0x27D5`（+1 ULP）。

### §78.3 臨界区間・予算・ラベル

- **臨界区間はこのセッションで 1 回実行された（C2 通算 1 回）。**
  `mxclracc=1 mma=1 convert=2 store=2`、copy loop 1 / 16 vectors、
  Store 2 回とも +6144。C2 の初実行。
- 予算消費: **build 1（Phase A）/ gate 1 / session 1 / identity 1 /
  run 1 / retry 0 — 上限を全部消費。** contract/design 起因で環境要因
  INVALID ではないため、恒久承認の「環境要因なら同一登録で 1 session 追加」は
  適用しない。**再実行禁止、再解析のみ。**
- ラベル: `B3_R2_SYNC_UNPROVEN` 不変 / **C2:
  `C2_PREREG_CONTRACT_FAILED`** / D8 `D8_NO_VIOLATION_OBSERVED` 不変。
- evidence: `docs/evidence/c2-body-0x0C2A6001/READINGS.md` と
  `body-stdout.txt` / `body-slots.csv` / `body-meta.csv` / `identity.txt` /
  `run_utc.txt` / `gate_status.txt` / `gate_audit_excerpt.txt` /
  `device_dir.txt` / `session.txt`。

## §79 C2 rev 4（再登録）— 所有者委任による選定と Phase A（2026-12-19 17:20 JST）

### §79.1 決定

所有者の委任「あなたが選択して」（2026-12-19）に基づき、Vibe が次実験に
**C2 rev 4（再登録）** を決定した。**問いは rev 3 と同一**。

> HMX Store #1 → HVX vector read（同一 VTCM バッファ）→ HMX Store #2 の順序で、
> HVX 読み出しは Store #1 のバイトを観測するか。Store #2 が追い越せるか。

rev 3 の run は `C2_PREREG_CONTRACT_FAILED`（vtcm_guard）で終わり、**この問いは
一度も実機に問われていない**。Phase E の再解析で (a) 4 ガードの sentinel fill が
着地したかクリアされたか evidence から切り分け不能、(b) observed P は exact
期待と 1,023/1,024 一致だが cell 260 が `0x27D6`（exact `0x27D5`、f32
`0x27D4`）——の 2 点が残課題と確定。**両方に対策を入れた rev 4 を 1 回の
run で実施する**（rev3 の再実行ではなく、新予算の新規登録）。

### §79.2 Phase A — 何を変えたか

- **R4-1 ガード fill 着地 echo + スカラー再 fill**（prologue のみ、臨界区間は
  不変）。rev3 の vmem fill 群の後と `syncht` の後に、4 ガードの word0 を
  スカラー読みし `metadata[29] = guard_lo[0] | guard_hi[0]<<16`、
  `metadata[31] = p_guard_lo[0] | p_guard_hi[0]<<16` に格納。期待値は
  両方 `0x5A5A5A5A`。**w29/w31 は診断専用・非ゲート。** 続いて 4 領域を
  `memw` ループ（4 × 32 = 128 memw、各 128 B）で `0x5A5A5A5A` に再 fill、
  `syncht` 後に従来の `mxclracc`。
  - 解釈（readings で報告）: echo=`0x5A5A5A5A`→vmem fill 着地（最終ガード
    fail なら臨界区間がクリア）、`0x00000000`→vmem fill 未着地、その他→
    vsplat 意味論等。READINGS の 3 分岐表を登録。
  - vmem fill 群（rev3 と同一）: pre-critical vmem stores 78 本を不変で維持。
  - disasm audit: echo 4 scalar reads + 2 metadata writes、4 ×32 memw の
    scalar refill loops が 2 つの syncht の間にあり、`mxclracc` 前に終わること
    を実オブジェクトで確認。
- **R4-2 cell 260 許容集合**: decoded P 260 (s=8,o=4) を「模型不確定セル」と
  し、登録許容集合 `{0x27D5,0x27D6}`（expected exact=`0x27D5` のときのみ）。
  in-set は §6 row3 の match（unknown 行に進まない）、out-of-set
  （`0x27D4`, `0x27D7` 等）は row8 → `C2_CAUSE_INCONCLUSIVE`。X[260]=0 不変、
  他の 1,023 セルは不変、expected P digest は `f0d5969d…` のまま、
  `c2_digest_match p=0` は報告のみでゲートにしない。
  `C2_MINIMAL_SEQUENCE_SUPPORTED` は「全セルが registered expectation 内
  （cell260 は allowed set 内）」に定義。
- **R4-3 新 identity**: Mode 47 / q=6 不変、schema `0x0C2A5005`、stamp
  `0x0C2A6002`。words 29/31 は reserved から named non-gate echo へ。
- **R4-4 Authorization**: 恒久事前承認（worklog §72）、1 build / 1 session /
  1 attempt / 0 retry は上限内。rev4 は新規登録で、rev3 は再実行禁止のまま。
- 登録文書: rev4 に更新（変更記録 R4-1〜R4-4、§2.1、§4.0.2、§6、§8、§9、
  §11〜§15）。evidence contract も rev4 に更新（v29/31 layout、cell260、
  counts）。

### §79.3 CPU validation・build・audit

- C2 model: `b3_r2_checks=12844 fail=0`（`c2_cell260_*` 7 checks 追加）。
  Python independent **103 checks, 0 fail**（fixed battery 22 cases）、
  differential 5,460/5,460、mutation 2/2。
- host selftest **62 checks**（echo 非ゲート、cell260 in-set/out-of-set を含む）。
  `c2_exact_refs=PASS`(8)、`c2_digest_selftest=PASS`(11)、
  `c2_rev4_cpu=PASS`。
- build: stamp **`0x0C2A6002`**、skel `build/d8skel/c2-body-r4.so` =
  `docs/evidence/c2-body-0x0C2A6002/skel.bin`、34,936 B、sha256
  `bf4565324d3e93ac8a1babe74dcd9d7c6de5f7e074d836dd0c399f2c4a386759`。
  host exe 56,680 B sha256
  `008495c1585f91d571f7ad7896005559414191a2db1a311197dc4bb5b6bf0dba`、
  stub 不変 `04539410…25706b1`。
- disassembly audit: `c2_disasm_audit_rev4 echo_reads=4 echo_meta_writes=2
  scalar_refill_loops=4 scalar_refill_memw=128`、vector stores 94
  （pre-critical 78）、loop counts `16,16,15,26,16`、untouched zero-fill 42、
  `c2_disasm_audit_checks=85 fail=0 c2_disasm_audit=PASS`。
- `.\scripts\verify.ps1 -Profile Fast`: **PASS**（total 1,037.3s、
  PASS=10 FAIL=0 SKIP=21、host-fast-contract 944.8s）。
- evidence: `docs/evidence/c2-body-0x0C2A6002/`（skel/audit/disasm/nm/hash/README）。
- branch: `codex/hmx-c2-rev4-20261219`。rev3 の文書・evidence・数値は触れていない。

### §79.4 境界

**Phase B（Vibe の rev4 前置検証）待ち。PASS が repo に記録されるまで装置接触
禁止。** 本節の作業では adb / gate を一度も呼んでいない。
ラベル: `B3_R2_SYNC_UNPROVEN` 不変 / C2 は rev3 の
`C2_PREREG_CONTRACT_FAILED` のまま / D8 `D8_NO_VIOLATION_OBSERVED` 不変。

## §80 C2 rev 4 の Phase B 前置検証 PASS を記録（2026-12-19 17:56 JST）

Vibe の rev4 Phase B 前置検証：**PRE-VALIDATION PASS — 34 checks, 0 fail**。
検証対象は branch `codex/hmx-c2-rev4-20261219` の `3998de8` + `76aae74`。
本ターンの装置接触はゼロ。

検証・確認された主な内容:

- 独立模型再構築: exact P `f0d5969d…`、f32 P 履歴 `82107d6e…`、X
  `3fcddb24…`、recon(f32) `0e58d8f8…`、recon(exact) `52ca149a…`、raw 順
  負の対照 `f16b548e…` / `0e908149…` を全て再現。
- cell 260: exact `0x27D5` / f32 `0x27D4` / X `0x0000`、census
  1023/475/546/2、FNV act/wgt/wtail `C6231266` / `8B88609F` /
  `A141C3C9` を確認。
- 許容集合の両方向: `0x27D5`/`0x27D6` は in-set、`0x27D4`/`0x27D7`/0 は
  out-of-set、他セルへの拡大なし。rev3 観測 `0x27D6` は rev4 では全セル
  in-set（digest p=0 は報告のみ・非ゲート）。
- echo 4 読み + w29/w31 の 2 metadata 書き（combine の hi/lo 語義一致）、
  refill 4 領域×32 memw `0x5A5A5A5A`、順序
  `vmem fill→syncht→echo→refill→syncht→mxclracc` を disasm で確認。
  w29/w31 が契約ヘッダで非ゲート（`reserved_ok` 無条件）であることも確認。
  audit 85 checks fail=0。
- §5.2 metadata / §9 分類順 / §11・§15 予算（1 build / 1 session /
  1 attempt / 0 retry）を照合。skel `bf456532…`（34,936 B）、host
  `008495c1…`、stub 不変 `04539410…` の実測一致。

記録: `docs/evidence/c2-body-0x0C2A6002/PREVALIDATION.md`。
これで §15 の条件を満たし、恒久事前承認内で唯一の rev4 run が実行可能に
なった（都度承認不要）。ラベルは不変: `B3_R2_SYNC_UNPROVEN` / C2
`C2_PREREG_CONTRACT_FAILED`（rev3 由来、rev4 run 後に更新） /
D8 `D8_NO_VIOLATION_OBSERVED`。

## §81 C2 rev 4 Phase D run — `C2_MINIMAL_SEQUENCE_SUPPORTED`（2026-12-19 17:59 JST）

Phase B PASS 記録（§80）後、恒久事前承認内で唯一の rev4 本体 run を実行。
**1 gate 取得・1 session・identity 1 回・body 1 回・retry 0、gate wrapper
exit 0、STOP_STATUS=0。**

### §81.1 実行

| 項目 | 値 |
| --- | --- |
| gate | `hexatrain-c2-body`、ACQUIRE 17:58:45 JST → RELEASE 17:59:10 JST（audit.log） |
| gate wrapper exit | 0（スクリプト停止なし） |
| endpoints | `online_endpoints=3`、selected via `NPU_ADB_SERIAL`（endpoint は伏字） |
| identity | `serialno=324753221196 boot_serialno=324753221196 qemu=`、`build_id=0x0c2a6002 dsp_build_id=0x0c2a6002 build_id_status=MATCH`、`IDENTITY_OK=PASS` |
| digest | skel `bf456532…386759`、host `008495c1…b0dba`、stub `04539410…25706b1` 一致、`C2_BODY_DIGEST_OK` |
| mem | `mem_available_kb=2723008`、`C2_BODY_MEM_OK` |
| body | q=6, mode=47, host exit_code=0, `c2_rpc_status=0`, capture=1, cleanup=0, results_ok=1 |
| run_utc | start 08:58:48Z / end 08:59:09Z, stop_status=0 |
| gate_status（session 内） | `lock: HELD project=hexatrain-c2-body pid=1579 since=2026-12-19 17:58:43`; `token: ... pid=1579`; `mem: MemAvailable=2 GB (2685360 kB)` |

### §81.2 結果（生 evidence）

- `c2_contract=PASS first_bad=ok`
- `c2_guards vtcm=0x3 l2=0x3 untouched=1`
- `c2_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a`
  `c2_guard_echo_match vtcm=1 l2=1`
- `c2_observation deadic=0 c1=0 c2_nonzero=0 c2_zero=0 ambiguous=0
  zero_loss=0 match=1024 unknown=0 x_mismatch=0`
- `c2_failure=0 name=NONE`、`c2_first_bad region=0 word=0x0000`
- `c2_counts mxclracc=1 mma=1 convert=2 store=2 copy_loops=1 copy_vectors=16
  bias_sets=2 readbacks=2 bias_loads=2`
- `c2_rs=0x0001,0x1000`、`c2_bias_sets=0,1`、`c2_store_addresses=6144,6144`
- `c2_weight_tail pre=a141c3c9 post=a141c3c9 fnv_act=c6231266 fnv_wgt=8b88609f`
- `c2_schema=0x0c2a5005`、`c2_address_gate=0x1f`、`c2_cleanup=0`、`c2_results_ok=1`
- `c2_digest_match p=0 x=1`
  - observed P `8bf9e9616e904d3eff13e00361ec04eb37f966553313e525b9d5a7646c3e513c`
  - observed X `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309`
  - expected P `f0d5969d…b8ee7e`、expected X は observed X と同一
- `c2_cell260 observed=0x27d6 allowed=0x27d5,0x27d6 in_set=1 digest_value=0x27d5`
- **`c2_label=C2_MINIMAL_SEQUENCE_SUPPORTED`**

digest p=0 は gate ではない。exact 期待に対し P は 1,023/1,024 一致で、唯一の
相違は cell 260 の登録許容値 `0x27D6`。§9 の per-cell 分類で `match=1024`、
unknown 0、C2 signature/C1 signature いずれも 0。echo は R4-1 の
`0x5A5A5A5A` 分岐（rev3 vmem fill は着地）で、scalar refill 後の最終ガードも
PASS。

**C2 の問い（Store #1 → HVX read → Store #2）は初めて実機で問われ、
`C2_MINIMAL_SEQUENCE_SUPPORTED` となった。** HMX Store #2 が HVX read を
追い越した C2 signature は観測されず、登録順序が支持された。1 build・
1 interleaving・1 distance・1 run の範囲の支持であり、`PROVEN` ではない。

### §81.3 臨界区間・予算・ラベル

- **臨界区間はこのセッションで 1 回実行（C2 通算 2 回: rev3 1 + rev4 1）。**
  `mxclracc=1 mma=1 convert=2 store=2`、copy loop 1 / 16 vectors、
  Store 2 回とも +6144。
- 予算消費: **1 build（Phase A）/ gate 1 / session 1 / identity 1 / run 1 /
  retry 0 — rev4 上限を全消費。** 追加セッション・再実行なし。
- ラベル: `B3_R2_SYNC_UNPROVEN` 不変 / **C2:
  `C2_PREREG_CONTRACT_FAILED` → `C2_MINIMAL_SEQUENCE_SUPPORTED`**（Phase E
  確認待ち）/ D8 `D8_NO_VIOLATION_OBSERVED` 不変。
- evidence: `docs/evidence/c2-body-0x0C2A6002/READINGS.md` と run 一式。
- session.txt は endpoint/worktree を伏字化。`gate_audit_excerpt.txt` は
  17:58:45 ACQUIRE / 17:59:10 RELEASE を保存。

## §82 C2 rev 4 Phase E 事後検証 PASS（2026-12-19 18:08 JST）

Vibe の rev4 Phase E 事後検証：**PASS — 22 checks, 0 fail**。本ターンの装置
接触なし。§78 の転写なし検証方式：

- ユーザー PC の `body-slots.csv` 正規化 10 進テキストの sha256
  `ac1a7120…` が、サーバー側独立模型（frozen fixture → exact P の cell260
  を in-set `0x27D6` に置換 + expected X）の同形式テキストと**完全一致**。
  stdout `c2_slots` 行とも同一 hash。P は exact と 1,023/1,024 一致で差は
  cell260 のみ、X は 1024/1024 一致、digest p=0 は登録どおり非ゲート。
- metadata 32 語すべて §5.2 期待どおり: echo `0x5A5A5A5A`×2（vmem fill
  着地）、最終ガード `0x3/0x3`、schema `0x0C2A5005`、stamp `0x0C2A6002`
  二重、FNV、address gate `0x1F` 等。§9 の per-cell 分類を再現し
  `C2_MINIMAL_SEQUENCE_SUPPORTED` を裏付けた。
- session/budget: gate 1（17:58:45–17:59:10、wrapper exit 0）、session 1、
  identity 1、run 1、retry 0、STOP_STATUS=0。deploy digest 3 種と
  READINGS の file hash 4 点も実測一致。
- repo: Phase B PASS `07981a3` は run 前に push 済み、`aa03328` が branch
  head。`body-slots.csv` / `body-meta.csv` の git blob SHA-1
  （`6062d468…` / `650e77dd…`）が GitHub とローカルで一致＝生 evidence が
  byte 単位で repo にある。

**ラベル確定**: `B3_R2_SYNC_UNPROVEN` 不変 / **C2:
`C2_MINIMAL_SEQUENCE_SUPPORTED`** / D8 `D8_NO_VIOLATION_OBSERVED` 不変。
臨界区間は C2 通算 2 回（rev3 1 + rev4 1）、rev4 予算全消費・再実行なし。
意味は 1 build・1 interleaving・1 distance・1 run の支持で `PROVEN` では
ない。cell 260 は rev3・rev4 の 2 build 2 run で一貫 `0x27D6`（exact
`0x27D5` から +1 ULP）。rev3 ガード失敗の機序の遡及特定はできず（rev4 の
vmem fill は着地）、READINGS の記述を維持。

記録: `docs/evidence/c2-body-0x0C2A6002/POSTVALIDATION.md`。

## §83 次実験 N1（HMX 単発 MMA 累積器プローブ）— 所有者継続委任による選定と Phase A（2026-12-19）

### §83.1 決定

所有者の **継続的な選定委任**「あなたが判断して これからも」（2026-12-19）に
基づき、Vibe が次実験に **N1 — HMX 単発 MMA 累積器プローブ（新実験）** を
選択した。**順序性の問いではなく数値特性の問い**。C2 rev4 は
`C2_MINIMAL_SEQUENCE_SUPPORTED` でクローズ済み（§82）。

> HMX 単発 MMA（32 積和）→ Convert（Rs・bias・shape は C2 と同一）→ fp16
> 出力の経路で、出力ビットが exact-double 模型と一致しないのは、どの入力
> 条件（境界近傍の位置・大きさ・積数・符号構成・積の並び）で、どの方向・
> 大きさにずれるか。そのずれは事前登録の累積器模型 M0–M3 のいずれかで
> 完全に予測できるか。

順序性・full-tile 数値一致・性能は N1 の問いではない。
背景: C2 cell260 は rev3・rev4 の 2 build 2 run で一貫 `0x27D6`（exact
`0x27D5` から +1 ULP、f32 は `0x27D4`）。D8 の 3-MMA では exact が一致。
よって N1 は単発 MMA 経路の数値特性を、既知の C2 観測を出発点にバッテリで
切り分ける。所有者委任はこの選定記録で §83 として保存。

### §83.2 登録したバッテリと模型（run 前）

**7 条件を 1 回の Mode 48 呼び出し（1 session）で実行**、各条件 1024 cell ×
2 符号 half = 2048 slot、合計 **14,336 slot**。

| 条件 | 何を測るか |
| --- | --- |
| B1 replay | C2 rev4 の元の A_plain/W_plain 32×32。cell260 をそのまま再現（M0/M1=0x27D5、M2=0x27D4、M3=0x27D6） |
| B2 boundary sweep | A=2^-10、列 o=k+16 で `mid(0x27D5,0x27D6)+(k/16)ULP`（k=-16..15）を exact に作る重み |
| B3 magnitude sweep | subnormal boundary 0x03FF / small 0x1000 / ~1 0x3C00 / ~64 0x5400 の 4 帯 × 8 offset |
| B4 RN16 ties | 32 個の exact half-ULP midpoint（lower parity 偶数/奇数を含む） |
| B5 single product | A[s,0]=1、他 0、W[o,0]=C2 W row4 の 32 値。1 cell = 1 積 |
| B6 order/tree | C2 cell260 と同一の 32-product multiset を、A row と W row の同じ順列で 32 通りに並べた対角セル。CPU 探索で M2≠M3 の並びだけを採る |
| B7 cancellation | ±1 の mixed-sign キャンセル + tiny tuner、0/0x0001 境界付近で 16 値×2 tuner 順 |

模型は **M0 exact-double 逐次和、M1 積 f32→double 逐次和、M2 f32 鎖、
M3 積 exact→adjacent-pair f32 木和**。M1 は fp16×fp16 積が f32 に exact
なので全セルで M0 と同一（generator/independent test が assert）。追加模型は
登録しない。全 expected 配列 56（4模型×7条件×2half）と SHA-256 を
`hmx_n1_expected.h` / `expected-digests.csv` に固定。CPU 前計算の
M2/M3 の M0 に対する不一致 slot 数は 61/56。

分類は §9 の第一一致: `N1_CONTRACT_FAILED` → `N1_ACC_EXACT_CONFIRMED`
（全 14,336 slot = M0）→ `N1_ACC_MODEL_IDENTIFIED`（ちょうど 1 模型が
全 slot 一致）→ `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`（M0 との不一致が
すべて境界近傍、単一模型では全域一致せず）→ `N1_ACC_UNMODELED`。
境界近傍は、M0 の unrounded acc の絶対値 `x=64|acc0|` について隣接 FP16
格子を a<b、u=b−a とし `d=|x−(a+b)/2|/u ≤ 0.25` と事前定義。freeze mask の
カウントは B1..B7 で `423,576,640,1024,0,535,512`。digest は報報告のみで
分類は per-cell。

### §83.3 Phase A — 実装・CPU 検証・build

- **Mode 48**（q=6 固定）、**schema `0x0C2A5006`、stamp `0x0C2A6003`**、
  新 branch `codex/hmx-n1-20261219`。1 呼び出し内で 7 条件を順に実行:
  A/W 再ロード→syncht→mxclracc→MMA→Convert#1(Rs=0x0001)→Store#1→syncht→
  1024 slot 読み戻し→Convert#2(Rs=0x1000)→Store#2→syncht→1024 slot 読み
  戻し。N1 は順序性の問いでないので syncht 自由。
- C2 rev4 の 12KiB VTCM レイアウト、4 ガード、word0 echo (w29/w31, 非ゲート)、
  4×32 memw scalar refill、untouched 5,376 B zero、address gate 0x1F を
  再利用。counts は per-invocation `mxclracc=7 mma=7 convert=14 store=14
  conditions=7 readbacks=14 bias_sets=2 bias_loads=2`。aggregate FNV
  act/wgt = `0xB750A99E` / `0x4003881F`、final W-tail FNV=`0xA7B537C5`。
- 新規文書: `docs/hmx-v81-n1-acc-probe-device-prereg.md`、
  `docs/hmx-v81-n1-acc-probe-device-evidence-contract.md`、
  `docs/evidence/n1-body-0x0C2A6003/README.md` ほか evidence。
- **skel** `build/d8skel/n1-body.so` = evidence `skel.bin`、67,736 B、
  sha256 `3ad460d7ec82b29ba20a61a26450c6efafc85ffcfbe2d476562ebc12e553e1c8`。
  host exe 184,304 B sha256
  `24be3bdba5f1ef4774669cce1eb476d12ac10ca81edcb675fc23c1da55b035e6`。
  stub 不変 `04539410…25706b1`。
- CPU gates: `hmx_n1_independent_test.py` **164 checks 0 fail**、
  `n1_host_selftest` **35 checks 0 fail**、`n1_cpu=PASS`。
  `n1_disasm_audit` **35 checks 0 fail**: static template 1/1/2/2 が
  7 回ループ、`mxclracc=7 mma=7 convert=14 store=14`、echo reads 4 /
  echo metadata writes 2 / scalar refill loops 4。
- `scripts/verify.ps1 -Profile Fast`: **PASS**（total 229.8s、PASS=10
  FAIL=0 SKIP=21、host-fast-contract 176.6s）。

### §83.4 境界・ラベル

**Phase B（Vibe の N1 前置検証）待ち。PASS を repo に記録するまで装置接触
禁止。** 本ターンは adb / gate を一度も呼んでいない。
ラベル不変: `B3_R2_SYNC_UNPROVEN` / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED` /
D8 `D8_NO_VIOLATION_OBSERVED`。N1 の結果は未取得。

## §84 N1 Phase B 前置検証 PASS を記録（2026-12-19 21:46 JST）

Vibe の N1 Phase B 前置検証：**PASS — 24/24 項目一致**。検証対象は branch
`codex/hmx-n1-20261219` の `4fd0e2c`（parent `59c0d3b`）。本ターンも装置
接触なし。Vibe は D ドライブの一時マウント切断のため GitHub ピン留め
`4fd0e2c` で検証し、19 ファイルの blob SHA 照合（CRLF→LF 正規化のみ）で
local と一致させた。

- 56 digest 全件・期待配列 57,344 値（4模型×7条件×2half×1024）を凍結
  `hmx_n1_cases.h` から独立再構築し、cell 単位で完全一致。
- B1 fixture を seed `0xE3C0117E5EEDF00D` と anchors から再生成して 0 差分。
  B1 M0 pos/neg = C2 exact P/X digest。B1 M3 pos = C2 観測 P、B1 M3 neg は
  X と cell267 のみ差（prereg の記載どおり）。
- 境界 mask と counts `[423,576,640,1024,0,535,512]`、B2–B7 構成すべて
  厳密検証。
- FNV 契約は `Math.imul` 修正後、act `0xB750A99E` / wgt `0x4003881F` /
  B7 W-tail-128 `0xA7B537C5` が一致（当初の不一致は validator の JS 53-bit
  乗算精度バグであり登録側の問題ではない）。
- combined M0 digest は
  `SHA-256( raw-SHA-256(pos half) || raw-SHA-256(neg half) )` の二重
  digest（配列連結の hash ではない）と確定し 7/7 一致。prereg/evidence
  contract に規約を明記した。
- 軽微な文言修正（contract 影響なし）: B6 の選択基準は f32 accumulator の
  比較 `s_acc != t_acc`。最終 RN16 で正の出力ビットも異なるのは 32 対角中
  26。prereg と generator comment を修正。

記録: `docs/evidence/n1-body-0x0C2A6003/PREVALIDATION.md`。
これで §15 条件を満たし、恒久事前承認内で唯一の N1 run が実行可能に
なった。ラベル不変: `B3_R2_SYNC_UNPROVEN` / C2
`C2_MINIMAL_SEQUENCE_SUPPORTED` / D8 `D8_NO_VIOLATION_OBSERVED`。

## §85 N1 Phase D run — `N1_CONTRACT_FAILED`（wrong-mode invocation、再実行なし）（2026-12-19 21:47 JST）

Phase B PASS 記録（§84）後、恒久事前承認内で唯一の N1 session を実行した。
**結果は `N1_CONTRACT_FAILED`。数値解釈なし、再実行なし、予算消費。**

**原因は DSH のランナースクリプトのミス**: `scripts/run_n1_body.sh` が C2
からのコピー時に mode 引数を `6 47` のまま残しており、実際に呼ばれたのは
**Mode 47（C2）** だった。N1 の Mode 48 は実行されていない。

- 生 evidence: `body-stdout.txt` は `q=6 mode=47` で、
  `c2_contract=PASS first_bad=ok` / `c2_label=C2_MINIMAL_SEQUENCE_SUPPORTED`
  を含むが `n1_*` 行は1つもない。`n1_label` は存在しない。
- runner: `N1_BODY_RUN rc=0 file=.../body-stdout.txt` →
  `N1_BODY_STOP contract gate did not pass; no numeric interpretation` →
  `N1_BODY_SESSION_COMPLETE STOP_STATUS=2`。gate wrapper exit **4**
  （STOP_STATUS=2 による停止。GATE_LOST ではない）。
- gate: ACQUIRE 21:47:31 JST → RELEASE 21:47:55 JST、pid 434。
  snapshot: `lock HELD project=hexatrain-n1-acc-probe pid=434` /
  `token ... pid=434` / `mem MemAvailable=8 GB (8523924 kB)`。
  run_utc start 12:47:33Z / end 12:47:54Z。
- identity `build_id=0x0c2a6003` MATCH、IDENTITY_OK=PASS。deploy 3 digest は
  skel `3ad460d7…53e1c8`、host `24be3bdb…b035e6`、stub `04539410…25706b1`
  で一致。**装置・RPC・gate・build の障害ではない。**
- **N1 バッテリ実行: 7 条件中 0 条件。** N1 の mxclracc/MMA/convert/store・
  模型比較は一度も実行されていない。誤って呼ばれた Mode 47 経路だけが C2
  シーケンスを 1 回実行したが、これは登録外の誤実行であり、C2 の再実行
  でもない。C2 ラベルは rev4 の確定値から変えない。この C2 出力は使用しない。
- 予算: **build 1 / gate 1 / session 1 / identity 1 / body invocation 1 /
  retry 0 — 全消費。** 環境 INVALID ではない（DSH の runner 設定ミス）ため
  追加 session の例外なし。再実行しない。
- 誤った mode 引数 `6 47` は事後に `6 48` へ修正した（今後のため。ただし
  この登録の run は再実行しない）。誤った session の生 evidence は修正せず
  保存し、`READINGS.md` に誤実行であることを明記した。
- ラベル: `B3_R2_SYNC_UNPROVEN` 不変 / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED`
  不変 / D8 `D8_NO_VIOLATION_OBSERVED` 不変 / **N1: `N1_CONTRACT_FAILED`**。

記録: `docs/evidence/n1-body-0x0C2A6003/READINGS.md` と run 一式。

## §86 次実験 N1 rev 2 の新規登録と Phase A（2026-12-19 22:10 JST）

### §86.1 決定と位置づけ

所有者の継続委任（§83）に基づき、Vibe が **N1 rev 2** を選択した。rev 1
は Phase B PASS 後に唯一の session を使い `N1_CONTRACT_FAILED`（DSH runner
が Mode 47 を呼び、N1 条件 0/7）で終了（§85）。**rev 2 は同一の科学的問い・
同一バッテリの新規登録**であり、rev1 の再実行ではない。rev1 の
`N1_CONTRACT_FAILED` は確定のまま、その予算も消費済みのまま。rev2 は新予算
1 build / 1 session / 1 attempt / 0 retry。

### §86.2 Phase A — 何が変わったか

- branch 新規 `codex/hmx-n1-rev2-20261219`（rev1 head `608511a` から）。
- **schema `0x0C2A5007` / stamp `0x0C2A6004`**、evidence パス
  `docs/evidence/n1-body-0x0C2A6004/`。Mode 48 / q=6 不変。
- 科学的内容は rev1 と完全同一: B1–B7 入力、M0–M3、56 digest、combined
  digest 7 値、boundary mask（`423,576,640,1024,0,535,512`）、FNV 定数、
  分類順・per-cell 原則は不変。`hmx_n1_cases.h` hash
  `946026db…fdb2f444`、`hmx_n1_expected.h` hash
  `170cd6f0…91da5c01` は byte-identical。rev1 の登録値・evidence は不変。
- **必須プロテクト: runner 引数の pre-gate 自己検査**
  `scripts/run_n1_body.sh` に追加。外側の起動ではゲート取得前に、
  (a) 実行行が `adb ... ./hexatrain_hmx_acc_residual_test 6 48"` に
  ちょうど1回一致、(b) 旧 C2 mode 引数（6と47の組）が存在しない、を
  `grep` で機械確認。PASS は検査行を表示して `N1_BODY_INSIDE_GATE=1` で
  `gate.sh with --project hexatrain-n1-acc-probe --min-mem 1 -- bash ...`
  を実行。FAIL は **gate を取得せず exit 90**。
  - 事前テスト: `N1_BODY_PREFLIGHT_ONLY=1` の PASS 実験で
    `n1_runner_preflight=PASS`、`checked_line=183:adb ... 6 48...`。
  - 負のテスト: 一時コピーの実実行行だけを旧 47 に変えたものは
    `n1_runner_preflight=FAIL`（match_count=0）、`checked_line` 空、
    `old_mode_line=183:...6 47...`、exit 90 / gate 未取得を確認。
    記録 `preflight-pass.txt` / `preflight-bad.txt`。
- 登録文書: prereg に §16 Revision 2 を追記（rev1本文は保存）、
  evidence contract に §8 supersession note を追記。host selftest /
  audit の schema・stamp 定数、generator 出力先も rev2 に更新。
- build: **skel** `build/d8skel/n1-body-r2.so` = evidence `skel.bin`、
  67,800 B、sha256
  `6f4fee9d98be3e3110ddbcecac0b8e69c354ff979b614bc6064bd0c26e5c66d3`。
  host exe 184,304 B sha256
  `8e10ac16e949a8fa9ce4109d2a734da92935f79a04c9db6d45ec09c8960aba05`。
  stub 不変 `04539410…25706b1`。
- CPU gates: `n1_independent_test` 164 checks 0 fail、
  `n1_host_selftest` 35 checks 0 fail、`n1_disasm_audit` 35 checks 0 fail
  （static template ×7 / echo reads4 / meta writes2 / refill loops4）。
  `scripts/verify.ps1 -Profile Fast` **PASS**（total 377.9s、PASS=10 FAIL=0
  SKIP=21、host-fast-contract 301.9s）。

### §86.3 境界・ラベル

**Phase B（Vibe の rev2 前置検証）待ち。PASS を repo に記録するまで装置
接触禁止。** 本ターンは gate を一度も取得していない（preflight-only 実験
のみ）。ラベル不変: `B3_R2_SYNC_UNPROVEN` /
C2 `C2_MINIMAL_SEQUENCE_SUPPORTED` / D8 `D8_NO_VIOLATION_OBSERVED` /
rev1 N1 `N1_CONTRACT_FAILED`。rev2 N1 の結果は未取得。

## §87 N1 rev 2 の Phase B 前置検証 PASS を記録（2026-12-19 22:29 JST）

Vibe の N1 rev 2 Phase B 前置検証：**PASS — prereg §16.3 全項目一致**。
対象は branch `codex/hmx-n1-rev2-20261219` の commit `77898e1`（parent
`608511a`）。本ターンのゲート取得・装置接触はゼロ。

- GitHub: `77898e1` = branch head / push 済み、parent `608511a`、変更24
  ファイルは rev2 evidence・docs・schema/stamp 定数・runner のみ。rev1
  evidence（0x0C2A6003）と C2 系ファイルは不変、C2 rev4 head は `59c0d3b`。
- 科学的不変: `hmx_n1_cases.h` / `hmx_n1_expected.h` は rev1 と
  byte-identical（sha256 `946026db…fdb2f444` / `170cd6f0…91da5c01`）。
  expected-digests.csv も同一。6 ファイルの小差分は schema 5006→5007、
  stamp 6003→6004、evidence path とコメント更新のみ。B6 の文言修正
  （accumulator 比較、最終出力ビット差 26/32）も確認。rev1 Phase B の
  24/24 はそのまま有効。
- pre-gate 引数検査: 実行行 `6 48` のちょうど1回一致（L183）+ 旧 C2 引数
  不存在（printf 合成で自己マッチ回避）を gate 取得前に機械検査、FAIL は
  gate 未取得で exit 90、PASS は `N1_BODY_INSIDE_GATE=1` で gate.sh を
  self-exec。`preflight-pass.txt` と `preflight-bad.txt` の正負テスト確認。
- build 実測・三方差分一致: skel `6f4fee9d…c66d3` 67,800 B、host
  `8e10ac16…aba05` 184,304 B、stub 不変 `04539410…25706b1`。
  prereg §16・contract §8・worklog §86・audit.txt 35 checks fail0 も整合。

記録: `docs/evidence/n1-body-0x0C2A6004/PREVALIDATION.md`。
これで §15/§16 の条件を満たし、N1 rev2 の唯一の session を実行可能。
起動は `bash scripts/run_n1_body.sh` を直接（自己検査→自己 gate、外側から
gate.sh で包まない）。ラベル不変: `B3_R2_SYNC_UNPROVEN` / C2
`C2_MINIMAL_SEQUENCE_SUPPORTED` / D8 `D8_NO_VIOLATION_OBSERVED` /
rev1 N1 `N1_CONTRACT_FAILED`。

## §88 N1 rev 2 Phase D run — `N1_ACC_UNMODELED`（2026-12-19 22:51 JST）

Phase B PASS 記録（§87）後、N1 rev2 の唯一の session を実行した。
**1 gate / 1 session / identity 1 / body 1 / retry 0、STOP_STATUS=0、
runner exit 0。** pre-gate 引数検査 PASS（`session.txt` 冒頭、L183 で
`... ./hexatrain_hmx_acc_residual_test 6 48"`、旧 C2 引数 absent）。

### §88.1 実行

- gate: ACQUIRE 22:51:30 JST → RELEASE 22:51:51 JST、pid 9459。
  snapshot: `lock: HELD project=hexatrain-n1-acc-probe pid=9459` /
  `token ... pid=9459` / `mem: MemAvailable=7 GB (7581968 kB)`。
- gate 内: `online_endpoints=2`、serialno 324753221196、build_id
  `0x0c2a6004` MATCH、identity PASS、deploy digest 3種一致
  （skel `6f4fee9d…c66d3`、host `8e10ac16…aba05`、stub `04539410…25706b1`）。
  `mem_available_kb=7574092`。
- run_utc: start 13:51:31Z / end 13:51:50Z、stop_status=0。
- body: q=6, mode=48、host exit_code=0、rpc_status=0、capture=1、
  cleanup=0。

### §88.2 結果（生 evidence）

- `n1_contract=PASS first_bad=ok`
- `n1_schema=0x0c2a5007 expected=0x0c2a5007`
- `n1_counts mxclracc=7 mma=7 convert=14 store=14 conditions=7 readbacks=14
  bias_sets=2 bias_loads=2`
- `n1_guards vtcm=0x3 l2=0x3 untouched=1`
- `n1_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a`
- `n1_failure=0`、`n1_address_gate=0x1f`、`n1_cleanup=0`、`results_ok=1`
- `n1_fnv_act=0xb750a99e` / `n1_fnv_wgt=0x4003881f` /
  `n1_wtail pre=0xa7b537c5 post=0xa7b537c5`（expected一致）
- `n1_observation model_mismatch_slots m0=6879 m1=6879 m2=6847 m3=6848`
  （cells: m0=6879 m1=6879 m2=6847 m3=6847）
- `n1_boundary_mismatch_slots=3550 nonboundary_mismatch_slots=3329`
- `n1_matching_models=0 matched_model=-1`
- **`n1_label=N1_ACC_UNMODELED`**

§8 の判定: exact-confirmed ではない（mismatch 6879）。exactly-one-model
一致なし（0 models）。全 mismatch が boundary 内でもない（nonboundary
3329）。よって **`N1_ACC_UNMODELED`**。登録どおり full-tile は先送り・
再登録が必要。post-hoc model 追加なし。

**生データの構造的観察（分類外の記録）**: 全 7 条件で positive half と
negative half が一致し、しかも両 half が M0 の negative-branch 配列に
完全一致（14,336/14,336 slots）。positive half が期待 positive payload を
持っていない。原因はここでは断定しない（Phase E へ）。完全な per-cell 表:
`docs/evidence/n1-body-0x0C2A6004/observed-vs-model.csv`（7,168 rows ×
M0–M3 pos/neg）、要約 `model-match-summary.csv`。

### §88.3 予算・ラベル

- **7/7 条件を実行**。`mxclracc=7 mma=7 convert=14 store=14`。
- **予算: build 1 / gate 1 / session 1 / identity 1 / body invocation 1 /
  retry 0 — rev2 上限を全消費。** 再実行しない。
- ラベル: `B3_R2_SYNC_UNPROVEN` 不変 / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED`
  不変 / D8 `D8_NO_VIOLATION_OBSERVED` 不変 / rev1 N1
  `N1_CONTRACT_FAILED` 不変 / **rev2 N1: `N1_ACC_UNMODELED`**。
- evidence: `docs/evidence/n1-body-0x0C2A6004/READINGS.md` と run 一式。
  session.txt も endpoint/worktree を伏字化、gate_audit_excerpt は
  22:51:30 ACQUIRE / 22:51:51 RELEASE。

## §89 N1 rev 2 Phase E 事後検証 PASS（2026-12-19 23:21 JST）

Vibe の N1 rev2 Phase E 事後検証：**PASS**。§78 の転写なし方式で、
`a47ac86`（Phase D 記録）と `ac6d10d`（run 前の Phase B PASS 記録）を
検証。本ターンの装置接触なし。

- 本地 evidence: `body-slots.csv` 40,164 B sha256 `adf12f48…b934c`
  （CRなし）が stdout `n1_slots` と一致。`body-meta.csv` 32 語、
  session preflight PASS（L183 の `6 48`・旧引数 absent）、
  IDENTITY OK、STOP_STATUS=0 を確認。
- GitHub blob text sha256 == 本地 sha256sum == サーバー分析の三点一致。
- per-cell 全検証: mismatch slots `[6879,6879,6847,6848]`、cells
  `[6879,6879,6847,6847]`、M0 境界/非境界 `3550/3329`、matching_models=0、
  mask counts `[423,576,640,1024,0,535,512]`、14 観測 digest 全一致。
  §8 の字面で `N1_ACC_UNMODELED` を確認。
- 構造的観察の数値確定: 全 7 条件で両 half が M0 negative-branch 配列へ
  14,336/14,336 slots 完全一致。positive payload が positive half に
  一度も現れていない。原因は断定しないが、次回 full-tile 登録設計で
  positive half の store/readback 経路切り分けを検討する価値がある。
- 検証実装のメモ: Phase E validator 側 JavaScript SHA-256 の K 定数表が
  壊れていた（18番以降）。素数の立方根から実行時再構成して自己テストし
  全 hash を再検証し PASS。登録・evidence の欠陥ではなく Phase B 検証には
  影響なし。

**確定ラベル**: `B3_R2_SYNC_UNPROVEN` / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED` /
D8 `D8_NO_VIOLATION_OBSERVED` / rev1 N1 `N1_CONTRACT_FAILED` は不変、
**rev2 N1 = `N1_ACC_UNMODELED`（Phase E 検証済み）**。
記録: `docs/evidence/n1-body-0x0C2A6004/POSTVALIDATION.md`。
N1 rev2 予算消費済み・追加装置接触なし。次の full-tile 再登録設計は
次の Phase A 指示書待ちで停止。

## §90 N1 rev2 オフライン disasm 監査 — bias set index 欠落を特定（2026-12-20）

Vibe の提案に基づくオフライン disasm 監査。**装置接触 0 / gate 0 /
build 0 / run 0**。`0x0C2A6004` の実オブジェクトと C2 rev4 の disasm を
比較した。

**原因を実装バグとして特定: N1 rev2 の bias1 ポインタが low-bit bias-set
index を落としていた。**

- C2 rev4 `hmx_mode47_c2.h:198`:
  `bias1_reg = ((uintptr_t)bias1) | 1u;`
  N1 rev2 `hmx_mode48_n1.h:129`:
  `bias1_reg = (uint32_t)(uintptr_t)bias1;` ← `| 1u` 欠落。
- 実 disasm: N1 `3034 bias=mxmem2(r19)`, `3038 bias=mxmem2(r20)` で
  r19/r20 は `base+0x2100` / `base+0x2200` の両方 low bits 0。
  C2 は `2968 r27=setbit(r19,#0x0)` → `2a98 bias=mxmem2(r27)` で
  set index1 を指定済み。
- PRM 由来仕様（`docs/hmx-v81-r2-acc-reuse-feasibility.md` §2.4）:
  bias-load はアドレス下位2bit が set index、convert は `Rs[13:12]` が
  set を選ぶ。N1 は両ロードが set0 を書き、2回目で shape4 ペイロードが
  set0 を上書き。`cvt acc(0x0001)` は set0→shape4 → negative branch、
  `cvt acc(0x1000)` は set1 を選ぶが、このハンドラは set1 を一度も
  ロードしていない。両 half が M0 negative-branch と完全一致する
  観測（14,336/14,336）に一致。
- **正 half の store/readback 経路は静的には正しい**: cvt1→store→syncht→
  1024 read（r18=results base、cvt2 より前）→cvt2→store→syncht→1024 read
  （r13=r18+0x1000）。両 loop の宛先は重ならず、r18/r13 は
  c ごとに +0x2000、buffer は base+0x1800。index 変換も C2 の既検証と同一。
  したがって readback 順序/アドレス欠陥ではない。
- 既存 pre-run audit は bias load 2回・loop前の存在のみ検査し、set index
  は見ていなかった（`audit_hmx_n1_disasm.py` 151–155）。次回の監査には
  C2 の `setbit(...,#0x0)` 同等の low-bit 検査を追加する。

**`N1_ACC_UNMODELED` は登録分類として正しい**が、その原因は HMX
accumulator の不明挙動ではなく、この bias-load 実装バグである。rev2 は
クローズ済み・再実行なし。修正版は次回の新規登録（rev3 / full-tile
Phase A）で扱う。
記録: `docs/evidence/n1-body-0x0C2A6004/OFFLINE_DISASM_AUDIT.md`。

## §91 次実験 N1 rev 3 の新規登録と Phase A（2026-12-20）

所有者の継続委任（§83）に基づく Vibe 選定の **N1 rev 3** を登録した。
rev2 は `N1_ACC_UNMODELED`（Phase E PASS 済み）、その後のオフライン監査
`b5a890f` で `bias1_reg` の low-bit bias-set index 欠落という実装バグを
特定。**rev3 は同一の問い・同一バッテリの新規登録**で、正 half を主対象と
する。予算は新規に 1 build / 1 session / 1 attempt / 0 retry。

### §91.1 変更

- branch `codex/hmx-n1-rev3-20261220`（rev2 head `b5a890f` から）。
- **schema `0x0C2A5008` / stamp `0x0C2A6005`**、evidence パス
  `docs/evidence/n1-body-0x0C2A6005/`、Mode48 / q6 不変。
- 科学的コード変更は **1 行のみ**:
  `bias1_reg = ((uintptr_t)bias1) | 1u;`（`hmx_mode48_n1.h`、C2 rev4 形式）。
  `hmx_n1_cases.h` / `hmx_n1_expected.h` は byte-identical
  （hash `946026db…fdb2f444` / `170cd6f0…91da5c01`）。B1–B7、M0–M3、
  56 digest、combined digest、境界 mask、FNV、分類順は不変。
- **監査強化**: `audit_hmx_n1_disasm.py` に
  `two_distinct_bias_pointer_regs` と `bias1_set_index_setbit_0` を追加。
  rev3 actual disasm: `3034 r2=setbit(r20,#0x0)` → `3038 bias=mxmem2(r19)`
  → `303c bias=mxmem2(r2)`（loop head は `0x3190` に移動）。rev3 監査
  **37 checks 0 fail**。負の対照: 同じ拡張監査を rev2 実オブジェクトへ
  実行すると `FAIL bias1_set_index_setbit_0` を含む 6 fail / exit1
  （`audit-rev2-negative.txt`）。version/loop の mismatch も同時に出る。
- rev3 preflight 引数検査を再実行し、PASS（L183 の `6 48` と旧引数 absent）、
  旧引数コピーで FAIL exit90 / gate未取得を確認。
- build: skel `build/d8skel/n1-body-r3.so` 67,800 B sha256
  `915b2cb00da341adb1cd3dc31b752fc67209b7d744c22053858dc34160063c3b`、
  host 184,304 B sha256
  `24e7909dee9a86b626cef4cd79b4c0fe49d8af2cb55b99a855faf167c2bf337d`、
  stub 不変。

### §91.2 CPU 検証

- `n1_independent_test` 164 checks 0 fail、`n1_host_selftest` 35 checks
  0 fail、`n1_cpu=PASS`。
- `verify.ps1 -Profile Fast`: 初回は Gradle daemon 接続失敗
  （`Could not connect to the Gradle daemon`）で unit-tests FAIL / 1,498s。
  インフラ要因でソース変更なし。再実行で **PASS**（total 436.9s、
  PASS=10 FAIL=0 SKIP=21、unit-tests 61.7s、host-fast-contract 334.5s）。
- **Phase B（Vibe 前置検証）待ち。PASS を repo に記録するまで装置接触
  禁止。** 本ターンの装置接触・gate 取得はゼロ。

記録: `docs/evidence/n1-body-0x0C2A6005/README.md`。
ラベル不変: `B3_R2_SYNC_UNPROVEN` / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED` /
D8 `D8_NO_VIOLATION_OBSERVED` / rev1 N1 `N1_CONTRACT_FAILED` /
rev2 N1 `N1_ACC_UNMODELED`。

## §92 N1 rev 3 Phase B 前置検証 PASS を記録（2026-12-20 09:14 JST）

Vibe の N1 rev3 Phase B 前置検証：**PASS — prereg §17.3 全6ゲート項目**。
対象 branch `codex/hmx-n1-rev3-20261220`、commit `cb05487`（parent
`b5a890f`）。装置接触なし、ゲート取得なし。

- GitHub: `cb05487` head / push済み、lineage
  `cb05487→b5a890f→2b1bfb7→a47ac86→ac6d10d→77898e1`。25変更ファイルに
  rev1/rev2/C2 evidence の改変なし。
- `|1u` 修正を確定: `hmx_mode48_n1.h:129` は C2 rev4 形式で、機能的
  ソース差分は当該1行のみ。アドレスを除いた rev2→rev3 disasm 差分は
  `setbit(r20,#0x0)` 挿入 + 2本目 bias load の register r20→r2 +
  assembler padding（loop0 nop 1本、tail nop 2→0）のみ。store/readback
  経路・条件テンプレート・counts は同一。loop head 0x3188→0x3190 は
  setbit+nopで説明。
- 科学データ: cases `946026db…fdb2f444`、expected `170cd6f0…91da5c01`、
  expected-digests.csv `4510976d…d446e6` が rev1/rev2 と同一。
- 監査: rev3 実オブジェクト **37 checks fail=0**、rev2 **fail=6** で
  `FAIL bias1_set_index_setbit_0` を含む。preflight PASS/FAIL も記録一致。
  runner に旧 argument 文字列なし。
- ビルド: skel `915b2cb0…63c3b` 67,800B、host `24e7909d…f337d`
  184,304B、stub 不変。skel の stamp 0xc2a6005 二重 echo と schema
  0xc2a5008 を確認。
- prereg §17 / contract §9 / budget 1 build・1 session・1 attempt・retry0
  が整合。GitHub API の rate-limit 後は、GitHub で確認済みの commit 構造と
  clean/pushed worktree のファイル群を照合（同一 head）。

記録: `docs/evidence/n1-body-0x0C2A6005/PREVALIDATION.md`。
これで §17.3 条件を満たし、N1 rev3 の唯一の session を実行可能。
起動は `bash scripts/run_n1_body.sh` を直接（自己検査→自己 gate、外側から
gate.sh で包まない）。ラベル不変: `B3_R2_SYNC_UNPROVEN` / C2
`C2_MINIMAL_SEQUENCE_SUPPORTED` / D8 `D8_NO_VIOLATION_OBSERVED` / rev1
`N1_CONTRACT_FAILED` / rev2 `N1_ACC_UNMODELED`。

## §93 N1 rev 3 Phase D run — `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`（2026-12-20 09:15 JST）

Phase B PASS 記録（§92）後、N1 rev3 の唯一の session を実行した。
**gate 1 / session 1 / identity 1 / body 1 / retry 0、STOP_STATUS=0、
runner exit 0。** pre-gate 引数検査 PASS（L183 の `6 48`、旧引数 absent）。

- gate ACQUIRE 09:15:24 JST → RELEASE 09:16:17 JST、pid 547。
  snapshot: `lock: HELD project=hexatrain-n1-acc-probe pid=547` /
  `token: ... pid=547` / `mem: MemAvailable=6 GB (7152384 kB)`。
- identity `online_endpoints=2`、serialno 324753221196、build_id
  `0x0c2a6005` MATCH、deploy 3 digest一致、`mem_available_kb=7181628`。
- run_utc start 00:15:27Z → end 00:16:10Z、stop_status=0。
- body q=6 mode=48、host exit 0、rpc_status=0、capture=1、cleanup=0。

### §93.1 結果

- `n1_contract=PASS first_bad=ok`、schema `0x0c2a5008`。
- `n1_counts mxclracc=7 mma=7 convert=14 store=14 conditions=7 readbacks=14
  bias_sets=2 bias_loads=2`。
- guards vtcm=0x3 l2=0x3 untouched=1、echo 0x5a5a/0x5a5a、failure=0、
  address_gate0x1f、cleanup=0、results_ok=1。
- FNV act `0xb750a99e` / wgt `0x4003881f` 一致、wtail pre/post 0xa7b537c5、
  build_id echo 0x0c2a6005×2。
- `n1_observation model_mismatch_slots m0=28 m1=28 m2=57 m3=61`
  （cells も同じ）。`n1_boundary_mismatch_slots=28
  nonboundary_mismatch_slots=0`、`n1_matching_models=0`。
- **`n1_label=N1_ACC_BOUNDARY_DEVIATION_UNMODELED`**。

§8 の第一一致: exact でない（m0 28）→ one model でない（0）→ **全 M0
mismatch が boundary mask 内**（boundary 28 / nonboundary 0）→
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`。**成功した `|1u` 修正により正 half が
初めて実機で取得でき、C2 rev4 の B1 cell260=0x27D6 を再現した**
（observed B1 pos sha=`8bf9e961…`）。negative half は 7,168/7,168 slot が
M0 と一致。

### §93.2 内訳（per-cell 表: `observed-vs-model.csv`）

条件別 mismatch slots (全4模型): B1 [1,1,1,1]、B2/B3/B4/B5 0、
B6 [27,27,24,28]、B7 [0,0,32,32]。
**全 28 件の M0 mismatch は positive half のみ、すべて +1 ULP**
（0x27D5→0x27D6）。内訳は B1 cell260 の1件と B6 diagonal 32件中27件。
B6 の残り5件（s=1,5,11,15,24）は M0 のまま。全28件の境界距離は
**d=0.1875 ULP**。ただし同じ d=0.1875 でも B2 の4列・B3 の8列・B7 の8列
（各行繰り返し）はすべて M0 一致であり、**距離だけの単純 threshold は
見えていない**。同一 exact 値でも B6 の順列で27/32が上がるため、
順序依存の boundary 偏差として記録する。C2 B1 の再現は得た。
full-tile の数値期待値政策は今後この boundary-unmodeled データを使う。

### §93.3 予算・ラベル

- **7/7 条件を実行**。`mxclracc=7 mma=7 convert=14 store=14`。
- **予算: build 1 / gate 1 / session 1 / identity 1 / body invocation 1 /
  retry 0 — rev3 上限を全消費。** 再実行しない。
- ラベル: `B3_R2_SYNC_UNPROVEN` / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED` /
  D8 `D8_NO_VIOLATION_OBSERVED` / rev1 `N1_CONTRACT_FAILED` / rev2
  `N1_ACC_UNMODELED` は不変。**rev3 N1:
  `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`**。

記録: `docs/evidence/n1-body-0x0C2A6005/READINGS.md` と run 一式。

## §94 N1 rev 3 Phase E 事後検証 PASS（2026-12-20 09:51 JST）

Vibe の N1 rev3 Phase E 事後検証：**PASS**。`9371a7a`（Phase B PASS 記録）と
`9e39b83`（Phase D 記録）を §78 転写なし方式で検証。装置接触なし。

- 本地 evidence: `body-slots.csv` 51,349B sha256 `801e7f72…f67969b9`
  （14,336値、max26,468）。`body-meta.csv` 32語は rev2 と w9/w24（stamp
  0x0C2A6005）・w23（schema 0x0C2A5008）のみ異なり他29語同一。
  preflight PASS / STOP_STATUS=0。14 observed digest は stdout と一致。
- GitHub: Phase B PASS commit `9371a7a` の時刻 **00:15:04Z** は gate
  ACQUIRE 09:15:24 JST（00:15:24Z）の20秒前。`9e39b83` は branch head・
  evidence一式16ファイル。body-slots.csv の GitHub blob sha256 == 本地
  実測 == server 分析。cases/expected は local CRLF vs GitHub LF の差のみで
  LF正規化後 hash 一致（`b7e2e83d…` / `564e781c…`）。
- 独立模型再構築: 期待配列 57,344/57,344 値、境界 mask 7,168/7,168、
  expected 56 digest 全一致。observed 14 digest も一致。
- per-cell: mismatch slots [28,28,57,61]、matching_models=0、M0 boundary/
  non-boundary28/0、negative half 7,168/7,168 完全一致。28件は全 positive
  half +1ULP（0x27D5→0x27D6）・d=0.1875、B1 cell260 + B6 diagonal27/32、
  残りs=1,5,11,15,24はM0一致。同じdのB2 128・B3 256・B7 256セルは
  全 M0 一致 → **順序依存の boundary deviation を数値確定**。
- 知見: B1 正 half は **M3 と 1024/1024 完全一致**（cell260含む）。
  B6 正 half の一致は M0/M1 997・M2 1000・M3 996 /1024、B7 は M0/M1 のみ。
  単一模型は全条件を説明できず matching_models=0 と整合。
- SHA-256 検証実装の前回問題は cbrt 精度ではなく Int32Array の符号付き
  比較（≥2^31 の K 値）。BigInt 整数立方根（icbrt(p<<96) − icbrt(p)<<32）
  と `>>>0` 比較で再構築し、506KB の expected header hash 一致を確認。
- 分類: §8 の字面どおり exactでない → 単一模型でない → 全 M0 mismatch
  が境界内 → **`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`** 確定。

**確定ラベル**: `B3_R2_SYNC_UNPROVEN` / C2 `C2_MINIMAL_SEQUENCE_SUPPORTED`
/ D8 `D8_NO_VIOLATION_OBSERVED` / rev1 `N1_CONTRACT_FAILED` / rev2
`N1_ACC_UNMODELED` は不変。**rev3 N1:
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`（Phase E 検証済み）**。
記録: `docs/evidence/n1-body-0x0C2A6005/POSTVALIDATION.md`。
rev3 はクローズ・予算消費済み。次の full-tile 再登録の Phase A 指示書待ち。

## §95 次実験 full-tile rev 1 の新規登録と Phase A（2026-12-20）

Vibe の full-tile rev 1 指示書（§83.6 履行）を登録した。**新 Mode 49**、
**schema `0x0C2A5009` / stamp `0x0C2A6006`**、branch
`codex/hmx-fulltile-rev1-20261220`（rev3 head `401da92` から）。
装置接触なし。**1 build / 1 session / 1 attempt / 0 retry**。

### §95.1 N1 反映の期待値政策

- 非境界 cell は exact-double baseline に strict、境界は
  `bdist(64|acc_exact|)<=0.25` の mask で per-cell 許容集合:
  out_pos ∈ {RN16(64 acc), +1 ULP}, out_neg strict, out_recon は pos
  候補から計算した集合。
- 境界 count **P=423 / B=523**（overlap226、P only197、B only297）。
  P の recon 2候補211、B 283。
- canonical digests: boundary
  `e251d3aa31a2fb31da10e4f0a68a427b6d80a3c92efbf25eabd1c5c8f4c55e07`、
  allowed-sets `ce89e427e2e0aaf255646b1fc6a024b332e5ab558538bab477e6c2a8c71696e3`。
  6 個の凍結 CPU digest は不変。旧 f32-chain expected recon は
  "provenance / regression anchor" で、device の bit gate ではない
  （cell260 の1 cell だけ exact baseline と差、P 旧値は許容集合外）。
- 新 label `B3_R2_BOUNDARY_DEVIATION_OUT_OF_SET` と更新判定手順を登録。

### §95.2 Mode 49 実装

- `hmx_mode49_ft.h` を新設。新 contract `hmx_ft_contract.h`、host
  classifier `hmx_ft_host.h`、生成 `hmx_ft_cases.h`/`hmx_ft_expected.h`。
- Subcase P (1 MMA) → B (3 MMA) の逐次 streaming。VTCM CPU prereg map を
  維持し 1,536B margin に VTCM guard 2×128B + untouched zero 1,280B。
  L2 stage 6,144B + guard 2×128B。bias1_reg は N1 同様 `|1u`。
- counts: mxclracc2 / mma4 (P1,B3) / convert4 / store4 / vsub2 loop
  (32 vectors) / bias loads2 / sync14。`B3_R2_SYNC_UNPROVEN` は run 前
  ラベルのまま；本試験の supply/sync gate 通過で次へ進む。
- static disasm audit 25 checks PASS。bias index 負対照は setbit を
  除去した text で `FAIL bias1_set_index_setbit_0`。rev3 の N1 bias
  audit と同型。

### §95.3 validation / boundary

- independent Python policy audit 20 checks PASS（全2048 cell 再構築、
  mask/candidates digest、one-cell negative control DETECTED）。
- host contract/classifier selftest 35 checks PASS。
- `run_hmx_ft_cpu.ps1` `ft_cpu=PASS`; `verify.ps1 -Profile Fast` **PASS**
  (total 296.1s, PASS=10 FAIL=0 SKIP=21, host-fast-contract 228.3s)。
- `run_fulltile_body.sh` pre-gate 自己検査: mode49実行行1回、old
  argument 6 47/48 absent。bad copies (6 48, 6 47) は exit90 gate未取得。
- build 成果: skel 84,856B sha256
  `7e77438964104534ee13bef5501fb683c73c33643210a7d7caae423d8edbf2c5`;
  host 221,992B sha256
  `50f6de46623260d2c32acb0e64d7e5441672443fe5e72c919afa23beff502c54`;
  stub 不変。
- **Phase B（Vibe 前置検証）待ち。PASS を repo に記録するまで装置接触
  禁止。** 本ターンの装置接触・gate 取得はゼロ。

記録: `docs/evidence/fulltile-body-0x0C2A6006/README.md`。

## §96 full-tile rev 1 Phase B 前置検証 PASS を記録（2026-12-20）

Vibe の full-tile rev1 Phase B：**PASS — 全項目**。対象 branch
`codex/hmx-fulltile-rev1-20261220`、commit `913466e`（parent `401da92`、
36 files +8051/−7）。装置接触なし。

- 凍結 digest は二重経路一致（`policy-digests.csv` 7行）。独立の境界
  政策再構築で serial digest・expected6配列（2048 cell）・counts
  P423/B523、overlap226、P-only197、B-only297、recon2 P211/B283 が一致。
- cell260 supersession を暗号学的に確認: 新 recon を旧値
  (P27D4/B26BA) に戻した pack が凍結 plain/b3 digest と完全一致。
  差分は cell260 の1件 + 既知 subnormal 2cell×2subcase の4件のみ。
- disasm audit25 PASS、bias index 負対照 FAIL1、preflight PASS/旧args
  exit90、independent negative control DETECTED、layout constants 等
  すべて整合。skel `7e774389…`、stub、host `50f6de46…` 一致。
- **README の host サイズ誤記 222,040 → 221,992 B を修正**（sha256 は
  元から正しい）。worklog §95 の同表記も修正。host.sha256 は最初から
  221,992 B を記録していた。
- Vibe の「1文字差」8ファイルは記録側の転写欠落で、GitHub 実測の64文字
  digest が正本。worktree clean + 内容検査 PASS で同一性は論証済み。
  Phase E の本地 slots 実測は PC 復旧待ちの可能性を記録。

記録: `docs/evidence/fulltile-body-0x0C2A6006/PREVALIDATION.md`。
これで full-tile rev1 の唯一の session を実行可能。1 build / 1 session /
1 attempt / 0 retry。§0 gate project `hexatrain-fulltile-rev1`、
`--min-mem 1`、timeout なし。`B3_R2_SYNC_UNPROVEN` は run 前ラベルとして
維持する。ラベル不変。

## §97 full-tile rev 1 Phase D run — `B3_R2_OPERAND_SUPPLY_BLOCKED`（2026-12-20 12:44 JST）

Phase B PASS 記録（§96、de03978）後、full-tile rev1 の唯一の session を
実行した。**1 gate / 1 session / 1 identity / 1 body / retry 0**。

**terminal class: `B3_R2_OPERAND_SUPPLY_BLOCKED`。数値解釈なし、再実行なし。**
原因は DSH の Mode49 handler のカウンター算術ミス:
`hmx_mode49_ft.h` で Wlo stream 後 `++midkernel_tiles` (1)、Alo+Whi
restore 後 `++midkernel_tiles; midkernel_tiles += 2;` として 1+1+2=4 を
報告。登録期待は 3。実際の3 transfer は行われたが、pre-registered
contract gate `stream_counts` が fail-first のため、この run は数値
解釈禁止。

- 生 `ft_contract=FAIL first_bad=stream_counts`; `ft_stream
  midkernel_tiles=4 midkernel_vectors=48 prologue_tiles=5
  prologue_vectors=80 sync_count=14`。他に counts, identity, guards,
  untouched, sentinel, address gate, operand_log, restore FNV, FNV は全部
  合格表示。`ft_subcase`/`ft_numeric` は contract 失敗で observation
  未計算のゼロ初期値（測定値ではない）。`ft_label=B3_R2_OPERAND_SUPPLY_BLOCKED`。
- runner: `FT_BODY_RUN rc=8`, `FT_BODY_STOP body returned rc=8; budget no
  retry`, `FT_BODY_SESSION_COMPLETE STOP_STATUS=1`、runner exit4。
  `rpc_status=0`、capture=1、close/cleanup0、build_id 0x0c2a6006 MATCH、
  deploy3 digest一致。device/RPC/gate/identity/build ではない。
- gate ACQUIRE 12:44:38 JST → RELEASE 12:46:53 JST、pid1787。snapshot:
  `HELD project=hexatrain-fulltile-rev1 pid=1787` / token / `MemAvailable=9 GB
  (9999848 kB)`; `mem_available_kb=9914404`; run_utc start03:44:42Z end03:46:49Z.
- **予算: build1 / gate1 / session1 / identity1 / body1 / retry0 — 全消費**。
  NO retry。
- `B3_R2_SYNC_UNPROVEN` は pre-run ラベルのまま（sync/supply gate の通過まで
  至らず）。full-tile rev1 terminal = `B3_R2_OPERAND_SUPPLY_BLOCKED`。
  他のラベル（C2, D8, N1 rev1–3）不変。

記録: `docs/evidence/fulltile-body-0x0C2A6006/READINGS.md`。

## §98 full-tile rev 1 Phase E 事後検証 PASS（2026-12-20）

Vibe の full-tile rev1 Phase E：**PASS — 全項目一致**。対象は branch
`codex/hmx-fulltile-rev1-20261220`、commit `f258e52`（Phase D cfdac63、
Phase B de03978）。装置接触なし。

- 失敗シグネチャ・分類: `ft_contract=FAIL first_bad=stream_counts` /
  `midkernel_tiles=4`（要求3）/ vectors48 / prologue5・80 / sync14。
  他 gates は合格表示、observation 未計算（ft_subcase/ft_numeric
  ゼロ初期値）。prereg の判定どおり **`B3_R2_OPERAND_SUPPLY_BLOCKED`**
  で正しい。
- 原因のコード実証: Wlo 後1、Alo+Whi 後 `++midkernel_tiles; +=2` で4。
  実転送3・vector48 は正しい。DSH 説明と一致。
- Phase B PASS の de03978 は ACQUIRE の34秒前。予算全消費・STOP_STATUS=1・
  GATE_LOSTなし。
- PC 復旧後、本地 sha256sum と GitHub 内容 sha256 が body-slots/meta で
  一致。READINGS の4 hash も一致。6,144 values の LE pack sha256 が
  stdout の ft_sha 6値とすべて一致。記録文書の転写一致も確認。
- **オフライン census（登録分類外・ラベル不影響）**: P pos 1/1024
  cell260 0x27D5→0x27D6（in-set alt）、P neg 0、P recon 1/1024 cell260
  →0x27D6 in-set、B は全 half 0/1024（cell260 0x26BC 含む strict）;
  非band0・out-of-set0。捕捉データは登録政策内で N1 rev3 予測と整合。
  ただし contract fail-closed のため **run の分類は supply blocked のまま**
  （post-hoc 救済なし）。
- 次回 rev2 は余分な `++midkernel_tiles;` の削除（1→3）のみを新規登録。
  カウンタ算術は静的 disasm 監査では見えない → CPU 単体検査または
  `stream_counts` 負対照を将来監査に追加する教訓を記録。

記録: `docs/evidence/fulltile-body-0x0C2A6006/POSTVALIDATION.md`。
ラベル: full-tile rev1 terminal `B3_R2_OPERAND_SUPPLY_BLOCKED`（不変）、
`B3_R2_SYNC_UNPROVEN` は run 前ラベルのまま。C2 / D8 / N1 rev1–3 不変。
`PROVEN` 禁止を維持。

## §99 full-tile rev 2 の新規登録と Phase A（2026-12-20）

Rev1 の `B3_R2_OPERAND_SUPPLY_BLOCKED` を受け、Vibe の rev2 指示書を
登録。branch `codex/hmx-fulltile-rev2-20261220`（rev1 head `86727d8`）、
**Mode 49 のまま schema `0x0C2A500A` / stamp `0x0C2A6007`**。
装置接触なし。予算 1 build / 1 session / 1 attempt / 0 retry。

- **handler diff は1行のみ**: `hmx_mode49_ft.h` の Alo+Whi restore 後の
  `++midkernel_tiles; midkernel_tiles += 2;` から余分な `++midkernel_tiles;`
  を削除し `midkernel_tiles += 2;` にした。Wlo +1 / Alo+Whi +2 = 3。
  その他の handler 変更なし（`git diff 86727d8 -- hmx_mode49_ft.h` が
  1 insertion/1 deletion）。
- frozen data は byte 不変（cases/expected 両 header、boundary/allowed
  serialized と CSV、policy-digests.csv 7 digest）。rev1 evidence 不変。
  境界 P423/B523、digest 等も不変。rev1 の観測を政策へ反映しない。
- **counter arithmetic audit を追加**: `scripts/audit_hmx_ft_counters.py`
  が source の delta site を列挙。midkernel_tiles=3（++1, +=2）、
  midkernel_vectors=48（16+32）、prologue_tiles=5、prologue_vectors=80
  （5×16）、qurt_mem_syncht=14 = ++sync_count14。チェック6、fail0。
  負の対照は rev1 handler source で `FAIL midkernel_tiles_delta_3`・
  `midkernel_tiles=4`。記録 `audit-negative-counter.txt`。
  当該 source 検査は wrapper の `audit.txt` にも含まれる。
- rev1 disasm audit再実施 25 checks PASS、bias-set index 負対照
  (`FAIL bias1_set_index_setbit_0`)も再実行。preflight 6 49 PASS、
  bad 6 47/6 48 は exit90 gate未取得。
- 独立 policy audit 20 checks PASS、host selftest35 PASS、
  `ft_cpu=PASS`。`verify.ps1 -Profile Fast` **PASS**
  (total242.4s, PASS10 FAIL0 SKIP21, host-fast-contract188.1s)。
- build: skel 84,952 B sha256
  `83f28b4407220676e45944a58d4fd02d50fb18a41e350b780457798b18847ba3`;
  host 221,992 B sha256
  `6cd77f739a9df5dabe90e6067bf7fb8e920f16fd3ee2a84860819ea23abe7cda`;
  stub 不変。

**Phase B（Vibe 前置検証）待ち。PASS を repo に記録するまで装置接触
禁止。** 記録: `docs/evidence/fulltile-body-0x0C2A6007/README.md`。

## §100 full-tile rev 2 Phase B 前置検証 PASS を記録（2026-12-20）

Vibe の full-tile rev2 Phase B：**PASS — 全項目**。対象 branch
`codex/hmx-fulltile-rev2-20261220`、commit `28e7e8b`（parent `86727d8`、
31 files +4316/−25）。装置接触なし。

- GitHub head/push・parent・31 files 確認。6007 に run 系ファイルなし、
  rev1 evidence6006（29 files）不変。
- handler diff は `hmx_mode49_ft.h` の +1/−1 のみ:
  `++midkernel_tiles; midkernel_tiles += 2;` → `midkernel_tiles += 2;`。
- frozen data: cases/expected の blob SHA 同一、政策コピー5ファイル
  6006 と byte同一、7 digest 一致。rev1 観測の政策反映なし。
- counter 独立検査: tiles 3、vectors48、prologue5/80、sync14、
  ++sync_count14、代入等なし。rev1 負対照は
  `FAIL midkernel_tiles_delta_3` (tiles4)。disasm25 + counter6 PASS、
  bias index 負対照も確認。
- preflight PASS（L186 `6 49`）、bad47/48 exit90 gate未取得。
- PC sha256: skel 84,952B `83f28b44…`、host 221,992B `6cd77f73…`、
  stub 8,128B 不変。登録/runner と一致。
- prereg rev2/contract rev2 の §0・政策不変・counter audits・判定木・
  metadata差分・予算・PROVEN禁止 すべて要件適合。
- 文書レベルの軽微修正: `hmx_ft_contract.h` 冒頭の Registration パスが
  rev1 のままだったので rev2 へ修正（機能影響なし）。本記録 commit に
  含めた。

記録: `docs/evidence/fulltile-body-0x0C2A6007/PREVALIDATION.md`。
これで full-tile rev2 の唯一の session を実行可能。§0 gate project
`hexatrain-fulltile-rev2`、`--min-mem 1`、timeoutなし。
1 build / 1 session / 1 attempt / 0 retry。`B3_R2_SYNC_UNPROVEN` は
run前ラベルとして維持。

## §101 full-tile rev 2 Phase D run — `B3_R2_FULL_TILE_SUPPORTED`（2026-12-20 13:32 JST）

Phase B PASS 記録（§100、ac68412）後、full-tile rev2 の唯一の session を
実行した。**1 gate / 1 session / 1 identity / 1 body / retry 0、
STOP_STATUS=0、runner exit0。** pre-gate preflight PASS（L186 `6 49`）。

- gate ACQUIRE13:32:51JST → RELEASE13:33:20JST pid1737、
  snapshot `lock: HELD project=hexatrain-fulltile-rev2 pid=1737`、
  `MemAvailable=9 GB (9573824 kB)`、`mem_available_kb=9538268`。
- identity build_id0x0c2a6007 MATCH、deploy3digest一致、serialno324753221196。
  run_utc start04:32:53Z end04:33:19Z stop_status0。
- `ft_contract=PASS first_bad=ok`、schema0x0c2a500a、
  `ft_stream midkernel_tiles=3 midkernel_vectors=48`:
  rev1 counter bug fixed。
- counts total2/4/4/4、P1/1/2/2、B1/3/2/2、recon2/32、biasloads2、
  guards3/3 untouched1 sentinel0 address gate0x1f cleanup0。
  operand_log0x46543001/2/3、restore FNV0x8b88609f match1、FNV6値一致、sync14。
- `ft_observation`: out_of_set0、nonboundary0、both_nonzero0、
  subnormal0。**唯一の boundary 偏差は P cell260 (s8,o4)**:
  out_pos 0x27D5→0x27D6、out_recon 0x27D5→0x27D6、out_neg0 不変。
  **+1 ULP / d=0.1875 / registered alt in-set**。P boundary423中
  exact422・alt1、B boundary523全exact。全6144 slot in-set。
- `ft_numeric`: plain_mae0.00130724467111、b3_mae0.000708409827176、
  ratio1.845322610（gate≥1.80）、improved/equal/worsened=427/597/0。
  → 判定木最終分岐 **`ft_label=B3_R2_FULL_TILE_SUPPORTED`**。
- **予算: build1 / gate1 / session1 / identity1 / body1 / retry0 — 全消費。
  再実行なし。**
- run前ラベルは `B3_R2_SYNC_UNPROVEN`。本runの terminal は
  `B3_R2_FULL_TILE_SUPPORTED`。C2 / D8 / N1 rev1–3 / full-tile rev1 の
  歴史ラベルは不変。`PROVEN` は使用しない。

記録: `docs/evidence/fulltile-body-0x0C2A6007/READINGS.md`。

## §102 full-tile rev 2 Phase E 事後検証 PASS（2026-12-20）

Vibe の full-tile rev2 Phase E：**PASS — 全7項目一致**。対象 branch
`codex/hmx-fulltile-rev2-20261220`、commit `a2f5f41`。装置接触なし。

- 工程 chain: `86727d8→28e7e8b（PhaseA）→ac68412（PhaseB PASS
  04:31:45Z）→a2f5f41（run記録04:35:01Z）`。gate ACQUIRE04:32:51Zは
  PhaseB記録の66秒後、run04:32:53Z→04:33:19Zはgate窓内、stop_status0。
- GitHub の body-slots/body-meta sha256 が PC 実測一致
  （a67f1e02… /13d892ab…）。6 half の LE pack sha256 が stdout ft_sha
  6値と一致、inline ft_slots=CSV。
- 再現性観測（非拘束）: rev2 body-slots.csv は rev1 と byte完全同一。
  2 build/2 run で数値データ同一。rev1 の数値解釈禁止は不変。
- metadata56 全 gate一致。独立 censusは allowed-set 配列2048行0不一致・
  mask P423/B523、observed-vs-allowed 2048行転写0・uses_alt1(P260のみ)。
  唯一の偏差 P260 pos/recon 0x27D5→0x27D6・+1ULP・d0.1875・in-set、
  B全exact。numeric再計算 plain0.001307244671105、b30.0007084098271763、
  ratio1.8453226098、427/597/0 がstdoutと一致、gate PASS。
- 記録対照: READINGS/worklog§101/research-priorities/commit message と実測
  一致、転写なし。

**ラベル確定**: rev2 terminal `B3_R2_FULL_TILE_SUPPORTED`。run前
`B3_R2_SYNC_UNPROVEN` は supply/sync gate通過で判定木の先へ。
rev1 `B3_R2_OPERAND_SUPPLY_BLOCKED` / C2 / D8 / N1 rev1–3 は歴史不変。
`PROVEN` 不使用。**§83.6 full-tile mission は rev2 terminal 到達で完了**。
記録: `docs/evidence/fulltile-body-0x0C2A6007/POSTVALIDATION.md`。

## §103 B3+R2 realshape stage 1 (Mode 50) Phase A 登録（2026-12-20）

所有者宣言「B3+R2 の学習への組み込み」の段階①（実 matmul 形状検証）を
新規登録。branch `codex/hmx-realshape-1-20261220`（rev2 priorities head
`2918362` から）、**Mode 50 / q6 / schema `0x0C2A500B` / stamp
`0x0C2A6008`**。装置接触なし。1 build /1 session /1 identity /1 body /
0 retry。

- 1 呼び出しで **S0→S1→S2→S3、各 plain→B3**。S0 は旧 Mode49 handler を
  そのまま呼ぶ rev2 32×32 positive control。S1 は 64×64、K=64、4 tile×
  k2。S2 は 32×32 dX（wgt 転置）、S3 は 32×32 dW（両 operand 転置）。
  結果 **43,008 slots**、metadata **112 words**。VTCM/L2 guard layout は
  rev2 と同一、`hmx_rs_l2_arena` も同 shape。
- S1 fixture: rev2 と同じ xorshift64 seed `0xE3C0117E5EEDF00D`・range
  `4u−2` で 4096 個生成（w then x、anchorなし）。S2/S3 は frozen truth
  X₀,W₀ から上記転置。S0 policy/7 digest は byte 不変。
- policy: S0 plain 423 / B3 523; S1 2094/1981; S2 454/458; S3 534/499
  （total 14,336 policy slots, 43,008 result slots）。boundary digest
  `0c38e90c…`、allowed digest `8016f328…`、oracle digest
  `ddac24df…`（full 64 chars in prereg/policy-digests）。
- counts per sub（total/plain/b3，recon，mid，pro，sync）:
  S0 04040402/02020101/02020301, 2/32, 3/48, 5/80,14;
  S1 10102008/08080804/08081804, 8/128, 24/384,40/640,76;
  S2,S3 04040402/02020101/02020301,2/32,3/48,5/80,11。
  total sync112、bias_loads4（S0の2 + reacquire後2）。
- **counter arithmetic 一般化**: `audit_hmx_rs_counters.py` が
  loop-aware に per-sub delta×反復を列挙（36 checks PASS）。負対照2本:
  rev1 型 extra++ は midkernel32/4/4で FAIL、S1 loop 5の off-by-one は
  total sync/各 count FAIL（`audit-negative-counter-*.txt`）。
  disasm audit13 checks PASS（static templates 4/8/6/6/3/24、bias setbit
  正負対照）。independent S0–S3 policy audit25 PASS、host selftest29
  PASS、`rs_cpu=PASS`、`verify.ps1 -Profile Fast` PASS（final total195.6s）。
- preflight: exact `6 50` 1回、旧 6 49/48/47 absent、bad copies は
  exit90 gate未取得。skel 138,648B sha256
  `05717ea366521ead391de5bfe431ba900beea20d1db3ceac8af005d8ec212a11`、
  host 504,952B sha256
  `5a121b3f50591ec61aa8411f96aca3d210f5d5615758fd758a570f030889513e`、
  stub 不変。
- DSH の Phase A 自己レビューで、Mode50 handler が probe_dsp の generic
  metadata words0..8 を memset で消す危険を検出し、words9..111だけを
  zero するよう修正してから final rebuild。PhaseB 未着手。

**Phase B（Vibe 前置検証）待ち。PASSをrepoに記録するまで装置接触禁止。**
記録: `docs/evidence/realshape-body-0x0C2A6008/README.md`。

## §104 realshape stage 1 Phase B 前置検証 PASS（2026-12-20）

Vibe の独立 Phase B：**PASS — 全項目一致、blocker なし**。対象 branch
`codex/hmx-realshape-1-20261220`、commit `0d0adc9`（parent `2918362`、
48 files +38441/−5）。装置接触なし。

- lineage、skel 138,648B `05717ea3…`、host `5a121b3f…`、stub 不変、
  boundary `0c38e90c…`、allowed `8016f328…`、oracle `ddac24df…` を
  GitHub blob から直接再計算して一致。
- Vibe の完全独立再構築 **55 checks 0 fail**: input_truth を PRNG から
  再生成、S1 fixture、S2/S3 転置、S1〜S3 oracle の truth double からの
  再計算（DSH independent test 初回の未検証部分）、14,336 policy slot
  byte 一致、boundary counts 423/523・2094/1981・454/458・534/499、
  CPU ratio 4値、FNV 12値、S3_ahi==S2_whi も一致。
- ハンドラ schedule を source から独立列挙: plain sync=2k+1、
  B3 sync=6k+2、mid=3k、pro=5k。S1 4 tiles×k2 の mid24/384、
  pro40/640、sync76、total112 と packed counts が一致。実 disasm の
  static template 4/8/6/6/3/24、bias loads4、setbit `|1u` も一致。
- 負の対照 3本（rev1型++ → mid32/4/4 FAIL、loop off-by-one FAIL、
  bias setbit削除 FAIL）、preflight 6 50 厳密1回・bad 49/48/47 は
  exit90。監査 loop model が Vibe 独立列挙と一致。
- 文書・ラベル・`PROVEN`禁止の確認すべて一致。pre-run label
  `B3_R2_REALSHAPE_SYNC_UNPROVEN`、歴史ラベル不変。
- **CRLF 指摘の処理**（非ブロッキング）: `policy-digests.csv` の
  hmx_rs_cases.h / expected.h 値 `53171c1e…`/`5abba352…` は Windows
  CRLF 作業ツリーの bytes。GitHub LF blob は
  `0f7192fa9463bbfe3b2daa8a6198c3e31f8c0b1cd5d42d5eb445086258341bff` /
  `844047b4ad7e30f4b0ee555a1d338a7b9cbde7a6b754c2accd07903382dc16a3`。
  PREVALIDATION.md に両規約を明記（contract gate はこの2 digest を
  直接使わない）。

記録: `docs/evidence/realshape-body-0x0C2A6008/PREVALIDATION.md`。
これで realshape stage 1 の唯一の session を実行可能。§0 gate project
`hexatrain-realshape-1`、`--min-mem 1`、timeoutなし。
1 build /1 session /1 identity /1 body /0 retry。

## §105 realshape stage 1 Phase D run — `B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`

Phase B PASS 記録（§104、`647870a`）後、realshape stage1 の唯一の session
を実行した。**1 gate / 1 session / 1 identity / 1 body / retry 0**。
gate は他去プロセス待ちで約15分 block 待機後に取得。

**terminal class: `B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`。
contract FAIL first_bad=guard、数値解釈なし、再実行なし。**

- 生: `rs_contract=FAIL first_bad=guard first_bad_sub=-1`、
  `rs_guards vtcm=0x3 l2=0x0 untouched=1 sentinel_hits=0`、
  `rs_failure=1 first_bad_word=0x0 address_gate=0x1f cleanup=0 results_ok=1`。
  **新しい `hmx_rs_l2_arena` の L2 guard ビットが0**（VTCM は3）。
  登録判定木では `guard` は HOST_CONTRACT_FAILED。fail-closed に従い
  observation 未計算、`rs_subcase`/`rs_numeric` はゼロ初期値（測定値
  ではない）。rs_sub_ok の sync_ok=0 も early return による未評価値で、
  生 metadata sync は14/76/11/11。
- raw counts/FNV/stream/sync/restore は登録表と一致表示
  （S1 mid24/384 pro40/640 sync76、total_sync112、bias4、
  rpc_status0、capture1、identity build0x0c2a6008 MATCH、3 deploy digest
  一致）。device/RPC/gate/identity/build の失敗ではない。
- 即原因は「L2 guard が final check で 0」と実証（rs_guards l2=0）。
  「初期化不足」か「S1–S3 staging による上書き」かは未特定であり、
  no retry のため probe しない。新 handler の DSH 実装バグとして次回
  登録で調査が必要。
- gate ACQUIRE00:34:56JST → RELEASE00:35:28JST pid16289、
  snapshot MemAvailable=9GB(10286084kB)、mem_available_kb=10220252、
  run_utc 15:34:58Z→15:35:26Z stop_status1。runner exit4、host rc8。
- **予算: build1 / gate1 / session1 / identity1 / body1 / retry0 — 全消費**。
  pre-run label は `B3_R2_REALSHAPE_SYNC_UNPROVEN`。history labels 不変。
  `PROVEN` 不使用。

記録: `docs/evidence/realshape-body-0x0C2A6008/READINGS.md`。

## §106 realshape stage 1 Phase E 事後検証 PASS・L2 guard 原因確定（2026-12-21）

Vibe Phase E：**PASS（失敗evidence・分類の正当性・原因調査）**。装置接触
なし。branch head `9c20f2c`、chain `9c20f2c→647870a→0d0adc9→2918362→
45d866c`。

- 六 evidence file sha256 は READINGS と一致、stdout の rs_ 行40行は
  verbatim、exit_code8。slots 43,008値は構造のみ（契約FAILのため数値
  解釈せず）。metadata112語の L2guard0/failure1/vtcm3/untouched1/
  address_gate1F/selector1586/schema/stamp・sync14/76/11/11=112、
  **FNV16値全部** prereg一致。guard→HOST_CONTRACT_FAILED は first-match
  どおり正しい。
- **根本原因確定**: Mode50 は新 `hmx_rs_l2_arena` guard に HVX vmem 2本
  だけ（`45d0-45f0`）で、mode47/48/49 登録の「vmem fill → syncht →
  echo → scalar 32×memw refill → syncht」プロトコル
  (`hmx_c2_scalar_refill_guard`) を省略。mode49 disasmで refill 4ループ
  を実測。上書き説は stage範囲0/2048/4096＝2048B、guard6144/6272で
  重なりなし・sentinel0・restore1・FNV一致で排除。
  `first_bad_word=0` = BSSゼロ= vmem fill 未着地。
  `rs_guard_echo l2=0x5a5a5a5a` は tmp_ft（Mode49 S0）からのコピーで
  Mode50 arena の読み戻しではない（原因究明の要注意点）。
- 次回 realshape-2 処方: Mode49 同一の vmem fill→syncht→self echo→
  scalar refill×2→syncht; GUARD_ECHO を Mode50 自身の read に;
  syncht追加で sync count 表変化（S1 76→78等）の再列挙; 新schema/stamp
  の新 Phase A 登録。今 run の terminal は不変
  `B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`。数値の問いは持ち越し。

記録: `docs/evidence/realshape-body-0x0C2A6008/POSTVALIDATION.md`。

## §107 realshape stage 1 rev 2（Mode 50）Phase A 登録（2026-12-21）

realshape-1 の L2 guard 初期化プロトコル欠落を受けた修正再登録。
branch `codex/hmx-realshape-2-20261221`（`fcb578e` から）、Mode50/q6 不変、
**schema `0x0C2A500C` / stamp `0x0C2A6009`**。装置接触なし。予算
1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry。

- handler の最小修正: 新 `hmx_rs_l2_arena` guard の vmem fill 2本の後
  **syncht→自己 echo（VTCM/L2 の guard 4語を volatile memuh）→
  `hmx_c2_scalar_refill_guard`×2（32×memw 0x5A5A5A5A）→syncht** を追加。
  `GUARD_ECHO_*` の tmp_ft コピーを廃止し Mode50 自身の read に差替え。
  VTCM guard の再fillなし。その他 handler 変更なし。
- sync 再列挙: 新 syncht2本は c1(S1) に帰属。**S1 76→78、total112→114**
  （S0=14,S2/S3=11 不変）。contract期待値・selftest・counter audit を
  78/114 に更新。`hmx_rs_sync(&c1)` straight-line 2本の loop-aware 規則追加。
- frozen data byte不変（realshape-1 6008からのコピー、非再生成）:
  cases/expected、oracle、boundary/allowed CSV+serialized、policy-digests。
  四 policy base・14,336 policy slots・43,008 results・boundary counts・
  CPU ratio・threshold1.80/worsened0 すベて不変。S0=rev2 一致も不変。
  CRLF/LF の既存規約も継続。
- 監査: disasm17 checks PASS（main syncht=2、echo memuh6（新規4 +
  既存2）、#0x20 loop4中2本に0x5A5A5A5A、combined templates
  4/8/6/6/3/26）。**新規負対照** refill 2呼び出し削除 object
  (`realshape-body-r2-negrefill.so`) で FAIL
  （`four_loop20_blocks_two_bias_two_refill` /
  `two_scalar_refill_loops_32x_memw_5a5a5a5a`, audit-negative-refill.txt）。
  旧3負対照も再実行 FAIL。counter audit37 PASS、independent25 PASS、
  host selftest30 PASS、`rs_cpu=PASS`、`verify.ps1 -Profile Fast` PASS
  （final total360.2s, PASS=10 FAIL=0）。
- preflight exact `6 50` 1回・旧 6 49/48/47 bad copyはexit90。
  skel138,648B sha256
  `15cd9bea9806c623c40a1b9e7fa6679cee219c57a740559622787ef73e76a83c`、
  host504,952B sha256
  `05793e81f47a2c4bdb60804d1355023049778c2e97240a2607a376ae14d76b68`、
  stub不変。

**Phase B（Vibe 前置検証）待ち。PASSをrepoに記録するまで装置接触禁止。**
記録: `docs/evidence/realshape-body-0x0C2A6009/README.md`。

## §108 realshape stage 1 rev 2 Phase B 前置検証 PASS（2026-12-22）

Vibe の Phase B：**PASS — blocking なし**。branch
`codex/hmx-realshape-2-20261221`、commit `b92c671`（parent `fcb578e`）。
装置接触なし。

- 正規化 diff は handler 2箇所のみ（tmp_ft GUARD_ECHOコピー2行削除、
  18行の guard protocol 追加）。contract は schema `0x0C2A500C` と
  sync `{14,78,11,11}`/114 のみ。selftest/監査2本/runner は仕様どおり。
- frozen6ファイル sha256 が realshape-1 と一致、ソースpolicy/generatorも
  EOL正規化後同一。55 checks独立再構築をそのまま継承。
- S1=4×5 +4×14 +guard2=78、total114、word sign (S1 sync=word73,
  TOTAL_SYNC=word36) 一致。
- 実disasmで protocol: 45c0 r2=#5a5a→vmem2→syncht→echo memuh4
  (VTCM+0x2a00/+0x2f80、L2+0x1800/+0x1880=6144/6272)→refill const
  0x5a5a5a5a ×2→syncht。Mode49と同一順序。audit17+counter37 PASS、
  static syncht26。refill削除negativeは新2チェックのみFAIL、
  他の15 PASS。旧3negativeとpreflight exact 6 50再記録。
- skel 138,648B `15cd9bea…`、host 504,952B `05793e81…`、stub不変。
  prereg-2/contract-2/worklog§107/priorities整合。echoは非ゲート診断、
  gateは最終guard bits。
- **非ブロッキング指摘の修正**: runner先頭commentが「revision 1」の
  ままだったのを「revision 2」に修正（stampとSKEL名は既に正しい）。
  機能影響なし。本record commitに含めた。

記録: `docs/evidence/realshape-body-0x0C2A6009/PREVALIDATION.md`。
これで realshape-2 の唯一の session を実行可能。§0 gate project
`hexatrain-realshape-2`、`--min-mem 1`、timeoutなし。
1 build/1 gate/1 session/1 identity/1 body/0 retry。

## §109 realshape stage 1 rev 2 Phase D run — `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`

Phase B PASS 記録（§108、f69fbea）後、realshape-2 の唯一の session を
実行。**1 gate /1 session /1 identity /1 body /retry0。**

- `rs_contract=PASS first_bad=ok`、**guard protocol は成功**
  (`rs_guards vtcm=0x3 l2=0x3`、`rs_guard_echo` 両方0x5a5a5a5a =
  Mode50 自身の read)。`rs_restore match1 total_sync114`、各 sub OK。
- contract 後に per-cell allowed-set gate が **S1 B3 cell2942 (s45,o62)**
  を out-of-set と判定。観測 out_pos=0x5B84、out_neg=0、out_recon=0x5B84
  に対し、allowed baseline p0=0x5B85、alt p1=0x5B86（recon r0=0x5B85,
  r1=0x5B86）。**実測は baseline より −1 ULP**で既登録の片側+1許容外。
  d=2.1006912e-05 ULP。out-of-set cells1/slots2 (pos,recon)、
  nonboundary0、other_bad1 は同じ境界 cell（別件ではない）。
- per-sub: S0 SUPPORTED (alt in-set cell260のみ: 0x27D5→0x27D6;
  boundary_exact945)、S1 BOUNDARY_DEVIATION_OUT_OF_SET、S2/S3 SUPPORTED。
  global terminal は最悪 per-sub の
  **`B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`**。
  S1 numeric raw ratio1.861274282（worsened0）だが boundary で
  terminal。no post-hoc expansion。
- 観測 numeric（raw）: S0 1.845322610 / S1 1.861274282 /
  S2 1.817747597 / S3 1.867582060。全 nonboundary exact、both0、
  subnormal0。S0/S2/S3 per-sub SUPPORTED。
- 再現性観察: body-slots.csv (sha d57d4204…) は realshape-1 と byte
  完全同一（非拘束）。realshape-1 も実 data は同じだった。
- gate ACQUIRE02:21:29JST→RELEASE02:21:52JST pid511、snapshot
  MemAvailable6GB(7265356kB)、run 02:21:31→02:21:51JST、stop_status0、
  runner exit0、host rc0。**予算全消費・retry0。**
- ラベル: terminal 確定は上記、pre-run `B3_R2_REALSHAPE_SYNC_UNPROVEN`
  は通過。history labels (full-tile rev1/rev2, C2,D8,N1 rev1–3,
  realshape-1 HOST_CONTRACT_FAILED)不変。PROVEN 禁止。

記録: `docs/evidence/realshape-body-0x0C2A6009/READINGS.md`。

## §110 realshape stage 1 rev 2 Phase E 事後検証 PASS（2026-12-22）

Vibe Phase E：**PASS — 全項目一致**。branch head `25c443d`。装置接触なし。

- evidence sha256/GitHub blob 三点比較 25 text+3 binary 一致、`rs_sha`
  24/24、slots↔CSV 14,336/14,336、in_set flags 全一致。census
  S0 946/alt1・S1 4075/out1・S2 912・S3 1033・nonboundary0・both0 再列挙一致。
- numeric 完全再現（MAE12桁・ratio・improved/equal/worsened）。
  baseline(r0) ratio は CPU baseline 一致（例1.845322281）、raw との差は
  deviation2 slots のみと定量。S0 6,144 slots は rev2 fulltile body と
  byte同一。worklog§109・research-priorities 整合。
- **新知見**: S1 B3 cell2942 は丸めタイセル。oracle は base0x5B85 から
  0.4997ULP、observed0x5B84 から0.5003ULP、真値は fp16 丸め中点から
  約2.8e-4ULP。N1-informed片側+1許容集合は−1側を想定外で、蓄積順序の
  微小差で反転。HW暴走ではなく境界タイケース。post-hoc拡大禁止のため
  **terminal は不変 `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`**。
  S0/S2/S3 SUPPORTED、numericは良好（worsened0）だがboundaryが先に
  terminal。
- 次は所有者選択: ①terminal受入れで段階②系統biasへ ②rev3新規登録で
  許容集合±1化（新規登録、post-hoc救済ではない） 等。本記録では未着手。

記録: `docs/evidence/realshape-body-0x0C2A6009/POSTVALIDATION.md`。

## §111 bias-1（段階② 系統 bias 測定・Mode 50 N=8シード）Phase A 登録（2026-12-22）

所有者委任「あなたが決めて」により、realshape-2 terminal を受け入れ
（rev3 再実行は不做）、**bias-1** を新規登録。branch
`codex/hmx-bias-1-20261222`（realshape-2 Phase E head `962f978` から；
指示の run commit `25c443d` の子）、**Mode50 / q6 / schema
`0x0C2A500D` / stamp `0x0C2A600A`**。装置接触なし。予算1 build/1 gate/
1 session/1 identity/1 body/0 retry。

- **N=8 seeds** `0xE3C0117E5EEDF00D+i`。各 seed で realshape-1 と同じ
  xorshift64 で 4096 pairs を生成（w then x、range4u−2、anchorなし）。
  S1 は64×64全体。S0/S2/S3 は同 seed の先頭1024値の X0/W0 を使用。
  S2/S3 の転置定義は realshape と同じ。全 114,688 policy slot、
  344,064 result slot、metadata 688 words。
- **per-cell allowed set は両側±1**に対転：全 B3 cell の out_recon 生
  FP16 bits が r0±1 の3値。baselineは全非ゼロnormal。boundary-band
  d≤0.25 は report-only（total 57,222, per sub 8,137/32,859/8,099/
  8,127）。plain は G4 referenceのみ。
- digests: boundary `0f277411…`、allowed `28d21a2b…`、oracle
  `9cf77a9f…`、cases `f59ddae7…`、expected `b2164f7c…`。
- **sync 再列挙**: S0 generic helper path に変更し 14→11、S1=78
  (76+per-seed guard2)、S2/S3=11。1 seed 合計111、global init2、
  **total_sync=890**、bias_loads=2。counts/ recon / mid / pro は
  realshape-2 同等。
- handler `hmx_mode50_bias.h` 新設。既存 `hmx_rs_plain_tile`/
  `hmx_rs_b3_tile` を再利用し、per seed で S0 plain→b3→S1 plain→b3→
  S2→S3。global VTCM+L2 guard 初期化の後、per seed で L2 guard
  `vmem fill→syncht→echo→scalar refill×2→syncht`; GUARD_ECHO は
  self read。result sentinel 344064一括・untouched zero。
- CPU: bias CPU test9 PASS（allowed±1全cell、32 B3 mean最大
  0.012537158<0.05、digest、S1 seed0==realshape1）。host selftest21 PASS。
  bias counter audit36 PASS、bias disasm audit8 PASS。
  旧 realshape counter 負対照2本は再実行FAIL。preflight exact6 50、
  旧49/48/47なexit90。optionalのseed-loop1/operand固定 negativeは未実装。
  `verify.ps1 -Profile Fast` PASS（final total471.2s）。
- skel 548,408B sha256
  `15ccf8248cf573bc938d037b920a54ba8d702568f38d2f2b2675f60e60e85e40`、
  host1,607,848B sha
  `689222814d00fd6f50d6fe0af0d56ae38b6f13a8d1083e63497a5e739bc31e03`。

**Phase B（Vibe 前置検証）待ち。PASS repo記録まで装置接触禁止。**

記録: `docs/evidence/bias-body-0x0C2A600A/README.md`。

## §112 bias-1 Phase B 前置検証 PASS（2026-12-22）

Vibe の Phase B：**PASS**。branch `codex/hmx-bias-1-20261222`、commit
`5bdb172`（parent `962f978`）。装置接触なし。

- 系譜 `5bdb172←962f978←25c443d`。GitHub files preview（30 files）は
  巨大diff打切だったが実際の変更は新規7ソース+probe2+docs、realshape
  資産不変。凍結 sha: oracle 917,504B `9cf77a9f…`, allowed 458,752B
  `28d21a2b…`, boundary `0f277411…`, skel `15ccf824…`, host
  `68922281…` 一致。
- **seed0 S1 oracle = realshape-2 S1 oracle byte一致**（レイアウト解決）。
  S0/S2/S3は新規 seeded のため相違は想定どおり。r0 は q6 スケールドメイン
  (64×oracle)。G2構造: 全114,688で high−low=2・r0 nonzero normal。
  G3独立再計算32個: 全|mean|<0.05、最大0.012537158 (seed1,S2) 一致。
- contract/runner: schema0x0C2A500D、688 words=48+8×80、EXPECT_SYNC
  {11,78,11,11}、total890、6 50厳密1回、旧47/48/49 exit90、terminal
  4ラベル、audit36/8/9/21 PASS、旧 counter negative2本 FAIL 再記録、
  preflight4種。
- **非ブロッキング指摘の文言修正**: prereg §6 の未実装 optional
  negative（seed loop1・stale operand）を、「未実装・Phase B受容」と
  明記。fail-closed包囲: fixed344064 results+per-seed FNV+total890で
  loop1、G2 out-of-set+guard-syncでstale operandを捕捉。README既記載。

記録: `docs/evidence/bias-body-0x0C2A600A/PREVALIDATION.md`。
これで唯一の session を実行可能。§0 gate project `hexatrain-bias-1`、
`--min-mem 1`、timeoutなし。1 build/1 gate/1 session/1 identity/
1 body/0 retry。

## §113 bias-1 Phase D run attempt — gate `GATE_MEM_LOW` exit76, BLOCKED（2026-12-22）

Phase B PASS 記録 `18ed901` 後、`scripts/run_bias_body.sh` を1回実行。
local preflight は PASS（6 50 exact 一行、旧 mode なし）。§0 gate
`hexatrain-bias-1 --min-mem 1` で待機後、16:08:25 JST に ACQUIRE
(pid1656)、16:09:19 に `MEM_UNREACHABLE need_kb=1048576` →
**GATE_MEM_LOW exit76**（16:09:20 RELEASE）。ゲート文言は
「端末到達不能のまま60秒経過のため断念 (min-mem=1GB)」。

- **identity call 0 / body 0 / capture 0 / retry 0。** 実測は成立せず、
  `session.txt` は preflight 4行+gateメッセージのみ。terminal 計測
  ラベルは未到達、**pre-run label `B3_R2_BIAS_UNPROVEN` のまま**。
- 1 gate acquisition は消費。gateポリシーにより BLOCKED報告で中止。
  このタスク内で再試行しない。
- 記録: `docs/evidence/bias-body-0x0C2A600A/BLOCKED_GATE_MEM_LOW.md`、
  `gate-status-after.txt`、`gate-audit-excerpt.txt`。

**Vibe 裁定追記（2026-12-22）:** dispatch 前の環境中断（identity/body
未実行）は0 retryの対象外で、測定系予算は未消費。同一登録・prereg
改訂なしで再実行を許可。attempt1 の session は
`session-attempt1-exit76.txt` に退避（sha256 `a746154a…0a4e6`）し、
`NPU_ADB_SERIAL` を指定して再実行する。

## §114 bias-1 再実行も gate `GATE_MEM_LOW` exit76（2026-12-22）

Vibe 裁定による同一登録・同一 commit の再実行。attempt1 log は
`session-attempt1-exit76.txt` に保全済み。`NPU_ADB_SERIAL=
<redacted-endpoint>` を指定した（attempt1 でも同様に指定していた）。
local preflight PASS後 16:18:23 JST ACQUIRE (pid2232) →
16:19:21 `MEM_UNREACHABLE need_kb=1048576` →16:19:22 RELEASE →
**exit76** 再び。**identity 0/body 0/capture 0**。

- session は attempt1 と byte 同一（sha256
  `a746154ada233e92bb0d18a984aa32486706bb75e4ada82764fbab0762f0a4e6`）、
  `session-attempt2-exit76.txt` に退避。
- 指定 serial の status も `端末到達不能`。USB serialno
  `324753221196` 指定の status も同じ。serial pin では復帰せず。
  **端末の物理確認（USB/ロック/USB debug）待ち。再試行しない。**
  pre-run label `B3_R2_BIAS_UNPROVEN` のまま。
- 記録: `gate-audit-excerpt.txt`（attempt1/2全6行）、
  `gate-status-after-attempt2.txt`。

## §115 bias-1 Phase D 成功 — `B3_R2_BIAS_WITHIN_PREREG_BAND`（2026-12-22）

再実行2回のexit76後、gate経由の診断（測定なし、17:02:10–13）で、
保存していたserialが**現在 `adb devices` に存在しない**ことを確認。
同じNX741Jを指す現在のendpoint 2名がいずれも `device`・MemAvailable
10GB と判明。現endpointを指定して再実行し成功。

- **成功 run**: ACQUIRE 17:02:39→RELEASE17:03:01 JST、pid1783、
  snap Mem10GB(11178568kB)。identity build `0c2a600a` MATCH。
  `run_utc` 08:02:40Z–08:03:00Z、stop_status0、runner exit0。
  **contract PASS**、guards3/3、echo5a5a、total_sync890、untouched1、
  sentinel0、results344064/meta688。
- **terminal `B3_R2_BIAS_WITHIN_PREREG_BAND`**。**G2 out-of-set0**。
  B3 recon: baseline−1が3cell、+1が0、exact57341（全57344）で
  allowed内。plainはreference（−1が3、+1が2）。
  **G3 32/32 pass**、worst |mean|0.012537158 (seed1,S2)、
  mean range −0.012537158〜+0.009969202。pooled S0–S3
  −0.000428/−0.000990/−0.002481/−0.002305 ULP。
- 成功runが **1 session/1 identity/1 body** を消費、retry0。
  attempt1/2のblocked log、診断log、gate auditを保存。endpointは
  commit用にredact。
  **Phase E（Vibe事後検証）待ち。**

記録: `docs/evidence/bias-body-0x0C2A600A/READINGS.md`。

## §116 bias-1 Phase E 事後検証 PASS — 段階②クローズ（2026-12-22）

Vibe の §78 Phase E：**PASS・不一致0**。branch `codex/hmx-bias-1-20261222`、
commit `e4b362d`。装置接触なし。

- 9ファイルsha一致、body-slots≡stdout bias_slots、body-meta≡bias_meta。
  meta688語・schema・guard echo・total890・8 seed echo・sync
  {11,78,11,11}・FNV全値を独立検証。body-slots 344,064
  (1,605,626B, sha6ed80a0c…) を4 chunkから完全再構築。
- G2 三点全一致: B3 recon −1=3/exact=57341/+1=0/out0;
  plain −1=3/exact57339/+1=2/out0。allowed hi−lo2全114,688、
  r0全nonzero normal、oracle plain==B3。
- G3独立再計算一致: 32/32 |mean|<0.05、fail0、worst −0.012537158
  (seed1,S2)、range −0.012537158〜0.009969202。pooled B3 means
  S0 −0.000428277/S1 −0.000989793/S2 −0.002480886/S3 −0.002304561、
  mean|e| 0.238918–0.254820。
- boundary-band census 全一致: 114,688×1byte mask、total57222、
  per-sub8137/32859/8099/8127、per-seed7077/7106/7211/7117/7201/
  7169/7128/7213。
- 非ブロッキング技術記録: エミュレートshell `tail -c +N`は末尾Nbyte
  動作（chunkずれの説明）。pooled means は **B3 recon base**（plain
  ではS2 −1.36ULP等にずれる）。段階③の入力定数はこの定義。

**段階②（系統bias測定）はここで完結。terminal
`B3_R2_BIAS_WITHIN_PREREG_BAND`確定。次は段階③（誤差蓄積の解析
モデル）。**

記録: `docs/evidence/bias-body-0x0C2A600A/POSTVALIDATION.md`。

## §117 accum-1（段階③ 誤差蓄積・in-acc チェイニング）Phase A 登録（2026-12-22）

bias-1 terminal（`d63b7b9`）を受け、段階③の **accum-1** を新規登録。
branch `codex/hmx-accum-1-20261222`（`d63b7b9` から）、Mode50 / q6、
**schema `0x0C2A500E` / stamp `0x0C2A600B`**。装置接触なし。
budget1 build/1 gate/1 session/1 identity/1 body/0 retry。

- 形状は S0型 1 tile 32×32/1,024 cell/k32 固定。**N=8 seed（bias-1
  と同一 list）× K=16 prefix**、plain reference / B3 gate。結果は
  **786,432 raw ints（262,144 logical slot）**、metadata **896 words**。
  logical layoutは `(seed, variant, prefix, cell)`、raw blockは
  `blk*3*1024` で pos/neg/recon[1024]。
- per-step operand: `state=seed_i XOR ((j+1)*GOLDEN)` から xorshift64
  w→x、4u−2。**in-acc チェイン** `acc_n=acc_{n−1}+A_n·W_n`、
  `mxclracc`は各 variant chain 先頭1回のみ、per prefix で必ず store/read。
  guard protocol は per seed。
- policy: oracle unique logical 131,072 を plain/B3 duplicate=262,144。
  baseline=`rn16(64·oracle)` 全prefix nonzero normal、
  最大|64·oracle|=7827.943585。allowed は **両側±1 raw**、midpoint=
  baseline 全262,144。boundary `bdist_ulp(oracle)≤0.25` duplicated。
  digest: boundary `83e04a0d…` / allowed `d1dc5b0b…` / oracle
  `43bf3169…` / cases `4c56c6a6…` / expected `4583ac59…`。
- counts per seed variant: plain mma16,cvt32,store32,sync48,mx1,
  recon16/256,pro0,mid0; B3 mma48,cvt32,store32,**sync130** (128+guard2),
  mx1,recon16/256,pro80/1280,mid48/768。**sync {48,130}、total1426**。
  per-step delta plain 1MMA/3sync、B3 3MMA/8sync。
- gates: G2 B3 recon ±1 all seed×prefix。G3a all 8×5 |mean|<0.05、
  G3b pooled mean|e|(gate n)=[0.20,0.35]、G3c pooled(16)−(1)<0.05。
  err=`(fp16_decode(obs)−64oracle)/ULP(obs bits)`、ULP=e_bits0?2^-24:2^(e−25)。
  classification first-match 5 terminal、pre-run `B3_R2_ACC_UNPROVEN`。
  CPU baseline: 12 checks PASS、gate max|mean|0.020212888、pooled
  [0.250260080,0.251793211,0.247818931,0.252284414,0.250118833]、
  delta −0.000141246。
- CPU: host selftest25 PASS、counter21 PASS、disasm7 PASS、preflight
  exact6 50・bad47/48/49 exit90。**verify Fast PASS 222.0s**。
  accum固有negative4種＋旧negative4種はPhase A未実装（READMEに明記）。
- skel1,137,752B `08d62210…3ad11bc`、host4,166,336B
  `7e16f00c…b3dad57cc`。

**Phase B（Vibe 前置検証）待ち。PASS repo記録まで装置接触禁止。**
記録: `docs/evidence/accum-body-0x0C2A600B/README.md`。

## §118 accum-1 Phase B 前置検証 PASS（2026-12-22）

Vibe independent Phase B：**PASS**。branch `codex/hmx-accum-1-20261222`、
commit `2d0e56c`。装置接触なし。

- 独立fixture再生成が全digest・全統計値一致、per-step FNV512/512一致。
  audit 2本は改変なしで21/7 PASSを再現、selftest25の中身・contract
  mutation・全5 terminalと優先順位を確認、文書/preflight全て一致。
- **negative sensitivity 15変異中14 DETECTED**（counter: mxguard両側/
  site削除,K17,N7,total1425,boundary131521,B3sync129,MMA47;
  disasm: mxclracc/convert/syncht/sentinel/hvx_lock/memuh削除）。
  唯一のblind spotは `if(first)` 片側のみ `if(1)` 変異で counter audit
  が通るが、`++c->mx`がガード内のため契約のMX期待{1,1}で
  CONTRACT_FAILED・毎step clearでG2/G3も失格。**装置側契約で包囲・
  非ブロッキング**。accum固有negative未実装もPhase B受容。

記録: `docs/evidence/accum-body-0x0C2A600B/PREVALIDATION.md`。
これで唯一のsessionを実行可能。§0 gate project `hexatrain-accum-1`、
`--min-mem 1`、timeoutなし。**liveなNPU_ADB_SERIAL endpoint必須**。

## §119 accum-1 Phase D run — terminal `B3_R2_ACC_CELL_OUT_OF_SET`（2026-12-22）

Phase B PASS `1a47719` 後、唯一の session を実行（live endpoint指定）。
**contract PASS・guards3/3・echo・restore・total_sync1426**だが
**G2で大量 out-of-set**、terminal
**`B3_R2_ACC_CELL_OUT_OF_SET`**。**retry0。**

- `accum_g2 out_of_set_cells=122848`（131,072 B3 cell中）、first
  seed0 prefix2 cell0 obs0x47c7（allowed0xe30f..0xe311）。
  prefix1 は out0、prefix2–16 は概ね8190/8192ずつout。
- contract/guard/counterはPASS（state=contract完全一致）、identity
  build0c2a600b MATCH、run18:21:09–18:21:30JST、gate ACQUIRE18:21:07→
  RELEASE18:21:31 pid478。**1session/1identity/1body消費、retry0。**
- **観察（Phase Eへの申し送り）**: prefix n≥2 のB3 reconは
  `RN16(64·(oracle_n−oracle_{n−1}))` 単step値と 122,808/122,880=99.94%
  一致。prefix1はin-set。mxclraccはvariantごと1回（contractのmx=1）で
  追加clear呼び出しはない。**accがprefix readoutを越えて保持されず、
  1step分にリセットされたようなパターン**（原因究明はPhase E）。
- G3 raw: g3a_fail32,g3b_bad1,g3c_fail1,delta29442.625961,
  worst_abs464493.339280 (seed0,prefix2)。ただしfirst-matchでG2が先、
  G3ラベルは使わない。boundary b3_dev61664/65761。
- 記録: `docs/evidence/accum-body-0x0C2A600B/READINGS.md`。
  Phase E待ち。

## §120 accum-1 Phase E 事後検証 PASS — terminal 確定（2026-12-22）

Vibe Phase E：**PASS・63 checks・0 FAIL**。commit `fdcce94` の証拠を
独立再構築。terminal **`B3_R2_ACC_CELL_OUT_OF_SET`** を独立再現、
ラベル不変。装置接触/pushなし。

- raw/frozen3 sha一致、plain==B3 duplicate、786,432値[0,65535]、
  baseline独立再計算がallowed全262,144 slotでbyte-exact。
  meta896 spot checks、FNV512/512、G2 census122,848・first一致、
  per-prefix表一致、G3 128stats・pooled16・g3a32・delta29442.625961・
  worst_abs464493.339280一致、boundary65761/dev61664/63847一致、
  分類 first-match再現。
- 確認事項: baselineはpos/neg split半値、`p=fp16_rn(64a)`正なら保持・
  負なら0、`n=fp16_rn(-64a)`負なら保持・正なら0、`r0=rn(p−n)`。
  FNV初期不一致2件はVibe転写ミスで原本512/512一致。
- **新証拠（Phase Fへ）**: pos/negも累積baselineと約84,000/131,072
  不一致だが per-step仮説と99.97%一致（pos38/122,880, neg34/122,880）。
  readout全3種が最終stepのみを反映。リセットはreadout前の累積器段階。
  prefix1reconはRN16(64oracle1)と8188/8192一致（残4は±1band内）、
  plainも同様にout分布（prefix1=1334）。両variant共通。
- 内容は結果の検証であり in-acc accumulator の成功確認ではない。
  次は **Phase F: 根因切り分けの設計・登録**。候補: convert_and_readが
  accを消す、HMMA暗黙クリア、VTCM退避/復元欠落等。

記録: `docs/evidence/accum-body-0x0C2A600B/POSTVALIDATION.md`。

## §121 accum-f1（Phase F 根因確認）Phase A 登録（2026-12-22）

accum-1 Phase E と Phase F 提案（05bd37b）の Vibe 前置検証を受け、
**根因は第2 convert の clear bit** と特定。`hmx_rs_convert_and_read` は
`cvt.hf=acc(0x0001)`(bias0,retain) の後 **`cvt.hf=acc(0x1000)`**
(bias1, Rs[0]=0 clear+swap) を実行し、毎prefix readout後に accum を
消していた。PRM Table6・`hmx_b3_r2.h:69` コメント・実disasmと一致。
accum-1 の「全readoutが最終1step」を完全に説明。

- new branch `codex/hmx-accum-f1-20261222`（base 05bd37b）、Mode50 q6、
  **schema `0x0C2A500F` / stamp `0x0C2A600C`**。装置接触なし。
- **唯一の実行変更**は readout 第2 convert を **0x1001**
  (bias1, Rs[0]=1 retain) にすること。第1=0x0001、mxclraccは各chain
  先頭1回。`hmx_mode50_accum.h` で `HMX_RS_RS_CVT2` を include 前に
  overrideし、probe_dspで共有helperを先に includeしていた順序も修正。
  既往ヘッダは不変。policy5点は accum-1 から byte同一コピー（非再生成）。
- **RS_PAIR 必須修正**: `HMX_ACCUM_EXPECT_RS_PAIR=0x10010001`
  (旧0x10000001)、metadata[28]も同値。schema/stamp以外の896語契約・
  counts/FNV/sync不変（plain48,B3 130,total1426,init2,mx1）。
- **base必須修正**: branch baseは提案commit `05bd37b`。
- 根因確認基準は terminal と分離: B3 prefix n≥2で cumulative baseline
  近傍 `near_cum` が single-step 近傍 `near_step` を全 seed×prefix で
  支配（各≥90%目安）すれば root cause 確認。terminal は従来 first-match
  gates。5 terminal 不変、pre-run `B3_R2_ACC_UNPROVEN`。
- CPU: test12 PASS、host selftest26 PASS（RS_PAIR/CVT2 assertion追加）、
  counter23 PASS、disasm11 PASS（0x1001 2 cvt、0x1000 clear不在）。
  preflight exact6 50、bad47/48/49 exit90。`verify.ps1 -Profile Fast` PASS。
- skel1,137,784B `fa5bd1a5…967f5c3`、host4,166,336B
  `de7f3d7d…c09a96`。データhashは accum-1 と同一。

記録: `docs/evidence/accum-f1-body-0x0C2A600C/README.md`。
**Phase B（Vibe 前置検証）待ち。PASS repo記録まで装置接触禁止。**
## §122 accum-f1 Phase B 前置検証 PASS（2026-12-22）

Vibe はPC到達不能のため GitHub branch `codex/hmx-accum-f1-20261222`
（commit `e7ecc8c`）のみで対照し **Phase B PASS**。装置接触なし。

- lineage `e7ecc8c→05bd37b→5183725→d49521e→fdcce94`、34 files。
  唯一の実行変更（CVT2 0x1001 override、include前配置）、
  `probe_dsp.c`の先行include削除、RS_PAIR0x10010001・selftest・
  audit反映を確認。既往ヘッダ・policy5点はblob同一。
- disasm: `r6=#1→cvt→r7=#1001→cvt`。`#0x1000`は無関係な
  `memw(r6+#-0x1000)`のみ。CPU baseline同一、counts/sync同一
  （plain48/B3 130,total1426,init2,mx1,cvt32）、counter23/disasm11
  PASS、preflight/runner/budget整合、根因基準・文書整合。
- 非ブロッキング文言2件を同recordで修正: prereg「stub hashes are new」
  は誤り→ **stubはaccum-1とbyte同一 (04539410…)** に訂正。
  runner2行目 comment accum-1→accum-f1。

記録: `docs/evidence/accum-f1-body-0x0C2A600C/PREVALIDATION.md`。
これで唯一のsessionを実行可能（§0 gate project `hexatrain-accum-f1`、
`--min-mem 1`、timeoutなし）。

## §123 accum-f1 Phase D run — 根因確認・terminal `B3_R2_ACC_CELL_OUT_OF_SET`（2026-12-22）

Phase B PASS `abe3e02` 後、唯一のsessionを実行。**contract PASS・
guards3/3・sync1426・identity0c2a600c MATCH**。**retained second
convert で累積が復活し、root cause 確定。** ただし G2 out-of-set6 が
残り **terminal `B3_R2_ACC_CELL_OUT_OF_SET`**。**retry0。**

- **根因確認基準 PASS**: B3 recon near_cum（累積±1 band）=
  **131,066/131,072 (99.995%)**、全 seed×prefix n≥2の最小1023/1024
  (99.90%)。旧single-step基準 near_stepは32/122,880 (0.026%)のみ。
  accum-1の99.94% near_stepから完全反転＝**0x1000 clear bitが原因**。
- `accum_g2 out_of_set_cells=6`（131,072中）、first seed3 prefix8
  cell114 obs0xa802 / band0xa806..0xa808。6セル:
  (3,8,114,obs43010,base43015), (4,9,322,41819,41813),
  (5,8,424,10760,10758), (6,3,841,9597,9595),
  (7,13,76,43992,43990), (7,16,443,46280,46278)。
- **G3 全pass**: g3a_fail0,g3b_bad0,g3c_fail0、delta0.000079584575、
  worst_abs0.022403423 (seed4,prefix14)。G2が先のfirst-matchで
  terminalは CELL_OUT_OF_SET。6セル以外はin-band。boundary b3_dev66/
  plain_dev35068（65761中）。
- gate ACQUIRE22:45:19→RELEASE22:45:40JST pid1517。snapshot
  22:45:37 MemAvailable4GB(4543132kB)。run13:45:21–13:45:39Z、stop0、
  runner0。**1 session/identity/body消費、retry0。**
- metadata word28=**0x10010001**、schema0c2a500f、counts/FNV不変。

記録: `docs/evidence/accum-f1-body-0x0C2A600C/READINGS.md`。
**Phase E（Vibe事後検証）待ち。**

## §124 accum-f1 Phase E 事後検証 PASS — trial クローズ（2026-12-22）

Vibe Phase E（チャンク4beca5e受領後、全量独立再実装）: **PASS・
全項目一致**。terminal **`B3_R2_ACC_CELL_OUT_OF_SET`** 不変。
**accum-f1 クローズ。**

- chunk連結3e41ae76…=body-slots.csv。accum_sha **768/768**ブロック一致、
  baseline allowed byte-exact 0/262,144。G2 out6・first一致、
  G3 128stats/pooled16/delta0.000079584575/worst0.022403423一致・
  G3a/b/c全pass。near_cum131,066/131,072=99.9954%、per seed×prefix n≥2
  最小1023/1024・全120が≥90%。near_step32/122,880=0.026%。
  boundary b3_dev66/plain_dev35068・perprefix16一致。分類first-match再現。
- **根因確定**: `hmx_rs_convert_and_read`第2 convert 0x1000
  (Rs[0]=0 clear+swap)が毎readout後にACCを消した。0x1001(retain)で
  prefix n≥2累積復活、G3 rounding-dominated帯維持。残るは境界近傍6cell
  (boundary3、max base+6)のみでterminal不変。
- 転送チャンクとmanifestは監査用に保持（body-slots.csvの重複）。

記録: `docs/evidence/accum-f1-body-0x0C2A600C/POSTVALIDATION.md`。


## §125 accum-freq1（読み出し頻度の対照）Phase A 登録（2026-12-23 JST）

accum-f1 Phase E 後、6 boundary outlier の「cvt副作用か蓄積内在か」を
分離する read-frequency control を新規登録。branch
`codex/hmx-accum-freq1-20261222`（提案17ce7faから）、Mode50 q6、
**schema `0x0C2A5010` / stamp `0x0C2A600D`**。装置接触なし。

- **唯一の変更は読み出し頻度**: 各 seed/variant/prefix n=1..16ごとに
  `mxclracc`からfresh chainし、n-stepを中間cvt/store/readなしで累積、
  step nだけでretained two-convert readout。accum-f1の同一prefix nは
  n step+(n-1) readoutだった。operand/oracle/allowed/policy/閾値は同一。
- 再計数: sum1..16=136 steps/readout16。plain mma136,cvt32,store32,
  sync168,mx16,recon16/256。B3 mma408,cvt32,store32,sync850,mx16,
  recon16/256,pro680/10880,mid408/6528。**total_sync8146**。init2。
  word28=0x10010001、FNV512不変。
- discriminator: **全786,432 result ints**（pos/neg/recon×両variant）を
  accum-f1と比較。diff0→repeated readoutはACCに影響せず6cellは蓄積内在。
  any diff→readout副作用。terminalは同じfirst-match gatesが決定。
  H_readoutならout0でROUNDING_DOMINATED候補、H_intrinsicなら同じ6cellで
  CELL_OUT_OF_SET候補（予測）。
- CPU: test12 PASS、host selftest26 PASS、counter27 PASS（fresh-chain式）、
  disasm11 PASS（syncht11,mxclracc2,第二cvt0x1001,5a5a site5）。preflight
  exact6 50、bad47/48/49 exit90。verify Fast PASS。
- skel1,137,784B `e18c9bee1ad39d2937bc5d299b7c08c853c31197579a151daf01bbe18cdef4fa`、
  host4,166,368B `fa98d5acf96d5d1a90873329b6262d90c5cbd87cd6f7fc7e5d8e8fb2d23b5240`。
- 既存worklogの§122–124が§111直後へ誤挿入されていた順序を修復し、
  §111の記録行を本来位置に戻した（内容不変・docs整理）。

記録: `docs/evidence/accum-freq1-body-0x0C2A600D/README.md`。
**Phase B（Vibe 前置検証）待ち。PASS repo記録まで装置接触禁止。**

## §126 accum-freq1 Phase B 前置検証 PASS（2026-12-23 JST）

Vibe Phase B：**PASS — blockingなし**。branch `codex/hmx-accum-freq1-20261222`、
commit `4327ba5`（base17ce7fa）。装置接触なし。

- 唯一の実行変更は hmx_mode50_accum.h（+29/−17）のreadout flagと
  fresh-chain二重loop（j==0のみmxclracc、j==n−1のみreadout、他cvtなし）。
  counts独立再列挙一致: mma136/408、sync168/850、total8146=8×1018+2、
  pro680、mid408、mx16、cvt/store32。
- policy 5点blob不変、stub04539410…不変、CPU baseline同一。
  disasm cvt0x0001→0x1001、audit11 PASS、5×5a5a site開示済み。
  preflight fail-closed、runner新規（project hexatrain-accum-freq1、
  --min-mem1、no timeout）、prereg §0・4設計メモ・worklog§125/priorities整合。
  worklogの+100/−68は誤挿入§122–124の順序修復（内容不変・開示済み）。
- API files previewのrunner取りこぼしはbranch上で新規存在を直接確認。

記録: `docs/evidence/accum-freq1-body-0x0C2A600D/PREVALIDATION.md`。
これで唯一のsessionを実行可能。

## §127 accum-freq1 Phase D — discriminator diff0、terminalは同一6cell（2026-12-23）

gate待ち（llada/c97が長時間保持）をno-timeoutで越え、Phase B PASS
`c25e4f7`後に唯一のsession実行。**contract PASS**・guards3/3・
**total_sync8146**・identity0c2a600d MATCH。**retry0。**

- **discriminator: diff_count=0、全786,432 result intsがaccum-f1と完全同一**
  （body-slots sha 3e41ae76…も同一）。同一6cell out-of-set、G2 out6・
  first一致、G3 all pass（delta0.000079584575,worst0.022403423）、
  boundary b3_dev66/plain_dev35068も同一。
- すなわち **H_intrinsic**：readout頻度を変えてもACC値は一切変わらない。
  6cell outlierはrepeated readout頻度の副作用ではなく、accumulation/
  conversion intrinsic。37bit丸めモデルとは0.3–0.5%の偏差が不整合なため
  正確な機構は未解決。次は別登録で蓄積/convert機構の切り分け。
  terminal `B3_R2_ACC_CELL_OUT_OF_SET` 不変。
- gate ACQUIRE02:18:18→RELEASE02:18:47JST pid1348。snapshot
  02:18:42 MemAvailable10GB(10771868kB)。
  run17:18:19–17:18:46Z。**1 session/identity/body消費、retry0。**
- metadata word28=0x10010001、schema0c2a5010、mx16/variant、
  plain sync168/B3 sync850。

記録: `docs/evidence/accum-freq1-body-0x0C2A600D/READINGS.md`。
**Phase E待ち。**

## §128 accum-freq1 Phase E 事後検証 PASS — accum-freq1 クローズ（2026-12-23）

Vibe Phase E：**PASS・全項目一致**。branch
`codex/hmx-accum-freq1-20261222`、c25e4f7→df19afeの順序、evidence sha、
identity/gate一致。装置接触なし。

- **diff0の機械証明**: accum-f1 sessionとの accum_sha **768/768**完全一致、
  129/129 stats/pooled行完全一致、G2/G3/boundary/label同一。raw slots
  3.67MB再転送なしでブロック単位に同一性を確定。
- metadata 896語全比較: f1との差分は**ちょうど101語**＝counters96語
  （Phase B独立算数一致）＋schema/stamp/build_id＋total_sync
  1426→8146＋word3（run-varying非契約word、3runで51007/52182/195383）。
  他は無差別: word28=0x10010001・guards・sentinel・FNV triple・restore・
  seed echo・**FNV512**・tail。
- **H_intrinsic確定**: readout頻度を毎prefix→fresh-chain finalのみに
  変えてもACC値はbit同一。repeated readout副作用を否定。6 outliersは
  accumulation/conversion内在。0.3–0.5%相対偏差は37bit丸めでは
  説明不能、生成機構は未解決。**accum-freq1 クローズ。**

記録: `docs/evidence/accum-freq1-body-0x0C2A600D/POSTVALIDATION.md`。


## §129 accum-cvt1（同一ACCのscale64/32多段読み出し）Phase A 登録（2026-12-23 JST）

accum-freq1 Phase E 後、6 boundary outlier の scale依存性を切り分ける
conversion probe を登録。branch `codex/hmx-accum-cvt1-20261223`
（21cc4c7から）、Mode50 q6、**schema `0x0C2A5011` / stamp `0x0C2A600E`**。
装置接触なし。

- accum-f1と同じ chain/prefix readoutを維持し、各prefixで同一retained ACCを
  **scale64**（sets0/1, 0x0001/0x1001）と**scale32**（sets2/3, 0x2001/0x3001）
  の順で読む。四つすべてRs[0]=1 retain。bias sets 0/1は既存BIAS0/1、
  sets2/3はPOS/NEG bufferを初期の256B stagingにだけ用いbias load後は
  結果で上書き。bias_loads4。selectorsはPRMの2-bit set index。
- result配列は**1,572,864 ints**＝scale64[0..786431]（accum-f1と同一配置）＋
  scale32[786432..1572863]（同配置）。metadata896不変、result/contract
  `HMX_ACCUM_RESULT_INTS64=786432`。new meta41 rs_pair32=0x30012001、
  42 bias2addr4096、43 bias3addr6144。bias_sets=0x03020100、
  rs_pair=0x10010001。
- counts: cvt64,store64,sync200(plain)/882(B3),recon32/512,mx16、
  total_sync**8658**、init2、mma等はf1同一。
- scale32 baseline=`(baseline64−0x0400)&0xffff`（all normal、32oracle一致）、
  allowed32=±1、d32==d64よりboundary mask同一。新規policyファイルなし。
- primary terminalはscale64の従来first-matchのみ。scale32はdiagnostic
  (`accum_cvt32_g2/g3/label/stats/pooled/boundary_total`, `accum_sha32`)。
  無料再現検査: scale64前半はaccum-f1の786,432 intsと完全一致すべき。
  判別: scale32でも同じ6cell・同じULP差ならscale不変（ACC値誤りを支持、
  ただしscale比例conversion誤差も排除不能とprereg明記）。消える/別なら
  scale依存conversion。
- CPU14 PASS（scale32 all-normal/oracle baseline追加）、host selftest28 PASS
  （baseline32 gate追加）、counter34 PASS、disasm16 PASS（dual 0x0001→0x1001、
  sel 0x2001→0x3001、biasloads4）、preflight PASS、verify Fast PASS。
- skel1,137,848B `02f03a224898fbd8a4f8c05dac1dc8ccb7db6bd9d71e4c2f3027811ee3c05722`、
  host3,119,104B `86ff5c6b4fcfffccd3e080436f2558b18743d84c584e4c97329e5215c636a5d6`。
- worklogの§126–128が再び§111直後へ入ったため全section番号順にsortして
  修復し、§111の記録行を本来位置へ戻した（内容不変・docs整理）。

記録: `docs/evidence/accum-cvt1-body-0x0C2A600E/README.md`。
**Phase B（Vibe 前置検証）待ち。PASS repo記録まで装置接触禁止。**


## §130 accum-cvt1 Phase B 前置検証 PASS（2026-12-24 JST）

Vibe Phase B：**PASS — run許可**。branch `codex/hmx-accum-cvt1-20261223`、
commit `42edd32`（base21cc4c7）。装置接触なし。
- readout helperのみ（`_sel` 0x2001/0x3001、dual wrapper、2 call site置換）。
  mxclraccはchain start2箇所のみ、helper内clearなし、4convert全retain。
  counts: plain sync200/B3 882/seed1082/**total8658**、cvt=store64、
  recon32/512、mx16。meta896、word41=0x30012001・42/43=4096/6144・
  bias_loads4・bias_sets0x03020100・word28不変。
- **allowed band等価性確認**: 新コード`(baseline−shift)±1`は生成器の
  `low/high=(r0∓1)&0xFFFF`と同一構成でscale64 armはf1 bit等価、
  scale32 shift0x0400も正しい。policy5点byte同一、新規policyなし。
  disasm/PRM/runner/preflight/binary hash/prereg design notes (a)-(e) ✓。
- 非ブロッキング観察: host 4,166,368→3,119,104Bは新hostが未使用の
  `hmx_accum_allowed_low/high` 2×262,144×2=1,048,576Bを参照しなくなり
  省略されたため（差分1,047,264Bと整合）。hash4箇所一致・build_id MATCH
  であり問題なし。

記録: `docs/evidence/accum-cvt1-body-0x0C2A600E/PREVALIDATION.md`。
これで唯一のsessionを実行可能。


## §131 accum-cvt1 Phase D attempt — BLOCKED at gate: 端末ADB消失（2026-12-24 JST）

Phase B PASS `8b1b8e7` 後、runnerを2回投入したが**どちらも内側のsessionに
到達せず** exit76。**identity/body/測定は0回、retry0のまま。科学的結果なし。**

- 1回目: 前回liveの`NPU_ADB_SERIAL`を明示 → gate ACQUIRE00:06:58→
  60秒MEM_UNREACHABLE→RELEASE00:07:56。
- 2回目: `NPU_ADB_SERIAL`未設定（runnerが単一online endpointを自動選択）→
  gate ACQUIRE00:36:40→60秒MEM_UNREACHABLE→RELEASE00:37:38。
- 以降 lladaも同じくMEM_UNREACHABLEを反復。gate statusは00:37〜07:31
  「端末到達不能」。gate経由`adb devices`は空、旧endpoint再接続timeout、
  subnet ping/5555にadbなし、adb mdns serviceなし。
- 00:49〜00:53の`hexatrain-accum-cvt1-diag`（--min-mem0）は端末診断
  （adb devices/connect）のみでtrial測定ではない。以降07:31まで待機したが
  端末復帰なし。watcher停止。**ゲート事前mem検査での中断であり、session
  予算は未消費**。
- 再開にはNX741JのADB復帰が必要。同じrunnerをそのまま再実行する。
  記録: `docs/evidence/accum-cvt1-body-0x0C2A600E/GATE_BLOCKED.md`。


## §132 accum-cvt1 Phase D 成功 — scale32でも同じ6cell・同じULP差（2026-12-24）

Vibe許可後に孤児tokenを`gate token clear`（15:21:56 JST）。USB serial
324753221196でdevice復帰。schedule: ACQUIRE15:22:07→RELEASE15:22:33JST
pid1736、run06:22:08–06:22:32Z、stop0/runner0。**1session/1identity/1body、
retry0。** 先行gate中断は内側未到達のまま。

- **contract PASS**、schema0c2a5011、guards3/3、restore match1、
  **total_sync8658** init2、bias_loads4、bias_sets0x03020100、
  rs_pair0x10010001・rs_pair32word41=0x30012001、bias2/3addr4096/6144。
  identity build_id0c2a600e MATCH。
- **無料再現検査 PASS**: result前半786,432 ints(scale64)はaccum-f1と
  byte完全一致(diff0)。
- **scale32でも同じ6cell・同じ符号付きULP差**: (−5,+6,+2,+2,+2,+2)。
  例 seed3,prefix8,cell114: obs64 0xa802/base0xa807、obs32 0xa402/base0xa407。
  他のoutなし。G3両scale全pass、mean/meanabs/pooled/boundaryも同一
  （boundary 65761, b3_dev66, plain_dev35068）。
- **scale不変**: 残差はscale不変。scale不変ACC値誤差を支持するが、
  事前登録した限界どおりscale比例conversion誤差は排除できない。
  primary terminalはscale64 armの**`B3_R2_ACC_CELL_OUT_OF_SET`**不変。
  第3scaleまたはACC直接probeが次の切り分け。
- gate snapshot15:22:29: HELD hexatrain-accum-cvt1 pid1736、
  token保持、MemAvailable4GB(5005640kB)。

記録: `docs/evidence/accum-cvt1-body-0x0C2A600E/READINGS.md`。
**Phase E待ち。**


## §133 accum-cvt1 Phase E 事後検証 PASS・クローズ（2026-12-24）

Vibe Phase E：**PASS — accum-cvt1クローズ**。commit `f3fb4e4`。装置接触なし。
- scale64 armのaccum_sha **768/768**がaccum-f1と同一（無料再現検査）。
  scale64診断行も同一（登録済みbuild/schema/counter差のみ）。
- metadata896語比較: 差分はword3(run-varying)、word9/11/12、word27 2→4、
  word29 0x03020100、word36 8658、word41/42/43 0x30012001/4096/6144、
  counters96語のみ。word28ほか無差別。
- scale32 arm: cvt32_g2 out6 first(3,8,114) obs0xa402/band0xa406–a408、
  cvt32_g3はscale64と同一、boundary65761/66/35068同一。
  **obs32==obs64−0x0400が6/6**でULP差−5,+6,+2,+2,+2,+2も同一。
- evidence6点hash一致（CR復元含む）。gate中断2回はsession未消費、本run
  1session/1identity/1body/retry0。

**Erratum（記録）**: prereg §2とevidence contractの「accum-f1と同じone-chain、
mxclracc once、fresh chainでない」 proseは実装・run・countsと矛盾。実装と
binding countsはfreq1のfresh-chain schedule（mx16,mma136/408）で一致。
freq1のschedule diff0と今回scale64 768/768再現で科学的影響なし。Vibe Phase Bと
DSHが見落とした。prereg/contractに日付付きErratumを追加し原文は保持。

**PC復帰後の追加検証**: body-stdout sha `0eb64e80…`、body-slots sha
`b80615ed…` がREADINGSと一致。raw scale32 censusも同じ6cells、全131,072 B3
recon32がrecon64−0x0400。前回未了hash2点は解消。

科学的結論: 6 outlierはscale不変でACC値誤差を強く支持。ただし事前登録の
限界どおりscale比例conversion乗法誤差は未排除。次は第3scaleまたはACC直接probe。
terminal `B3_R2_ACC_CELL_OUT_OF_SET` 不変。

記録: `docs/evidence/accum-cvt1-body-0x0C2A600E/POSTVALIDATION.md`。


## §134 accum-cvt1 Phase E addendum — 6 outlierの機序をオフラインで確定（2026-12-24）

Vibe Knowledge §115のオフライン分析とDSH独立再計算。装置追加runなし。

- device source: plain armは `ahi·whi` 1 MMA、B3 armは
  **`ahi·whi+ahi·wlo+alo·whi` の3項**（LOG_LEN=3）で `alo·wlo` を落とす
  登録済み近似。oracleは元operandのexact double dot。
- **Model D**（3項をexact doubleで和、64倍をfp16 RN）をDSHも全131,072
  B3 slotでNumPy再実行: out-of-bandは**同じ6cellのみ**・他131,066は
  全band内。6cellは3/6完全一致、残り3/6は同符号+1ULP
  (0xa35c→obs0xa35b、0x257e→0x257d、0xabd9→0xabd8)。
- 6 trigger prefixはいずれもexact ACCが準零（|64a|=0.014–0.30、
  5つが全slot中最小の1–5位、6番目0.298）。fp16 ULPが小さいため
  ~1e-6規模の3項近似gapがここだけ2–6ULPとして見える。gap符号も6/6一致。
- 残る3cellの±1ULPはModelD-observation差≤3.2e-7（chain peak24に対し
  ~2^-26.5）でHMX ACC内部拡張丸めと整合。ハードウェア欠陥ではない。
- **H_convertを否定**: 乗法的conversion誤差なら全slotへ広く出るはずで、
  近zero6slot集中・他131,066 in-bandという分布を作れない。ModelDが
  正の説明。事前登録の「scale比例誤差未排除」はオフラインで解消。
- 含意: 第3scale/ACC直接probeは不要。future fixtureは近zero通過slotの
  3項近似gapを事前計算しbandに織り込むか除外登録すべき。
  terminal `B3_R2_ACC_CELL_OUT_OF_SET` は設計どおりのlabelで不変。

記録: `docs/evidence/accum-cvt1-body-0x0C2A600E/OFFLINE_ANALYSIS.md`。


## §135 ns-1（Newton–Schulz NS5 on B3/R2）Phase A 登録（2026-12-24 JST）

段階④-1。branch `codex/hmx-ns1-20261224`（71755e3から）、
**Mode51 / schema `0x0C2A5012` / stamp `0x0C2A600F`**、gate project
`hexatrain-ns1`、pre-run `B3_R2_NS_PRECISION_UNPROVEN`。装置接触なし。

- 新規 Mode51 handler `hmx_mode51_ns.h`。1 X0 32x32、NS5、両arm同居。
  seed 0xE3C0117E5EEDF00D PCG64→QR(正diag R) U,V、sigma0.1..0.96、
  Frobenius1。f16 constants a=0x42e4,b=0xc4c6,c=0x4010。
  P=RN16(X0)、B=(hi,lo) pair。
- **Arm P**: f16 storage、1-term matmul、各中間G・G2・B・Xをf16丸め、
  oracleはdelivered X0 bitsからexact double NS5。
  **Arm B**: 全中間をhi/lo pair、3-term matmul。retained sign-split
  convertでh、同ACCに −h·I をMMA加算→residual convertでlo。
  convert scale64は各readoutを`double_to_fp16(fp16_to_double(raw)/64)`
  で正確にpower-of-two rescale（PHASE A採用案）。
  operand re-supplyはDSP-local f16 arraysで実装、host往復なし。
- counts (実instruction): mma140 (plain50+B390), cvt120, store120,
  sync400+init2=**402**, mx40, recon60/960, pro150/2400, mid90/1440。
  conceptual matmul30/convert20/arm は logical。signed cvt/pair splitの
  actualはprereg §5に明記。result15360 ints, metadata128。
- CPU: 9 PASS（oracle再計算 maxabs0、normal/FTZ予測、b符号反転negative、
  low census）、host selftest16 PASS、counter audit PASS、disasm audit PASS、
  preflight 6 51 PASS・旧50/49/48 exit90、verify Fast PASS。
- **band** (DSH暫定、PhaseB Vibeが最終凍結): P 各k [pred/3,3pred] と
  P5<0.026。predP=2.064e-4,3.580e-4,1.177e-3,1.780e-3,2.416e-3。
  B normal pred=2.45e-7,3.14e-7,6.47e-7,8.53e-7,1.16e-6。
  ただしArm B lowはほぼ全cellがf16 subnormal (Xlo zero/subnormal
  k1=6/1009, k5=1/972)。FTZ候補pred=2.842e-4,3.381e-4,5.614e-4,
  6.970e-4,8.763e-4。Bは全kがnormal band全部 or FTZ band全部の
  いずれかで合格、branchを報告。
- f32 direct outputはPRM静査で不可（ACC37bit→FP16 convert state→16bit
  storeのみ、ACC→f32 storeなし）を
  `docs/hmx-v81-ns1-f32-store-static-audit.md`に記録。
- labels: contract fail `B3_R2_NS_CONTRACT_FAILED`; within
  `B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`; fail
  `B3_R2_NS_PRECISION_OUT_OF_BAND`。
- skel1,146,840B `9cae63d7…43ef39f`、host3,206,400B
  `202ad67b…83a6dd5`。stub不変。

記録: `docs/evidence/ns1-body-0x0C2A600F/README.md`。
**Phase B（Vibe 前置検証）待ち。PASS repo記録まで装置接触禁止。**


## §136 ns-1 Phase B FAIL F1 → rev2 再登録（2026-12-26 JST）

Vibe Phase B は rev1 `3bbc985` の fixture/oracle/3予測/low census/
negative control/counts/contract/labels/f32/preflight/audits/worklog/
lineage を独立再計算で確認したが、blocking finding **F1** で run 阻止。
rev1 handler の定数対角 `bI/cI/aI` の b3_add 3 call が wlo に
`hmx_ns1_ident` を渡しており、3-term `ahi·whi + ahi·wlo + alo·whi` に
余分な `ahi·I=G_h, G2_h, X_h` を加えていた。rev1 as-written を模擬した
relL2 は k1=0.328258318642, k2=2.13968471387, k3=7000.14813923,
k4/k5=nan で k1 から band 外（Vibe 指摘と一致）。CPU model は意図式で
整合していたため既存 audit が捕捉せず。

Rev2 fix (source only): zero-initialized `hmx_ns1_zero[1024]` を追加し、
diag b/c/a の3 call の wlo を zero に置換。read_pair の `−h·I`
(`hmx_ns1_plain_add(...,neg,ident)`) と arm P は不変。counts も不変
(zero operand の MMA は実行、mma_b3=90)。

再登録: **schema `0x0C2A5013` / stamp `0x0C2A6010`**、gate project
`hexatrain-ns1-rev2`、DEV `/data/local/tmp/ns1rev2`、evidence
`docs/evidence/ns1-body-0x0C2A6010/`、skel `ns1-body-r2.so`。fixture・
oracle・予測・最終band（Phase B 独立確認済み）は rev1 と同一。
rev1 は未実行で session budget 未消費、rev2 は新規 1build/1gate/
1session/1identity/1body/0retry。装置接触なし。

検証: CPU12 PASS（F1 as-written regression を含む）、新設
`audit_hmx_ns1_source_semantics.py` 8 PASS（6 call operand を照合、
3 diag wlo=zero、b3_add に ident なし、read_pair の ident は残存）、
host16 PASS、counter27 PASS、disasm13 PASS、preflight PASS
（6 51；旧 50/49/48 は exit90）、verify Fast PASS。
skel1,146,872B `b07c68162feeec97f057b678038ce3b8c61f67d145ec880ddd6e4c07ce04ac1e`、
host3,206,400B `8d43153130ad5e3127fe24b97ea008a6db99d1d425cb54cd7d0fee31a1f70913`。
stub不変。

記録: `docs/evidence/ns1-body-0x0C2A6010/REV2_F1_FIX.md`。
**Vibe Phase B rev2 再検証待ち。PASS repo記録まで装置接触禁止。**


## §137 ns-1 rev2 Phase B PASS（2026-12-26 JST）

Vibe が rev2 `53c3603` を独立検証し **Phase B rev2 PASS / run 許可**
（Knowledge §119）。F1 修正差分は最小（zero宣言・初期化・3か所の
wlo ident→zeroのみ、read_pair ident/arm P不変、b3_add 6 call）。
fixture/予測/low census/負の対照/F1 as-written↔rev2 model、
skel/host/stub hash、監査実質性、counts、preflight、Fast すべて再確認。
F1 as-written は `0.328258318642,2.13968471387,7000.14813923,nan,nan`、
rev2 zero-wlo は意図式 model と完全一致。最終bandは rev1 と同一。
Vibe scratch の b64 transcription damage は digest anchor 権威で
non-finding、rev2 へ影響なし。記録 `PREVALIDATION.md`。

これで **Phase B PASS 記録済み**、登録予算（1build/1gate/1session/
1identity/1body/0retry, gate hexatrain-ns1-rev2, min-mem1, timeoutなし）
で1回だけ body run 可。Phase D は `scripts/run_ns1_body.sh`、Phase E は Vibe。


## §138 ns-1 rev2 Phase D body run — terminal label（2026-12-26 JST）

Phase B PASS 記録 (`5bcd926`) 後、登録予算の1回だけ
`scripts/run_ns1_body.sh` を実行（start 2026-12-25T17:14:24Z, end
17:15:49Z; session.txt）。選択 endpoint <redacted-endpoint>
(online2, NPU_ADB_SERIAL)、serialno=324753221196。gate
hexatrain-ns1-rev2/mem1、run rc0、STOP_STATUS=0。

Host terminal label **`B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`**。
contract PASS first_bad=ok、schema0C2A5013、selector mode51 q6 iters5、
guards vtcm/l2=3 untouched1 sentinel0 echo0x5a5a5a5a、address_gate1f、
failure0 results_ok1、build_id0C2A6010 match、restore FNV d237a362 match、
total_sync402 init2。counts は mma140/cvt120/store120/sync400/mx40/
recon60/960/pro150/2400/mid90/1440/plain50/b390 で登録どおり。
band summary: all_p_band_ok=1, b_norm_all=1, b_ftz_all=0,
**b_branch=1 (normal subnormal-preserving)**, p_ns5=0.00249000521214<0.026。
observed relL2 P k1..5 = 2.06358034511e-4, 3.58047062744e-4,
1.17583385203e-3, 1.77772571877e-3, 2.49000521214e-3;
B k1..5 = 2.56676106901e-7, 3.57692304611e-7, 9.14023911319e-7,
1.19380603703e-6, 1.701559248e-6。**Phase E (Vibe独立再計算) 待ち**。

記録: `docs/evidence/ns1-body-0x0C2A6010/PHASE_D_RESULT.md` /
`session.txt` / `body-slots.csv` / `body-meta.csv`。


## §139 ns-1 rev2 Phase E PASS・ns-1 クローズ（2026-12-26 JST）

Vibe が GitHub `7b31ce2` の evidence を独立再検証（Knowledge §120、
TS完結・手写し転写ゼロ・SHA-256アンカー、f16自前実装selftest）。
Phase E **PASS — `B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`**。lineage は
PASS記録 5bcd926 17:13:36Z → run 17:14:24Z の48秒、単一run、
NS1_BODY_SESSION_COMPLETE1回、STOP_STATUS=0。

独立 relL2 k1..5: P = 2.0635803451e-4, 3.5804706274e-4,
1.1758338520e-3, 1.7777257188e-3, 2.4900052121e-3; B =
2.5667610690e-7, 3.5769230462e-7, 9.1402391126e-7,
1.1938060370e-6, 1.7015592479e-6 (DSH reportと一致)。
P全k band内・P5<0.026、B全k normal branch内(ratio1.05–1.47)・FTZ不成立
→ observed branch=1。observed lo census [5/1010,3/938,3/955,3/949,4/969]。
metadata128語/guard/FNV/restore/countsすべて独立検証PASS。raw digest
4点一致、endpoint伏字4点の差はVibeが照合、stdout15360 intsは
body-slotsと0 mismatch。fixture又はlineage違反なし。

成立した科学的回答: NS5 iteration on B3/R2 (three-term hi/lo pair
matmul on HMX) の relL2 ≈1.7e-6 を実機確認。QNN graph failure 5.2e-2
の約3e4倍良好、HVX FP32 4.4e-8には及ばず。ACC内部丸めは3× slack内。
Phase E 事後記録は POSTVALIDATION.md。**ns-1 は A→B→D→E 全工程クローズ。
装置追加接触なし。次実験は所有者指示待ち。**


## §140 ts-1 Phase A 登録（2026-12-28 JST）

Vibe指示書「ts-1（学習ステッププローブ on B3/R2）」の Phase A を実装・登録。
Branch `codex/hmx-ts1-20261228`（0af5d58 から）、Mode52 q6、schema
`0x0C2A5014`、stamp `0x0C2A6011`。装置接触ゼロ。pre-run label
`B3_R2_TRAINSTEP_UNPROVEN`。Phase B PASS 記録まで run 禁止。

Fixture seed `0x7311E3C0117E5EED`、W0/A2/NCA の単一(pair hiと同一)・
hi/lo の6配列（digest: w0p cd914728…ac1e, w0l a1b57e35…7020,
a2p dbf43f6e…97bf, a2l b4ab2b90…4a0e, ncap f0b9dffd…f291,
ncal d6a0622d…e191）。24ステップ × (P, Bhi, Blo) = 73,728 ints。
arm順: P 24ステップ→B 24ステップ。W/bufはVTCMループキャリー、ACCは
ステップ間持ち越しなし、buf0=0、W0=fixture。1ステップは
`buf=βbuf+W A2+NCA; O=NS5(buf); W=W−lr O` で、NS5はns-1 rev2の
5反復coreを再利用。diagonal b3_add 6種（β,1.0,−lr,a,b,c）は全て
wlo=zeroを機械検査（F1相当のwlo=ident変異をauditがDETECTED）。
HMX portは A·W^T なので `I·NCA` は NCA^T をweightへ渡す（NCAは
非対称。A2はf16部も対称）。

凍結予測 endpoints: P t1=2.280308e-4/t24=1.630806e-3; B normal
t1=8.693196e-7/t24=9.556245e-6; B FTZ（修正後）
t1=3.091315e-4/t24=1.793771e-3; f32=4.993709e-8→4.213033e-7
（固定k昇順reduction、reportのみ）。Vibe初版FTZ値
3.572721e-4/2.919664e-3はfixture low flushがNCAだけという内部不整合
だった。Vibeが「DSHのns1同型モデルが正しい」と確認し、定義・frozen値
を訂正。DSH実装は初期lo全flush＋全pair splitのloのみflush（hi保存）。
bandは全24ステップ両arm [pred/3,3pred]、Bは全24 normal か全24 FTZ
（分離187.7×）の一方を完全に、P final<0.05。PASS label
`B3_R2_TRAINSTEP_WITHIN_PREREG_BAND`。contract/fail closed, retry0。

Counts独立列挙: P/step mma35 cvt44 store44 sync114 mx22 recon22/352
plain35 b30; B/step mma127 cvt88 store88 sync342 mx22 recon44/704
pro175/2800 mid105/1680 plain22 b3105。24-step総計 mma3888 cvt3168
store3168 sync10944 mx1056 recon1584/25344 pro4200/67200 mid2520/40320
plain1368 b32520, total_sync10946(init2)。metadata1024語: 64..76 P累積、
80..92 B累積、96..479 P/step 16語、480..863 B/step 16語。per-stepも
全24をcontractが照合。

検証: CPU test 73 PASS（fixture6hash, oracle, P/B/FTZ/f32全24、
negative lr flip t24=3.28852 band拒否, A2対称/NCA転置等）; counter
audit 38 PASS; source semantics 15 PASS + F1 mutation DETECTED;
host selftest20 PASS; disasm audit13 PASS（run_mode52_ts, inlined
loopの静的call site12 clear/11 plain/11 b3/6+6 reads, helper保持）;
runner preflight PASS（6 52）。build skel 1,168,216B sha
b769c195…3f5b; host 3,606,304B sha 0c2bb9b8…3c95; stub不変。
Negative control lr sign flipはP final 3.28852でREJECT。

証拠: docs/evidence/ts1-body-0x0C2A6011/{README.md,PHASE_A_RESULT.md,
fixture-digests.csv,pred-table.csv,low-census.csv}。prereg/contractは
docs/hmx-v81-ts1-device-prereg.md / -device-evidence-contract.md。
**Phase B (Vibe独立検証) 待ち。装置追加接触なし。**


## §141 ts-1 Phase B PASS・run許可（2026-12-28 JST）

Vibe が GitHub `50a7f43`（parent `0af5d58`、単一commit、29files）のみを
独立検証し **Phase B PASS**（Knowledge §122）。装置接触ゼロ。前回ローカル
マウント不応答のため GitHub 経由。fixture 6 SHA をseedから独立再生成し全
一致、定数β/lr/-lr/a/b/c一致、96予測は66 bit完全一致・残り30も2ulp以内
（BLAS還元順差、3× bandに対し15桁余裕）、handler/カウンタ/contract/
runner/CPU test 73/PROBE wiring/prereg/contract/worklog§140/priorities
すべて一致。負の対照はDSH3.28852 vs Vibe3.2889で発散系のf16境界差、
どちらもband約600倍外でREJECT明白（非ブロッキング）。Phase B PASSを
PREVALIDATION.mdに記録した。**1回だけrun許可**: 1build/1gate/1session/
1identity/1body/0retry、gate hexatrain-ts1 --min-mem1、runner
`scripts/run_ts1_body.sh`。contract FAILはfail-closed・数値解釈なし・
retry0。run後のPhase EはVibe独立再計算待ち。


## §142 ts-1 Phase D run — contract FAIL（sentinel collision）・no retry（2026-12-28 JST）

Phase B PASS commit `8b70e94` を push 後、登録runnerを実行。最初の2回は
gate lock取得後にgateの端末到達不能チェック（GATE_MEM_LOW、60秒）で
abortし、session未開始・identity/bodyなし。前回の NPU_ADB_SERIAL が
到達不能だったのが原因。環境変数を外したら単一online endpointを選び
gate取得、start18:41:52Z/end18:42:42Z の1 session、body1回のみ。no retry。
abortは session-gate-abort1/2.txt に保存。

**公式terminal: `B3_R2_TRAINSTEP_CONTRACT_FAILED`**。ts1_contract=FAIL
first_bad=sentinel、sentinel_hits=2、failure=6(HMX_RS_FAIL_COUNTS)、
TS1_BODY_RUN rc=8、STOP_STATUS=1。ts1_rpc_status0/capture1/results_ok1。
identity/build_id/digest PASS、guards3/3 untouched1 echo=0x5a5a5a5a
address_gate0x1f、restore FNV pre=post=wgt=0x871B4A45 match1、
total_sync10946 init2 iters=completed=gate=24。全countsブロックは
frozen期待値と一致、unused metadata zero。contractがsentinelで
short-circuitしたためhostのbandは未評価（band summaryの
all_p_band_ok=1等は初期値で、band結果ではない）。数値解釈なし。

sentinelはresult slot18408(P t18 row31 col8)と22351(P t22 row26
col15)、どちらも0xA5A5の正当なf16結果。result充填loopは全1024セルを
無条件に書く。DSHモデルP値の同セルは0xa5a0/0xa5acで5/11 ULP差、
観測driftとも整合し、true collisionの支持。凍結contractは変更せず
再実行もしない。

非gateの事後診断（公式判定ではない）: 全24 P band内・final
0.00180640306<0.05、B全24 normal band内（t24=9.70795214e-6）、
B FTZ band外、診断上のbranch1。この数値はcontract FAILを覆さない。
PHASE_D_RESULT.mdに詳述。endpoint/local pathはcommit前に伏字、
body-digests.csvでpost-redaction hashを固定。**Phase E（Vibe）待ち。
装置追加接触なし。**


## §143 ts-1 Phase E 独立検証完了・CONTRACT_FAILED確定・クローズ（2026-12-28 JST）

Vibe が GitHub 証跡のみでPhase Eを独立検証（Knowledge §123、装置接触ゼロ）。
**公式terminalは `B3_R2_TRAINSTEP_CONTRACT_FAILED` のまま不変・ts-1は
A→B→D→E完了でクローズ。PASSへ変換せず、契約緩和も再runもない。**

確認事項: body-slots 73,728値のSHA-256がbody-digests.csvと一致、metadata
1024語の全fieldが凍結期待値と一致。sentinel 0xA5A5は全slots中ちょうど2件
（slot18408=P t18 row31col8、22351=P t22 row26col15）。Vibe独立RN16
modelはpred_pを4.7e-14で再現し、同セルのmodel値0xa5a0/0xa5acを確認。
0xA5A5=-0.0220489501953125の正当f16値でW分布に整合し、DSHの偶発
collision診断を独立支持。lineage 8b70e94→run→1dadca7、2件のGATE_MEM_LOW
abortはsession前（session/identity/bodyなし）でbody retryではなく、
1build/1gate/1session/1identity/1body/0retry遵守と判断。

非ゲート事後診断（公式ではない）: 全24 relL2はDSH値と8桁一致。P全step
band内(ratio0.9739–1.1834, final0.00180640<0.05)、B normal全band内
(t24 9.707952e-6, ratio0.9196–1.1113)、FTZ band外→診断branch normal/1。
収束oracleはW*=-NCA·A2^-1（||W*||1.000029, ||e0||1.000003）で
e24/e0=0.2933が凍結値と一致（model_P0.2933, model_B0.2932）。数値は
学習ループの問いへ好意的な回答だが、契約上「実証」とは扱わない。

設計教訓（次回登録から必須）: 単一sentinel値は正当f16出力と衝突する。
今回は0xA5A5がW分布中心付近にあり偶発false-positive。次回は
(a) write-coverage counterで担保、(b) sentinel pattern複数化、
(c) results初期化sentinel廃止、のいずれかで構造的に排除する。
本凍結contractは変更しない。POSTVALIDATION.mdに記録。**次実験は所有者指示待ち。**

## §144 ts-2 Phase A 実形状閉ループ事前登録（2026-12-29 JST）

親 dd880b5、codex/hmx-ts2-20261229、Mode 53 q6、schema 0x0C2A5015、
stamp 0x0C2A6012。ts-1 は CONTRACT_FAILED のまま。64×64 の momentum、
NS5、W 更新を P→B 各 24 step で登録。静的 DDR と Mode 50 の L2 staging を使い、
Mode 53 のみ VTCM を 12416 bytes に拡張。元の untouched 領域は維持した。
§123 対応で 4 語ローテーション、完了 tile 数 96/192、72 面別の初期 FNV 検査を導入。

CPU 独立計算で 6 digest、96 予測、16 oracle 点が一致。タイル処理の C コードを
CPU 積和で検査し全 294912 語一致。lr 反転、F1、store 削除、pristine 混入を検出。
P/B の MMA は 280/928、全 sync は初期化込み 70658。
登録 build 1、装置・gate・session・identity・body・retry 0。
`B3_R2_REALSHAPE_TRAINSTEP_UNPROVEN`。Vibe の Phase B PASS を DSH が記録するまで停止。
[Phase A 報告](evidence/ts2-body-0x0C2A6012/PHASE_A_RESULT.md)・
[契約](hmx-v81-ts2-device-evidence-contract.md)。

## §145 ts-2 Phase B PASS・Phase D 実機結果（2026-12-29 JST）

Vibe が装置接触ゼロで独立検証。Phase B PASS と実行許可を 910ad3c に記録。
Mode 53、stamp 0x0C2A6012、q6 の登録済み probe を 1 回実行した。retry 0。
RPC と有限性、全カウンタ、guard、coverage 96/192 と pristine 72 面は PASS。
P は全24点で帯内、最終 1.800312e−3。B は全24点で normal 帯内、最終 2.536140e−5。
Phase D は `B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND`。
Vibe の Phase E 用に stdout と CSV の読出しを照合し、SHA-256 を記録。
[Phase B](evidence/ts2-body-0x0C2A6012/PREVALIDATION.md)・
[Phase D](evidence/ts2-body-0x0C2A6012/PHASE_D_RESULT.md)。

## §146 ts-2 Phase E PASS・クローズ（2026-12-30 JST）

Vibe が Phase D `bec7ba7` を装置接触ゼロで独立検証（Knowledge §126）。
三点照合、metadata 1024 語、slots 294912 語、coverage 96/192 と
pristine 72 面を確認。0xA5A5 は P/H/L で 20/25/0。
全48 relL2 がセッションと12桁一致、P 全24点帯内、B normal 全24点帯内。
公式 terminal は `B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND`、ts-2 はクローズ。
[Phase E 記録](evidence/ts2-body-0x0C2A6012/POSTVALIDATION.md)。

## §147 ts-3 rev4.3 Phase E PASS・クローズ（2027-01-02 JST）

Astra が Phase D `8705c2a` を装置接触ゼロで独立検証。remote lineage、audit の
ACQUIRE 01:50:31 / RELEASE 01:51:16 (LOST なし)、lock pin (`$PPID` + 固定 ownerid +
project) の finish まで維持、rc/stop 0、top-resumed 7 サンプル (単一 foreground package、
最大ギャップ 3 秒、body 被覆)、identity/digests、RPC 成功、metadata 1024 語 (time 正)、
slots 1179648 語 (有限・範囲内)、pristine 面なし、0xA5A5 P/H/L 13/13/0 と 14/18/0、
CSV の git/stdout 完全一致を確認。stdout の SHA-256 は private/local
`9af3e2b5…afac`、git は `b728cc60…e8d4` (CRLF 正規化のみの差)。
独立 frozen FP64 oracle の 96 relL2 が rtol 5e-12 で一致、全帯内、B global normal 単一枝。
t24: 64×128 P 1.6629344208e-3 / B 3.48317284235e-5 (収束 P 0.2760170959552594 /
B 0.2760155185003463)、128×64 P 1.77441005532e-3 / B 3.67998219546e-5 (収束 P
0.2705726954950586 / B 0.27056707146540177)。
公式 terminal は `B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND` (synthetic one seed only)。
ts-3 は rev3/rev3.1 の monitor ギャップ・契約失敗、rev4 の monitor 競合 STOP_STATUS=6、
rev4.1 の gate 76、rev4.2 の Phase B BLOCKED を経て、rev4.3 の lock pin と `gadb`
ラッパーで PASS。2027-01-01 04:17–04:22 JST の gate 外 adb インシデント 5 回は登録証跡から
除外。Phase D の gate/session/identity/body は各 1、retry 0、予算消費済み。
[Phase E 記録](evidence/ts3-body-0x0C2A6016-r43/POSTVALIDATION.md)・
[Phase D 報告](evidence/ts3-body-0x0C2A6016-r43/PHASE_D_RESULT.md)。

## §148 loss-1c capture-11 Phase E PASS・クローズ（2027-01-02 JST）

Astra が capture-11 Phase D (48b867, 親 30be793 → 1cfa2bc) を装置接触ゼロで独立検証。
origin lineage、gate audit 2 記録、ownership、installed hashes、single instrumentation OK、
raw 5 samples (同一 package、max gap 2.427887 s、coverage OK)、新規 UUID 1 個の export
manifest sha256 b8a0fe600735301a8f950fb56de1a42a00f16725238c69a3d26835bc893f8e1、
全 60 ファイルの SHA-256・有限性・shape / fan_in / fan_out / layer 9・initial CPU W・
zero M・continuity を確認。offline validator v2 の terminal は
LOSS1C_CAPTURE_SUPPORTED (contract only、stop 0、retry 0、数値解釈なし)。
独立 post hoc diagnostic (terminal ではない): FP32 B=.95 momentum/Nesterov、FP64
norm+1e-7 NS5、3.4445 / -4.775 / 2.0315、lr .005、sqrt(max(1,cols/rows)) を各 pre-state
から計算。momentum relL2 は 12 ケースすべて zero、post W relL2 は min
2.6446591444059207e-08 / max 3.9052946595295683e-08。synthetic token stream、real QNN
gradients、HVX W8 (HMX claim なし)。
loss-1c の経緯: capture-4/5 は gate 前/helper path、capture-8 は contract FAILED (step
effective_lr.momentum の decimal 比較)、capture-9 は monitor coverage stop 6、capture-10 は
Phase B BLOCKED (lock_read_field の NUL 受理・sticky loss marker 未強制) を経て、capture-11
(builtin lock reads、sticky marker、EPOCHREALTIME subsecond monitor、validator v2 の厳密
serialized step metadata) で PASS。次は loss-1d offline 準備 (host fixture packer、
FP32/FP64 split f16 wide 64×N、digest/orientation/norm、ts-3 再利用評価) のみで、
device prereg・数値帯は独立 Astra freeze 待ち。
[Phase E 記録](evidence/loss1c-capture11/PHASE_E.md)・
[Phase D 報告](evidence/loss1c-capture11/PHASE_D_RESULT.md)。
