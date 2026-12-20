# B3+R2 full-tile device trial — rev 2 pre-registration (counter fix)

Status: **Phase A registration; executable only after Phase B PASS is
recorded in the repository.** Date: 2026-12-20. **No device has been touched
for rev 2.** Mode 49, q=6, **schema `0x0C2A500A`, stamp `0x0C2A6007`**.
Branch `codex/hmx-fulltile-rev2-20261220` from rev1 head `86727d8`.

This is a new registration under the §83 standing selection delegation and
§83.6 full-tile mission. Rev1's scientific contract and all frozen data are
reused byte-for-byte. Only the one-line counter-arithmetic bug that stopped
rev1 before numerical interpretation is fixed. Rev1's terminal
`B3_R2_OPERAND_SUPPLY_BLOCKED` and all rev1 evidence remain unchanged.

## §0 NPU排他ゲート（全プロジェクト共通・省略不可）

> **§0 NPU排他ゲート（全プロジェクト共通・省略不可）**
> 端末NX741Jへの操作（adb全般・測定・hash確認・push・プロセス確認を含む）は、例外なくゲート経由で行う。
> 1. 測定1回（モデルロードから rpcmem 解放・プロセス掃除まで）を1つのスクリプトにまとめ、`bash /d/npu-gate/gate.sh with --project <プロジェクト名> [--min-mem <GB>] -- <コマンド>` の1回で包むこと。細切れのadbコマンドをロック外で実行しない。
> 2. **【待機ポリシー】ロックが取れない場合は作業を終了せず、待ち続けること。「待機して後で実行します」と報告して回答を終える行為は禁止**（回答を終えた時点で作業は止まったものとみなす）。待機は `gate with` を `--timeout` なしで実行してその場でブロックすることで行い、取得でき次第、実行・判定・報告まで同じタスク内で完結させること。exit 75 (GATE_TIMEOUT) で打ち切ってBLOCKED報告するのは、指示書に `--timeout` 指示があった場合のみ。
> 3. `--min-mem <GB>`: プロジェクト規定の MemAvailable 要件を指定。ゲートはロック保持したままメモリ回復を待つ。
> 4. 測定報告には必ず `gate status` の出力を添付すること。
> 5. exit 74 (GATE_LOST) が出たらそのrunの結果は無効。破棄して報告すること。
> 6. ゲートを介さない端末使用を疑う要素（トークンの孤児・statusの不整合・見知らぬプロセス）を見つけたら、端末に触らずVibeへ報告すること。
> 7. ハーネスの制限時間や他作業の都合で、`gate with` のブロック待機が現実的でない run は、`D:\npu-gate\jobs\` へのジョブ投入に切り替えてよい（runnerがロック待ち・実行・記録を担う）。**ジョブ投入が完了した時点が、初めて回答を終えてよい時点**である。

## 1. Rev1 outcome and exactly what rev2 changes

- Rev1 (stamp `0x0C2A6006`, commit `913466e` plus Phase B `de03978` and
  Phase D `cfdac63`/`f258e52`) had Phase B PASS and one session; its
  contract failed at `stream_counts`: **`midkernel_tiles=4` vs registered
  3**. Phase E PASS (`86727d8`) confirmed **`B3_R2_OPERAND_SUPPLY_BLOCKED`**
  (no numeric interpretation). Actual transfers were Wlo/Alo/Whi =3 and
  `midkernel_vectors=48` was already correct; FNV, restore checksum and
  operand log all passed.
- Root cause in `hmx_mode49_ft.h` after Alo+Whi restore:
  rev1 had `++midkernel_tiles; midkernel_tiles += 2;` giving 1+1+2=4.
  **Rev2 deletes only the leading `++midkernel_tiles;`** on that line, so
  the accumulated value is Wlo 1 + restore 2 = **3**. `midkernel_vectors`
  stays `16 + 32 = 48`.
- Rev2 diff in the handler is **exactly one line (one `++` removed)**.
  Other changes are only schema/stamp/evidence-path constants, the new
  counter audit, prereg/contract docs and the new runner hashes.
- Branch head is from rev1's final record `86727d8`; rev1 evidence
  directory `docs/evidence/fulltile-body-0x0C2A6006/` is untouched.

**Rev1 observation is not fed back into the policy.** The boundary bands,
allowed sets, candidate tables and decision tree remain exactly as
registered in rev1. Rev1's offline census (all captured values in-set) is
not a classification and is not used to change any allowed value.

## 2. Frozen data reused, byte-identical

The seven values in `policy-digests.csv` remain:

| artifact | sha256 |
| --- | --- |
| input truth X,W | `49b0c69cb559e575c75d3d804d5ed95a42ad402ac8c07ceaaa3b666a44f236d0` |
| double oracle | `5f61ff948a808595521b4b428aac916b62b6b70e6653fe9dd6686b7f0ada02c0` |
| operands deploy | `e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3` |
| plain expected recon | `0e58d8f88c8ac00d005a3a93e743fedc90bdc3cb0e163d0a23b18c118e9336bb` |
| b3 expected recon | `687509a2c5999541ee15d5da21aecd28e41d37a4417ed22b2f0a13184e030939` |
| boundary band | `e251d3aa31a2fb31da10e4f0a68a427b6d80a3c92efbf25eabd1c5c8f4c55e07` |
| allowed sets | `ce89e427e2e0aaf255646b1fc6a024b332e5ab558538bab477e6c2a8c71696e3` |

`hmx_ft_cases.h`, `hmx_ft_expected.h`, `boundary-band.serialized`,
`allowed-sets.serialized`, `boundary-band.csv`, `allowed-sets.csv` and
`policy-digests.csv` are byte-identical to rev1. Boundary counts stay
P=423 / B=523 (overlap226, P-only197, B-only297; recon two-candidate
P=211/B=283). The rev1 prereg §4 policy definitions and rev1 evidence
contract metadata table remain authoritative (with the two rev2 schema/stamp
values substituted).

## 3. Required new counter-arithmetic audit

The rev1 static instruction audit could not see runtime counter arithmetic.
Rev2 adds `scripts/audit_hmx_ft_counters.py` (run by the audit wrapper and
included in `audit.txt`) that strips comments from the handler source and
enumerates all literal delta sites:

### 3.1 Static acceptance (rev2)

```text
midkernel_tiles  = (++ sites) + sum(+= values) = 1 + 2 = 3
midkernel_vectors                = 16 + 32 = 48
prologue_tiles   = 5 ++ sites    = 5
prologue_vectors = prologue_tiles * 16 = 80 (no other += sites)
qurt_mem_syncht() sites = 14; ++sync_count sites = 14
```

All six checks pass (`ft_counter_audit_checks=6 fail=0`,
`ft_counter_audit=PASS`): `midkernel_tiles_delta_3`,
`midkernel_vectors_delta_48`, `prologue_tiles_delta_5`,
`prologue_vectors_from_5_tiles_80`, `qurt_mem_syncht_sites_14`,
`sync_count_matches_syncht_sites`. The audit prints the enumeration
(`+sites=1, plus_assign=[2]`, etc).

### 3.2 Negative control (rev1 bug injected)

The same audit run on the rev1 `hmx_mode49_ft.h` (which has both the extra
`++midkernel_tiles` and `midkernel_tiles += 2`) fails:

```text
FAIL midkernel_tiles_delta_3
ft_counter_audit midkernel_tiles=4 ...
ft_counter_audit_checks=6 fail=1
ft_counter_audit=FAIL
```

The execution record is `audit-negative-counter.txt`. This proves the new
check detects the exact rev1 bug. A CPU unit path-emulation test is
optional and is not added; the source-level enumeration is the registered
check.

The rev1 disasm audit and its bias-set-index negative control are
re-executed for the new object. Bias index is `bias1_reg | 1u`; removing
the `setbit` in a text copy yields `FAIL bias1_set_index_setbit_0`.

## 4. Execution contract and status

- Mode 49, q=6, schema `0x0C2A500A`, stamp `0x0C2A6007`; one invocation
  with Subcase P then B; results 6144, metadata 56.
- Results layout, counters, Rs 0x0001/0x1000, bias-set index, guards,
  untouched, sentinel, operand log, restore FNV, six operand FNVs,
  stream/sync counts are the same as rev1; expected metadata differs only
  in build-id words 9/12 (`0x0C2A6007`) and schema word 11
  (`0x0C2A500A`).
- The full decision tree is rev1's: `B3_R2_HOST_CONTRACT_FAILED`,
  `B3_R2_OPERAND_SUPPLY_BLOCKED`, `B3_R2_SYNC_UNPROVEN`,
  `B3_R2_LAYOUT_OR_RESOURCE_BLOCKED`, `B3_R2_NUMERICAL_BLOCKED`,
  `B3_R2_HVX_SUB_FTZ_OBSERVED`, `B3_R2_BOUNDARY_DEVIATION_OUT_OF_SET`,
  `B3_R2_FULL_TILE_SUPPORTED`. Contract passes with `stream_counts
  midkernel_tiles=3 midkernel_vectors=48` are required before numeric
  interpretation.
- Pre-run label remains `B3_R2_SYNC_UNPROVEN`. C2
  `C2_MINIMAL_SEQUENCE_SUPPORTED`, D8 `D8_NO_VIOLATION_OBSERVED`, N1 rev1
  `N1_CONTRACT_FAILED`, rev2 `N1_ACC_UNMODELED`, rev3
  `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`, and full-tile rev1
  `B3_R2_OPERAND_SUPPLY_BLOCKED` remain unchanged.

## 5. Budget, gate, Phase B

**1 build / 1 session / 1 attempt / 0 retry**, §72 standing approval
within §83. §0 gate project `hexatrain-fulltile-rev2`, `--min-mem 1`, no
`--timeout`. The only permitted invocation after Phase B PASS:

```bash
bash scripts/run_fulltile_body.sh > docs/evidence/fulltile-body-0x0C2A6007/session.txt 2>&1
```

The runner self-gates (no outer gate) after its pre-gate argument check:
exactly one `... test 6 49"` line and no old 6 47/6 48. Phase B must verify
lineage from `86727d8`, byte-identical frozen data, the one-line handler
diff, counter audit positive and negative records, rev1 evidence unchanged,
bias-index and other audit controls, preflight positive/negative, build
hashes, and the complete contract/decision table. Phase E is the §78
transcription-free check against the allowed sets; boundary deviation
census is the reporting focus. `PROVEN` remains forbidden.

## 6. Pre-run design expectation (non-binding)

`stream_counts` should pass now (rev1 proved actual transfers 3 and vectors
48). Numerical values are expected to fall within the registered policy,
but this is only an expectation from rev1's offline census, not a
guarantee. P cell260 may be either 0x27D5 or 0x27D6 (in-set); B is strict
at 0x26BC if unchanged. No post-hoc expansion is allowed.
