# NS-1 — Newton–Schulz NS5 precision probe on B3/R2 (Mode 51), rev 2

> **Final state (2026-12-26): ns-1 rev2 CLOSED — Phase E PASS.**
> Phase B rev2 PASS (`5bcd926`), Phase D run (commit recorded
> `7b31ce2`), Phase E PASS (Knowledge §120). See
> `docs/evidence/ns1-body-0x0C2A6010/POSTVALIDATION.md`. The text below
> is the frozen pre-run registration.

Status: **Phase A registration rev 2; executable only after Phase B PASS is
recorded.** Date 2026-12-26 JST (rev 1: 2026-12-24). Branch
`codex/hmx-ns1-20261224` from `71755e3`; rev 1 `3bbc985`; rev 2
supersedes it after the Phase B F1 FAIL finding (see §7). **No device contact
at registration.**
Mode **51**, q=6, **schema `0x0C2A5013` / stamp `0x0C2A6010`**.
Pre-run label **`B3_R2_NS_PRECISION_UNPROVEN`**.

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

## 1. Question

Does Newton–Schulz NS5 remain accurate when its matmuls and storage
use B3/R2 (32×32, hi/lo pair, three-term matmul), versus a plain f16
arm? This is stage④-1 after the closed bias-1 and accum stages. It is
the first closed-loop test of the characterized matmul error where the
error feeds back through five nonlinear iterations. It does not answer
long-term training impact, f32 direct output, or NS7+.

## 2. Frozen fixture (one X0) and oracle

`scripts/gen_hmx_ns1_fixture.py` is the generator. One fixture is
registered (the task §3.3 gives a singular X0); no multi-seed
replication is included.

- `rng = numpy.random.Generator(PCG64(0xE3C0117E5EEDF00D))`.
  Draw `A=rng.standard_normal((32,32))`, then
  `B=rng.standard_normal((32,32))`.
- `U,Ru = qr(A)`, `V,Rv = qr(B)`; multiply each column by the sign of
  its diagonal R so each diagonal is positive.
- `sigma_i = 0.1 + 0.9*(i+0.5)/32` for i=0..31;
  `X0 = U diag(sigma) V^T`; normalize `X0 /= ||X0||_F`. The frozen
  double X0 has Frobenius norm1.
- Coefficient constants are the **RN16-rounded** values:
  `a=0x42e4` (3.4453125), `b=0xc4c6` (-4.7734375), `c=0x4010`
  (2.03125). All matmuls use these f16 constants.
- Delivered start bits:
  **P**: `P0=RN16(X0)`.
  **B**: `h0=RN16(X0)`, `l0=RN16(X0-h0)`; B0=h0+l0.
- Double oracles use the delivered start bits and exact double
  matmuls with the same RN16 coefficients:
  `G=X^T X`, `G²=G G`, `B=bG+cG²`, `X'=aX+XB`, for five iterations.
  `oracle_p[k]` starts at P0, `oracle_b[k]` at B0.
- Frozen hashes: x0_p 2048B `83ddb202…2e592`; x0_b_lo 2048B
  `85079eb8…1f30165`; cases header b7d43ef7…; expected header
  43303822… (full values in evidence/fixture-digests.csv).

## 3. Two arms and NS5

Both arms run the same five iterations and both read out X_k,
k=1..5 (1024 f16 values each; B also its low pair):

```
G  = X^T X
G2 = G G
Bm = b G + c G2
X' = a X + X Bm
```

- **Arm P (plain)**: one f16 operand per matrix, one MMA per product.
  It represents an f16-storage-only NS5 model: every intermediate
  (G,G2,Bm,X') is rounded to f16; matmul is otherwise exact double.
- **Arm B (B3+R2)**: every matrix is a hi/lo f16 pair and every
  product is the registered three-term matmul
  `ahi·whi + ahi·wlo + alo·whi` (omits alo·wlo). Matmuls accumulate
  into one ACC; every intermediate is re-paired to hi/lo.
  The pair split is: sign-split read h=RN16(ACC); subtract h via
  `h·I` from the **same retained ACC**; sign-split read the residual as
  lo. `mxclracc` is only at the start of each of the four outputs
  (G,G2,Bm,X'), never inside the read pair.
- **Constant-diagonal wlo (rev 2 F1 fix)**: for the three diagonal
  coefficient operands (`bI`, `cI`, `aI`), B3's `wlo` term is the zero
  array, not an identity. One-term coefficients are exact f16, so
  `ahi*whi + ahi*0 + alo*whi` is the intended constant product. The
  read_pair subtraction `-h·I` is a separate one-term plain_add and
  still correctly uses the identity. Rev 1 passed identity as wlo for
  these three calls; rev 2 fixes all three sites.
- **Scale factor**: convert returns RN16(64·ACC). After each convert
  the handler applies the exact power-of-two rescale
  `double_to_fp16(fp16_to_double(raw)/64.0)` elementwise. Since 64 is
  a power of two and RN16 is scale-equivariant, this is RN16(ACC) with
  no added matmul. This is DSH's Phase A choice (the task requires
  registering the choice) and is equivalent to the diagonal-1/64
  rescale; coefficient folding is not used.
- **Operand re-supply**: every readout is written into DSP-local
  static f16 arrays (or hi/lo arrays) and fed back through the same
  `hmx_rs_load_*` / stage path as a normal operand. No host round trip;
  no fresh VTCM layout beyond the existing realshape helpers.
- **Clear-bit semantics**: both sign-split converts retain
  (`0x0001` and `0x1001`, as established by accum-f1 §109/§110).
  The retained ACC is what makes the hi→subtract→lo pair split work.
- **Guards**: the existing VTCM/L2 guard and scalar-refill echo
  protocol from the realshape/accum path is used (init fill, echo,
  refill, final scan). No per-iteration guard refill is claimed.
- **Readout layout** (ints): P X_k at `0 + (k-1)*1024`;
  B hi at `5120 + (k-1)*1024`; B lo at `10240 + (k-1)*1024`.
  Total 15,360 ints; metadata 128 words.

## 4. Predictions, band, classification

DSH CPU models (frozen in `hmx_ns1_expected.h`):

- `pred_p[k]`: P as above, exact matmul + f16 rounding at each
  intermediate. Values k1..5:
  `2.063580e-4, 3.580471e-4, 1.177125e-3, 1.780467e-3, 2.415960e-3`
  relative L2 versus `oracle_p[k]`.
- `pred_b[k]`: B pair with f16 subnormal lows preserved. Values:
  `2.450020e-7, 3.141350e-7, 6.468195e-7, 8.529942e-7, 1.157231e-6`.
- **FTZ caveat**: nearly every Arm B low part is f16-subnormal
  (per-k `Xlo` zero/subnormal counts k=0..5 are in low-stats.csv, e.g.
  k1 zero6/subnormal1009, k5 zero1/subnormal972). If hardware flushes
  subnormal pair lows, the pair cannot carry its intended extra bits.
  `pred_b_ftz[k]` models low-part FTZ (including the initial low):
  `2.842494e-4, 3.380751e-4, 5.613977e-4, 6.970301e-4, 8.763939e-4`.
  The full per-cell list is in `low-subnormal-cells.csv`.

**Band — FINAL (Phase B independently reproduced these values and froze them for rev2)**:

- For each k, P accepts `pred_p[k]/3 <= relP[k] <= 3*pred_p[k]` and
  requires the hard ceiling `relP[5] < 2.6e-2` (half the QNN-NS5
  failure value 5.2e-2).
- For B, accept if **all five** k lie in the normal-pair band
  `[pred_b[k]/3,3*pred_b[k]]`, **or all five** lie in the FTZ-candidate
  band `[pred_b_ftz[k]/3,3*pred_b_ftz[k]`. Report the observed branch
  (1=subnormal-preserving, 2=FTZ candidate, 0=neither). No other
  combination is accepted. Phase B independently reproduced these
  values and confirmed them as final for rev2. The fixture and values
  are unchanged from rev1.
- Terminal (same first-match spirit as accum):
  contract/observation failure → **`B3_R2_NS_CONTRACT_FAILED`**;
  otherwise if all P bands + ceiling and a complete B branch pass →
  **`B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`**;
  otherwise → **`B3_R2_NS_PRECISION_OUT_OF_BAND`**.
  Pre-run label `B3_R2_NS_PRECISION_UNPROVEN`.

The relL2 is `||got-ref||_F / ||ref||_F`; P is compared to
`oracle_p[k]`, B to `oracle_b[k]` using the delivered start bits.

## 5. Counts, audits, negative control

Actual instruction counts (not the conceptual `matmul30/convert20/arm`
sketch; signed conversion and pair splitting require the following):
`mma=140` (plain50, B3 90), `cvt=120`, `store=120`, `sync=400` plus
init2 = **total_sync402**, `mx=40`, `recon_loops=60`,
`recon_vectors=960`, prologue150/2400, mid90/1440.
Relevant accounting: P per iteration has6 one-term products and4
read_actual calls (each read=2 cvt); B per iteration has6 three-term
products (18 MMA),4 read_pair calls (2 sign-split reads each, plus one
plain h·I subtraction each). The counter audit script derives these
and matches contract constants.

CPU checks (rev2): `hmx_ns1_cpu_test.py` 12 PASS; source-semantics
audit 8 PASS; `probe_ns1_host_selftest.c` 16 PASS; counter audit PASS;
disasm audit PASS. The independent test recomputes both double oracles
exactly from x0 bits (reported maxabs 0 and 0), both normal predictions,
the FTZ candidate, the coefficient-b sign-flip negative control (b→−b
for P would be far outside the frozen band, relL2_5 non-finite), and
the F1 as-written regression (below).

f32 direct output static note:
[hmx-v81-ns1-f32-store-static-audit.md](hmx-v81-ns1-f32-store-static-audit.md)
— the reviewed PRM path is 37-bit ACC → FP16 convert state → 16-bit
store; no documented ACC→f32 direct store exists. Future arm only.

## 6. Budget

**1 build /1 gate /1 session /1 identity /1 body /0 retry** for rev2.
Gate project **`hexatrain-ns1-rev2`**, `--min-mem 1`, no timeout. Only
runner `scripts/run_ns1_body.sh`. rev1 was never executed (Phase B
blocked before run) and consumed no device session/budget. After Phase B
rev2 PASS record:
```bash
bash scripts/run_ns1_body.sh > docs/evidence/ns1-body-0x0C2A6010/session.txt 2>&1
```
Use a currently live `NPU_ADB_SERIAL`. Phase B rev2 must verify base
`3bbc985`, Mode51 dispatch, frozen fixture/oracle digests, counts,
disasm, preflight, negative control, and the final band.


## 7. Rev 2 — Phase B F1 fix

Vibe Phase B independently confirmed rev1's fixture, oracle, all three
CPU prediction trajectories, low census, negative control, counts,
contract, labels, f32 note, preflight, audits, worklog and lineage, but
found blocking finding **F1**: in rev1 the three `hmx_ns1_b3_add` calls
for the constant diagonal matrices `bI`, `cI`, `aI` passed
`hmx_ns1_ident` as `wlo`. Because the registered B3 term set is
`ahi·whi + ahi·wlo + alo·whi`, that adds `ahi·I = G_h`, `G2_h`, `X_h`.
The written handler therefore computed
`Bm = bG + cG² + G_h + G2_h` and
`X' = aX + Xh (from aX) + X·Bm`.
This is a source operand bug, not a fixture/model change.

Rev2 fixes it minimally: adds a zero-initialized `hmx_ns1_zero[1024]`
and passes it as `wlo` for those three diagonal calls. The read_pair
subtraction `hmx_ns1_plain_add(act,wgt,hmx_ns1_neg,hmx_ns1_ident,...)`
remains unchanged, as does arm P. The `b3_add` call count is unchanged
(zero-operand MMA is still executed): the counters in §5 stay the same.
A new source-semantics audit checks all six b3_add operand lists, which
three are diagonal constants, that zero is used for those wlo, that
ident is not used in any b3_add, and that the −h·I correction still uses
ident.

Reproduction of the rev1 as-written failure by the added CPU regression:
relative L2 at k1..5 = **0.328258318642, 2.13968471387, 7000.14813923,
nan, nan**; already k1 is ~4.5e5× the accepted k1 upper bound. Rev2
source has zero wlo; the CPU test asserts this F1 trajectory would be
out of band while the intended formula remains exactly the frozen model.

New stamp **`0x0C2A6010`**, new schema **`0x0C2A5013`**, new gate
project **`hexatrain-ns1-rev2`**, evidence directory
`docs/evidence/ns1-body-0x0C2A6010/`, skel `build/d8skel/ns1-body-r2.so`.
Fixture, oracle, frozen predicted trajectories and final band are
unchanged from rev1. rev1 evidence remains as history; rev2 is binding.
