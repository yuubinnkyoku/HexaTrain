// SPDX-License-Identifier: Apache-2.0
// Portable loss1d-2 (mode 56) metadata writer shared by the DSP handler and
// the PC integration test.  No Hexagon dependency: compiles on host and on
// the DSP.  All values are derived from OBSERVED per-case counts, coverage
// deltas and observed iteration counts (never hardcoded EXPECT constants
// except the contract bounds used for the completed flags).
//
// Metadata layout (1024 ints):
//   0..48   header (generic 0..8, build/schema/selector/fnv 9..13,
//           failure/first_bad/cleanup 14..17, address gate 16,
//           vtcm guard 18, l2 guard 19, untouched 20, guard echo 21,22,
//           log 23..26, bias 27..31, restore 32..35, total sync 36,
//           init sync 37, iters 38, completed iters 39 (observed per-case),
//           gate points 40, coverage 41, cases 42, case counters 43,
//           total pristine 44, aggregate 45,46, plane pristine 47,
//           meta padding 48, completed cases 49)
//   50..55  spare (must be 0)
//   56..1015 12 case blocks (stride 80): 0..12 counts, 13 coverage,
//           14 observed iterations, 15 spare (0), 16 completed, 17..79 spare (0)
//   1016..1023 tail (must be 0)
#ifndef HEXATRAIN_HMX_LOSS1D2_META_H
#define HEXATRAIN_HMX_LOSS1D2_META_H

#include "hmx_loss1d2_contract.h"

/* Per-case observed counters (mirror of hmx_rs_cnt_t deltas). */
typedef struct {
  int counts[13];
  int coverage;
  int iters;
  int completed;
} hmx_loss1d2_case_obs;

/* Write one case block from observed values.  Returns 1 if the case is
   observed completed (coverage matches the shape expectation and the observed
   iteration count equals the contract NS steps). */
static inline int hmx_loss1d2_write_case_meta(int *meta, int k,
                                              const hmx_loss1d2_case_obs *obs) {
  const int blk = HMX_LOSS1D2_META_CASE_BASE + k * HMX_LOSS1D2_META_CASE_STRIDE;
  const int shape = HMX_LOSS1D2_CASE_SHAPE[k];
  const int expect_cov = HMX_LOSS1D2_CASE_COVERAGE[shape];
  int i;
  for (i = 0; i < 13; ++i) meta[blk + i] = obs->counts[i];
  meta[blk + HMX_LOSS1D2_V_COVERAGE] = obs->coverage;
  meta[blk + 14] = obs->iters;
  meta[blk + 15] = 0;
  meta[blk + HMX_LOSS1D2_META_CASE_COMPLETED] =
      (obs->coverage == expect_cov && obs->iters == HMX_LOSS1D2_NS_STEPS) ? 1 : 0;
  for (i = HMX_LOSS1D2_META_CASE_COMPLETED + 1; i < HMX_LOSS1D2_META_CASE_STRIDE; ++i)
    meta[blk + i] = 0;
  return meta[blk + HMX_LOSS1D2_META_CASE_COMPLETED];
}

/* Aggregate observed case observations into the header fields:
   - META_COMPLETED_ITERS: observed iterations per case, minimum over all 12
     cases (5 when every case ran all 5 NS steps; 0 if any case is short).
   - META_COMPLETED_CASES: number of observed completed cases (12).
   - META_GATE_POINTS: number of cases observed (12).
   - META_TOTAL_SYNC: init_sync + sum of observed case sync counts.
   - restore match: all 12 cases must match (pre==post==wgt and !restore_bad). */
typedef struct {
  uint32_t restore_pre;
  uint32_t restore_post;
  uint32_t restore_wgt;
  int restore_bad;
} hmx_loss1d2_restore_obs;

static inline int hmx_loss1d2_finalize_meta(int *meta,
                                            const hmx_loss1d2_case_obs *obs,
                                            int n_cases,
                                            int init_sync,
                                            const hmx_loss1d2_restore_obs *rest,
                                            int n_rest) {
  int i, completed_cases = 0, min_iters = HMX_LOSS1D2_NS_STEPS, total_sync = init_sync;
  int restore_ok = 1;
  for (i = 0; i < n_cases && i < HMX_LOSS1D2_CASES; ++i) {
    if (obs[i].completed) ++completed_cases;
    if (obs[i].iters < min_iters) min_iters = obs[i].iters;
    total_sync += obs[i].counts[3]; /* sync delta index 3 = HMX_TS3_V_SYNC */
  }
  if (n_cases != HMX_LOSS1D2_CASES) min_iters = 0;
  for (i = 0; i < n_rest && i < HMX_LOSS1D2_CASES; ++i) {
    if (rest[i].restore_bad || rest[i].restore_pre != rest[i].restore_post ||
        rest[i].restore_pre != rest[i].restore_wgt) restore_ok = 0;
  }
  if (n_rest != HMX_LOSS1D2_CASES) restore_ok = 0;
  meta[HMX_LOSS1D2_META_COMPLETED_ITERS] = min_iters;
  meta[HMX_LOSS1D2_META_COMPLETED_CASES] = completed_cases;
  meta[HMX_LOSS1D2_META_GATE_POINTS] = n_cases;
  meta[HMX_LOSS1D2_META_TOTAL_SYNC] = total_sync;
  meta[HMX_LOSS1D2_META_RESTORE_MATCH] = restore_ok;
  if (n_rest > 0) {
    meta[HMX_LOSS1D2_META_RESTORE_PRE] = (int)rest[0].restore_pre;
    meta[HMX_LOSS1D2_META_RESTORE_POST] = (int)rest[0].restore_post;
    meta[HMX_LOSS1D2_META_RESTORE_WGT] = (int)rest[0].restore_wgt;
  }
  return restore_ok;
}

#endif
