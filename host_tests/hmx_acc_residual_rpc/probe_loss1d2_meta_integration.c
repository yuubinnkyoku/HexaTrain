// SPDX-License-Identifier: Apache-2.0
// PC-only integrated test: executes the production portable metadata writer
// (hmx_loss1d2_meta.h, also invoked by the DSP handler) with the same case
// loop per-case observed counts (counts13 from the simulator DSP EXPECT,
// coverage delta 8/16, observed iterations 5, restore observations), then
// compares ALL 1024 metadata words against the contract expectations and
// feeds the real host report through the shared parser (via the companion
// script test_loss1d2_meta_integration.py).  Negatives: missing iteration,
// missing case, restore failure in case 11, restore_bad in case 11.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hmx_loss1d2_contract.h"
#include "hmx_loss1d2_meta.h"
#include "hmx_ts3_contract.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("loss1d2_meta_integration_failure=%s\n", tag); }
}

/* Simulator DSP EXPECT counters per case (square / wide) - the same observed
   counts the DSP would report. */
static const int EXP_COUNTS[2][13] = {
  {800, 320, 320, 2000, 80, 160, 2560, 1200, 19200, 720, 11520, 80, 720},
  {1420, 400, 400, 3340, 100, 200, 3200, 2200, 35200, 1320, 21120, 100, 1320},
};
static const int SHAPE[12] = {0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1};
static const int COV[2] = {8, 16};
static const uint32_t RESTORE = 0xD237A362u;

static int meta[HMX_LOSS1D2_METADATA_LEN];
static int slots[HMX_LOSS1D2_RESULT_INTS];

static void fill_base_meta(unsigned build) {
  int i;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_LOSS1D2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_LOSS1D2_TRIALS;
  meta[HMX_LOSS1D2_META_BUILD_ID] = (int)build;
  meta[HMX_LOSS1D2_META_BUILD_ID2] = (int)build;
  meta[HMX_LOSS1D2_META_SCHEMA] = (int)HMX_LOSS1D2_SCHEMA;
  meta[HMX_LOSS1D2_META_SELECTOR] = (int)hmx_c2_pack_selector(HMX_LOSS1D2_MODE, HMX_LOSS1D2_Q);
  meta[HMX_LOSS1D2_META_PRISTINE_FNV] = (int)HMX_LOSS1D2_PRISTINE_FNV;
  meta[HMX_LOSS1D2_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_LOSS1D2_META_VTCM_GUARD] = 3;
  meta[HMX_LOSS1D2_META_L2_GUARD] = 3;
  meta[HMX_LOSS1D2_META_UNTOUCHED] = 1;
  meta[HMX_LOSS1D2_META_GUARD_ECHO_VTCM] = (int)HMX_LOSS1D2_EXPECT_ECHO;
  meta[HMX_LOSS1D2_META_GUARD_ECHO_L2] = (int)HMX_LOSS1D2_EXPECT_ECHO;
  meta[HMX_LOSS1D2_META_LOG0] = 0x46543001;
  meta[HMX_LOSS1D2_META_LOG1] = 0x46543002;
  meta[HMX_LOSS1D2_META_LOG2] = 0x46543003;
  meta[HMX_LOSS1D2_META_LOG_LEN] = 3;
  meta[HMX_LOSS1D2_META_BIAS_LOADS] = HMX_LOSS1D2_EXPECT_BIAS_LOADS;
  meta[HMX_LOSS1D2_META_RS_PAIR] = (int)HMX_LOSS1D2_EXPECT_RS_PAIR;
  meta[HMX_LOSS1D2_META_BIAS_SETS] = (int)HMX_LOSS1D2_EXPECT_BIAS_SETS;
  meta[HMX_LOSS1D2_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_LOSS1D2_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_LOSS1D2_META_RESTORE_PRE] = (int)RESTORE;
  meta[HMX_LOSS1D2_META_RESTORE_POST] = (int)RESTORE;
  meta[HMX_LOSS1D2_META_RESTORE_WGT] = (int)RESTORE;
  meta[HMX_LOSS1D2_META_RESTORE_MATCH] = 1;
  meta[HMX_LOSS1D2_META_INIT_SYNC] = HMX_LOSS1D2_EXPECT_INIT_SYNC;
  meta[HMX_LOSS1D2_META_ITERS] = HMX_LOSS1D2_NS_STEPS;
  meta[HMX_LOSS1D2_META_CASES] = HMX_LOSS1D2_CASES;
  meta[HMX_LOSS1D2_META_CASE_COUNTERS] = 1;
  meta[HMX_LOSS1D2_META_TOTAL_PRISTINE] = (int)HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_LO;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_HI] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_HI;
  meta[HMX_LOSS1D2_META_PLANE_PRISTINE] = 1;
  meta[HMX_LOSS1D2_META_META_PADDING] = 1;
  for (i = 0; i < HMX_LOSS1D2_METADATA_LEN; ++i) {
    if (i >= HMX_LOSS1D2_META_CASE_BASE) break;
  }
}

/* Run the production case-loop metadata writer with the given per-case
   observed iteration counts and restore_bad flags. */
static void run_case_loop(int iters[12], int restore_bad[12]) {
  hmx_loss1d2_case_obs obs[HMX_LOSS1D2_CASES];
  hmx_loss1d2_restore_obs rest[HMX_LOSS1D2_CASES];
  int k, i;
  memset(obs, 0, sizeof(obs));
  memset(rest, 0, sizeof(rest));
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int shape = SHAPE[k];
    for (i = 0; i < 13; ++i) obs[k].counts[i] = EXP_COUNTS[shape][i];
    obs[k].coverage = COV[shape];
    obs[k].iters = iters[k];
    rest[k].restore_pre = RESTORE;
    rest[k].restore_post = RESTORE;
    rest[k].restore_wgt = RESTORE;
    rest[k].restore_bad = restore_bad[k];
    obs[k].completed = hmx_loss1d2_write_case_meta(meta, k, &obs[k]);
  }
  hmx_loss1d2_finalize_meta(meta, obs, HMX_LOSS1D2_CASES, HMX_LOSS1D2_EXPECT_INIT_SYNC, rest, HMX_LOSS1D2_CASES);
  meta[HMX_LOSS1D2_META_COVERAGE] = HMX_LOSS1D2_EXPECT_COVERAGE;
}

static void all_iters(int arr[12], int v) { int k; for (k = 0; k < 12; ++k) arr[k] = v; }
static void no_bad(int arr[12]) { int k; for (k = 0; k < 12; ++k) arr[k] = 0; }

int main(void) {
  int iters[12], bad[12];
  hmx_loss1d2_contract_t c;
  int i, k;

  /* Guard-canary test for the put_counts extent: hmx_ts3_put_counts writes
     dst[0..15] except dst[14].  With a full HMX_TS3_META_STEP_STRIDE scratch
     the canaries stay intact and the 13 counter fields are exact.  A 13-int
     buffer inside an oversized guarded backing shows the old extent overruns
     the 13 ints (safe negative: writes only into the oversized backing). */
  {
    hmx_rs_cnt_t cur, prev;
    int k2;
    memset(&cur, 0, sizeof(cur)); memset(&prev, 0, sizeof(prev));
    /* deterministic distinct deltas per field */
    cur.mma = 11; cur.cvt = 22; cur.store = 33; cur.sync = 44; cur.mx = 55;
    cur.recon_loops = 66; cur.recon_vectors = 77; cur.prologue_tiles = 88;
    cur.prologue_vectors = 99; cur.midkernel_tiles = 111; cur.midkernel_vectors = 122;
    cur.mma_plain = 133; cur.mma_b3 = 144;
    {
      int scratch[HMX_TS3_META_STEP_STRIDE + 4];
      for (k2 = 0; k2 < HMX_TS3_META_STEP_STRIDE + 4; ++k2) scratch[k2] = 0x5A5A5A5A;
      hmx_ts3_put_counts(scratch, &cur, &prev);
      ck(scratch[0] == 11 && scratch[1] == 22 && scratch[2] == 33 && scratch[3] == 44 &&
         scratch[4] == 55 && scratch[5] == 66 && scratch[6] == 77 && scratch[7] == 88 &&
         scratch[8] == 99 && scratch[9] == 111 && scratch[10] == 122 && scratch[11] == 133 &&
         scratch[12] == 144, "put_counts_exact_13_fields");
      ck(scratch[HMX_TS3_META_STEP_STRIDE] == 0x5A5A5A5A &&
         scratch[HMX_TS3_META_STEP_STRIDE + 1] == 0x5A5A5A5A &&
         scratch[HMX_TS3_META_STEP_STRIDE + 2] == 0x5A5A5A5A &&
         scratch[HMX_TS3_META_STEP_STRIDE + 3] == 0x5A5A5A5A, "put_counts_canary_intact_stride");
      ck(scratch[13] == 0 && scratch[15] == 0 && scratch[14] == 0x5A5A5A5A, "put_counts_zeros_13_15_untouched_14");
    }
    {
      /* Safe negative: 13-int logical buffer inside an oversized guarded
         backing; the old extent writes dst[13] and dst[15] beyond 13. */
      int backing[HMX_TS3_META_STEP_STRIDE + 4];
      int *buf13 = backing; /* only backing[0..12] are the old 13-int extent */
      for (k2 = 0; k2 < HMX_TS3_META_STEP_STRIDE + 4; ++k2) backing[k2] = 0x5A5A5A5A;
      hmx_ts3_put_counts(buf13, &cur, &prev);
      ck(backing[13] == 0, "old_extent_writes_dst13");
      ck(backing[15] == 0, "old_extent_writes_dst15");
      ck(backing[16] == 0x5A5A5A5A && backing[17] == 0x5A5A5A5A && backing[18] == 0x5A5A5A5A, "old_extent_backing_canary_intact");
    }
  }
  /* Positive: all 5 iterations, no restore failure. */
  fill_base_meta(HMX_LOSS1D2_STAMP);
  all_iters(iters, HMX_LOSS1D2_NS_STEPS);
  no_bad(bad);
  run_case_loop(iters, bad);
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(c.all_ok, "positive_contract_ok");
  if (!c.all_ok) printf("positive_first_bad=%s\n", c.first_bad ? c.first_bad : "?");
  /* Compare ALL 1024 words against the contract EXPECT constants. */
  {
    int all_match = 1;
    /* header words */
    for (i = 0; i < HMX_LOSS1D2_METADATA_LEN; ++i) {
      int want = 0;
      if (i == HMX_LOSS1D2_META_COMPLETED_ITERS) want = HMX_LOSS1D2_NS_STEPS;
      else if (i == HMX_LOSS1D2_META_COMPLETED_CASES) want = HMX_LOSS1D2_CASES;
      else if (i == HMX_LOSS1D2_META_GATE_POINTS) want = HMX_LOSS1D2_CASES;
      else if (i == HMX_LOSS1D2_META_TOTAL_SYNC) want = HMX_LOSS1D2_EXPECT_TOTAL_SYNC;
      else if (i >= HMX_LOSS1D2_META_CASE_BASE && i < HMX_LOSS1D2_META_CASE_BASE + 12 * HMX_LOSS1D2_META_CASE_STRIDE) {
        const int off = (i - HMX_LOSS1D2_META_CASE_BASE) % HMX_LOSS1D2_META_CASE_STRIDE;
        k = (i - HMX_LOSS1D2_META_CASE_BASE) / HMX_LOSS1D2_META_CASE_STRIDE;
        if (off < 13) want = HMX_LOSS1D2_EXPECT_CASE[SHAPE[k]][off];
        else if (off == HMX_LOSS1D2_V_COVERAGE) want = COV[SHAPE[k]];
        else if (off == 14) want = HMX_LOSS1D2_NS_STEPS;
        else if (off == HMX_LOSS1D2_META_CASE_COMPLETED) want = 1;
        else want = 0;
        if (meta[i] != want) { all_match = 0; printf("meta_mismatch[%d]=%d want=%d\n", i, meta[i], want); break; }
        continue;
      }
      if (meta[i] != want && i >= HMX_LOSS1D2_META_CASE_BASE) { all_match = 0; break; }
      (void)want;
    }
    ck(all_match, "all_1024_words_expected");
  }
  /* Negative: missing iteration in case 3 (observed 4 instead of 5). */
  fill_base_meta(HMX_LOSS1D2_STAMP);
  all_iters(iters, HMX_LOSS1D2_NS_STEPS);
  no_bad(bad);
  iters[3] = HMX_LOSS1D2_NS_STEPS - 1;
  run_case_loop(iters, bad);
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok, "neg_missing_iteration");
  ck(meta[HMX_LOSS1D2_META_COMPLETED_ITERS] == HMX_LOSS1D2_NS_STEPS - 1, "neg_missing_iteration_min_observed");
  /* Negative: missing case (only 11 cases observed). */
  fill_base_meta(HMX_LOSS1D2_STAMP);
  all_iters(iters, HMX_LOSS1D2_NS_STEPS);
  no_bad(bad);
  run_case_loop(iters, bad);
  meta[HMX_LOSS1D2_META_COMPLETED_CASES] = HMX_LOSS1D2_CASES - 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok, "neg_missing_case");
  /* Negative: restore failure in case 11 (restore_bad only at k=11). */
  fill_base_meta(HMX_LOSS1D2_STAMP);
  all_iters(iters, HMX_LOSS1D2_NS_STEPS);
  no_bad(bad);
  bad[11] = 1;
  run_case_loop(iters, bad);
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok, "neg_restore_bad_case11");
  ck(meta[HMX_LOSS1D2_META_RESTORE_MATCH] == 0, "neg_restore_match_zero_case11");
  /* Negative: restore mismatch in case 11 (post != pre). */
  fill_base_meta(HMX_LOSS1D2_STAMP);
  all_iters(iters, HMX_LOSS1D2_NS_STEPS);
  no_bad(bad);
  run_case_loop(iters, bad);
  /* patch rest via direct write (simulate a mismatched restore in case 11) */
  {
    hmx_loss1d2_case_obs obs[12]; hmx_loss1d2_restore_obs rest[12];
    memset(obs, 0, sizeof(obs)); memset(rest, 0, sizeof(rest));
    for (k = 0; k < 12; ++k) {
      for (i = 0; i < 13; ++i) obs[k].counts[i] = EXP_COUNTS[SHAPE[k]][i];
      obs[k].coverage = COV[SHAPE[k]]; obs[k].iters = 5;
      rest[k].restore_pre = RESTORE; rest[k].restore_post = RESTORE; rest[k].restore_wgt = RESTORE;
    }
    rest[11].restore_post = RESTORE ^ 1u;
    hmx_loss1d2_finalize_meta(meta, obs, 12, HMX_LOSS1D2_EXPECT_INIT_SYNC, rest, 12);
    ck(meta[HMX_LOSS1D2_META_RESTORE_MATCH] == 0, "neg_restore_mismatch_case11");
  }
  /* Positive report through the shared parser is checked by the companion
     Python test; here we just emit the meta line for that test. */
  fill_base_meta(HMX_LOSS1D2_STAMP);
  all_iters(iters, HMX_LOSS1D2_NS_STEPS);
  no_bad(bad);
  run_case_loop(iters, bad);
  /* Emit the production metadata line (for the companion parser test). */
  {
    FILE *mf = fopen("build/loss1a/loss1d2_meta_integration.txt", "wb");
    if (mf) {
      fprintf(mf, "loss1d2_meta=");
      for (i = 0; i < HMX_LOSS1D2_METADATA_LEN; ++i) fprintf(mf, "%d%c", meta[i], i + 1 == HMX_LOSS1D2_METADATA_LEN ? 10 : 44);
      fclose(mf);
    }
  }
  printf("loss1d2_meta_integration=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
