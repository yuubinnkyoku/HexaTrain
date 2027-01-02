// SPDX-License-Identifier: Apache-2.0
// CPU-only selftest for the loss1d-1 (mode 55) contract and verdict.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hmx_loss1d2_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("loss1d2_host_selftest_failure=%s\n", tag); }
}

static int meta[HMX_LOSS1D2_METADATA_LEN];
static int slots[HMX_LOSS1D2_RESULT_INTS];

static void fill_meta(unsigned build) {
  int i, k;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_LOSS1D2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_LOSS1D2_TRIALS;
  meta[HMX_LOSS1D2_META_BUILD_ID] = (int)build;
  meta[HMX_LOSS1D2_META_BUILD_ID2] = (int)build;
  meta[HMX_LOSS1D2_META_SCHEMA] = (int)HMX_LOSS1D2_SCHEMA;
  meta[HMX_LOSS1D2_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_LOSS1D2_MODE, HMX_LOSS1D2_Q);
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
  meta[HMX_LOSS1D2_META_RESTORE_PRE] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_POST] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_WGT] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_MATCH] = 1;
  meta[HMX_LOSS1D2_META_TOTAL_SYNC] = HMX_LOSS1D2_EXPECT_TOTAL_SYNC;
  meta[HMX_LOSS1D2_META_INIT_SYNC] = HMX_LOSS1D2_EXPECT_INIT_SYNC;
  meta[HMX_LOSS1D2_META_ITERS] = HMX_LOSS1D2_NS_STEPS;
  meta[HMX_LOSS1D2_META_COMPLETED_ITERS] = HMX_LOSS1D2_NS_STEPS;
  meta[HMX_LOSS1D2_META_GATE_POINTS] = HMX_LOSS1D2_CASES;
  meta[HMX_LOSS1D2_META_COVERAGE] = HMX_LOSS1D2_EXPECT_COVERAGE;
  meta[HMX_LOSS1D2_META_CASES] = HMX_LOSS1D2_CASES;
  meta[HMX_LOSS1D2_META_CASE_COUNTERS] = 1;
  meta[HMX_LOSS1D2_META_TOTAL_PRISTINE] = (int)HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_LO;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_HI] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_HI;
  meta[HMX_LOSS1D2_META_PLANE_PRISTINE] = 1;
  meta[HMX_LOSS1D2_META_META_PADDING] = 1;
  meta[HMX_LOSS1D2_META_COMPLETED_CASES] = HMX_LOSS1D2_CASES;
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int blk = HMX_LOSS1D2_META_CASE_BASE + k * HMX_LOSS1D2_META_CASE_STRIDE;
    for (i = 0; i < 13; ++i) meta[blk + i] = HMX_LOSS1D2_EXPECT_CASE[HMX_LOSS1D2_CASE_SHAPE[k]][i];
    meta[blk + HMX_LOSS1D2_V_COVERAGE] = HMX_LOSS1D2_CASE_COVERAGE[HMX_LOSS1D2_CASE_SHAPE[k]];
    meta[blk + 14] = HMX_LOSS1D2_NS_STEPS;
    meta[blk + HMX_LOSS1D2_META_CASE_COMPLETED] = 1;
  }
}

/* Fill slots with a value near the reference: ref * (1 + delta) rounded to f16
   hi/lo (exact reconstruction). */
static void fill_results(double delta) {
  int k, i;
  hmx_loss1d2_init_results(slots);
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int cells = hmx_loss1d2_cases[k].rows * hmx_loss1d2_cases[k].cols;
    int *hi = slots + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    int *lo = slots + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    for (i = 0; i < cells; ++i) {
      const double v = hmx_loss1d2_ref[k * 8192 + i] * (1.0 + delta);
      const uint16_t h = double_to_fp16(v);
      const uint16_t l = double_to_fp16(v - fp16_to_double(h));
      hi[i] = (int)h;
      lo[i] = (int)l;
    }
  }
}

int main(void) {
  hmx_loss1d2_contract_t c;
  double rel[12];
  int k;

  if (!hmx_loss1d2_load_ref("build/loss1d2gen/hmx_loss1d2_expected.bin")) {
    printf("loss1d2_host_selftest=SKIP no_ref\\n");
    return 0;
  }
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_results(1e-5);
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(c.all_ok, "contract_ok");
  ck(hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "results_range_ok");
  for (k = 0; k < 12; ++k) rel[k] = hmx_loss1d2_case_rel_l2(slots, k);
  ck(strcmp(hmx_loss1d2_verdict(rel, 1), "LOSS1D_NS5_WITHIN_PREREG_BAND") == 0, "band_ok");
  ck(strcmp(hmx_loss1d2_verdict(rel, 0), "LOSS1D_NS5_CONTRACT_FAILED") == 0, "contract_failed_verdict");
  /* out of band: one case with large error */
  rel[5] = 1e-3;
  ck(strcmp(hmx_loss1d2_verdict(rel, 1), "LOSS1D_NS5_OUT_OF_SET") == 0, "out_of_set");
  rel[5] = HMX_LOSS1D2_PRED[5] * 3.0; /* inclusive upper bound */
  ck(hmx_loss1d2_in_band(rel[5], HMX_LOSS1D2_PRED[5]), "band_inclusive_upper");
  rel[5] = HMX_LOSS1D2_PRED[5] / 3.0; /* inclusive lower bound */
  ck(hmx_loss1d2_in_band(rel[5], HMX_LOSS1D2_PRED[5]), "band_inclusive_lower");
  rel[5] = HMX_LOSS1D2_PRED[5] * 3.0 + 1e-12;
  ck(!hmx_loss1d2_in_band(rel[5], HMX_LOSS1D2_PRED[5]), "band_above_upper");
  rel[5] = HMX_LOSS1D2_PRED[5] / 3.0 - 1e-12;
  ck(!hmx_loss1d2_in_band(rel[5], HMX_LOSS1D2_PRED[5]), "band_below_lower");
  /* FTZ is never accepted */
  for (k = 0; k < 12; ++k) rel[k] = HMX_LOSS1D2_FTZ[k];
  ck(strcmp(hmx_loss1d2_verdict(rel, 1), "LOSS1D_NS5_OUT_OF_SET") == 0, "ftz_not_accepted");
  /* negative contract mutations */
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_PRISTINE_FNV] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "pristine_fnv") == 0, "neg_pristine_fnv");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_COVERAGE] -= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "coverage_total") == 0, "neg_coverage");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_ADDRESS_GATE] = 0x1E;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "address_gate") == 0, "neg_address_gate");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_GUARD_ECHO_VTCM] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "guard_echo_vtcm") == 0, "neg_guard_echo");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_RESTORE_MATCH] = 0;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "restore_checksum") == 0, "neg_restore");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_SCHEMA] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "schema") == 0, "neg_schema");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_SELECTOR] = (int)hmx_c2_pack_selector(54, HMX_LOSS1D2_Q);
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "selector") == 0, "neg_selector");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_BUILD_ID] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "build_id") == 0, "neg_build_id");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_CASE_BASE + 5 * HMX_LOSS1D2_META_CASE_STRIDE + 0] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "case_counts") == 0, "neg_case_counts");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_CASE_BASE + 3 * HMX_LOSS1D2_META_CASE_STRIDE + HMX_LOSS1D2_V_COVERAGE] = 7;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "case_coverage") == 0, "neg_case_coverage");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_CASE_BASE + 2 * HMX_LOSS1D2_META_CASE_STRIDE + HMX_LOSS1D2_META_CASE_COMPLETED] = 0;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "case_completed") == 0, "neg_case_completed");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "input_aggregate") == 0, "neg_input_aggregate");
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_TOTAL_SYNC] ^= 1;
  c = hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
  ck(!c.all_ok && strcmp(c.first_bad, "sync_count") == 0, "neg_sync_count");
  /* results range check */
  fill_results(1e-7);
  slots[0] = 0x10000;
  ck(!hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "neg_results_range");
  /* capacity checks: RESULT_INTS / METADATA_LEN fit the contract */
  ck(HMX_LOSS1D2_RESULT_INTS == 24 * 8192, "capacity_result_ints");
  ck(HMX_LOSS1D2_META_CASE_BASE + HMX_LOSS1D2_CASES * HMX_LOSS1D2_META_CASE_STRIDE <= HMX_LOSS1D2_METADATA_LEN,
     "capacity_metadata");
  printf("loss1d2_host_selftest=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
