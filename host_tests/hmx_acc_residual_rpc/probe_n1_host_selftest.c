// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// CPU-only self-test for the N1 revision-1 host contract and classifier.
// It drives the same functions probe_host.c calls with synthetic metadata and
// the generated pre-registered expectations.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hmx_n1_host.h"

static int g_checks;
static int g_fail;

static void check(int cond, const char *tag) {
  g_checks++;
  if (!cond) {
    g_fail++;
    printf("FAIL %s\n", tag);
  }
}

static void base_meta(int *m, unsigned build_id) {
  memset(m, 0, HMX_N1_METADATA_LEN * sizeof(int));
  m[0] = HMX_C2_MAGIC;
  m[1] = HMX_C2_ARCH;
  m[2] = HMX_C2_VTCM_BYTES;
  m[7] = 1;
  m[8] = HMX_N1_TRIALS;
  m[HMX_N1_META_BUILD_ID] = (int)build_id;
  m[HMX_N1_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_N1_MODE, HMX_N1_Q);
  m[HMX_N1_META_COUNTS_A] =
      (int)hmx_c2_pack_counts_a(HMX_N1_CONDITIONS, HMX_N1_CONDITIONS, 14, 14);
  m[HMX_N1_META_COUNTS_B] =
      (int)(HMX_N1_CONDITIONS | (14u << HMX_N1_COUNTS_B_READBACKS_SHIFT) |
            (2u << HMX_N1_COUNTS_B_BIAS_SETS_SHIFT));
  m[HMX_N1_META_RS_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_RS_CVT1, HMX_C2_RS_CVT2);
  m[HMX_N1_META_BIAS_PAIR] = (int)(0u | (1u << 8));
  m[HMX_N1_META_STORE_ADDR_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_X_OFFSET, HMX_C2_X_OFFSET);
  m[HMX_N1_META_VTCM_GUARD] = 0x3;
  m[HMX_N1_META_L2_GUARD] = 0x3;
  m[HMX_N1_META_UNTOUCHED] = 1;
  m[HMX_N1_META_WTAIL_PRE] = (int)HMX_N1_FNV_WTAIL;
  m[HMX_N1_META_WTAIL_POST] = (int)HMX_N1_FNV_WTAIL;
  m[HMX_N1_META_FAILURE] = HMX_N1_FAIL_NONE;
  m[HMX_N1_META_FIRST_BAD] = 0;
  m[HMX_N1_META_SCHEMA] = (int)HMX_N1_SCHEMA;
  m[HMX_N1_META_BUILD_ID2] = (int)build_id;
  m[HMX_N1_META_BIAS_LOADS] = 2;
  m[HMX_N1_META_ADDRESS_GATE] = (int)HMX_N1_ADDRESS_GATE_PASS;
  m[HMX_N1_META_FNV_ACT] = (int)HMX_N1_FNV_ACT;
  m[HMX_N1_META_FNV_WGT] = (int)HMX_N1_FNV_WGT;
  m[HMX_N1_META_GUARD_ECHO_VTCM] = (int)HMX_C2_GUARD_ECHO_EXPECTED;
  m[HMX_N1_META_GUARD_ECHO_L2] = (int)HMX_C2_GUARD_ECHO_EXPECTED;
  m[HMX_N1_META_CLEANUP] = 0;
}

static int slots[HMX_N1_RESULT_SLOTS];

static void slots_from_model(int model) {
  int c, half, i;
  for (c = 0; c < HMX_N1_CONDITIONS; ++c) {
    for (half = 0; half < 2; ++half) {
      for (i = 0; i < HMX_N1_CELLS; ++i) {
        slots[c * HMX_N1_SLOTS_PER_COND + half * HMX_N1_CELLS + i] =
            (int)hmx_n1_expected[model][c][half][i];
      }
    }
  }
}

static const char *classify_slots(void) {
  hmx_n1_observation_t o;
  hmx_n1_observe_host(slots, &o);
  return hmx_n1_class_from_obs(&o);
}

int main(void) {
  const unsigned build_id = 0x0C2A6003u;
  int m[HMX_N1_METADATA_LEN];
  int t[HMX_N1_METADATA_LEN];
  hmx_n1_contract_t c;
  hmx_n1_observation_t o;
  int i;

  base_meta(m, build_id);
  c = hmx_n1_contract_check(m, HMX_N1_METADATA_LEN, HMX_N1_Q, build_id);
  check(c.all_ok, "nominal_meta_contract_pass");
  check(strcmp(c.first_bad, "ok") == 0, "nominal_first_bad_ok");
  check(HMX_N1_RESULT_SLOTS == 7 * 2048, "result_slots_14336");
  check(HMX_N1_CONDITIONS == 7, "condition_count_7");
  check(HMX_N1_SCHEMA == 0x0C2A5006u, "schema_0x0c2a5006");

  /* w29/w31 are non-gate echoes. */
  memcpy(t, m, sizeof(t));
  t[HMX_N1_META_GUARD_ECHO_VTCM] = 0;
  t[HMX_N1_META_GUARD_ECHO_L2] = 0;
  c = hmx_n1_contract_check(t, HMX_N1_METADATA_LEN, HMX_N1_Q, build_id);
  check(c.all_ok, "echo_zero_not_a_contract_gate");
  t[HMX_N1_META_GUARD_ECHO_VTCM] = 0x12345678;
  t[HMX_N1_META_GUARD_ECHO_L2] = 0x7FFFFFFF;
  c = hmx_n1_contract_check(t, HMX_N1_METADATA_LEN, HMX_N1_Q, build_id);
  check(c.all_ok, "echo_other_not_a_contract_gate");

  /* Single field mutations must fail closed. */
#define MUTATE(idx, val, tag) do { \
    memcpy(t, m, sizeof(t)); \
    t[(idx)] = (val); \
    c = hmx_n1_contract_check(t, HMX_N1_METADATA_LEN, HMX_N1_Q, build_id); \
    check(!c.all_ok, (tag)); \
  } while (0)
  MUTATE(HMX_N1_META_COUNTS_A, 0, "reject_counts_a");
  MUTATE(HMX_N1_META_COUNTS_B, 0, "reject_counts_b");
  MUTATE(HMX_N1_META_VTCM_GUARD, 0, "reject_vtcm_guard");
  MUTATE(HMX_N1_META_L2_GUARD, 0, "reject_l2_guard");
  MUTATE(HMX_N1_META_UNTOUCHED, 0, "reject_untouched");
  MUTATE(HMX_N1_META_FNV_ACT, 0, "reject_fnv_act");
  MUTATE(HMX_N1_META_FNV_WGT, 0, "reject_fnv_wgt");
  MUTATE(HMX_N1_META_WTAIL_PRE, 0, "reject_wtail");
  MUTATE(HMX_N1_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUTATE(HMX_N1_META_SCHEMA, 0x0C2A5005, "reject_schema");
  MUTATE(HMX_N1_META_SELECTOR,
         (int)hmx_c2_pack_selector(HMX_N1_MODE, 7), "reject_q7");
  MUTATE(HMX_N1_META_FAILURE, HMX_N1_FAIL_GUARD, "reject_failure_flag");
  MUTATE(HMX_N1_META_FIRST_BAD, 1, "reject_first_bad");
  MUTATE(HMX_N1_META_CLEANUP, 1, "reject_cleanup");

  slots_from_model(0);
  c = hmx_n1_contract_check(m, HMX_N1_METADATA_LEN, HMX_N1_Q, build_id);
  hmx_n1_observe_host(slots, &o);
  check(o.model_mismatch_slots[0] == 0, "m0_slots_equal");
  check(o.matching_models == 2, "m0_and_m1_both_match_all");
  check(strcmp(hmx_n1_class_from_obs(&o), "N1_ACC_EXACT_CONFIRMED") == 0,
        "class_exact_confirmed");

  slots_from_model(2);
  hmx_n1_observe_host(slots, &o);
  check(o.matching_models == 1 && o.matched_model == 2,
        "m2_only_model_match");
  check(strcmp(hmx_n1_class_from_obs(&o), "N1_ACC_MODEL_IDENTIFIED") == 0,
        "class_model_identified_m2");

  /* A boundary-only unexplained deviation (B1 cell 260, mask=1) must take
   * the boundary-unmodeled branch. */
  slots_from_model(0);
  slots[260] = 0xFFFF;
  hmx_n1_observe_host(slots, &o);
  check(o.model_mismatch_slots[0] == 1, "boundary_mutation_mismatch1");
  check(o.boundary_mismatch_slots == 1 && o.nonboundary_mismatch_slots == 0,
        "boundary_mutation_is_boundary");
  check(o.matching_models == 0, "boundary_mutation_no_model");
  check(strcmp(hmx_n1_class_from_obs(&o),
               "N1_ACC_BOUNDARY_DEVIATION_UNMODELED") == 0,
        "class_boundary_deviation_unmodeled");

  slots_from_model(0);
  slots[0] = 0xFFFF; /* B1 non-boundary cell 0 */
  hmx_n1_observe_host(slots, &o);
  check(o.boundary_mismatch_slots == 0 && o.nonboundary_mismatch_slots == 1,
        "nonboundary_mutation_is_nonboundary");
  check(strcmp(hmx_n1_class_from_obs(&o), "N1_ACC_UNMODELED") == 0,
        "class_unmodeled");

  check(hmx_n1_results_ok(slots, HMX_N1_RESULT_SLOTS),
        "results_ok_len_14336");
  slots[0] = 0x10000;
  check(!hmx_n1_results_ok(slots, HMX_N1_RESULT_SLOTS),
        "results_reject_gt_ffff");
  check(!hmx_n1_results_ok(slots, HMX_N1_RESULT_SLOTS - 1),
        "results_reject_short");

  (void)i;
  printf("n1_host_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail) {
    printf("n1_host_selftest=FAIL\n");
    return 1;
  }
  printf("n1_host_selftest=PASS\n");
  return 0;
}
