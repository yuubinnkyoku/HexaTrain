// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// CPU-only self-test for the C2 revision 4 host contract and classifier.
// It drives the exact functions probe_host.c calls (contract check, host
// observation census, host classifier) with synthetic metadata/slots, so a
// defect is found before the single registered device session is spent.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hmx_mode47_host.h"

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
  memset(m, 0, HMX_C2_METADATA_LEN * sizeof(int));
  m[0] = HMX_C2_MAGIC;
  m[1] = HMX_C2_ARCH;
  m[2] = HMX_C2_VTCM_BYTES;
  m[7] = 1;
  m[8] = HMX_C2_TRIALS;
  m[HMX_C2_META_BUILD_ID] = (int)build_id;
  m[HMX_C2_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_C2_MODE, HMX_C2_Q);
  m[HMX_C2_META_COUNTS_A] = (int)hmx_c2_pack_counts_a(1, 1, 2, 2);
  m[HMX_C2_META_COUNTS_B] =
      (int)hmx_c2_pack_counts_b(1, 16, 2, 2);
  m[HMX_C2_META_RS_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_RS_CVT1, HMX_C2_RS_CVT2);
  m[HMX_C2_META_BIAS_PAIR] = (int)(0u | (1u << 8));
  m[HMX_C2_META_STORE_ADDR_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_X_OFFSET, HMX_C2_X_OFFSET);
  m[HMX_C2_META_VTCM_GUARD] = 0x3;
  m[HMX_C2_META_L2_GUARD] = 0x3;
  m[HMX_C2_META_UNTOUCHED] = 1;
  m[HMX_C2_META_WTAIL_PRE] = (int)HMX_C2_FNV_WTAIL;
  m[HMX_C2_META_WTAIL_POST] = (int)HMX_C2_FNV_WTAIL;
  m[HMX_C2_META_FAILURE] = HMX_C2_FAIL_NONE;
  m[HMX_C2_META_FIRST_BAD] = 0;
  m[HMX_C2_META_SCHEMA] = (int)HMX_C2_SCHEMA;
  m[HMX_C2_META_BUILD_ID2] = (int)build_id;
  m[HMX_C2_META_BIAS_LOADS] = 2;
  m[HMX_C2_META_ADDRESS_GATE] = (int)HMX_C2_ADDRESS_GATE_PASS;
  m[HMX_C2_META_FNV_ACT] = (int)HMX_C2_FNV_ACT;
  m[HMX_C2_META_FNV_WGT] = (int)HMX_C2_FNV_WGT;
  m[HMX_C2_META_CLEANUP] = 0;
}

static void nominal_slots(int *slots) {
  int i;
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    slots[i] = (int)hmx_c2_expected_p[i];
    slots[HMX_B3_R2_CELLS + i] = (int)hmx_c2_expected_x[i];
  }
}

static int classify_slots(const int *slots) {
  hmx_c2_observation_t o;
  hmx_c2_observe_host(slots, &o);
  return hmx_c2_classify_host(&o, 1);
}

int main(void) {
  const unsigned build_id = 0x0C2A6002u;
  int m[HMX_C2_METADATA_LEN];
  int t[HMX_C2_METADATA_LEN];
  int slots[HMX_C2_RESULT_SLOTS];
  hmx_c2_contract_t c;
  hmx_c2_observation_t o;
  int i, strong = -1, sub0 = -1, sub1 = -1;

  base_meta(m, build_id);
  c = hmx_c2_contract_check(m, HMX_C2_METADATA_LEN, HMX_C2_Q, build_id);
  check(c.all_ok, "nominal_meta_contract_pass");
  check(strcmp(c.first_bad, "ok") == 0, "nominal_first_bad_ok");

  check(hmx_c2_layout_static_ok(), "layout_static_ok");
  check(hmx_c2_overlap_pairs() == 0, "layout_overlap_zero");
  check(HMX_C2_USED_BYTES == 8960, "vtcm_used_8960");
  check(HMX_C2_UNOWNED_BYTES == 5376, "untouched_bytes_5376");
  check(HMX_C2_ADDRESS_GATE_PASS == 0x1F, "address_gate_expected_0x1F");
  check(HMX_C2_GUARD_ECHO_EXPECTED == 0x5A5A5A5Au,
        "guard_echo_expected_0x5a5a5a5a");
  check(HMX_C2_CELL260_INDEX == 260 &&
            HMX_C2_CELL260_ALLOWED_0 == 0x27D5u &&
            HMX_C2_CELL260_ALLOWED_1 == 0x27D6u,
        "cell260_allowed_set");

  /* w29/w31 are non-gate echoes: even wrong/zero echo values must not fail
   * the contract. */
  memcpy(t, m, sizeof(t));
  t[HMX_C2_META_GUARD_ECHO_VTCM] = 0;
  t[HMX_C2_META_GUARD_ECHO_L2] = 0;
  c = hmx_c2_contract_check(t, HMX_C2_METADATA_LEN, HMX_C2_Q, build_id);
  check(c.all_ok, "guard_echo_zero_is_not_a_contract_gate");
  t[HMX_C2_META_GUARD_ECHO_VTCM] = 0x12345678;
  t[HMX_C2_META_GUARD_ECHO_L2] = 0x7FFFFFFF;
  c = hmx_c2_contract_check(t, HMX_C2_METADATA_LEN, HMX_C2_Q, build_id);
  check(c.all_ok, "guard_echo_odd_values_are_not_a_contract_gate");

  /* One-field mutations must all fail closed. */
#define MUTATE(idx, val, tag) do { \
    memcpy(t, m, sizeof(t)); \
    t[(idx)] = (val); \
    c = hmx_c2_contract_check(t, HMX_C2_METADATA_LEN, HMX_C2_Q, build_id); \
    check(!c.all_ok, (tag)); \
  } while (0)
  MUTATE(HMX_C2_META_BUILD_ID, 0x12345678, "reject_build_id");
  MUTATE(HMX_C2_META_BUILD_ID2, 0x12345678, "reject_build_id2");
  MUTATE(HMX_C2_META_SELECTOR, (int)hmx_c2_pack_selector(HMX_C2_MODE, 7),
         "reject_wrong_selector");
  MUTATE(HMX_C2_META_COUNTS_A, (int)hmx_c2_pack_counts_a(1, 1, 2, 3),
         "reject_store_count");
  MUTATE(HMX_C2_META_COUNTS_A, (int)hmx_c2_pack_counts_a(2, 1, 2, 2),
         "reject_mxclracc_count");
  MUTATE(HMX_C2_META_COUNTS_B, (int)hmx_c2_pack_counts_b(1, 15, 2, 2),
         "reject_copy_vectors");
  MUTATE(HMX_C2_META_COUNTS_B, (int)hmx_c2_pack_counts_b(1, 16, 2, 1),
         "reject_readback_count");
  MUTATE(HMX_C2_META_RS_PAIR,
         (int)hmx_c2_pack_pair16(HMX_C2_RS_CVT1, HMX_C2_RS_CVT1),
         "reject_rs_pair");
  MUTATE(HMX_C2_META_BIAS_PAIR, 0x00000101, "reject_bias_pair");
  MUTATE(HMX_C2_META_STORE_ADDR_PAIR, (int)hmx_c2_pack_pair16(6144, 4096),
         "reject_store_addresses");
  MUTATE(HMX_C2_META_VTCM_GUARD, 0x1, "reject_vtcm_guard");
  MUTATE(HMX_C2_META_L2_GUARD, 0x1, "reject_l2_guard");
  MUTATE(HMX_C2_META_UNTOUCHED, 0, "reject_untouched");
  MUTATE(HMX_C2_META_WTAIL_PRE, 0, "reject_wtail_pre");
  MUTATE(HMX_C2_META_WTAIL_POST, 0, "reject_wtail_post");
  MUTATE(HMX_C2_META_FAILURE, HMX_C2_FAIL_GUARD, "reject_failure_code");
  MUTATE(HMX_C2_META_FIRST_BAD, 0x00010001, "reject_first_bad");
  MUTATE(HMX_C2_META_SCHEMA, 0x0C2A5003, "reject_schema");
  MUTATE(HMX_C2_META_BIAS_LOADS, 1, "reject_bias_loads");
  MUTATE(HMX_C2_META_ADDRESS_GATE, 0x7, "reject_old_rev2_address_gate");
  MUTATE(HMX_C2_META_CLEANUP, 14008, "reject_cleanup");
  MUTATE(HMX_C2_META_FNV_ACT, 0x12345678, "reject_fnv_act");
  MUTATE(HMX_C2_META_FNV_WGT, 0x12345678, "reject_fnv_wgt");
  MUTATE(0, 0x12345678, "reject_generic_magic");
  MUTATE(4, 1, "reject_power");
  MUTATE(6, 1, "reject_lockb");
  MUTATE(7, 0, "reject_hmx_executed");
  MUTATE(8, 2, "reject_trials");
  c = hmx_c2_contract_check(m, HMX_C2_METADATA_LEN - 1, HMX_C2_Q, build_id);
  check(!c.all_ok, "reject_short_metadata");
  c = hmx_c2_contract_check(m, HMX_C2_METADATA_LEN, 7, build_id);
  check(!c.all_ok, "reject_wrong_requested_q");
#undef MUTATE

  nominal_slots(slots);
  hmx_c2_observe_host(slots, &o);
  check(o.payload_match_cells == 1024 && o.deadic_cells == 0 &&
            o.c1_cells == 0 && o.c2_nonzero_cells == 0 &&
            o.x_mismatch_cells == 0, "nominal_observation_all_match");
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_SUPPORTED,
        "classifier_nominal_supported");
  check(hmx_c2_classify_host(&o, 0) == HMX_C2_HOST_CLASS_CONTRACT_FAILED,
        "classifier_contract_failed_first");

  /* Revision 4 allowed set for decoded cell 260. In-set alternative is a
   * match; out-of-set neighbors stay unexplained. */
  nominal_slots(slots);
  slots[HMX_C2_CELL260_INDEX] = (int)HMX_C2_CELL260_ALLOWED_1;
  hmx_c2_observe_host(slots, &o);
  check(o.payload_match_cells == 1024 && o.unknown_cells == 0,
        "cell260_allowed_alternative_counts_as_match");
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_SUPPORTED,
        "cell260_allowed_alternative_supported");
  slots[HMX_C2_CELL260_INDEX] = (int)(HMX_C2_CELL260_ALLOWED_0 - 1);
  hmx_c2_observe_host(slots, &o);
  check(o.unknown_cells == 1, "cell260_0x27d4_is_unexplained");
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE,
        "cell260_0x27d4_is_inconclusive");
  slots[HMX_C2_CELL260_INDEX] = (int)(HMX_C2_CELL260_ALLOWED_1 + 1);
  hmx_c2_observe_host(slots, &o);
  check(o.unknown_cells == 1, "cell260_0x27d7_is_unexplained");
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE,
        "cell260_0x27d7_is_inconclusive");

  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    if (strong < 0 && hmx_c2_expected_p[i] != hmx_c2_expected_x[i] &&
        hmx_c2_expected_x[i] != 0) {
      strong = i;
    }
    if (hmx_c2_is_subnormal_fp16(hmx_c2_expected_p[i])) {
      if (sub0 < 0) sub0 = i;
      else if (sub1 < 0) sub1 = i;
    }
  }
  check(strong >= 0 && sub0 >= 0 && sub1 >= 0, "classifier_fixture_anchors");

  nominal_slots(slots);
  slots[0] = HMX_C2_SENTINEL_P;
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_COPY_NOT_EXECUTED,
        "classifier_dead_first");

  nominal_slots(slots);
  slots[HMX_B3_R2_CELLS] ^= 1;
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_STORE2_PATH_BROKEN,
        "classifier_x_broken");

  nominal_slots(slots);
  slots[0] = HMX_C2_SENTINEL_X;
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_C1_SIGNATURE,
        "classifier_c1");

  nominal_slots(slots);
  slots[strong] = (int)hmx_c2_expected_x[strong];
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_C2_SIGNATURE,
        "classifier_c2_nonzero");

  nominal_slots(slots);
  slots[0] = HMX_C2_SENTINEL_X;
  slots[strong] = (int)hmx_c2_expected_x[strong];
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_MIXED_SIGNATURE,
        "classifier_mixed");

  nominal_slots(slots);
  slots[sub0] = 0;
  slots[sub1] = 0;
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_SUBNORMAL_OR_ZERO_LOSS,
        "classifier_subnormal_zero");

  nominal_slots(slots);
  slots[0] = HMX_C2_SENTINEL_P;
  slots[HMX_B3_R2_CELLS] ^= 1;
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_COPY_NOT_EXECUTED,
        "classifier_dead_before_x");

  nominal_slots(slots);
  slots[0] = 0x3555;
  check(classify_slots(slots) == HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE,
        "classifier_unknown_inconclusive");

  check(hmx_c2_results_ok(slots, HMX_C2_RESULT_SLOTS), "results_ok_len_2048");
  slots[0] = 0x10000;
  check(!hmx_c2_results_ok(slots, HMX_C2_RESULT_SLOTS),
        "results_reject_gt_ffff");
  check(!hmx_c2_results_ok(slots, HMX_C2_RESULT_SLOTS - 1),
        "results_reject_short");

  printf("c2_host_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail) {
    printf("c2_host_selftest=FAIL\n");
    return 1;
  }
  printf("c2_host_selftest=PASS\n");
  return 0;
}
