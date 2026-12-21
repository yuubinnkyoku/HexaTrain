// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// CPU-only self-test for the Mode 50 realshape contract and per-sub classifier.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hmx_rs_host.h"

static int g_checks, g_fail;
static void check(int cond, const char *tag) {
  ++g_checks;
  if (!cond) { ++g_fail; printf("FAIL %s\n", tag); }
}

static int meta[HMX_RS_METADATA_LEN];
static int slots[HMX_RS_TOTAL_SLOTS];

static void base_meta(unsigned build_id) {
  int s, j;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_C2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_RS_TRIALS;
  meta[HMX_RS_META_BUILD_ID] = (int)build_id;
  meta[HMX_RS_META_BUILD_ID2] = (int)build_id;
  meta[HMX_RS_META_SCHEMA] = (int)HMX_RS_SCHEMA;
  meta[HMX_RS_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_RS_MODE, HMX_RS_Q);
  meta[HMX_RS_META_SENTINEL_HITS] = 0;
  meta[HMX_RS_META_FAILURE] = 0;
  meta[HMX_RS_META_FIRST_BAD] = 0;
  meta[HMX_RS_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_RS_META_CLEANUP] = 0;
  meta[HMX_RS_META_VTCM_GUARD] = 3;
  meta[HMX_RS_META_L2_GUARD] = 3;
  meta[HMX_RS_META_UNTOUCHED] = 1;
  meta[HMX_RS_META_GUARD_ECHO_VTCM] = (int)HMX_C2_GUARD_ECHO_EXPECTED;
  meta[HMX_RS_META_GUARD_ECHO_L2] = (int)HMX_C2_GUARD_ECHO_EXPECTED;
  meta[HMX_RS_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  meta[HMX_RS_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  meta[HMX_RS_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  meta[HMX_RS_META_LOG_LEN] = 3;
  meta[HMX_RS_META_BIAS_LOADS] = HMX_RS_EXPECT_BIAS_LOADS;
  meta[HMX_RS_META_RS_PAIR] = (int)HMX_RS_EXPECT_RS_PAIR;
  meta[HMX_RS_META_BIAS_SETS] = (int)HMX_RS_EXPECT_BIAS_SETS;
  meta[HMX_RS_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_RS_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_RS_META_RESTORE_PRE] = (int)0x8B88609Fu;
  meta[HMX_RS_META_RESTORE_POST] = (int)0x8B88609Fu;
  meta[HMX_RS_META_RESTORE_WGT] = (int)0x8B88609Fu;
  meta[HMX_RS_META_RESTORE_MATCH] = 1;
  meta[HMX_RS_META_TOTAL_SYNC] = HMX_RS_EXPECT_TOTAL_SYNC;
  for (s = 0; s < 4; ++s) {
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_COUNTS_TOTAL)] =
        (int)HMX_RS_EXPECT_COUNTS_TOTAL[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_COUNTS_PLAIN)] =
        (int)HMX_RS_EXPECT_COUNTS_PLAIN[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_COUNTS_B3)] =
        (int)HMX_RS_EXPECT_COUNTS_B3[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_RECON_LOOPS)] =
        HMX_RS_EXPECT_RECON_LOOPS[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_RECON_VECTORS)] =
        HMX_RS_EXPECT_RECON_VECTORS[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_MID_TILES)] = HMX_RS_EXPECT_MID_TILES[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_MID_VECTORS)] = HMX_RS_EXPECT_MID_VECTORS[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_PRO_TILES)] = HMX_RS_EXPECT_PRO_TILES[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_PRO_VECTORS)] = HMX_RS_EXPECT_PRO_VECTORS[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_SYNC)] = HMX_RS_EXPECT_SYNC[s];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_AHI)] = (int)HMX_RS_EXPECT_FNV[s][0];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_ALO)] = (int)HMX_RS_EXPECT_FNV[s][1];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WHI)] = (int)HMX_RS_EXPECT_FNV[s][2];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WLO)] = (int)HMX_RS_EXPECT_FNV[s][3];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_PLAIN_ACT)] = (int)HMX_RS_EXPECT_FNV[s][0];
    meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_PLAIN_WGT)] = (int)HMX_RS_EXPECT_FNV[s][2];
    (void)j;
  }
}

static void fill_base(void) {
  int s, v, i;
  for (s = 0; s < 4; ++s) {
    const int n = HMX_RS_CELLS[s];
    for (v = 0; v < 2; ++v) {
      const int base = hmx_rs_slot_base(s, v);
      const int pb = HMX_RS_POLICY_BASE[s] + v * n;
      for (i = 0; i < n; ++i) {
        slots[base + i] = (int)hmx_rs_expected_pos[pb + i];
        slots[base + n + i] = (int)hmx_rs_expected_neg[pb + i];
        slots[base + 2 * n + i] = (int)hmx_rs_expected_recon[pb + i];
      }
    }
  }
}

static const char *label_now(void) {
  hmx_rs_contract_t c = hmx_rs_contract_check(
      meta, HMX_RS_METADATA_LEN, HMX_RS_Q, 0x0C2A6009u);
  hmx_rs_observation_t o;
  if (!c.all_ok) return hmx_rs_contract_failure_class(&c);
  hmx_rs_observe_host(slots, &o);
  return hmx_rs_class_from_observation(&c, &o);
}

int main(void) {
  const unsigned build_id = 0x0C2A6009u;
  hmx_rs_contract_t c;
  hmx_rs_observation_t o;
  int t[HMX_RS_METADATA_LEN];
  int s, i, pb, n;

  base_meta(build_id);
  c = hmx_rs_contract_check(meta, HMX_RS_METADATA_LEN, HMX_RS_Q, build_id);
  check(c.all_ok, "nominal_contract_pass");
  check(strcmp(c.first_bad, "ok") == 0, "nominal_first_bad_ok");
  check(HMX_RS_TOTAL_SLOTS == 43008 && HMX_RS_METADATA_LEN == 112,
        "shape_43008_112");
  check(HMX_RS_SCHEMA == 0x0C2A500Cu && HMX_RS_MODE == 50, "schema_mode");
  check(HMX_RS_EXPECT_SYNC[1] == 78 && HMX_RS_EXPECT_TOTAL_SYNC == 114,
        "guard_protocol_sync78_total114");

#define MUT(idx, val, tag) do { \
    memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
    c = hmx_rs_contract_check(t, HMX_RS_METADATA_LEN, HMX_RS_Q, build_id); \
    check(!c.all_ok, (tag)); \
  } while (0)
  MUT(HMX_RS_META_TOTAL_SYNC, 113, "reject_total_sync");
  MUT(HMX_RS_SUB_META(1, HMX_RS_SUB_MID_TILES), 23, "reject_sub1_stream");
  MUT(HMX_RS_SUB_META(2, HMX_RS_SUB_COUNTS_TOTAL), 0, "reject_sub2_counts");
  MUT(HMX_RS_SUB_META(3, HMX_RS_SUB_FNV_ALO), 0, "reject_sub3_fnv");
  MUT(HMX_RS_META_SENTINEL_HITS, 1, "reject_sentinel");
  MUT(HMX_RS_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_RS_META_LOG1, 0, "reject_operand_log");
  MUT(HMX_RS_META_CLEANUP, 1, "reject_cleanup");
  MUT(HMX_RS_META_SCHEMA, 0x0C2A500A, "reject_schema");
  MUT(HMX_RS_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_RS_MODE, 7), "reject_q7");

  /* Mutation attribution: sub1 stream count category is supply blocked. */
  memcpy(t, meta, sizeof(t));
  t[HMX_RS_SUB_META(1, HMX_RS_SUB_MID_TILES)] = 0;
  c = hmx_rs_contract_check(t, HMX_RS_METADATA_LEN, HMX_RS_Q, build_id);
  check(c.first_bad_sub == 1 && strcmp(c.first_bad, "stream_counts") == 0,
        "sub1_stream_attribution");
  check(strcmp(hmx_rs_contract_failure_class(&c),
               "B3_R2_REALSHAPE_OPERAND_SUPPLY_BLOCKED") == 0,
        "sub1_stream_class");

  fill_base();
  c = hmx_rs_contract_check(meta, HMX_RS_METADATA_LEN, HMX_RS_Q, build_id);
  hmx_rs_observe_host(slots, &o);
  check(strcmp(hmx_rs_class_from_observation(&c, &o),
               "B3_R2_REALSHAPE_SUPPORTED") == 0, "base_supported");
  for (s = 0; s < 4; ++s) {
    check(o.sub[s].boundary_out_of_set_cells == 0 &&
          o.sub[s].nonboundary_bad_cells == 0 &&
          o.sub[s].both_nonzero_cells == 0, "base_sub_clean");
  }

  /* One registered boundary alt is in-set (S0 plain cell260). */
  fill_base();
  pb = HMX_RS_POLICY_BASE[0];
  slots[hmx_rs_slot_base(0, 0) + 260] = hmx_rs_allowed_pos_alt[pb + 260];
  slots[hmx_rs_slot_base(0, 0) + 2048 + 260] =
      hmx_rs_allowed_recon_alt[pb + 260];
  check(strcmp(label_now(), "B3_R2_REALSHAPE_SUPPORTED") == 0,
        "in_set_alt_supported");

  /* Out-of-set boundary. */
  fill_base();
  n = HMX_RS_CELLS[0];
  for (i = 0; i < n; ++i) if (hmx_rs_boundary_mask[pb + i]) break;
  slots[hmx_rs_slot_base(0, 0) + i] = 0xFFFF;
  check(strcmp(label_now(), "B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET") == 0,
        "boundary_out_of_set_label");

  /* Non-boundary strict mismatch. */
  fill_base();
  for (i = 0; i < n; ++i)
    if (!hmx_rs_boundary_mask[pb + i] &&
        !hmx_rs_is_subnormal_recon(hmx_rs_expected_recon[pb + i])) break;
  slots[hmx_rs_slot_base(0, 0) + i] = 0xFFFF;
  check(strcmp(label_now(), "B3_R2_REALSHAPE_NUMERICAL_BLOCKED") == 0,
        "nonboundary_numeric_label");

  /* Designated subnormal-only mismatch. */
  fill_base();
  for (i = 0; i < n; ++i)
    if (hmx_rs_is_subnormal_recon(hmx_rs_expected_recon[pb + i])) break;
  slots[hmx_rs_slot_base(0, 0) + 2 * n + i] = 0;
  check(strcmp(label_now(), "B3_R2_REALSHAPE_HVX_SUB_FTZ_OBSERVED") == 0,
        "subnormal_only_label");

  /* Both halves nonzero -> layout class takes precedence. */
  fill_base();
  slots[hmx_rs_slot_base(2, 0) + 500] = 0x4000;
  slots[hmx_rs_slot_base(2, 0) + HMX_RS_CELLS[2] + 500] = 0x4000;
  check(strcmp(label_now(), "B3_R2_REALSHAPE_LAYOUT_OR_RESOURCE_BLOCKED") == 0,
        "layout_label");

  fill_base();
  check(hmx_rs_results_ok(slots, HMX_RS_TOTAL_SLOTS), "results_ok");
  check(!hmx_rs_results_ok(slots, HMX_RS_TOTAL_SLOTS - 1), "reject_short");
  slots[0] = 0x10000;
  check(!hmx_rs_results_ok(slots, HMX_RS_TOTAL_SLOTS), "reject_gt_ffff");

  printf("rs_host_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail) { printf("rs_host_selftest=FAIL\n"); return 1; }
  printf("rs_host_selftest=PASS\n");
  return 0;
}
