// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// CPU-only self-test for the Mode 49 full-tile contract and classifier.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hmx_ft_host.h"

static int g_checks;
static int g_fail;
static void check(int c, const char *tag) {
  g_checks++;
  if (!c) { g_fail++; printf("FAIL %s\n", tag); }
}

static int slots[HMX_FT_RESULT_SLOTS];
static int meta[HMX_FT_METADATA_LEN];

static void base_meta(unsigned build_id) {
  memset(meta, 0, sizeof(meta));
  meta[0] = HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_C2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_FT_TRIALS;
  meta[HMX_FT_META_BUILD_ID] = (int)build_id;
  meta[HMX_FT_META_BUILD_ID2] = (int)build_id;
  meta[HMX_FT_META_SCHEMA] = (int)HMX_FT_SCHEMA;
  meta[HMX_FT_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_FT_MODE, HMX_FT_Q);
  meta[HMX_FT_META_COUNTS_TOTAL] = (int)HMX_FT_COUNTS_TOTAL_EXPECT;
  meta[HMX_FT_META_COUNTS_P] = (int)HMX_FT_COUNTS_P_EXPECT;
  meta[HMX_FT_META_COUNTS_B] = (int)HMX_FT_COUNTS_B_EXPECT;
  meta[HMX_FT_META_RECON_LOOPS] = 2;
  meta[HMX_FT_META_RECON_VECTORS] = 32;
  meta[HMX_FT_META_BIAS_LOADS] = 2;
  meta[HMX_FT_META_RS_PAIR] = (int)HMX_FT_RS_PAIR_EXPECT;
  meta[HMX_FT_META_BIAS_SETS] = (int)HMX_FT_BIAS_SETS_EXPECT;
  meta[HMX_FT_META_BIAS0_ADDR] = HMX_FT_BIAS0_OFFSET;
  meta[HMX_FT_META_BIAS1_ADDR] = HMX_FT_BIAS1_OFFSET;
  meta[HMX_FT_META_VTCM_GUARD] = 3;
  meta[HMX_FT_META_L2_GUARD] = 3;
  meta[HMX_FT_META_UNTOUCHED] = 1;
  meta[HMX_FT_META_SENTINEL_HITS] = 0;
  meta[HMX_FT_META_FAILURE] = HMX_FT_FAIL_NONE;
  meta[HMX_FT_META_FIRST_BAD] = 0;
  meta[HMX_FT_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_FT_META_CLEANUP] = 0;
  meta[HMX_FT_META_GUARD_ECHO_VTCM] = (int)HMX_C2_GUARD_ECHO_EXPECTED;
  meta[HMX_FT_META_GUARD_ECHO_L2] = (int)HMX_C2_GUARD_ECHO_EXPECTED;
  meta[HMX_FT_META_LOG0] = (int)HMX_FT_OPERAND_LOG_AHI_WHI;
  meta[HMX_FT_META_LOG1] = (int)HMX_FT_OPERAND_LOG_AHI_WLO;
  meta[HMX_FT_META_LOG2] = (int)HMX_FT_OPERAND_LOG_ALO_WHI;
  meta[HMX_FT_META_LOG_LEN] = 3;
  meta[HMX_FT_META_RESTORE_FNV_PRE] = (int)HMX_FT_FNV_WHI;
  meta[HMX_FT_META_RESTORE_FNV_POST] = (int)HMX_FT_FNV_WHI;
  meta[HMX_FT_META_RESTORE_WGT_FNV] = (int)HMX_FT_FNV_WHI;
  meta[HMX_FT_META_RESTORE_MATCH] = 1;
  meta[HMX_FT_META_MIDKERNEL_TILES] = 3;
  meta[HMX_FT_META_MIDKERNEL_VECTORS] = 48;
  meta[HMX_FT_META_PROLOGUE_TILES] = 5;
  meta[HMX_FT_META_PROLOGUE_VECTORS] = 80;
  meta[HMX_FT_META_FNV_P_ACT] = (int)HMX_FT_FNV_P_ACT;
  meta[HMX_FT_META_FNV_P_WGT] = (int)HMX_FT_FNV_P_WGT;
  meta[HMX_FT_META_FNV_AHI] = (int)HMX_FT_FNV_AHI;
  meta[HMX_FT_META_FNV_ALO] = (int)HMX_FT_FNV_ALO;
  meta[HMX_FT_META_FNV_WHI] = (int)HMX_FT_FNV_WHI;
  meta[HMX_FT_META_FNV_WLO] = (int)HMX_FT_FNV_WLO;
  meta[HMX_FT_META_SYNC_COUNT] = HMX_FT_EXPECTED_SYNC_COUNT;
}

static void fill_base(void) {
  int sub, i;
  for (sub = 0; sub < 2; ++sub) {
    int b = sub * HMX_FT_SLOTS_PER_SUBCASE;
    for (i = 0; i < HMX_FT_CELLS; ++i) {
      slots[b + HMX_FT_RES_POS + i] = hmx_ft_expected_pos[sub][i];
      slots[b + HMX_FT_RES_NEG + i] = hmx_ft_expected_neg[sub][i];
      slots[b + HMX_FT_RES_RECON + i] = hmx_ft_expected_recon[sub][i];
    }
  }
}

static const char *label_now(void) {
  hmx_ft_contract_t c = hmx_ft_contract_check(
      meta, HMX_FT_METADATA_LEN, HMX_FT_Q, 0x0C2A6007u);
  hmx_ft_observation_t o;
  if (!c.all_ok) return hmx_ft_contract_failure_class(&c);
  hmx_ft_observe_host(slots, &o);
  return hmx_ft_class_from_observation(&c, &o);
}

int main(void) {
  const unsigned build_id = 0x0C2A6007u;
  hmx_ft_contract_t c;
  int t[HMX_FT_METADATA_LEN];
  int i;

  base_meta(build_id);
  c = hmx_ft_contract_check(meta, HMX_FT_METADATA_LEN, HMX_FT_Q, build_id);
  check(c.all_ok, "nominal_contract_pass");
  check(strcmp(c.first_bad, "ok") == 0, "nominal_first_bad_ok");
  check(HMX_FT_RESULT_SLOTS == 6144 && HMX_FT_METADATA_LEN == 56,
        "shape_6144_56");
  check(HMX_FT_SCHEMA == 0x0C2A500Au && HMX_FT_MODE == 49, "schema_mode");
  check(HMX_FT_BOUNDARY_COUNT_P == 423 &&
        HMX_FT_BOUNDARY_COUNT_B == 523, "boundary_counts");

  memcpy(t, meta, sizeof(t));
  t[HMX_FT_META_GUARD_ECHO_VTCM] = 0;
  t[HMX_FT_META_GUARD_ECHO_L2] = 0;
  c = hmx_ft_contract_check(t, HMX_FT_METADATA_LEN, HMX_FT_Q, build_id);
  check(c.all_ok, "echo_is_not_a_gate");

#define MUT(idx, val, tag) do { \
    memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
    c = hmx_ft_contract_check(t, HMX_FT_METADATA_LEN, HMX_FT_Q, build_id); \
    check(!c.all_ok, (tag)); \
  } while (0)
  MUT(HMX_FT_META_COUNTS_TOTAL, 0, "reject_total_counts");
  MUT(HMX_FT_META_COUNTS_P, 0, "reject_p_counts");
  MUT(HMX_FT_META_COUNTS_B, 0, "reject_b_counts");
  MUT(HMX_FT_META_RS_PAIR, 0, "reject_rs");
  MUT(HMX_FT_META_VTCM_GUARD, 0, "reject_vtcm_guard");
  MUT(HMX_FT_META_UNTOUCHED, 0, "reject_untouched");
  MUT(HMX_FT_META_SENTINEL_HITS, 1, "reject_sentinel");
  MUT(HMX_FT_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_FT_META_LOG1, 0, "reject_operand_log");
  MUT(HMX_FT_META_RESTORE_FNV_PRE, 0, "reject_restore_fnv");
  MUT(HMX_FT_META_MIDKERNEL_TILES, 2, "reject_midkernel_tiles");
  MUT(HMX_FT_META_FNV_AHI, 0, "reject_ahi_fnv");
  MUT(HMX_FT_META_SYNC_COUNT, HMX_FT_EXPECTED_SYNC_COUNT - 1,
      "reject_sync_count");
  MUT(HMX_FT_META_SCHEMA, 0x0C2A5008u, "reject_schema");
  MUT(HMX_FT_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_FT_MODE, 7), "reject_q7");
  MUT(HMX_FT_META_CLEANUP, 1, "reject_cleanup");
  MUT(HMX_FT_META_FAILURE, HMX_FT_FAIL_RESTORE, "reject_failure");

  fill_base();
  check(strcmp(label_now(), "B3_R2_FULL_TILE_SUPPORTED") == 0,
        "base_exact_observation_supported");

  /* one allowed +1 ULP boundary candidate is in-set */
  fill_base();
  {
    int i0 = -1;
    for (i = 0; i < HMX_FT_CELLS; ++i)
      if (hmx_ft_boundary_mask[0][i]) { i0 = i; break; }
    check(i0 >= 0, "boundary_cell_exists");
    slots[HMX_FT_RES_POS + i0] = hmx_ft_allowed_pos_alt[0][i0];
    slots[HMX_FT_RES_RECON + i0] = hmx_ft_allowed_recon_alt[0][i0];
    check(strcmp(label_now(), "B3_R2_FULL_TILE_SUPPORTED") == 0,
          "in_set_alt_supported");
  }

  /* boundary cell outside allowed set */
  fill_base();
  {
    int i0 = -1;
    for (i = 0; i < HMX_FT_CELLS; ++i)
      if (hmx_ft_boundary_mask[0][i]) { i0 = i; break; }
    slots[HMX_FT_RES_POS + i0] = 0xFFFF;
    check(strcmp(label_now(), "B3_R2_BOUNDARY_DEVIATION_OUT_OF_SET") == 0,
          "boundary_out_of_set_class");
  }

  /* non-boundary strict mismatch */
  fill_base();
  {
    int i0 = -1;
    for (i = 0; i < HMX_FT_CELLS; ++i)
      if (!hmx_ft_boundary_mask[0][i]) { i0 = i; break; }
    slots[HMX_FT_RES_POS + i0] = 0xFFFF;
    check(strcmp(label_now(), "B3_R2_NUMERICAL_BLOCKED") == 0,
          "nonboundary_mismatch_blocked");
  }

  /* both halves nonzero -> layout/resource blocked (checked before sets) */
  fill_base();
  slots[HMX_FT_RES_POS + 500] = 0x4000;
  slots[HMX_FT_RES_NEG + 500] = 0x4000;
  check(strcmp(label_now(), "B3_R2_LAYOUT_OR_RESOURCE_BLOCKED") == 0,
        "both_nonzero_layout_blocked");

  /* only the designated two subnormal cells bad -> HVX subnormal class */
  fill_base();
  slots[HMX_FT_RES_RECON + 3 * 32 + 30] = 0;
  slots[HMX_FT_RES_RECON + 3 * 32 + 31] = 0;
  check(strcmp(label_now(), "B3_R2_HVX_SUB_FTZ_OBSERVED") == 0,
        "subnormal_only_ftz_class");

  /* mapping of the contract failure detail to the old terminal classes */
  {
    hmx_ft_contract_t x;
    memset(&x, 0, sizeof(x));
    x.first_bad = "operand_log";
    check(strcmp(hmx_ft_contract_failure_class(&x),
                 "B3_R2_OPERAND_SUPPLY_BLOCKED") == 0,
          "supply_blocked_mapping");
    x.first_bad = "sync_count";
    check(strcmp(hmx_ft_contract_failure_class(&x),
                 "B3_R2_SYNC_UNPROVEN") == 0, "sync_unproven_mapping");
  }

  fill_base();
  check(hmx_ft_results_ok(slots, HMX_FT_RESULT_SLOTS), "results_ok");
  check(!hmx_ft_results_ok(slots, HMX_FT_RESULT_SLOTS - 1),
        "reject_short_results");
  slots[0] = 0x10000;
  check(!hmx_ft_results_ok(slots, HMX_FT_RESULT_SLOTS),
        "reject_gt_ffff_results");

  printf("ft_host_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail) { printf("ft_host_selftest=FAIL\n"); return 1; }
  printf("ft_host_selftest=PASS\n");
  return 0;
}
