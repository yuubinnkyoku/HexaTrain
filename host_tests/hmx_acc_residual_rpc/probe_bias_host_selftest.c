// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
// CPU-only selftest for bias-1 contract and G2/G3 classifier.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hmx_bias_host.h"

static int g_checks, g_fail;
static void check(int cond, const char *tag) {
  ++g_checks;
  if (!cond) { ++g_fail; printf("FAIL %s\n", tag); }
}

static int meta[HMX_BIAS_METADATA_LEN];
static int slots[HMX_BIAS_RESULT_SLOTS];

static void base_meta(unsigned build_id) {
  int si, sub, k;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_C2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_BIAS_TRIALS;
  meta[HMX_BIAS_META_BUILD_ID] = (int)build_id;
  meta[HMX_BIAS_META_BUILD_ID2] = (int)build_id;
  meta[HMX_BIAS_META_SCHEMA] = (int)HMX_BIAS_SCHEMA;
  meta[HMX_BIAS_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_BIAS_MODE, HMX_BIAS_Q);
  meta[HMX_BIAS_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_BIAS_META_VTCM_GUARD] = 3;
  meta[HMX_BIAS_META_L2_GUARD] = 3;
  meta[HMX_BIAS_META_UNTOUCHED] = 1;
  meta[HMX_BIAS_META_GUARD_ECHO_VTCM] = (int)HMX_BIAS_EXPECT_ECHO;
  meta[HMX_BIAS_META_GUARD_ECHO_L2] = (int)HMX_BIAS_EXPECT_ECHO;
  meta[HMX_BIAS_META_LOG0] = 0x46543001;
  meta[HMX_BIAS_META_LOG1] = 0x46543002;
  meta[HMX_BIAS_META_LOG2] = 0x46543003;
  meta[HMX_BIAS_META_LOG_LEN] = 3;
  meta[HMX_BIAS_META_BIAS_LOADS] = 2;
  meta[HMX_BIAS_META_RS_PAIR] = (int)HMX_BIAS_EXPECT_RS_PAIR;
  meta[HMX_BIAS_META_BIAS_SETS] = (int)HMX_BIAS_EXPECT_BIAS_SETS;
  meta[HMX_BIAS_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_BIAS_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_BIAS_META_RESTORE_PRE] = (int)0x8B88609Fu;
  meta[HMX_BIAS_META_RESTORE_POST] = (int)0x8B88609Fu;
  meta[HMX_BIAS_META_RESTORE_WGT] = (int)0x8B88609Fu;
  meta[HMX_BIAS_META_RESTORE_MATCH] = 1;
  meta[HMX_BIAS_META_TOTAL_SYNC] = HMX_BIAS_EXPECT_TOTAL_SYNC;
  meta[HMX_BIAS_META_SEED_COUNT] = HMX_BIAS_NSEEDS;
  meta[HMX_BIAS_META_INIT_SYNC] = HMX_BIAS_EXPECT_INIT_SYNC;
  for (si = 0; si < 8; ++si) {
    meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_LO] =
        (int)(unsigned)HMX_BIAS_SEEDS[si];
    meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_HI] =
        (int)(unsigned)(HMX_BIAS_SEEDS[si] >> 32);
    meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_ECHO_VTCM] =
        (int)HMX_BIAS_EXPECT_ECHO;
    meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_ECHO_L2] =
        (int)HMX_BIAS_EXPECT_ECHO;
    for (sub = 0; sub < 4; ++sub) {
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_TOTAL)] =
          (int)HMX_BIAS_EXPECT_COUNTS_TOTAL[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_PLAIN)] =
          (int)HMX_BIAS_EXPECT_COUNTS_PLAIN[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_B3)] =
          (int)HMX_BIAS_EXPECT_COUNTS_B3[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_RECON_LOOPS)] =
          HMX_BIAS_EXPECT_RECON_LOOPS[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_RECON_VECTORS)] =
          HMX_BIAS_EXPECT_RECON_VECTORS[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_MID_TILES)] =
          HMX_BIAS_EXPECT_MID_TILES[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_MID_VECTORS)] =
          HMX_BIAS_EXPECT_MID_VECTORS[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_PRO_TILES)] =
          HMX_BIAS_EXPECT_PRO_TILES[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_PRO_VECTORS)] =
          HMX_BIAS_EXPECT_PRO_VECTORS[sub];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_SYNC)] =
          HMX_BIAS_EXPECT_SYNC[sub];
      for (k = 0; k < 4; ++k)
        meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_AHI + k)] =
            (int)hmx_bias_fnv[si][sub][k];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_PLAIN_ACT)] =
          (int)hmx_bias_fnv[si][sub][0];
      meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_PLAIN_WGT)] =
          (int)hmx_bias_fnv[si][sub][2];
    }
  }
}

static void fill_base(void) {
  int si, sub, vi, i;
  for (si = 0; si < 8; ++si) {
    for (sub = 0; sub < 4; ++sub) {
      int n = HMX_RS_CELLS[sub];
      for (vi = 0; vi < 2; ++vi) {
        int base = si * HMX_RS_TOTAL_SLOTS + hmx_rs_slot_base(sub, vi);
        int pb = si * HMX_BIAS_POLICY_SLOTS / 8 +
                 HMX_RS_POLICY_BASE[sub] + vi * n;
        for (i = 0; i < n; ++i) {
          slots[base + i] = (int)hmx_bias_expected_pos[pb + i];
          slots[base + n + i] = (int)hmx_bias_expected_neg[pb + i];
          slots[base + 2 * n + i] = (int)hmx_bias_expected_recon[pb + i];
        }
      }
    }
  }
}

static const char *label_now(void) {
  hmx_bias_contract_t c = hmx_bias_contract_check(
      meta, HMX_BIAS_METADATA_LEN, HMX_BIAS_Q, 0x0C2A600Au,
      &hmx_bias_fnv[0][0][0]);
  hmx_bias_observation_t o;
  if (!c.all_ok) return "B3_R2_BIAS_CONTRACT_FAILED";
  hmx_bias_observe_host(slots, &o);
  return hmx_bias_class_from_observation(&c, &o);
}

int main(void) {
  const unsigned build_id = 0x0C2A600Au;
  hmx_bias_contract_t c;
  hmx_bias_observation_t o;
  int t[HMX_BIAS_METADATA_LEN];
  int i;

  base_meta(build_id);
  c = hmx_bias_contract_check(meta, HMX_BIAS_METADATA_LEN, 6, build_id,
                              &hmx_bias_fnv[0][0][0]);
  check(c.all_ok, "nominal_contract_pass");
  check(HMX_BIAS_RESULT_SLOTS == 344064 &&
        HMX_BIAS_METADATA_LEN == 688, "shape_344064_688");
  check(HMX_BIAS_SCHEMA == 0x0C2A500Du && HMX_BIAS_NSEEDS == 8,
        "schema_nseeds");
  check(HMX_BIAS_EXPECT_SYNC[1] == 78 &&
        HMX_BIAS_EXPECT_TOTAL_SYNC == 890, "sync_78_total890");

#define MUT(idx, val, tag) do { \
    memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
    c = hmx_bias_contract_check(t, HMX_BIAS_METADATA_LEN, 6, build_id, \
                                &hmx_bias_fnv[0][0][0]); \
    check(!c.all_ok, (tag)); \
  } while (0)
  MUT(HMX_BIAS_META_TOTAL_SYNC, 889, "reject_total_sync");
  MUT(HMX_BIAS_META_INIT_SYNC, 1, "reject_init_sync");
  MUT(HMX_BIAS_SUB_META(3, 1, HMX_BIAS_SUB_SYNC), 77, "reject_s1_sync");
  MUT(HMX_BIAS_SUB_META(2, 0, HMX_BIAS_SUB_FNV_ALO), 0, "reject_seed2_fnv");
  MUT(HMX_BIAS_SEED_BASE + 4 * 80 + HMX_BIAS_SEED_ECHO_L2, 0, "reject_seed_echo");
  MUT(HMX_BIAS_META_VTCM_GUARD, 0, "reject_guard");
  MUT(HMX_BIAS_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_BIAS_META_SCHEMA, 0x0C2A500C, "reject_schema");
  MUT(HMX_BIAS_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_BIAS_MODE, 7), "reject_q7");

  fill_base();
  check(strcmp(label_now(), "B3_R2_BIAS_WITHIN_PREREG_BAND") == 0,
        "base_within_band");
  hmx_bias_observe_host(slots, &o);
  check(o.out_of_set_cells == 0, "base_g2_clean");
  check(o.g3_fail_count == 0, "base_g3_clean");

  /* G2: outside one cell's ±1 recon band -> CELL_OUT_OF_SET. */
  fill_base();
  {
    int pb = 0;
    int base = hmx_rs_slot_base(0, 1) + 2 * 1024;
    unsigned hi = hmx_bias_allowed_recon_high[pb];
    slots[base] = (int)(hi + 1);
    check(strcmp(label_now(), "B3_R2_BIAS_CELL_OUT_OF_SET") == 0,
          "g2_out_of_set_label");
  }

  /* G3: force all B3 seed0 S0 recon to the low allowed value -> mean≠0. */
  fill_base();
  {
    int base = hmx_rs_slot_base(0, 1);
    for (i = 0; i < 1024; ++i)
      slots[base + 2 * 1024 + i] =
          (int)(hmx_bias_allowed_recon_low[i] - 1);
    check(strcmp(label_now(), "B3_R2_BIAS_CELL_OUT_OF_SET") == 0,
          "g2_still_first");
  }

  /* Contract fail overrides all. */
  memcpy(t, meta, sizeof(t));
  t[HMX_BIAS_META_TOTAL_SYNC] = 889;
  c = hmx_bias_contract_check(t, HMX_BIAS_METADATA_LEN, 6, build_id,
                              &hmx_bias_fnv[0][0][0]);
  {
    hmx_bias_observation_t z;
    memset(&z, 0, sizeof(z));
    check(strcmp(hmx_bias_class_from_observation(&c, &z),
                 "B3_R2_BIAS_CONTRACT_FAILED") == 0, "contract_fail_class");
  }
  /* Synthetic g3 failure returns OUT_OF_BAND. */
  {
    hmx_bias_observation_t g;
    memset(&g, 0, sizeof(g));
    g.g3_fail_count = 1;
    check(strcmp(hmx_bias_class_from_observation(&c, &g),
                 "B3_R2_BIAS_CONTRACT_FAILED") == 0, "contract_beats_g3");
    c.all_ok = 1;
    check(strcmp(hmx_bias_class_from_observation(&c, &g),
                 "B3_R2_BIAS_OUT_OF_BAND") == 0, "g3_out_of_band_class");
  }

  printf("bias_host_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail) { printf("bias_host_selftest=FAIL\n"); return 1; }
  printf("bias_host_selftest=PASS\n");
  return 0;
}
