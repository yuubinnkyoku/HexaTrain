// SPDX-License-Identifier: Apache-2.0
// CPU-only selftest for the ts-1 contract, count tables and result range.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hmx_ts1_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("FAIL %s\n", tag); }
}

static int meta[HMX_TS1_METADATA_LEN];
static int slots[HMX_TS1_RESULT_INTS];

static void fill_meta(unsigned build) {
  int i, k;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_C2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_TS1_TRIALS;
  meta[HMX_TS1_META_BUILD_ID] = (int)build;
  meta[HMX_TS1_META_BUILD_ID2] = (int)build;
  meta[HMX_TS1_META_SCHEMA] = (int)HMX_TS1_SCHEMA;
  meta[HMX_TS1_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_TS1_MODE, HMX_TS1_Q);
  meta[HMX_TS1_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_TS1_META_VTCM_GUARD] = 3;
  meta[HMX_TS1_META_L2_GUARD] = 3;
  meta[HMX_TS1_META_UNTOUCHED] = 1;
  meta[HMX_TS1_META_GUARD_ECHO_VTCM] = (int)HMX_TS1_EXPECT_ECHO;
  meta[HMX_TS1_META_GUARD_ECHO_L2] = (int)HMX_TS1_EXPECT_ECHO;
  meta[HMX_TS1_META_LOG0] = 0x46543001;
  meta[HMX_TS1_META_LOG1] = 0x46543002;
  meta[HMX_TS1_META_LOG2] = 0x46543003;
  meta[HMX_TS1_META_LOG_LEN] = 3;
  meta[HMX_TS1_META_BIAS_LOADS] = HMX_TS1_EXPECT_BIAS_LOADS;
  meta[HMX_TS1_META_RS_PAIR] = (int)HMX_TS1_EXPECT_RS_PAIR;
  meta[HMX_TS1_META_BIAS_SETS] = (int)HMX_TS1_EXPECT_BIAS_SETS;
  meta[HMX_TS1_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_TS1_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_TS1_META_RESTORE_PRE] = (int)0xD237A362u;
  meta[HMX_TS1_META_RESTORE_POST] = (int)0xD237A362u;
  meta[HMX_TS1_META_RESTORE_WGT] = (int)0xD237A362u;
  meta[HMX_TS1_META_RESTORE_MATCH] = 1;
  meta[HMX_TS1_META_TOTAL_SYNC] = HMX_TS1_EXPECT_TOTAL_SYNC;
  meta[HMX_TS1_META_INIT_SYNC] = HMX_TS1_EXPECT_INIT_SYNC;
  meta[HMX_TS1_META_ITERS] = HMX_TS1_STEPS;
  meta[HMX_TS1_META_COMPLETED_ITERS] = HMX_TS1_STEPS;
  meta[HMX_TS1_META_GATE_POINTS] = HMX_TS1_STEPS;
  for (i = 0; i < 13; ++i) {
    meta[HMX_TS1_META_CUM_P_BASE + i] = HMX_TS1_EXPECT_CUM_P[i];
    meta[HMX_TS1_META_CUM_B_BASE + i] = HMX_TS1_EXPECT_CUM_B[i];
  }
  for (k = 0; k < HMX_TS1_STEPS; ++k) {
    for (i = 0; i < 13; ++i) {
      meta[HMX_TS1_META_STEP_P_BASE + k * HMX_TS1_META_STEP_STRIDE + i] =
          HMX_TS1_EXPECT_STEP_P[i];
      meta[HMX_TS1_META_STEP_B_BASE + k * HMX_TS1_META_STEP_STRIDE + i] =
          HMX_TS1_EXPECT_STEP_B[i];
    }
  }
  for (i = 0; i < HMX_TS1_RESULT_INTS; ++i) slots[i] = 0;
}

int main(void) {
  const unsigned build = 0x0C2A6011u;
  hmx_ts1_contract_t c;
  int t[HMX_TS1_METADATA_LEN];
  int b = HMX_TS1_META_CUM_P_BASE;
  int k = 7;
  fill_meta(build);
  c = hmx_ts1_contract_check(meta, HMX_TS1_METADATA_LEN, 6, build);
  ck(c.all_ok, "nominal_contract_pass");
  ck(HMX_TS1_RESULT_INTS == 73728 && HMX_TS1_METADATA_LEN == 1024,
     "shape_73728_1024");
  ck(HMX_TS1_CELLS == 1024 && HMX_TS1_STEPS == 24, "cells1024_steps24");
  ck(HMX_TS1_EXPECT_MMA == 3888 && HMX_TS1_EXPECT_CVT == 3168 &&
     HMX_TS1_EXPECT_SYNC == 10944 && HMX_TS1_EXPECT_TOTAL_SYNC == 10946,
     "counter_expectations");
  ck(hmx_ts1_results_ok(slots, HMX_TS1_RESULT_INTS), "results_range_ok");
  slots[0] = -1;
  ck(!hmx_ts1_results_ok(slots, HMX_TS1_RESULT_INTS), "results_range_reject");
  fill_meta(build);

#define MUT(idx, val, tag) do { memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
  c = hmx_ts1_contract_check(t, HMX_TS1_METADATA_LEN, 6, build); \
  ck(!c.all_ok, tag); } while (0)
  MUT(HMX_TS1_META_SCHEMA, 0, "reject_schema");
  MUT(HMX_TS1_META_TOTAL_SYNC, 10945, "reject_total_sync");
  MUT(b + HMX_TS1_V_SYNC, 2735, "reject_cum_p_sync");
  MUT(HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MMA, 3047, "reject_cum_b_mma");
  MUT(HMX_TS1_META_STEP_P_BASE + k * HMX_TS1_META_STEP_STRIDE +
      HMX_TS1_V_MMA, 36, "reject_step_p_mma");
  MUT(HMX_TS1_META_STEP_B_BASE + k * HMX_TS1_META_STEP_STRIDE +
      HMX_TS1_V_SYNC, 341, "reject_step_b_sync");
  MUT(HMX_TS1_META_STEP_B_BASE + 23 * HMX_TS1_META_STEP_STRIDE +
      HMX_TS1_V_MMA_B3, 104, "reject_step_b_last_b3");
  MUT(HMX_TS1_META_RS_PAIR, 0, "reject_rs_pair");
  MUT(HMX_TS1_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_TS1_META_VTCM_GUARD, 0, "reject_guard");
  MUT(HMX_TS1_META_ITERS, 23, "reject_iters");
  MUT(HMX_TS1_META_GATE_POINTS, 23, "reject_gate_points");
  MUT(HMX_TS1_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_TS1_MODE, 7), "reject_q7");
  MUT(HMX_TS1_META_BUILD_ID, 0x0C2A6010u, "reject_old_build_id");
#undef MUT
  printf("ts1_host_selftest_checks=%d fail=%d\n", checks, fails);
  if (fails) { printf("ts1_host_selftest=FAIL\n"); return 1; }
  printf("ts1_host_selftest=PASS\n");
  return 0;
}
