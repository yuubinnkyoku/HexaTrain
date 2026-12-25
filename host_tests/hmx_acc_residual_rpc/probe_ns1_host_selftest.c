// SPDX-License-Identifier: Apache-2.0
// CPU-only selftest for the ns-1 contract and result-range checks.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hmx_ns1_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("FAIL %s\n", tag); }
}

static int meta[HMX_NS1_METADATA_LEN];
static int slots[HMX_NS1_RESULT_INTS];

static void fill_meta(unsigned build) {
  int b = HMX_NS1_META_COUNT_BASE;
  int i;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_C2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_NS1_TRIALS;
  meta[HMX_NS1_META_BUILD_ID] = (int)build;
  meta[HMX_NS1_META_BUILD_ID2] = (int)build;
  meta[HMX_NS1_META_SCHEMA] = (int)HMX_NS1_SCHEMA;
  meta[HMX_NS1_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_NS1_MODE, HMX_NS1_Q);
  meta[HMX_NS1_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_NS1_META_VTCM_GUARD] = 3;
  meta[HMX_NS1_META_L2_GUARD] = 3;
  meta[HMX_NS1_META_UNTOUCHED] = 1;
  meta[HMX_NS1_META_GUARD_ECHO_VTCM] = (int)HMX_NS1_EXPECT_ECHO;
  meta[HMX_NS1_META_GUARD_ECHO_L2] = (int)HMX_NS1_EXPECT_ECHO;
  meta[HMX_NS1_META_LOG0] = 0x46543001;
  meta[HMX_NS1_META_LOG1] = 0x46543002;
  meta[HMX_NS1_META_LOG2] = 0x46543003;
  meta[HMX_NS1_META_LOG_LEN] = 3;
  meta[HMX_NS1_META_BIAS_LOADS] = HMX_NS1_EXPECT_BIAS_LOADS;
  meta[HMX_NS1_META_RS_PAIR] = (int)HMX_NS1_EXPECT_RS_PAIR;
  meta[HMX_NS1_META_BIAS_SETS] = (int)HMX_NS1_EXPECT_BIAS_SETS;
  meta[HMX_NS1_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_NS1_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_NS1_META_RESTORE_PRE] = (int)0x8B88609Fu;
  meta[HMX_NS1_META_RESTORE_POST] = (int)0x8B88609Fu;
  meta[HMX_NS1_META_RESTORE_WGT] = (int)0x8B88609Fu;
  meta[HMX_NS1_META_RESTORE_MATCH] = 1;
  meta[HMX_NS1_META_TOTAL_SYNC] = HMX_NS1_EXPECT_TOTAL_SYNC;
  meta[HMX_NS1_META_INIT_SYNC] = HMX_NS1_EXPECT_INIT_SYNC;
  meta[HMX_NS1_META_ITERS] = HMX_NS1_ITERS;
  meta[HMX_NS1_META_COMPLETED_ITERS] = HMX_NS1_ITERS;
  meta[HMX_NS1_META_GATE_POINTS] = 5;
  meta[b + HMX_NS1_V_MMA] = HMX_NS1_EXPECT_MMA;
  meta[b + HMX_NS1_V_CVT] = HMX_NS1_EXPECT_CVT;
  meta[b + HMX_NS1_V_STORE] = HMX_NS1_EXPECT_STORE;
  meta[b + HMX_NS1_V_SYNC] = HMX_NS1_EXPECT_SYNC;
  meta[b + HMX_NS1_V_MX] = HMX_NS1_EXPECT_MX;
  meta[b + HMX_NS1_V_RECON_LOOPS] = HMX_NS1_EXPECT_RECON_LOOPS;
  meta[b + HMX_NS1_V_RECON_VECTORS] = HMX_NS1_EXPECT_RECON_VECTORS;
  meta[b + HMX_NS1_V_PRO_TILES] = HMX_NS1_EXPECT_PRO_TILES;
  meta[b + HMX_NS1_V_PRO_VECTORS] = HMX_NS1_EXPECT_PRO_VECTORS;
  meta[b + HMX_NS1_V_MID_TILES] = HMX_NS1_EXPECT_MID_TILES;
  meta[b + HMX_NS1_V_MID_VECTORS] = HMX_NS1_EXPECT_MID_VECTORS;
  meta[b + HMX_NS1_V_MMA_PLAIN] = HMX_NS1_EXPECT_MMA_PLAIN;
  meta[b + HMX_NS1_V_MMA_B3] = HMX_NS1_EXPECT_MMA_B3;
  for (i = 0; i < HMX_NS1_RESULT_INTS; ++i) slots[i] = 0;
}

int main(void) {
  const unsigned build = 0x0C2A6010u;
  hmx_ns1_contract_t c;
  int t[HMX_NS1_METADATA_LEN];
  int b = HMX_NS1_META_COUNT_BASE;
  fill_meta(build);
  c = hmx_ns1_contract_check(meta, HMX_NS1_METADATA_LEN, 6, build);
  ck(c.all_ok, "nominal_contract_pass");
  ck(HMX_NS1_RESULT_INTS == 15360 && HMX_NS1_METADATA_LEN == 128,
     "shape_15360_128");
  ck(HMX_NS1_CELLS == 1024 && HMX_NS1_ITERS == 5, "cells1024_iters5");
  ck(HMX_NS1_EXPECT_MMA == 140 && HMX_NS1_EXPECT_CVT == 120 &&
     HMX_NS1_EXPECT_SYNC == 400 && HMX_NS1_EXPECT_TOTAL_SYNC == 402,
     "counter_expectations");
  ck(hmx_ns1_results_ok(slots, HMX_NS1_RESULT_INTS), "results_range_ok");
  slots[0] = -1;
  ck(!hmx_ns1_results_ok(slots, HMX_NS1_RESULT_INTS), "results_range_reject");
  fill_meta(build);

#define MUT(idx, val, tag) do { memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
  c = hmx_ns1_contract_check(t, HMX_NS1_METADATA_LEN, 6, build); \
  ck(!c.all_ok, tag); } while (0)
  MUT(HMX_NS1_META_SCHEMA, 0, "reject_schema");
  MUT(HMX_NS1_META_TOTAL_SYNC, 401, "reject_total_sync");
  MUT(b + HMX_NS1_V_SYNC, 399, "reject_count_sync");
  MUT(b + HMX_NS1_V_MMA, 139, "reject_count_mma");
  MUT(HMX_NS1_META_RS_PAIR, 0, "reject_rs_pair");
  MUT(HMX_NS1_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_NS1_META_VTCM_GUARD, 0, "reject_guard");
  MUT(HMX_NS1_META_ITERS, 4, "reject_iters");
  MUT(HMX_NS1_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_NS1_MODE, 7), "reject_q7");
  MUT(HMX_NS1_META_BUILD_ID, 0x0C2A600Fu, "reject_old_build_id");
#undef MUT
  printf("ns1_host_selftest_checks=%d fail=%d\n", checks, fails);
  if (fails) { printf("ns1_host_selftest=FAIL\n"); return 1; }
  printf("ns1_host_selftest=PASS\n");
  return 0;
}
