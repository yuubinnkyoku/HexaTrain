// SPDX-License-Identifier: Apache-2.0
// CPU-only selftest for the ts-2 contract, readout coverage and result planes.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hmx_ts2_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("ts2_host_selftest_failure=%s\n", tag); }
}

static int meta[HMX_TS2_METADATA_LEN];
static int slots[HMX_TS2_RESULT_INTS];

static void fill_meta(unsigned build) {
  int i, k;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_TS2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_TS2_TRIALS;
  meta[HMX_TS2_META_BUILD_ID] = (int)build;
  meta[HMX_TS2_META_BUILD_ID2] = (int)build;
  meta[HMX_TS2_META_SCHEMA] = (int)HMX_TS2_SCHEMA;
  meta[HMX_TS2_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_TS2_MODE, HMX_TS2_Q);
  meta[HMX_TS2_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_TS2_META_VTCM_GUARD] = 3;
  meta[HMX_TS2_META_L2_GUARD] = 3;
  meta[HMX_TS2_META_UNTOUCHED] = 1;
  meta[HMX_TS2_META_GUARD_ECHO_VTCM] = (int)HMX_TS2_EXPECT_ECHO;
  meta[HMX_TS2_META_GUARD_ECHO_L2] = (int)HMX_TS2_EXPECT_ECHO;
  meta[HMX_TS2_META_LOG0] = 0x46543001;
  meta[HMX_TS2_META_LOG1] = 0x46543002;
  meta[HMX_TS2_META_LOG2] = 0x46543003;
  meta[HMX_TS2_META_LOG_LEN] = 3;
  meta[HMX_TS2_META_BIAS_LOADS] = HMX_TS2_EXPECT_BIAS_LOADS;
  meta[HMX_TS2_META_RS_PAIR] = (int)HMX_TS2_EXPECT_RS_PAIR;
  meta[HMX_TS2_META_BIAS_SETS] = (int)HMX_TS2_EXPECT_BIAS_SETS;
  meta[HMX_TS2_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_TS2_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_TS2_META_RESTORE_PRE] = (int)0xD237A362u;
  meta[HMX_TS2_META_RESTORE_POST] = (int)0xD237A362u;
  meta[HMX_TS2_META_RESTORE_WGT] = (int)0xD237A362u;
  meta[HMX_TS2_META_RESTORE_MATCH] = 1;
  meta[HMX_TS2_META_TOTAL_SYNC] = HMX_TS2_EXPECT_TOTAL_SYNC;
  meta[HMX_TS2_META_INIT_SYNC] = HMX_TS2_EXPECT_INIT_SYNC;
  meta[HMX_TS2_META_ITERS] = HMX_TS2_STEPS;
  meta[HMX_TS2_META_COMPLETED_ITERS] = HMX_TS2_STEPS;
  meta[HMX_TS2_META_GATE_POINTS] = HMX_TS2_STEPS;
  for (i = 0; i < 13; ++i) {
    meta[HMX_TS2_META_CUM_P_BASE + i] = HMX_TS2_EXPECT_CUM_P[i];
    meta[HMX_TS2_META_CUM_B_BASE + i] = HMX_TS2_EXPECT_CUM_B[i];
  }
  for (k = 0; k < HMX_TS2_STEPS; ++k) {
    for (i = 0; i < 13; ++i) {
      meta[HMX_TS2_META_STEP_P_BASE + k * HMX_TS2_META_STEP_STRIDE + i] =
          HMX_TS2_EXPECT_STEP_P[i];
      meta[HMX_TS2_META_STEP_B_BASE + k * HMX_TS2_META_STEP_STRIDE + i] =
          HMX_TS2_EXPECT_STEP_B[i];
    }
  }
}

static void fill_results(int skip_step, int skip_plane, int skip_tile) {
  uint16_t tile[1024];
  int plane, step, t, i;
  hmx_ts2_init_results(slots);
  meta[HMX_TS2_META_PRISTINE_FNV] = (int)hmx_ts2_result_plane_fnv(slots);
  for (i = 0; i < 1024; ++i) tile[i] = 0x2400u;
  for (step = 0; step < HMX_TS2_STEPS; ++step) {
    volatile uint32_t coverage_p = 0, coverage_b = 0;
    for (plane = 0; plane < 3; ++plane) {
      int *out = slots + (plane * HMX_TS2_STEPS + step) * HMX_TS2_CELLS;
      volatile uint32_t *coverage = plane == 0 ? &coverage_p : &coverage_b;
      /* Include a legitimate readout equal to the matching init word. */
      tile[0] = (uint16_t)out[0];
      for (t = 0; t < 4; ++t) {
        if (step == skip_step && plane == skip_plane && t == skip_tile) continue;
        hmx_ts2_store_result_tile(out, tile, (t / 2) * 32,
                                  (t % 2) * 32, coverage);
      }
    }
    meta[HMX_TS2_META_STEP_P_BASE + step * HMX_TS2_META_STEP_STRIDE +
         HMX_TS2_V_COVERAGE] = (int)coverage_p;
    meta[HMX_TS2_META_STEP_B_BASE + step * HMX_TS2_META_STEP_STRIDE +
         HMX_TS2_V_COVERAGE] = (int)coverage_b;
    meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_COVERAGE] += (int)coverage_p;
    meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_COVERAGE] += (int)coverage_b;
  }
  meta[HMX_TS2_META_COVERAGE_P] = meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_COVERAGE];
  meta[HMX_TS2_META_COVERAGE_B] = meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_COVERAGE];
}

int main(void) {
  const unsigned build = HMX_TS2_STAMP;
  hmx_ts2_contract_t c;
  int t[HMX_TS2_METADATA_LEN];
  const int b = HMX_TS2_META_CUM_P_BASE;
  const int k = 7;
  int plane;
  fill_meta(build);
  fill_results(-1, -1, -1);
  c = hmx_ts2_contract_check(meta, HMX_TS2_METADATA_LEN, HMX_TS2_Q, build);
  ck(c.all_ok, "nominal_contract_pass");
  ck((uint32_t)meta[HMX_TS2_META_PRISTINE_FNV] == 0x9FCECDC5u, "pristine_fnv");
  ck(HMX_TS2_RESULT_INTS == 294912 && HMX_TS2_METADATA_LEN == 1024,
     "shape_294912_1024");
  ck(HMX_TS2_CELLS == 4096 && HMX_TS2_STEPS == 24, "cells4096_steps24");
  ck(meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_COVERAGE] == 96 &&
     meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_COVERAGE] == 192,
     "coverage_96_192");
  ck(hmx_ts2_results_ok(slots, HMX_TS2_RESULT_INTS), "results_range_ok");
  ck(hmx_ts2_results_finite(slots), "results_finite_ok");
  ck(hmx_ts2_pristine_plane(slots) < 0, "legitimate_sentinel_collisions_ok");

  slots[0] = -1;
  ck(!hmx_ts2_results_ok(slots, HMX_TS2_RESULT_INTS), "reject_out_of_range");
  slots[0] = 0x7c00;
  ck(hmx_ts2_results_ok(slots, HMX_TS2_RESULT_INTS) &&
     !hmx_ts2_results_finite(slots), "reject_nonfinite");

  for (plane = 0; plane < 3; ++plane) {
    const int idx = plane * HMX_TS2_STEPS + k;
    const int first_word = idx * HMX_TS2_CELLS + 32 * 64 + 32;
    fill_meta(build);
    fill_results(k, plane, 3);
    c = hmx_ts2_contract_check(meta, HMX_TS2_METADATA_LEN, HMX_TS2_Q, build);
    ck(!c.all_ok && strstr(c.first_bad, "coverage") != NULL,
       "reject_skipped_tile_from_store_coverage");
    ck(slots[first_word] == 0xA5A5 && slots[first_word + 1] == 0x5A5A &&
       slots[first_word + 1] != 0x2400 &&
       hmx_ts2_pristine_plane(slots) < 0,
       "skipped_tile_leaves_partial_plane");
  }

  for (plane = 0; plane < 3; ++plane) {
    const int idx = plane * HMX_TS2_STEPS + k;
    int pristine[HMX_TS2_CELLS];
    int i;
    fill_meta(build);
    fill_results(-1, -1, -1);
    for (i = 0; i < HMX_TS2_CELLS; ++i) pristine[i] = (int)HMX_TS2_RESULT_SENTINELS[i & 3];
    memcpy(slots + idx * HMX_TS2_CELLS, pristine, sizeof(pristine));
    c = hmx_ts2_contract_check(meta, HMX_TS2_METADATA_LEN, HMX_TS2_Q, build);
    ck(c.all_ok && hmx_ts2_pristine_plane(slots) == idx,
       "reject_pristine_plane_with_nominal_coverage");
  }

#define MUT(idx, val, tag) do { memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
  c = hmx_ts2_contract_check(t, HMX_TS2_METADATA_LEN, 6, build); \
  ck(!c.all_ok, tag); } while (0)
  MUT(HMX_TS2_META_SCHEMA, 0, "reject_schema");
  MUT(HMX_TS2_META_TOTAL_SYNC, HMX_TS2_EXPECT_TOTAL_SYNC - 1, "reject_total_sync");
  MUT(b + HMX_TS2_V_SYNC, HMX_TS2_EXPECT_CUM_P[HMX_TS2_V_SYNC] - 1, "reject_cum_p_sync");
  MUT(HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MMA,
      HMX_TS2_EXPECT_CUM_B[HMX_TS2_V_MMA] - 1, "reject_cum_b_mma");
  MUT(HMX_TS2_META_STEP_P_BASE + k * HMX_TS2_META_STEP_STRIDE +
      HMX_TS2_V_MMA, HMX_TS2_EXPECT_STEP_P[HMX_TS2_V_MMA] - 1, "reject_step_p_mma");
  MUT(HMX_TS2_META_STEP_B_BASE + k * HMX_TS2_META_STEP_STRIDE +
      HMX_TS2_V_SYNC, HMX_TS2_EXPECT_STEP_B[HMX_TS2_V_SYNC] - 1, "reject_step_b_sync");
  MUT(HMX_TS2_META_STEP_B_BASE + 23 * HMX_TS2_META_STEP_STRIDE +
      HMX_TS2_V_MMA_B3, HMX_TS2_EXPECT_STEP_B[HMX_TS2_V_MMA_B3] - 1, "reject_step_b_last_b3");
  MUT(HMX_TS2_META_RS_PAIR, 0, "reject_rs_pair");
  MUT(HMX_TS2_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_TS2_META_VTCM_GUARD, 0, "reject_guard");
  MUT(HMX_TS2_META_ITERS, 23, "reject_iters");
  MUT(HMX_TS2_META_GATE_POINTS, 23, "reject_gate_points");
  MUT(HMX_TS2_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_TS2_MODE, 7), "reject_q7");
  MUT(HMX_TS2_META_BUILD_ID, 0x0C2A6011u, "reject_old_build_id");
  MUT(HMX_TS2_META_PRISTINE_FNV, 0, "reject_invalid_pristine_fnv");
  MUT(HMX_TS2_META_COVERAGE_B, 191, "reject_bad_coverage_echo");
  MUT(HMX_TS2_META_STEP_P_BASE + HMX_TS2_V_COVERAGE, 3, "reject_step_coverage");
#undef MUT
  printf("ts2_host_selftest_checks=%d fail=%d\n", checks, fails);
  if (fails) { printf("ts2_host_selftest=FAIL\n"); return 1; }
  puts("ts2_host_selftest_store_deleted=P,H,L:REJECT coverage");
  puts("ts2_host_selftest_pristine=P,H,L:REJECT residue");
  puts("ts2_host_selftest_legal_0xA5A5=ACCEPT");
  printf("ts2_host_selftest=PASS\n");
  return 0;
}
