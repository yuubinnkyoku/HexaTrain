// SPDX-License-Identifier: Apache-2.0
// CPU-only selftest for the ts-3 contract, readout coverage and result planes.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hmx_ts3_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("ts3_host_selftest_failure=%s\n", tag); }
}

static int meta[HMX_TS3_METADATA_LEN];
static int slots[HMX_TS3_RESULT_INTS];

static void fill_meta(unsigned build) {
  int i, k, s;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_TS3_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_TS3_TRIALS;
  meta[HMX_TS3_META_BUILD_ID] = (int)build;
  meta[HMX_TS3_META_BUILD_ID2] = (int)build;
  meta[HMX_TS3_META_SCHEMA] = (int)HMX_TS3_SCHEMA;
  meta[HMX_TS3_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_TS3_MODE, HMX_TS3_Q);
  meta[HMX_TS3_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_TS3_META_VTCM_GUARD] = 3;
  meta[HMX_TS3_META_L2_GUARD] = 3;
  meta[HMX_TS3_META_UNTOUCHED] = 1;
  meta[HMX_TS3_META_GUARD_ECHO_VTCM] = (int)HMX_TS3_EXPECT_ECHO;
  meta[HMX_TS3_META_GUARD_ECHO_L2] = (int)HMX_TS3_EXPECT_ECHO;
  meta[HMX_TS3_META_LOG0] = 0x46543001;
  meta[HMX_TS3_META_LOG1] = 0x46543002;
  meta[HMX_TS3_META_LOG2] = 0x46543003;
  meta[HMX_TS3_META_LOG_LEN] = 3;
  meta[HMX_TS3_META_BIAS_LOADS] = HMX_TS3_EXPECT_BIAS_LOADS;
  meta[HMX_TS3_META_RS_PAIR] = (int)HMX_TS3_EXPECT_RS_PAIR;
  meta[HMX_TS3_META_BIAS_SETS] = (int)HMX_TS3_EXPECT_BIAS_SETS;
  meta[HMX_TS3_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_TS3_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_TS3_META_RESTORE_PRE] = (int)0xD237A362u;
  meta[HMX_TS3_META_RESTORE_POST] = (int)0xD237A362u;
  meta[HMX_TS3_META_RESTORE_WGT] = (int)0xD237A362u;
  meta[HMX_TS3_META_RESTORE_MATCH] = 1;
  meta[HMX_TS3_META_TOTAL_SYNC] = HMX_TS3_EXPECT_TOTAL_SYNC;
  meta[HMX_TS3_META_INIT_SYNC] = HMX_TS3_EXPECT_INIT_SYNC;
  meta[HMX_TS3_META_ITERS] = HMX_TS3_STEPS;
  meta[HMX_TS3_META_COMPLETED_ITERS] = HMX_TS3_STEPS;
  meta[HMX_TS3_META_GATE_POINTS] = HMX_TS3_STEPS;
  meta[HMX_TS3_META_COVERAGE_P] = HMX_TS3_EXPECT_COVERAGE_P * HMX_TS3_SHAPES;
  meta[HMX_TS3_META_COVERAGE_B] = HMX_TS3_EXPECT_COVERAGE_B * HMX_TS3_SHAPES;
  meta[HMX_TS3_META_SHAPES] = HMX_TS3_SHAPES;
  meta[HMX_TS3_META_SHAPE_COUNTERS] = 1;
  meta[HMX_TS3_META_TOTAL_PRISTINE] = (int)HMX_TS3_EXPECT_TOTAL_PRISTINE;
  for (s = 0; s < HMX_TS3_SHAPES; ++s) {
    const int sb = HMX_TS3_META_SHAPE_BASE + s * HMX_TS3_META_SHAPE_STRIDE;
    for (i = 0; i < 13; ++i) {
      meta[sb + HMX_TS3_META_CUM_P_BASE + i] = HMX_TS3_EXPECT_CUM_P[s][i];
      meta[sb + HMX_TS3_META_CUM_B_BASE + i] = HMX_TS3_EXPECT_CUM_B[s][i];
    }
    meta[sb + HMX_TS3_META_CUM_P_BASE + HMX_TS3_V_COVERAGE] =
        HMX_TS3_EXPECT_COVERAGE_P;
    meta[sb + HMX_TS3_META_CUM_B_BASE + HMX_TS3_V_COVERAGE] =
        HMX_TS3_EXPECT_COVERAGE_B;
    meta[sb + HMX_TS3_META_SHAPE_ARM_P] = HMX_TS3_STEPS;
    meta[sb + HMX_TS3_META_SHAPE_ARM_B] = HMX_TS3_STEPS;
    for (k = 0; k < HMX_TS3_STEPS; ++k) {
      const int blk = sb + HMX_TS3_META_STEP_BASE + k * HMX_TS3_META_STEP_STRIDE;
      for (i = 0; i < 13; ++i) meta[blk + i] = HMX_TS3_EXPECT_STEP_B[s][i];
      meta[blk + HMX_TS3_V_COVERAGE] = HMX_TS3_COVERAGE_B_PER_STEP;
      meta[blk + HMX_TS3_V_COVERAGE_P] = HMX_TS3_COVERAGE_P_PER_STEP;
    }
  }
}

static void fill_results(int skip_shape, int skip_plane, int skip_step, int skip_tile) {
  uint16_t tile[1024];
  int shape, plane, step, t, i;
  hmx_ts3_init_results(slots);
  meta[HMX_TS3_META_PRISTINE_FNV] = (int)hmx_ts3_result_plane_fnv(slots);
  for (i = 0; i < 1024; ++i) tile[i] = 0x2400u;
  for (shape = 0; shape < HMX_TS3_SHAPES; ++shape) {
    const int m = shape == 0 ? HMX_TS3_SHAPE0_M : HMX_TS3_SHAPE1_M;
    const int n = shape == 0 ? HMX_TS3_SHAPE0_N : HMX_TS3_SHAPE1_N;
    const int tiles = (m / 32) * (n / 32);
    const int base = shape * HMX_TS3_SHAPE_INTS;
    for (step = 0; step < HMX_TS3_STEPS; ++step) {
      for (plane = 0; plane < 3; ++plane) {
        const int plane_base = plane == 0 ? HMX_TS3_P_BASE :
                               plane == 1 ? HMX_TS3_H_BASE : HMX_TS3_L_BASE;
        int *out = slots + base + plane_base + step * HMX_TS3_PLANE_INTS;
        volatile uint32_t coverage = 0;
        /* Include a legitimate readout equal to the matching init word. */
        tile[0] = (uint16_t)out[0];
        for (t = 0; t < tiles; ++t) {
          if (shape == skip_shape && plane == skip_plane &&
              step == skip_step && t == skip_tile) continue;
          hmx_ts3_store_result_tile(out, tile, n, (t / (n / 32)) * 32,
                                    (t % (n / 32)) * 32, &coverage);
        }
        (void)coverage;
      }
    }
  }
}

int main(void) {
  const unsigned build = HMX_TS3_STAMP;
  hmx_ts3_contract_t c;
  int t[HMX_TS3_METADATA_LEN];
  const int k = 7;
  int shape, plane;
  fill_meta(build);
  fill_results(-1, -1, -1, -1);
  c = hmx_ts3_contract_check(meta, HMX_TS3_METADATA_LEN, HMX_TS3_Q, build);
  ck(c.all_ok, "nominal_contract_pass");
  ck((uint32_t)meta[HMX_TS3_META_PRISTINE_FNV] == 0x6E80FDC5u, "pristine_fnv");
  ck(HMX_TS3_RESULT_INTS == 1179648 && HMX_TS3_METADATA_LEN == 1024,
     "shape_1179648_1024");
  ck(HMX_TS3_CELLS == 8192 && HMX_TS3_STEPS == 24, "cells8192_steps24");
  ck(hmx_ts3_results_ok(slots, HMX_TS3_RESULT_INTS), "results_range_ok");
  ck(hmx_ts3_results_finite(slots), "results_finite_ok");
  ck(hmx_ts3_pristine_plane(slots) < 0, "legitimate_sentinel_collisions_ok");

  slots[0] = -1;
  ck(!hmx_ts3_results_ok(slots, HMX_TS3_RESULT_INTS), "reject_out_of_range");
  slots[0] = 0x7c00;
  ck(hmx_ts3_results_ok(slots, HMX_TS3_RESULT_INTS) &&
     !hmx_ts3_results_finite(slots), "reject_nonfinite");

  for (shape = 0; shape < HMX_TS3_SHAPES; ++shape) {
    const int m = shape == 0 ? HMX_TS3_SHAPE0_M : HMX_TS3_SHAPE1_M;
    const int n = shape == 0 ? HMX_TS3_SHAPE0_N : HMX_TS3_SHAPE1_N;
    const int tiles = (m / 32) * (n / 32);
    for (plane = 0; plane < 3; ++plane) {
      const int plane_base = plane == 0 ? HMX_TS3_P_BASE :
                             plane == 1 ? HMX_TS3_H_BASE : HMX_TS3_L_BASE;
      const int idx = shape * HMX_TS3_SHAPE_INTS + plane_base +
                      k * HMX_TS3_PLANE_INTS;
      fill_meta(build);
      fill_results(shape, plane, k, tiles - 1);
      c = hmx_ts3_contract_check(meta, HMX_TS3_METADATA_LEN, HMX_TS3_Q, build);
      ck(c.all_ok, "fill_results_keeps_meta_contract");
      ck(slots[idx + ((tiles - 1) / (n / 32)) * 32 * n + ((tiles - 1) % (n / 32)) * 32] == (int)HMX_TS3_RESULT_SENTINELS[0] &&
         hmx_ts3_pristine_plane(slots) < 0,
         "skipped_tile_leaves_partial_plane");
    }
  }

  for (shape = 0; shape < HMX_TS3_SHAPES; ++shape) {
    const int m = shape == 0 ? HMX_TS3_SHAPE0_M : HMX_TS3_SHAPE1_M;
    const int n = shape == 0 ? HMX_TS3_SHAPE0_N : HMX_TS3_SHAPE1_N;
    const int cells = m * n;
    for (plane = 0; plane < 3; ++plane) {
      const int plane_base = plane == 0 ? HMX_TS3_P_BASE :
                             plane == 1 ? HMX_TS3_H_BASE : HMX_TS3_L_BASE;
      const int idx = shape * HMX_TS3_SHAPE_INTS + plane_base +
                      k * HMX_TS3_PLANE_INTS;
      int pristine[HMX_TS3_CELLS];
      int i;
      fill_meta(build);
      fill_results(-1, -1, -1, -1);
      for (i = 0; i < cells; ++i) pristine[i] = (int)HMX_TS3_RESULT_SENTINELS[i & 3];
      memcpy(slots + idx, pristine, (size_t)cells * sizeof(int));
      c = hmx_ts3_contract_check(meta, HMX_TS3_METADATA_LEN, HMX_TS3_Q, build);
      ck(c.all_ok && hmx_ts3_pristine_plane(slots) == shape * 72 + plane * HMX_TS3_STEPS + k,
         "reject_pristine_plane_with_nominal_coverage");
    }
  }

  {
    /* Band verdict: global all-normal OR global all-FTZ accepted, mixed
       branches rejected across steps and across shapes, P ceiling enforced. */
    double pl[HMX_TS3_SHAPES][HMX_TS3_STEPS];
    double bl[HMX_TS3_SHAPES][HMX_TS3_STEPS];
    int s2, k2;
    const char *v;
    for (s2 = 0; s2 < HMX_TS3_SHAPES; ++s2) {
      for (k2 = 0; k2 < HMX_TS3_STEPS; ++k2) {
        const double *pp = s2 == 0 ? hmx_ts3_s0_pred_rel_p : hmx_ts3_s1_pred_rel_p;
        const double *pb = s2 == 0 ? hmx_ts3_s0_pred_rel_b : hmx_ts3_s1_pred_rel_b;
        pl[s2][k2] = pp[k2];
        bl[s2][k2] = pb[k2];
      }
    }
    v = hmx_ts3_band_verdict(pl, bl, 1);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND") == 0,
       "band_all_normal_accepted");
    for (s2 = 0; s2 < HMX_TS3_SHAPES; ++s2) {
      const double *pf = s2 == 0 ? hmx_ts3_s0_pred_rel_f : hmx_ts3_s1_pred_rel_f;
      for (k2 = 0; k2 < HMX_TS3_STEPS; ++k2) bl[s2][k2] = pf[k2];
    }
    v = hmx_ts3_band_verdict(pl, bl, 1);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND") == 0,
       "band_all_ftz_accepted");
    /* Mixed within shape 0 across steps: step 0 normal, rest FTZ. */
    bl[0][0] = hmx_ts3_s0_pred_rel_b[0];
    v = hmx_ts3_band_verdict(pl, bl, 1);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_OUT_OF_BAND") == 0,
       "reject_mixed_branch_across_steps");
    /* Mixed across shapes: shape 0 all-normal, shape 1 all-FTZ. */
    for (k2 = 0; k2 < HMX_TS3_STEPS; ++k2) {
      bl[0][k2] = hmx_ts3_s0_pred_rel_b[k2];
      bl[1][k2] = hmx_ts3_s1_pred_rel_f[k2];
    }
    v = hmx_ts3_band_verdict(pl, bl, 1);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_OUT_OF_BAND") == 0,
       "reject_mixed_branch_across_shapes");
    /* A single out-of-band step in one shape rejects all-normal. */
    for (s2 = 0; s2 < HMX_TS3_SHAPES; ++s2) {
      for (k2 = 0; k2 < HMX_TS3_STEPS; ++k2) {
        bl[s2][k2] = s2 == 0 ? hmx_ts3_s0_pred_rel_b[k2] : hmx_ts3_s1_pred_rel_b[k2];
      }
    }
    bl[1][11] = hmx_ts3_s1_pred_rel_b[11] * 4.0;
    v = hmx_ts3_band_verdict(pl, bl, 1);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_OUT_OF_BAND") == 0,
       "reject_single_step_out_of_band");
    /* P hard ceiling violation rejects. */
    for (s2 = 0; s2 < HMX_TS3_SHAPES; ++s2) {
      for (k2 = 0; k2 < HMX_TS3_STEPS; ++k2) {
        bl[s2][k2] = s2 == 0 ? hmx_ts3_s0_pred_rel_b[k2] : hmx_ts3_s1_pred_rel_b[k2];
      }
    }
    pl[0][HMX_TS3_STEPS - 1] = 0.05;
    v = hmx_ts3_band_verdict(pl, bl, 1);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_OUT_OF_BAND") == 0,
       "reject_p_ceiling");
    /* Contract failure terminal label is the prereg label. */
    v = hmx_ts3_band_verdict(pl, bl, 0);
    ck(strcmp(v, "B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED") == 0,
       "contract_failed_label");
  }
#define MUT(idx, val, tag) do { memcpy(t, meta, sizeof(t)); t[(idx)] = (val); \
  c = hmx_ts3_contract_check(t, HMX_TS3_METADATA_LEN, 6, build); \
  ck(!c.all_ok, tag); } while (0)
  MUT(HMX_TS3_META_SCHEMA, 0, "reject_schema");
  MUT(HMX_TS3_META_TOTAL_SYNC, HMX_TS3_EXPECT_TOTAL_SYNC - 1, "reject_total_sync");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_CUM_P_BASE + HMX_TS3_V_SYNC,
      HMX_TS3_EXPECT_CUM_P[0][HMX_TS3_V_SYNC] - 1, "reject_cum_p_sync");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_CUM_B_BASE + HMX_TS3_V_MMA,
      HMX_TS3_EXPECT_CUM_B[0][HMX_TS3_V_MMA] - 1, "reject_cum_b_mma");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE +
      HMX_TS3_META_STEP_BASE + k * HMX_TS3_META_STEP_STRIDE + HMX_TS3_V_MMA,
      HMX_TS3_EXPECT_STEP_B[1][HMX_TS3_V_MMA] - 1, "reject_step_b_mma");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE +
      HMX_TS3_META_STEP_BASE + 23 * HMX_TS3_META_STEP_STRIDE + HMX_TS3_V_MMA_B3,
      HMX_TS3_EXPECT_STEP_B[1][HMX_TS3_V_MMA_B3] - 1, "reject_step_b_last_b3");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_STEP_BASE +
      HMX_TS3_V_COVERAGE_P, HMX_TS3_COVERAGE_P_PER_STEP - 1, "reject_step_coverage_p");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_STEP_BASE + 15, 1, "reject_step_pad");
  MUT(HMX_TS3_META_RS_PAIR, 0, "reject_rs_pair");
  MUT(HMX_TS3_META_ADDRESS_GATE, 0, "reject_address_gate");
  MUT(HMX_TS3_META_VTCM_GUARD, 0, "reject_guard");
  MUT(HMX_TS3_META_ITERS, 23, "reject_iters");
  MUT(HMX_TS3_META_GATE_POINTS, 23, "reject_gate_points");
  MUT(HMX_TS3_META_SELECTOR,
      (int)hmx_c2_pack_selector(HMX_TS3_MODE, 7), "reject_q7");
  MUT(HMX_TS3_META_BUILD_ID, 0x0C2A6011u, "reject_old_build_id");
  MUT(HMX_TS3_META_PRISTINE_FNV, 0, "reject_invalid_pristine_fnv");
  MUT(HMX_TS3_META_COVERAGE_B, 383, "reject_bad_coverage_echo");
  MUT(HMX_TS3_META_COMPLETED_ITERS, HMX_TS3_STEPS - 1, "reject_completed_iters");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_ARM_P, HMX_TS3_STEPS - 1,
      "reject_arm_completed_p");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_ARM_B, HMX_TS3_STEPS - 1,
      "reject_arm_completed_b");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE + HMX_TS3_META_SHAPE_ARM_P,
      HMX_TS3_STEPS - 1, "reject_arm_completed_s1_p");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_PAD_BASE, 1, "reject_shape_pad");
  MUT(HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE +
      HMX_TS3_META_SHAPE_STRIDE - 1, 1, "reject_shape_pad_last");
#undef MUT
  printf("ts3_host_selftest_checks=%d fail=%d\n", checks, fails);
  if (fails) { printf("ts3_host_selftest=FAIL\n"); return 1; }
  puts("ts3_host_selftest_store_deleted=H:REJECT coverage");
  puts("ts3_host_selftest_pristine=REJECT residue");
  puts("ts3_host_selftest_legal_0xA5A5=ACCEPT");
  printf("ts3_host_selftest=PASS\n");
  return 0;
}