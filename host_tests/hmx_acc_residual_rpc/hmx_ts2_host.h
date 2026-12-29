// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-2 host: contract + 24-step relL2 band verdict for the training-step
// closed-loop 64x64 probe (plain and B3 hi/lo arms).

#ifndef HEXATRAIN_HMX_TS2_HOST_H
#define HEXATRAIN_HMX_TS2_HOST_H

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "hmx_ts2_contract.h"
#include "hmx_ts2_expected.h"
#include "fp16_util.h"

#define HMX_TS2_P_HARD_CEILING 0.05
#define HMX_TS2_BAND_LOW_DIV 3.0
#define HMX_TS2_BAND_HIGH_MUL 3.0

/* Check each arm/step plane independently of the DSP metadata. */
static inline int hmx_ts2_pristine_plane(const int *slots) {
  int plane, step;
  for (plane = 0; plane < 3; ++plane) {
    for (step = 0; step < HMX_TS2_STEPS; ++step) {
      const int index = plane * HMX_TS2_STEPS + step;
      if (hmx_ts2_result_plane_fnv(slots + index * HMX_TS2_CELLS) ==
          HMX_TS2_PRISTINE_FNV)
        return index;
    }
  }
  return -1;
}

static inline int hmx_ts2_results_finite(const int *slots) {
  int i;
  for (i = 0; i < HMX_TS2_RESULT_INTS; ++i) {
    if (((unsigned)slots[i] & 0x7c00u) == 0x7c00u) return 0;
  }
  return 1;
}

static int hmx_ts2_report(int rpc_status, const int *slots,
                         const int *meta, int captured, int requested_q,
                         int expected_build_id, int close_status) {
  const hmx_ts2_contract_t c = hmx_ts2_contract_check(
      meta, HMX_TS2_METADATA_LEN, requested_q, expected_build_id);
  const int range_ok = captured && hmx_ts2_results_ok(slots, HMX_TS2_RESULT_INTS);
  const int pristine_plane = range_ok ? hmx_ts2_pristine_plane(slots) : -1;
  const int finite_ok = range_ok && hmx_ts2_results_finite(slots);
  const int contract_ok = rpc_status == 0 && captured && close_status == 0 &&
                          c.all_ok && range_ok && pristine_plane < 0 && finite_ok;
  const char *first_bad = rpc_status != 0 ? "rpc_status" :
      !captured ? "capture" : close_status != 0 ? "close_status" :
      !c.all_ok ? c.first_bad : !range_ok ? "results_range" :
      pristine_plane >= 0 ? "pristine_plane" :
      !finite_ok ? "results_nonfinite" : "ok";
  double gp_l2[HMX_TS2_STEPS], gb_l2[HMX_TS2_STEPS];
  int p_ok[HMX_TS2_STEPS], b_ok_norm[HMX_TS2_STEPS];
  int b_ok_ftz[HMX_TS2_STEPS];
  int all_p_band = contract_ok, b_norm_all = contract_ok;
  int b_ftz_all = contract_ok, hard_ok = 0;
  int b_branch = 0;
  int obs_zero[HMX_TS2_STEPS], obs_sub[HMX_TS2_STEPS];
  const char *label = rpc_status == 0 && captured && close_status == 0 &&
      !c.all_ok ? "TS2_CONTRACT_FAILED" : "HOST_CONTRACT_FAILED";
  int i, k;
  memset(gp_l2, 0, sizeof(gp_l2)); memset(gb_l2, 0, sizeof(gb_l2));
  memset(p_ok, 0, sizeof(p_ok)); memset(b_ok_norm, 0, sizeof(b_ok_norm));
  memset(b_ok_ftz, 0, sizeof(b_ok_ftz));
  memset(obs_zero, 0, sizeof(obs_zero)); memset(obs_sub, 0, sizeof(obs_sub));
  if (contract_ok) {
    for (k = 0; k < HMX_TS2_STEPS; ++k) {
      double p_error2 = 0.0, p_ref2 = 0.0, b_error2 = 0.0, b_ref2 = 0.0;
      const int pb = HMX_TS2_P_BASE + k * HMX_TS2_CELLS;
      const int hb = HMX_TS2_H_BASE + k * HMX_TS2_CELLS;
      const int lb = HMX_TS2_L_BASE + k * HMX_TS2_CELLS;
      for (i = 0; i < HMX_TS2_CELLS; ++i) {
        const uint16_t pbits = (uint16_t)(slots[pb + i] & 0xFFFF);
        const uint16_t lbits = (uint16_t)(slots[lb + i] & 0xFFFF);
        const double p_ref = hmx_ts2_oracle_p[k][i];
        const double b_ref = hmx_ts2_oracle_b[k][i];
        const double p_diff = fp16_to_double(pbits) - p_ref;
        const double b_diff = fp16_to_double((uint16_t)slots[hb + i]) +
                              fp16_to_double(lbits) - b_ref;
        p_error2 += p_diff * p_diff;
        p_ref2 += p_ref * p_ref;
        b_error2 += b_diff * b_diff;
        b_ref2 += b_ref * b_ref;
        if ((lbits & 0x7C00u) == 0) {
          if ((lbits & 0x7FFFu) == 0) ++obs_zero[k];
          else ++obs_sub[k];
        }
      }
      gp_l2[k] = p_ref2 > 0.0 ? sqrt(p_error2 / p_ref2) : INFINITY;
      gb_l2[k] = b_ref2 > 0.0 ? sqrt(b_error2 / b_ref2) : INFINITY;
      p_ok[k] = gp_l2[k] >= hmx_ts2_pred_rel_p[k] / HMX_TS2_BAND_LOW_DIV &&
                gp_l2[k] <= hmx_ts2_pred_rel_p[k] * HMX_TS2_BAND_HIGH_MUL;
      b_ok_norm[k] =
          gb_l2[k] >= hmx_ts2_pred_rel_b[k] / HMX_TS2_BAND_LOW_DIV &&
          gb_l2[k] <= hmx_ts2_pred_rel_b[k] * HMX_TS2_BAND_HIGH_MUL;
      b_ok_ftz[k] =
          gb_l2[k] >= hmx_ts2_pred_rel_b_ftz[k] / HMX_TS2_BAND_LOW_DIV &&
          gb_l2[k] <= hmx_ts2_pred_rel_b_ftz[k] * HMX_TS2_BAND_HIGH_MUL;
      if (!p_ok[k]) all_p_band = 0;
      if (!b_ok_norm[k]) b_norm_all = 0;
      if (!b_ok_ftz[k]) b_ftz_all = 0;
    }
    hard_ok = gp_l2[HMX_TS2_STEPS - 1] < HMX_TS2_P_HARD_CEILING;
    if (b_norm_all) b_branch = 1;
    else if (b_ftz_all) b_branch = 2;
    label = (all_p_band && (b_norm_all || b_ftz_all) && hard_ok)
                ? "B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND"
                : "B3_R2_REALSHAPE_TRAINSTEP_OUT_OF_BAND";
  }

  printf("ts2_rpc_status=%d\n", rpc_status);
  printf("ts2_capture=%d\n", captured);
  printf("ts2_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("ts2_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_TS2_META_SCHEMA], HMX_TS2_SCHEMA);
  printf("ts2_selector mode=%u q_echo=%d iters=%d\n",
         (unsigned)((unsigned)meta[HMX_TS2_META_SELECTOR] & 0xFFu),
         c.q_echo, meta[HMX_TS2_META_ITERS]);
  printf("ts2_guards vtcm=0x%x l2=0x%x untouched=%d\n",
         (unsigned)meta[HMX_TS2_META_VTCM_GUARD],
         (unsigned)meta[HMX_TS2_META_L2_GUARD],
         meta[HMX_TS2_META_UNTOUCHED]);
  printf("ts2_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_TS2_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_TS2_META_GUARD_ECHO_L2], HMX_TS2_EXPECT_ECHO);
  printf("ts2_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d\n", meta[HMX_TS2_META_FAILURE],
         (unsigned)meta[HMX_TS2_META_FIRST_BAD],
         (unsigned)meta[HMX_TS2_META_ADDRESS_GATE],
         meta[HMX_TS2_META_CLEANUP]);
  printf("ts2_result_coverage p_tiles=%d b_tiles=%d range_ok=%d finite_ok=%d "
         "pristine_plane=%d\n",
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_COVERAGE],
         meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_COVERAGE],
         range_ok, finite_ok, pristine_plane);
  printf("ts2_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_TS2_META_BUILD_ID],
         (unsigned)meta[HMX_TS2_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("ts2_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d init_sync=%d\n",
         (unsigned)meta[HMX_TS2_META_RESTORE_PRE],
         (unsigned)meta[HMX_TS2_META_RESTORE_POST],
         (unsigned)meta[HMX_TS2_META_RESTORE_WGT],
         meta[HMX_TS2_META_RESTORE_MATCH], meta[HMX_TS2_META_TOTAL_SYNC],
         meta[HMX_TS2_META_INIT_SYNC]);
  printf("ts2_operand_log 0x%08x,0x%08x,0x%08x len=%d bias_loads=%d "
         "rs_pair=0x%08x bias_sets=0x%08x\n",
         (unsigned)meta[HMX_TS2_META_LOG0],
         (unsigned)meta[HMX_TS2_META_LOG1],
         (unsigned)meta[HMX_TS2_META_LOG2], meta[HMX_TS2_META_LOG_LEN],
         meta[HMX_TS2_META_BIAS_LOADS],
         (unsigned)meta[HMX_TS2_META_RS_PAIR],
         (unsigned)meta[HMX_TS2_META_BIAS_SETS]);
  printf("ts2_counts_totals mma=%d cvt=%d store=%d sync=%d mx=%d "
         "recon=%d/%d pro=%d/%d mid=%d/%d plain=%d b3=%d\n",
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_MMA] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MMA],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_CVT] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_CVT],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_STORE] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_STORE],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_SYNC] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_SYNC],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_MX] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MX],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_RECON_LOOPS] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_RECON_LOOPS],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_RECON_VECTORS] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_RECON_VECTORS],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_PRO_TILES] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_PRO_TILES],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_PRO_VECTORS] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_PRO_VECTORS],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_MID_TILES] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MID_TILES],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_MID_VECTORS] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MID_VECTORS],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_MMA_PLAIN] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MMA_PLAIN],
         meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_MMA_B3] +
             meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_MMA_B3]);
  if (contract_ok) {
    for (k = 0; k < HMX_TS2_STEPS; ++k) {
      printf("ts2_band arm=P k=%d rel=%.12g pred=%.12g low=%.12g high=%.12g ok=%d\n",
             k + 1, gp_l2[k], hmx_ts2_pred_rel_p[k],
             hmx_ts2_pred_rel_p[k] / HMX_TS2_BAND_LOW_DIV,
             hmx_ts2_pred_rel_p[k] * HMX_TS2_BAND_HIGH_MUL, p_ok[k]);
      printf("ts2_band arm=B k=%d rel=%.12g pred_norm=%.12g pred_ftz=%.12g "
             "low_norm=%.12g high_norm=%.12g ok_norm=%d low_ftz=%.12g "
             "high_ftz=%.12g ok_ftz=%d\n",
             k + 1, gb_l2[k], hmx_ts2_pred_rel_b[k],
             hmx_ts2_pred_rel_b_ftz[k],
             hmx_ts2_pred_rel_b[k] / HMX_TS2_BAND_LOW_DIV,
             hmx_ts2_pred_rel_b[k] * HMX_TS2_BAND_HIGH_MUL, b_ok_norm[k],
             hmx_ts2_pred_rel_b_ftz[k] / HMX_TS2_BAND_LOW_DIV,
             hmx_ts2_pred_rel_b_ftz[k] * HMX_TS2_BAND_HIGH_MUL,
             b_ok_ftz[k]);
      printf("ts2_lowobs k=%d lo_zero=%d lo_subnormal=%d\n",
             k + 1, obs_zero[k], obs_sub[k]);
    }
    printf("ts2_band_summary all_p_band_ok=%d b_norm_all=%d b_ftz_all=%d "
           "b_branch=%d hard_ok=%d p_final=%.12g ceiling=%.12g\n",
           all_p_band, b_norm_all, b_ftz_all, b_branch, hard_ok,
           gp_l2[HMX_TS2_STEPS - 1], HMX_TS2_P_HARD_CEILING);
  }
  printf("ts2_label=%s\n", label);
  printf("ts2_slots=");
  for (i = 0; i < HMX_TS2_RESULT_INTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\nts2_meta=");
  for (i = 0; i < HMX_TS2_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif
