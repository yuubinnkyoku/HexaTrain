// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-1 host: contract + 24-step relL2 band verdict for the training-step
// closed-loop probe (plain and B3 hi/lo arms).

#ifndef HEXATRAIN_HMX_TS1_HOST_H
#define HEXATRAIN_HMX_TS1_HOST_H

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "hmx_ts1_contract.h"
#include "hmx_ts1_expected.h"
#include "fp16_util.h"

#define HMX_TS1_P_HARD_CEILING 0.05
#define HMX_TS1_BAND_LOW_DIV 3.0
#define HMX_TS1_BAND_HIGH_MUL 3.0

static double hmx_ts1_rel_l2(const double *got, const double *ref) {
  double e2 = 0.0, n2 = 0.0;
  int i;
  for (i = 0; i < HMX_TS1_CELLS; ++i) {
    const double d = got[i] - ref[i];
    e2 += d * d;
    n2 += ref[i] * ref[i];
  }
  if (!(n2 > 0.0)) return 1.0e99;
  return sqrt(e2 / n2);
}

static int hmx_ts1_report(int rpc_status, const int *slots,
                          const int *meta, int captured, int requested_q,
                          int expected_build_id, int close_status) {
  hmx_ts1_contract_t c = hmx_ts1_contract_check(
      meta, HMX_TS1_METADATA_LEN, requested_q, expected_build_id);
  const int results_ok = hmx_ts1_results_ok(slots, HMX_TS1_RESULT_INTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad = contract_ok ? "ok" :
      (!c.all_ok ? c.first_bad : !results_ok ? "results_range" :
       rpc_status != 0 ? "rpc_status" : !captured ? "capture" :
       "close_status");
  double gp_l2[HMX_TS1_STEPS], gb_l2[HMX_TS1_STEPS];
  int p_ok[HMX_TS1_STEPS], b_ok_norm[HMX_TS1_STEPS];
  int b_ok_ftz[HMX_TS1_STEPS];
  int all_p_band = 1, b_norm_all = 1, b_ftz_all = 1, hard_ok = 0;
  int b_branch = 0;
  int obs_zero[HMX_TS1_STEPS], obs_sub[HMX_TS1_STEPS];
  const char *label = "B3_R2_TRAINSTEP_CONTRACT_FAILED";
  int i, k;
  memset(gp_l2, 0, sizeof(gp_l2)); memset(gb_l2, 0, sizeof(gb_l2));
  memset(p_ok, 0, sizeof(p_ok)); memset(b_ok_norm, 0, sizeof(b_ok_norm));
  memset(b_ok_ftz, 0, sizeof(b_ok_ftz));
  memset(obs_zero, 0, sizeof(obs_zero)); memset(obs_sub, 0, sizeof(obs_sub));
  if (contract_ok) {
    for (k = 0; k < HMX_TS1_STEPS; ++k) {
      double gotp[HMX_TS1_CELLS], gotb[HMX_TS1_CELLS];
      const int pb = HMX_TS1_P_BASE + k * HMX_TS1_CELLS;
      const int hb = HMX_TS1_H_BASE + k * HMX_TS1_CELLS;
      const int lb = HMX_TS1_L_BASE + k * HMX_TS1_CELLS;
      for (i = 0; i < HMX_TS1_CELLS; ++i) {
        const uint16_t pbits = (uint16_t)(slots[pb + i] & 0xFFFF);
        const uint16_t lbits = (uint16_t)(slots[lb + i] & 0xFFFF);
        gotp[i] = fp16_to_double(pbits);
        gotb[i] = fp16_to_double((uint16_t)(slots[hb + i] & 0xFFFF)) +
                  fp16_to_double(lbits);
        if ((lbits & 0x7C00u) == 0) {
          if ((lbits & 0x7FFFu) == 0) ++obs_zero[k];
          else ++obs_sub[k];
        }
      }
      gp_l2[k] = hmx_ts1_rel_l2(gotp, &hmx_ts1_oracle_p[k][0]);
      gb_l2[k] = hmx_ts1_rel_l2(gotb, &hmx_ts1_oracle_b[k][0]);
      p_ok[k] = gp_l2[k] >= hmx_ts1_pred_rel_p[k] / HMX_TS1_BAND_LOW_DIV &&
                gp_l2[k] <= hmx_ts1_pred_rel_p[k] * HMX_TS1_BAND_HIGH_MUL;
      b_ok_norm[k] =
          gb_l2[k] >= hmx_ts1_pred_rel_b[k] / HMX_TS1_BAND_LOW_DIV &&
          gb_l2[k] <= hmx_ts1_pred_rel_b[k] * HMX_TS1_BAND_HIGH_MUL;
      b_ok_ftz[k] =
          gb_l2[k] >= hmx_ts1_pred_rel_b_ftz[k] / HMX_TS1_BAND_LOW_DIV &&
          gb_l2[k] <= hmx_ts1_pred_rel_b_ftz[k] * HMX_TS1_BAND_HIGH_MUL;
      if (!p_ok[k]) all_p_band = 0;
      if (!b_ok_norm[k]) b_norm_all = 0;
      if (!b_ok_ftz[k]) b_ftz_all = 0;
    }
    hard_ok = gp_l2[HMX_TS1_STEPS - 1] < HMX_TS1_P_HARD_CEILING;
    if (b_norm_all) b_branch = 1;
    else if (b_ftz_all) b_branch = 2;
    label = (all_p_band && (b_norm_all || b_ftz_all) && hard_ok)
                ? "B3_R2_TRAINSTEP_WITHIN_PREREG_BAND"
                : "B3_R2_TRAINSTEP_OUT_OF_BAND";
  }

  printf("ts1_rpc_status=%d\n", rpc_status);
  printf("ts1_capture=%d\n", captured);
  printf("ts1_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("ts1_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_TS1_META_SCHEMA], HMX_TS1_SCHEMA);
  printf("ts1_selector mode=%u q_echo=%d iters=%d\n",
         (unsigned)((unsigned)meta[HMX_TS1_META_SELECTOR] & 0xFFu),
         c.q_echo, meta[HMX_TS1_META_ITERS]);
  printf("ts1_guards vtcm=0x%x l2=0x%x untouched=%d sentinel_hits=%d\n",
         (unsigned)meta[HMX_TS1_META_VTCM_GUARD],
         (unsigned)meta[HMX_TS1_META_L2_GUARD],
         meta[HMX_TS1_META_UNTOUCHED], meta[HMX_TS1_META_SENTINEL_HITS]);
  printf("ts1_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_TS1_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_TS1_META_GUARD_ECHO_L2], HMX_TS1_EXPECT_ECHO);
  printf("ts1_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d results_ok=%d\n", meta[HMX_TS1_META_FAILURE],
         (unsigned)meta[HMX_TS1_META_FIRST_BAD],
         (unsigned)meta[HMX_TS1_META_ADDRESS_GATE],
         meta[HMX_TS1_META_CLEANUP], results_ok);
  printf("ts1_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_TS1_META_BUILD_ID],
         (unsigned)meta[HMX_TS1_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("ts1_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d init_sync=%d\n",
         (unsigned)meta[HMX_TS1_META_RESTORE_PRE],
         (unsigned)meta[HMX_TS1_META_RESTORE_POST],
         (unsigned)meta[HMX_TS1_META_RESTORE_WGT],
         meta[HMX_TS1_META_RESTORE_MATCH], meta[HMX_TS1_META_TOTAL_SYNC],
         meta[HMX_TS1_META_INIT_SYNC]);
  printf("ts1_operand_log 0x%08x,0x%08x,0x%08x len=%d bias_loads=%d "
         "rs_pair=0x%08x bias_sets=0x%08x\n",
         (unsigned)meta[HMX_TS1_META_LOG0],
         (unsigned)meta[HMX_TS1_META_LOG1],
         (unsigned)meta[HMX_TS1_META_LOG2], meta[HMX_TS1_META_LOG_LEN],
         meta[HMX_TS1_META_BIAS_LOADS],
         (unsigned)meta[HMX_TS1_META_RS_PAIR],
         (unsigned)meta[HMX_TS1_META_BIAS_SETS]);
  printf("ts1_counts_totals mma=%d cvt=%d store=%d sync=%d mx=%d "
         "recon=%d/%d pro=%d/%d mid=%d/%d plain=%d b3=%d\n",
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_MMA] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MMA],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_CVT] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_CVT],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_STORE] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_STORE],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_SYNC] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_SYNC],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_MX] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MX],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_RECON_LOOPS] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_RECON_LOOPS],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_RECON_VECTORS] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_RECON_VECTORS],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_PRO_TILES] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_PRO_TILES],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_PRO_VECTORS] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_PRO_VECTORS],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_MID_TILES] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MID_TILES],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_MID_VECTORS] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MID_VECTORS],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_MMA_PLAIN] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MMA_PLAIN],
         meta[HMX_TS1_META_CUM_P_BASE + HMX_TS1_V_MMA_B3] +
             meta[HMX_TS1_META_CUM_B_BASE + HMX_TS1_V_MMA_B3]);
  for (k = 0; k < HMX_TS1_STEPS; ++k) {
    const int pb = HMX_TS1_P_BASE + k * HMX_TS1_CELLS;
    const int hb = HMX_TS1_H_BASE + k * HMX_TS1_CELLS;
    const int lb = HMX_TS1_L_BASE + k * HMX_TS1_CELLS;
    printf("ts1_band arm=P k=%d rel=%.12g pred=%.12g low=%.12g high=%.12g ok=%d\n",
           k + 1, gp_l2[k], hmx_ts1_pred_rel_p[k],
           hmx_ts1_pred_rel_p[k] / HMX_TS1_BAND_LOW_DIV,
           hmx_ts1_pred_rel_p[k] * HMX_TS1_BAND_HIGH_MUL, p_ok[k]);
    printf("ts1_band arm=B k=%d rel=%.12g pred_norm=%.12g pred_ftz=%.12g "
           "low_norm=%.12g high_norm=%.12g ok_norm=%d low_ftz=%.12g "
           "high_ftz=%.12g ok_ftz=%d\n",
           k + 1, gb_l2[k], hmx_ts1_pred_rel_b[k],
           hmx_ts1_pred_rel_b_ftz[k],
           hmx_ts1_pred_rel_b[k] / HMX_TS1_BAND_LOW_DIV,
           hmx_ts1_pred_rel_b[k] * HMX_TS1_BAND_HIGH_MUL, b_ok_norm[k],
           hmx_ts1_pred_rel_b_ftz[k] / HMX_TS1_BAND_LOW_DIV,
           hmx_ts1_pred_rel_b_ftz[k] * HMX_TS1_BAND_HIGH_MUL,
           b_ok_ftz[k]);
    printf("ts1_lowobs k=%d lo_zero=%d lo_subnormal=%d\n",
           k + 1, obs_zero[k], obs_sub[k]);
    (void)pb; (void)hb; (void)lb;
  }
  printf("ts1_band_summary all_p_band_ok=%d b_norm_all=%d b_ftz_all=%d "
         "b_branch=%d hard_ok=%d p_final=%.12g ceiling=%.12g\n",
         all_p_band, b_norm_all, b_ftz_all, b_branch, hard_ok,
         gp_l2[HMX_TS1_STEPS - 1], HMX_TS1_P_HARD_CEILING);
  printf("ts1_label=%s\n", label);
  printf("ts1_slots=");
  for (i = 0; i < HMX_TS1_RESULT_INTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\nts1_meta=");
  for (i = 0; i < HMX_TS1_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif
