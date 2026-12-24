// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// NS-1 host: contract + relL2 band verdict for the NS5 plain/B3 pair.

#ifndef HEXATRAIN_HMX_NS1_HOST_H
#define HEXATRAIN_HMX_NS1_HOST_H

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "hmx_ns1_contract.h"
#include "hmx_ns1_expected.h"
#include "fp16_util.h"

#define HMX_NS1_P_NS5_CEILING 0.026
#define HMX_NS1_BAND_LOW_DIV 3.0
#define HMX_NS1_BAND_HIGH_MUL 3.0

static double hmx_ns1_rel_l2(const double *got, const double *ref) {
  double e2 = 0.0, n2 = 0.0;
  int i;
  for (i = 0; i < HMX_NS1_CELLS; ++i) {
    const double d = got[i] - ref[i];
    e2 += d * d;
    n2 += ref[i] * ref[i];
  }
  if (!(n2 > 0.0)) return 1.0e99;
  return sqrt(e2 / n2);
}

static int hmx_ns1_report(int rpc_status, const int *slots,
                          const int *meta, int captured, int requested_q,
                          int expected_build_id, int close_status) {
  hmx_ns1_contract_t c = hmx_ns1_contract_check(
      meta, HMX_NS1_METADATA_LEN, requested_q, expected_build_id);
  const int results_ok = hmx_ns1_results_ok(slots, HMX_NS1_RESULT_INTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad = contract_ok ? "ok" :
      (!c.all_ok ? c.first_bad : !results_ok ? "results_range" :
       rpc_status != 0 ? "rpc_status" : !captured ? "capture" :
       "close_status");
  double gp_l2[HMX_NS1_ITERS], gb_l2[HMX_NS1_ITERS];
  int p_ok[HMX_NS1_ITERS], b_ok_norm[HMX_NS1_ITERS];
  int b_ok_ftz[HMX_NS1_ITERS];
  int all_p_band = 1, b_norm_all = 1, b_ftz_all = 1, hard_ok = 0;
  int b_branch = 0; /* 1=subnormal-preserving model, 2=FTZ model */
  const char *label = "B3_R2_NS_CONTRACT_FAILED";
  int i, k;
  memset(gp_l2, 0, sizeof(gp_l2)); memset(gb_l2, 0, sizeof(gb_l2));
  memset(p_ok, 0, sizeof(p_ok)); memset(b_ok_norm, 0, sizeof(b_ok_norm));
  memset(b_ok_ftz, 0, sizeof(b_ok_ftz));
  if (contract_ok) {
    for (k = 0; k < HMX_NS1_ITERS; ++k) {
      double gotp[HMX_NS1_CELLS], gotb[HMX_NS1_CELLS];
      const int pb = HMX_NS1_P_BASE + k * HMX_NS1_CELLS;
      const int hb = HMX_NS1_H_BASE + k * HMX_NS1_CELLS;
      const int lb = HMX_NS1_L_BASE + k * HMX_NS1_CELLS;
      for (i = 0; i < HMX_NS1_CELLS; ++i) {
        gotp[i] = fp16_to_double((uint16_t)(slots[pb + i] & 0xFFFF));
        gotb[i] = fp16_to_double((uint16_t)(slots[hb + i] & 0xFFFF)) +
                  fp16_to_double((uint16_t)(slots[lb + i] & 0xFFFF));
      }
      gp_l2[k] = hmx_ns1_rel_l2(gotp, &hmx_ns1_oracle_p[k][0]);
      gb_l2[k] = hmx_ns1_rel_l2(gotb, &hmx_ns1_oracle_b[k][0]);
      p_ok[k] = gp_l2[k] >= hmx_ns1_pred_rel_p[k] / HMX_NS1_BAND_LOW_DIV &&
                gp_l2[k] <= hmx_ns1_pred_rel_p[k] * HMX_NS1_BAND_HIGH_MUL;
      b_ok_norm[k] =
          gb_l2[k] >= hmx_ns1_pred_rel_b[k] / HMX_NS1_BAND_LOW_DIV &&
          gb_l2[k] <= hmx_ns1_pred_rel_b[k] * HMX_NS1_BAND_HIGH_MUL;
      b_ok_ftz[k] =
          gb_l2[k] >= hmx_ns1_pred_rel_b_ftz[k] / HMX_NS1_BAND_LOW_DIV &&
          gb_l2[k] <= hmx_ns1_pred_rel_b_ftz[k] * HMX_NS1_BAND_HIGH_MUL;
      if (!p_ok[k]) all_p_band = 0;
      if (!b_ok_norm[k]) b_norm_all = 0;
      if (!b_ok_ftz[k]) b_ftz_all = 0;
    }
    hard_ok = gp_l2[HMX_NS1_ITERS - 1] < HMX_NS1_P_NS5_CEILING;
    if (b_norm_all) b_branch = 1;
    else if (b_ftz_all) b_branch = 2;
    label = (all_p_band && (b_norm_all || b_ftz_all) && hard_ok)
                ? "B3_R2_NS_PRECISION_WITHIN_PREREG_BAND"
                : "B3_R2_NS_PRECISION_OUT_OF_BAND";
  }

  printf("ns1_rpc_status=%d\n", rpc_status);
  printf("ns1_capture=%d\n", captured);
  printf("ns1_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("ns1_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_NS1_META_SCHEMA], HMX_NS1_SCHEMA);
  printf("ns1_selector mode=%u q_echo=%d iters=%d\n",
         (unsigned)((unsigned)meta[HMX_NS1_META_SELECTOR] & 0xFFu),
         c.q_echo, meta[HMX_NS1_META_ITERS]);
  printf("ns1_guards vtcm=0x%x l2=0x%x untouched=%d sentinel_hits=%d\n",
         (unsigned)meta[HMX_NS1_META_VTCM_GUARD],
         (unsigned)meta[HMX_NS1_META_L2_GUARD],
         meta[HMX_NS1_META_UNTOUCHED], meta[HMX_NS1_META_SENTINEL_HITS]);
  printf("ns1_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_NS1_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_NS1_META_GUARD_ECHO_L2], HMX_NS1_EXPECT_ECHO);
  printf("ns1_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d results_ok=%d\n", meta[HMX_NS1_META_FAILURE],
         (unsigned)meta[HMX_NS1_META_FIRST_BAD],
         (unsigned)meta[HMX_NS1_META_ADDRESS_GATE],
         meta[HMX_NS1_META_CLEANUP], results_ok);
  printf("ns1_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_NS1_META_BUILD_ID],
         (unsigned)meta[HMX_NS1_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("ns1_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d init_sync=%d\n",
         (unsigned)meta[HMX_NS1_META_RESTORE_PRE],
         (unsigned)meta[HMX_NS1_META_RESTORE_POST],
         (unsigned)meta[HMX_NS1_META_RESTORE_WGT],
         meta[HMX_NS1_META_RESTORE_MATCH], meta[HMX_NS1_META_TOTAL_SYNC],
         meta[HMX_NS1_META_INIT_SYNC]);
  printf("ns1_operand_log 0x%08x,0x%08x,0x%08x len=%d bias_loads=%d "
         "rs_pair=0x%08x bias_sets=0x%08x\n",
         (unsigned)meta[HMX_NS1_META_LOG0],
         (unsigned)meta[HMX_NS1_META_LOG1],
         (unsigned)meta[HMX_NS1_META_LOG2], meta[HMX_NS1_META_LOG_LEN],
         meta[HMX_NS1_META_BIAS_LOADS],
         (unsigned)meta[HMX_NS1_META_RS_PAIR],
         (unsigned)meta[HMX_NS1_META_BIAS_SETS]);
  {
    const int b = HMX_NS1_META_COUNT_BASE;
    printf("ns1_counts mma=%d cvt=%d store=%d sync=%d mx=%d recon=%d/%d "
           "prologue=%d/%d stream=%d/%d mma_plain=%d mma_b3=%d\n",
           meta[b + HMX_NS1_V_MMA], meta[b + HMX_NS1_V_CVT],
           meta[b + HMX_NS1_V_STORE], meta[b + HMX_NS1_V_SYNC],
           meta[b + HMX_NS1_V_MX], meta[b + HMX_NS1_V_RECON_LOOPS],
           meta[b + HMX_NS1_V_RECON_VECTORS],
           meta[b + HMX_NS1_V_PRO_TILES], meta[b + HMX_NS1_V_PRO_VECTORS],
           meta[b + HMX_NS1_V_MID_TILES], meta[b + HMX_NS1_V_MID_VECTORS],
           meta[b + HMX_NS1_V_MMA_PLAIN], meta[b + HMX_NS1_V_MMA_B3]);
  }
  for (k = 0; k < HMX_NS1_ITERS; ++k) {
    printf("ns1_band arm=P k=%d rel=%.12g pred=%.12g low=%.12g high=%.12g ok=%d\n",
           k + 1, gp_l2[k], hmx_ns1_pred_rel_p[k],
           hmx_ns1_pred_rel_p[k] / HMX_NS1_BAND_LOW_DIV,
           hmx_ns1_pred_rel_p[k] * HMX_NS1_BAND_HIGH_MUL, p_ok[k]);
    printf("ns1_band arm=B k=%d rel=%.12g pred_norm=%.12g pred_ftz=%.12g "
           "low_norm=%.12g high_norm=%.12g ok_norm=%d low_ftz=%.12g "
           "high_ftz=%.12g ok_ftz=%d\n",
           k + 1, gb_l2[k], hmx_ns1_pred_rel_b[k],
           hmx_ns1_pred_rel_b_ftz[k],
           hmx_ns1_pred_rel_b[k] / HMX_NS1_BAND_LOW_DIV,
           hmx_ns1_pred_rel_b[k] * HMX_NS1_BAND_HIGH_MUL, b_ok_norm[k],
           hmx_ns1_pred_rel_b_ftz[k] / HMX_NS1_BAND_LOW_DIV,
           hmx_ns1_pred_rel_b_ftz[k] * HMX_NS1_BAND_HIGH_MUL,
           b_ok_ftz[k]);
  }
  printf("ns1_band_summary all_p_band_ok=%d b_norm_all=%d b_ftz_all=%d "
         "b_branch=%d hard_lim=%d p_ns5=%0.12g p_ns5_ceiling=%.12g "
         "ceiling_ok=%d\n", all_p_band, b_norm_all, b_ftz_all, b_branch,
         all_p_band && hard_ok, gp_l2[HMX_NS1_ITERS - 1],
         HMX_NS1_P_NS5_CEILING, hard_ok);
  printf("ns1_label=%s\n", label);
  printf("ns1_slots=");
  for (i = 0; i < HMX_NS1_RESULT_INTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\nns1_meta=");
  for (i = 0; i < HMX_NS1_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif
