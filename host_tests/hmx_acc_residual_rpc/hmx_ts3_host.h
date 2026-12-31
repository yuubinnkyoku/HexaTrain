// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-3 host: contract + 24-step relL2 band verdict for the rectangular
// training-step closed-loop probe (ffn_w1 [64,128] then ffn_w2 [128,64],
// plain and B3 hi/lo arms, one branch across both shapes).

#ifndef HEXATRAIN_HMX_TS3_HOST_H
#define HEXATRAIN_HMX_TS3_HOST_H

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "hmx_ts3_contract.h"
#include "hmx_ts3_expected.h"
#include "fp16_util.h"

#define HMX_TS3_P_HARD_CEILING 0.05
#define HMX_TS3_BAND_LOW_DIV 3.0
#define HMX_TS3_BAND_HIGH_MUL 3.0

/* Check each arm/step plane independently of the DSP metadata.
   Returns the offending shape*72 + plane*24 + step index, or -1. */
static inline int hmx_ts3_pristine_plane(const int *slots) {
  int shape, plane, step;
  for (shape = 0; shape < HMX_TS3_SHAPES; ++shape)
    for (plane = 0; plane < 3; ++plane)
      for (step = 0; step < HMX_TS3_STEPS; ++step) {
        const int index = shape * 72 + plane * HMX_TS3_STEPS + step;
        if (hmx_ts3_result_plane_fnv(slots + index * HMX_TS3_PLANE_INTS) ==
            HMX_TS3_PRISTINE_FNV)
          return index;
      }
  return -1;
}

static inline int hmx_ts3_results_finite(const int *slots) {
  int i;
  for (i = 0; i < HMX_TS3_RESULT_INTS; ++i) {
    if (((unsigned)slots[i] & 0x7c00u) == 0x7c00u) return 0;
  }
  return 1;
}

/* Per-shape relL2 arrays for the 24 steps.  Returns 1 when both shapes
   were computed. */
static inline void hmx_ts3_rel_l2(const int *slots, int shape,
                                  double *p_l2, double *b_l2) {
  int k, i;
  for (k = 0; k < HMX_TS3_STEPS; ++k) {
    double p_error2 = 0.0, p_ref2 = 0.0, b_error2 = 0.0, b_ref2 = 0.0;
    const int base = shape * HMX_TS3_SHAPE_INTS;
    const int pb = base + HMX_TS3_P_BASE + k * HMX_TS3_PLANE_INTS;
    const int hb = base + HMX_TS3_H_BASE + k * HMX_TS3_PLANE_INTS;
    const int lb = base + HMX_TS3_L_BASE + k * HMX_TS3_PLANE_INTS;
    const double *p_ref = shape == 0 ? hmx_ts3_s0_oracle_p[k] : hmx_ts3_s1_oracle_p[k];
    const double *b_ref = shape == 0 ? hmx_ts3_s0_oracle_b[k] : hmx_ts3_s1_oracle_b[k];
    for (i = 0; i < HMX_TS3_PLANE_INTS; ++i) {
      const uint16_t pbits = (uint16_t)(slots[pb + i] & 0xFFFF);
      const uint16_t lbits = (uint16_t)(slots[lb + i] & 0xFFFF);
      const double p_diff = fp16_to_double(pbits) - p_ref[i];
      const double b_diff = fp16_to_double((uint16_t)slots[hb + i]) +
                            fp16_to_double(lbits) - b_ref[i];
      p_error2 += p_diff * p_diff;
      p_ref2 += p_ref[i] * p_ref[i];
      b_error2 += b_diff * b_diff;
      b_ref2 += b_ref[i] * b_ref[i];
    }
    p_l2[k] = p_ref2 > 0.0 ? sqrt(p_error2 / p_ref2) : INFINITY;
    b_l2[k] = b_ref2 > 0.0 ? sqrt(b_error2 / b_ref2) : INFINITY;
  }
}

static inline int hmx_ts3_in_band(double value, double pred) {
  return value >= pred / HMX_TS3_BAND_LOW_DIV &&
         value <= pred * HMX_TS3_BAND_HIGH_MUL;
}

/* Normalised convergence ratio ||W_t - W*|| / ||W_0 - W*||; W* is not
   carried in the device slots, so callers pass the generated W* when
   available.  This helper only computes the ratio for supplied matrices. */
static inline double hmx_ts3_convergence_ratio(const double *w, const double *w0,
                                               const double *wstar, int cells) {
  double num = 0.0, den = 0.0;
  int i;
  for (i = 0; i < cells; ++i) {
    const double d = w[i] - wstar[i];
    const double d0 = w0[i] - wstar[i];
    num += d * d;
    den += d0 * d0;
  }
  return den > 0.0 ? sqrt(num / den) : INFINITY;
}

/* Pure band verdict: P must be in band on every step of both shapes and
   t24 under the hard ceiling; B must be in band on every step of both
   shapes for either the all-normal prediction or the all-FTZ prediction,
   and the two branches may not be mixed across steps or shapes. */
static inline const char *hmx_ts3_band_verdict(
    const double p_l2[HMX_TS3_SHAPES][HMX_TS3_STEPS],
    const double b_l2[HMX_TS3_SHAPES][HMX_TS3_STEPS],
    int contract_ok) {
  int s, k;
  int all_p = contract_ok, b_norm_all = contract_ok, b_ftz_all = contract_ok;
  int hard_ok = contract_ok;
  if (!contract_ok) return "B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED";
  for (s = 0; s < HMX_TS3_SHAPES; ++s) {
    const double *pp = s == 0 ? hmx_ts3_s0_pred_rel_p : hmx_ts3_s1_pred_rel_p;
    const double *pb = s == 0 ? hmx_ts3_s0_pred_rel_b : hmx_ts3_s1_pred_rel_b;
    const double *pf = s == 0 ? hmx_ts3_s0_pred_rel_f : hmx_ts3_s1_pred_rel_f;
    for (k = 0; k < HMX_TS3_STEPS; ++k) {
      if (!hmx_ts3_in_band(p_l2[s][k], pp[k])) all_p = 0;
      if (!hmx_ts3_in_band(b_l2[s][k], pb[k])) b_norm_all = 0;
      if (!hmx_ts3_in_band(b_l2[s][k], pf[k])) b_ftz_all = 0;
    }
    if (!(p_l2[s][HMX_TS3_STEPS - 1] < HMX_TS3_P_HARD_CEILING)) hard_ok = 0;
  }
  return (all_p && (b_norm_all || b_ftz_all) && hard_ok)
             ? "B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND"
             : "B3_R2_RECT_TRAINSTEP_OUT_OF_BAND";
}
static int hmx_ts3_report(int rpc_status, const int *slots,
                          const int *meta, int captured, int requested_q,
                          int expected_build_id, int close_status) {
  const hmx_ts3_contract_t c = hmx_ts3_contract_check(
      meta, HMX_TS3_METADATA_LEN, requested_q, expected_build_id);
  const int range_ok = captured && hmx_ts3_results_ok(slots, HMX_TS3_RESULT_INTS);
  const int pristine_plane = range_ok ? hmx_ts3_pristine_plane(slots) : -1;
  const int finite_ok = range_ok && hmx_ts3_results_finite(slots);
  const int contract_ok = rpc_status == 0 && captured && close_status == 0 &&
                          c.all_ok && range_ok && pristine_plane < 0 && finite_ok;
  const char *first_bad = rpc_status != 0 ? "rpc_status" :
      !captured ? "capture" : close_status != 0 ? "close_status" :
      !c.all_ok ? c.first_bad : !range_ok ? "results_range" :
      pristine_plane >= 0 ? "pristine_plane" :
      !finite_ok ? "results_nonfinite" : "ok";
  double p_l2[HMX_TS3_SHAPES][HMX_TS3_STEPS], b_l2[HMX_TS3_SHAPES][HMX_TS3_STEPS];
  int p_ok[HMX_TS3_SHAPES][HMX_TS3_STEPS], b_ok[HMX_TS3_SHAPES][HMX_TS3_STEPS];
  int b_ftz_ok[HMX_TS3_SHAPES][HMX_TS3_STEPS];
  int all_p_band = contract_ok, b_norm_all = contract_ok, b_ftz_all = contract_ok;
  int hard_ok = contract_ok;
  const char *label = "B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED";
  int s, k;
  memset(p_l2, 0, sizeof(p_l2)); memset(b_l2, 0, sizeof(b_l2));
  memset(p_ok, 0, sizeof(p_ok)); memset(b_ok, 0, sizeof(b_ok));
  memset(b_ftz_ok, 0, sizeof(b_ftz_ok));
  if (contract_ok) {
    for (s = 0; s < HMX_TS3_SHAPES; ++s) {
      hmx_ts3_rel_l2(slots, s, p_l2[s], b_l2[s]);
      for (k = 0; k < HMX_TS3_STEPS; ++k) {
        const double *pp = s == 0 ? hmx_ts3_s0_pred_rel_p : hmx_ts3_s1_pred_rel_p;
        const double *pb = s == 0 ? hmx_ts3_s0_pred_rel_b : hmx_ts3_s1_pred_rel_b;
        const double *pf = s == 0 ? hmx_ts3_s0_pred_rel_f : hmx_ts3_s1_pred_rel_f;
        p_ok[s][k] = hmx_ts3_in_band(p_l2[s][k], pp[k]);
        b_ok[s][k] = hmx_ts3_in_band(b_l2[s][k], pb[k]);
        b_ftz_ok[s][k] = hmx_ts3_in_band(b_l2[s][k], pf[k]);
        if (!p_ok[s][k]) all_p_band = 0;
        if (!b_ok[s][k]) b_norm_all = 0;
        if (!b_ftz_ok[s][k]) b_ftz_all = 0;
      }
      if (!(p_l2[s][HMX_TS3_STEPS - 1] < HMX_TS3_P_HARD_CEILING)) hard_ok = 0;
    }
    label = hmx_ts3_band_verdict(p_l2, b_l2, 1);
  }
  printf("ts3_rpc_status=%d\n", rpc_status);
  printf("ts3_capture=%d\n", captured);
  printf("ts3_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("ts3_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_TS3_META_SCHEMA], HMX_TS3_SCHEMA);
  printf("ts3_selector mode=%u q_echo=%d iters=%d shapes=%d\n",
         (unsigned)((unsigned)meta[HMX_TS3_META_SELECTOR] & 0xFFu),
         c.q_echo, meta[HMX_TS3_META_ITERS], meta[HMX_TS3_META_SHAPES]);
  printf("ts3_guards vtcm=0x%x l2=0x%x untouched=%d\n",
         (unsigned)meta[HMX_TS3_META_VTCM_GUARD],
         (unsigned)meta[HMX_TS3_META_L2_GUARD],
         meta[HMX_TS3_META_UNTOUCHED]);
  printf("ts3_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_TS3_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_TS3_META_GUARD_ECHO_L2], HMX_TS3_EXPECT_ECHO);
  printf("ts3_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d\n", meta[HMX_TS3_META_FAILURE],
         (unsigned)meta[HMX_TS3_META_FIRST_BAD],
         (unsigned)meta[HMX_TS3_META_ADDRESS_GATE],
         meta[HMX_TS3_META_CLEANUP]);
  printf("ts3_result_coverage p_tiles=%d b_tiles=%d range_ok=%d finite_ok=%d "
         "pristine_plane=%d\n",
         meta[HMX_TS3_META_COVERAGE_P], meta[HMX_TS3_META_COVERAGE_B],
         range_ok, finite_ok, pristine_plane);
  printf("ts3_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_TS3_META_BUILD_ID],
         (unsigned)meta[HMX_TS3_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("ts3_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d init_sync=%d\n",
         (unsigned)meta[HMX_TS3_META_RESTORE_PRE],
         (unsigned)meta[HMX_TS3_META_RESTORE_POST],
         (unsigned)meta[HMX_TS3_META_RESTORE_WGT],
         meta[HMX_TS3_META_RESTORE_MATCH], meta[HMX_TS3_META_TOTAL_SYNC],
         meta[HMX_TS3_META_INIT_SYNC]);
  printf("ts3_operand_log 0x%08x,0x%08x,0x%08x len=%d bias_loads=%d "
         "rs_pair=0x%08x bias_sets=0x%08x\n",
         (unsigned)meta[HMX_TS3_META_LOG0],
         (unsigned)meta[HMX_TS3_META_LOG1],
         (unsigned)meta[HMX_TS3_META_LOG2], meta[HMX_TS3_META_LOG_LEN],
         meta[HMX_TS3_META_BIAS_LOADS],
         (unsigned)meta[HMX_TS3_META_RS_PAIR],
         (unsigned)meta[HMX_TS3_META_BIAS_SETS]);
  {
    int t_vals[13];
    int idx, shp, field;
    for (field = 0; field < 13; ++field) {
      int total = 0;
      for (shp = 0; shp < HMX_TS3_SHAPES; ++shp) {
        const int sb = HMX_TS3_META_SHAPE_BASE + shp * HMX_TS3_META_SHAPE_STRIDE;
        total += meta[sb + HMX_TS3_META_CUM_P_BASE + field];
        total += meta[sb + HMX_TS3_META_CUM_B_BASE + field];
      }
      t_vals[field] = total;
    }
    printf("ts3_counts_totals mma=%d cvt=%d store=%d sync=%d mx=%d "
           "recon_loops=%d recon_vectors=%d pro_tiles=%d pro_vectors=%d "
           "mid_tiles=%d mid_vectors=%d mma_plain=%d mma_b3=%d\n",
           t_vals[0], t_vals[1], t_vals[2], t_vals[3], t_vals[4],
           t_vals[5], t_vals[6], t_vals[7], t_vals[8], t_vals[9],
           t_vals[10], t_vals[11], t_vals[12]);
    idx = 0;
    (void)idx;
  }
  if (contract_ok) {
    for (s = 0; s < HMX_TS3_SHAPES; ++s) {
      for (k = 0; k < HMX_TS3_STEPS; ++k) {
        printf("ts3_band arm=P shape=%d k=%d rel=%.12g ok=%d\n",
               s, k + 1, p_l2[s][k], p_ok[s][k]);
        printf("ts3_band arm=B shape=%d k=%d rel=%.12g ok=%d\n",
               s, k + 1, b_l2[s][k], b_ok[s][k]);
        printf("ts3_band arm=F shape=%d k=%d rel=%.12g ok=%d\n",
               s, k + 1, b_l2[s][k], b_ftz_ok[s][k]);
      }
    }
    printf("ts3_band_summary all_p_band_ok=%d b_norm_all=%d b_ftz_all=%d "
           "hard_ok=%d p_t24_shape0=%.12g p_t24_shape1=%.12g\n",
           all_p_band, b_norm_all, b_ftz_all, hard_ok,
           p_l2[0][HMX_TS3_STEPS - 1], p_l2[1][HMX_TS3_STEPS - 1]);
  }
  printf("ts3_label=%s\n", label);
  printf("ts3_slots=");
  for (k = 0; k < HMX_TS3_RESULT_INTS; ++k)
    printf("%s%d", k ? "," : "", slots[k]);
  printf("\nts3_meta=");
  for (k = 0; k < HMX_TS3_METADATA_LEN; ++k)
    printf("%s%d", k ? "," : "", meta[k]);
  printf("\n");
  return contract_ok && strcmp(label, "B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND") == 0;
}

#endif