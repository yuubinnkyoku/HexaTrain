// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Bias-1 host: G2 per-cell ±1 sanity (B3) and G3 signed-bias band.

#ifndef HEXATRAIN_HMX_BIAS_HOST_H
#define HEXATRAIN_HMX_BIAS_HOST_H

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "hmx_bias_contract.h"
#include "hmx_bias_expected.h"
#include "hmx_rs_host.h"

typedef struct hmx_bias_observation {
  int out_of_set_cells;
  int out_of_set_seed;
  int out_of_set_sub;
  int out_of_set_cell;
  unsigned out_of_set_obs;
  unsigned out_of_set_lo;
  unsigned out_of_set_hi;
  int g3_fail_count;
  int g3_first_seed;
  int g3_first_sub;
  double g3_worst_abs;
  int g3_worst_seed;
  int g3_worst_sub;
  double mean[8][4][2];
  double meanabs[8][4][2];
  double se[8][4][2];
  int over_half[8][4][2];
} hmx_bias_observation_t;

static double hmx_bias_ulp(double v) {
  double a = fabs(v);
  if (a == 0.0 || a < 0.00006103515625) return 5.9604644775390625e-8;
  return ldexp(1.0, (int)floor(log2(a)) - 10);
}

static void hmx_bias_observe_host(const int *slots,
                                  hmx_bias_observation_t *o) {
  int si, sub, vi, i;
  memset(o, 0, sizeof(*o));
  o->out_of_set_seed = o->out_of_set_sub = o->out_of_set_cell = -1;
  o->g3_first_seed = o->g3_first_sub = -1;
  o->g3_worst_seed = o->g3_worst_sub = -1;
  for (si = 0; si < 8; ++si) {
    for (sub = 0; sub < 4; ++sub) {
      const int n = HMX_RS_CELLS[sub];
      for (vi = 0; vi < 2; ++vi) {
        const int base = si * HMX_RS_TOTAL_SLOTS +
                         hmx_rs_slot_base(sub, vi);
        const int pb = si * HMX_BIAS_POLICY_SLOTS / HMX_BIAS_NSEEDS +
                       HMX_RS_POLICY_BASE[sub] + vi * n;
        double sum = 0.0, sumabs = 0.0, sumsq = 0.0;
        int over = 0;
        for (i = 0; i < n; ++i) {
          const unsigned r = (unsigned)slots[base + 2 * n + i] & 0xFFFFu;
          const double v = fp16_to_double(r) / 64.0;
          const double e = (v - hmx_bias_oracle_y[pb + i]) /
                           hmx_bias_ulp(v);
          sum += e; sumabs += fabs(e); sumsq += e * e;
          if (fabs(e) > 0.5) ++over;
          if (vi == 1) {
            const unsigned lo = hmx_bias_allowed_recon_low[pb + i];
            const unsigned hi = hmx_bias_allowed_recon_high[pb + i];
            if (r < lo || r > hi) {
              if (o->out_of_set_cells == 0) {
                o->out_of_set_seed = si;
                o->out_of_set_sub = sub;
                o->out_of_set_cell = i;
                o->out_of_set_obs = r;
                o->out_of_set_lo = lo;
                o->out_of_set_hi = hi;
              }
              ++o->out_of_set_cells;
            }
          }
        }
        o->mean[si][sub][vi] = sum / n;
        o->meanabs[si][sub][vi] = sumabs / n;
        o->se[si][sub][vi] =
            sqrt((sumsq - sum * sum / n) / (double)(n - 1) / n);
        o->over_half[si][sub][vi] = over;
        if (vi == 1 && fabs(o->mean[si][sub][vi]) >= 0.05) {
          ++o->g3_fail_count;
          if (o->g3_first_seed < 0) {
            o->g3_first_seed = si; o->g3_first_sub = sub;
          }
        }
        if (vi == 1 && fabs(o->mean[si][sub][vi]) > o->g3_worst_abs) {
          o->g3_worst_abs = fabs(o->mean[si][sub][vi]);
          o->g3_worst_seed = si; o->g3_worst_sub = sub;
        }
      }
    }
  }
}

static const char *hmx_bias_class_from_observation(
    const hmx_bias_contract_t *c, const hmx_bias_observation_t *o) {
  if (!c->all_ok) return "B3_R2_BIAS_CONTRACT_FAILED";
  if (o->out_of_set_cells > 0) return "B3_R2_BIAS_CELL_OUT_OF_SET";
  if (o->g3_fail_count > 0) return "B3_R2_BIAS_OUT_OF_BAND";
  return "B3_R2_BIAS_WITHIN_PREREG_BAND";
}

static void hmx_bias_observed_sha(const int *slots, int n, char *out_hex) {
  hmx_c2_sha256_t s;
  unsigned char row[2];
  int i;
  hmx_c2_sha256_init(&s);
  for (i = 0; i < n; ++i) {
    const unsigned v = (unsigned)slots[i] & 0xFFFFu;
    row[0] = (unsigned char)(v & 0xFFu);
    row[1] = (unsigned char)((v >> 8) & 0xFFu);
    hmx_c2_sha256_update(&s, row, 2);
  }
  hmx_c2_sha256_final(&s, out_hex);
}

static int hmx_bias_report(int rpc_status, const int *slots,
                           const int *meta, int captured,
                           int requested_q, int expected_build_id,
                           int close_status) {
  const hmx_bias_contract_t c = hmx_bias_contract_check(
      meta, HMX_BIAS_METADATA_LEN, requested_q, expected_build_id,
      &hmx_bias_fnv[0][0][0]);
  const int results_ok = hmx_bias_results_ok(slots, HMX_BIAS_RESULT_SLOTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad = contract_ok ? "ok" :
      (!c.all_ok ? c.first_bad :
       !results_ok ? "results_range" :
       rpc_status != 0 ? "rpc_status" :
       !captured ? "capture" : "close_status");
  hmx_bias_observation_t obs;
  const char *label = "B3_R2_BIAS_CONTRACT_FAILED";
  int i, si, sub, vi;
  char sha[65];
  static const char *const sn[4] = {"S0","S1","S2","S3"};
  static const char *const vn[2] = {"plain","b3"};

  memset(&obs, 0, sizeof(obs));
  if (contract_ok) {
    hmx_bias_observe_host(slots, &obs);
    label = hmx_bias_class_from_observation(&c, &obs);
  } else if (!c.all_ok) {
    label = "B3_R2_BIAS_CONTRACT_FAILED";
  }

  printf("bias_rpc_status=%d\n", rpc_status);
  printf("bias_capture=%d\n", captured);
  printf("bias_contract=%s first_bad=%s first_bad_seed=%d first_bad_sub=%d\n",
         contract_ok ? "PASS" : "FAIL", first_bad,
         c.first_bad_seed, c.first_bad_sub);
  printf("bias_selector mode=%u q_echo=%d seeds=%d\n",
         (unsigned)((unsigned)meta[HMX_BIAS_META_SELECTOR] & 0xFFu),
         c.q_echo, HMX_BIAS_NSEEDS);
  printf("bias_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_BIAS_META_SCHEMA], HMX_BIAS_SCHEMA);
  printf("bias_guards vtcm=0x%x l2=0x%x untouched=%d sentinel_hits=%d\n",
         (unsigned)meta[HMX_BIAS_META_VTCM_GUARD],
         (unsigned)meta[HMX_BIAS_META_L2_GUARD],
         meta[HMX_BIAS_META_UNTOUCHED], meta[HMX_BIAS_META_SENTINEL_HITS]);
  printf("bias_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_BIAS_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_BIAS_META_GUARD_ECHO_L2], HMX_BIAS_EXPECT_ECHO);
  printf("bias_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d results_ok=%d\n",
         meta[HMX_BIAS_META_FAILURE],
         (unsigned)meta[HMX_BIAS_META_FIRST_BAD],
         (unsigned)meta[HMX_BIAS_META_ADDRESS_GATE],
         meta[HMX_BIAS_META_CLEANUP], results_ok);
  printf("bias_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_BIAS_META_BUILD_ID],
         (unsigned)meta[HMX_BIAS_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("bias_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d init_sync=%d\n",
         (unsigned)meta[HMX_BIAS_META_RESTORE_PRE],
         (unsigned)meta[HMX_BIAS_META_RESTORE_POST],
         (unsigned)meta[HMX_BIAS_META_RESTORE_WGT],
         meta[HMX_BIAS_META_RESTORE_MATCH],
         meta[HMX_BIAS_META_TOTAL_SYNC], meta[HMX_BIAS_META_INIT_SYNC]);
  printf("bias_operand_log 0x%08x,0x%08x,0x%08x len=%d bias_loads=%d "
         "rs_pair=0x%08x bias_sets=0x%08x\n",
         (unsigned)meta[HMX_BIAS_META_LOG0],
         (unsigned)meta[HMX_BIAS_META_LOG1],
         (unsigned)meta[HMX_BIAS_META_LOG2],
         meta[HMX_BIAS_META_LOG_LEN], meta[HMX_BIAS_META_BIAS_LOADS],
         (unsigned)meta[HMX_BIAS_META_RS_PAIR],
         (unsigned)meta[HMX_BIAS_META_BIAS_SETS]);
  for (si = 0; si < 8; ++si) {
    printf("bias_seed seed=%d lo=0x%08x hi=0x%08x echo_vtcm=0x%08x "
           "echo_l2=0x%08x\n", si,
           (unsigned)meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_LO],
           (unsigned)meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_HI],
           (unsigned)meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_ECHO_VTCM],
           (unsigned)meta[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_ECHO_L2]);
  }
  for (si = 0; si < 8; ++si) {
    for (sub = 0; sub < 4; ++sub) {
      printf("bias_sub seed=%d sub=%s counts_total=%u counts_plain=%u "
             "counts_b3=%u recon=%d/%d stream=%d/%d prologue=%d/%d sync=%d "
             "fnv=0x%08x,0x%08x,0x%08x,0x%08x\n",
             si, sn[sub],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_TOTAL)],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_PLAIN)],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_B3)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_RECON_LOOPS)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_RECON_VECTORS)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_MID_TILES)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_MID_VECTORS)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_PRO_TILES)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_PRO_VECTORS)],
             meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_SYNC)],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_AHI)],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_ALO)],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_WHI)],
             (unsigned)meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_WLO)]);
    }
  }
  printf("bias_g2 out_of_set_cells=%d first_seed=%d first_sub=%d "
         "first_cell=%d first_obs=0x%04x low=0x%04x high=0x%04x\n",
         obs.out_of_set_cells, obs.out_of_set_seed, obs.out_of_set_sub,
         obs.out_of_set_cell, obs.out_of_set_obs, obs.out_of_set_lo,
         obs.out_of_set_hi);
  printf("bias_g3 fail_count=%d first_seed=%d first_sub=%d "
         "worst_abs=%.9f worst_seed=%d worst_sub=%d threshold=0.05\n",
         obs.g3_fail_count, obs.g3_first_seed, obs.g3_first_sub,
         obs.g3_worst_abs, obs.g3_worst_seed, obs.g3_worst_sub);
  for (si = 0; si < 8; ++si) {
    for (sub = 0; sub < 4; ++sub) {
      for (vi = 0; vi < 2; ++vi) {
        printf("bias_stats seed=%d sub=%s variant=%s mean_ulp=%.9f "
               "mean_abs_ulp=%.9f se_ulp=%.9f over_half=%d n=%d gate=%d\n",
               si, sn[sub], vn[vi], obs.mean[si][sub][vi],
               obs.meanabs[si][sub][vi], obs.se[si][sub][vi],
               obs.over_half[si][sub][vi], HMX_RS_CELLS[sub],
               vi == 1 ? 1 : 0);
      }
    }
  }
  for (si = 0; si < 8; ++si) {
    for (sub = 0; sub < 4; ++sub) {
      const int n = HMX_RS_CELLS[sub];
      for (vi = 0; vi < 2; ++vi) {
        const int b = si * HMX_RS_TOTAL_SLOTS +
                      hmx_rs_slot_base(sub, vi);
        hmx_bias_observed_sha(slots + b, n, sha);
        printf("bias_sha seed=%d sub=%s variant=%s half=pos %s\n", si, sn[sub], vn[vi], sha);
        hmx_bias_observed_sha(slots + b + n, n, sha);
        printf("bias_sha seed=%d sub=%s variant=%s half=neg %s\n", si, sn[sub], vn[vi], sha);
        hmx_bias_observed_sha(slots + b + 2 * n, n, sha);
        printf("bias_sha seed=%d sub=%s variant=%s half=recon %s\n", si, sn[sub], vn[vi], sha);
      }
    }
  }
  printf("bias_label=%s\n", label);
  printf("bias_slots=");
  for (i = 0; i < HMX_BIAS_RESULT_SLOTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\nbias_meta=");
  for (i = 0; i < HMX_BIAS_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif /* HEXATRAIN_HMX_BIAS_HOST_H */
