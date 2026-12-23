// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// ACCUM-1 host: G2 both-sided ±1 recon sanity, G3a/G3b/G3c bias/flatness
// gates, boundary-band deviation census (report-only), classification.

#ifndef HEXATRAIN_HMX_ACCUM_HOST_H
#define HEXATRAIN_HMX_ACCUM_HOST_H

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "hmx_accum_contract.h"
#include "hmx_accum_expected.h"
#include "hmx_rs_host.h"

static const int HMX_ACCUM_GATE_IDX[5] = {0, 1, 3, 7, 15};

typedef struct hmx_accum_observation {
  int out_of_set_cells;
  int out_of_set_seed, out_of_set_prefix, out_of_set_cell;
  unsigned out_of_set_obs, out_of_set_lo, out_of_set_hi;
  int g3a_fail_count;
  int g3a_first_seed, g3a_first_prefix;
  int g3b_bad, g3c_fail;
  int g3_growth;
  double mean[8][16];
  double meanabs[8][16];
  double pooled_mean[16];
  double pooled_meanabs[16];
  double max_abs_mean;
  int max_abs_seed, max_abs_prefix;
  double meanabs_delta_16_1;
  int boundary_cells[16];
  int boundary_b3_dev[16];
  int boundary_plain_dev[16];
  int boundary_total;
  int boundary_b3_dev_total;
  int boundary_plain_dev_total;
} hmx_accum_observation_t;

static double hmx_accum_ulp_from_bits(unsigned bits) {
  const unsigned e = (bits >> 10) & 0x1Fu;
  return ldexp(1.0, e == 0 ? -24 : (int)e - 25);
}

static int hmx_accum_is_gate_idx(int idx) {
  int i;
  for (i = 0; i < 5; ++i) if (idx == HMX_ACCUM_GATE_IDX[i]) return 1;
  return 0;
}

static void hmx_accum_observe_host_scale(const int *slots, int slot_offset,
                                         double scale, unsigned base_shift,
                                         hmx_accum_observation_t *o) {
  const int *s = slots + slot_offset;
  int si, v, j, c, gi;
  memset(o, 0, sizeof(*o));
  o->out_of_set_seed = o->out_of_set_prefix = o->out_of_set_cell = -1;
  o->g3a_first_seed = o->g3a_first_prefix = -1;
  o->max_abs_seed = o->max_abs_prefix = -1;

  for (si = 0; si < 8; ++si) {
    for (v = 0; v < 2; ++v) {
      for (j = 0; j < 16; ++j) {
        const int pblock = ((si * 2 + v) * 16 + j) * 1024;
        const int rblock = (((si * 2 + v) * 16 + j) * 3 + 2) * 1024;
        double sum = 0.0, sumabs = 0.0;
        for (c = 0; c < 1024; ++c) {
          const unsigned obs = (unsigned)s[rblock + c] & 0xFFFFu;
          const double d = fp16_to_double(obs);
          const double e = (d - scale * hmx_accum_oracle_y[pblock + c]) /
                           hmx_accum_ulp_from_bits(obs);
          const unsigned bval =
              (hmx_accum_baseline[pblock + c] - base_shift) & 0xFFFFu;
          sum += e; sumabs += fabs(e);
          if (v == 1) {
            const unsigned lo = (bval - 1u) & 0xFFFFu;
            const unsigned hi = (bval + 1u) & 0xFFFFu;
            if (obs < lo || obs > hi) {
              if (o->out_of_set_cells == 0) {
                o->out_of_set_seed = si; o->out_of_set_prefix = j + 1;
                o->out_of_set_cell = c; o->out_of_set_obs = obs;
                o->out_of_set_lo = lo; o->out_of_set_hi = hi;
              }
              ++o->out_of_set_cells;
            }
          }
        }
        o->mean[si][j] = sum / 1024.0;
        o->meanabs[si][j] = sumabs / 1024.0;
        if (v == 1) {
          o->pooled_mean[j] += sum / (8.0 * 1024.0);
          o->pooled_meanabs[j] += sumabs / (8.0 * 1024.0);
          if (fabs(o->mean[si][j]) > o->max_abs_mean) {
            o->max_abs_mean = fabs(o->mean[si][j]);
            o->max_abs_seed = si; o->max_abs_prefix = j + 1;
          }
        }
        if (v == 1) {
          for (c = 0; c < 1024; ++c) {
            if (hmx_accum_boundary_mask[pblock + c] &&
                ((unsigned)s[rblock + c] & 0xFFFFu) !=
                    ((hmx_accum_baseline[pblock + c] - base_shift) & 0xFFFFu)) {
              ++o->boundary_b3_dev[j];
            }
          }
        } else {
          for (c = 0; c < 1024; ++c) {
            if (hmx_accum_boundary_mask[pblock + c] &&
                ((unsigned)s[rblock + c] & 0xFFFFu) !=
                    ((hmx_accum_baseline[pblock + c] - base_shift) & 0xFFFFu)) {
              ++o->boundary_plain_dev[j];
            }
          }
        }
        for (c = 0; c < 1024; ++c)
          if (hmx_accum_boundary_mask[pblock + c]) ++o->boundary_cells[j];
      }
    }
  }
  for (j = 0; j < 16; ++j) {
    o->boundary_b3_dev_total += o->boundary_b3_dev[j];
    o->boundary_plain_dev_total += o->boundary_plain_dev[j];
  }
  /* boundary_cells[] was accumulated while v looped twice; halve to the
     unique (seed×prefix×cell) B3 count (mask is identical per variant). */
  for (j = 0; j < 16; ++j) {
    o->boundary_cells[j] /= 2;
    o->boundary_total += o->boundary_cells[j];
  }

  for (si = 0; si < 8; ++si) {
    for (gi = 0; gi < 5; ++gi) {
      const int j = HMX_ACCUM_GATE_IDX[gi];
      if (fabs(o->mean[si][j]) >= 0.05) {
        ++o->g3a_fail_count;
        if (o->g3a_first_seed < 0) {
          o->g3a_first_seed = si; o->g3a_first_prefix = j + 1;
        }
      }
    }
  }
  for (gi = 0; gi < 5; ++gi) {
    const double a = o->pooled_meanabs[HMX_ACCUM_GATE_IDX[gi]];
    if (a < 0.20 || a > 0.35) o->g3b_bad = 1;
  }
  o->meanabs_delta_16_1 = o->pooled_meanabs[15] - o->pooled_meanabs[0];
  o->g3c_fail = o->meanabs_delta_16_1 >= 0.05;
  {
    int nondec = 1, mean_growth = 0;
    for (gi = 0; gi < 4; ++gi)
      if (o->pooled_meanabs[HMX_ACCUM_GATE_IDX[gi]] >
          o->pooled_meanabs[HMX_ACCUM_GATE_IDX[gi + 1]]) nondec = 0;
    for (si = 0; si < 8; ++si) {
      int seed_nondec = 1;
      for (gi = 0; gi < 4; ++gi)
        if (fabs(o->mean[si][HMX_ACCUM_GATE_IDX[gi]]) >
            fabs(o->mean[si][HMX_ACCUM_GATE_IDX[gi + 1]]) + 1e-15)
          seed_nondec = 0;
      if (seed_nondec && fabs(o->mean[si][15]) >= 0.05) mean_growth = 1;
    }
    o->g3_growth = (nondec && (o->g3b_bad || o->g3c_fail)) || mean_growth;
  }
}

static void hmx_accum_observe_host(const int *slots,
                                   hmx_accum_observation_t *o) {
  hmx_accum_observe_host_scale(slots, 0, 64.0, 0u, o);
}

static const char *hmx_accum_class_from_observation(
    const hmx_accum_contract_t *c, const hmx_accum_observation_t *o) {
  if (!c->all_ok) return "B3_R2_ACC_CONTRACT_FAILED";
  if (o->out_of_set_cells > 0) return "B3_R2_ACC_CELL_OUT_OF_SET";
  if (o->g3a_fail_count || o->g3b_bad || o->g3c_fail)
    return o->g3_growth ? "B3_R2_ACC_ERROR_GROWTH_DETECTED"
                        : "B3_R2_ACC_OUT_OF_BAND";
  return "B3_R2_ACC_ROUNDING_DOMINATED";
}

static void hmx_accum_observed_sha(const int *slots, int n, char *out_hex) {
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

static int hmx_accum_report(int rpc_status, const int *slots,
                            const int *meta, int captured, int requested_q,
                            int expected_build_id, int close_status) {
  const hmx_accum_contract_t c = hmx_accum_contract_check(
      meta, HMX_ACCUM_METADATA_LEN, requested_q, expected_build_id,
      &hmx_accum_step_fnv[0][0][0]);
  const int results_ok = hmx_accum_results_ok(slots, HMX_ACCUM_RESULT_INTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad = contract_ok ? "ok" :
      (!c.all_ok ? c.first_bad : !results_ok ? "results_range" :
       rpc_status != 0 ? "rpc_status" : !captured ? "capture" : "close_status");
  hmx_accum_observation_t o;
  hmx_accum_observation_t o32;
  const char *label = "B3_R2_ACC_CONTRACT_FAILED";
  const char *label32 = "B3_R2_ACC_CONTRACT_FAILED";
  int i, si, v, j, head;
  char sha[65];
  static const char *const vn[2] = {"plain", "b3"};
  memset(&o, 0, sizeof(o));
  memset(&o32, 0, sizeof(o32));
  if (contract_ok) {
    hmx_accum_observe_host(slots, &o);
    label = hmx_accum_class_from_observation(&c, &o);
    hmx_accum_observe_host_scale(slots, HMX_ACCUM_RESULT_INTS64, 32.0,
                                 0x0400u, &o32);
    label32 = hmx_accum_class_from_observation(&c, &o32);
  }

  printf("accum_rpc_status=%d\n", rpc_status);
  printf("accum_capture=%d\n", captured);
  printf("accum_contract=%s first_bad=%s first_bad_seed=%d "
         "first_bad_variant=%d\n", contract_ok ? "PASS" : "FAIL", first_bad,
         c.first_bad_seed, c.first_bad_variant);
  printf("accum_selector mode=%u q_echo=%d seeds=%d K=%d gate_points=%d\n",
         (unsigned)((unsigned)meta[HMX_ACCUM_META_SELECTOR] & 0xFFu),
         c.q_echo, HMX_ACCUM_NSEEDS, HMX_ACCUM_K, HMX_ACCUM_GATE_POINTS);
  printf("accum_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_ACCUM_META_SCHEMA], HMX_ACCUM_SCHEMA);
  printf("accum_guards vtcm=0x%x l2=0x%x untouched=%d sentinel_hits=%d\n",
         (unsigned)meta[HMX_ACCUM_META_VTCM_GUARD],
         (unsigned)meta[HMX_ACCUM_META_L2_GUARD],
         meta[HMX_ACCUM_META_UNTOUCHED],
         meta[HMX_ACCUM_META_SENTINEL_HITS]);
  printf("accum_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_ACCUM_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_ACCUM_META_GUARD_ECHO_L2], HMX_ACCUM_EXPECT_ECHO);
  printf("accum_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d results_ok=%d\n", meta[HMX_ACCUM_META_FAILURE],
         (unsigned)meta[HMX_ACCUM_META_FIRST_BAD],
         (unsigned)meta[HMX_ACCUM_META_ADDRESS_GATE],
         meta[HMX_ACCUM_META_CLEANUP], results_ok);
  printf("accum_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_ACCUM_META_BUILD_ID],
         (unsigned)meta[HMX_ACCUM_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("accum_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d init_sync=%d\n",
         (unsigned)meta[HMX_ACCUM_META_RESTORE_PRE],
         (unsigned)meta[HMX_ACCUM_META_RESTORE_POST],
         (unsigned)meta[HMX_ACCUM_META_RESTORE_WGT],
         meta[HMX_ACCUM_META_RESTORE_MATCH],
         meta[HMX_ACCUM_META_TOTAL_SYNC], meta[HMX_ACCUM_META_INIT_SYNC]);
  printf("accum_operand_log 0x%08x,0x%08x,0x%08x len=%d bias_loads=%d "
         "rs_pair=0x%08x bias_sets=0x%08x\n",
         (unsigned)meta[HMX_ACCUM_META_LOG0],
         (unsigned)meta[HMX_ACCUM_META_LOG1],
         (unsigned)meta[HMX_ACCUM_META_LOG2],
         meta[HMX_ACCUM_META_LOG_LEN], meta[HMX_ACCUM_META_BIAS_LOADS],
         (unsigned)meta[HMX_ACCUM_META_RS_PAIR],
         (unsigned)meta[HMX_ACCUM_META_BIAS_SETS]);
  printf("accum_cvt32_meta rs_pair=0x%08x rs_pair32=0x%08x bias2_addr=%d "
         "bias3_addr=%d\n",
         (unsigned)meta[HMX_ACCUM_META_RS_PAIR],
         (unsigned)meta[HMX_ACCUM_META_RS_PAIR32],
         meta[HMX_ACCUM_META_BIAS2_ADDR],
         meta[HMX_ACCUM_META_BIAS3_ADDR]);
  for (si = 0; si < 8; ++si) {
    printf("accum_seed seed=%d lo=0x%08x hi=0x%08x echo_vtcm=0x%08x "
           "echo_l2=0x%08x\n", si,
           (unsigned)meta[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_LO],
           (unsigned)meta[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_HI],
           (unsigned)meta[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_ECHO_VTCM],
           (unsigned)meta[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_ECHO_L2]);
  }
  for (si = 0; si < 8; ++si) {
    for (v = 0; v < 2; ++v) {
      const int b = HMX_ACCUM_META_COUNT_BASE + (si * 2 + v) * 16;
      printf("accum_variant seed=%d variant=%s mma=%d cvt=%d store=%d "
             "sync=%d mx=%d recon=%d/%d prologue=%d/%d stream=%d/%d "
             "mma_plain=%d mma_b3=%d\n", si, vn[v],
             meta[b + HMX_ACCUM_V_MMA], meta[b + HMX_ACCUM_V_CVT],
             meta[b + HMX_ACCUM_V_STORE], meta[b + HMX_ACCUM_V_SYNC],
             meta[b + HMX_ACCUM_V_MX], meta[b + HMX_ACCUM_V_RECON_LOOPS],
             meta[b + HMX_ACCUM_V_RECON_VECTORS],
             meta[b + HMX_ACCUM_V_PRO_TILES], meta[b + HMX_ACCUM_V_PRO_VECTORS],
             meta[b + HMX_ACCUM_V_MID_TILES], meta[b + HMX_ACCUM_V_MID_VECTORS],
             meta[b + HMX_ACCUM_V_MMA_PLAIN], meta[b + HMX_ACCUM_V_MMA_B3]);
    }
  }
  printf("accum_g2 out_of_set_cells=%d first_seed=%d first_prefix=%d "
         "first_cell=%d first_obs=0x%04x low=0x%04x high=0x%04x\n",
         o.out_of_set_cells, o.out_of_set_seed, o.out_of_set_prefix,
         o.out_of_set_cell, o.out_of_set_obs, o.out_of_set_lo, o.out_of_set_hi);
  printf("accum_g3 g3a_fail=%d first_seed=%d first_prefix=%d g3b_bad=%d "
         "g3c_fail=%d delta=%.12f worst_abs=%.9f worst_seed=%d "
         "worst_prefix=%d\n", o.g3a_fail_count, o.g3a_first_seed,
         o.g3a_first_prefix, o.g3b_bad, o.g3c_fail, o.meanabs_delta_16_1,
         o.max_abs_mean, o.max_abs_seed, o.max_abs_prefix);
  printf("accum_cvt32_g2 out_of_set_cells=%d first_seed=%d first_prefix=%d "
         "first_cell=%d first_obs=0x%04x low=0x%04x high=0x%04x\n",
         o32.out_of_set_cells, o32.out_of_set_seed, o32.out_of_set_prefix,
         o32.out_of_set_cell, o32.out_of_set_obs, o32.out_of_set_lo,
         o32.out_of_set_hi);
  printf("accum_cvt32_g3 g3a_fail=%d first_seed=%d first_prefix=%d g3b_bad=%d "
         "g3c_fail=%d delta=%.12f worst_abs=%.9f worst_seed=%d "
         "worst_prefix=%d\n", o32.g3a_fail_count, o32.g3a_first_seed,
         o32.g3a_first_prefix, o32.g3b_bad, o32.g3c_fail,
         o32.meanabs_delta_16_1, o32.max_abs_mean, o32.max_abs_seed,
         o32.max_abs_prefix);
  printf("accum_cvt32_label=%s\n", label32);
  for (si = 0; si < 8; ++si) {
    for (j = 0; j < 16; ++j) {
      printf("accum_stats seed=%d prefix=%d mean_ulp=%.12f "
             "mean_abs_ulp=%.12f gate=%d\n", si, j + 1,
             o.mean[si][j], o.meanabs[si][j],
             hmx_accum_is_gate_idx(j));
      printf("accum_cvt32_stats seed=%d prefix=%d mean_ulp=%.12f "
             "mean_abs_ulp=%.12f gate=%d\n", si, j + 1,
             o32.mean[si][j], o32.meanabs[si][j],
             hmx_accum_is_gate_idx(j));
    }
  }
  for (j = 0; j < 16; ++j) {
    printf("accum_boundary prefix=%d boundary_cells=%d b3_dev=%d "
           "plain_dev=%d\n", j + 1, o.boundary_cells[j],
           o.boundary_b3_dev[j], o.boundary_plain_dev[j]);
  }
  printf("accum_boundary_total boundary_cells=%d b3_dev=%d plain_dev=%d\n",
         o.boundary_total, o.boundary_b3_dev_total,
         o.boundary_plain_dev_total);
  printf("accum_cvt32_boundary_total boundary_cells=%d b3_dev=%d plain_dev=%d\n",
         o32.boundary_total, o32.boundary_b3_dev_total,
         o32.boundary_plain_dev_total);
  printf("accum_pooled");
  for (j = 0; j < 16; ++j)
    printf(" n=%d:mean_ulp=%.12f,mean_abs_ulp=%.12f", j + 1,
           o.pooled_mean[j], o.pooled_meanabs[j]);
  printf("\n");
  printf("accum_cvt32_pooled");
  for (j = 0; j < 16; ++j)
    printf(" n=%d:mean_ulp=%.12f,mean_abs_ulp=%.12f", j + 1,
           o32.pooled_mean[j], o32.pooled_meanabs[j]);
  printf("\n");
  for (si = 0; si < 8; ++si) {
    for (v = 0; v < 2; ++v) {
      for (j = 0; j < 16; ++j) {
        int blk=((si*2+v)*16+j);
        head=blk*3*1024;
        hmx_accum_observed_sha(slots+head, 1024, sha);
        printf("accum_sha seed=%d variant=%s prefix=%d half=pos %s\n",
               si, vn[v], j+1, sha);
        hmx_accum_observed_sha(slots+head+1024, 1024, sha);
        printf("accum_sha seed=%d variant=%s prefix=%d half=neg %s\n",
               si, vn[v], j+1, sha);
        hmx_accum_observed_sha(slots+head+2048, 1024, sha);
        printf("accum_sha seed=%d variant=%s prefix=%d half=recon %s\n",
               si, vn[v], j+1, sha);
        hmx_accum_observed_sha(slots+head+HMX_ACCUM_RESULT_INTS64, 1024, sha);
        printf("accum_sha32 seed=%d variant=%s prefix=%d half=pos %s\n",
               si, vn[v], j+1, sha);
        hmx_accum_observed_sha(slots+head+HMX_ACCUM_RESULT_INTS64+1024, 1024, sha);
        printf("accum_sha32 seed=%d variant=%s prefix=%d half=neg %s\n",
               si, vn[v], j+1, sha);
        hmx_accum_observed_sha(slots+head+HMX_ACCUM_RESULT_INTS64+2048, 1024, sha);
        printf("accum_sha32 seed=%d variant=%s prefix=%d half=recon %s\n",
               si, vn[v], j+1, sha);
      }
    }
  }
  printf("accum_label=%s\n", label);
  printf("accum_slots=");
  for (i = 0; i < HMX_ACCUM_RESULT_INTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\naccum_meta=");
  for (i = 0; i < HMX_ACCUM_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif
