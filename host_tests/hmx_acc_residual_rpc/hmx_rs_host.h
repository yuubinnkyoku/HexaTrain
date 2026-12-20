// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 50 realshape host observation, per-sub classification and report.

#ifndef HEXATRAIN_HMX_RS_HOST_H
#define HEXATRAIN_HMX_RS_HOST_H

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "hmx_rs_contract.h"
#include "hmx_rs_expected.h"
#include "hmx_mode47_host.h"
#include "fp16_util.h"

typedef struct hmx_rs_sub_obs {
  int boundary_cells;
  int boundary_out_of_set_cells;
  int boundary_out_of_set_slots;
  int boundary_alt_pos_cells;
  int boundary_alt_recon_cells;
  int boundary_alt_any_cells;
  int boundary_exact_cells;
  int nonboundary_bad_cells;
  int nonboundary_bad_slots;
  int both_nonzero_cells;
  int subnormal_bad_cells;
  int other_bad_cells;
  double plain_mae;
  double b3_mae;
  double ratio;
  int improved;
  int equal;
  int worsened;
} hmx_rs_sub_obs_t;

typedef struct hmx_rs_observation {
  hmx_rs_sub_obs_t sub[HMX_RS_SUBCASES];
  int boundary_out_of_set_cells;
  int boundary_out_of_set_slots;
  int boundary_alt_any_cells;
  int boundary_alt_pos_cells;
  int boundary_alt_recon_cells;
  int nonboundary_bad_cells;
  int nonboundary_bad_slots;
  int both_nonzero_cells;
  int subnormal_bad_cells;
  int other_bad_cells;
} hmx_rs_observation_t;

static int hmx_rs_is_subnormal_recon(unsigned r0) {
  return (r0 & 0x7C00u) == 0 && (r0 & 0x03FFu) != 0;
}

static void hmx_rs_observe_host(const int *slots, hmx_rs_observation_t *o) {
  int sub, variant, i;
  memset(o, 0, sizeof(*o));
  for (sub = 0; sub < 4; ++sub) {
    hmx_rs_sub_obs_t *q = &o->sub[sub];
    const int ncell = HMX_RS_CELLS[sub];
    double ep_sum = 0.0, eb_sum = 0.0;
    for (variant = 0; variant < 2; ++variant) {
      const int base = hmx_rs_slot_base(sub, variant);
      const int pb = HMX_RS_POLICY_BASE[sub] + variant * ncell;
      for (i = 0; i < ncell; ++i) {
        unsigned p = (unsigned)slots[base + i] & 0xFFFFu;
        unsigned n = (unsigned)slots[base + ncell + i] & 0xFFFFu;
        unsigned r = (unsigned)slots[base + 2 * ncell + i] & 0xFFFFu;
        const int m = hmx_rs_boundary_mask[pb + i];
        const unsigned p0 = hmx_rs_expected_pos[pb + i];
        const unsigned p1 = hmx_rs_allowed_pos_alt[pb + i];
        const unsigned n0 = hmx_rs_expected_neg[pb + i];
        const unsigned r0 = hmx_rs_expected_recon[pb + i];
        const unsigned r1 = hmx_rs_allowed_recon_alt[pb + i];
        int bad = 0;
        if (p != 0 && n != 0) q->both_nonzero_cells++;
        if (m) {
          const int badp = !(p == p0 || p == p1);
          const int badn = (n != n0);
          const int badr = !(r == r0 || r == r1);
          q->boundary_cells++;
          bad = badp || badn || badr;
          if (!bad) {
            if (p != p0) q->boundary_alt_pos_cells++;
            if (r != r0) q->boundary_alt_recon_cells++;
            if (p != p0 || r != r0) q->boundary_alt_any_cells++;
            else q->boundary_exact_cells++;
          } else {
            q->boundary_out_of_set_cells++;
            q->boundary_out_of_set_slots += badp + badn + badr;
          }
        } else {
          if (p != p0) { bad = 1; q->nonboundary_bad_slots++; }
          if (n != n0) { bad = 1; q->nonboundary_bad_slots++; }
          if (r != r0) { bad = 1; q->nonboundary_bad_slots++; }
          if (bad) q->nonboundary_bad_cells++;
        }
        if (bad) {
          if (hmx_rs_is_subnormal_recon(r0)) q->subnormal_bad_cells++;
          else q->other_bad_cells++;
        }
      }
    }
    /* Numeric gate uses both variants and this sub's oracle (duplicated per
     * variant in hmx_rs_oracle_y). */
    {
      const int pb_plain = HMX_RS_POLICY_BASE[sub];
      const int pb_b3 = pb_plain + ncell;
      const int bplain = hmx_rs_slot_base(sub, 0);
      const int bb3 = hmx_rs_slot_base(sub, 1);
      for (i = 0; i < ncell; ++i) {
        const double pv = fp16_to_double(
            (unsigned)slots[bplain + 2 * ncell + i] & 0xFFFFu) / 64.0;
        const double bv = fp16_to_double(
            (unsigned)slots[bb3 + 2 * ncell + i] & 0xFFFFu) / 64.0;
        const double ep = fabs(pv - hmx_rs_oracle_y[pb_plain + i]);
        const double eb = fabs(bv - hmx_rs_oracle_y[pb_b3 + i]);
        ep_sum += ep;
        eb_sum += eb;
        if (ep - eb > 1e-9) q->improved++;
        else if (eb - ep > 1e-9) q->worsened++;
        else q->equal++;
      }
    }
    q->plain_mae = ep_sum / (double)ncell;
    q->b3_mae = eb_sum / (double)ncell;
    q->ratio = (q->b3_mae > 0.0) ? (q->plain_mae / q->b3_mae) : 0.0;
    o->boundary_out_of_set_cells += q->boundary_out_of_set_cells;
    o->boundary_out_of_set_slots += q->boundary_out_of_set_slots;
    o->boundary_alt_any_cells += q->boundary_alt_any_cells;
    o->boundary_alt_pos_cells += q->boundary_alt_pos_cells;
    o->boundary_alt_recon_cells += q->boundary_alt_recon_cells;
    o->nonboundary_bad_cells += q->nonboundary_bad_cells;
    o->nonboundary_bad_slots += q->nonboundary_bad_slots;
    o->both_nonzero_cells += q->both_nonzero_cells;
    o->subnormal_bad_cells += q->subnormal_bad_cells;
    o->other_bad_cells += q->other_bad_cells;
  }
}

static const char *hmx_rs_contract_failure_class(const hmx_rs_contract_t *c) {
  if (!strcmp(c->first_bad, "operand_log") ||
      !strcmp(c->first_bad, "restore_checksum") ||
      !strcmp(c->first_bad, "stream_counts") ||
      !strcmp(c->first_bad, "operand_fnv"))
    return "B3_R2_REALSHAPE_OPERAND_SUPPLY_BLOCKED";
  if (!strcmp(c->first_bad, "sync_count"))
    return "B3_R2_REALSHAPE_SYNC_UNPROVEN";
  return "B3_R2_REALSHAPE_HOST_CONTRACT_FAILED";
}

static const char *hmx_rs_sub_label(const hmx_rs_sub_obs_t *q) {
  if (q->both_nonzero_cells > 0)
    return "B3_R2_REALSHAPE_LAYOUT_OR_RESOURCE_BLOCKED";
  if (q->boundary_out_of_set_cells > 0)
    return "B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET";
  if (q->nonboundary_bad_cells > 0) {
    if (q->other_bad_cells == 0 && q->subnormal_bad_cells > 0)
      return "B3_R2_REALSHAPE_HVX_SUB_FTZ_OBSERVED";
    return "B3_R2_REALSHAPE_NUMERICAL_BLOCKED";
  }
  if (q->ratio < HMX_RS_RATIO_THRESHOLD || q->worsened != 0)
    return "B3_R2_REALSHAPE_NUMERICAL_BLOCKED";
  return "B3_R2_REALSHAPE_SUPPORTED";
}

static int hmx_rs_sub_label_severity(const char *l) {
  if (!strcmp(l, "B3_R2_REALSHAPE_SUPPORTED")) return 0;
  if (!strcmp(l, "B3_R2_REALSHAPE_HVX_SUB_FTZ_OBSERVED")) return 1;
  if (!strcmp(l, "B3_R2_REALSHAPE_NUMERICAL_BLOCKED")) return 2;
  if (!strcmp(l, "B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET")) return 3;
  if (!strcmp(l, "B3_R2_REALSHAPE_LAYOUT_OR_RESOURCE_BLOCKED")) return 4;
  return 5;
}

static const char *hmx_rs_class_from_observation(
    const hmx_rs_contract_t *c, const hmx_rs_observation_t *o) {
  int s, worst = -1, worst_sev = -1;
  if (!c->all_ok) return hmx_rs_contract_failure_class(c);
  for (s = 0; s < 4; ++s) {
    int sev = hmx_rs_sub_label_severity(hmx_rs_sub_label(&o->sub[s]));
    if (sev > worst_sev) { worst_sev = sev; worst = s; }
  }
  return hmx_rs_sub_label(&o->sub[worst]);
}

static void hmx_rs_observed_sha(const int *slots, int n, char *out_hex) {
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

static int hmx_rs_report(int rpc_status, const int *slots, const int *meta,
                         int captured, int requested_q, int expected_build_id,
                         int close_status) {
  const hmx_rs_contract_t c =
      hmx_rs_contract_check(meta, HMX_RS_METADATA_LEN, requested_q,
                            expected_build_id);
  const int results_ok = hmx_rs_results_ok(slots, HMX_RS_TOTAL_SLOTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad = contract_ok ? "ok" :
      (!c.all_ok ? c.first_bad :
       !results_ok ? "results_range" :
       rpc_status != 0 ? "rpc_status" :
       !captured ? "capture" : "close_status");
  hmx_rs_observation_t obs;
  const char *label = "B3_R2_REALSHAPE_HOST_CONTRACT_FAILED";
  int i, s, v;
  char sha[65];
  static const char *const sn[4] = {"S0", "S1", "S2", "S3"};
  static const char *const vn[2] = {"plain", "b3"};

  memset(&obs, 0, sizeof(obs));
  if (contract_ok) {
    hmx_rs_observe_host(slots, &obs);
    label = hmx_rs_class_from_observation(&c, &obs);
  } else if (!c.all_ok) {
    label = hmx_rs_contract_failure_class(&c);
  }

  printf("rs_rpc_status=%d\n", rpc_status);
  printf("rs_capture=%d\n", captured);
  printf("rs_contract=%s first_bad=%s first_bad_sub=%d\n",
         contract_ok ? "PASS" : "FAIL", first_bad, c.first_bad_sub);
  printf("rs_selector mode=%u q_echo=%d subcases=4 variants=2\n",
         (unsigned)((unsigned)meta[HMX_RS_META_SELECTOR] & 0xFFu),
         c.q_echo);
  printf("rs_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_RS_META_SCHEMA], HMX_RS_SCHEMA);
  printf("rs_guards vtcm=0x%x l2=0x%x untouched=%d sentinel_hits=%d\n",
         (unsigned)meta[HMX_RS_META_VTCM_GUARD],
         (unsigned)meta[HMX_RS_META_L2_GUARD],
         meta[HMX_RS_META_UNTOUCHED], meta[HMX_RS_META_SENTINEL_HITS]);
  printf("rs_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_RS_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_RS_META_GUARD_ECHO_L2],
         HMX_C2_GUARD_ECHO_EXPECTED);
  printf("rs_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d results_ok=%d\n",
         meta[HMX_RS_META_FAILURE],
         (unsigned)meta[HMX_RS_META_FIRST_BAD],
         (unsigned)meta[HMX_RS_META_ADDRESS_GATE],
         meta[HMX_RS_META_CLEANUP], results_ok);
  printf("rs_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_RS_META_BUILD_ID],
         (unsigned)meta[HMX_RS_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("rs_bias loads=%d sets=0x%04x rs_pair=0x%08x bias0=%d bias1=%d\n",
         meta[HMX_RS_META_BIAS_LOADS],
         (unsigned)meta[HMX_RS_META_BIAS_SETS],
         (unsigned)meta[HMX_RS_META_RS_PAIR],
         meta[HMX_RS_META_BIAS0_ADDR], meta[HMX_RS_META_BIAS1_ADDR]);
  printf("rs_operand_log 0x%08x,0x%08x,0x%08x len=%d\n",
         (unsigned)meta[HMX_RS_META_LOG0],
         (unsigned)meta[HMX_RS_META_LOG1],
         (unsigned)meta[HMX_RS_META_LOG2],
         meta[HMX_RS_META_LOG_LEN]);
  printf("rs_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d "
         "total_sync=%d\n",
         (unsigned)meta[HMX_RS_META_RESTORE_PRE],
         (unsigned)meta[HMX_RS_META_RESTORE_POST],
         (unsigned)meta[HMX_RS_META_RESTORE_WGT],
         meta[HMX_RS_META_RESTORE_MATCH],
         meta[HMX_RS_META_TOTAL_SYNC]);

  for (s = 0; s < 4; ++s) {
    const unsigned ct = (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_COUNTS_TOTAL)];
    const unsigned cp = (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_COUNTS_PLAIN)];
    const unsigned cb = (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_COUNTS_B3)];
    printf("rs_sub sub=%s cells=%d counts_total=%u counts_plain=%u "
           "counts_b3=%u recon=%d/%d stream=%d/%d prologue=%d/%d "
           "sync=%d fnv=0x%08x,0x%08x,0x%08x,0x%08x\n",
           sn[s], HMX_RS_CELLS[s], ct, cp, cb,
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_RECON_LOOPS)],
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_RECON_VECTORS)],
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_MID_TILES)],
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_MID_VECTORS)],
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_PRO_TILES)],
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_PRO_VECTORS)],
           meta[HMX_RS_SUB_META(s, HMX_RS_SUB_SYNC)],
           (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_AHI)],
           (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_ALO)],
           (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WHI)],
           (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WLO)]);
    printf("rs_sub_ok sub=%s ok=%d counts_ok=%d fnv_ok=%d sync_ok=%d "
           "first_bad_sub=%d\n",
           sn[s], c.sub_ok[s],
           (int)(ct == HMX_RS_EXPECT_COUNTS_TOTAL[s] &&
                 cp == HMX_RS_EXPECT_COUNTS_PLAIN[s] &&
                 cb == HMX_RS_EXPECT_COUNTS_B3[s] &&
                 meta[HMX_RS_SUB_META(s, HMX_RS_SUB_RECON_LOOPS)] ==
                     HMX_RS_EXPECT_RECON_LOOPS[s] &&
                 meta[HMX_RS_SUB_META(s, HMX_RS_SUB_RECON_VECTORS)] ==
                     HMX_RS_EXPECT_RECON_VECTORS[s]),
           (int)((unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_AHI)] == HMX_RS_EXPECT_FNV[s][0] &&
                 (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_ALO)] == HMX_RS_EXPECT_FNV[s][1] &&
                 (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WHI)] == HMX_RS_EXPECT_FNV[s][2] &&
                 (unsigned)meta[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WLO)] == HMX_RS_EXPECT_FNV[s][3]),
           c.sync_sub_ok[s], c.first_bad_sub);
  }

  for (s = 0; s < 4; ++s) {
    printf("rs_subcase sub=%s boundary_cells=%d boundary_out_of_set=%d "
           "boundary_alt_pos=%d boundary_alt_recon=%d boundary_alt_any=%d "
           "boundary_exact=%d nonboundary_bad_cells=%d nonboundary_bad_slots=%d "
           "both_nonzero=%d subnormal_bad=%d other_bad=%d\n",
           sn[s], obs.sub[s].boundary_cells,
           obs.sub[s].boundary_out_of_set_cells,
           obs.sub[s].boundary_alt_pos_cells,
           obs.sub[s].boundary_alt_recon_cells,
           obs.sub[s].boundary_alt_any_cells,
           obs.sub[s].boundary_exact_cells,
           obs.sub[s].nonboundary_bad_cells,
           obs.sub[s].nonboundary_bad_slots,
           obs.sub[s].both_nonzero_cells,
           obs.sub[s].subnormal_bad_cells,
           obs.sub[s].other_bad_cells);
    printf("rs_numeric sub=%s plain_mae=%.12g b3_mae=%.12g ratio=%.9f "
           "improved=%d equal=%d worsened=%d sub_label=%s\n",
           sn[s], obs.sub[s].plain_mae, obs.sub[s].b3_mae,
           obs.sub[s].ratio, obs.sub[s].improved, obs.sub[s].equal,
           obs.sub[s].worsened, hmx_rs_sub_label(&obs.sub[s]));
    for (v = 0; v < 2; ++v) {
      const int b = hmx_rs_slot_base(s, v);
      const int n = HMX_RS_CELLS[s];
      hmx_rs_observed_sha(slots + b, n, sha);
      printf("rs_sha sub=%s variant=%s half=pos %s\n", sn[s], vn[v], sha);
      hmx_rs_observed_sha(slots + b + n, n, sha);
      printf("rs_sha sub=%s variant=%s half=neg %s\n", sn[s], vn[v], sha);
      hmx_rs_observed_sha(slots + b + 2 * n, n, sha);
      printf("rs_sha sub=%s variant=%s half=recon %s\n", sn[s], vn[v], sha);
    }
  }
  printf("rs_observation boundary_out_of_set_cells=%d "
         "boundary_out_of_set_slots=%d boundary_alt_any_cells=%d "
         "boundary_alt_pos_cells=%d boundary_alt_recon_cells=%d "
         "nonboundary_bad_cells=%d nonboundary_bad_slots=%d "
         "both_nonzero_cells=%d subnormal_bad_cells=%d other_bad_cells=%d\n",
         obs.boundary_out_of_set_cells, obs.boundary_out_of_set_slots,
         obs.boundary_alt_any_cells, obs.boundary_alt_pos_cells,
         obs.boundary_alt_recon_cells, obs.nonboundary_bad_cells,
         obs.nonboundary_bad_slots, obs.both_nonzero_cells,
         obs.subnormal_bad_cells, obs.other_bad_cells);
  printf("rs_label=%s\n", label);
  printf("rs_slots=");
  for (i = 0; i < HMX_RS_TOTAL_SLOTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\nrs_meta=");
  for (i = 0; i < HMX_RS_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif /* HEXATRAIN_HMX_RS_HOST_H */
