// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 49 full-tile device trial host report and registered classifier.
// Classification is per cell against the N1 rev3-informed allowed sets.
// Digest output is diagnostic only and is not a gate.

#ifndef HEXATRAIN_HMX_FT_HOST_H
#define HEXATRAIN_HMX_FT_HOST_H

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "hmx_ft_contract.h"
#include "hmx_ft_expected.h"
#include "hmx_mode47_host.h"
#include "fp16_util.h"

typedef struct hmx_ft_subcase_obs {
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
} hmx_ft_subcase_obs_t;

typedef struct hmx_ft_observation {
  hmx_ft_subcase_obs_t sub[HMX_FT_SUBCASES];
  int boundary_out_of_set_cells;
  int boundary_out_of_set_slots;
  int boundary_alt_pos_cells;
  int boundary_alt_recon_cells;
  int boundary_alt_any_cells;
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
} hmx_ft_observation_t;

static int hmx_ft_is_subnormal_cell(int idx) {
  return idx == 3 * 32 + 30 || idx == 3 * 32 + 31;
}

static void hmx_ft_observe_host(const int *slots, hmx_ft_observation_t *o) {
  int sub, i;
  double ep_sum = 0.0, eb_sum = 0.0;
  memset(o, 0, sizeof(*o));
  for (sub = 0; sub < 2; ++sub) {
    hmx_ft_subcase_obs_t *q = &o->sub[sub];
    const int base = sub * HMX_FT_SLOTS_PER_SUBCASE;
    for (i = 0; i < HMX_FT_CELLS; ++i) {
      unsigned p = (unsigned)slots[base + HMX_FT_RES_POS + i] & 0xFFFFu;
      unsigned n = (unsigned)slots[base + HMX_FT_RES_NEG + i] & 0xFFFFu;
      unsigned r = (unsigned)slots[base + HMX_FT_RES_RECON + i] & 0xFFFFu;
      const int m = hmx_ft_boundary_mask[sub][i];
      const unsigned p0 = hmx_ft_expected_pos[sub][i];
      const unsigned p1 = hmx_ft_allowed_pos_alt[sub][i];
      const unsigned n0 = hmx_ft_expected_neg[sub][i];
      const unsigned r0 = hmx_ft_expected_recon[sub][i];
      const unsigned r1 = hmx_ft_allowed_recon_alt[sub][i];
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
        }
        if (bad) {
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
        if (hmx_ft_is_subnormal_cell(i)) q->subnormal_bad_cells++;
        else q->other_bad_cells++;
      }
    }
    o->boundary_out_of_set_cells += q->boundary_out_of_set_cells;
    o->boundary_out_of_set_slots += q->boundary_out_of_set_slots;
    o->boundary_alt_pos_cells += q->boundary_alt_pos_cells;
    o->boundary_alt_recon_cells += q->boundary_alt_recon_cells;
    o->boundary_alt_any_cells += q->boundary_alt_any_cells;
    o->nonboundary_bad_cells += q->nonboundary_bad_cells;
    o->nonboundary_bad_slots += q->nonboundary_bad_slots;
    o->both_nonzero_cells += q->both_nonzero_cells;
    o->subnormal_bad_cells += q->subnormal_bad_cells;
    o->other_bad_cells += q->other_bad_cells;
  }

  for (i = 0; i < HMX_FT_CELLS; ++i) {
    const double pv =
        fp16_to_double((unsigned)(slots[HMX_FT_RES_RECON + i] & 0xFFFF)) /
        64.0;
    const double bv =
        fp16_to_double((unsigned)(slots[HMX_FT_SLOTS_PER_SUBCASE +
                                        HMX_FT_RES_RECON + i] &
                                   0xFFFF)) /
        64.0;
    const double ep = fabs(pv - hmx_ft_oracle_y[i]);
    const double eb = fabs(bv - hmx_ft_oracle_y[i]);
    ep_sum += ep;
    eb_sum += eb;
    if (ep - eb > 1e-9) o->improved++;
    else if (eb - ep > 1e-9) o->worsened++;
    else o->equal++;
  }
  o->plain_mae = ep_sum / HMX_FT_CELLS;
  o->b3_mae = eb_sum / HMX_FT_CELLS;
  o->ratio = (o->b3_mae > 0.0) ? (o->plain_mae / o->b3_mae) : 0.0;
}

static const char *hmx_ft_contract_failure_class(const hmx_ft_contract_t *c) {
  if (!strcmp(c->first_bad, "operand_log") ||
      !strcmp(c->first_bad, "restore_checksum") ||
      !strcmp(c->first_bad, "stream_counts") ||
      !strcmp(c->first_bad, "operand_fnv"))
    return "B3_R2_OPERAND_SUPPLY_BLOCKED";
  if (!strcmp(c->first_bad, "sync_count"))
    return "B3_R2_SYNC_UNPROVEN";
  return "B3_R2_HOST_CONTRACT_FAILED";
}

static const char *hmx_ft_class_from_observation(
    const hmx_ft_contract_t *c, const hmx_ft_observation_t *o) {
  if (!c->all_ok) return hmx_ft_contract_failure_class(c);
  if (o->both_nonzero_cells > 0) return "B3_R2_LAYOUT_OR_RESOURCE_BLOCKED";
  if (o->boundary_out_of_set_cells > 0)
    return "B3_R2_BOUNDARY_DEVIATION_OUT_OF_SET";
  if (o->nonboundary_bad_cells > 0) {
    if (o->other_bad_cells == 0 && o->subnormal_bad_cells > 0)
      return "B3_R2_HVX_SUB_FTZ_OBSERVED";
    return "B3_R2_NUMERICAL_BLOCKED";
  }
  if (o->ratio < 1.80 || o->worsened != 0) return "B3_R2_NUMERICAL_BLOCKED";
  return "B3_R2_FULL_TILE_SUPPORTED";
}

static int hmx_ft_report(int rpc_status, const int *slots, const int *meta,
                         int captured, int requested_q, int expected_build_id,
                         int close_status) {
  const hmx_ft_contract_t c =
      hmx_ft_contract_check(meta, HMX_FT_METADATA_LEN, requested_q,
                            expected_build_id);
  const int results_ok = hmx_ft_results_ok(slots, HMX_FT_RESULT_SLOTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad = contract_ok ? "ok" :
      (!c.all_ok ? c.first_bad :
       !results_ok ? "results_range" :
       rpc_status != 0 ? "rpc_status" :
       !captured ? "capture" : "close_status");
  hmx_ft_observation_t obs;
  const char *label = "B3_R2_HOST_CONTRACT_FAILED";
  int i, s;
  char sha[65];
  const char *subnames[2] = {"P", "B"};

  memset(&obs, 0, sizeof(obs));
  if (contract_ok) {
    hmx_ft_observe_host(slots, &obs);
    label = hmx_ft_class_from_observation(&c, &obs);
  } else if (!c.all_ok) {
    label = hmx_ft_contract_failure_class(&c);
  }

  printf("ft_rpc_status=%d\n", rpc_status);
  printf("ft_capture=%d\n", captured);
  printf("ft_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("ft_selector mode=%u q_echo=%d subcases=%d\n",
         (unsigned)((unsigned)meta[HMX_FT_META_SELECTOR] & 0xFFu),
         c.q_echo, HMX_FT_SUBCASES);
  printf("ft_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_FT_META_SCHEMA], HMX_FT_SCHEMA);
  printf("ft_counts total mxclracc=%u mma=%u convert=%u store=%u\n",
         (unsigned)meta[HMX_FT_META_COUNTS_TOTAL] & 0xFFu,
         ((unsigned)meta[HMX_FT_META_COUNTS_TOTAL] >> 8) & 0xFFu,
         ((unsigned)meta[HMX_FT_META_COUNTS_TOTAL] >> 16) & 0xFFu,
         ((unsigned)meta[HMX_FT_META_COUNTS_TOTAL] >> 24) & 0xFFu);
  printf("ft_counts_p mxclracc=1 mma=1 convert=2 store=2\n");
  printf("ft_counts_b mxclracc=1 mma=3 convert=2 store=2\n");
  printf("ft_recon loops=%d vectors=%d\n",
         meta[HMX_FT_META_RECON_LOOPS], meta[HMX_FT_META_RECON_VECTORS]);
  printf("ft_rs=0x%04x,0x%04x bias_sets=%u,%u bias_loads=%d\n",
         (unsigned)meta[HMX_FT_META_RS_PAIR] & 0xFFFFu,
         ((unsigned)meta[HMX_FT_META_RS_PAIR] >> 16) & 0xFFFFu,
         (unsigned)meta[HMX_FT_META_BIAS_SETS] & 0xFFu,
         ((unsigned)meta[HMX_FT_META_BIAS_SETS] >> 8) & 0xFFu,
         meta[HMX_FT_META_BIAS_LOADS]);
  printf("ft_guards vtcm=0x%x l2=0x%x untouched=%d sentinel_hits=%d\n",
         (unsigned)meta[HMX_FT_META_VTCM_GUARD],
         (unsigned)meta[HMX_FT_META_L2_GUARD],
         meta[HMX_FT_META_UNTOUCHED],
         meta[HMX_FT_META_SENTINEL_HITS]);
  printf("ft_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_FT_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_FT_META_GUARD_ECHO_L2],
         HMX_C2_GUARD_ECHO_EXPECTED);
  printf("ft_failure=%d first_bad_word=0x%08x address_gate=0x%08x "
         "cleanup=%d results_ok=%d\n",
         meta[HMX_FT_META_FAILURE],
         (unsigned)meta[HMX_FT_META_FIRST_BAD],
         (unsigned)meta[HMX_FT_META_ADDRESS_GATE],
         meta[HMX_FT_META_CLEANUP], results_ok);
  printf("ft_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_FT_META_BUILD_ID],
         (unsigned)meta[HMX_FT_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("ft_operand_log 0x%08x,0x%08x,0x%08x len=%d\n",
         (unsigned)meta[HMX_FT_META_LOG0],
         (unsigned)meta[HMX_FT_META_LOG1],
         (unsigned)meta[HMX_FT_META_LOG2],
         meta[HMX_FT_META_LOG_LEN]);
  printf("ft_restore fnv_pre=0x%08x fnv_post=0x%08x wgt=0x%08x match=%d\n",
         (unsigned)meta[HMX_FT_META_RESTORE_FNV_PRE],
         (unsigned)meta[HMX_FT_META_RESTORE_FNV_POST],
         (unsigned)meta[HMX_FT_META_RESTORE_WGT_FNV],
         meta[HMX_FT_META_RESTORE_MATCH]);
  printf("ft_stream midkernel_tiles=%d midkernel_vectors=%d "
         "prologue_tiles=%d prologue_vectors=%d sync_count=%d\n",
         meta[HMX_FT_META_MIDKERNEL_TILES],
         meta[HMX_FT_META_MIDKERNEL_VECTORS],
         meta[HMX_FT_META_PROLOGUE_TILES],
         meta[HMX_FT_META_PROLOGUE_VECTORS],
         meta[HMX_FT_META_SYNC_COUNT]);
  printf("ft_fnv p_act=0x%08x p_wgt=0x%08x ahi=0x%08x alo=0x%08x "
         "whi=0x%08x wlo=0x%08x\n",
         (unsigned)meta[HMX_FT_META_FNV_P_ACT],
         (unsigned)meta[HMX_FT_META_FNV_P_WGT],
         (unsigned)meta[HMX_FT_META_FNV_AHI],
         (unsigned)meta[HMX_FT_META_FNV_ALO],
         (unsigned)meta[HMX_FT_META_FNV_WHI],
         (unsigned)meta[HMX_FT_META_FNV_WLO]);

  for (s = 0; s < 2; ++s) {
    const int base = s * HMX_FT_SLOTS_PER_SUBCASE;
    printf("ft_subcase sub=%s boundary_cells=%d boundary_out_of_set=%d "
           "boundary_alt_pos=%d boundary_alt_recon=%d boundary_alt_any=%d "
           "boundary_exact=%d nonboundary_bad_cells=%d nonboundary_bad_slots=%d "
           "both_nonzero=%d subnormal_bad=%d other_bad=%d\n",
           subnames[s], obs.sub[s].boundary_cells,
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
    hmx_c2_observed_sha(slots + base + HMX_FT_RES_POS, sha);
    printf("ft_sha sub=%s half=pos %s\n", subnames[s], sha);
    hmx_c2_observed_sha(slots + base + HMX_FT_RES_NEG, sha);
    printf("ft_sha sub=%s half=neg %s\n", subnames[s], sha);
    hmx_c2_observed_sha(slots + base + HMX_FT_RES_RECON, sha);
    printf("ft_sha sub=%s half=recon %s\n", subnames[s], sha);
  }
  printf("ft_observation boundary_out_of_set_cells=%d "
         "boundary_out_of_set_slots=%d boundary_alt_any_cells=%d "
         "boundary_alt_pos_cells=%d boundary_alt_recon_cells=%d "
         "nonboundary_bad_cells=%d nonboundary_bad_slots=%d "
         "both_nonzero_cells=%d subnormal_bad_cells=%d other_bad_cells=%d\n",
         obs.boundary_out_of_set_cells, obs.boundary_out_of_set_slots,
         obs.boundary_alt_any_cells, obs.boundary_alt_pos_cells,
         obs.boundary_alt_recon_cells, obs.nonboundary_bad_cells,
         obs.nonboundary_bad_slots, obs.both_nonzero_cells,
         obs.subnormal_bad_cells, obs.other_bad_cells);
  printf("ft_numeric plain_mae=%.12g b3_mae=%.12g ratio=%.9f "
         "improved=%d equal=%d worsened=%d\n",
         obs.plain_mae, obs.b3_mae, obs.ratio,
         obs.improved, obs.equal, obs.worsened);
  printf("ft_label=%s\n", label);

  printf("ft_slots=");
  for (i = 0; i < HMX_FT_RESULT_SLOTS; ++i)
    printf("%s%d", i ? "," : "", slots[i]);
  printf("\nft_meta=");
  for (i = 0; i < HMX_FT_METADATA_LEN; ++i)
    printf("%s%d", i ? "," : "", meta[i]);
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif /* HEXATRAIN_HMX_FT_HOST_H */
