// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// N1 HMX accumulator-probe host report and pre-registered classifier.
//
// Classification is per cell (and per signed half).  Digest equality is
// reported but is NOT a gate.  Order (first match wins):
//   N1_CONTRACT_FAILED
//   N1_ACC_EXACT_CONFIRMED
//   N1_ACC_MODEL_IDENTIFIED
//   N1_ACC_BOUNDARY_DEVIATION_UNMODELED
//   N1_ACC_UNMODELED

#ifndef HEXATRAIN_HMX_N1_HOST_H
#define HEXATRAIN_HMX_N1_HOST_H

#include <stdio.h>
#include <string.h>

#include "hmx_n1_contract.h"
#include "hmx_n1_expected.h"
#include "hmx_n1_cases.h"
#include "hmx_mode47_host.h"

typedef struct hmx_n1_observation {
  int model_mismatch_slots[HMX_N1_MODELS]; /* 0..14336, whole battery */
  int model_mismatch_cells[HMX_N1_MODELS]; /* per (cond,decoded index) pairs */
  int model_match_slots[HMX_N1_MODELS];
  int boundary_mismatch_slots;    /* vs M0, boundary mask = 1 */
  int nonboundary_mismatch_slots; /* vs M0, boundary mask = 0 */
  int boundary_mismatch_cells;    /* vs M0, counted once per decoded cell */
  int nonboundary_mismatch_cells;
  int matching_models;            /* number of models with zero mismatch */
  int matched_model;              /* -1 or index when matching_models == 1 */
} hmx_n1_observation_t;

static void hmx_n1_observe_host(const int *slots, hmx_n1_observation_t *o) {
  int c, half, i, m;
  memset(o, 0, sizeof(*o));
  o->matched_model = -1;
  for (m = 0; m < HMX_N1_MODELS; ++m) o->model_match_slots[m] = HMX_N1_RESULT_SLOTS;

  for (c = 0; c < HMX_N1_CONDITIONS; ++c) {
    for (i = 0; i < HMX_N1_CELLS; ++i) {
      int cell_bad[HMX_N1_MODELS];
      int cell_bad0 = 0;
      for (m = 0; m < HMX_N1_MODELS; ++m) cell_bad[m] = 0;
      for (half = 0; half < 2; ++half) {
        const unsigned int obs =
            (unsigned)slots[c * HMX_N1_SLOTS_PER_COND +
                            half * HMX_N1_CELLS + i] & 0xFFFFu;
        for (m = 0; m < HMX_N1_MODELS; ++m) {
          if (obs != (unsigned)hmx_n1_expected[m][c][half][i]) {
            o->model_mismatch_slots[m]++;
            o->model_match_slots[m]--;
            cell_bad[m] = 1;
          }
        }
        if (obs != (unsigned)hmx_n1_expected[0][c][half][i]) {
          cell_bad0 = 1;
          if (hmx_n1_boundary_mask[c][i]) o->boundary_mismatch_slots++;
          else o->nonboundary_mismatch_slots++;
        }
      }
      for (m = 0; m < HMX_N1_MODELS; ++m)
        if (cell_bad[m]) o->model_mismatch_cells[m]++;
      if (cell_bad0) {
        if (hmx_n1_boundary_mask[c][i]) o->boundary_mismatch_cells++;
        else o->nonboundary_mismatch_cells++;
      }
    }
  }
  for (m = 0; m < HMX_N1_MODELS; ++m) {
    if (o->model_mismatch_slots[m] == 0) {
      o->matching_models++;
      o->matched_model = m;
    }
  }
  if (o->matching_models != 1) o->matched_model = -1;
}

static const char *hmx_n1_class_from_obs(const hmx_n1_observation_t *o) {
  if (o->model_mismatch_slots[0] == 0) return "N1_ACC_EXACT_CONFIRMED";
  if (o->matching_models == 1) return "N1_ACC_MODEL_IDENTIFIED";
  if (o->boundary_mismatch_slots > 0 &&
      o->nonboundary_mismatch_slots == 0) {
    return "N1_ACC_BOUNDARY_DEVIATION_UNMODELED";
  }
  return "N1_ACC_UNMODELED";
}

static int hmx_n1_report(int rpc_status, const int *slots, const int *meta,
                         int captured, int requested_q, int expected_build_id,
                         int close_status) {
  const hmx_n1_contract_t c =
      hmx_n1_contract_check(meta, HMX_N1_METADATA_LEN, requested_q,
                            expected_build_id);
  const int results_ok = hmx_n1_results_ok(slots, HMX_N1_RESULT_SLOTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad =
      contract_ok ? "ok"
                  : (!c.all_ok ? c.first_bad
                               : (!results_ok ? "results_range"
                                              : (rpc_status != 0
                                                     ? "rpc_status"
                                                     : (!captured
                                                            ? "capture"
                                                            : "close_status"))));
  hmx_n1_observation_t obs;
  const char *label = "N1_CONTRACT_FAILED";
  int cidx;
  char sha_p[65], sha_n[65];

  memset(&obs, 0, sizeof(obs));
  obs.matched_model = -1;
  if (contract_ok) {
    hmx_n1_observe_host(slots, &obs);
    label = hmx_n1_class_from_obs(&obs);
  }

  printf("n1_rpc_status=%d\n", rpc_status);
  printf("n1_capture=%d\n", captured);
  printf("n1_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("n1_selector mode=%u q_echo=%d conditions=%d\n",
         (unsigned)((unsigned)meta[HMX_N1_META_SELECTOR] & 0xFFu),
         c.q_echo, HMX_N1_CONDITIONS);
  printf("n1_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_SCHEMA], HMX_N1_SCHEMA);
  printf("n1_counts mxclracc=%u mma=%u convert=%u store=%u conditions=%u "
         "readbacks=%u bias_sets=%u bias_loads=%d\n",
         (unsigned)meta[HMX_N1_META_COUNTS_A] & 0xFFu,
         ((unsigned)meta[HMX_N1_META_COUNTS_A] >> 8) & 0xFFu,
         ((unsigned)meta[HMX_N1_META_COUNTS_A] >> 16) & 0xFFu,
         ((unsigned)meta[HMX_N1_META_COUNTS_A] >> 24) & 0xFFu,
         (unsigned)meta[HMX_N1_META_COUNTS_B] & 0xFFu,
         ((unsigned)meta[HMX_N1_META_COUNTS_B] >> 8) & 0xFFu,
         ((unsigned)meta[HMX_N1_META_COUNTS_B] >> 16) & 0xFFu,
         meta[HMX_N1_META_BIAS_LOADS]);
  printf("n1_rs=0x%04x,0x%04x\n",
         (unsigned)meta[HMX_N1_META_RS_PAIR] & 0xFFFFu,
         ((unsigned)meta[HMX_N1_META_RS_PAIR] >> 16) & 0xFFFFu);
  printf("n1_bias_sets=%u,%u\n",
         (unsigned)meta[HMX_N1_META_BIAS_PAIR] & 0xFFu,
         ((unsigned)meta[HMX_N1_META_BIAS_PAIR] >> 8) & 0xFFu);
  printf("n1_store_addresses=%u,%u\n",
         (unsigned)meta[HMX_N1_META_STORE_ADDR_PAIR] & 0xFFFFu,
         ((unsigned)meta[HMX_N1_META_STORE_ADDR_PAIR] >> 16) & 0xFFFFu);
  printf("n1_guards vtcm=0x%x l2=0x%x untouched=%d\n",
         (unsigned)meta[HMX_N1_META_VTCM_GUARD],
         (unsigned)meta[HMX_N1_META_L2_GUARD],
         meta[HMX_N1_META_UNTOUCHED]);
  printf("n1_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_N1_META_GUARD_ECHO_L2],
         HMX_C2_GUARD_ECHO_EXPECTED);
  printf("n1_guard_echo_match vtcm=%d l2=%d\n",
         hmx_c2_u32(meta[HMX_N1_META_GUARD_ECHO_VTCM]) ==
             HMX_C2_GUARD_ECHO_EXPECTED,
         hmx_c2_u32(meta[HMX_N1_META_GUARD_ECHO_L2]) ==
             HMX_C2_GUARD_ECHO_EXPECTED);
  printf("n1_failure=%d first_bad_word=0x%08x\n",
         meta[HMX_N1_META_FAILURE],
         (unsigned)meta[HMX_N1_META_FIRST_BAD]);
  printf("n1_address_gate=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_ADDRESS_GATE],
         HMX_N1_ADDRESS_GATE_PASS);
  printf("n1_cleanup=%d results_ok=%d\n",
         meta[HMX_N1_META_CLEANUP], results_ok);
  printf("n1_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_BUILD_ID],
         (unsigned)meta[HMX_N1_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("n1_fnv_act=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_FNV_ACT], HMX_N1_FNV_ACT);
  printf("n1_fnv_wgt=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_FNV_WGT], HMX_N1_FNV_WGT);
  printf("n1_wtail pre=0x%08x post=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_N1_META_WTAIL_PRE],
         (unsigned)meta[HMX_N1_META_WTAIL_POST],
         HMX_N1_FNV_WTAIL);
  for (cidx = 0; cidx < HMX_N1_CONDITIONS; ++cidx) {
    hmx_c2_observed_sha(slots + cidx * HMX_N1_SLOTS_PER_COND, sha_p);
    hmx_c2_observed_sha(slots + cidx * HMX_N1_SLOTS_PER_COND + HMX_N1_CELLS,
                        sha_n);
    printf("n1_condition c=%d name=%s observed_sha256_pos=%s "
           "observed_sha256_neg=%s\n",
           cidx, hmx_n1_condition_names[cidx], sha_p, sha_n);
  }
  printf("n1_scope=one_build_one_session_seven_conditions_no_performance_"
         "no_full_tile\n");

  if (contract_ok) {
    printf("n1_observation model_mismatch_slots m0=%d m1=%d m2=%d m3=%d\n",
           obs.model_mismatch_slots[0], obs.model_mismatch_slots[1],
           obs.model_mismatch_slots[2], obs.model_mismatch_slots[3]);
    printf("n1_observation model_mismatch_cells m0=%d m1=%d m2=%d m3=%d\n",
           obs.model_mismatch_cells[0], obs.model_mismatch_cells[1],
           obs.model_mismatch_cells[2], obs.model_mismatch_cells[3]);
    printf("n1_boundary_mismatch_slots=%d nonboundary_mismatch_slots=%d\n",
           obs.boundary_mismatch_slots, obs.nonboundary_mismatch_slots);
    printf("n1_boundary_mismatch_cells=%d nonboundary_mismatch_cells=%d\n",
           obs.boundary_mismatch_cells, obs.nonboundary_mismatch_cells);
    printf("n1_matching_models=%d matched_model=%d\n",
           obs.matching_models, obs.matched_model);
    if (obs.matched_model >= 0) {
      printf("n1_identified_model=%s\n",
             hmx_n1_model_names[obs.matched_model]);
    }
  } else {
    printf("n1_observation=SKIPPED_CONTRACT_FAILED\n");
  }
  printf("n1_label=%s\n", label);

  printf("n1_slots=");
  for (cidx = 0; cidx < HMX_N1_RESULT_SLOTS; ++cidx) {
    printf("%s%d", cidx ? "," : "", slots[cidx]);
  }
  printf("\n");
  printf("n1_meta=");
  for (cidx = 0; cidx < HMX_N1_METADATA_LEN; ++cidx) {
    printf("%s%d", cidx ? "," : "", meta[cidx]);
  }
  printf("\n");
  return contract_ok ? 1 : 0;
}

#endif /* HEXATRAIN_HMX_N1_HOST_H */
