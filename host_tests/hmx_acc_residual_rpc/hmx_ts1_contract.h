// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-1: 24-step closed-loop training-step probe on B3/R2 (Mode 52).
// schema 0x0C2A5014, stamp 0x0C2A6011.

#ifndef HEXATRAIN_HMX_TS1_CONTRACT_H
#define HEXATRAIN_HMX_TS1_CONTRACT_H

#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_TS1_MODE 52
#define HMX_TS1_Q 6
#define HMX_TS1_Q_FIRST 6
#define HMX_TS1_Q_LAST 6
#define HMX_TS1_SCHEMA 0x0C2A5014u
#define HMX_TS1_TRIALS 1
#define HMX_TS1_CELLS 1024
#define HMX_TS1_STEPS 24
#define HMX_TS1_RESULT_INTS 73728
#define HMX_TS1_P_BASE 0
#define HMX_TS1_H_BASE 24576
#define HMX_TS1_L_BASE 49152
#define HMX_TS1_METADATA_LEN 1024
#define HMX_TS1_META_CUM_P_BASE 64
#define HMX_TS1_META_CUM_B_BASE 80
#define HMX_TS1_META_STEP_P_BASE 96
#define HMX_TS1_META_STEP_B_BASE 480
#define HMX_TS1_META_STEP_STRIDE 16

enum hmx_ts1_meta_index {
  HMX_TS1_META_BUILD_ID = 9,
  HMX_TS1_META_SELECTOR = 10,
  HMX_TS1_META_SCHEMA = 11,
  HMX_TS1_META_BUILD_ID2 = 12,
  HMX_TS1_META_SENTINEL_HITS = 13,
  HMX_TS1_META_FAILURE = 14,
  HMX_TS1_META_FIRST_BAD = 15,
  HMX_TS1_META_ADDRESS_GATE = 16,
  HMX_TS1_META_CLEANUP = 17,
  HMX_TS1_META_VTCM_GUARD = 18,
  HMX_TS1_META_L2_GUARD = 19,
  HMX_TS1_META_UNTOUCHED = 20,
  HMX_TS1_META_GUARD_ECHO_VTCM = 21,
  HMX_TS1_META_GUARD_ECHO_L2 = 22,
  HMX_TS1_META_LOG0 = 23,
  HMX_TS1_META_LOG1 = 24,
  HMX_TS1_META_LOG2 = 25,
  HMX_TS1_META_LOG_LEN = 26,
  HMX_TS1_META_BIAS_LOADS = 27,
  HMX_TS1_META_RS_PAIR = 28,
  HMX_TS1_META_BIAS_SETS = 29,
  HMX_TS1_META_BIAS0_ADDR = 30,
  HMX_TS1_META_BIAS1_ADDR = 31,
  HMX_TS1_META_RESTORE_PRE = 32,
  HMX_TS1_META_RESTORE_POST = 33,
  HMX_TS1_META_RESTORE_WGT = 34,
  HMX_TS1_META_RESTORE_MATCH = 35,
  HMX_TS1_META_TOTAL_SYNC = 36,
  HMX_TS1_META_INIT_SYNC = 37,
  HMX_TS1_META_ITERS = 38,
  HMX_TS1_META_COMPLETED_ITERS = 39,
  HMX_TS1_META_GATE_POINTS = 40
};

enum hmx_ts1_count_index {
  HMX_TS1_V_MMA = 0,
  HMX_TS1_V_CVT = 1,
  HMX_TS1_V_STORE = 2,
  HMX_TS1_V_SYNC = 3,
  HMX_TS1_V_MX = 4,
  HMX_TS1_V_RECON_LOOPS = 5,
  HMX_TS1_V_RECON_VECTORS = 6,
  HMX_TS1_V_PRO_TILES = 7,
  HMX_TS1_V_PRO_VECTORS = 8,
  HMX_TS1_V_MID_TILES = 9,
  HMX_TS1_V_MID_VECTORS = 10,
  HMX_TS1_V_MMA_PLAIN = 11,
  HMX_TS1_V_MMA_B3 = 12
};

/* Per-step and cumulative expected instruction/sync counts. */
static const int HMX_TS1_EXPECT_STEP_P[13] = {
    35, 44, 44, 114, 22, 22, 352, 0, 0, 0, 0, 35, 0};
static const int HMX_TS1_EXPECT_STEP_B[13] = {
    127, 88, 88, 342, 22, 44, 704, 175, 2800, 105, 1680, 22, 105};
static const int HMX_TS1_EXPECT_CUM_P[13] = {
    840, 1056, 1056, 2736, 528, 528, 8448, 0, 0, 0, 0, 840, 0};
static const int HMX_TS1_EXPECT_CUM_B[13] = {
    3048, 2112, 2112, 8208, 528, 1056, 16896, 4200, 67200, 2520, 40320,
    528, 2520};

static const int HMX_TS1_EXPECT_MMA = 3888;
static const int HMX_TS1_EXPECT_CVT = 3168;
static const int HMX_TS1_EXPECT_STORE = 3168;
static const int HMX_TS1_EXPECT_SYNC = 10944;
static const int HMX_TS1_EXPECT_MX = 1056;
static const int HMX_TS1_EXPECT_RECON_LOOPS = 1584;
static const int HMX_TS1_EXPECT_RECON_VECTORS = 25344;
static const int HMX_TS1_EXPECT_PRO_TILES = 4200;
static const int HMX_TS1_EXPECT_PRO_VECTORS = 67200;
static const int HMX_TS1_EXPECT_MID_TILES = 2520;
static const int HMX_TS1_EXPECT_MID_VECTORS = 40320;
static const int HMX_TS1_EXPECT_MMA_PLAIN = 1368;
static const int HMX_TS1_EXPECT_MMA_B3 = 2520;
static const int HMX_TS1_EXPECT_TOTAL_SYNC = 10946;
static const int HMX_TS1_EXPECT_INIT_SYNC = 2;
static const int HMX_TS1_EXPECT_BIAS_LOADS = 2;
static const unsigned HMX_TS1_EXPECT_RS_PAIR = 0x10010001u;
static const unsigned HMX_TS1_EXPECT_BIAS_SETS = 0x00000100u;
static const unsigned HMX_TS1_EXPECT_ECHO = 0x5A5A5A5Au;

typedef struct hmx_ts1_contract {
  int all_ok;
  int q_echo;
  int first_bad_seed;
  int first_bad_variant;
  const char *first_bad;
} hmx_ts1_contract_t;

static inline int hmx_ts1_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_TS1_RESULT_INTS) return 0;
  for (i = 0; i < HMX_TS1_RESULT_INTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

static inline hmx_ts1_contract_t hmx_ts1_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_ts1_contract_t c;
  unsigned sel;
  int i, k;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1; c.first_bad_seed = -1; c.first_bad_variant = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_TS1_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_C2_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_TS1_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_TS1_META_SCHEMA]) != HMX_TS1_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != 0 &&
      (hmx_c2_u32(meta[HMX_TS1_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_TS1_META_BUILD_ID2]) != hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_TS1_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_TS1_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) { c.first_bad = "selector"; return c; }
#define TS1_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (meta[HMX_TS1_META_SENTINEL_HITS] != 0) TS1_FAIL("sentinel");
  if (meta[HMX_TS1_META_FAILURE] != 0) TS1_FAIL("failure_code");
  if (meta[HMX_TS1_META_FIRST_BAD] != 0) TS1_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_TS1_META_ADDRESS_GATE]) != 0x1Fu) TS1_FAIL("address_gate");
  if (meta[HMX_TS1_META_CLEANUP] != 0) TS1_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_TS1_META_VTCM_GUARD]) != 3u) TS1_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_TS1_META_L2_GUARD]) != 3u) TS1_FAIL("l2_guard");
  if (meta[HMX_TS1_META_UNTOUCHED] != 1) TS1_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_TS1_META_GUARD_ECHO_VTCM]) != HMX_TS1_EXPECT_ECHO) TS1_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_TS1_META_GUARD_ECHO_L2]) != HMX_TS1_EXPECT_ECHO) TS1_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_TS1_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_TS1_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_TS1_META_LOG2]) != 0x46543003u ||
      meta[HMX_TS1_META_LOG_LEN] != 3) TS1_FAIL("operand_log");
  if (meta[HMX_TS1_META_BIAS_LOADS] != HMX_TS1_EXPECT_BIAS_LOADS) TS1_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_TS1_META_RS_PAIR]) != HMX_TS1_EXPECT_RS_PAIR) TS1_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_TS1_META_BIAS_SETS]) != HMX_TS1_EXPECT_BIAS_SETS) TS1_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_TS1_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_TS1_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET) TS1_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_TS1_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_TS1_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_TS1_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_TS1_META_RESTORE_WGT]) ||
      meta[HMX_TS1_META_RESTORE_MATCH] != 1) TS1_FAIL("restore_checksum");
  if (meta[HMX_TS1_META_TOTAL_SYNC] != HMX_TS1_EXPECT_TOTAL_SYNC) TS1_FAIL("sync_count");
  if (meta[HMX_TS1_META_INIT_SYNC] != HMX_TS1_EXPECT_INIT_SYNC) TS1_FAIL("init_sync");
  if (meta[HMX_TS1_META_ITERS] != HMX_TS1_STEPS ||
      meta[HMX_TS1_META_COMPLETED_ITERS] != HMX_TS1_STEPS) TS1_FAIL("iters");
  if (meta[HMX_TS1_META_GATE_POINTS] != HMX_TS1_STEPS) TS1_FAIL("gate_points");
  for (i = 0; i < 13; ++i) {
    if (meta[HMX_TS1_META_CUM_P_BASE + i] != HMX_TS1_EXPECT_CUM_P[i]) TS1_FAIL("cum_counts_p");
    if (meta[HMX_TS1_META_CUM_B_BASE + i] != HMX_TS1_EXPECT_CUM_B[i]) TS1_FAIL("cum_counts_b");
  }
  for (k = 0; k < HMX_TS1_STEPS; ++k) {
    for (i = 0; i < 13; ++i) {
      if (meta[HMX_TS1_META_STEP_P_BASE + k * HMX_TS1_META_STEP_STRIDE + i] !=
          HMX_TS1_EXPECT_STEP_P[i]) TS1_FAIL("step_counts_p");
      if (meta[HMX_TS1_META_STEP_B_BASE + k * HMX_TS1_META_STEP_STRIDE + i] !=
          HMX_TS1_EXPECT_STEP_B[i]) TS1_FAIL("step_counts_b");
    }
  }
#undef TS1_FAIL
  c.all_ok = 1; c.first_bad = "ok";
  return c;
}

#endif
