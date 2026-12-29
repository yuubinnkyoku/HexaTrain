// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-2: 24-step, 64x64 closed-loop training-step probe (Mode 53).
// schema 0x0C2A5015, stamp 0x0C2A6012.

#ifndef HEXATRAIN_HMX_TS2_CONTRACT_H
#define HEXATRAIN_HMX_TS2_CONTRACT_H

#include <stdint.h>
#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_TS2_MODE 53
#define HMX_TS2_Q 6
#define HMX_TS2_Q_FIRST 6
#define HMX_TS2_Q_LAST 6
#define HMX_TS2_SCHEMA 0x0C2A5015u
#define HMX_TS2_STAMP 0x0C2A6012u
#define HMX_TS2_TRIALS 1
#define HMX_TS2_SIDE 64
#define HMX_TS2_CELLS 4096
#define HMX_TS2_STEPS 24
#define HMX_TS2_RESULT_INTS 294912
#define HMX_TS2_P_BASE 0
#define HMX_TS2_H_BASE 98304
#define HMX_TS2_L_BASE 196608
#define HMX_TS2_METADATA_LEN 1024
#define HMX_TS2_META_CUM_P_BASE 64
#define HMX_TS2_META_CUM_B_BASE 80
#define HMX_TS2_META_STEP_P_BASE 96
#define HMX_TS2_META_STEP_B_BASE 480
#define HMX_TS2_META_STEP_STRIDE 16
#define HMX_TS2_VTCM_COVERAGE_OFFSET HMX_RS_VTCM_GUARD_HI_OFFSET
#define HMX_TS2_VTCM_COVERAGE_BYTES 128
#define HMX_TS2_VTCM_GUARD_HI_OFFSET HMX_RS_VTCM_BYTES
#define HMX_TS2_VTCM_BYTES (HMX_RS_VTCM_BYTES + HMX_TS2_VTCM_COVERAGE_BYTES)
#define HMX_TS2_V_COVERAGE 13
#define HMX_TS2_COVERAGE_P_PER_STEP 4
#define HMX_TS2_COVERAGE_B_PER_STEP 8
#define HMX_TS2_EXPECT_COVERAGE_P 96
#define HMX_TS2_EXPECT_COVERAGE_B 192

enum hmx_ts2_plane {
  HMX_TS2_PLANE_P = 0,
  HMX_TS2_PLANE_H = 1,
  HMX_TS2_PLANE_L = 2
};

enum hmx_ts2_meta_index {
  HMX_TS2_META_BUILD_ID = 9,
  HMX_TS2_META_SELECTOR = 10,
  HMX_TS2_META_SCHEMA = 11,
  HMX_TS2_META_BUILD_ID2 = 12,
  HMX_TS2_META_PRISTINE_FNV = 13,
  HMX_TS2_META_FAILURE = 14,
  HMX_TS2_META_FIRST_BAD = 15,
  HMX_TS2_META_ADDRESS_GATE = 16,
  HMX_TS2_META_CLEANUP = 17,
  HMX_TS2_META_VTCM_GUARD = 18,
  HMX_TS2_META_L2_GUARD = 19,
  HMX_TS2_META_UNTOUCHED = 20,
  HMX_TS2_META_GUARD_ECHO_VTCM = 21,
  HMX_TS2_META_GUARD_ECHO_L2 = 22,
  HMX_TS2_META_LOG0 = 23,
  HMX_TS2_META_LOG1 = 24,
  HMX_TS2_META_LOG2 = 25,
  HMX_TS2_META_LOG_LEN = 26,
  HMX_TS2_META_BIAS_LOADS = 27,
  HMX_TS2_META_RS_PAIR = 28,
  HMX_TS2_META_BIAS_SETS = 29,
  HMX_TS2_META_BIAS0_ADDR = 30,
  HMX_TS2_META_BIAS1_ADDR = 31,
  HMX_TS2_META_RESTORE_PRE = 32,
  HMX_TS2_META_RESTORE_POST = 33,
  HMX_TS2_META_RESTORE_WGT = 34,
  HMX_TS2_META_RESTORE_MATCH = 35,
  HMX_TS2_META_TOTAL_SYNC = 36,
  HMX_TS2_META_INIT_SYNC = 37,
  HMX_TS2_META_ITERS = 38,
  HMX_TS2_META_COMPLETED_ITERS = 39,
  HMX_TS2_META_GATE_POINTS = 40,
  HMX_TS2_META_COVERAGE_P = 41,
  HMX_TS2_META_COVERAGE_B = 42
};

enum hmx_ts2_count_index {
  HMX_TS2_V_MMA = 0,
  HMX_TS2_V_CVT = 1,
  HMX_TS2_V_STORE = 2,
  HMX_TS2_V_SYNC = 3,
  HMX_TS2_V_MX = 4,
  HMX_TS2_V_RECON_LOOPS = 5,
  HMX_TS2_V_RECON_VECTORS = 6,
  HMX_TS2_V_PRO_TILES = 7,
  HMX_TS2_V_PRO_VECTORS = 8,
  HMX_TS2_V_MID_TILES = 9,
  HMX_TS2_V_MID_VECTORS = 10,
  HMX_TS2_V_MMA_PLAIN = 11,
  HMX_TS2_V_MMA_B3 = 12
};

static const int HMX_TS2_EXPECT_STEP_P[14] = {
    280, 176, 176, 736, 88, 88, 1408, 0, 0, 0, 0, 280, 0, 4};
static const int HMX_TS2_EXPECT_STEP_B[14] = {
    928, 352, 352, 2208, 88, 176, 2816, 1400, 22400, 840, 13440, 88, 840, 8};
static const int HMX_TS2_EXPECT_CUM_P[13] = {
    6720, 4224, 4224, 17664, 2112, 2112, 33792, 0, 0, 0, 0, 6720, 0};
static const int HMX_TS2_EXPECT_CUM_B[13] = {
    22272, 8448, 8448, 52992, 2112, 4224, 67584, 33600, 537600, 20160,
    322560, 2112, 20160};
static const int HMX_TS2_EXPECT_MMA = 28992;
static const int HMX_TS2_EXPECT_CVT = 12672;
static const int HMX_TS2_EXPECT_STORE = 12672;
static const int HMX_TS2_EXPECT_SYNC = 70656;
static const int HMX_TS2_EXPECT_MX = 4224;
static const int HMX_TS2_EXPECT_RECON_LOOPS = 6336;
static const int HMX_TS2_EXPECT_RECON_VECTORS = 101376;
static const int HMX_TS2_EXPECT_PRO_TILES = 33600;
static const int HMX_TS2_EXPECT_PRO_VECTORS = 537600;
static const int HMX_TS2_EXPECT_MID_TILES = 20160;
static const int HMX_TS2_EXPECT_MID_VECTORS = 322560;
static const int HMX_TS2_EXPECT_MMA_PLAIN = 8832;
static const int HMX_TS2_EXPECT_MMA_B3 = 20160;
static const int HMX_TS2_EXPECT_TOTAL_SYNC = 70658;
static const int HMX_TS2_EXPECT_INIT_SYNC = 2;
static const int HMX_TS2_EXPECT_BIAS_LOADS = 2;
static const unsigned HMX_TS2_EXPECT_RS_PAIR = 0x10010001u;
static const unsigned HMX_TS2_EXPECT_BIAS_SETS = 0x00000100u;
static const unsigned HMX_TS2_EXPECT_ECHO = 0x5A5A5A5Au;
static const uint32_t HMX_TS2_RESULT_SENTINELS[4] = {
    0xA5A5u, 0x5A5Au, 0xA55Au, 0x5AA5u};
/* Every 4096-slot plane starts at phase zero of the same pattern. */
#define HMX_TS2_PRISTINE_FNV 0x9FCECDC5u

static inline void hmx_ts2_init_results(int *results) {
  for (int i = 0; i < HMX_TS2_RESULT_INTS; ++i)
    results[i] = (int)HMX_TS2_RESULT_SENTINELS[i & 3];
}

static inline uint32_t hmx_ts2_result_plane_fnv(const int *plane) {
  uint32_t h = 2166136261u;
  int i, b;
  if (!plane) return 0;
  for (i = 0; i < HMX_TS2_CELLS; ++i) {
    const uint32_t w = (uint32_t)plane[i];
    for (b = 0; b < 4; ++b) {
      h ^= (w >> (8 * b)) & 0xFFu;
      h *= 16777619u;
    }
  }
  return h;
}

/* Shared 32x32-to-64x64 result scatter. The counter is incremented only after
   the complete tile has been written, with a compiler barrier on Hexagon. */
static inline void hmx_ts2_store_result_tile(
    int *plane, const uint16_t *tile, int row0, int col0,
    volatile uint32_t *coverage) {
  int r, c;
  for (r = 0; r < 32; ++r)
    for (c = 0; c < 32; ++c)
      plane[(row0 + r) * HMX_TS2_SIDE + col0 + c] = tile[r * 32 + c];
#if defined(__hexagon__)
  __asm__ __volatile__("" ::: "memory");
#endif
  if (coverage) ++*coverage;
}

typedef struct hmx_ts2_contract {
  int all_ok;
  int q_echo;
  const char *first_bad;
} hmx_ts2_contract_t;

static inline int hmx_ts2_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_TS2_RESULT_INTS) return 0;
  for (i = 0; i < HMX_TS2_RESULT_INTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

static inline hmx_ts2_contract_t hmx_ts2_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_ts2_contract_t c;
  unsigned sel;
  int i, k;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_TS2_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_TS2_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_TS2_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_TS2_META_SCHEMA]) != HMX_TS2_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != (int)HMX_TS2_STAMP ||
      (hmx_c2_u32(meta[HMX_TS2_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_TS2_META_BUILD_ID2]) != hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_TS2_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_TS2_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) { c.first_bad = "selector"; return c; }
#define TS2_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (hmx_c2_u32(meta[HMX_TS2_META_PRISTINE_FNV]) != HMX_TS2_PRISTINE_FNV)
    TS2_FAIL("pristine_fnv");
  if (meta[HMX_TS2_META_FAILURE] != 0) TS2_FAIL("failure_code");
  if (meta[HMX_TS2_META_FIRST_BAD] != 0) TS2_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_TS2_META_ADDRESS_GATE]) != 0x1Fu) TS2_FAIL("address_gate");
  if (meta[HMX_TS2_META_CLEANUP] != 0) TS2_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_TS2_META_VTCM_GUARD]) != 3u) TS2_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_TS2_META_L2_GUARD]) != 3u) TS2_FAIL("l2_guard");
  if (meta[HMX_TS2_META_UNTOUCHED] != 1) TS2_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_TS2_META_GUARD_ECHO_VTCM]) != HMX_TS2_EXPECT_ECHO) TS2_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_TS2_META_GUARD_ECHO_L2]) != HMX_TS2_EXPECT_ECHO) TS2_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_TS2_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_TS2_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_TS2_META_LOG2]) != 0x46543003u ||
      meta[HMX_TS2_META_LOG_LEN] != 3) TS2_FAIL("operand_log");
  if (meta[HMX_TS2_META_BIAS_LOADS] != HMX_TS2_EXPECT_BIAS_LOADS) TS2_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_TS2_META_RS_PAIR]) != HMX_TS2_EXPECT_RS_PAIR) TS2_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_TS2_META_BIAS_SETS]) != HMX_TS2_EXPECT_BIAS_SETS) TS2_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_TS2_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_TS2_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET) TS2_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_TS2_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_TS2_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_TS2_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_TS2_META_RESTORE_WGT]) ||
      meta[HMX_TS2_META_RESTORE_MATCH] != 1) TS2_FAIL("restore_checksum");
  if (meta[HMX_TS2_META_TOTAL_SYNC] != HMX_TS2_EXPECT_TOTAL_SYNC) TS2_FAIL("sync_count");
  if (meta[HMX_TS2_META_INIT_SYNC] != HMX_TS2_EXPECT_INIT_SYNC) TS2_FAIL("init_sync");
  if (meta[HMX_TS2_META_ITERS] != HMX_TS2_STEPS ||
      meta[HMX_TS2_META_COMPLETED_ITERS] != HMX_TS2_STEPS) TS2_FAIL("iters");
  if (meta[HMX_TS2_META_GATE_POINTS] != HMX_TS2_STEPS) TS2_FAIL("gate_points");
  if (meta[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_COVERAGE] != HMX_TS2_EXPECT_COVERAGE_P ||
      meta[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_COVERAGE] != HMX_TS2_EXPECT_COVERAGE_B)
    TS2_FAIL("cumulative_coverage");
  if (meta[HMX_TS2_META_COVERAGE_P] != HMX_TS2_EXPECT_COVERAGE_P) TS2_FAIL("coverage_p");
  if (meta[HMX_TS2_META_COVERAGE_B] != HMX_TS2_EXPECT_COVERAGE_B) TS2_FAIL("coverage_b");
  for (i = 0; i < 13; ++i) {
    if (meta[HMX_TS2_META_CUM_P_BASE + i] != HMX_TS2_EXPECT_CUM_P[i]) TS2_FAIL("cum_counts_p");
    if (meta[HMX_TS2_META_CUM_B_BASE + i] != HMX_TS2_EXPECT_CUM_B[i]) TS2_FAIL("cum_counts_b");
  }
  for (k = 0; k < HMX_TS2_STEPS; ++k) {
    for (i = 0; i < 13; ++i) {
      if (meta[HMX_TS2_META_STEP_P_BASE + k * HMX_TS2_META_STEP_STRIDE + i] != HMX_TS2_EXPECT_STEP_P[i]) TS2_FAIL("step_counts_p");
      if (meta[HMX_TS2_META_STEP_B_BASE + k * HMX_TS2_META_STEP_STRIDE + i] != HMX_TS2_EXPECT_STEP_B[i]) TS2_FAIL("step_counts_b");
    }
    if (meta[HMX_TS2_META_STEP_P_BASE + k * HMX_TS2_META_STEP_STRIDE + HMX_TS2_V_COVERAGE] != HMX_TS2_COVERAGE_P_PER_STEP) TS2_FAIL("step_coverage_p");
    if (meta[HMX_TS2_META_STEP_B_BASE + k * HMX_TS2_META_STEP_STRIDE + HMX_TS2_V_COVERAGE] != HMX_TS2_COVERAGE_B_PER_STEP) TS2_FAIL("step_coverage_b");
  }
#undef TS2_FAIL
  c.all_ok = 1; c.first_bad = "ok";
  return c;
}

#endif
