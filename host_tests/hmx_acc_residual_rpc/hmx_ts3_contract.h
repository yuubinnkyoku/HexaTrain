// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-3 (mode 54): 24-step rectangular closed-loop training-step probe on
// B3/R2.  Two shapes in one body: headwise_g1_sigmoid ffn_w1 [64,128] then
// ffn_w2 [128,64]; each P then B, 24 steps, independent initialisation.
// schema 0x0C2A5019, stamp 0x0C2A6016 (rev4).

#ifndef HEXATRAIN_HMX_TS3_CONTRACT_H
#define HEXATRAIN_HMX_TS3_CONTRACT_H

#include <stdint.h>
#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_TS3_MODE 54
#define HMX_TS3_Q 6
#define HMX_TS3_Q_FIRST 6
#define HMX_TS3_Q_LAST 6
#define HMX_TS3_SCHEMA 0x0C2A5019u
#define HMX_TS3_STAMP 0x0C2A6016u
#define HMX_TS3_TRIALS 1
#define HMX_TS3_SHAPES 2
#define HMX_TS3_STEPS 24
#define HMX_TS3_MAX_DIM 128
#define HMX_TS3_CELLS 8192
#define HMX_TS3_PLANES 144
#define HMX_TS3_PLANE_INTS HMX_TS3_CELLS
#define HMX_TS3_SHAPE_INTS (HMX_TS3_PLANES / HMX_TS3_SHAPES * HMX_TS3_CELLS)
#define HMX_TS3_RESULT_INTS (HMX_TS3_PLANES * HMX_TS3_PLANE_INTS)
/* One shape's 72 planes: P (24), H (24), L (24), each 8192 ints. */
#define HMX_TS3_P_BASE 0
#define HMX_TS3_H_BASE 196608
#define HMX_TS3_L_BASE 393216
#define HMX_TS3_METADATA_LEN 1024
/* Shape blocks inside metadata (1024 words total).
   48 header words; two shape blocks of 488 words each.  Each shape block:
     +0   cumP  (13 counters, coverage at +13, pad at +14,+15)
     +16  cumB  (13 counters, coverage at +13, pad at +14,+15)
     +32  step blocks, 24 steps x 16 words:
          +0..+12 B counters, +13 B coverage, +14 P coverage, +15 zero.
   P per-step counters are identical every step and are recorded in cumP;
   the shared step block keeps full B counters plus P coverage per step.
   rev4: per-arm completed steps (counted from completed result stores) are
   recorded at shape block offsets 416 (P arm) and 417 (B arm); the remaining
   shape-block words 418..487 are pad and must be zero.  The global
   COMPLETED_ITERS is the minimum of the four per-arm values. */
#define HMX_TS3_META_SHAPE_BASE 48
#define HMX_TS3_META_SHAPE_STRIDE 488
#define HMX_TS3_META_CUM_P_BASE 0
#define HMX_TS3_META_CUM_B_BASE 16
#define HMX_TS3_META_STEP_BASE 32
#define HMX_TS3_META_STEP_STRIDE 16
#define HMX_TS3_META_SHAPE_ARM_P 416
#define HMX_TS3_META_SHAPE_ARM_B 417
#define HMX_TS3_META_SHAPE_PAD_BASE 418
#define HMX_TS3_V_COVERAGE_P 14
#define HMX_TS3_VTCM_COVERAGE_OFFSET HMX_RS_VTCM_GUARD_HI_OFFSET
#define HMX_TS3_VTCM_COVERAGE_BYTES 128
#define HMX_TS3_VTCM_GUARD_HI_OFFSET HMX_RS_VTCM_BYTES
#define HMX_TS3_VTCM_BYTES (HMX_RS_VTCM_BYTES + HMX_TS3_VTCM_COVERAGE_BYTES)
#define HMX_TS3_V_COVERAGE 13
#define HMX_TS3_COVERAGE_P_PER_STEP 8
#define HMX_TS3_COVERAGE_B_PER_STEP 16
#define HMX_TS3_EXPECT_COVERAGE_P 192
#define HMX_TS3_EXPECT_COVERAGE_B 384

/* Shape indices: 0 = ffn_w1 [64,128] (tall), 1 = ffn_w2 [128,64] (wide). */
#define HMX_TS3_SHAPE0_M 64
#define HMX_TS3_SHAPE0_N 128
#define HMX_TS3_SHAPE1_M 128
#define HMX_TS3_SHAPE1_N 64

enum hmx_ts3_plane {
  HMX_TS3_PLANE_P = 0,
  HMX_TS3_PLANE_H = 1,
  HMX_TS3_PLANE_L = 2
};

enum hmx_ts3_meta_index {
  HMX_TS3_META_BUILD_ID = 9,
  HMX_TS3_META_SELECTOR = 10,
  HMX_TS3_META_SCHEMA = 11,
  HMX_TS3_META_BUILD_ID2 = 12,
  HMX_TS3_META_PRISTINE_FNV = 13,
  HMX_TS3_META_FAILURE = 14,
  HMX_TS3_META_FIRST_BAD = 15,
  HMX_TS3_META_ADDRESS_GATE = 16,
  HMX_TS3_META_CLEANUP = 17,
  HMX_TS3_META_VTCM_GUARD = 18,
  HMX_TS3_META_L2_GUARD = 19,
  HMX_TS3_META_UNTOUCHED = 20,
  HMX_TS3_META_GUARD_ECHO_VTCM = 21,
  HMX_TS3_META_GUARD_ECHO_L2 = 22,
  HMX_TS3_META_LOG0 = 23,
  HMX_TS3_META_LOG1 = 24,
  HMX_TS3_META_LOG2 = 25,
  HMX_TS3_META_LOG_LEN = 26,
  HMX_TS3_META_BIAS_LOADS = 27,
  HMX_TS3_META_RS_PAIR = 28,
  HMX_TS3_META_BIAS_SETS = 29,
  HMX_TS3_META_BIAS0_ADDR = 30,
  HMX_TS3_META_BIAS1_ADDR = 31,
  HMX_TS3_META_RESTORE_PRE = 32,
  HMX_TS3_META_RESTORE_POST = 33,
  HMX_TS3_META_RESTORE_WGT = 34,
  HMX_TS3_META_RESTORE_MATCH = 35,
  HMX_TS3_META_TOTAL_SYNC = 36,
  HMX_TS3_META_INIT_SYNC = 37,
  HMX_TS3_META_ITERS = 38,
  HMX_TS3_META_COMPLETED_ITERS = 39,
  HMX_TS3_META_GATE_POINTS = 40,
  HMX_TS3_META_COVERAGE_P = 41,
  HMX_TS3_META_COVERAGE_B = 42,
  HMX_TS3_META_SHAPES = 43,
  HMX_TS3_META_SHAPE_COUNTERS = 44,
  HMX_TS3_META_TOTAL_PRISTINE = 45
};

enum hmx_ts3_count_index {
  HMX_TS3_V_MMA = 0,
  HMX_TS3_V_CVT = 1,
  HMX_TS3_V_STORE = 2,
  HMX_TS3_V_SYNC = 3,
  HMX_TS3_V_MX = 4,
  HMX_TS3_V_RECON_LOOPS = 5,
  HMX_TS3_V_RECON_VECTORS = 6,
  HMX_TS3_V_PRO_TILES = 7,
  HMX_TS3_V_PRO_VECTORS = 8,
  HMX_TS3_V_MID_TILES = 9,
  HMX_TS3_V_MID_VECTORS = 10,
  HMX_TS3_V_MMA_PLAIN = 11,
  HMX_TS3_V_MMA_B3 = 12
};

/* Per-step counts (13 counter fields + coverage) for one shape.
   Shape 0 = [64,128] (4x2 output tiles, Gram 64x64 K=128), shape 1 =
   [128,64] (2x4 output tiles, Gram 64x64 K=128).  Terms per step:
   3 + 5*(1+1+2+2) + 2 = 35.  Filled by the registration audit. */
static const int HMX_TS3_EXPECT_STEP_P[2][14] = {
    {584, 232, 232, 1400, 116, 116, 1856, 0, 0, 0, 0, 584, 0, 8},
    {456, 232, 232, 1144, 116, 116, 1856, 0, 0, 0, 0, 456, 0, 8}};
static const int HMX_TS3_EXPECT_STEP_B[2][14] = {
    {1868, 464, 464, 4200, 116, 232, 3712, 2920, 46720, 1752, 28032, 116, 1752, 16},
    {1484, 464, 464, 3432, 116, 232, 3712, 2280, 36480, 1368, 21888, 116, 1368, 16}};
static const int HMX_TS3_EXPECT_CUM_P[2][13] = {
    {14016, 5568, 5568, 33600, 2784, 2784, 44544, 0, 0, 0, 0, 14016, 0},
    {10944, 5568, 5568, 27456, 2784, 2784, 44544, 0, 0, 0, 0, 10944, 0}};
static const int HMX_TS3_EXPECT_CUM_B[2][13] = {
    {44832, 11136, 11136, 100800, 2784, 5568, 89088, 70080, 1121280, 42048, 672768, 2784, 42048},
    {35616, 11136, 11136, 82368, 2784, 5568, 89088, 54720, 875520, 32832, 525312, 2784, 32832}};
static const int HMX_TS3_EXPECT_MMA = 105408;
static const int HMX_TS3_EXPECT_CVT = 33408;
static const int HMX_TS3_EXPECT_STORE = 33408;
static const int HMX_TS3_EXPECT_SYNC = 244224;
static const int HMX_TS3_EXPECT_MX = 11136;
static const int HMX_TS3_EXPECT_RECON_LOOPS = 16704;
static const int HMX_TS3_EXPECT_RECON_VECTORS = 267264;
static const int HMX_TS3_EXPECT_PRO_TILES = 124800;
static const int HMX_TS3_EXPECT_PRO_VECTORS = 1996800;
static const int HMX_TS3_EXPECT_MID_TILES = 74880;
static const int HMX_TS3_EXPECT_MID_VECTORS = 1198080;
static const int HMX_TS3_EXPECT_MMA_PLAIN = 30528;
static const int HMX_TS3_EXPECT_MMA_B3 = 74880;
static const int HMX_TS3_EXPECT_TOTAL_SYNC = 244226;
static const int HMX_TS3_EXPECT_INIT_SYNC = 2;
static const int HMX_TS3_EXPECT_BIAS_LOADS = 2;
static const unsigned HMX_TS3_EXPECT_RS_PAIR = 0x10010001u;
static const unsigned HMX_TS3_EXPECT_BIAS_SETS = 0x00000100u;
static const unsigned HMX_TS3_EXPECT_ECHO = 0x5A5A5A5Au;
static const uint32_t HMX_TS3_RESULT_SENTINELS[4] = {
    0xA5A5u, 0x5A5Au, 0xA55Au, 0x5AA5u};
/* Every 8192-slot plane starts at phase zero of the same pattern. */
#define HMX_TS3_PRISTINE_FNV 0x6E80FDC5u
#define HMX_TS3_EXPECT_TOTAL_PRISTINE 0x09929DC5u

static inline void hmx_ts3_init_results(int *results) {
  for (int i = 0; i < HMX_TS3_RESULT_INTS; ++i)
    results[i] = (int)HMX_TS3_RESULT_SENTINELS[i & 3];
}

static inline uint32_t hmx_ts3_result_plane_fnv(const int *plane) {
  uint32_t h = 2166136261u;
  int i, b;
  if (!plane) return 0;
  for (i = 0; i < HMX_TS3_PLANE_INTS; ++i) {
    const uint32_t w = (uint32_t)plane[i];
    for (b = 0; b < 4; ++b) {
      h ^= (w >> (8 * b)) & 0xFFu;
      h *= 16777619u;
    }
  }
  return h;
}

/* Shared 32x32-to-(m x n) result scatter.  The counter is incremented only
   after the complete tile has been written, with a compiler barrier on
   Hexagon. */
static inline void hmx_ts3_store_result_tile(
    int *plane, const uint16_t *tile, int cols, int row0, int col0,
    volatile uint32_t *coverage) {
  int r, c;
  for (r = 0; r < 32; ++r)
    for (c = 0; c < 32; ++c)
      plane[(row0 + r) * cols + col0 + c] = tile[r * 32 + c];
#if defined(__hexagon__)
  __asm__ __volatile__("" ::: "memory");
#endif
  if (coverage) ++*coverage;
}

typedef struct hmx_ts3_contract {
  int all_ok;
  int q_echo;
  const char *first_bad;
} hmx_ts3_contract_t;

static inline int hmx_ts3_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_TS3_RESULT_INTS) return 0;
  for (i = 0; i < HMX_TS3_RESULT_INTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

static inline int hmx_ts3_min4(int a, int b, int c, int d) {
  int m = a;
  if (b < m) m = b;
  if (c < m) m = c;
  if (d < m) m = d;
  return m;
}

static inline hmx_ts3_contract_t hmx_ts3_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_ts3_contract_t c;
  unsigned sel;
  int i, k, s;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_TS3_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_TS3_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_TS3_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_TS3_META_SCHEMA]) != HMX_TS3_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != (int)HMX_TS3_STAMP ||
      (hmx_c2_u32(meta[HMX_TS3_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_TS3_META_BUILD_ID2]) != hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_TS3_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_TS3_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) { c.first_bad = "selector"; return c; }
#define TS3_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (hmx_c2_u32(meta[HMX_TS3_META_PRISTINE_FNV]) != HMX_TS3_PRISTINE_FNV)
    TS3_FAIL("pristine_fnv");
  if (meta[HMX_TS3_META_FAILURE] != 0) TS3_FAIL("failure_code");
  if (meta[HMX_TS3_META_FIRST_BAD] != 0) TS3_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_TS3_META_ADDRESS_GATE]) != 0x1Fu) TS3_FAIL("address_gate");
  if (meta[HMX_TS3_META_CLEANUP] != 0) TS3_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_TS3_META_VTCM_GUARD]) != 3u) TS3_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_TS3_META_L2_GUARD]) != 3u) TS3_FAIL("l2_guard");
  if (meta[HMX_TS3_META_UNTOUCHED] != 1) TS3_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_TS3_META_GUARD_ECHO_VTCM]) != HMX_TS3_EXPECT_ECHO) TS3_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_TS3_META_GUARD_ECHO_L2]) != HMX_TS3_EXPECT_ECHO) TS3_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_TS3_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_TS3_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_TS3_META_LOG2]) != 0x46543003u ||
      meta[HMX_TS3_META_LOG_LEN] != 3) TS3_FAIL("operand_log");
  if (meta[HMX_TS3_META_BIAS_LOADS] != HMX_TS3_EXPECT_BIAS_LOADS) TS3_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_TS3_META_RS_PAIR]) != HMX_TS3_EXPECT_RS_PAIR) TS3_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_TS3_META_BIAS_SETS]) != HMX_TS3_EXPECT_BIAS_SETS) TS3_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_TS3_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_TS3_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET) TS3_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_TS3_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_TS3_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_TS3_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_TS3_META_RESTORE_WGT]) ||
      meta[HMX_TS3_META_RESTORE_MATCH] != 1) TS3_FAIL("restore_checksum");
  if (meta[HMX_TS3_META_TOTAL_SYNC] != HMX_TS3_EXPECT_TOTAL_SYNC) TS3_FAIL("sync_count");
  if (meta[HMX_TS3_META_INIT_SYNC] != HMX_TS3_EXPECT_INIT_SYNC) TS3_FAIL("init_sync");
  if (meta[HMX_TS3_META_ITERS] != HMX_TS3_STEPS ||
      meta[HMX_TS3_META_COMPLETED_ITERS] != HMX_TS3_STEPS) TS3_FAIL("iters");
  if (meta[HMX_TS3_META_GATE_POINTS] != HMX_TS3_STEPS) TS3_FAIL("gate_points");
  if (meta[HMX_TS3_META_SHAPES] != HMX_TS3_SHAPES) TS3_FAIL("shapes");
  if (meta[HMX_TS3_META_SHAPE_COUNTERS] != 1) TS3_FAIL("shape_counters");
  if (hmx_c2_u32(meta[HMX_TS3_META_TOTAL_PRISTINE]) != HMX_TS3_EXPECT_TOTAL_PRISTINE)
    TS3_FAIL("total_pristine");
  if (hmx_c2_u32(meta[HMX_TS3_META_COVERAGE_P]) != HMX_TS3_EXPECT_COVERAGE_P * HMX_TS3_SHAPES ||
      hmx_c2_u32(meta[HMX_TS3_META_COVERAGE_B]) != HMX_TS3_EXPECT_COVERAGE_B * HMX_TS3_SHAPES)
    TS3_FAIL("coverage_totals");
  for (s = 0; s < HMX_TS3_SHAPES; ++s) {
    const int sb = HMX_TS3_META_SHAPE_BASE + s * HMX_TS3_META_SHAPE_STRIDE;
    const int cum_p = sb + HMX_TS3_META_CUM_P_BASE;
    const int cum_b = sb + HMX_TS3_META_CUM_B_BASE;
    const int step_b = sb + HMX_TS3_META_STEP_BASE;
    if (meta[cum_p + HMX_TS3_V_COVERAGE] != HMX_TS3_EXPECT_COVERAGE_P ||
        meta[cum_b + HMX_TS3_V_COVERAGE] != HMX_TS3_EXPECT_COVERAGE_B)
      TS3_FAIL("cumulative_coverage");
    for (i = 0; i < 13; ++i) {
      if (meta[cum_p + i] != HMX_TS3_EXPECT_CUM_P[s][i]) TS3_FAIL("cum_counts_p");
      if (meta[cum_b + i] != HMX_TS3_EXPECT_CUM_B[s][i]) TS3_FAIL("cum_counts_b");
    }
    for (k = 0; k < HMX_TS3_STEPS; ++k) {
      const int blk = step_b + k * HMX_TS3_META_STEP_STRIDE;
      for (i = 0; i < 13; ++i) {
        if (meta[blk + i] != HMX_TS3_EXPECT_STEP_B[s][i]) TS3_FAIL("step_counts_b");
      }
      if (meta[blk + HMX_TS3_V_COVERAGE] != HMX_TS3_COVERAGE_B_PER_STEP) TS3_FAIL("step_coverage_b");
      if (meta[blk + HMX_TS3_V_COVERAGE_P] != HMX_TS3_COVERAGE_P_PER_STEP) TS3_FAIL("step_coverage_p");
      if (meta[blk + 15] != 0) TS3_FAIL("step_pad");
    }
    /* rev4: per-arm completed steps must each equal HMX_TS3_STEPS, and the
       global COMPLETED_ITERS must equal the minimum of the four arms. */
    if (meta[sb + HMX_TS3_META_SHAPE_ARM_P] != HMX_TS3_STEPS) TS3_FAIL("arm_completed_p");
    if (meta[sb + HMX_TS3_META_SHAPE_ARM_B] != HMX_TS3_STEPS) TS3_FAIL("arm_completed_b");
    for (i = HMX_TS3_META_SHAPE_PAD_BASE; i < HMX_TS3_META_SHAPE_STRIDE; ++i) {
      if (meta[sb + i] != 0) TS3_FAIL("shape_pad");
    }
  }
  if (meta[HMX_TS3_META_COMPLETED_ITERS] !=
      hmx_ts3_min4(meta[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_ARM_P],
                   meta[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_ARM_B],
                   meta[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE + HMX_TS3_META_SHAPE_ARM_P],
                   meta[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE + HMX_TS3_META_SHAPE_ARM_B]))
    TS3_FAIL("completed_min");
#undef TS3_FAIL
  c.all_ok = 1; c.first_bad = "ok";
  return c;
}

/* Store the 13 shared counter fields.  For a per-step block pass the
   counter snapshot before that step as prev; for cumulative pass a zero
   counter.  Writes dst[0..HMX_TS3_META_STEP_STRIDE-1] (stride 16, skipping
   only index 14), so callers MUST pass a buffer of at least
   HMX_TS3_META_STEP_STRIDE ints. */
static void hmx_ts3_put_counts(int *dst, const hmx_rs_cnt_t *cur,
                               const hmx_rs_cnt_t *prev) {
  int i;
  dst[HMX_TS3_V_MMA] = cur->mma - prev->mma;
  dst[HMX_TS3_V_CVT] = cur->cvt - prev->cvt;
  dst[HMX_TS3_V_STORE] = cur->store - prev->store;
  dst[HMX_TS3_V_SYNC] = cur->sync - prev->sync;
  dst[HMX_TS3_V_MX] = cur->mx - prev->mx;
  dst[HMX_TS3_V_RECON_LOOPS] = cur->recon_loops - prev->recon_loops;
  dst[HMX_TS3_V_RECON_VECTORS] = cur->recon_vectors - prev->recon_vectors;
  dst[HMX_TS3_V_PRO_TILES] = cur->prologue_tiles - prev->prologue_tiles;
  dst[HMX_TS3_V_PRO_VECTORS] = cur->prologue_vectors - prev->prologue_vectors;
  dst[HMX_TS3_V_MID_TILES] = cur->midkernel_tiles - prev->midkernel_tiles;
  dst[HMX_TS3_V_MID_VECTORS] = cur->midkernel_vectors - prev->midkernel_vectors;
  dst[HMX_TS3_V_MMA_PLAIN] = cur->mma_plain - prev->mma_plain;
  dst[HMX_TS3_V_MMA_B3] = cur->mma_b3 - prev->mma_b3;
  for (i = 13; i < HMX_TS3_META_STEP_STRIDE; ++i)
    if (i != HMX_TS3_V_COVERAGE_P) dst[i] = 0;
}

#endif