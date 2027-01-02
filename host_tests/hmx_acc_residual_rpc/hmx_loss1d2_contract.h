// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// loss1d-1 (mode 56): single gated HMX B3/R2 NS5 replay of 12 frozen inputs
// (canonical wide 64xN f16 hi/lo pairs) on the ts-3 rev4.3 B3/R2 tile
// primitives.  No live training.  schema 0x0C2A501A, stamp 0x0C2A6017.
// Binding preregistration: docs/hmx-v81-loss1d-1-device-prereg.md.

#ifndef HEXATRAIN_HMX_LOSS1D2_CONTRACT_H
#define HEXATRAIN_HMX_LOSS1D2_CONTRACT_H

#include <stdint.h>
#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_LOSS1D2_MODE 56
#define HMX_LOSS1D2_Q 6
#define HMX_LOSS1D2_Q_FIRST 6
#define HMX_LOSS1D2_Q_LAST 6
#define HMX_LOSS1D2_SCHEMA 0x0C2A501Bu
#define HMX_LOSS1D2_STAMP 0x0C2A6018u
#define HMX_LOSS1D2_TRIALS 1
#define HMX_LOSS1D2_CASES 12
#define HMX_LOSS1D2_NS_STEPS 5
#define HMX_LOSS1D2_MAX_DIM 128
#define HMX_LOSS1D2_CELLS 8192
/* Result planes: for each case one output hi plane and one output lo plane,
   each 8192 ints (64xN canonical wide).  12 cases x 2 planes = 24 planes. */
#define HMX_LOSS1D2_PLANES 24
#define HMX_LOSS1D2_PLANE_INTS HMX_LOSS1D2_CELLS
#define HMX_LOSS1D2_RESULT_INTS (HMX_LOSS1D2_PLANES * HMX_LOSS1D2_PLANE_INTS)
#define HMX_LOSS1D2_HI_BASE 0
#define HMX_LOSS1D2_LO_BASE 12 * HMX_LOSS1D2_CELLS
#define HMX_LOSS1D2_METADATA_LEN 1024
/* Case blocks inside metadata (1024 words).  48 header words; 12 case blocks
   of 80 words each (48 + 12*80 = 1008 <= 1024).  Each case block:
     +0..+12 counters (13), +13 coverage, +14..+15 zero, +16 completed flag,
     +17..+79 zero. */
#define HMX_LOSS1D2_META_CASE_BASE 56
#define HMX_LOSS1D2_META_CASE_STRIDE 80
/* Case blocks start at 56; header fields occupy 9..48, spare 49..55 must be 0.
   Assert non-overlap and end <= METADATA_LEN at compile time. */
_Static_assert(HMX_LOSS1D2_META_CASE_BASE >= 49, "case base overlaps header fields");
_Static_assert(HMX_LOSS1D2_META_CASE_BASE + HMX_LOSS1D2_CASES * HMX_LOSS1D2_META_CASE_STRIDE <= HMX_LOSS1D2_METADATA_LEN, "case blocks exceed metadata len");

#define HMX_LOSS1D2_META_CASE_COMPLETED 16
#define HMX_LOSS1D2_V_COVERAGE 13
#define HMX_LOSS1D2_COVERAGE_PER_CASE_SQUARE 8
#define HMX_LOSS1D2_COVERAGE_PER_CASE_WIDE 16
#define HMX_LOSS1D2_COVERAGE_PER_CASE 8
#define HMX_LOSS1D2_EXPECT_COVERAGE 128
#define HMX_LOSS1D2_VTCM_COVERAGE_OFFSET HMX_RS_VTCM_GUARD_HI_OFFSET
#define HMX_LOSS1D2_VTCM_COVERAGE_BYTES 128
#define HMX_LOSS1D2_VTCM_GUARD_HI_OFFSET HMX_RS_VTCM_BYTES
#define HMX_LOSS1D2_VTCM_BYTES (HMX_RS_VTCM_BYTES + HMX_LOSS1D2_VTCM_COVERAGE_BYTES)

/* Shape of each case (canonical wide): 6 square 64x64 then 2 wide 64x128 per
   step, in order step1 then step2, wq wk wv wo ffn_w1 ffn_w2. */
#define HMX_LOSS1D2_CASE_SQUARE 0
#define HMX_LOSS1D2_CASE_WIDE 1

enum hmx_loss1d2_plane { HMX_LOSS1D2_PLANE_HI = 0, HMX_LOSS1D2_PLANE_LO = 1 };

enum hmx_loss1d2_meta_index {
  HMX_LOSS1D2_META_BUILD_ID = 9,
  HMX_LOSS1D2_META_SELECTOR = 10,
  HMX_LOSS1D2_META_SCHEMA = 11,
  HMX_LOSS1D2_META_BUILD_ID2 = 12,
  HMX_LOSS1D2_META_PRISTINE_FNV = 13,
  HMX_LOSS1D2_META_FAILURE = 14,
  HMX_LOSS1D2_META_FIRST_BAD = 15,
  HMX_LOSS1D2_META_ADDRESS_GATE = 16,
  HMX_LOSS1D2_META_CLEANUP = 17,
  HMX_LOSS1D2_META_VTCM_GUARD = 18,
  HMX_LOSS1D2_META_L2_GUARD = 19,
  HMX_LOSS1D2_META_UNTOUCHED = 20,
  HMX_LOSS1D2_META_GUARD_ECHO_VTCM = 21,
  HMX_LOSS1D2_META_GUARD_ECHO_L2 = 22,
  HMX_LOSS1D2_META_LOG0 = 23,
  HMX_LOSS1D2_META_LOG1 = 24,
  HMX_LOSS1D2_META_LOG2 = 25,
  HMX_LOSS1D2_META_LOG_LEN = 26,
  HMX_LOSS1D2_META_BIAS_LOADS = 27,
  HMX_LOSS1D2_META_RS_PAIR = 28,
  HMX_LOSS1D2_META_BIAS_SETS = 29,
  HMX_LOSS1D2_META_BIAS0_ADDR = 30,
  HMX_LOSS1D2_META_BIAS1_ADDR = 31,
  HMX_LOSS1D2_META_RESTORE_PRE = 32,
  HMX_LOSS1D2_META_RESTORE_POST = 33,
  HMX_LOSS1D2_META_RESTORE_WGT = 34,
  HMX_LOSS1D2_META_RESTORE_MATCH = 35,
  HMX_LOSS1D2_META_TOTAL_SYNC = 36,
  HMX_LOSS1D2_META_INIT_SYNC = 37,
  HMX_LOSS1D2_META_ITERS = 38,
  HMX_LOSS1D2_META_COMPLETED_ITERS = 39,
  HMX_LOSS1D2_META_GATE_POINTS = 40,
  HMX_LOSS1D2_META_COVERAGE = 41,
  HMX_LOSS1D2_META_CASES = 42,
  HMX_LOSS1D2_META_CASE_COUNTERS = 43,
  HMX_LOSS1D2_META_TOTAL_PRISTINE = 44,
  HMX_LOSS1D2_META_INPUT_AGGREGATE_LO = 45,
  HMX_LOSS1D2_META_INPUT_AGGREGATE_HI = 46,
  HMX_LOSS1D2_META_PLANE_PRISTINE = 47,
  HMX_LOSS1D2_META_META_PADDING = 48,
  HMX_LOSS1D2_META_COMPLETED_CASES = 49
};

_Static_assert(HMX_LOSS1D2_META_CASE_BASE > HMX_LOSS1D2_META_META_PADDING, "case base overlaps meta padding");
_Static_assert(HMX_LOSS1D2_META_CASE_BASE > HMX_LOSS1D2_META_PLANE_PRISTINE, "case base overlaps plane pristine");

enum hmx_loss1d2_count_index {
  HMX_LOSS1D2_V_MMA = 0,
  HMX_LOSS1D2_V_CVT = 1,
  HMX_LOSS1D2_V_STORE = 2,
  HMX_LOSS1D2_V_SYNC = 3,
  HMX_LOSS1D2_V_MX = 4,
  HMX_LOSS1D2_V_RECON_LOOPS = 5,
  HMX_LOSS1D2_V_RECON_VECTORS = 6,
  HMX_LOSS1D2_V_PRO_TILES = 7,
  HMX_LOSS1D2_V_PRO_VECTORS = 8,
  HMX_LOSS1D2_V_MID_TILES = 9,
  HMX_LOSS1D2_V_MID_VECTORS = 10,
  HMX_LOSS1D2_V_MMA_PLAIN = 11,
  HMX_LOSS1D2_V_MMA_B3 = 12
};

/* Per-case counters (13) derived from the handler and the offline simulator:
   square 64x64: mma 800, cvt 320, store 320, sync 2000, mx 80, recon_loops 160,
   recon_vectors 2560, pro_tiles 1200, pro_vectors 19200, mid_tiles 720,
   mid_vectors 11520, mma_plain 80, mma_b3 720;
   wide 64x128: mma 1420, cvt 400, store 400, sync 3340, mx 100, recon_loops
   200, recon_vectors 3200, pro_tiles 2200, pro_vectors 35200, mid_tiles 1320,
   mid_vectors 21120, mma_plain 100, mma_b3 1320. */
static const int HMX_LOSS1D2_EXPECT_CASE[2][13] = {
    {800, 320, 320, 2000, 80, 160, 2560, 1200, 19200, 720, 11520, 80, 720},
    {1420, 400, 400, 3340, 100, 200, 3200, 2200, 35200, 1320, 21120, 100, 1320}};
static const int HMX_LOSS1D2_CASE_SHAPE[12] = {0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1};
static const int HMX_LOSS1D2_CASE_COVERAGE[2] = {HMX_LOSS1D2_COVERAGE_PER_CASE_SQUARE, HMX_LOSS1D2_COVERAGE_PER_CASE_WIDE};
static const int HMX_LOSS1D2_EXPECT_TOTAL_SYNC = 29362;
static const int HMX_LOSS1D2_EXPECT_INIT_SYNC = 2;
static const int HMX_LOSS1D2_EXPECT_BIAS_LOADS = 2;
static const unsigned HMX_LOSS1D2_EXPECT_RS_PAIR = 0x10010001u;
static const unsigned HMX_LOSS1D2_EXPECT_BIAS_SETS = 0x00000100u;
static const unsigned HMX_LOSS1D2_EXPECT_ECHO = 0x5A5A5A5Au;
static const uint32_t HMX_LOSS1D2_RESULT_SENTINELS[4] = {
    0xA5A5u, 0x5A5Au, 0xA55Au, 0x5AA5u};
/* Every 8192-slot plane starts at phase zero of the same pattern. */
#define HMX_LOSS1D2_PRISTINE_FNV 0x6E80FDC5u
/* FNV-1a of the 24 pristine planes (24 x 8192 x 4 bytes); the ts-3 value
   0x09929DC5 was for 144 planes and must not be used here. */
#define HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE 0xC2859DC5u
/* Frozen input aggregate (packer) and scaled-normal predictions (Astra). */
#define HMX_LOSS1D2_INPUT_AGGREGATE_LO 0x40c1a1dfu
#define HMX_LOSS1D2_INPUT_AGGREGATE_HI 0x331b7c8du

static inline void hmx_loss1d2_init_results(int *results) {
  for (int i = 0; i < HMX_LOSS1D2_RESULT_INTS; ++i)
    results[i] = (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3];
}

static inline uint32_t hmx_loss1d2_result_plane_fnv(const int *plane) {
  uint32_t h = 2166136261u;
  int i, b;
  if (!plane) return 0;
  for (i = 0; i < HMX_LOSS1D2_PLANE_INTS; ++i) {
    const uint32_t w = (uint32_t)plane[i];
    for (b = 0; b < 4; ++b) {
      h ^= (w >> (8 * b)) & 0xFFu;
      h *= 16777619u;
    }
  }
  return h;
}

static inline void hmx_loss1d2_store_result_tile(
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

typedef struct hmx_loss1d2_contract {
  int all_ok;
  int q_echo;
  const char *first_bad;
} hmx_loss1d2_contract_t;

static inline int hmx_loss1d2_results_ok(const int *results, int len) {
  int p, i;
  if (!results || len != HMX_LOSS1D2_RESULT_INTS) return 0;
  for (p = 0; p < HMX_LOSS1D2_PLANES; ++p) {
    const int *plane = results + p * HMX_LOSS1D2_PLANE_INTS;
    const int case_idx = p % 12;
    const int cells = HMX_LOSS1D2_CASE_SHAPE[case_idx] == HMX_LOSS1D2_CASE_WIDE ? 64 * 128 : 64 * 64;
    uint32_t active_fnv = 2166136261u;
    int pristine_all = 1;
    uint32_t pristine_fnv = 2166136261u;
    for (i = 0; i < cells; ++i) {
      const int v = plane[i];
      if (v < 0 || v > 0xFFFF) return 0;
      /* finite half: exponent all ones (0x7C00) is NaN/Inf */
      if ((v & 0x7C00) == 0x7C00) return 0;
      if (v != (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3]) pristine_all = 0;
      active_fnv ^= (uint32_t)(v & 0xFF); active_fnv *= 16777619u;
      active_fnv ^= (uint32_t)((v >> 8) & 0xFF); active_fnv *= 16777619u;
      {
        const uint32_t pv = (uint32_t)HMX_LOSS1D2_RESULT_SENTINELS[i & 3];
        pristine_fnv ^= (pv & 0xFF); pristine_fnv *= 16777619u;
        pristine_fnv ^= ((pv >> 8) & 0xFF); pristine_fnv *= 16777619u;
      }
    }
    /* The active plane must not still be the pristine sentinel pattern, and
       its active FNV must differ from the pristine hash of the active cells. */
    if (pristine_all || active_fnv == pristine_fnv) return 0;
    /* Padding cells must exactly equal the expected sentinel pattern
       (an individual 0xA5A5 value is legitimate if it is the expected one). */
    for (i = cells; i < HMX_LOSS1D2_PLANE_INTS; ++i)
      if (plane[i] != (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3]) return 0;
  }
  return 1;
}

static inline hmx_loss1d2_contract_t hmx_loss1d2_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_loss1d2_contract_t c;
  unsigned sel;
  int i, k;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_LOSS1D2_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_LOSS1D2_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_LOSS1D2_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_SCHEMA]) != HMX_LOSS1D2_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != (int)HMX_LOSS1D2_STAMP ||
      (hmx_c2_u32(meta[HMX_LOSS1D2_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_LOSS1D2_META_BUILD_ID2]) != hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_LOSS1D2_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_LOSS1D2_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) { c.first_bad = "selector"; return c; }
#define L1D2_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_PRISTINE_FNV]) != HMX_LOSS1D2_PRISTINE_FNV)
    L1D2_FAIL("pristine_fnv");
  if (meta[HMX_LOSS1D2_META_FAILURE] != 0) L1D2_FAIL("failure_code");
  if (meta[HMX_LOSS1D2_META_FIRST_BAD] != 0) L1D2_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_ADDRESS_GATE]) != 0x1Fu) L1D2_FAIL("address_gate");
  if (meta[HMX_LOSS1D2_META_CLEANUP] != 0) L1D2_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_VTCM_GUARD]) != 3u) L1D2_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_L2_GUARD]) != 3u) L1D2_FAIL("l2_guard");
  if (meta[HMX_LOSS1D2_META_UNTOUCHED] != 1) L1D2_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_GUARD_ECHO_VTCM]) != HMX_LOSS1D2_EXPECT_ECHO) L1D2_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_GUARD_ECHO_L2]) != HMX_LOSS1D2_EXPECT_ECHO) L1D2_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_LOSS1D2_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_LOSS1D2_META_LOG2]) != 0x46543003u ||
      meta[HMX_LOSS1D2_META_LOG_LEN] != 3) L1D2_FAIL("operand_log");
  if (meta[HMX_LOSS1D2_META_BIAS_LOADS] != HMX_LOSS1D2_EXPECT_BIAS_LOADS) L1D2_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_RS_PAIR]) != HMX_LOSS1D2_EXPECT_RS_PAIR) L1D2_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_BIAS_SETS]) != HMX_LOSS1D2_EXPECT_BIAS_SETS) L1D2_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_LOSS1D2_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET) L1D2_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_LOSS1D2_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_LOSS1D2_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_LOSS1D2_META_RESTORE_WGT]) ||
      meta[HMX_LOSS1D2_META_RESTORE_MATCH] != 1) L1D2_FAIL("restore_checksum");
  if (meta[HMX_LOSS1D2_META_TOTAL_SYNC] != HMX_LOSS1D2_EXPECT_TOTAL_SYNC) L1D2_FAIL("sync_count");
  if (meta[HMX_LOSS1D2_META_INIT_SYNC] != HMX_LOSS1D2_EXPECT_INIT_SYNC) L1D2_FAIL("init_sync");
  if (meta[HMX_LOSS1D2_META_ITERS] != HMX_LOSS1D2_NS_STEPS ||
      meta[HMX_LOSS1D2_META_COMPLETED_ITERS] != HMX_LOSS1D2_NS_STEPS) L1D2_FAIL("iters");
  if (meta[HMX_LOSS1D2_META_GATE_POINTS] != HMX_LOSS1D2_CASES) L1D2_FAIL("gate_points");
  if (meta[HMX_LOSS1D2_META_CASES] != HMX_LOSS1D2_CASES) L1D2_FAIL("cases");
  if (meta[HMX_LOSS1D2_META_CASE_COUNTERS] != 1) L1D2_FAIL("case_counters");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_TOTAL_PRISTINE]) != HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE)
    L1D2_FAIL("total_pristine");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_COVERAGE]) != HMX_LOSS1D2_EXPECT_COVERAGE)
    L1D2_FAIL("coverage_total");
  if (meta[HMX_LOSS1D2_META_PLANE_PRISTINE] != 1) L1D2_FAIL("plane_pristine");
  if (meta[HMX_LOSS1D2_META_META_PADDING] != 1) L1D2_FAIL("meta_padding");
  if (hmx_c2_u32(meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO]) != HMX_LOSS1D2_INPUT_AGGREGATE_LO ||
      hmx_c2_u32(meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_HI]) != HMX_LOSS1D2_INPUT_AGGREGATE_HI)
    L1D2_FAIL("input_aggregate");
  /* Spare header words 50..(CASE_BASE-1) must be zero. */
  for (i = 50; i < HMX_LOSS1D2_META_CASE_BASE; ++i)
    if (meta[i] != 0) L1D2_FAIL("meta_spare");
  if (meta[HMX_LOSS1D2_META_COMPLETED_CASES] != HMX_LOSS1D2_CASES)
    L1D2_FAIL("completed_cases");
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int blk = HMX_LOSS1D2_META_CASE_BASE + k * HMX_LOSS1D2_META_CASE_STRIDE;
    for (i = 0; i < 13; ++i) {
      if (meta[blk + i] != HMX_LOSS1D2_EXPECT_CASE[HMX_LOSS1D2_CASE_SHAPE[k]][i])
        L1D2_FAIL("case_counts");
    }
    if (meta[blk + HMX_LOSS1D2_V_COVERAGE] != HMX_LOSS1D2_CASE_COVERAGE[HMX_LOSS1D2_CASE_SHAPE[k]])
      L1D2_FAIL("case_coverage");
    if (meta[blk + HMX_LOSS1D2_META_CASE_COMPLETED] != 1)
      L1D2_FAIL("case_completed");
    /* Within-block: offset 14 = observed iterations per case (must equal the
       contract NS steps), offset 15 spare = 0, 17..(STRIDE-1) spare = 0. */
    if (meta[blk + 14] != HMX_LOSS1D2_NS_STEPS) L1D2_FAIL("case_iters");
    if (meta[blk + 15] != 0) L1D2_FAIL("case_spare_15");
    for (i = HMX_LOSS1D2_META_CASE_COMPLETED + 1; i < HMX_LOSS1D2_META_CASE_STRIDE; ++i)
      if (meta[blk + i] != 0) L1D2_FAIL("case_spare");
  }
  /* Trailing metadata after the last case block must be zero. */
  for (i = HMX_LOSS1D2_META_CASE_BASE + HMX_LOSS1D2_CASES * HMX_LOSS1D2_META_CASE_STRIDE; i < HMX_LOSS1D2_METADATA_LEN; ++i)
    if (meta[i] != 0) L1D2_FAIL("meta_tail");
  c.all_ok = 1;
  c.first_bad = NULL;
  return c;
}

#endif
