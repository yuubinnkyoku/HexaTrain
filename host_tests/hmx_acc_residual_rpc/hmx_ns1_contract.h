// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// NS-1: Newton-Schulz (NS5) precision probe on B3/R2 (Mode 51), rev 2.
// schema 0x0C2A5013, stamp 0x0C2A6010.

#ifndef HEXATRAIN_HMX_NS1_CONTRACT_H
#define HEXATRAIN_HMX_NS1_CONTRACT_H

#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_NS1_MODE 51
#define HMX_NS1_Q 6
#define HMX_NS1_Q_FIRST 6
#define HMX_NS1_Q_LAST 6
#define HMX_NS1_SCHEMA 0x0C2A5013u
#define HMX_NS1_TRIALS 1
#define HMX_NS1_CELLS 1024
#define HMX_NS1_ITERS 5
#define HMX_NS1_RESULT_INTS 15360
#define HMX_NS1_P_BASE 0
#define HMX_NS1_H_BASE 5120
#define HMX_NS1_L_BASE 10240
#define HMX_NS1_METADATA_LEN 128
#define HMX_NS1_META_COUNT_BASE 64
#define HMX_NS1_META_COUNT_FIELDS 16

enum hmx_ns1_meta_index {
  HMX_NS1_META_BUILD_ID = 9,
  HMX_NS1_META_SELECTOR = 10,
  HMX_NS1_META_SCHEMA = 11,
  HMX_NS1_META_BUILD_ID2 = 12,
  HMX_NS1_META_SENTINEL_HITS = 13,
  HMX_NS1_META_FAILURE = 14,
  HMX_NS1_META_FIRST_BAD = 15,
  HMX_NS1_META_ADDRESS_GATE = 16,
  HMX_NS1_META_CLEANUP = 17,
  HMX_NS1_META_VTCM_GUARD = 18,
  HMX_NS1_META_L2_GUARD = 19,
  HMX_NS1_META_UNTOUCHED = 20,
  HMX_NS1_META_GUARD_ECHO_VTCM = 21,
  HMX_NS1_META_GUARD_ECHO_L2 = 22,
  HMX_NS1_META_LOG0 = 23,
  HMX_NS1_META_LOG1 = 24,
  HMX_NS1_META_LOG2 = 25,
  HMX_NS1_META_LOG_LEN = 26,
  HMX_NS1_META_BIAS_LOADS = 27,
  HMX_NS1_META_RS_PAIR = 28,
  HMX_NS1_META_BIAS_SETS = 29,
  HMX_NS1_META_BIAS0_ADDR = 30,
  HMX_NS1_META_BIAS1_ADDR = 31,
  HMX_NS1_META_RESTORE_PRE = 32,
  HMX_NS1_META_RESTORE_POST = 33,
  HMX_NS1_META_RESTORE_WGT = 34,
  HMX_NS1_META_RESTORE_MATCH = 35,
  HMX_NS1_META_TOTAL_SYNC = 36,
  HMX_NS1_META_INIT_SYNC = 37,
  HMX_NS1_META_ITERS = 38,
  HMX_NS1_META_COMPLETED_ITERS = 39,
  HMX_NS1_META_GATE_POINTS = 40
};

enum hmx_ns1_count_index {
  HMX_NS1_V_MMA = 0,
  HMX_NS1_V_CVT = 1,
  HMX_NS1_V_STORE = 2,
  HMX_NS1_V_SYNC = 3,
  HMX_NS1_V_MX = 4,
  HMX_NS1_V_RECON_LOOPS = 5,
  HMX_NS1_V_RECON_VECTORS = 6,
  HMX_NS1_V_PRO_TILES = 7,
  HMX_NS1_V_PRO_VECTORS = 8,
  HMX_NS1_V_MID_TILES = 9,
  HMX_NS1_V_MID_VECTORS = 10,
  HMX_NS1_V_MMA_PLAIN = 11,
  HMX_NS1_V_MMA_B3 = 12
};

/* Actual instruction/sync counts for both arms, 5 iterations. */
static const int HMX_NS1_EXPECT_MMA = 140;
static const int HMX_NS1_EXPECT_CVT = 120;
static const int HMX_NS1_EXPECT_STORE = 120;
static const int HMX_NS1_EXPECT_SYNC = 400;
static const int HMX_NS1_EXPECT_MX = 40;
static const int HMX_NS1_EXPECT_RECON_LOOPS = 60;
static const int HMX_NS1_EXPECT_RECON_VECTORS = 960;
static const int HMX_NS1_EXPECT_PRO_TILES = 150;
static const int HMX_NS1_EXPECT_PRO_VECTORS = 2400;
static const int HMX_NS1_EXPECT_MID_TILES = 90;
static const int HMX_NS1_EXPECT_MID_VECTORS = 1440;
static const int HMX_NS1_EXPECT_MMA_PLAIN = 50;
static const int HMX_NS1_EXPECT_MMA_B3 = 90;
static const int HMX_NS1_EXPECT_TOTAL_SYNC = 402;
static const int HMX_NS1_EXPECT_INIT_SYNC = 2;
static const int HMX_NS1_EXPECT_BIAS_LOADS = 2;
static const unsigned HMX_NS1_EXPECT_RS_PAIR = 0x10010001u;
static const unsigned HMX_NS1_EXPECT_BIAS_SETS = 0x00000100u;
static const unsigned HMX_NS1_EXPECT_ECHO = 0x5A5A5A5Au;

typedef struct hmx_ns1_contract {
  int all_ok;
  int q_echo;
  int first_bad_seed;
  int first_bad_variant;
  const char *first_bad;
} hmx_ns1_contract_t;

static inline int hmx_ns1_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_NS1_RESULT_INTS) return 0;
  for (i = 0; i < HMX_NS1_RESULT_INTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

static inline hmx_ns1_contract_t hmx_ns1_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_ns1_contract_t c;
  unsigned sel;
  unsigned b;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1; c.first_bad_seed = -1; c.first_bad_variant = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_NS1_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_C2_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_NS1_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_NS1_META_SCHEMA]) != HMX_NS1_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != 0 &&
      (hmx_c2_u32(meta[HMX_NS1_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_NS1_META_BUILD_ID2]) != hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_NS1_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_NS1_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) { c.first_bad = "selector"; return c; }
#define NS1_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (meta[HMX_NS1_META_SENTINEL_HITS] != 0) NS1_FAIL("sentinel");
  if (meta[HMX_NS1_META_FAILURE] != 0) NS1_FAIL("failure_code");
  if (meta[HMX_NS1_META_FIRST_BAD] != 0) NS1_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_NS1_META_ADDRESS_GATE]) != 0x1Fu) NS1_FAIL("address_gate");
  if (meta[HMX_NS1_META_CLEANUP] != 0) NS1_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_NS1_META_VTCM_GUARD]) != 3u) NS1_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_NS1_META_L2_GUARD]) != 3u) NS1_FAIL("l2_guard");
  if (meta[HMX_NS1_META_UNTOUCHED] != 1) NS1_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_NS1_META_GUARD_ECHO_VTCM]) != HMX_NS1_EXPECT_ECHO) NS1_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_NS1_META_GUARD_ECHO_L2]) != HMX_NS1_EXPECT_ECHO) NS1_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_NS1_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_NS1_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_NS1_META_LOG2]) != 0x46543003u ||
      meta[HMX_NS1_META_LOG_LEN] != 3) NS1_FAIL("operand_log");
  if (meta[HMX_NS1_META_BIAS_LOADS] != HMX_NS1_EXPECT_BIAS_LOADS) NS1_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_NS1_META_RS_PAIR]) != HMX_NS1_EXPECT_RS_PAIR) NS1_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_NS1_META_BIAS_SETS]) != HMX_NS1_EXPECT_BIAS_SETS) NS1_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_NS1_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_NS1_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET) NS1_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_NS1_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_NS1_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_NS1_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_NS1_META_RESTORE_WGT]) ||
      meta[HMX_NS1_META_RESTORE_MATCH] != 1) NS1_FAIL("restore_checksum");
  if (meta[HMX_NS1_META_TOTAL_SYNC] != HMX_NS1_EXPECT_TOTAL_SYNC) NS1_FAIL("sync_count");
  if (meta[HMX_NS1_META_INIT_SYNC] != HMX_NS1_EXPECT_INIT_SYNC) NS1_FAIL("init_sync");
  if (meta[HMX_NS1_META_ITERS] != HMX_NS1_ITERS ||
      meta[HMX_NS1_META_COMPLETED_ITERS] != HMX_NS1_ITERS) NS1_FAIL("iters");
  if (meta[HMX_NS1_META_GATE_POINTS] != 5) NS1_FAIL("gate_points");
  b = (unsigned)HMX_NS1_META_COUNT_BASE;
  if (meta[b + HMX_NS1_V_MMA] != HMX_NS1_EXPECT_MMA ||
      meta[b + HMX_NS1_V_CVT] != HMX_NS1_EXPECT_CVT ||
      meta[b + HMX_NS1_V_STORE] != HMX_NS1_EXPECT_STORE ||
      meta[b + HMX_NS1_V_SYNC] != HMX_NS1_EXPECT_SYNC ||
      meta[b + HMX_NS1_V_MX] != HMX_NS1_EXPECT_MX ||
      meta[b + HMX_NS1_V_RECON_LOOPS] != HMX_NS1_EXPECT_RECON_LOOPS ||
      meta[b + HMX_NS1_V_RECON_VECTORS] != HMX_NS1_EXPECT_RECON_VECTORS ||
      meta[b + HMX_NS1_V_PRO_TILES] != HMX_NS1_EXPECT_PRO_TILES ||
      meta[b + HMX_NS1_V_PRO_VECTORS] != HMX_NS1_EXPECT_PRO_VECTORS ||
      meta[b + HMX_NS1_V_MID_TILES] != HMX_NS1_EXPECT_MID_TILES ||
      meta[b + HMX_NS1_V_MID_VECTORS] != HMX_NS1_EXPECT_MID_VECTORS ||
      meta[b + HMX_NS1_V_MMA_PLAIN] != HMX_NS1_EXPECT_MMA_PLAIN ||
      meta[b + HMX_NS1_V_MMA_B3] != HMX_NS1_EXPECT_MMA_B3) NS1_FAIL("counts");
#undef NS1_FAIL
  c.all_ok = 1; c.first_bad = "ok";
  return c;
}

#endif
