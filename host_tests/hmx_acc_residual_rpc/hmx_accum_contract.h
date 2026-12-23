// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// ACCUM-CVT1: multi-scale conversion probe (Mode 50, 32x32,
// 8 seeds x 16 fresh-chain prefixes). schema 0x0C2A5011, stamp 0x0C2A600E.

#ifndef HEXATRAIN_HMX_ACCUM_CONTRACT_H
#define HEXATRAIN_HMX_ACCUM_CONTRACT_H

#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_ACCUM_MODE 50
#define HMX_ACCUM_Q 6
#define HMX_ACCUM_Q_FIRST 6
#define HMX_ACCUM_Q_LAST 6
#define HMX_ACCUM_SCHEMA 0x0C2A5011u
#define HMX_ACCUM_TRIALS 1
#define HMX_ACCUM_NSEEDS 8
#define HMX_ACCUM_K 16
#define HMX_ACCUM_CELLS 1024
#define HMX_ACCUM_POLICY_SLOTS 262144
/* Result ordering is two concatenated accum-f1/freq1-sized sections:
   [0,786432) scale64; [786432,1572864) scale32.  Within each
   section: (seed,variant,prefix,half{pos,neg,recon},cell). */
#define HMX_ACCUM_RESULT_INTS64 786432
#define HMX_ACCUM_RESULT_INTS 1572864
#define HMX_ACCUM_GATE_POINTS 5
#define HMX_ACCUM_METADATA_LEN 896
#define HMX_ACCUM_META_SEED_BASE 48
#define HMX_ACCUM_META_FNV_BASE 80
#define HMX_ACCUM_META_COUNT_BASE 592
#define HMX_ACCUM_META_COUNT_FIELDS 16
#define HMX_ACCUM_META_SEED_LO 0
#define HMX_ACCUM_META_SEED_HI 1
#define HMX_ACCUM_META_SEED_ECHO_VTCM 2
#define HMX_ACCUM_META_SEED_ECHO_L2 3

static const unsigned long long HMX_ACCUM_SEEDS[HMX_ACCUM_NSEEDS] = {
    0xE3C0117E5EEDF00Dull, 0xE3C0117E5EEDF00Eull,
    0xE3C0117E5EEDF00Full, 0xE3C0117E5EEDF010ull,
    0xE3C0117E5EEDF011ull, 0xE3C0117E5EEDF012ull,
    0xE3C0117E5EEDF013ull, 0xE3C0117E5EEDF014ull};

#define HMX_ACCUM_V_MMA 0
#define HMX_ACCUM_V_CVT 1
#define HMX_ACCUM_V_STORE 2
#define HMX_ACCUM_V_SYNC 3
#define HMX_ACCUM_V_MX 4
#define HMX_ACCUM_V_RECON_LOOPS 5
#define HMX_ACCUM_V_RECON_VECTORS 6
#define HMX_ACCUM_V_PRO_TILES 7
#define HMX_ACCUM_V_PRO_VECTORS 8
#define HMX_ACCUM_V_MID_TILES 9
#define HMX_ACCUM_V_MID_VECTORS 10
#define HMX_ACCUM_V_MMA_PLAIN 11
#define HMX_ACCUM_V_MMA_B3 12

static const int HMX_ACCUM_EXPECT_MMA[2] = {136, 408};
static const int HMX_ACCUM_EXPECT_CVT[2] = {64, 64};
static const int HMX_ACCUM_EXPECT_STORE[2] = {64, 64};
static const int HMX_ACCUM_EXPECT_SYNC[2] = {200, 882};
static const int HMX_ACCUM_EXPECT_MX[2] = {16, 16};
static const int HMX_ACCUM_EXPECT_RECON_LOOPS[2] = {32, 32};
static const int HMX_ACCUM_EXPECT_RECON_VECTORS[2] = {512, 512};
static const int HMX_ACCUM_EXPECT_PRO_TILES[2] = {0, 680};
static const int HMX_ACCUM_EXPECT_PRO_VECTORS[2] = {0, 10880};
static const int HMX_ACCUM_EXPECT_MID_TILES[2] = {0, 408};
static const int HMX_ACCUM_EXPECT_MID_VECTORS[2] = {0, 6528};
static const int HMX_ACCUM_EXPECT_MMA_PLAIN[2] = {136, 0};
static const int HMX_ACCUM_EXPECT_MMA_B3[2] = {0, 408};
static const int HMX_ACCUM_EXPECT_TOTAL_SYNC = 8658;
static const int HMX_ACCUM_EXPECT_INIT_SYNC = 2;
static const int HMX_ACCUM_EXPECT_BIAS_LOADS = 4;
/* First convert 0x0001 (bias0, retain); second 0x1001 (bias1, retain).
   In accum-1 the reused readout helper had second=0x1000 (clear+swap),
   which cleared the chain accumulator after every prefix. */
#define HMX_ACCUM_RS_CVT1 0x0001u
#define HMX_ACCUM_RS_CVT2 0x1001u
#define HMX_ACCUM_RS_CVT3 0x2001u
#define HMX_ACCUM_RS_CVT4 0x3001u
static const unsigned HMX_ACCUM_EXPECT_RS_PAIR = 0x10010001u;
static const unsigned HMX_ACCUM_EXPECT_RS_PAIR32 = 0x30012001u;
/* Packed set ids 0,1,2,3 (one byte each; old two-set value was 0x0100). */
static const unsigned HMX_ACCUM_EXPECT_BIAS_SETS = 0x03020100u;
/* Scale32 bias payloads are staged in the result POS/NEG buffers and
   loaded once as sets 2/3 before the run overwrites those buffers. */
#define HMX_ACCUM_BIAS2_OFFSET HMX_RS_POS_OFFSET
#define HMX_ACCUM_BIAS3_OFFSET HMX_RS_NEG_OFFSET
static const unsigned HMX_ACCUM_EXPECT_ECHO = 0x5A5A5A5Au;
static const unsigned HMX_ACCUM_EXPECT_BOUNDARY_TOTAL = 131522u;

enum hmx_accum_meta_index {
  HMX_ACCUM_META_BUILD_ID = 9,
  HMX_ACCUM_META_SELECTOR = 10,
  HMX_ACCUM_META_SCHEMA = 11,
  HMX_ACCUM_META_BUILD_ID2 = 12,
  HMX_ACCUM_META_SENTINEL_HITS = 13,
  HMX_ACCUM_META_FAILURE = 14,
  HMX_ACCUM_META_FIRST_BAD = 15,
  HMX_ACCUM_META_ADDRESS_GATE = 16,
  HMX_ACCUM_META_CLEANUP = 17,
  HMX_ACCUM_META_VTCM_GUARD = 18,
  HMX_ACCUM_META_L2_GUARD = 19,
  HMX_ACCUM_META_UNTOUCHED = 20,
  HMX_ACCUM_META_GUARD_ECHO_VTCM = 21,
  HMX_ACCUM_META_GUARD_ECHO_L2 = 22,
  HMX_ACCUM_META_LOG0 = 23,
  HMX_ACCUM_META_LOG1 = 24,
  HMX_ACCUM_META_LOG2 = 25,
  HMX_ACCUM_META_LOG_LEN = 26,
  HMX_ACCUM_META_BIAS_LOADS = 27,
  HMX_ACCUM_META_RS_PAIR = 28,
  HMX_ACCUM_META_BIAS_SETS = 29,
  HMX_ACCUM_META_BIAS0_ADDR = 30,
  HMX_ACCUM_META_BIAS1_ADDR = 31,
  HMX_ACCUM_META_RESTORE_PRE = 32,
  HMX_ACCUM_META_RESTORE_POST = 33,
  HMX_ACCUM_META_RESTORE_WGT = 34,
  HMX_ACCUM_META_RESTORE_MATCH = 35,
  HMX_ACCUM_META_TOTAL_SYNC = 36,
  HMX_ACCUM_META_SEED_COUNT = 37,
  HMX_ACCUM_META_INIT_SYNC = 38,
  HMX_ACCUM_META_STEP_COUNT = 39,
  HMX_ACCUM_META_GATE_POINTS = 40,
  HMX_ACCUM_META_RS_PAIR32 = 41,
  HMX_ACCUM_META_BIAS2_ADDR = 42,
  HMX_ACCUM_META_BIAS3_ADDR = 43
};

typedef struct hmx_accum_contract {
  int all_ok;
  int q_echo;
  int first_bad_seed;
  int first_bad_variant;
  const char *first_bad;
} hmx_accum_contract_t;

static inline hmx_accum_contract_t hmx_accum_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id,
    const unsigned *fnv) {
  hmx_accum_contract_t c;
  unsigned sel;
  int i, j, v, k;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1; c.first_bad_seed = -1; c.first_bad_variant = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_ACCUM_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_C2_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_ACCUM_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_ACCUM_META_SCHEMA]) != HMX_ACCUM_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != 0 &&
      (hmx_c2_u32(meta[HMX_ACCUM_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_ACCUM_META_BUILD_ID2]) != hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_ACCUM_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_ACCUM_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) { c.first_bad = "selector"; return c; }
#define ACCUM_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (meta[HMX_ACCUM_META_SENTINEL_HITS] != 0) ACCUM_FAIL("sentinel");
  if (meta[HMX_ACCUM_META_FAILURE] != 0) ACCUM_FAIL("failure_code");
  if (meta[HMX_ACCUM_META_FIRST_BAD] != 0) ACCUM_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_ADDRESS_GATE]) != 0x1Fu) ACCUM_FAIL("address_gate");
  if (meta[HMX_ACCUM_META_CLEANUP] != 0) ACCUM_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_VTCM_GUARD]) != 3u) ACCUM_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_L2_GUARD]) != 3u) ACCUM_FAIL("l2_guard");
  if (meta[HMX_ACCUM_META_UNTOUCHED] != 1) ACCUM_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_GUARD_ECHO_VTCM]) != HMX_ACCUM_EXPECT_ECHO) ACCUM_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_GUARD_ECHO_L2]) != HMX_ACCUM_EXPECT_ECHO) ACCUM_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_ACCUM_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_ACCUM_META_LOG2]) != 0x46543003u ||
      meta[HMX_ACCUM_META_LOG_LEN] != 3) ACCUM_FAIL("operand_log");
  if (meta[HMX_ACCUM_META_BIAS_LOADS] != HMX_ACCUM_EXPECT_BIAS_LOADS) ACCUM_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_RS_PAIR]) != HMX_ACCUM_EXPECT_RS_PAIR) ACCUM_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_RS_PAIR32]) != HMX_ACCUM_EXPECT_RS_PAIR32) ACCUM_FAIL("rs_pair32");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_BIAS_SETS]) != HMX_ACCUM_EXPECT_BIAS_SETS) ACCUM_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_ACCUM_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET) ACCUM_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_BIAS2_ADDR]) != HMX_ACCUM_BIAS2_OFFSET ||
      hmx_c2_u32(meta[HMX_ACCUM_META_BIAS3_ADDR]) != HMX_ACCUM_BIAS3_OFFSET) ACCUM_FAIL("bias_addr32");
  if (hmx_c2_u32(meta[HMX_ACCUM_META_RESTORE_PRE]) == 0 ||
      hmx_c2_u32(meta[HMX_ACCUM_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_ACCUM_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_ACCUM_META_RESTORE_PRE]) != hmx_c2_u32(meta[HMX_ACCUM_META_RESTORE_WGT]) ||
      meta[HMX_ACCUM_META_RESTORE_MATCH] != 1) ACCUM_FAIL("restore_checksum");
  if (meta[HMX_ACCUM_META_TOTAL_SYNC] != HMX_ACCUM_EXPECT_TOTAL_SYNC) ACCUM_FAIL("sync_count");
  if (meta[HMX_ACCUM_META_SEED_COUNT] != HMX_ACCUM_NSEEDS) ACCUM_FAIL("seed_count");
  if (meta[HMX_ACCUM_META_INIT_SYNC] != HMX_ACCUM_EXPECT_INIT_SYNC) ACCUM_FAIL("init_sync");
  if (meta[HMX_ACCUM_META_STEP_COUNT] != HMX_ACCUM_K) ACCUM_FAIL("step_count");
  if (meta[HMX_ACCUM_META_GATE_POINTS] != HMX_ACCUM_GATE_POINTS) ACCUM_FAIL("gate_points");
  if (!fnv) return c;
  for (i = 0; i < HMX_ACCUM_NSEEDS; ++i) {
    if ((unsigned)meta[HMX_ACCUM_META_SEED_BASE + i * 4 + HMX_ACCUM_META_SEED_LO] !=
        (unsigned)HMX_ACCUM_SEEDS[i] ||
        (unsigned)meta[HMX_ACCUM_META_SEED_BASE + i * 4 + HMX_ACCUM_META_SEED_HI] !=
        (unsigned)(HMX_ACCUM_SEEDS[i] >> 32)) {
      c.first_bad_seed = i; ACCUM_FAIL("seed_id");
    }
    if (hmx_c2_u32(meta[HMX_ACCUM_META_SEED_BASE + i * 4 + HMX_ACCUM_META_SEED_ECHO_VTCM]) != HMX_ACCUM_EXPECT_ECHO ||
        hmx_c2_u32(meta[HMX_ACCUM_META_SEED_BASE + i * 4 + HMX_ACCUM_META_SEED_ECHO_L2]) != HMX_ACCUM_EXPECT_ECHO) {
      c.first_bad_seed = i; ACCUM_FAIL("seed_echo");
    }
    for (j = 0; j < HMX_ACCUM_K; ++j) {
      for (k = 0; k < 4; ++k) {
        if ((unsigned)meta[HMX_ACCUM_META_FNV_BASE +
                           (i * HMX_ACCUM_K + j) * 4 + k] !=
            fnv[(i * HMX_ACCUM_K + j) * 4 + k]) {
          c.first_bad_seed = i; ACCUM_FAIL("step_operand_fnv");
        }
      }
    }
    for (v = 0; v < 2; ++v) {
      const int b = HMX_ACCUM_META_COUNT_BASE + (i * 2 + v) * HMX_ACCUM_META_COUNT_FIELDS;
      if (meta[b + HMX_ACCUM_V_MMA] != HMX_ACCUM_EXPECT_MMA[v] ||
          meta[b + HMX_ACCUM_V_CVT] != HMX_ACCUM_EXPECT_CVT[v] ||
          meta[b + HMX_ACCUM_V_STORE] != HMX_ACCUM_EXPECT_STORE[v] ||
          meta[b + HMX_ACCUM_V_SYNC] != HMX_ACCUM_EXPECT_SYNC[v] ||
          meta[b + HMX_ACCUM_V_MX] != HMX_ACCUM_EXPECT_MX[v] ||
          meta[b + HMX_ACCUM_V_RECON_LOOPS] != HMX_ACCUM_EXPECT_RECON_LOOPS[v] ||
          meta[b + HMX_ACCUM_V_RECON_VECTORS] != HMX_ACCUM_EXPECT_RECON_VECTORS[v]) {
        c.first_bad_seed = i; c.first_bad_variant = v; ACCUM_FAIL("counts");
      }
      if (meta[b + HMX_ACCUM_V_PRO_TILES] != HMX_ACCUM_EXPECT_PRO_TILES[v] ||
          meta[b + HMX_ACCUM_V_PRO_VECTORS] != HMX_ACCUM_EXPECT_PRO_VECTORS[v] ||
          meta[b + HMX_ACCUM_V_MID_TILES] != HMX_ACCUM_EXPECT_MID_TILES[v] ||
          meta[b + HMX_ACCUM_V_MID_VECTORS] != HMX_ACCUM_EXPECT_MID_VECTORS[v]) {
        c.first_bad_seed = i; c.first_bad_variant = v; ACCUM_FAIL("stream_counts");
      }
      if (meta[b + HMX_ACCUM_V_MMA_PLAIN] != HMX_ACCUM_EXPECT_MMA_PLAIN[v] ||
          meta[b + HMX_ACCUM_V_MMA_B3] != HMX_ACCUM_EXPECT_MMA_B3[v]) {
        c.first_bad_seed = i; c.first_bad_variant = v; ACCUM_FAIL("mma_split");
      }
    }
  }
#undef ACCUM_FAIL
  c.all_ok = 1; c.first_bad = "ok";
  return c;
}

static inline int hmx_accum_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_ACCUM_RESULT_INTS) return 0;
  for (i = 0; i < HMX_ACCUM_RESULT_INTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

#endif
