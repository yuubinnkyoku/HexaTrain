// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Bias-1 (Mode 50, N=8 seeds), schema 0x0C2A500D, stamp 0x0C2A600A.

#ifndef HEXATRAIN_HMX_BIAS_CONTRACT_H
#define HEXATRAIN_HMX_BIAS_CONTRACT_H

#include <string.h>
#include "hmx_c2_contract.h"
#include "hmx_rs_contract.h"

#define HMX_BIAS_MODE 50
#define HMX_BIAS_Q 6
#define HMX_BIAS_Q_FIRST 6
#define HMX_BIAS_Q_LAST 6
#define HMX_BIAS_SCHEMA 0x0C2A500Du
#define HMX_BIAS_TRIALS 1
#define HMX_BIAS_NSEEDS 8
#define HMX_BIAS_POLICY_SLOTS 114688
#define HMX_BIAS_RESULT_SLOTS (HMX_BIAS_NSEEDS * HMX_RS_TOTAL_SLOTS)
#define HMX_BIAS_METADATA_LEN 688
#define HMX_BIAS_SEED_BASE 48
#define HMX_BIAS_SEED_FIELDS 80
#define HMX_BIAS_SUB_META(si, sub, field) \
  (HMX_BIAS_SEED_BASE + (si) * HMX_BIAS_SEED_FIELDS + (sub) * 16 + (field))
#define HMX_BIAS_SEED_LO 64
#define HMX_BIAS_SEED_HI 65
#define HMX_BIAS_SEED_ECHO_VTCM 66
#define HMX_BIAS_SEED_ECHO_L2 67

static const unsigned long long HMX_BIAS_SEEDS[HMX_BIAS_NSEEDS] = {
    0xE3C0117E5EEDF00Dull, 0xE3C0117E5EEDF00Eull,
    0xE3C0117E5EEDF00Full, 0xE3C0117E5EEDF010ull,
    0xE3C0117E5EEDF011ull, 0xE3C0117E5EEDF012ull,
    0xE3C0117E5EEDF013ull, 0xE3C0117E5EEDF014ull};

#define HMX_BIAS_SUB_COUNTS_TOTAL 0
#define HMX_BIAS_SUB_COUNTS_PLAIN 1
#define HMX_BIAS_SUB_COUNTS_B3 2
#define HMX_BIAS_SUB_RECON_LOOPS 3
#define HMX_BIAS_SUB_RECON_VECTORS 4
#define HMX_BIAS_SUB_MID_TILES 5
#define HMX_BIAS_SUB_MID_VECTORS 6
#define HMX_BIAS_SUB_PRO_TILES 7
#define HMX_BIAS_SUB_PRO_VECTORS 8
#define HMX_BIAS_SUB_SYNC 9
#define HMX_BIAS_SUB_FNV_AHI 10
#define HMX_BIAS_SUB_FNV_ALO 11
#define HMX_BIAS_SUB_FNV_WHI 12
#define HMX_BIAS_SUB_FNV_WLO 13
#define HMX_BIAS_SUB_FNV_PLAIN_ACT 14
#define HMX_BIAS_SUB_FNV_PLAIN_WGT 15

static const unsigned HMX_BIAS_EXPECT_COUNTS_TOTAL[4] = {
    0x04040402u, 0x10102008u, 0x04040402u, 0x04040402u};
static const unsigned HMX_BIAS_EXPECT_COUNTS_PLAIN[4] = {
    0x02020101u, 0x08080804u, 0x02020101u, 0x02020101u};
static const unsigned HMX_BIAS_EXPECT_COUNTS_B3[4] = {
    0x02020301u, 0x08081804u, 0x02020301u, 0x02020301u};
static const int HMX_BIAS_EXPECT_RECON_LOOPS[4] = {2, 8, 2, 2};
static const int HMX_BIAS_EXPECT_RECON_VECTORS[4] = {32, 128, 32, 32};
static const int HMX_BIAS_EXPECT_MID_TILES[4] = {3, 24, 3, 3};
static const int HMX_BIAS_EXPECT_MID_VECTORS[4] = {48, 384, 48, 48};
static const int HMX_BIAS_EXPECT_PRO_TILES[4] = {5, 40, 5, 5};
static const int HMX_BIAS_EXPECT_PRO_VECTORS[4] = {80, 640, 80, 80};
static const int HMX_BIAS_EXPECT_SYNC[4] = {11, 78, 11, 11};
static const int HMX_BIAS_EXPECT_TOTAL_SYNC = 890;
static const int HMX_BIAS_EXPECT_INIT_SYNC = 2;
static const int HMX_BIAS_EXPECT_BIAS_LOADS = 2;
static const unsigned HMX_BIAS_EXPECT_RS_PAIR = 0x10000001u;
static const unsigned HMX_BIAS_EXPECT_BIAS_SETS = 0x00000100u;
static const unsigned HMX_BIAS_EXPECT_ECHO = 0x5A5A5A5Au;

enum hmx_bias_meta_index {
  HMX_BIAS_META_BUILD_ID = 9,
  HMX_BIAS_META_SELECTOR = 10,
  HMX_BIAS_META_SCHEMA = 11,
  HMX_BIAS_META_BUILD_ID2 = 12,
  HMX_BIAS_META_SENTINEL_HITS = 13,
  HMX_BIAS_META_FAILURE = 14,
  HMX_BIAS_META_FIRST_BAD = 15,
  HMX_BIAS_META_ADDRESS_GATE = 16,
  HMX_BIAS_META_CLEANUP = 17,
  HMX_BIAS_META_VTCM_GUARD = 18,
  HMX_BIAS_META_L2_GUARD = 19,
  HMX_BIAS_META_UNTOUCHED = 20,
  HMX_BIAS_META_GUARD_ECHO_VTCM = 21,
  HMX_BIAS_META_GUARD_ECHO_L2 = 22,
  HMX_BIAS_META_LOG0 = 23,
  HMX_BIAS_META_LOG1 = 24,
  HMX_BIAS_META_LOG2 = 25,
  HMX_BIAS_META_LOG_LEN = 26,
  HMX_BIAS_META_BIAS_LOADS = 27,
  HMX_BIAS_META_RS_PAIR = 28,
  HMX_BIAS_META_BIAS_SETS = 29,
  HMX_BIAS_META_BIAS0_ADDR = 30,
  HMX_BIAS_META_BIAS1_ADDR = 31,
  HMX_BIAS_META_RESTORE_PRE = 32,
  HMX_BIAS_META_RESTORE_POST = 33,
  HMX_BIAS_META_RESTORE_WGT = 34,
  HMX_BIAS_META_RESTORE_MATCH = 35,
  HMX_BIAS_META_TOTAL_SYNC = 36,
  HMX_BIAS_META_SEED_COUNT = 37,
  HMX_BIAS_META_INIT_SYNC = 38
};

typedef struct hmx_bias_contract {
  int all_ok;
  int q_echo;
  int first_bad_seed;
  int first_bad_sub;
  const char *first_bad;
} hmx_bias_contract_t;

static inline hmx_bias_contract_t hmx_bias_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id,
    const unsigned *fnv) {
  hmx_bias_contract_t c;
  unsigned sel;
  int i, sub;
  memset(&c, 0, sizeof(c));
  c.q_echo = -1;
  c.first_bad_seed = -1;
  c.first_bad_sub = -1;
  c.first_bad = "meta_len";
  if (!meta || meta_len != HMX_BIAS_METADATA_LEN) return c;
  if (meta[HMX_C2_META_GENERIC_MAGIC] != (int)HMX_C2_MAGIC ||
      meta[HMX_C2_META_GENERIC_ARCH] != HMX_C2_ARCH ||
      meta[HMX_C2_META_GENERIC_VTCM] != HMX_C2_VTCM_BYTES ||
      meta[HMX_C2_META_GENERIC_POWER] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_A] != 0 ||
      meta[HMX_C2_META_GENERIC_LOCK_B] != 0 ||
      meta[HMX_C2_META_GENERIC_HMX] != 1 ||
      meta[HMX_C2_META_GENERIC_TRIALS] != HMX_BIAS_TRIALS) {
    c.first_bad = "generic"; return c;
  }
  if (hmx_c2_u32(meta[HMX_BIAS_META_SCHEMA]) != HMX_BIAS_SCHEMA) {
    c.first_bad = "schema"; return c;
  }
  if (expected_build_id != 0 &&
      (hmx_c2_u32(meta[HMX_BIAS_META_BUILD_ID]) != hmx_c2_u32(expected_build_id) ||
       hmx_c2_u32(meta[HMX_BIAS_META_BUILD_ID2]) !=
           hmx_c2_u32(expected_build_id))) {
    c.first_bad = "build_id"; return c;
  }
  sel = hmx_c2_u32(meta[HMX_BIAS_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFFu);
  if ((int)(sel & 0xFFu) != HMX_BIAS_MODE || c.q_echo != requested_q ||
      (sel >> 16) != 0) {
    c.first_bad = "selector"; return c;
  }
#define BIAS_GLOBAL_FAIL(tag) do { c.first_bad = (tag); return c; } while (0)
  if (meta[HMX_BIAS_META_SENTINEL_HITS] != 0) BIAS_GLOBAL_FAIL("sentinel");
  if (meta[HMX_BIAS_META_FAILURE] != 0) BIAS_GLOBAL_FAIL("failure_code");
  if (meta[HMX_BIAS_META_FIRST_BAD] != 0) BIAS_GLOBAL_FAIL("first_bad");
  if (hmx_c2_u32(meta[HMX_BIAS_META_ADDRESS_GATE]) != 0x1Fu)
    BIAS_GLOBAL_FAIL("address_gate");
  if (meta[HMX_BIAS_META_CLEANUP] != 0) BIAS_GLOBAL_FAIL("cleanup");
  if (hmx_c2_u32(meta[HMX_BIAS_META_VTCM_GUARD]) != 3u) BIAS_GLOBAL_FAIL("vtcm_guard");
  if (hmx_c2_u32(meta[HMX_BIAS_META_L2_GUARD]) != 3u) BIAS_GLOBAL_FAIL("l2_guard");
  if (meta[HMX_BIAS_META_UNTOUCHED] != 1) BIAS_GLOBAL_FAIL("untouched");
  if (hmx_c2_u32(meta[HMX_BIAS_META_GUARD_ECHO_VTCM]) != HMX_BIAS_EXPECT_ECHO)
    BIAS_GLOBAL_FAIL("guard_echo_vtcm");
  if (hmx_c2_u32(meta[HMX_BIAS_META_GUARD_ECHO_L2]) != HMX_BIAS_EXPECT_ECHO)
    BIAS_GLOBAL_FAIL("guard_echo_l2");
  if (hmx_c2_u32(meta[HMX_BIAS_META_LOG0]) != 0x46543001u ||
      hmx_c2_u32(meta[HMX_BIAS_META_LOG1]) != 0x46543002u ||
      hmx_c2_u32(meta[HMX_BIAS_META_LOG2]) != 0x46543003u ||
      meta[HMX_BIAS_META_LOG_LEN] != 3) BIAS_GLOBAL_FAIL("operand_log");
  if (meta[HMX_BIAS_META_BIAS_LOADS] != HMX_BIAS_EXPECT_BIAS_LOADS)
    BIAS_GLOBAL_FAIL("bias_loads");
  if (hmx_c2_u32(meta[HMX_BIAS_META_RS_PAIR]) != HMX_BIAS_EXPECT_RS_PAIR)
    BIAS_GLOBAL_FAIL("rs_pair");
  if (hmx_c2_u32(meta[HMX_BIAS_META_BIAS_SETS]) != HMX_BIAS_EXPECT_BIAS_SETS)
    BIAS_GLOBAL_FAIL("bias_sets");
  if (hmx_c2_u32(meta[HMX_BIAS_META_BIAS0_ADDR]) != HMX_RS_BIAS0_OFFSET ||
      hmx_c2_u32(meta[HMX_BIAS_META_BIAS1_ADDR]) != HMX_RS_BIAS1_OFFSET)
    BIAS_GLOBAL_FAIL("bias_addr");
  if (hmx_c2_u32(meta[HMX_BIAS_META_RESTORE_PRE]) == 0 ||
      hmx_c2_u32(meta[HMX_BIAS_META_RESTORE_PRE]) !=
          hmx_c2_u32(meta[HMX_BIAS_META_RESTORE_POST]) ||
      hmx_c2_u32(meta[HMX_BIAS_META_RESTORE_PRE]) !=
          hmx_c2_u32(meta[HMX_BIAS_META_RESTORE_WGT]) ||
      meta[HMX_BIAS_META_RESTORE_MATCH] != 1) BIAS_GLOBAL_FAIL("restore_checksum");
  if (meta[HMX_BIAS_META_TOTAL_SYNC] != HMX_BIAS_EXPECT_TOTAL_SYNC)
    BIAS_GLOBAL_FAIL("sync_count");
  if (meta[HMX_BIAS_META_SEED_COUNT] != HMX_BIAS_NSEEDS)
    BIAS_GLOBAL_FAIL("seed_count");
  if (meta[HMX_BIAS_META_INIT_SYNC] != HMX_BIAS_EXPECT_INIT_SYNC)
    BIAS_GLOBAL_FAIL("init_sync");

  if (!fnv) return c;
  for (i = 0; i < HMX_BIAS_NSEEDS; ++i) {
    if (((unsigned long long)(unsigned)meta[HMX_BIAS_SEED_BASE + i * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_LO] & 0xFFFFFFFFull) !=
        (HMX_BIAS_SEEDS[i] & 0xFFFFFFFFull) ||
        ((unsigned long long)(unsigned)meta[HMX_BIAS_SEED_BASE + i * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_HI] & 0xFFFFFFFFull) !=
        (HMX_BIAS_SEEDS[i] >> 32)) {
      c.first_bad_seed = i; BIAS_GLOBAL_FAIL("seed_id");
    }
    if (hmx_c2_u32(meta[HMX_BIAS_SEED_BASE + i * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_ECHO_VTCM]) != HMX_BIAS_EXPECT_ECHO ||
        hmx_c2_u32(meta[HMX_BIAS_SEED_BASE + i * HMX_BIAS_SEED_FIELDS + HMX_BIAS_SEED_ECHO_L2]) != HMX_BIAS_EXPECT_ECHO) {
      c.first_bad_seed = i; BIAS_GLOBAL_FAIL("seed_echo");
    }
    for (sub = 0; sub < 4; ++sub) {
      if ((unsigned)meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_COUNTS_TOTAL)] != HMX_BIAS_EXPECT_COUNTS_TOTAL[sub] ||
          (unsigned)meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_COUNTS_PLAIN)] != HMX_BIAS_EXPECT_COUNTS_PLAIN[sub] ||
          (unsigned)meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_COUNTS_B3)] != HMX_BIAS_EXPECT_COUNTS_B3[sub]) {
        c.first_bad_seed = i; c.first_bad_sub = sub; BIAS_GLOBAL_FAIL("counts");
      }
      if (meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_RECON_LOOPS)] != HMX_BIAS_EXPECT_RECON_LOOPS[sub] ||
          meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_RECON_VECTORS)] != HMX_BIAS_EXPECT_RECON_VECTORS[sub]) {
        c.first_bad_seed = i; c.first_bad_sub = sub; BIAS_GLOBAL_FAIL("recon_counts");
      }
      if (meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_MID_TILES)] != HMX_BIAS_EXPECT_MID_TILES[sub] ||
          meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_MID_VECTORS)] != HMX_BIAS_EXPECT_MID_VECTORS[sub] ||
          meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_PRO_TILES)] != HMX_BIAS_EXPECT_PRO_TILES[sub] ||
          meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_PRO_VECTORS)] != HMX_BIAS_EXPECT_PRO_VECTORS[sub]) {
        c.first_bad_seed = i; c.first_bad_sub = sub; BIAS_GLOBAL_FAIL("stream_counts");
      }
      if (meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_SYNC)] != HMX_BIAS_EXPECT_SYNC[sub]) {
        c.first_bad_seed = i; c.first_bad_sub = sub; BIAS_GLOBAL_FAIL("sync_count");
      }
      for (int k = 0; k < 4; ++k) {
        if ((unsigned)meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_FNV_AHI + k)] != fnv[(i * 4 + sub) * 4 + k]) {
          c.first_bad_seed = i; c.first_bad_sub = sub; BIAS_GLOBAL_FAIL("operand_fnv");
        }
      }
      if ((unsigned)meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_FNV_PLAIN_ACT)] != fnv[(i * 4 + sub) * 4] ||
          (unsigned)meta[HMX_BIAS_SUB_META(i, sub, HMX_BIAS_SUB_FNV_PLAIN_WGT)] != fnv[(i * 4 + sub) * 4 + 2]) {
        c.first_bad_seed = i; c.first_bad_sub = sub; BIAS_GLOBAL_FAIL("operand_fnv");
      }
    }
  }
#undef BIAS_GLOBAL_FAIL
  c.all_ok = 1;
  c.first_bad = "ok";
  return c;
}

static inline int hmx_bias_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_BIAS_RESULT_SLOTS) return 0;
  for (i = 0; i < HMX_BIAS_RESULT_SLOTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

#endif
