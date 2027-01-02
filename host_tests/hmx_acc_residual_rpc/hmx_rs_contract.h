// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Realshape B3+R2 (Mode 50, q=6, schema 0x0C2A500B, stamp 0x0C2A6008).
// One invocation covers S0 (rev2 32x32 positive control), S1 (64x64x64
// multi-tile+k), S2 (dX transposed weight), S3 (dW both transposed).
// Each sub has plain and B3 variants.

#ifndef HEXATRAIN_HMX_RS_CONTRACT_H
#define HEXATRAIN_HMX_RS_CONTRACT_H

#include "hmx_c2_contract.h"
#include "hmx_ft_contract.h"
#include <string.h>

#define HMX_RS_MODE 50
#define HMX_RS_Q 6
#define HMX_RS_Q_FIRST 6
#define HMX_RS_Q_LAST 6
#define HMX_RS_SCHEMA 0x0C2A500Cu
#define HMX_RS_TRIALS 1

#define HMX_RS_SUBCASES 4
#define HMX_RS_VARIANTS 2
#define HMX_RS_BRANCHES 3
#define HMX_RS_TOTAL_SLOTS 43008
#define HMX_RS_POLICY_SLOTS 14336
#define HMX_RS_METADATA_LEN 112

/* Result ordering: for each sub, variant 0 (plain) then variant 1 (B3);
 * each variant is pos[cell], neg[cell], recon[cell]. */
static const int HMX_RS_CELLS[4] = {1024, 4096, 1024, 1024};
static const int HMX_RS_SLOT_BASE[4] = {0, 6144, 30720, 36864};
static const int HMX_RS_POLICY_BASE[4] = {0, 2048, 10240, 12288};

static inline int hmx_rs_slot_base(int sub, int variant) {
  return HMX_RS_SLOT_BASE[sub] + variant * 3 * HMX_RS_CELLS[sub];
}

#define HMX_RS_ACT_OFFSET HMX_FT_ACT_OFFSET
#define HMX_RS_WGT_OFFSET HMX_FT_WGT_OFFSET
#define HMX_RS_POS_OFFSET HMX_FT_POS_OFFSET
#define HMX_RS_NEG_OFFSET HMX_FT_NEG_OFFSET
#define HMX_RS_RECON_OFFSET HMX_FT_RECON_OFFSET
#define HMX_RS_BIAS0_OFFSET HMX_FT_BIAS0_OFFSET
#define HMX_RS_BIAS1_OFFSET HMX_FT_BIAS1_OFFSET
#define HMX_RS_VTCM_BYTES HMX_FT_VTCM_BYTES
#define HMX_RS_VTCM_USED HMX_FT_VTCM_USED
#define HMX_RS_GUARD_BYTES HMX_FT_GUARD_BYTES
#define HMX_RS_VTCM_GUARD_LO_OFFSET HMX_FT_VTCM_GUARD_LO_OFFSET
#define HMX_RS_VTCM_UNTOUCHED_OFFSET HMX_FT_VTCM_UNTOUCHED_OFFSET
#define HMX_RS_VTCM_UNTOUCHED_BYTES HMX_FT_VTCM_UNTOUCHED_BYTES
#define HMX_RS_VTCM_GUARD_HI_OFFSET HMX_FT_VTCM_GUARD_HI_OFFSET
#define HMX_RS_L2_STAGE_ALO_OFFSET HMX_FT_L2_STAGE_ALO_OFFSET
#define HMX_RS_L2_STAGE_WLO_OFFSET HMX_FT_L2_STAGE_WLO_OFFSET
#define HMX_RS_L2_STAGE_WHI_OFFSET HMX_FT_L2_STAGE_WHI_OFFSET
#define HMX_RS_L2_GUARD_LO_OFFSET HMX_FT_L2_GUARD_LO_OFFSET
#define HMX_RS_L2_GUARD_HI_OFFSET HMX_FT_L2_GUARD_HI_OFFSET
#define HMX_RS_L2_ARENA_BYTES HMX_FT_L2_ARENA_BYTES
#define HMX_RS_RS_CVT1 HMX_FT_RS_CVT1
#define HMX_RS_RS_CVT2 HMX_FT_RS_CVT2
#define HMX_RS_ACT_RT HMX_FT_ACT_RT
#define HMX_RS_WGT_RT HMX_FT_WGT_RT
#define HMX_RS_WR_RT HMX_FT_WR_RT
#define HMX_RS_GUARD_SENTINEL HMX_FT_GUARD_SENTINEL
#define HMX_RS_OUTPUT_SENTINEL HMX_FT_OUTPUT_SENTINEL

#define HMX_RS_OPERAND_LOG_AHI_WHI 0x46543001u
#define HMX_RS_OPERAND_LOG_AHI_WLO 0x46543002u
#define HMX_RS_OPERAND_LOG_ALO_WHI 0x46543003u

#define HMX_RS_FAIL_NONE 0
#define HMX_RS_FAIL_GUARD 1
#define HMX_RS_FAIL_UNTOUCHED 2
#define HMX_RS_FAIL_ADDRESS 3
#define HMX_RS_FAIL_HVX_LOCK 4
#define HMX_RS_FAIL_RESTORE 5
#define HMX_RS_FAIL_COUNTS 6
#define HMX_RS_FAIL_STREAM 7

/* Per-sub expected count bytes: mxclracc, MMA, convert, store. */
static const unsigned int HMX_RS_EXPECT_COUNTS_TOTAL[4] = {
    0x04040402u, 0x10102008u, 0x04040402u, 0x04040402u};
static const unsigned int HMX_RS_EXPECT_COUNTS_PLAIN[4] = {
    0x02020101u, 0x08080804u, 0x02020101u, 0x02020101u};
static const unsigned int HMX_RS_EXPECT_COUNTS_B3[4] = {
    0x02020301u, 0x08081804u, 0x02020301u, 0x02020301u};
static const int HMX_RS_EXPECT_RECON_LOOPS[4] = {2, 8, 2, 2};
static const int HMX_RS_EXPECT_RECON_VECTORS[4] = {32, 128, 32, 32};
static const int HMX_RS_EXPECT_MID_TILES[4] = {3, 24, 3, 3};
static const int HMX_RS_EXPECT_MID_VECTORS[4] = {48, 384, 48, 48};
static const int HMX_RS_EXPECT_PRO_TILES[4] = {5, 40, 5, 5};
static const int HMX_RS_EXPECT_PRO_VECTORS[4] = {80, 640, 80, 80};
static const int HMX_RS_EXPECT_SYNC[4] = {14, 78, 11, 11};
static const int HMX_RS_EXPECT_TOTAL_SYNC = 114;
static const unsigned int HMX_RS_EXPECT_FNV[4][4] = {
    /* ahi, alo, whi, wlo */
    {0xC6231266u, 0x3B2D22D2u, 0x8B88609Fu, 0xA66AF695u},
    {0xCF29341Fu, 0x1C4FE1DCu, 0x88FA0297u, 0x77747430u},
    {0x450F54B6u, 0x211ED97Eu, 0xF525E8CBu, 0x9F4DEE05u},
    {0xF525E8CBu, 0x9F4DEE05u, 0x4D34A24Au, 0xB8BD5A22u}};
static const int HMX_RS_EXPECT_BIAS_LOADS = 4;
static const unsigned int HMX_RS_EXPECT_RS_PAIR = 0x10000001u;
static const unsigned int HMX_RS_EXPECT_BIAS_SETS = 0x00000100u;

/* Numeric gate: per-sub MAE(plain)/MAE(B3) must be at least this value.
 * CPU exact-baseline predictions (not gates): S0 1.845322281, S1
 * 1.861274622, S2 1.817747597, S3 1.867582060. */
static const double HMX_RS_RATIO_THRESHOLD = 1.80;
static const double HMX_RS_CPU_RATIO[4] = {
    1.84532228115041, 1.8612746218925256, 1.8177475969437804,
    1.8675820600374367};

#define HMX_RS_SUB_FIELDS 16
#define HMX_RS_SUB_COUNTS_TOTAL 0
#define HMX_RS_SUB_COUNTS_PLAIN 1
#define HMX_RS_SUB_COUNTS_B3 2
#define HMX_RS_SUB_RECON_LOOPS 3
#define HMX_RS_SUB_RECON_VECTORS 4
#define HMX_RS_SUB_MID_TILES 5
#define HMX_RS_SUB_MID_VECTORS 6
#define HMX_RS_SUB_PRO_TILES 7
#define HMX_RS_SUB_PRO_VECTORS 8
#define HMX_RS_SUB_SYNC 9
#define HMX_RS_SUB_FNV_AHI 10
#define HMX_RS_SUB_FNV_ALO 11
#define HMX_RS_SUB_FNV_WHI 12
#define HMX_RS_SUB_FNV_WLO 13
#define HMX_RS_SUB_FNV_PLAIN_ACT 14
#define HMX_RS_SUB_FNV_PLAIN_WGT 15
#define HMX_RS_SUB_META(sub, field) \
  (HMX_RS_META_SUB_BASE + (sub) * HMX_RS_SUB_FIELDS + (field))

enum hmx_rs_meta_index {
  HMX_RS_META_BUILD_ID = 9,
  HMX_RS_META_SELECTOR = 10,
  HMX_RS_META_SCHEMA = 11,
  HMX_RS_META_BUILD_ID2 = 12,
  HMX_RS_META_SENTINEL_HITS = 13,
  HMX_RS_META_FAILURE = 14,
  HMX_RS_META_FIRST_BAD = 15,
  HMX_RS_META_ADDRESS_GATE = 16,
  HMX_RS_META_CLEANUP = 17,
  HMX_RS_META_VTCM_GUARD = 18,
  HMX_RS_META_L2_GUARD = 19,
  HMX_RS_META_UNTOUCHED = 20,
  HMX_RS_META_GUARD_ECHO_VTCM = 21,
  HMX_RS_META_GUARD_ECHO_L2 = 22,
  HMX_RS_META_LOG0 = 23,
  HMX_RS_META_LOG1 = 24,
  HMX_RS_META_LOG2 = 25,
  HMX_RS_META_LOG_LEN = 26,
  HMX_RS_META_BIAS_LOADS = 27,
  HMX_RS_META_RS_PAIR = 28,
  HMX_RS_META_BIAS_SETS = 29,
  HMX_RS_META_BIAS0_ADDR = 30,
  HMX_RS_META_BIAS1_ADDR = 31,
  HMX_RS_META_RESTORE_PRE = 32,
  HMX_RS_META_RESTORE_POST = 33,
  HMX_RS_META_RESTORE_WGT = 34,
  HMX_RS_META_RESTORE_MATCH = 35,
  HMX_RS_META_TOTAL_SYNC = 36,
  HMX_RS_META_SUB_BASE = 48
};

typedef struct hmx_rs_contract {
  int meta_len_ok;
  int generic_ok;
  int schema_ok;
  int build_id_ok;
  int selector_ok;
  int bias_ok;
  int rs_ok;
  int bias_sets_ok;
  int bias_addr_ok;
  int guard_ok;
  int untouched_ok;
  int sentinel_ok;
  int address_gate_ok;
  int failure_ok;
  int first_bad_ok;
  int cleanup_ok;
  int log_ok;
  int restore_ok;
  int sub_ok[4];
  int sync_total_ok;
  int sync_sub_ok[4];
  int all_ok;
  int q_echo;
  int first_bad_sub;
  const char *first_bad;
} hmx_rs_contract_t;

static inline hmx_rs_contract_t hmx_rs_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_rs_contract_t c;
  unsigned int sel;
  int j, s;
  /* q sub counters are checked from sub records below. */
  memset(&c, 0, sizeof(c));
  c.q_echo = -1;
  c.first_bad = "meta_len";
  c.first_bad_sub = -1;
  c.meta_len_ok = (meta != 0) && (meta_len == HMX_RS_METADATA_LEN);
  if (!c.meta_len_ok) return c;
  c.generic_ok = meta[HMX_C2_META_GENERIC_MAGIC] == (int)HMX_C2_MAGIC &&
                 meta[HMX_C2_META_GENERIC_ARCH] == HMX_C2_ARCH &&
                 meta[HMX_C2_META_GENERIC_VTCM] == HMX_C2_VTCM_BYTES &&
                 meta[HMX_C2_META_GENERIC_POWER] == 0 &&
                 meta[HMX_C2_META_GENERIC_LOCK_A] == 0 &&
                 meta[HMX_C2_META_GENERIC_LOCK_B] == 0 &&
                 meta[HMX_C2_META_GENERIC_HMX] == 1 &&
                 meta[HMX_C2_META_GENERIC_TRIALS] == HMX_RS_TRIALS;
  if (!c.generic_ok) { c.first_bad = "generic"; return c; }
  c.schema_ok = hmx_c2_u32(meta[HMX_RS_META_SCHEMA]) == HMX_RS_SCHEMA;
  if (!c.schema_ok) { c.first_bad = "schema"; return c; }
  c.build_id_ok = (expected_build_id == 0) ||
      (hmx_c2_u32(meta[HMX_RS_META_BUILD_ID]) == hmx_c2_u32(expected_build_id) &&
       hmx_c2_u32(meta[HMX_RS_META_BUILD_ID2]) == hmx_c2_u32(expected_build_id));
  if (!c.build_id_ok) { c.first_bad = "build_id"; return c; }
  sel = hmx_c2_u32(meta[HMX_RS_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFF);
  c.selector_ok = (int)(sel & 0xFF) == HMX_RS_MODE &&
                  c.q_echo == requested_q && (sel >> 16) == 0;
  if (!c.selector_ok) { c.first_bad = "selector"; return c; }
  c.bias_ok = meta[HMX_RS_META_BIAS_LOADS] == HMX_RS_EXPECT_BIAS_LOADS;
  if (!c.bias_ok) { c.first_bad = "bias_loads"; return c; }
  c.rs_ok = hmx_c2_u32(meta[HMX_RS_META_RS_PAIR]) == HMX_RS_EXPECT_RS_PAIR;
  if (!c.rs_ok) { c.first_bad = "rs"; return c; }
  c.bias_sets_ok = hmx_c2_u32(meta[HMX_RS_META_BIAS_SETS]) == HMX_RS_EXPECT_BIAS_SETS;
  if (!c.bias_sets_ok) { c.first_bad = "bias_sets"; return c; }
  c.bias_addr_ok = hmx_c2_u32(meta[HMX_RS_META_BIAS0_ADDR]) == HMX_RS_BIAS0_OFFSET &&
                   hmx_c2_u32(meta[HMX_RS_META_BIAS1_ADDR]) == HMX_RS_BIAS1_OFFSET;
  if (!c.bias_addr_ok) { c.first_bad = "bias_addr"; return c; }
  c.guard_ok = hmx_c2_u32(meta[HMX_RS_META_VTCM_GUARD]) == 3u &&
               hmx_c2_u32(meta[HMX_RS_META_L2_GUARD]) == 3u;
  if (!c.guard_ok) { c.first_bad = "guard"; return c; }
  c.untouched_ok = meta[HMX_RS_META_UNTOUCHED] == 1;
  if (!c.untouched_ok) { c.first_bad = "untouched"; return c; }
  c.sentinel_ok = meta[HMX_RS_META_SENTINEL_HITS] == 0;
  if (!c.sentinel_ok) { c.first_bad = "sentinel"; return c; }
  c.address_gate_ok = hmx_c2_u32(meta[HMX_RS_META_ADDRESS_GATE]) == 0x1Fu;
  if (!c.address_gate_ok) { c.first_bad = "address_gate"; return c; }
  c.failure_ok = meta[HMX_RS_META_FAILURE] == HMX_RS_FAIL_NONE;
  if (!c.failure_ok) { c.first_bad = "failure_code"; return c; }
  c.first_bad_ok = meta[HMX_RS_META_FIRST_BAD] == 0;
  if (!c.first_bad_ok) { c.first_bad = "first_bad"; return c; }
  c.cleanup_ok = meta[HMX_RS_META_CLEANUP] == 0;
  if (!c.cleanup_ok) { c.first_bad = "cleanup"; return c; }
  c.log_ok = hmx_c2_u32(meta[HMX_RS_META_LOG0]) == HMX_RS_OPERAND_LOG_AHI_WHI &&
             hmx_c2_u32(meta[HMX_RS_META_LOG1]) == HMX_RS_OPERAND_LOG_AHI_WLO &&
             hmx_c2_u32(meta[HMX_RS_META_LOG2]) == HMX_RS_OPERAND_LOG_ALO_WHI &&
             meta[HMX_RS_META_LOG_LEN] == 3;
  if (!c.log_ok) { c.first_bad = "operand_log"; return c; }
  c.restore_ok = hmx_c2_u32(meta[HMX_RS_META_RESTORE_PRE]) != 0 &&
                 hmx_c2_u32(meta[HMX_RS_META_RESTORE_PRE]) ==
                     hmx_c2_u32(meta[HMX_RS_META_RESTORE_POST]) &&
                 hmx_c2_u32(meta[HMX_RS_META_RESTORE_PRE]) ==
                     hmx_c2_u32(meta[HMX_RS_META_RESTORE_WGT]) &&
                 meta[HMX_RS_META_RESTORE_MATCH] == 1;
  if (!c.restore_ok) { c.first_bad = "restore_checksum"; return c; }
  c.sync_total_ok = meta[HMX_RS_META_TOTAL_SYNC] == HMX_RS_EXPECT_TOTAL_SYNC;
  if (!c.sync_total_ok) { c.first_bad = "sync_count"; return c; }

  for (s = 0; s < 4; ++s) {
    c.sub_ok[s] = 1;
#define RS_SUBCHECK(field, expected) \
    do { \
      if (meta[HMX_RS_SUB_META(s, field)] != (int)(expected)) { \
        c.sub_ok[s] = 0; \
        if (c.first_bad_sub < 0) c.first_bad_sub = s; \
      } \
    } while (0)
    RS_SUBCHECK(HMX_RS_SUB_COUNTS_TOTAL, HMX_RS_EXPECT_COUNTS_TOTAL[s]);
    if (!c.sub_ok[s]) { c.first_bad = "counts_total"; return c; }
    RS_SUBCHECK(HMX_RS_SUB_COUNTS_PLAIN, HMX_RS_EXPECT_COUNTS_PLAIN[s]);
    if (!c.sub_ok[s]) { c.first_bad = "counts_plain"; return c; }
    RS_SUBCHECK(HMX_RS_SUB_COUNTS_B3, HMX_RS_EXPECT_COUNTS_B3[s]);
    if (!c.sub_ok[s]) { c.first_bad = "counts_b3"; return c; }
    RS_SUBCHECK(HMX_RS_SUB_RECON_LOOPS, HMX_RS_EXPECT_RECON_LOOPS[s]);
    RS_SUBCHECK(HMX_RS_SUB_RECON_VECTORS, HMX_RS_EXPECT_RECON_VECTORS[s]);
    if (!c.sub_ok[s]) { c.first_bad = "counts_recon"; return c; }
    RS_SUBCHECK(HMX_RS_SUB_MID_TILES, HMX_RS_EXPECT_MID_TILES[s]);
    RS_SUBCHECK(HMX_RS_SUB_MID_VECTORS, HMX_RS_EXPECT_MID_VECTORS[s]);
    RS_SUBCHECK(HMX_RS_SUB_PRO_TILES, HMX_RS_EXPECT_PRO_TILES[s]);
    RS_SUBCHECK(HMX_RS_SUB_PRO_VECTORS, HMX_RS_EXPECT_PRO_VECTORS[s]);
    if (!c.sub_ok[s]) { c.first_bad = "stream_counts"; return c; }
    for (j = 0; j < 4; ++j)
      RS_SUBCHECK(HMX_RS_SUB_FNV_AHI + j, HMX_RS_EXPECT_FNV[s][j]);
    RS_SUBCHECK(HMX_RS_SUB_FNV_PLAIN_ACT, HMX_RS_EXPECT_FNV[s][0]);
    RS_SUBCHECK(HMX_RS_SUB_FNV_PLAIN_WGT, HMX_RS_EXPECT_FNV[s][2]);
    if (!c.sub_ok[s]) { c.first_bad = "operand_fnv"; return c; }
    c.sync_sub_ok[s] = meta[HMX_RS_SUB_META(s, HMX_RS_SUB_SYNC)] ==
                       HMX_RS_EXPECT_SYNC[s];
    if (!c.sync_sub_ok[s]) {
      c.first_bad_sub = s;
      c.first_bad = "sync_count";
      return c;
    }
#undef RS_SUBCHECK
  }
  c.all_ok = 1;
  c.first_bad = "ok";
  return c;
}

static inline int hmx_rs_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_RS_TOTAL_SLOTS) return 0;
  for (i = 0; i < HMX_RS_TOTAL_SLOTS; ++i)
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  return 1;
}

/* Shared per-tile observed counters (portable, used by the DSP handlers
   and the PC tests). */
typedef struct {
  int mx, mma, cvt, store, mma_plain, mma_b3;
  int recon_loops, recon_vectors;
  int sync;
  int prologue_tiles, prologue_vectors;
  int midkernel_tiles, midkernel_vectors;
  int restore_bad;
  uint32_t restore_pre, restore_post, restore_wgt;
} hmx_rs_cnt_t;

#endif /* HEXATRAIN_HMX_RS_CONTRACT_H */
