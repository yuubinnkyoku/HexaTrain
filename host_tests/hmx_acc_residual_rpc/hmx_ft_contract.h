// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Full-tile B3+R2 device trial (Mode 49, q=6), revision 2.
// Registration: docs/hmx-v81-fulltile-device-prereg-rev2.md
//
// Shared host/DSP contract for the two sequential full-tile subcases P then B.
// The data and accumulation order are the frozen CPU-preregistered B3+R2
// design; the N1 rev3 informed boundary policy adds per-cell allowed sets.

#ifndef HEXATRAIN_HMX_FT_CONTRACT_H
#define HEXATRAIN_HMX_FT_CONTRACT_H

#include "hmx_c2_contract.h"

#define HMX_FT_MODE 49
#define HMX_FT_Q 6
#define HMX_FT_Q_FIRST 6
#define HMX_FT_Q_LAST 6
#define HMX_FT_SCHEMA 0x0C2A500Au
#define HMX_FT_TRIALS 1

#define HMX_FT_SUBCASES 2
#define HMX_FT_CELLS 1024
#define HMX_FT_SLOTS_PER_SUBCASE 3072
#define HMX_FT_RESULT_SLOTS (HMX_FT_SUBCASES * HMX_FT_SLOTS_PER_SUBCASE)
#define HMX_FT_METADATA_LEN 56

/* Result layout.  Subcase 0=P, 1=B; within each subcase:
 *   [0..1023] out_pos, [1024..2047] out_neg, [2048..3071] out_recon,
 * all in decoded cell order s*32+o and zero-extended u16 values. */
#define HMX_FT_RES_POS 0
#define HMX_FT_RES_NEG 1024
#define HMX_FT_RES_RECON 2048

/* VTCM uses the CPU-preregistered streaming map verbatim (10,752 B used).
 * The 1,536 B margin is used for two VTCM guards and a zeroed untouched gap. */
#define HMX_FT_VTCM_BYTES 12288
#define HMX_FT_ACT_OFFSET HMX_B3_R2_ACT_OFFSET
#define HMX_FT_WGT_OFFSET HMX_B3_R2_WGT_OFFSET
#define HMX_FT_POS_OFFSET HMX_B3_R2_POS_OFFSET
#define HMX_FT_NEG_OFFSET HMX_B3_R2_NEG_OFFSET
#define HMX_FT_RECON_OFFSET HMX_B3_R2_RECON_OFFSET
#define HMX_FT_BIAS0_OFFSET HMX_B3_R2_BIAS0_OFFSET
#define HMX_FT_BIAS1_OFFSET HMX_B3_R2_BIAS1_OFFSET
#define HMX_FT_VTCM_USED HMX_B3_R2_VTCM_USED
#define HMX_FT_GUARD_BYTES 128
#define HMX_FT_VTCM_GUARD_LO_OFFSET 10752
#define HMX_FT_VTCM_UNTOUCHED_OFFSET 10880
#define HMX_FT_VTCM_UNTOUCHED_BYTES 1280
#define HMX_FT_VTCM_GUARD_HI_OFFSET 12160

/* DSP L2/TCM staging: the preregistered 3 x 2 KiB stage at offsets 0/2048/4096
 * followed by two 128 B guards (the whole 6,400 B static is 128 B aligned). */
#define HMX_FT_L2_STAGE_ALO_OFFSET 0
#define HMX_FT_L2_STAGE_WLO_OFFSET 2048
#define HMX_FT_L2_STAGE_WHI_OFFSET 4096
#define HMX_FT_L2_STAGE_TOTAL 6144
#define HMX_FT_L2_GUARD_LO_OFFSET 6144
#define HMX_FT_L2_GUARD_HI_OFFSET 6272
#define HMX_FT_L2_ARENA_BYTES 6400

#define HMX_FT_ACT_RT HMX_MODE47_ACT_RT
#define HMX_FT_WGT_RT HMX_MODE47_WGT_RT
#define HMX_FT_WR_RT HMX_MODE47_WR_RT
#define HMX_FT_RS_CVT1 HMX_B3_R2_RS_CVT1
#define HMX_FT_RS_CVT2 HMX_B3_R2_RS_CVT2

#define HMX_FT_GUARD_SENTINEL 0x5A5Au
#define HMX_FT_OUTPUT_SENTINEL 0xA5A5u

#define HMX_FT_FNV_P_ACT 0xC6231266u
#define HMX_FT_FNV_P_WGT 0x8B88609Fu
#define HMX_FT_FNV_AHI 0xC6231266u
#define HMX_FT_FNV_ALO 0x3B2D22D2u
#define HMX_FT_FNV_WHI 0x8B88609Fu
#define HMX_FT_FNV_WLO 0xA66AF695u

#define HMX_FT_COUNTS_TOTAL_EXPECT 0x04040402u
#define HMX_FT_COUNTS_P_EXPECT 0x02020101u
#define HMX_FT_COUNTS_B_EXPECT 0x02020301u
#define HMX_FT_RS_PAIR_EXPECT 0x10000001u
#define HMX_FT_BIAS_SETS_EXPECT 0x00000100u
#define HMX_FT_MIDKERNEL_TILES_EXPECT 3
#define HMX_FT_MIDKERNEL_VECTORS_EXPECT 48
#define HMX_FT_PROLOGUE_TILES_EXPECT 5
#define HMX_FT_PROLOGUE_VECTORS_EXPECT 80
#define HMX_FT_EXPECTED_SYNC_COUNT 14

#define HMX_FT_OPERAND_LOG_AHI_WHI 0x46543001u
#define HMX_FT_OPERAND_LOG_AHI_WLO 0x46543002u
#define HMX_FT_OPERAND_LOG_ALO_WHI 0x46543003u

#define HMX_FT_FAIL_NONE 0
#define HMX_FT_FAIL_GUARD 1
#define HMX_FT_FAIL_UNTOUCHED 2
#define HMX_FT_FAIL_ADDRESS 3
#define HMX_FT_FAIL_HVX_LOCK 4
#define HMX_FT_FAIL_RESTORE 5
#define HMX_FT_FAIL_COUNTS 6
#define HMX_FT_FAIL_STREAM 7

enum hmx_ft_meta_index {
  HMX_FT_META_BUILD_ID = 9,
  HMX_FT_META_SELECTOR = 10,
  HMX_FT_META_SCHEMA = 11,
  HMX_FT_META_BUILD_ID2 = 12,
  HMX_FT_META_COUNTS_TOTAL = 13,
  HMX_FT_META_COUNTS_P = 14,
  HMX_FT_META_COUNTS_B = 15,
  HMX_FT_META_RECON_LOOPS = 16,
  HMX_FT_META_RECON_VECTORS = 17,
  HMX_FT_META_BIAS_LOADS = 18,
  HMX_FT_META_RS_PAIR = 19,
  HMX_FT_META_BIAS_SETS = 20,
  HMX_FT_META_BIAS0_ADDR = 21,
  HMX_FT_META_BIAS1_ADDR = 22,
  HMX_FT_META_VTCM_GUARD = 23,
  HMX_FT_META_L2_GUARD = 24,
  HMX_FT_META_UNTOUCHED = 25,
  HMX_FT_META_FAILURE = 26,
  HMX_FT_META_FIRST_BAD = 27,
  HMX_FT_META_ADDRESS_GATE = 28,
  HMX_FT_META_CLEANUP = 29,
  HMX_FT_META_GUARD_ECHO_VTCM = 30,
  HMX_FT_META_GUARD_ECHO_L2 = 31,
  HMX_FT_META_LOG0 = 32,
  HMX_FT_META_LOG1 = 33,
  HMX_FT_META_LOG2 = 34,
  HMX_FT_META_LOG_LEN = 35,
  HMX_FT_META_RESTORE_FNV_PRE = 36,
  HMX_FT_META_RESTORE_FNV_POST = 37,
  HMX_FT_META_RESTORE_WGT_FNV = 38,
  HMX_FT_META_RESTORE_MATCH = 39,
  HMX_FT_META_MIDKERNEL_TILES = 40,
  HMX_FT_META_MIDKERNEL_VECTORS = 41,
  HMX_FT_META_PROLOGUE_TILES = 42,
  HMX_FT_META_PROLOGUE_VECTORS = 43,
  HMX_FT_META_FNV_P_ACT = 44,
  HMX_FT_META_FNV_P_WGT = 45,
  HMX_FT_META_FNV_AHI = 46,
  HMX_FT_META_FNV_ALO = 47,
  HMX_FT_META_FNV_WHI = 48,
  HMX_FT_META_FNV_WLO = 49,
  HMX_FT_META_SYNC_COUNT = 50,
  HMX_FT_META_SENTINEL_HITS = 51
};

typedef struct hmx_ft_contract {
  int meta_len_ok;
  int generic_ok;
  int schema_ok;
  int build_id_ok;
  int selector_ok;
  int counts_total_ok;
  int counts_p_ok;
  int counts_b_ok;
  int recon_loops_ok;
  int recon_vectors_ok;
  int bias_loads_ok;
  int rs_ok;
  int bias_sets_ok;
  int bias_addr_ok;
  int vtcm_guard_ok;
  int l2_guard_ok;
  int untouched_ok;
  int sentinel_ok;
  int address_gate_ok;
  int failure_ok;
  int first_bad_ok;
  int cleanup_ok;
  int log_ok;
  int restore_ok;
  int stream_counts_ok;
  int fnv_ok;
  int sync_count_ok;
  int all_ok;
  int q_echo;
  const char *first_bad;
} hmx_ft_contract_t;

static inline hmx_ft_contract_t hmx_ft_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_ft_contract_t c;
  unsigned int sel, ct, cp, cb, rs, bs;
  c.meta_len_ok = 0; c.generic_ok = 0; c.schema_ok = 0; c.build_id_ok = 0;
  c.selector_ok = 0; c.counts_total_ok = 0; c.counts_p_ok = 0;
  c.counts_b_ok = 0; c.recon_loops_ok = 0; c.recon_vectors_ok = 0;
  c.bias_loads_ok = 0; c.rs_ok = 0; c.bias_sets_ok = 0;
  c.bias_addr_ok = 0; c.vtcm_guard_ok = 0; c.l2_guard_ok = 0;
  c.untouched_ok = 0; c.sentinel_ok = 0;
  c.address_gate_ok = 0; c.failure_ok = 0;
  c.first_bad_ok = 0; c.cleanup_ok = 0; c.log_ok = 0; c.restore_ok = 0;
  c.stream_counts_ok = 0; c.fnv_ok = 0; c.sync_count_ok = 0; c.all_ok = 0;
  c.q_echo = -1; c.first_bad = "meta_len";

  c.meta_len_ok = (meta != 0) && (meta_len == HMX_FT_METADATA_LEN);
  if (!c.meta_len_ok) return c;

  c.generic_ok = hmx_c2_u32(meta[HMX_C2_META_GENERIC_MAGIC]) == HMX_C2_MAGIC &&
      meta[HMX_C2_META_GENERIC_ARCH] == HMX_C2_ARCH &&
      meta[HMX_C2_META_GENERIC_VTCM] == HMX_C2_VTCM_BYTES &&
      meta[HMX_C2_META_GENERIC_POWER] == 0 &&
      meta[HMX_C2_META_GENERIC_LOCK_A] == 0 &&
      meta[HMX_C2_META_GENERIC_LOCK_B] == 0 &&
      meta[HMX_C2_META_GENERIC_HMX] == 1 &&
      meta[HMX_C2_META_GENERIC_TRIALS] == HMX_FT_TRIALS;
  if (!c.generic_ok) { c.first_bad = "generic"; return c; }

  c.schema_ok = hmx_c2_u32(meta[HMX_FT_META_SCHEMA]) == HMX_FT_SCHEMA;
  if (!c.schema_ok) { c.first_bad = "schema"; return c; }

  c.build_id_ok = (expected_build_id == 0) ||
      (hmx_c2_u32(meta[HMX_FT_META_BUILD_ID]) ==
           hmx_c2_u32(expected_build_id) &&
       hmx_c2_u32(meta[HMX_FT_META_BUILD_ID2]) ==
           hmx_c2_u32(expected_build_id));
  if (!c.build_id_ok) { c.first_bad = "build_id"; return c; }

  sel = hmx_c2_u32(meta[HMX_FT_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFF);
  c.selector_ok = (int)(sel & 0xFF) == HMX_FT_MODE &&
                  c.q_echo == requested_q && (sel >> 16) == 0;
  if (!c.selector_ok) { c.first_bad = "selector"; return c; }

  ct = hmx_c2_u32(meta[HMX_FT_META_COUNTS_TOTAL]);
  cp = hmx_c2_u32(meta[HMX_FT_META_COUNTS_P]);
  cb = hmx_c2_u32(meta[HMX_FT_META_COUNTS_B]);
  c.counts_total_ok = ct == HMX_FT_COUNTS_TOTAL_EXPECT;
  c.counts_p_ok = cp == HMX_FT_COUNTS_P_EXPECT;
  c.counts_b_ok = cb == HMX_FT_COUNTS_B_EXPECT;
  if (!c.counts_total_ok) { c.first_bad = "counts_total"; return c; }
  if (!c.counts_p_ok) { c.first_bad = "counts_p"; return c; }
  if (!c.counts_b_ok) { c.first_bad = "counts_b"; return c; }

  c.recon_loops_ok = meta[HMX_FT_META_RECON_LOOPS] == 2;
  c.recon_vectors_ok = meta[HMX_FT_META_RECON_VECTORS] == 32;
  c.bias_loads_ok = meta[HMX_FT_META_BIAS_LOADS] == 2;
  if (!c.recon_loops_ok) { c.first_bad = "recon_loops"; return c; }
  if (!c.recon_vectors_ok) { c.first_bad = "recon_vectors"; return c; }
  if (!c.bias_loads_ok) { c.first_bad = "bias_loads"; return c; }

  rs = hmx_c2_u32(meta[HMX_FT_META_RS_PAIR]);
  c.rs_ok = (rs & 0xFFFFu) == HMX_FT_RS_CVT1 &&
            ((rs >> 16) & 0xFFFFu) == HMX_FT_RS_CVT2;
  if (!c.rs_ok) { c.first_bad = "rs"; return c; }

  bs = hmx_c2_u32(meta[HMX_FT_META_BIAS_SETS]);
  c.bias_sets_ok = bs == HMX_FT_BIAS_SETS_EXPECT;
  if (!c.bias_sets_ok) { c.first_bad = "bias_sets"; return c; }
  c.bias_addr_ok = hmx_c2_u32(meta[HMX_FT_META_BIAS0_ADDR]) ==
                       HMX_FT_BIAS0_OFFSET &&
                   hmx_c2_u32(meta[HMX_FT_META_BIAS1_ADDR]) ==
                       HMX_FT_BIAS1_OFFSET;
  if (!c.bias_addr_ok) { c.first_bad = "bias_addr"; return c; }

  c.vtcm_guard_ok = hmx_c2_u32(meta[HMX_FT_META_VTCM_GUARD]) == 3u;
  if (!c.vtcm_guard_ok) { c.first_bad = "vtcm_guard"; return c; }
  c.l2_guard_ok = hmx_c2_u32(meta[HMX_FT_META_L2_GUARD]) == 3u;
  if (!c.l2_guard_ok) { c.first_bad = "l2_guard"; return c; }
  c.untouched_ok = meta[HMX_FT_META_UNTOUCHED] == 1;
  if (!c.untouched_ok) { c.first_bad = "untouched"; return c; }
  c.sentinel_ok = meta[HMX_FT_META_SENTINEL_HITS] == 0;
  if (!c.sentinel_ok) { c.first_bad = "sentinel"; return c; }

  c.address_gate_ok = hmx_c2_u32(meta[HMX_FT_META_ADDRESS_GATE]) == 0x1Fu;
  if (!c.address_gate_ok) { c.first_bad = "address_gate"; return c; }
  c.failure_ok = meta[HMX_FT_META_FAILURE] == HMX_FT_FAIL_NONE;
  if (!c.failure_ok) { c.first_bad = "failure_code"; return c; }
  c.first_bad_ok = meta[HMX_FT_META_FIRST_BAD] == 0;
  if (!c.first_bad_ok) { c.first_bad = "first_bad"; return c; }
  c.cleanup_ok = meta[HMX_FT_META_CLEANUP] == 0;
  if (!c.cleanup_ok) { c.first_bad = "cleanup"; return c; }

  c.log_ok = hmx_c2_u32(meta[HMX_FT_META_LOG0]) ==
                 HMX_FT_OPERAND_LOG_AHI_WHI &&
             hmx_c2_u32(meta[HMX_FT_META_LOG1]) ==
                 HMX_FT_OPERAND_LOG_AHI_WLO &&
             hmx_c2_u32(meta[HMX_FT_META_LOG2]) ==
                 HMX_FT_OPERAND_LOG_ALO_WHI &&
             meta[HMX_FT_META_LOG_LEN] == 3;
  if (!c.log_ok) { c.first_bad = "operand_log"; return c; }

  c.restore_ok = hmx_c2_u32(meta[HMX_FT_META_RESTORE_FNV_PRE]) ==
                     HMX_FT_FNV_WHI &&
                 hmx_c2_u32(meta[HMX_FT_META_RESTORE_FNV_POST]) ==
                     HMX_FT_FNV_WHI &&
                 hmx_c2_u32(meta[HMX_FT_META_RESTORE_WGT_FNV]) ==
                     HMX_FT_FNV_WHI &&
                 meta[HMX_FT_META_RESTORE_MATCH] == 1;
  if (!c.restore_ok) { c.first_bad = "restore_checksum"; return c; }

  c.stream_counts_ok = meta[HMX_FT_META_MIDKERNEL_TILES] == 3 &&
                       meta[HMX_FT_META_MIDKERNEL_VECTORS] == 48 &&
                       meta[HMX_FT_META_PROLOGUE_TILES] == 5 &&
                       meta[HMX_FT_META_PROLOGUE_VECTORS] == 80;
  if (!c.stream_counts_ok) { c.first_bad = "stream_counts"; return c; }

  c.fnv_ok = hmx_c2_u32(meta[HMX_FT_META_FNV_P_ACT]) ==
                 HMX_FT_FNV_P_ACT &&
             hmx_c2_u32(meta[HMX_FT_META_FNV_P_WGT]) ==
                 HMX_FT_FNV_P_WGT &&
             hmx_c2_u32(meta[HMX_FT_META_FNV_AHI]) == HMX_FT_FNV_AHI &&
             hmx_c2_u32(meta[HMX_FT_META_FNV_ALO]) == HMX_FT_FNV_ALO &&
             hmx_c2_u32(meta[HMX_FT_META_FNV_WHI]) == HMX_FT_FNV_WHI &&
             hmx_c2_u32(meta[HMX_FT_META_FNV_WLO]) == HMX_FT_FNV_WLO;
  if (!c.fnv_ok) { c.first_bad = "operand_fnv"; return c; }

  c.sync_count_ok = meta[HMX_FT_META_SYNC_COUNT] ==
                    HMX_FT_EXPECTED_SYNC_COUNT;
  if (!c.sync_count_ok) { c.first_bad = "sync_count"; return c; }

  c.all_ok = 1;
  c.first_bad = "ok";
  return c;
}

static inline int hmx_ft_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_FT_RESULT_SLOTS) return 0;
  for (i = 0; i < HMX_FT_RESULT_SLOTS; ++i) {
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  }
  return 1;
}

#endif /* HEXATRAIN_HMX_FT_CONTRACT_H */
