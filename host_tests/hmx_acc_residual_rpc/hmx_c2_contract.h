// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// C2 minimal device experiment — revision 4 machine-readable contract.
//
// docs/hmx-v81-cand-c-c2-device-prereg.md (revision 4) and its evidence
// contract. Mode 47; q is fixed to 6. The shared run() wrapper owns
// metadata[0..8]; this experiment writes metadata[9..31]. Word 30 (cleanup)
// is written by run() after the handler, as in Mode 46.
//
// Dependency-free plain C: safe for the DSP skel, the host runner and the
// CPU contract self-tests.

#ifndef HEXATRAIN_HMX_C2_CONTRACT_H
#define HEXATRAIN_HMX_C2_CONTRACT_H

#include "hmx_b3_r2.h"

/* ---------------------------------------------------------------- identity */

#define HMX_C2_MODE 47
#define HMX_C2_Q 6
#define HMX_C2_SCHEMA 0x0C2A5005u

/* The shared run() gate accepts q=6..10. This experiment has one fixed
 * fixture and accepts only q=6 (the mode-45/46 convention for fixed fixtures).
 * The host mirrors this before opening the FastRPC handle. */
#define HMX_C2_Q_FIRST 6
#define HMX_C2_Q_LAST 6

/* --------------------------------------------------------------- capacity */

#define HMX_C2_RESULT_SLOTS HMX_B3_R2_C2_RESULT_SLOTS   /* 2,048 */
#define HMX_C2_RESULT_BYTES (HMX_C2_RESULT_SLOTS * 4)  /* 8,192 B */
#define HMX_C2_METADATA_LEN HMX_B3_R2_C2_METADATA_WORDS /* 32 */
#define HMX_C2_TOTAL_BYTES (HMX_C2_RESULT_BYTES + HMX_C2_METADATA_LEN * 4)

/* ------------------------------------------------------------ fixed layout */

#define HMX_C2_VTCM_BYTES HMX_B3_R2_VTCM_TOTAL
#define HMX_C2_ACT_OFFSET HMX_B3_R2_C2_ACT_OFFSET
#define HMX_C2_WGT_OFFSET HMX_B3_R2_C2_WGT_OFFSET
#define HMX_C2_GUARD_LO_OFFSET HMX_B3_R2_C2_GUARD_LO_OFFSET
#define HMX_C2_X_OFFSET HMX_B3_R2_C2_X_OFFSET
#define HMX_C2_GUARD_HI_OFFSET HMX_B3_R2_C2_GUARD_HI_OFFSET
#define HMX_C2_BIAS0_OFFSET HMX_B3_R2_C2_BIAS0_OFFSET
#define HMX_C2_BIAS1_OFFSET HMX_B3_R2_C2_BIAS1_OFFSET
#define HMX_C2_USED_BYTES HMX_B3_R2_C2_USED
#define HMX_C2_UNOWNED_BYTES (HMX_C2_VTCM_BYTES - 6912)

#define HMX_C2_TILE_BYTES HMX_B3_R2_TILE_BYTES
#define HMX_C2_VECTOR_BYTES 128
#define HMX_C2_TILE_VECTORS 16
#define HMX_C2_GUARD_BYTES HMX_B3_R2_C2_GUARD_BYTES

#define HMX_C2_L2_ARENA_BYTES HMX_B3_R2_C2_L2_ARENA_BYTES
#define HMX_C2_L2_P_GUARD_LO HMX_B3_R2_C2_L2_P_GUARD_LO
#define HMX_C2_L2_P_OFFSET HMX_B3_R2_C2_L2_P_OFFSET
#define HMX_C2_L2_P_GUARD_HI HMX_B3_R2_C2_L2_P_GUARD_HI

#define HMX_C2_SCALE64_BITS 0x5400u
#define HMX_C2_SHAPE0 0u
#define HMX_C2_SHAPE4 4u
#define HMX_C2_RS_CVT1 HMX_B3_R2_RS_CVT1
#define HMX_C2_RS_CVT2 HMX_B3_R2_RS_CVT2

#define HMX_C2_SENTINEL_X 0xA5A5u
#define HMX_C2_SENTINEL_P 0xDEADu
#define HMX_C2_SENTINEL_G 0x5A5Au

/* Revision 4 guard-fill landing echo. w29 and w31 are diagnostic only: they
 * are never contract gates. They hold the word0 value of the two VTCM guards
 * and of the two L2 guards, read after the rev3 vmem fills and before the
 * scalar re-fill. Expected for an intact vmem fill: 0x5A5A5A5A in both. */
#define HMX_C2_GUARD_ECHO_EXPECTED 0x5A5A5A5Au

/* FNV-1a 32 of the packed operand tiles (PRM layout) and of the last 128 B of
 * the packed W tile. The two operand values equal the D8-mode FNVs because
 * a_plain == ahi and w_plain == whi for this frozen fixture. */
#define HMX_C2_FNV_ACT 0xC6231266u
#define HMX_C2_FNV_WGT 0x8B88609Fu
#define HMX_C2_FNV_WTAIL 0xA141C3C9u

/* ------------------------------------------------------------- meta indices */

enum hmx_c2_meta_index {
  HMX_C2_META_BUILD_ID = 9,
  HMX_C2_META_SELECTOR = 10,      /* mode | q << 8 */
  HMX_C2_META_COUNTS_A = 11,      /* mxclracc | mma<<8 | convert<<16 | store<<24 */
  HMX_C2_META_COUNTS_B = 12,      /* copy_loops | copy_vectors<<8 | bias_writes<<16 | readbacks<<24 */
  HMX_C2_META_RS_PAIR = 13,       /* rs1 | rs2 << 16 */
  HMX_C2_META_BIAS_PAIR = 14,     /* bias_set1 | bias_set2 << 8 */
  HMX_C2_META_STORE_ADDR_PAIR = 15, /* store1 | store2 << 16, byte offsets */
  HMX_C2_META_VTCM_GUARD = 16,    /* bit0 guard_lo, bit1 guard_hi */
  HMX_C2_META_L2_GUARD = 17,      /* bit0 P guard low, bit1 P guard high */
  HMX_C2_META_UNTOUCHED = 18,     /* 1 = all 5,376 bytes are 0x00 */
  HMX_C2_META_WTAIL_PRE = 19,
  HMX_C2_META_WTAIL_POST = 20,
  HMX_C2_META_FAILURE = 21,
  HMX_C2_META_FIRST_BAD = 22,     /* word | region << 16; 0 = none */
  HMX_C2_META_SCHEMA = 23,
  HMX_C2_META_BUILD_ID2 = 24,
  HMX_C2_META_BIAS_LOADS = 25,
  HMX_C2_META_ADDRESS_GATE = 26,  /* bit0 base, bit1 offsets, bit2 extents */
  HMX_C2_META_FNV_ACT = 27,
  HMX_C2_META_FNV_WGT = 28,
  HMX_C2_META_GUARD_ECHO_VTCM = 29, /* non-gate echo: guard_lo|guard_hi word0 */
  HMX_C2_META_CLEANUP = 30,       /* run() writes this after the handler */
  HMX_C2_META_GUARD_ECHO_L2 = 31    /* non-gate echo: p_guard_lo|p_guard_hi word0 */
};

/* Shared run()-owned generic words (read by the contract gate, never written
 * by the handler). */
#define HMX_C2_META_GENERIC_MAGIC 0
#define HMX_C2_META_GENERIC_ARCH 1
#define HMX_C2_META_GENERIC_VTCM 2
#define HMX_C2_META_GENERIC_ELAPSED 3
#define HMX_C2_META_GENERIC_POWER 4
#define HMX_C2_META_GENERIC_LOCK_A 5
#define HMX_C2_META_GENERIC_LOCK_B 6
#define HMX_C2_META_GENERIC_HMX 7
#define HMX_C2_META_GENERIC_TRIALS 8

#define HMX_C2_MAGIC 0x484d5831
#define HMX_C2_ARCH 81
#define HMX_C2_TRIALS 1

#define HMX_C2_ADDRESS_GATE_PASS 0x1Fu

/* Bit layouts for the packed words. */
#define HMX_C2_COUNTS_A_MXCLRACC_SHIFT 0
#define HMX_C2_COUNTS_A_MMA_SHIFT 8
#define HMX_C2_COUNTS_A_CONVERT_SHIFT 16
#define HMX_C2_COUNTS_A_STORE_SHIFT 24
#define HMX_C2_COUNTS_B_LOOPS_SHIFT 0
#define HMX_C2_COUNTS_B_VECTORS_SHIFT 8
#define HMX_C2_COUNTS_B_BIAS_WRITES_SHIFT 16
#define HMX_C2_COUNTS_B_READBACKS_SHIFT 24
#define HMX_C2_BYTE_MASK 0xFFu

static inline unsigned int hmx_c2_pack_selector(int mode, int q) {
  return ((unsigned int)(mode & 0xFF)) | ((unsigned int)(q & 0xFF) << 8);
}

static inline unsigned int hmx_c2_pack_counts_a(int mxclracc, int mma,
                                                int convert, int store) {
  return ((unsigned int)(mxclracc & 0xFF)) |
         ((unsigned int)(mma & 0xFF) << HMX_C2_COUNTS_A_MMA_SHIFT) |
         ((unsigned int)(convert & 0xFF) << HMX_C2_COUNTS_A_CONVERT_SHIFT) |
         ((unsigned int)(store & 0xFF) << HMX_C2_COUNTS_A_STORE_SHIFT);
}

static inline unsigned int hmx_c2_pack_counts_b(int loops, int vectors,
                                                int bias_writes,
                                                int readbacks) {
  return ((unsigned int)(loops & 0xFF)) |
         ((unsigned int)(vectors & 0xFF) << HMX_C2_COUNTS_B_VECTORS_SHIFT) |
         ((unsigned int)(bias_writes & 0xFF) << HMX_C2_COUNTS_B_BIAS_WRITES_SHIFT) |
         ((unsigned int)(readbacks & 0xFF) << HMX_C2_COUNTS_B_READBACKS_SHIFT);
}

static inline unsigned int hmx_c2_pack_pair16(unsigned int lo, unsigned int hi) {
  return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16);
}

/* ------------------------------------------------------------- fail codes */

typedef enum hmx_c2_failure {
  HMX_C2_FAIL_NONE = 0,
  HMX_C2_FAIL_ARGS = 1,
  HMX_C2_FAIL_Q = 2,
  HMX_C2_FAIL_HVX_LOCK = 3,
  HMX_C2_FAIL_ADDRESS = 4,
  HMX_C2_FAIL_PACK = 5,
  HMX_C2_FAIL_BIAS = 6,
  HMX_C2_FAIL_GUARD = 7,
  HMX_C2_FAIL_FILL = 8,
  HMX_C2_FAIL_FNV = 9,
  HMX_C2_FAIL_READBACK = 10,
  HMX_C2_FAIL_INTERNAL = 11,
  HMX_C2_FAIL_COUNT = 12
} hmx_c2_failure_t;

static inline const char *hmx_c2_failure_name(int code) {
  switch (code) {
    case HMX_C2_FAIL_NONE: return "NONE";
    case HMX_C2_FAIL_ARGS: return "ARGS";
    case HMX_C2_FAIL_Q: return "Q";
    case HMX_C2_FAIL_HVX_LOCK: return "HVX_LOCK";
    case HMX_C2_FAIL_ADDRESS: return "ADDRESS";
    case HMX_C2_FAIL_PACK: return "PACK";
    case HMX_C2_FAIL_BIAS: return "BIAS";
    case HMX_C2_FAIL_GUARD: return "GUARD";
    case HMX_C2_FAIL_FILL: return "FILL";
    case HMX_C2_FAIL_FNV: return "FNV";
    case HMX_C2_FAIL_READBACK: return "READBACK";
    case HMX_C2_FAIL_INTERNAL: return "INTERNAL";
    default: return "UNKNOWN";
  }
}

/* ------------------------------------------------------------ guard digest */

static inline unsigned int hmx_c2_fnv1a32(const unsigned char *p, int n) {
  unsigned int h = 2166136261u;
  int i;
  for (i = 0; i < n; ++i) {
    h ^= (unsigned int)p[i];
    h *= 16777619u;
  }
  return h;
}

/* --------------------------------------------------------- static layout */

/* All address facts that make the revision-2 map usable on the device. The
 * allocator gets ONE 12,288 B VTCM request; the seven regions are slices of
 * that block. HAP returns a base that the existing run() gate requires to be
 * 2 KiB aligned (stronger than the 128 B every access needs). Every offset is
 * then 128 B aligned and every extent stays inside the block. */
static inline int hmx_c2_layout_static_ok(void) {
  return HMX_C2_ACT_OFFSET % 128 == 0 &&
         HMX_C2_WGT_OFFSET % 128 == 0 &&
         HMX_C2_GUARD_LO_OFFSET % 128 == 0 &&
         HMX_C2_X_OFFSET % 128 == 0 &&
         HMX_C2_GUARD_HI_OFFSET % 128 == 0 &&
         HMX_C2_BIAS0_OFFSET % 256 == 0 &&
         HMX_C2_BIAS1_OFFSET % 256 == 0 &&
         HMX_C2_GUARD_LO_OFFSET + HMX_C2_GUARD_BYTES == HMX_C2_X_OFFSET &&
         HMX_C2_X_OFFSET + HMX_C2_TILE_BYTES == HMX_C2_GUARD_HI_OFFSET &&
         HMX_C2_GUARD_HI_OFFSET + HMX_C2_GUARD_BYTES <= HMX_C2_BIAS0_OFFSET &&
         HMX_C2_BIAS0_OFFSET - (HMX_C2_GUARD_HI_OFFSET + HMX_C2_GUARD_BYTES) == 128 &&
         HMX_C2_WGT_OFFSET + HMX_C2_TILE_BYTES <= HMX_C2_GUARD_LO_OFFSET &&
         HMX_C2_GUARD_LO_OFFSET - (HMX_C2_WGT_OFFSET + HMX_C2_TILE_BYTES) == 1920 &&
         HMX_C2_BIAS0_OFFSET + 256 == HMX_C2_BIAS1_OFFSET &&
         HMX_C2_BIAS1_OFFSET + 256 == HMX_C2_USED_BYTES &&
         HMX_C2_USED_BYTES <= HMX_C2_VTCM_BYTES &&
         HMX_C2_L2_P_GUARD_LO + HMX_C2_GUARD_BYTES == HMX_C2_L2_P_OFFSET &&
         HMX_C2_L2_P_OFFSET + HMX_C2_TILE_BYTES == HMX_C2_L2_P_GUARD_HI &&
         HMX_C2_L2_P_GUARD_HI + HMX_C2_GUARD_BYTES == HMX_C2_L2_ARENA_BYTES &&
         HMX_C2_L2_P_GUARD_LO % 128 == 0 &&
         HMX_C2_L2_P_OFFSET % 128 == 0 &&
         HMX_C2_L2_P_GUARD_HI % 128 == 0;
}

static inline int hmx_c2_overlap_pairs(void) {
  const int off[7] = {
      HMX_C2_ACT_OFFSET, HMX_C2_WGT_OFFSET, HMX_C2_GUARD_LO_OFFSET,
      HMX_C2_X_OFFSET, HMX_C2_GUARD_HI_OFFSET, HMX_C2_BIAS0_OFFSET,
      HMX_C2_BIAS1_OFFSET};
  const int size[7] = {
      HMX_C2_TILE_BYTES, HMX_C2_TILE_BYTES, HMX_C2_GUARD_BYTES,
      HMX_C2_TILE_BYTES, HMX_C2_GUARD_BYTES, 256, 256};
  int i, j, n = 0;
  for (i = 0; i < 7; ++i) {
    for (j = i + 1; j < 7; ++j) {
      int lo = off[i] > off[j] ? off[i] : off[j];
      int hi_i = off[i] + size[i];
      int hi_j = off[j] + size[j];
      int hi = hi_i < hi_j ? hi_i : hi_j;
      if (hi > lo) n++;
    }
  }
  return n;
}

/* --------------------------------------------------------- contract check */

typedef struct hmx_c2_contract {
  int meta_len_ok;
  int generic_ok;
  int schema_ok;
  int build_id_ok;
  int selector_ok;
  int counts_ok;
  int rs_ok;
  int bias_ok;
  int store_addr_ok;
  int vtcm_guard_ok;
  int l2_guard_ok;
  int untouched_ok;
  int wtail_ok;
  int fnv_ok;
  int failure_ok;
  int first_bad_ok;
  int bias_loads_ok;
  int address_gate_ok;
  int readback_ok;
  int cleanup_ok;
  int reserved_ok;
  int all_ok;
  int q_echo;
  const char *first_bad;
} hmx_c2_contract_t;

static inline unsigned int hmx_c2_u32(int v) { return (unsigned int)v; }

static inline hmx_c2_contract_t hmx_c2_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_c2_contract_t c;
  unsigned int sel, ca, cb, rs, bias, st, ga;

  /* Initialise every field so a returning fail-fast caller prints no stale
   * truth. */
  c.meta_len_ok = 0; c.generic_ok = 0; c.schema_ok = 0; c.build_id_ok = 0;
  c.selector_ok = 0; c.counts_ok = 0; c.rs_ok = 0; c.bias_ok = 0;
  c.store_addr_ok = 0; c.vtcm_guard_ok = 0; c.l2_guard_ok = 0;
  c.untouched_ok = 0; c.wtail_ok = 0; c.failure_ok = 0; c.first_bad_ok = 0;
  c.fnv_ok = 0;
  c.bias_loads_ok = 0; c.address_gate_ok = 0; c.readback_ok = 0;
  c.cleanup_ok = 0; c.reserved_ok = 0; c.all_ok = 0; c.q_echo = -1;
  c.first_bad = "meta_len";

  c.meta_len_ok = (meta != 0) && (meta_len == HMX_C2_METADATA_LEN);
  if (!c.meta_len_ok) return c;

  c.generic_ok =
      hmx_c2_u32(meta[HMX_C2_META_GENERIC_MAGIC]) == HMX_C2_MAGIC &&
      meta[HMX_C2_META_GENERIC_ARCH] == HMX_C2_ARCH &&
      meta[HMX_C2_META_GENERIC_VTCM] == HMX_C2_VTCM_BYTES &&
      meta[HMX_C2_META_GENERIC_POWER] == 0 &&
      meta[HMX_C2_META_GENERIC_LOCK_A] == 0 &&
      meta[HMX_C2_META_GENERIC_LOCK_B] == 0 &&
      meta[HMX_C2_META_GENERIC_HMX] == 1 &&
      meta[HMX_C2_META_GENERIC_TRIALS] == HMX_C2_TRIALS;
  if (!c.generic_ok) { c.first_bad = "generic"; return c; }

  c.schema_ok = hmx_c2_u32(meta[HMX_C2_META_SCHEMA]) == HMX_C2_SCHEMA;
  if (!c.schema_ok) { c.first_bad = "schema"; return c; }

  c.build_id_ok = (expected_build_id == 0) ||
                  (hmx_c2_u32(meta[HMX_C2_META_BUILD_ID]) ==
                       hmx_c2_u32(expected_build_id) &&
                   hmx_c2_u32(meta[HMX_C2_META_BUILD_ID2]) ==
                       hmx_c2_u32(expected_build_id));
  if (!c.build_id_ok) { c.first_bad = "build_id"; return c; }

  sel = hmx_c2_u32(meta[HMX_C2_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFF);
  c.selector_ok = (int)(sel & 0xFF) == HMX_C2_MODE &&
                  c.q_echo == requested_q &&
                  (sel & 0xFFFF0000u) == 0;
  if (!c.selector_ok) { c.first_bad = "selector"; return c; }

  ca = hmx_c2_u32(meta[HMX_C2_META_COUNTS_A]);
  cb = hmx_c2_u32(meta[HMX_C2_META_COUNTS_B]);
  c.counts_ok = (int)(ca & 0xFF) == 1 &&
                (int)((ca >> HMX_C2_COUNTS_A_MMA_SHIFT) & 0xFF) == 1 &&
                (int)((ca >> HMX_C2_COUNTS_A_CONVERT_SHIFT) & 0xFF) == 2 &&
                (int)((ca >> HMX_C2_COUNTS_A_STORE_SHIFT) & 0xFF) == 2 &&
                (int)(cb & 0xFF) == 1 &&
                (int)((cb >> HMX_C2_COUNTS_B_VECTORS_SHIFT) & 0xFF) == 16 &&
                (int)((cb >> HMX_C2_COUNTS_B_BIAS_WRITES_SHIFT) & 0xFF) == 2 &&
                (int)((cb >> HMX_C2_COUNTS_B_READBACKS_SHIFT) & 0xFF) == 2 &&
                (ca & 0xFF000000u) == 0x02000000u;
  if (!c.counts_ok) { c.first_bad = "counts"; return c; }

  rs = hmx_c2_u32(meta[HMX_C2_META_RS_PAIR]);
  c.rs_ok = (rs & 0xFFFFu) == HMX_C2_RS_CVT1 &&
            ((rs >> 16) & 0xFFFFu) == HMX_C2_RS_CVT2;
  if (!c.rs_ok) { c.first_bad = "rs"; return c; }

  bias = hmx_c2_u32(meta[HMX_C2_META_BIAS_PAIR]);
  c.bias_ok = (bias & 0xFFu) == 0 && ((bias >> 8) & 0xFFu) == 1 &&
              (bias & 0xFFFF0000u) == 0;
  if (!c.bias_ok) { c.first_bad = "bias"; return c; }

  st = hmx_c2_u32(meta[HMX_C2_META_STORE_ADDR_PAIR]);
  c.store_addr_ok = (st & 0xFFFFu) == HMX_C2_X_OFFSET &&
                    ((st >> 16) & 0xFFFFu) == HMX_C2_X_OFFSET;
  if (!c.store_addr_ok) { c.first_bad = "store_address"; return c; }

  c.vtcm_guard_ok = hmx_c2_u32(meta[HMX_C2_META_VTCM_GUARD]) == 0x3u;
  if (!c.vtcm_guard_ok) { c.first_bad = "vtcm_guard"; return c; }
  c.l2_guard_ok = hmx_c2_u32(meta[HMX_C2_META_L2_GUARD]) == 0x3u;
  if (!c.l2_guard_ok) { c.first_bad = "l2_guard"; return c; }
  c.untouched_ok = meta[HMX_C2_META_UNTOUCHED] == 1;
  if (!c.untouched_ok) { c.first_bad = "untouched"; return c; }

  c.wtail_ok = hmx_c2_u32(meta[HMX_C2_META_WTAIL_PRE]) == HMX_C2_FNV_WTAIL &&
               hmx_c2_u32(meta[HMX_C2_META_WTAIL_POST]) ==
                   hmx_c2_u32(meta[HMX_C2_META_WTAIL_PRE]);
  if (!c.wtail_ok) { c.first_bad = "weight_tail"; return c; }
  c.fnv_ok = hmx_c2_u32(meta[HMX_C2_META_FNV_ACT]) == HMX_C2_FNV_ACT &&
             hmx_c2_u32(meta[HMX_C2_META_FNV_WGT]) == HMX_C2_FNV_WGT;
  if (!c.fnv_ok) { c.first_bad = "operand_fnv"; return c; }

  c.failure_ok = meta[HMX_C2_META_FAILURE] == HMX_C2_FAIL_NONE;
  if (!c.failure_ok) { c.first_bad = "failure_code"; return c; }
  c.first_bad_ok = meta[HMX_C2_META_FIRST_BAD] == 0;
  if (!c.first_bad_ok) { c.first_bad = "first_bad"; return c; }
  c.bias_loads_ok = meta[HMX_C2_META_BIAS_LOADS] == 2;
  if (!c.bias_loads_ok) { c.first_bad = "bias_loads"; return c; }

  ga = hmx_c2_u32(meta[HMX_C2_META_ADDRESS_GATE]);
  c.address_gate_ok = ga == HMX_C2_ADDRESS_GATE_PASS &&
                      hmx_c2_layout_static_ok() && hmx_c2_overlap_pairs() == 0;
  if (!c.address_gate_ok) { c.first_bad = "address_gate"; return c; }
  c.readback_ok = 1; /* the exact result length is checked by the host. */

  c.cleanup_ok = meta[HMX_C2_META_CLEANUP] == 0;
  if (!c.cleanup_ok) { c.first_bad = "cleanup"; return c; }

  /* Revision 4 has no reserved words: w29/w31 are named diagnostic echoes.
   * They are deliberately NOT a contract gate; only READINGS interprets them
   * (the three-way failure taxonomy of revision 4). */
  c.reserved_ok = 1;

  c.all_ok = 1;
  c.first_bad = "ok";
  return c;
}

static inline int hmx_c2_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_C2_RESULT_SLOTS) return 0;
  for (i = 0; i < HMX_C2_RESULT_SLOTS; ++i) {
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  }
  return 1;
}

#endif /* HEXATRAIN_HMX_C2_CONTRACT_H */
