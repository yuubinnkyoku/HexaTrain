// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// N1 HMX accumulator probe — revision 3 machine-readable contract.
// Registration: docs/hmx-v81-n1-acc-probe-device-prereg.md.
//
// Mode 48, q=6.  Seven battery conditions run inside one N1 invocation: one
// mxclracc + one MMA + two Convert/Store pairs per condition.  The layout
// (12 KiB VTCM) is the C2 rev4 layout reused unchanged.

#ifndef HEXATRAIN_HMX_N1_CONTRACT_H
#define HEXATRAIN_HMX_N1_CONTRACT_H

#include "hmx_c2_contract.h"

#define HMX_N1_MODE 48
#define HMX_N1_Q 6
#define HMX_N1_Q_FIRST 6
#define HMX_N1_Q_LAST 6
#define HMX_N1_SCHEMA 0x0C2A5008u
#define HMX_N1_TRIALS 1

#define HMX_N1_CONDITIONS 7
#define HMX_N1_CELLS 1024
#define HMX_N1_SLOTS_PER_COND 2048
#define HMX_N1_RESULT_SLOTS (HMX_N1_CONDITIONS * HMX_N1_SLOTS_PER_COND)
#define HMX_N1_METADATA_LEN 32

#define HMX_N1_COUNTS_A_MXCLRACC_SHIFT 0
#define HMX_N1_COUNTS_A_MMA_SHIFT 8
#define HMX_N1_COUNTS_A_CONVERT_SHIFT 16
#define HMX_N1_COUNTS_A_STORE_SHIFT 24

/* counts_b layout: condition count | readback calls << 8 | bias sets << 16. */
#define HMX_N1_COUNTS_B_CONDITIONS_SHIFT 0
#define HMX_N1_COUNTS_B_READBACKS_SHIFT 8
#define HMX_N1_COUNTS_B_BIAS_SETS_SHIFT 16

/* Aggregate FNV-1a 32 over the packed A / W tile bytes of all 7 conditions in
 * order (each 2,048 B), and the final loaded (B7) W tail-128 FNV.  Computed
 * by scripts/gen_hmx_n1_battery.py; the generator also asserts these values. */
#define HMX_N1_FNV_ACT 0xB750A99Eu
#define HMX_N1_FNV_WGT 0x4003881Fu
#define HMX_N1_FNV_WTAIL 0xA7B537C5u

#define HMX_N1_ADDRESS_GATE_PASS HMX_C2_ADDRESS_GATE_PASS

#define HMX_N1_FAIL_NONE 0
#define HMX_N1_FAIL_GUARD 1
#define HMX_N1_FAIL_UNTOUCHED 2
#define HMX_N1_FAIL_FNV 3
#define HMX_N1_FAIL_ADDRESS 4
#define HMX_N1_FAIL_HVX_LOCK 5

/* Metadata layout: words 0..8 are shared generic, 9..31 are N1's.  It mirrors
 * the C2 rev4 indices so existing gate discipline is directly reusable. */
enum hmx_n1_meta_index {
  HMX_N1_META_BUILD_ID = 9,
  HMX_N1_META_SELECTOR = 10,        /* mode | q << 8 */
  HMX_N1_META_COUNTS_A = 11,        /* mxclracc | mma<<8 | convert<<16 | store<<24 */
  HMX_N1_META_COUNTS_B = 12,        /* conditions | readbacks<<8 | bias_sets<<16 */
  HMX_N1_META_RS_PAIR = 13,         /* rs1 | rs2 << 16 */
  HMX_N1_META_BIAS_PAIR = 14,       /* bias_set1 | bias_set2 << 8 */
  HMX_N1_META_STORE_ADDR_PAIR = 15, /* store1 | store2 << 16, byte offsets */
  HMX_N1_META_VTCM_GUARD = 16,      /* bit0 guard_lo, bit1 guard_hi */
  HMX_N1_META_L2_GUARD = 17,        /* bit0 L2 guard low, bit1 L2 guard high */
  HMX_N1_META_UNTOUCHED = 18,       /* 1 = all 5,376 bytes are 0x00 */
  HMX_N1_META_WTAIL_PRE = 19,       /* last loaded condition W tail-128 FNV */
  HMX_N1_META_WTAIL_POST = 20,
  HMX_N1_META_FAILURE = 21,
  HMX_N1_META_FIRST_BAD = 22,       /* word | region << 16; 0 = none */
  HMX_N1_META_SCHEMA = 23,
  HMX_N1_META_BUILD_ID2 = 24,
  HMX_N1_META_BIAS_LOADS = 25,
  HMX_N1_META_ADDRESS_GATE = 26,
  HMX_N1_META_FNV_ACT = 27,         /* aggregate over 7 packed act tiles */
  HMX_N1_META_FNV_WGT = 28,         /* aggregate over 7 packed wgt tiles */
  HMX_N1_META_GUARD_ECHO_VTCM = 29, /* non-gate: guard_lo[0] | guard_hi[0]<<16 */
  HMX_N1_META_CLEANUP = 30,         /* written by run() after the handler */
  HMX_N1_META_GUARD_ECHO_L2 = 31    /* non-gate: p_guard_lo[0] | p_guard_hi[0]<<16 */
};

typedef struct hmx_n1_contract {
  int meta_len_ok;
  int generic_ok;
  int schema_ok;
  int build_id_ok;
  int selector_ok;
  int counts_ok;
  int counts_b_ok;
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
  int cleanup_ok;
  int all_ok;
  int q_echo;
  const char *first_bad;
} hmx_n1_contract_t;

static inline hmx_n1_contract_t hmx_n1_contract_check(
    const int *meta, int meta_len, int requested_q, int expected_build_id) {
  hmx_n1_contract_t c;
  unsigned int sel, ca, cb, rs, bias, st, ga;

  c.meta_len_ok = 0; c.generic_ok = 0; c.schema_ok = 0; c.build_id_ok = 0;
  c.selector_ok = 0; c.counts_ok = 0; c.counts_b_ok = 0; c.rs_ok = 0;
  c.bias_ok = 0; c.store_addr_ok = 0; c.vtcm_guard_ok = 0;
  c.l2_guard_ok = 0; c.untouched_ok = 0; c.wtail_ok = 0; c.fnv_ok = 0;
  c.failure_ok = 0; c.first_bad_ok = 0; c.bias_loads_ok = 0;
  c.address_gate_ok = 0; c.cleanup_ok = 0; c.all_ok = 0; c.q_echo = -1;
  c.first_bad = "meta_len";

  c.meta_len_ok = (meta != 0) && (meta_len == HMX_N1_METADATA_LEN);
  if (!c.meta_len_ok) return c;

  c.generic_ok =
      hmx_c2_u32(meta[HMX_C2_META_GENERIC_MAGIC]) == HMX_C2_MAGIC &&
      meta[HMX_C2_META_GENERIC_ARCH] == HMX_C2_ARCH &&
      meta[HMX_C2_META_GENERIC_VTCM] == HMX_C2_VTCM_BYTES &&
      meta[HMX_C2_META_GENERIC_POWER] == 0 &&
      meta[HMX_C2_META_GENERIC_LOCK_A] == 0 &&
      meta[HMX_C2_META_GENERIC_LOCK_B] == 0 &&
      meta[HMX_C2_META_GENERIC_HMX] == 1 &&
      meta[HMX_C2_META_GENERIC_TRIALS] == HMX_N1_TRIALS;
  if (!c.generic_ok) { c.first_bad = "generic"; return c; }

  c.schema_ok = hmx_c2_u32(meta[HMX_N1_META_SCHEMA]) == HMX_N1_SCHEMA;
  if (!c.schema_ok) { c.first_bad = "schema"; return c; }

  c.build_id_ok = (expected_build_id == 0) ||
                  (hmx_c2_u32(meta[HMX_N1_META_BUILD_ID]) ==
                       hmx_c2_u32(expected_build_id) &&
                   hmx_c2_u32(meta[HMX_N1_META_BUILD_ID2]) ==
                       hmx_c2_u32(expected_build_id));
  if (!c.build_id_ok) { c.first_bad = "build_id"; return c; }

  sel = hmx_c2_u32(meta[HMX_N1_META_SELECTOR]);
  c.q_echo = (int)((sel >> 8) & 0xFF);
  c.selector_ok = (int)(sel & 0xFF) == HMX_N1_MODE &&
                  c.q_echo == requested_q &&
                  (sel & 0xFFFF0000u) == 0;
  if (!c.selector_ok) { c.first_bad = "selector"; return c; }

  ca = hmx_c2_u32(meta[HMX_N1_META_COUNTS_A]);
  c.counts_ok = (int)(ca & 0xFF) == HMX_N1_CONDITIONS &&
                (int)((ca >> HMX_N1_COUNTS_A_MMA_SHIFT) & 0xFF) ==
                    HMX_N1_CONDITIONS &&
                (int)((ca >> HMX_N1_COUNTS_A_CONVERT_SHIFT) & 0xFF) == 14 &&
                (int)((ca >> HMX_N1_COUNTS_A_STORE_SHIFT) & 0xFF) == 14;
  if (!c.counts_ok) { c.first_bad = "counts"; return c; }

  cb = hmx_c2_u32(meta[HMX_N1_META_COUNTS_B]);
  c.counts_b_ok =
      (int)(cb & 0xFF) == HMX_N1_CONDITIONS &&
      (int)((cb >> HMX_N1_COUNTS_B_READBACKS_SHIFT) & 0xFF) == 14 &&
      (int)((cb >> HMX_N1_COUNTS_B_BIAS_SETS_SHIFT) & 0xFF) == 2 &&
      (cb & 0xFF000000u) == 0;
  if (!c.counts_b_ok) { c.first_bad = "counts_b"; return c; }

  rs = hmx_c2_u32(meta[HMX_N1_META_RS_PAIR]);
  c.rs_ok = (rs & 0xFFFFu) == HMX_C2_RS_CVT1 &&
            ((rs >> 16) & 0xFFFFu) == HMX_C2_RS_CVT2;
  if (!c.rs_ok) { c.first_bad = "rs"; return c; }

  bias = hmx_c2_u32(meta[HMX_N1_META_BIAS_PAIR]);
  c.bias_ok = (bias & 0xFFu) == 0 && ((bias >> 8) & 0xFFu) == 1 &&
              (bias & 0xFFFF0000u) == 0;
  if (!c.bias_ok) { c.first_bad = "bias"; return c; }

  st = hmx_c2_u32(meta[HMX_N1_META_STORE_ADDR_PAIR]);
  c.store_addr_ok = (st & 0xFFFFu) == HMX_C2_X_OFFSET &&
                    ((st >> 16) & 0xFFFFu) == HMX_C2_X_OFFSET;
  if (!c.store_addr_ok) { c.first_bad = "store_address"; return c; }

  c.vtcm_guard_ok = hmx_c2_u32(meta[HMX_N1_META_VTCM_GUARD]) == 0x3u;
  if (!c.vtcm_guard_ok) { c.first_bad = "vtcm_guard"; return c; }
  c.l2_guard_ok = hmx_c2_u32(meta[HMX_N1_META_L2_GUARD]) == 0x3u;
  if (!c.l2_guard_ok) { c.first_bad = "l2_guard"; return c; }
  c.untouched_ok = meta[HMX_N1_META_UNTOUCHED] == 1;
  if (!c.untouched_ok) { c.first_bad = "untouched"; return c; }

  c.wtail_ok = hmx_c2_u32(meta[HMX_N1_META_WTAIL_PRE]) == HMX_N1_FNV_WTAIL &&
               hmx_c2_u32(meta[HMX_N1_META_WTAIL_POST]) ==
                   hmx_c2_u32(meta[HMX_N1_META_WTAIL_PRE]);
  if (!c.wtail_ok) { c.first_bad = "weight_tail"; return c; }
  c.fnv_ok = hmx_c2_u32(meta[HMX_N1_META_FNV_ACT]) == HMX_N1_FNV_ACT &&
             hmx_c2_u32(meta[HMX_N1_META_FNV_WGT]) == HMX_N1_FNV_WGT;
  if (!c.fnv_ok) { c.first_bad = "operand_fnv"; return c; }

  c.failure_ok = meta[HMX_N1_META_FAILURE] == HMX_N1_FAIL_NONE;
  if (!c.failure_ok) { c.first_bad = "failure_code"; return c; }
  c.first_bad_ok = meta[HMX_N1_META_FIRST_BAD] == 0;
  if (!c.first_bad_ok) { c.first_bad = "first_bad"; return c; }
  c.bias_loads_ok = meta[HMX_N1_META_BIAS_LOADS] == 2;
  if (!c.bias_loads_ok) { c.first_bad = "bias_loads"; return c; }

  ga = hmx_c2_u32(meta[HMX_N1_META_ADDRESS_GATE]);
  c.address_gate_ok = ga == HMX_N1_ADDRESS_GATE_PASS &&
                      hmx_c2_layout_static_ok() && hmx_c2_overlap_pairs() == 0;
  if (!c.address_gate_ok) { c.first_bad = "address_gate"; return c; }

  c.cleanup_ok = meta[HMX_N1_META_CLEANUP] == 0;
  if (!c.cleanup_ok) { c.first_bad = "cleanup"; return c; }

  /* w29/w31 are named diagnostic guard echoes, deliberately not a gate. */
  c.all_ok = 1;
  c.first_bad = "ok";
  return c;
}

static inline int hmx_n1_results_ok(const int *results, int len) {
  int i;
  if (!results || len != HMX_N1_RESULT_SLOTS) return 0;
  for (i = 0; i < HMX_N1_RESULT_SLOTS; ++i) {
    if (results[i] < 0 || results[i] > 0xFFFF) return 0;
  }
  return 1;
}

#endif /* HEXATRAIN_HMX_N1_CONTRACT_H */
