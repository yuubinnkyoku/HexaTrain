// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 48 — N1 HMX single-MMA accumulator probe (rev 2, 2026-12-19).
//
// Included by probe_dsp.c after the C2 Mode 47 handler.  N1 reuses the C2
// VTCM layout, bias construction, guard fills, echo and scalar refill.  The
// ordering/critical-interval discipline of C2 is not needed here: the N1
// question is numeric, so syncht is allowed everywhere.
//
// One invocation runs SEVEN separately loaded conditions.  For each condition:
//   load A/W -> syncht -> mxclracc -> one MMA -> Convert #1 (Rs=0x0001)
//   -> Store #1 -> syncht -> read 1024 cells -> Convert #2 (Rs=0x1000)
//   -> Store #2 -> syncht -> read 1024 cells.
// The 2 x 1024 output slots per condition are appended to results.

#ifndef HEXATRAIN_HMX_MODE48_N1_H
#define HEXATRAIN_HMX_MODE48_N1_H

#include "hmx_n1_contract.h"
#include "hmx_n1_cases.h"

static uint32_t hmx_n1_fnv_continue(uint32_t h, const uint8_t *p, int n) {
  int i;
  for (i = 0; i < n; ++i) {
    h ^= (uint32_t)p[i];
    h *= 16777619u;
  }
  return h;
}

/* Build the aligned/local PRM tile pair for condition c.  The source arrays
 * in hmx_n1_cases.h are decoded-order A[s*32+i] / W[o*32+i]. */
static void hmx_n1_load_condition(int c) {
  int s, i;
  for (s = 0; s < 32; ++s) {
    for (i = 0; i < 32; ++i) {
      hmx_c2_act_local[hmx_b3_r2_act_u16(s, i)] =
          hmx_n1_a[c][s * 32 + i];
      hmx_c2_wgt_local[hmx_b3_r2_wgt_u16(s, i)] =
          hmx_n1_w[c][s * 32 + i];
    }
  }
}

static int run_mode48_n1_batch(uint8_t *base, int *results, int *metadata) {
  uint8_t *const act = base + HMX_C2_ACT_OFFSET;
  uint8_t *const wgt = base + HMX_C2_WGT_OFFSET;
  uint8_t *const x = base + HMX_C2_X_OFFSET;
  uint8_t *const guard_lo = base + HMX_C2_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_C2_GUARD_HI_OFFSET;
  uint8_t *const p_guard_lo =
      hmx_c2_l2_arena + HMX_C2_L2_P_GUARD_LO;
  uint8_t *const p_guard_hi =
      hmx_c2_l2_arena + HMX_C2_L2_P_GUARD_HI;
  uint8_t *const bias0 = base + HMX_C2_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_C2_BIAS1_OFFSET;
  uint32_t bias0_reg, bias1_reg, act_reg, wgt_reg, x_reg;
  int hvx_lock;
  int i, s, o, c;
  int vtcm_guard_fail = 0, l2_guard_fail = 0;
  int untouched = 0;
  int failure = HMX_N1_FAIL_NONE;
  int first_bad = 0;
  uint16_t badword = 0;
  unsigned int addr_gate = 0;
  uint32_t fnv_act = 2166136261u;
  uint32_t fnv_wgt = 2166136261u;
  uint32_t wtail_pre = 0, wtail_post = 0;

  metadata[HMX_N1_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_N1_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_N1_META_SCHEMA] = (int)HMX_N1_SCHEMA;
  metadata[HMX_N1_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_N1_MODE, HMX_N1_Q);
  metadata[HMX_N1_META_FAILURE] = HMX_N1_FAIL_NONE;
  metadata[HMX_N1_META_FIRST_BAD] = 0;
  metadata[HMX_N1_META_BIAS_LOADS] = 0;
  metadata[HMX_N1_META_ADDRESS_GATE] = 0;
  metadata[HMX_N1_META_FNV_ACT] = 0;
  metadata[HMX_N1_META_FNV_WGT] = 0;
  metadata[HMX_N1_META_GUARD_ECHO_VTCM] = 0;
  metadata[HMX_N1_META_GUARD_ECHO_L2] = 0;
  metadata[HMX_N1_META_WTAIL_PRE] = 0;
  metadata[HMX_N1_META_WTAIL_POST] = 0;
  metadata[HMX_N1_META_COUNTS_A] = 0;
  metadata[HMX_N1_META_COUNTS_B] = 0;
  metadata[HMX_N1_META_RS_PAIR] = 0;
  metadata[HMX_N1_META_BIAS_PAIR] = 0;
  metadata[HMX_N1_META_STORE_ADDR_PAIR] = 0;
  metadata[HMX_N1_META_VTCM_GUARD] = 0;
  metadata[HMX_N1_META_L2_GUARD] = 0;
  metadata[HMX_N1_META_UNTOUCHED] = 0;

  hvx_lock = qurt_hvx_lock(QURT_HVX_MODE_128B);
  if (hvx_lock) {
    metadata[HMX_N1_META_FAILURE] = HMX_N1_FAIL_HVX_LOCK;
    return HMX_ERR_HVX;
  }

  /* Same executed address audit as C2 rev4 (same map). */
  if (((uintptr_t)base & 127u) == 0) addr_gate |= 1u;
  if (((HMX_C2_ACT_OFFSET | HMX_C2_WGT_OFFSET | HMX_C2_GUARD_LO_OFFSET |
        HMX_C2_X_OFFSET | HMX_C2_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_C2_BIAS0_OFFSET | HMX_C2_BIAS1_OFFSET) & 255) == 0) {
    addr_gate |= 2u;
  }
  if (HMX_C2_USED_BYTES <= HMX_C2_VTCM_BYTES &&
      HMX_C2_BIAS1_OFFSET + 256u <= HMX_C2_VTCM_BYTES) {
    addr_gate |= 4u;
  }
  if (((uintptr_t)hmx_c2_l2_arena & 127u) == 0) addr_gate |= 8u;
  if (HMX_C2_L2_ARENA_BYTES == 2560u &&
      HMX_C2_L2_P_GUARD_HI + HMX_C2_GUARD_BYTES == HMX_C2_L2_ARENA_BYTES) {
    addr_gate |= 16u;
  }
  metadata[HMX_N1_META_ADDRESS_GATE] = (int)addr_gate;
  if (addr_gate != HMX_N1_ADDRESS_GATE_PASS) {
    metadata[HMX_N1_META_FAILURE] = HMX_N1_FAIL_ADDRESS;
    qurt_hvx_unlock();
    return HMX_ERR_VTCM;
  }

  init_bias20((uint32_t *)(void *)bias0, HMX_C2_SCALE64_BITS, 0, 0,
              HMX_C2_SHAPE0);
  init_bias20((uint32_t *)(void *)bias1, HMX_C2_SCALE64_BITS, 0, 0,
              HMX_C2_SHAPE4);
  bias0_reg = (uint32_t)(uintptr_t)bias0;
  bias1_reg = (uint32_t)(uintptr_t)bias1;
  act_reg = (uint32_t)(uintptr_t)act;
  wgt_reg = (uint32_t)(uintptr_t)wgt;
  x_reg = (uint32_t)(uintptr_t)x;
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias0_reg) : "memory");
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias1_reg) : "memory");
  metadata[HMX_N1_META_BIAS_LOADS] = 2;

  /* Same C2 rev4 prologue: guard fills, untouched zero fill, echo and the
   * scalar guard refill.  The echo is diagnostic and not a gate. */
  hmx_c2_fill_vectors(guard_lo, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors(guard_hi, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors(p_guard_lo, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors(p_guard_hi, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors(base + HMX_C2_WGT_OFFSET + HMX_C2_TILE_BYTES, 15, 0);
  hmx_c2_fill_vectors(base + HMX_C2_GUARD_HI_OFFSET + HMX_C2_GUARD_BYTES, 1, 0);
  hmx_c2_fill_vectors(base + HMX_C2_BIAS1_OFFSET + 256, 26, 0);
  qurt_mem_syncht();

  {
    const uint16_t echo_vtcm_lo =
        *(const volatile uint16_t *)(const void *)guard_lo;
    const uint16_t echo_vtcm_hi =
        *(const volatile uint16_t *)(const void *)guard_hi;
    const uint16_t echo_l2_lo =
        *(const volatile uint16_t *)(const void *)p_guard_lo;
    const uint16_t echo_l2_hi =
        *(const volatile uint16_t *)(const void *)p_guard_hi;
    metadata[HMX_N1_META_GUARD_ECHO_VTCM] =
        (int)hmx_c2_pack_pair16(echo_vtcm_lo, echo_vtcm_hi);
    metadata[HMX_N1_META_GUARD_ECHO_L2] =
        (int)hmx_c2_pack_pair16(echo_l2_lo, echo_l2_hi);
  }
  hmx_c2_scalar_refill_guard(guard_lo);
  hmx_c2_scalar_refill_guard(guard_hi);
  hmx_c2_scalar_refill_guard(p_guard_lo);
  hmx_c2_scalar_refill_guard(p_guard_hi);
  qurt_mem_syncht();

  for (c = 0; c < HMX_N1_CONDITIONS; ++c) {
    hmx_n1_load_condition(c);
    hmx_c2_pack_tile(act, hmx_c2_act_local);
    hmx_c2_pack_tile(wgt, hmx_c2_wgt_local);
    qurt_mem_syncht();

    fnv_act = hmx_n1_fnv_continue(fnv_act, act, HMX_C2_TILE_BYTES);
    fnv_wgt = hmx_n1_fnv_continue(fnv_wgt, wgt, HMX_C2_TILE_BYTES);
    if (c == HMX_N1_CONDITIONS - 1) {
      wtail_pre = mode45_fnv1a(wgt + HMX_C2_TILE_BYTES - 128, 128);
    }

    asm volatile("mxclracc.hf\n" ::: "memory");
    asm volatile(
        "{ activation.hf = mxmem(%0, %1)\n"
        "  weight.hf = mxmem(%2, %3) }\n"
        : : "r"(act_reg), "r"(HMX_MODE47_ACT_RT), "r"(wgt_reg), "r"(HMX_MODE47_WGT_RT)
        : "memory");

    asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_C2_RS_CVT1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n"
                 : : "r"(x_reg), "r"(HMX_MODE47_WR_RT) : "memory");
    qurt_mem_syncht();
    for (i = 0; i < HMX_N1_CELLS; ++i) {
      results[c * HMX_N1_SLOTS_PER_COND + i] =
          (int)((const uint16_t *)(const void *)x)[
              (i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)];
    }

    asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_C2_RS_CVT2) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n"
                 : : "r"(x_reg), "r"(HMX_MODE47_WR_RT) : "memory");
    qurt_mem_syncht();
    for (i = 0; i < HMX_N1_CELLS; ++i) {
      results[c * HMX_N1_SLOTS_PER_COND + HMX_N1_CELLS + i] =
          (int)((const uint16_t *)(const void *)x)[
              (i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)];
    }
    if (c == HMX_N1_CONDITIONS - 1) {
      wtail_post = mode45_fnv1a(wgt + HMX_C2_TILE_BYTES - 128, 128);
    }
  }

  metadata[HMX_N1_META_WTAIL_PRE] = (int)wtail_pre;
  metadata[HMX_N1_META_WTAIL_POST] = (int)wtail_post;
  metadata[HMX_N1_META_FNV_ACT] = (int)fnv_act;
  metadata[HMX_N1_META_FNV_WGT] = (int)fnv_wgt;

  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0) {
    vtcm_guard_fail |= 1;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_VTCM_LO);
    failure = HMX_N1_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) {
    vtcm_guard_fail |= 2;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_VTCM_HI);
    failure = HMX_N1_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(p_guard_lo, &badword) >= 0) {
    l2_guard_fail |= 1;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_L2_LO);
    failure = HMX_N1_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(p_guard_hi, &badword) >= 0) {
    l2_guard_fail |= 2;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_L2_HI);
    failure = HMX_N1_FAIL_GUARD;
  }
  metadata[HMX_N1_META_VTCM_GUARD] =
      hmx_c2_guard_bits(vtcm_guard_fail == 0, (vtcm_guard_fail & 2) == 0);
  metadata[HMX_N1_META_L2_GUARD] =
      hmx_c2_guard_bits(l2_guard_fail == 0, (l2_guard_fail & 2) == 0);

  if (hmx_c2_untouched_first_bad(base, &badword) >= 0) {
    untouched = 0;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_UNTOUCHED);
    if (failure == HMX_N1_FAIL_NONE) failure = HMX_N1_FAIL_UNTOUCHED;
  } else {
    untouched = 1;
  }
  metadata[HMX_N1_META_UNTOUCHED] = untouched;

  if (wtail_post != wtail_pre || wtail_pre != HMX_N1_FNV_WTAIL) {
    if (failure == HMX_N1_FAIL_NONE) failure = HMX_N1_FAIL_FNV;
  }
  if (fnv_act != HMX_N1_FNV_ACT || fnv_wgt != HMX_N1_FNV_WGT) {
    if (failure == HMX_N1_FAIL_NONE) failure = HMX_N1_FAIL_FNV;
  }

  metadata[HMX_N1_META_FIRST_BAD] = first_bad;
  metadata[HMX_N1_META_FAILURE] = failure;
  metadata[HMX_N1_META_COUNTS_A] =
      (int)hmx_c2_pack_counts_a(HMX_N1_CONDITIONS, HMX_N1_CONDITIONS, 14, 14);
  metadata[HMX_N1_META_COUNTS_B] =
      (int)(HMX_N1_CONDITIONS | (14u << HMX_N1_COUNTS_B_READBACKS_SHIFT) |
            (2u << HMX_N1_COUNTS_B_BIAS_SETS_SHIFT));
  metadata[HMX_N1_META_RS_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_RS_CVT1, HMX_C2_RS_CVT2);
  metadata[HMX_N1_META_BIAS_PAIR] = (int)(0u | (1u << 8));
  metadata[HMX_N1_META_STORE_ADDR_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_X_OFFSET, HMX_C2_X_OFFSET);

  qurt_hvx_unlock();
  return 0;
}

#endif /* HEXATRAIN_HMX_MODE48_N1_H */
