// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// NS-1 (mode 51): Newton-Schulz NS5 precision probe on B3/R2.
// Plain arm stores f16; B3 arm stores a hi/lo f16 pair and uses the
// registered three-term matmul. Both arms run five iterations on one
// frozen 32x32 X0 and record X_k (k=1..5).

#ifndef HEXATRAIN_HMX_MODE51_NS_H
#define HEXATRAIN_HMX_MODE51_NS_H

#include "hmx_ns1_contract.h"
#include "hmx_ns1_cases.h"

#if HMX_RS_RS_CVT2 != 0x1001u
#error "mode51 requires the retained realshape helper (CVT2 0x1001)"
#endif

static uint16_t hmx_ns1_xp[1024], hmx_ns1_xpt[1024];
static uint16_t hmx_ns1_gp[1024], hmx_ns1_gp2[1024], hmx_ns1_bp[1024];
static uint16_t hmx_ns1_xp_new[1024];
static uint16_t hmx_ns1_xh[1024], hmx_ns1_xl[1024];
static uint16_t hmx_ns1_xht[1024], hmx_ns1_xlt[1024];
static uint16_t hmx_ns1_gh[1024], hmx_ns1_gl[1024];
static uint16_t hmx_ns1_g2h[1024], hmx_ns1_g2l[1024];
static uint16_t hmx_ns1_bh[1024], hmx_ns1_bl[1024];
static uint16_t hmx_ns1_xh_new[1024], hmx_ns1_xl_new[1024];
static uint16_t hmx_ns1_neg[1024];
static uint16_t hmx_ns1_ident[1024];
/* Low operand for a constant diagonal W: the coefficient is exact f16,
   so the B3 term ahi*Wlo must be zero (not ident). */
static uint16_t hmx_ns1_zero[1024];
static uint16_t hmx_ns1_da[1024], hmx_ns1_db[1024], hmx_ns1_dc[1024];
static int hmx_ns1_scratch[3 * 1024];

static void hmx_ns1_clear_acc(hmx_rs_cnt_t *c) {
  asm volatile("mxclracc.hf\n" ::: "memory");
  ++c->mx;
}

/* Add one f16 plain matmul A*W^T to the current accumulator.
   The caller clears once per output and may call this twice for a sum. */
static void hmx_ns1_plain_add(uint8_t *act, uint8_t *wgt,
                              const uint16_t *a, const uint16_t *w,
                              hmx_rs_cnt_t *c) {
  const uint32_t act_reg = (uint32_t)(uintptr_t)act;
  const uint32_t wgt_reg = (uint32_t)(uintptr_t)wgt;
  hmx_rs_load_act_slice(act, a, 32, 0, 0);
  hmx_rs_load_wgt_slice(wgt, w, 32, 0, 0);
  hmx_rs_sync(c);
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
          "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
      : "memory");
  ++c->mma; ++c->mma_plain;
  hmx_rs_sync(c);
}

/* Add the three registered B3 product terms into the current ACC.
   No mxclracc and no conversion here. */
static void hmx_ns1_b3_add(uint8_t *act, uint8_t *wgt,
                           const uint16_t *ahi, const uint16_t *alo,
                           const uint16_t *whi, const uint16_t *wlo,
                           hmx_rs_cnt_t *c) {
  const uint32_t act_reg = (uint32_t)(uintptr_t)act;
  const uint32_t wgt_reg = (uint32_t)(uintptr_t)wgt;
  uint8_t *const st_alo = hmx_rs_l2_arena + HMX_RS_L2_STAGE_ALO_OFFSET;
  uint8_t *const st_wlo = hmx_rs_l2_arena + HMX_RS_L2_STAGE_WLO_OFFSET;
  uint8_t *const st_whi = hmx_rs_l2_arena + HMX_RS_L2_STAGE_WHI_OFFSET;
  uint32_t restore_pre;
  hmx_rs_load_act_slice(act, ahi, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_load_wgt_slice(wgt, whi, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_stage_act_slice(st_alo, alo, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_stage_wgt_slice(st_wlo, wlo, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  restore_pre = hmx_rs_stage_wgt_slice(st_whi, whi, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_sync(c);
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
          "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
      : "memory");
  ++c->mma; ++c->mma_b3;
  hmx_rs_sync(c);
  hmx_c2_pack_tile(wgt, (const uint16_t *)(const void *)st_wlo);
  ++c->midkernel_tiles; c->midkernel_vectors += 16;
  hmx_rs_sync(c);
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
          "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
      : "memory");
  ++c->mma; ++c->mma_b3;
  hmx_rs_sync(c);
  hmx_c2_pack_tile(act, (const uint16_t *)(const void *)st_alo);
  hmx_c2_pack_tile(wgt, (const uint16_t *)(const void *)st_whi);
  c->midkernel_tiles += 2; c->midkernel_vectors += 32;
  hmx_rs_sync(c);
  c->restore_pre = restore_pre;
  c->restore_post = mode45_fnv1a(st_whi, 2048);
  c->restore_wgt = mode45_fnv1a(wgt, 2048);
  if (c->restore_pre != c->restore_post ||
      c->restore_pre != c->restore_wgt) c->restore_bad = 1;
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
          "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
      : "memory");
  ++c->mma; ++c->mma_b3;
  hmx_rs_sync(c);
}

static void hmx_ns1_transpose(const uint16_t *src, uint16_t *dst) {
  int r, c;
  for (r = 0; r < 32; ++r)
    for (c = 0; c < 32; ++c) dst[c * 32 + r] = src[r * 32 + c];
}

/* Read ACC via the retained sign-split helper, then remove the 64x
   convert scale by an exact power-of-two rescale to actual f16 bits. */
static void hmx_ns1_read_actual(uint8_t *out_pos, uint8_t *out_neg,
                                uint8_t *out_recon, uint16_t *dst,
                                hmx_rs_cnt_t *c) {
  int i;
  hmx_rs_convert_and_read(out_pos, out_neg, out_recon,
                          hmx_ns1_scratch, 0, 1024, 32, 0, 0, c);
  for (i = 0; i < 1024; ++i) {
    const uint16_t raw = (uint16_t)hmx_ns1_scratch[2048 + i];
    dst[i] = double_to_fp16(fp16_to_double(raw) / 64.0);
  }
}

/* Sign-split read of h=RN16(ACC), subtract h from the same ACC via
   h * I, then read the signed residual as the paired low part. */
static void hmx_ns1_read_pair(uint8_t *act, uint8_t *wgt,
                              uint8_t *out_pos, uint8_t *out_neg,
                              uint8_t *out_recon, uint16_t *hi,
                              uint16_t *lo, hmx_rs_cnt_t *c) {
  int i;
  hmx_rs_convert_and_read(out_pos, out_neg, out_recon,
                          hmx_ns1_scratch, 0, 1024, 32, 0, 0, c);
  for (i = 0; i < 1024; ++i) {
    const uint16_t raw = (uint16_t)hmx_ns1_scratch[2048 + i];
    hi[i] = double_to_fp16(fp16_to_double(raw) / 64.0);
    hmx_ns1_neg[i] = (uint16_t)(hi[i] ^ 0x8000u);
  }
  hmx_ns1_plain_add(act, wgt, hmx_ns1_neg, hmx_ns1_ident, c);
  hmx_rs_convert_and_read(out_pos, out_neg, out_recon,
                          hmx_ns1_scratch, 0, 1024, 32, 0, 0, c);
  for (i = 0; i < 1024; ++i) {
    const uint16_t raw = (uint16_t)hmx_ns1_scratch[2048 + i];
    lo[i] = double_to_fp16(fp16_to_double(raw) / 64.0);
  }
}

static void hmx_ns1_fill_diag(uint16_t *dst, uint16_t bits) {
  int i;
  for (i = 0; i < 1024; ++i) dst[i] = 0;
  for (i = 0; i < 32; ++i) dst[i * 32 + i] = bits;
}

static int run_mode51_ns(uint8_t *base, int *results, int *metadata) {
  uint8_t *const act = base + HMX_RS_ACT_OFFSET;
  uint8_t *const wgt = base + HMX_RS_WGT_OFFSET;
  uint8_t *const out_pos = base + HMX_RS_POS_OFFSET;
  uint8_t *const out_neg = base + HMX_RS_NEG_OFFSET;
  uint8_t *const out_recon = base + HMX_RS_RECON_OFFSET;
  uint8_t *const bias0 = base + HMX_RS_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_RS_BIAS1_OFFSET;
  uint8_t *const guard_lo = base + HMX_RS_VTCM_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_RS_VTCM_GUARD_HI_OFFSET;
  uint8_t *const l2_guard_lo = hmx_rs_l2_arena + HMX_RS_L2_GUARD_LO_OFFSET;
  uint8_t *const l2_guard_hi = hmx_rs_l2_arena + HMX_RS_L2_GUARD_HI_OFFSET;
  int i, k;
  int init_sync = 0;
  int failure = HMX_RS_FAIL_NONE;
  int sentinel_hits = 0, vtcm_guard_bad = 0, l2_guard_bad = 0, restore_bad = 0;
  int address_gate = 0;
  uint16_t badword = 0;
  uint32_t echo_vtcm, echo_l2;
  hmx_rs_cnt_t c;
  memset(&c, 0, sizeof(c));

  for (i = 9; i < HMX_NS1_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_NS1_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_NS1_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_NS1_META_SCHEMA] = (int)HMX_NS1_SCHEMA;
  metadata[HMX_NS1_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_NS1_MODE, HMX_NS1_Q);
  metadata[HMX_NS1_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_NS1_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_NS1_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_NS1_META_LOG_LEN] = 3;
  metadata[HMX_NS1_META_BIAS_LOADS] = HMX_NS1_EXPECT_BIAS_LOADS;
  metadata[HMX_NS1_META_RS_PAIR] = (int)HMX_NS1_EXPECT_RS_PAIR;
  metadata[HMX_NS1_META_BIAS_SETS] = (int)HMX_NS1_EXPECT_BIAS_SETS;
  metadata[HMX_NS1_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_NS1_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_NS1_META_ITERS] = HMX_NS1_ITERS;
  metadata[HMX_NS1_META_GATE_POINTS] = 5;
  metadata[HMX_NS1_META_INIT_SYNC] = HMX_NS1_EXPECT_INIT_SYNC;

  for (i = 0; i < HMX_NS1_RESULT_INTS; ++i)
    results[i] = (int)HMX_RS_OUTPUT_SENTINEL;

  if (((uintptr_t)base & 127u) == 0) address_gate |= 1u;
  if (((HMX_RS_ACT_OFFSET | HMX_RS_WGT_OFFSET | HMX_RS_POS_OFFSET |
        HMX_RS_NEG_OFFSET | HMX_RS_RECON_OFFSET |
        HMX_RS_VTCM_GUARD_LO_OFFSET | HMX_RS_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_RS_BIAS0_OFFSET | HMX_RS_BIAS1_OFFSET) & 255) == 0) address_gate |= 2u;
  if (HMX_RS_VTCM_USED <= HMX_RS_VTCM_BYTES &&
      HMX_RS_VTCM_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_VTCM_BYTES) address_gate |= 4u;
  if (((uintptr_t)hmx_rs_l2_arena & 127u) == 0) address_gate |= 8u;
  if (HMX_RS_L2_ARENA_BYTES == 6400u &&
      HMX_RS_L2_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_L2_ARENA_BYTES) address_gate |= 16u;
  metadata[HMX_NS1_META_ADDRESS_GATE] = address_gate;
  if (address_gate != 0x1Fu) return HMX_ERR_VTCM;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_NS1_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
    return HMX_ERR_HVX;
  }
  init_bias20((uint32_t *)(void *)bias0, HMX_B3_R2_SCALE_BITS, 0, 0,
              HMX_B3_R2_SHAPE0);
  init_bias20((uint32_t *)(void *)bias1, HMX_B3_R2_SCALE_BITS, 0, 0,
              HMX_B3_R2_SHAPE4);
  {
    const uint32_t b0 = (uint32_t)(uintptr_t)bias0;
    const uint32_t b1 = ((uintptr_t)bias1) | 1u;
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b0) : "memory");
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b1) : "memory");
  }
  hmx_c2_fill_vectors(guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(base + HMX_RS_VTCM_UNTOUCHED_OFFSET, 10, 0);
  qurt_mem_syncht(); ++init_sync;
  echo_vtcm = hmx_c2_pack_pair16(
      *(const volatile uint16_t *)(const void *)guard_lo,
      *(const volatile uint16_t *)(const void *)guard_hi);
  echo_l2 = hmx_c2_pack_pair16(
      *(const volatile uint16_t *)(const void *)l2_guard_lo,
      *(const volatile uint16_t *)(const void *)l2_guard_hi);
  hmx_c2_scalar_refill_guard(guard_lo);
  hmx_c2_scalar_refill_guard(guard_hi);
  hmx_c2_scalar_refill_guard(l2_guard_lo);
  hmx_c2_scalar_refill_guard(l2_guard_hi);
  qurt_mem_syncht(); ++init_sync;

  for (i = 0; i < 1024; ++i) {
    hmx_ns1_ident[i] = 0;
    hmx_ns1_zero[i] = 0;
    hmx_ns1_da[i] = 0; hmx_ns1_db[i] = 0; hmx_ns1_dc[i] = 0;
  }
  for (i = 0; i < 32; ++i) {
    hmx_ns1_ident[i * 32 + i] = 0x3C00u;
    hmx_ns1_da[i * 32 + i] = HMX_NS1_COEFF_A_BITS;
    hmx_ns1_db[i * 32 + i] = HMX_NS1_COEFF_B_BITS;
    hmx_ns1_dc[i * 32 + i] = HMX_NS1_COEFF_C_BITS;
  }
  for (i = 0; i < 1024; ++i) {
    hmx_ns1_xp[i] = hmx_ns1_x0_p[i];
    hmx_ns1_xh[i] = hmx_ns1_x0_b_hi[i];
    hmx_ns1_xl[i] = hmx_ns1_x0_b_lo[i];
  }

  for (k = 1; k <= HMX_NS1_ITERS; ++k) {
    /* Arm P: exact double-like f16 arithmetic (single f16 operand). */
    hmx_ns1_transpose(hmx_ns1_xp, hmx_ns1_xpt);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_xpt, hmx_ns1_xpt, &c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ns1_gp, &c);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_gp, hmx_ns1_gp, &c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ns1_gp2, &c);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_gp, hmx_ns1_db, &c);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_gp2, hmx_ns1_dc, &c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ns1_bp, &c);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_xp, hmx_ns1_da, &c);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_xp, hmx_ns1_bp, &c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ns1_xp_new, &c);
    for (i = 0; i < 1024; ++i) {
      hmx_ns1_xp[i] = hmx_ns1_xp_new[i];
      results[HMX_NS1_P_BASE + (k - 1) * 1024 + i] = (int)hmx_ns1_xp_new[i];
    }

    /* Arm B: hi/lo f16 pair and the registered B3 three-term matmul. */
    hmx_ns1_transpose(hmx_ns1_xh, hmx_ns1_xht);
    hmx_ns1_transpose(hmx_ns1_xl, hmx_ns1_xlt);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_xht, hmx_ns1_xlt,
                   hmx_ns1_xht, hmx_ns1_xlt, &c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ns1_gh, hmx_ns1_gl, &c);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_gh, hmx_ns1_gl,
                   hmx_ns1_gh, hmx_ns1_gl, &c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ns1_g2h, hmx_ns1_g2l, &c);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_gh, hmx_ns1_gl,
                   hmx_ns1_db, hmx_ns1_zero, &c);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_g2h, hmx_ns1_g2l,
                   hmx_ns1_dc, hmx_ns1_zero, &c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ns1_bh, hmx_ns1_bl, &c);
    hmx_ns1_clear_acc(&c);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_xh, hmx_ns1_xl,
                   hmx_ns1_da, hmx_ns1_zero, &c);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_xh, hmx_ns1_xl,
                   hmx_ns1_bh, hmx_ns1_bl, &c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ns1_xh_new, hmx_ns1_xl_new, &c);
    for (i = 0; i < 1024; ++i) {
      hmx_ns1_xh[i] = hmx_ns1_xh_new[i];
      hmx_ns1_xl[i] = hmx_ns1_xl_new[i];
      results[HMX_NS1_H_BASE + (k - 1) * 1024 + i] = (int)hmx_ns1_xh_new[i];
      results[HMX_NS1_L_BASE + (k - 1) * 1024 + i] = (int)hmx_ns1_xl_new[i];
    }
    metadata[HMX_NS1_META_COMPLETED_ITERS] = k;
  }

  for (i = 0; i < HMX_NS1_RESULT_INTS; ++i)
    if ((uint16_t)results[i] == HMX_RS_OUTPUT_SENTINEL) ++sentinel_hits;
  metadata[HMX_NS1_META_SENTINEL_HITS] = sentinel_hits;
  metadata[HMX_NS1_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_NS1_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) vtcm_guard_bad = 1;
  if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) l2_guard_bad = 1;
  metadata[HMX_NS1_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_NS1_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_NS1_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  metadata[HMX_NS1_META_GUARD_ECHO_VTCM] = (int)echo_vtcm;
  metadata[HMX_NS1_META_GUARD_ECHO_L2] = (int)echo_l2;
  if (!metadata[HMX_NS1_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  if (c.restore_bad && failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_RESTORE;
  if (sentinel_hits && failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_NS1_META_FAILURE] = failure;
  metadata[HMX_NS1_META_FIRST_BAD] = 0;
  metadata[HMX_NS1_META_CLEANUP] = 0;
  metadata[HMX_NS1_META_INIT_SYNC] = init_sync;
  metadata[HMX_NS1_META_TOTAL_SYNC] = init_sync + c.sync;
  metadata[HMX_NS1_META_RESTORE_PRE] = (int)c.restore_pre;
  metadata[HMX_NS1_META_RESTORE_POST] = (int)c.restore_post;
  metadata[HMX_NS1_META_RESTORE_WGT] = (int)c.restore_wgt;
  metadata[HMX_NS1_META_RESTORE_MATCH] =
      (c.restore_pre == c.restore_post && c.restore_pre == c.restore_wgt &&
       !c.restore_bad) ? 1 : 0;
  {
    const int b = HMX_NS1_META_COUNT_BASE;
    metadata[b + HMX_NS1_V_MMA] = c.mma;
    metadata[b + HMX_NS1_V_CVT] = c.cvt;
    metadata[b + HMX_NS1_V_STORE] = c.store;
    metadata[b + HMX_NS1_V_SYNC] = c.sync;
    metadata[b + HMX_NS1_V_MX] = c.mx;
    metadata[b + HMX_NS1_V_RECON_LOOPS] = c.recon_loops;
    metadata[b + HMX_NS1_V_RECON_VECTORS] = c.recon_vectors;
    metadata[b + HMX_NS1_V_PRO_TILES] = c.prologue_tiles;
    metadata[b + HMX_NS1_V_PRO_VECTORS] = c.prologue_vectors;
    metadata[b + HMX_NS1_V_MID_TILES] = c.midkernel_tiles;
    metadata[b + HMX_NS1_V_MID_VECTORS] = c.midkernel_vectors;
    metadata[b + HMX_NS1_V_MMA_PLAIN] = c.mma_plain;
    metadata[b + HMX_NS1_V_MMA_B3] = c.mma_b3;
  }
  metadata[HMX_NS1_META_RESTORE_PRE] = (int)c.restore_pre;
  qurt_hvx_unlock();
  return 0;
}

#endif
