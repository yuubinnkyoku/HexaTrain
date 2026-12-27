// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-1 (mode 52): 24-step closed-loop training-step precision probe on
// B3/R2.  Uses the ns-1 rev2 NS5 core unchanged and adds the momentum
// chain, the 24-step loop, and the weight update chain.

#ifndef HEXATRAIN_HMX_MODE52_TS_H
#define HEXATRAIN_HMX_MODE52_TS_H

#include "hmx_ts1_contract.h"
#include "hmx_ts1_cases.h"
#include "hmx_mode51_ns.h"

static uint16_t hmx_ts1_wp[1024], hmx_ts1_bufp[1024], hmx_ts1_px[1024];
static uint16_t hmx_ts1_pxt[1024], hmx_ts1_pg[1024], hmx_ts1_pg2[1024];
static uint16_t hmx_ts1_pbm[1024];
static uint16_t hmx_ts1_wh[1024], hmx_ts1_wl[1024];
static uint16_t hmx_ts1_bufh[1024], hmx_ts1_bufl[1024];
static uint16_t hmx_ts1_xh[1024], hmx_ts1_xl[1024];
static uint16_t hmx_ts1_xth[1024], hmx_ts1_xtl[1024];
static uint16_t hmx_ts1_gh[1024], hmx_ts1_gl[1024];
static uint16_t hmx_ts1_g2h[1024], hmx_ts1_g2l[1024];
static uint16_t hmx_ts1_bmh[1024], hmx_ts1_bml[1024];
static uint16_t hmx_ts1_dbeta[1024], hmx_ts1_dneglr[1024];
static uint16_t hmx_ts1_ncat_p[1024];
static uint16_t hmx_ts1_ncat_h[1024], hmx_ts1_ncat_l[1024];

/* Store the 13 shared counter fields.  For a per-step block pass the
   counter snapshot before that step as prev; for cumulative pass a zero
   counter. */
static void hmx_ts1_put_counts(int *dst, const hmx_rs_cnt_t *cur,
                               const hmx_rs_cnt_t *prev) {
  int i;
  dst[HMX_TS1_V_MMA] = cur->mma - prev->mma;
  dst[HMX_TS1_V_CVT] = cur->cvt - prev->cvt;
  dst[HMX_TS1_V_STORE] = cur->store - prev->store;
  dst[HMX_TS1_V_SYNC] = cur->sync - prev->sync;
  dst[HMX_TS1_V_MX] = cur->mx - prev->mx;
  dst[HMX_TS1_V_RECON_LOOPS] = cur->recon_loops - prev->recon_loops;
  dst[HMX_TS1_V_RECON_VECTORS] = cur->recon_vectors - prev->recon_vectors;
  dst[HMX_TS1_V_PRO_TILES] = cur->prologue_tiles - prev->prologue_tiles;
  dst[HMX_TS1_V_PRO_VECTORS] = cur->prologue_vectors - prev->prologue_vectors;
  dst[HMX_TS1_V_MID_TILES] = cur->midkernel_tiles - prev->midkernel_tiles;
  dst[HMX_TS1_V_MID_VECTORS] = cur->midkernel_vectors - prev->midkernel_vectors;
  dst[HMX_TS1_V_MMA_PLAIN] = cur->mma_plain - prev->mma_plain;
  dst[HMX_TS1_V_MMA_B3] = cur->mma_b3 - prev->mma_b3;
  for (i = 13; i < HMX_TS1_META_STEP_STRIDE; ++i) dst[i] = 0;
}

/* One NS5 run on the plain arm.  x is updated in place. */
static void hmx_ts1_ns5_p(uint16_t *x, uint8_t *act, uint8_t *wgt,
                          uint8_t *out_pos, uint8_t *out_neg,
                          uint8_t *out_recon, hmx_rs_cnt_t *c) {
  int it, i;
  for (it = 0; it < 5; ++it) {
    hmx_ns1_transpose(x, hmx_ts1_pxt);
    hmx_ns1_clear_acc(c);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_pxt, hmx_ts1_pxt, c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ts1_pg, c);
    hmx_ns1_clear_acc(c);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_pg, hmx_ts1_pg, c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ts1_pg2, c);
    hmx_ns1_clear_acc(c);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_pg, hmx_ns1_db, c);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_pg2, hmx_ns1_dc, c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ts1_pbm, c);
    hmx_ns1_clear_acc(c);
    hmx_ns1_plain_add(act, wgt, x, hmx_ns1_da, c);
    hmx_ns1_plain_add(act, wgt, x, hmx_ts1_pbm, c);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ts1_pxt, c);
    for (i = 0; i < 1024; ++i) x[i] = hmx_ts1_pxt[i];
  }
}

/* One NS5 run on the B3 hi/lo-pair arm.  xh/xl are updated in place. */
static void hmx_ts1_ns5_b(uint16_t *xh, uint16_t *xl, uint8_t *act,
                          uint8_t *wgt, uint8_t *out_pos, uint8_t *out_neg,
                          uint8_t *out_recon, hmx_rs_cnt_t *c) {
  int it;
  for (it = 0; it < 5; ++it) {
    hmx_ns1_transpose(xh, hmx_ts1_xth);
    hmx_ns1_transpose(xl, hmx_ts1_xtl);
    hmx_ns1_clear_acc(c);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_xth, hmx_ts1_xtl,
                   hmx_ts1_xth, hmx_ts1_xtl, c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ts1_gh, hmx_ts1_gl, c);
    hmx_ns1_clear_acc(c);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_gh, hmx_ts1_gl,
                   hmx_ts1_gh, hmx_ts1_gl, c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ts1_g2h, hmx_ts1_g2l, c);
    hmx_ns1_clear_acc(c);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_gh, hmx_ts1_gl,
                   hmx_ns1_db, hmx_ns1_zero, c);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_g2h, hmx_ts1_g2l,
                   hmx_ns1_dc, hmx_ns1_zero, c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ts1_bmh, hmx_ts1_bml, c);
    hmx_ns1_clear_acc(c);
    hmx_ns1_b3_add(act, wgt, xh, xl, hmx_ns1_da, hmx_ns1_zero, c);
    hmx_ns1_b3_add(act, wgt, xh, xl, hmx_ts1_bmh, hmx_ts1_bml, c);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon, xh, xl, c);
  }
}

static int run_mode52_ts(uint8_t *base, int *results, int *metadata) {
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
  int sentinel_hits = 0, vtcm_guard_bad = 0, l2_guard_bad = 0;
  int address_gate = 0;
  uint16_t badword = 0;
  uint32_t echo_vtcm, echo_l2;
  hmx_rs_cnt_t cp, cb, zero;
  hmx_rs_cnt_t before;
  memset(&cp, 0, sizeof(cp));
  memset(&cb, 0, sizeof(cb));
  memset(&zero, 0, sizeof(zero));

  for (i = 9; i < HMX_TS1_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_TS1_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_TS1_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_TS1_META_SCHEMA] = (int)HMX_TS1_SCHEMA;
  metadata[HMX_TS1_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_TS1_MODE, HMX_TS1_Q);
  metadata[HMX_TS1_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_TS1_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_TS1_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_TS1_META_LOG_LEN] = 3;
  metadata[HMX_TS1_META_BIAS_LOADS] = HMX_TS1_EXPECT_BIAS_LOADS;
  metadata[HMX_TS1_META_RS_PAIR] = (int)HMX_TS1_EXPECT_RS_PAIR;
  metadata[HMX_TS1_META_BIAS_SETS] = (int)HMX_TS1_EXPECT_BIAS_SETS;
  metadata[HMX_TS1_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_TS1_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_TS1_META_ITERS] = HMX_TS1_STEPS;
  metadata[HMX_TS1_META_GATE_POINTS] = HMX_TS1_STEPS;
  metadata[HMX_TS1_META_INIT_SYNC] = HMX_TS1_EXPECT_INIT_SYNC;

  for (i = 0; i < HMX_TS1_RESULT_INTS; ++i)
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
  metadata[HMX_TS1_META_ADDRESS_GATE] = address_gate;
  if (address_gate != 0x1Fu) return HMX_ERR_VTCM;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_TS1_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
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
    hmx_ts1_wp[i] = hmx_ts1_w0_p[i];
    hmx_ts1_bufp[i] = 0;
    hmx_ts1_wh[i] = hmx_ts1_w0_p[i];
    hmx_ts1_wl[i] = hmx_ts1_w0_l[i];
    hmx_ts1_bufh[i] = 0;
    hmx_ts1_bufl[i] = 0;
  }
  for (i = 0; i < 32; ++i) {
    hmx_ns1_ident[i * 32 + i] = 0x3C00u;
    hmx_ns1_da[i * 32 + i] = HMX_TS1_COEFF_A_BITS;
    hmx_ns1_db[i * 32 + i] = HMX_TS1_COEFF_B_BITS;
    hmx_ns1_dc[i * 32 + i] = HMX_TS1_COEFF_C_BITS;
  }
  hmx_ns1_fill_diag(hmx_ts1_dbeta, HMX_TS1_BETA_BITS);
  hmx_ns1_fill_diag(hmx_ts1_dneglr, HMX_TS1_NEG_LR_BITS);
  hmx_ns1_transpose(hmx_ts1_nca_p, hmx_ts1_ncat_p);
  hmx_ns1_transpose(hmx_ts1_nca_p, hmx_ts1_ncat_h);
  hmx_ns1_transpose(hmx_ts1_nca_l, hmx_ts1_ncat_l);

  /* Arm P: plain f16 loop. */
  for (k = 1; k <= HMX_TS1_STEPS; ++k) {
    before = cp;
    hmx_ns1_clear_acc(&cp);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_bufp, hmx_ts1_dbeta, &cp);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_wp, hmx_ts1_a2_p, &cp);
    hmx_ns1_plain_add(act, wgt, hmx_ns1_ident, hmx_ts1_ncat_p, &cp);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ts1_bufp, &cp);
    for (i = 0; i < 1024; ++i) hmx_ts1_px[i] = hmx_ts1_bufp[i];
    hmx_ts1_ns5_p(hmx_ts1_px, act, wgt, out_pos, out_neg, out_recon, &cp);
    hmx_ns1_clear_acc(&cp);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_wp, hmx_ns1_ident, &cp);
    hmx_ns1_plain_add(act, wgt, hmx_ts1_px, hmx_ts1_dneglr, &cp);
    hmx_ns1_read_actual(out_pos, out_neg, out_recon, hmx_ts1_wp, &cp);
    for (i = 0; i < 1024; ++i)
      results[HMX_TS1_P_BASE + (k - 1) * 1024 + i] = (int)hmx_ts1_wp[i];
    hmx_ts1_put_counts(&metadata[HMX_TS1_META_STEP_P_BASE +
                                 (k - 1) * HMX_TS1_META_STEP_STRIDE],
                       &cp, &before);
    metadata[HMX_TS1_META_COMPLETED_ITERS] = k;
  }

  /* Arm B: B3 hi/lo pair loop. */
  for (k = 1; k <= HMX_TS1_STEPS; ++k) {
    before = cb;
    hmx_ns1_clear_acc(&cb);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_bufh, hmx_ts1_bufl,
                   hmx_ts1_dbeta, hmx_ns1_zero, &cb);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_wh, hmx_ts1_wl,
                   hmx_ts1_a2_p, hmx_ts1_a2_l, &cb);
    hmx_ns1_b3_add(act, wgt, hmx_ns1_ident, hmx_ns1_zero,
                   hmx_ts1_ncat_h, hmx_ts1_ncat_l, &cb);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ts1_bufh, hmx_ts1_bufl, &cb);
    for (i = 0; i < 1024; ++i) {
      hmx_ts1_xh[i] = hmx_ts1_bufh[i];
      hmx_ts1_xl[i] = hmx_ts1_bufl[i];
    }
    hmx_ts1_ns5_b(hmx_ts1_xh, hmx_ts1_xl, act, wgt,
                  out_pos, out_neg, out_recon, &cb);
    hmx_ns1_clear_acc(&cb);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_wh, hmx_ts1_wl,
                   hmx_ns1_ident, hmx_ns1_zero, &cb);
    hmx_ns1_b3_add(act, wgt, hmx_ts1_xh, hmx_ts1_xl,
                   hmx_ts1_dneglr, hmx_ns1_zero, &cb);
    hmx_ns1_read_pair(act, wgt, out_pos, out_neg, out_recon,
                      hmx_ts1_wh, hmx_ts1_wl, &cb);
    for (i = 0; i < 1024; ++i) {
      results[HMX_TS1_H_BASE + (k - 1) * 1024 + i] = (int)hmx_ts1_wh[i];
      results[HMX_TS1_L_BASE + (k - 1) * 1024 + i] = (int)hmx_ts1_wl[i];
    }
    hmx_ts1_put_counts(&metadata[HMX_TS1_META_STEP_B_BASE +
                                 (k - 1) * HMX_TS1_META_STEP_STRIDE],
                       &cb, &before);
    metadata[HMX_TS1_META_COMPLETED_ITERS] = k;
  }

  for (i = 0; i < HMX_TS1_RESULT_INTS; ++i)
    if ((uint16_t)results[i] == HMX_RS_OUTPUT_SENTINEL) ++sentinel_hits;
  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) vtcm_guard_bad = 1;
  if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) l2_guard_bad = 1;
  metadata[HMX_TS1_META_SENTINEL_HITS] = sentinel_hits;
  metadata[HMX_TS1_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_TS1_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_TS1_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  metadata[HMX_TS1_META_GUARD_ECHO_VTCM] = (int)echo_vtcm;
  metadata[HMX_TS1_META_GUARD_ECHO_L2] = (int)echo_l2;
  if (!metadata[HMX_TS1_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  if (cb.restore_bad && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_RESTORE;
  if (sentinel_hits && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_TS1_META_FAILURE] = failure;
  metadata[HMX_TS1_META_FIRST_BAD] = 0;
  metadata[HMX_TS1_META_CLEANUP] = 0;
  metadata[HMX_TS1_META_INIT_SYNC] = init_sync;
  metadata[HMX_TS1_META_TOTAL_SYNC] = init_sync + cp.sync + cb.sync;
  metadata[HMX_TS1_META_RESTORE_PRE] = (int)cb.restore_pre;
  metadata[HMX_TS1_META_RESTORE_POST] = (int)cb.restore_post;
  metadata[HMX_TS1_META_RESTORE_WGT] = (int)cb.restore_wgt;
  metadata[HMX_TS1_META_RESTORE_MATCH] =
      (cb.restore_pre == cb.restore_post && cb.restore_pre == cb.restore_wgt &&
       !cb.restore_bad) ? 1 : 0;
  hmx_ts1_put_counts(&metadata[HMX_TS1_META_CUM_P_BASE], &cp, &zero);
  hmx_ts1_put_counts(&metadata[HMX_TS1_META_CUM_B_BASE], &cb, &zero);
  qurt_hvx_unlock();
  return 0;
}

#endif
