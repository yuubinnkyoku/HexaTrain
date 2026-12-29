// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-2 (mode 53): 24-step closed-loop training-step precision probe on
// B3/R2.  Reuses ns-1 rev2 tile primitives for the tiled momentum
// chain, the 24-step loop, and the weight update chain.

#ifndef HEXATRAIN_HMX_MODE53_TS2_H
#define HEXATRAIN_HMX_MODE53_TS2_H

#include "hmx_ts2_contract.h"
#include "hmx_ts2_cases.h"
#include "hmx_mode51_ns.h"

/* Store the 13 shared counter fields.  For a per-step block pass the
   counter snapshot before that step as prev; for cumulative pass a zero
   counter. */
static void hmx_ts2_put_counts(int *dst, const hmx_rs_cnt_t *cur,
                               const hmx_rs_cnt_t *prev) {
  int i;
  dst[HMX_TS2_V_MMA] = cur->mma - prev->mma;
  dst[HMX_TS2_V_CVT] = cur->cvt - prev->cvt;
  dst[HMX_TS2_V_STORE] = cur->store - prev->store;
  dst[HMX_TS2_V_SYNC] = cur->sync - prev->sync;
  dst[HMX_TS2_V_MX] = cur->mx - prev->mx;
  dst[HMX_TS2_V_RECON_LOOPS] = cur->recon_loops - prev->recon_loops;
  dst[HMX_TS2_V_RECON_VECTORS] = cur->recon_vectors - prev->recon_vectors;
  dst[HMX_TS2_V_PRO_TILES] = cur->prologue_tiles - prev->prologue_tiles;
  dst[HMX_TS2_V_PRO_VECTORS] = cur->prologue_vectors - prev->prologue_vectors;
  dst[HMX_TS2_V_MID_TILES] = cur->midkernel_tiles - prev->midkernel_tiles;
  dst[HMX_TS2_V_MID_VECTORS] = cur->midkernel_vectors - prev->midkernel_vectors;
  dst[HMX_TS2_V_MMA_PLAIN] = cur->mma_plain - prev->mma_plain;
  dst[HMX_TS2_V_MMA_B3] = cur->mma_b3 - prev->mma_b3;
  for (i = 13; i < HMX_TS2_META_STEP_STRIDE; ++i) dst[i] = 0;
}

/* Matrices live in DSP DDR. Only packed 32x32 slices cross the L2/VTCM
   staging boundary. Every destination is distinct from all chain inputs. */
typedef struct { uint16_t h[4096], l[4096]; } ts2_matrix;
static ts2_matrix weight, momentum, x, gram, square, poly, next;
static uint16_t dbeta[1024], dneglr[1024];
static uint16_t ah[1024], al[1024], wh[1024], wl[1024], high[1024], low[1024];

typedef struct {
  const uint16_t *left, *left_lo, *right, *right_lo;
  int transpose_left, diagonal, identity_left;
} ts2_term;

static void ts2_slice(uint16_t *tile, const uint16_t *src,
                      int row, int col, int transpose) {
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
      tile[i * 32 + j] = src[transpose ? (col + j) * 64 + row + i
                                       : (row + i) * 64 + col + j];
}

static __attribute__((noinline)) void ts2_chain(
    uint8_t *base, int pair, hmx_rs_cnt_t *c, ts2_matrix *dst,
    const ts2_term *terms, int count, int *out, volatile uint32_t *coverage) {
  uint8_t *act = base + HMX_RS_ACT_OFFSET, *wgt = base + HMX_RS_WGT_OFFSET;
  uint8_t *pos = base + HMX_RS_POS_OFFSET, *neg = base + HMX_RS_NEG_OFFSET;
  uint8_t *recon = base + HMX_RS_RECON_OFFSET;
  for (int row = 0; row < 64; row += 32) {
    for (int col = 0; col < 64; col += 32) {
      hmx_ns1_clear_acc(c);
      for (int n = 0; n < count; ++n) {
        const ts2_term *t = terms + n;
        for (int k = 0; k < 64; k += 32) {
          const uint16_t *a = ah, *alo = al;
          if (t->identity_left) {
            a = row == k ? t->left : hmx_ns1_zero;
            alo = t->left_lo;
          } else {
            ts2_slice(ah, t->left, row, k, t->transpose_left);
            if (pair) ts2_slice(al, t->left_lo, row, k, t->transpose_left);
          }
          if (t->diagonal) {
            const uint16_t *d = col == k ? t->right : hmx_ns1_zero;
            if (pair) hmx_ns1_b3_add(act, wgt, a, alo, d, hmx_ns1_zero, c);
            else hmx_ns1_plain_add(act, wgt, a, d, c);
          } else {
            /* A.W^T requires W[j,k]=right[k,j], including nonsymmetric NCA. */
            ts2_slice(wh, t->right, col, k, 1);
            if (pair) {
              ts2_slice(wl, t->right_lo, col, k, 1);
              hmx_ns1_b3_add(act, wgt, a, alo, wh, wl, c);
            } else hmx_ns1_plain_add(act, wgt, a, wh, c);
          }
        }
      }
      if (pair) hmx_ns1_read_pair(act, wgt, pos, neg, recon, high, low, c);
      else hmx_ns1_read_actual(pos, neg, recon, high, c);
      for (int i = 0; i < 32; ++i) {
        const int off = (row + i) * 64 + col;
        memcpy(dst->h + off, high + i * 32, 64);
        if (pair) memcpy(dst->l + off, low + i * 32, 64);
      }
      if (out) {
        hmx_ts2_store_result_tile(out, high, row, col, coverage);
        if (pair) hmx_ts2_store_result_tile(out + HMX_TS2_L_BASE - HMX_TS2_H_BASE,
                                            low, row, col, coverage);
      }
    }
  }
}

static __attribute__((noinline)) void ts2_arm(
    uint8_t *base, int pair, int *results, int *metadata, hmx_rs_cnt_t *c,
    volatile uint32_t *coverage) {
  const ts2_term mom[] = {
    {momentum.h, momentum.l, dbeta, hmx_ns1_zero, 0, 1, 0},
    {weight.h, weight.l, hmx_ts2_a2_p, hmx_ts2_a2_l, 0, 0, 0},
    {hmx_ns1_ident, hmx_ns1_zero, hmx_ts2_nca_p, hmx_ts2_nca_l, 0, 0, 1}
  };
  const ts2_term g[] = {{x.h, x.l, x.h, x.l, 1, 0, 0}};
  const ts2_term g2[] = {{gram.h, gram.l, gram.h, gram.l, 0, 0, 0}};
  const ts2_term bm[] = {
    {gram.h, gram.l, hmx_ns1_db, hmx_ns1_zero, 0, 1, 0},
    {square.h, square.l, hmx_ns1_dc, hmx_ns1_zero, 0, 1, 0}
  };
  const ts2_term ns[] = {
    {x.h, x.l, hmx_ns1_da, hmx_ns1_zero, 0, 1, 0},
    {x.h, x.l, poly.h, poly.l, 0, 0, 0}
  };
  const ts2_term update[] = {
    {weight.h, weight.l, hmx_ns1_ident, hmx_ns1_zero, 0, 1, 0},
    {x.h, x.l, dneglr, hmx_ns1_zero, 0, 1, 0}
  };
  const int result_base = pair ? HMX_TS2_H_BASE : HMX_TS2_P_BASE;
  const int step_base = pair ? HMX_TS2_META_STEP_B_BASE : HMX_TS2_META_STEP_P_BASE;
  memcpy(weight.h, hmx_ts2_w0_p, sizeof(weight.h));
  memcpy(weight.l, hmx_ts2_w0_l, sizeof(weight.l));
  memset(&momentum, 0, sizeof(momentum));
  *coverage = 0;
  for (int step = 0; step < HMX_TS2_STEPS; ++step) {
    const hmx_rs_cnt_t before = *c;
    const uint32_t start = *coverage;
    ts2_chain(base, pair, c, &next, mom, 3, NULL, NULL);
    momentum = next;
    x = momentum;
    for (int it = 0; it < 5; ++it) {
      ts2_chain(base, pair, c, &gram, g, 1, NULL, NULL);
      ts2_chain(base, pair, c, &square, g2, 1, NULL, NULL);
      ts2_chain(base, pair, c, &poly, bm, 2, NULL, NULL);
      ts2_chain(base, pair, c, &next, ns, 2, NULL, NULL);
      x = next;
    }
    ts2_chain(base, pair, c, &next, update, 2,
              results + result_base + step * HMX_TS2_CELLS, coverage);
    weight = next;
    int *block = metadata + step_base + step * HMX_TS2_META_STEP_STRIDE;
    hmx_ts2_put_counts(block, c, &before);
    block[HMX_TS2_V_COVERAGE] = (int)(*coverage - start);
    metadata[HMX_TS2_META_COMPLETED_ITERS] = step + 1;
  }
}

static int __attribute__((noinline)) run_mode53_ts2(uint8_t *base, int *results, int *metadata) {
  volatile uint32_t *coverage = (volatile uint32_t *)(void *)
      (base + HMX_TS2_VTCM_COVERAGE_OFFSET);
  uint8_t *const bias0 = base + HMX_RS_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_RS_BIAS1_OFFSET;
  uint8_t *const guard_lo = base + HMX_RS_VTCM_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_TS2_VTCM_GUARD_HI_OFFSET;
  uint8_t *const l2_guard_lo = hmx_rs_l2_arena + HMX_RS_L2_GUARD_LO_OFFSET;
  uint8_t *const l2_guard_hi = hmx_rs_l2_arena + HMX_RS_L2_GUARD_HI_OFFSET;
  int i;
  int init_sync = 0;
  int failure = HMX_RS_FAIL_NONE;
  int vtcm_guard_bad = 0, l2_guard_bad = 0;
  int address_gate = 0;
  uint16_t badword = 0;
  uint32_t echo_vtcm, echo_l2;
  hmx_rs_cnt_t cp, cb, zero;
  memset(&cp, 0, sizeof(cp));
  memset(&cb, 0, sizeof(cb));
  memset(&zero, 0, sizeof(zero));

  for (i = 9; i < HMX_TS2_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_TS2_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_TS2_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_TS2_META_SCHEMA] = (int)HMX_TS2_SCHEMA;
  metadata[HMX_TS2_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_TS2_MODE, HMX_TS2_Q);
  metadata[HMX_TS2_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_TS2_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_TS2_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_TS2_META_LOG_LEN] = 3;
  metadata[HMX_TS2_META_BIAS_LOADS] = HMX_TS2_EXPECT_BIAS_LOADS;
  metadata[HMX_TS2_META_RS_PAIR] = (int)HMX_TS2_EXPECT_RS_PAIR;
  metadata[HMX_TS2_META_BIAS_SETS] = (int)HMX_TS2_EXPECT_BIAS_SETS;
  metadata[HMX_TS2_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_TS2_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_TS2_META_ITERS] = HMX_TS2_STEPS;
  metadata[HMX_TS2_META_GATE_POINTS] = HMX_TS2_STEPS;
  metadata[HMX_TS2_META_INIT_SYNC] = HMX_TS2_EXPECT_INIT_SYNC;

  hmx_ts2_init_results(results);
  metadata[HMX_TS2_META_PRISTINE_FNV] = (int)hmx_ts2_result_plane_fnv(results);

  if (((uintptr_t)base & 127u) == 0) address_gate |= 1u;
  if (((HMX_RS_ACT_OFFSET | HMX_RS_WGT_OFFSET | HMX_RS_POS_OFFSET |
        HMX_RS_NEG_OFFSET | HMX_RS_RECON_OFFSET |
        HMX_RS_VTCM_GUARD_LO_OFFSET | HMX_TS2_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_RS_BIAS0_OFFSET | HMX_RS_BIAS1_OFFSET) & 255) == 0) address_gate |= 2u;
  if (HMX_RS_VTCM_USED <= HMX_TS2_VTCM_COVERAGE_OFFSET &&
      HMX_RS_VTCM_UNTOUCHED_OFFSET + HMX_RS_VTCM_UNTOUCHED_BYTES ==
          HMX_TS2_VTCM_COVERAGE_OFFSET &&
      HMX_TS2_VTCM_COVERAGE_OFFSET + HMX_TS2_VTCM_COVERAGE_BYTES ==
          HMX_TS2_VTCM_GUARD_HI_OFFSET &&
      HMX_TS2_VTCM_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_TS2_VTCM_BYTES) address_gate |= 4u;
  if (((uintptr_t)hmx_rs_l2_arena & 127u) == 0) address_gate |= 8u;
  if (HMX_RS_L2_ARENA_BYTES == 6400u &&
      HMX_RS_L2_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_L2_ARENA_BYTES) address_gate |= 16u;
  metadata[HMX_TS2_META_ADDRESS_GATE] = address_gate;
  if (address_gate != 0x1Fu) return HMX_ERR_VTCM;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_TS2_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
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

  hmx_ns1_fill_diag(hmx_ns1_ident, 0x3C00u);
  hmx_ns1_fill_diag(hmx_ns1_zero, 0);
  hmx_ns1_fill_diag(hmx_ns1_da, HMX_TS2_COEFF_A_BITS);
  hmx_ns1_fill_diag(hmx_ns1_db, HMX_TS2_COEFF_B_BITS);
  hmx_ns1_fill_diag(hmx_ns1_dc, HMX_TS2_COEFF_C_BITS);
  hmx_ns1_fill_diag(dbeta, HMX_TS2_BETA_BITS);
  hmx_ns1_fill_diag(dneglr, HMX_TS2_NEG_LR_BITS);
  ts2_arm(base, 0, results, metadata, &cp, coverage);
  ts2_arm(base, 1, results, metadata, &cb, coverage + 1);
  metadata[HMX_TS2_META_COVERAGE_P] = (int)coverage[0];
  metadata[HMX_TS2_META_COVERAGE_B] = (int)coverage[1];
  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) vtcm_guard_bad = 1;
  if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) l2_guard_bad = 1;
  metadata[HMX_TS2_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_TS2_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_TS2_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  metadata[HMX_TS2_META_GUARD_ECHO_VTCM] = (int)echo_vtcm;
  metadata[HMX_TS2_META_GUARD_ECHO_L2] = (int)echo_l2;
  if (!metadata[HMX_TS2_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  if (cb.restore_bad && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_RESTORE;
  if ((coverage[0] != 96 || coverage[1] != 192) && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_TS2_META_FAILURE] = failure;
  metadata[HMX_TS2_META_FIRST_BAD] = 0;
  metadata[HMX_TS2_META_CLEANUP] = 0;
  metadata[HMX_TS2_META_INIT_SYNC] = init_sync;
  metadata[HMX_TS2_META_TOTAL_SYNC] = init_sync + cp.sync + cb.sync;
  metadata[HMX_TS2_META_RESTORE_PRE] = (int)cb.restore_pre;
  metadata[HMX_TS2_META_RESTORE_POST] = (int)cb.restore_post;
  metadata[HMX_TS2_META_RESTORE_WGT] = (int)cb.restore_wgt;
  metadata[HMX_TS2_META_RESTORE_MATCH] =
      (cb.restore_pre == cb.restore_post && cb.restore_pre == cb.restore_wgt &&
       !cb.restore_bad) ? 1 : 0;
  hmx_ts2_put_counts(&metadata[HMX_TS2_META_CUM_P_BASE], &cp, &zero);
  hmx_ts2_put_counts(&metadata[HMX_TS2_META_CUM_B_BASE], &cb, &zero);
  metadata[HMX_TS2_META_CUM_P_BASE + HMX_TS2_V_COVERAGE] = (int)coverage[0];
  metadata[HMX_TS2_META_CUM_B_BASE + HMX_TS2_V_COVERAGE] = (int)coverage[1];
  qurt_hvx_unlock();
  return 0;
}

#endif
