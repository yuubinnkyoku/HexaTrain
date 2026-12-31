// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// TS-3 (mode 54): 24-step rectangular closed-loop training-step probe on
// B3/R2.  Two shapes in one body: ffn_w1 [64,128] then ffn_w2 [128,64],
// each P then B, 24 steps, independent initialisation.  Reuses the ns-1
// rev2 tile primitives for the tiled t3_momentum chain, the 24-step loop and
// the weight update chain.  Shape 0 is tall (G = X^T X, X <- aX + X Bmat);
// shape 1 is wide (G = X X^T, X <- aX + Bmat X).

#ifndef HEXATRAIN_HMX_MODE54_TS3_H
#define HEXATRAIN_HMX_MODE54_TS3_H

#include "hmx_ts3_contract.h"
#include "hmx_ts3_cases.h"
#include "hmx_mode51_ns.h"

/* Store the 13 shared counter fields.  For a per-step block pass the
   counter snapshot before that step as prev; for cumulative pass a zero
   counter. */
static void hmx_ts3_put_counts(int *dst, const hmx_rs_cnt_t *cur,
                               const hmx_rs_cnt_t *prev) {
  int i;
  dst[HMX_TS3_V_MMA] = cur->mma - prev->mma;
  dst[HMX_TS3_V_CVT] = cur->cvt - prev->cvt;
  dst[HMX_TS3_V_STORE] = cur->store - prev->store;
  dst[HMX_TS3_V_SYNC] = cur->sync - prev->sync;
  dst[HMX_TS3_V_MX] = cur->mx - prev->mx;
  dst[HMX_TS3_V_RECON_LOOPS] = cur->recon_loops - prev->recon_loops;
  dst[HMX_TS3_V_RECON_VECTORS] = cur->recon_vectors - prev->recon_vectors;
  dst[HMX_TS3_V_PRO_TILES] = cur->prologue_tiles - prev->prologue_tiles;
  dst[HMX_TS3_V_PRO_VECTORS] = cur->prologue_vectors - prev->prologue_vectors;
  dst[HMX_TS3_V_MID_TILES] = cur->midkernel_tiles - prev->midkernel_tiles;
  dst[HMX_TS3_V_MID_VECTORS] = cur->midkernel_vectors - prev->midkernel_vectors;
  dst[HMX_TS3_V_MMA_PLAIN] = cur->mma_plain - prev->mma_plain;
  dst[HMX_TS3_V_MMA_B3] = cur->mma_b3 - prev->mma_b3;
  for (i = 13; i < HMX_TS3_META_STEP_STRIDE; ++i)
    if (i != HMX_TS3_V_COVERAGE_P) dst[i] = 0;
}

/* Matrices live in DSP DDR.  Only packed 32x32 slices cross the L2/VTCM
   staging boundary.  Every destination is distinct from all chain inputs.
   Row-major storage: rows t3_x cols elements in h/l (max 128x64 = 8192). */
typedef struct { uint16_t h[8192], l[8192]; } ts3_matrix;
static ts3_matrix t3_weight, t3_momentum, t3_x, t3_gram, t3_square, t3_poly, t3_next;
static uint16_t dbeta[1024], dneglr[1024];
static uint16_t ah[1024], al[1024], wh[1024], wl[1024], high[1024], low[1024];

typedef struct {
  const uint16_t *left, *left_lo, *right, *right_lo;
  int left_rows, left_cols, right_rows, right_cols;
  int transpose_left, diagonal, identity_left, right_multiply;
  int transpose_right;
} ts3_term;

static void ts3_slice(uint16_t *tile, const uint16_t *src,
                      int src_rows, int src_cols,
                      int row, int col, int transpose) {
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
      tile[i * 32 + j] = src[transpose ? (col + j) * src_cols + row + i
                                       : (row + i) * src_cols + col + j];
}

static __attribute__((noinline)) void ts3_chain(
    uint8_t *base, int pair, int rows, int cols, hmx_rs_cnt_t *c,
    ts3_matrix *dst, const ts3_term *terms, int count, int *out,
    volatile uint32_t *coverage) {
  uint8_t *act = base + HMX_RS_ACT_OFFSET, *wgt = base + HMX_RS_WGT_OFFSET;
  uint8_t *pos = base + HMX_RS_POS_OFFSET, *neg = base + HMX_RS_NEG_OFFSET;
  uint8_t *recon = base + HMX_RS_RECON_OFFSET;
  for (int row = 0; row < rows; row += 32) {
    for (int col = 0; col < cols; col += 32) {
      hmx_ns1_clear_acc(c);
      for (int n = 0; n < count; ++n) {
        const ts3_term *t = terms + n;
        const int klen = t->right_multiply ? t->right_rows
                            : ((t->transpose_left || t->identity_left) ? t->right_rows : t->right_cols);
        for (int k = 0; k < klen; k += 32) {
          const uint16_t *a = ah, *alo = al;
          if (t->identity_left) {
            a = row == k ? t->left : hmx_ns1_zero;
            alo = t->left_lo;
          } else {
            ts3_slice(ah, t->left, t->left_rows, t->left_cols,
                      row, k, t->transpose_left);
            if (pair) ts3_slice(al, t->left_lo, t->left_rows, t->left_cols,
                                row, k, t->transpose_left);
          }
          if (t->right_multiply) {
            /* Bmat * X: left is Bmat[k][col], right is X[k][row]. */
            ts3_slice(wh, t->right, t->right_rows, t->right_cols,
                      col, k, t->transpose_right);
            if (pair) {
              ts3_slice(wl, t->right_lo, t->right_rows, t->right_cols,
                        col, k, t->transpose_right);
              hmx_ns1_b3_add(act, wgt, a, alo, wh, wl, c);
            } else hmx_ns1_plain_add(act, wgt, a, wh, c);
          } else if (t->diagonal) {
            const uint16_t *d = col == k ? t->right : hmx_ns1_zero;
            if (pair) hmx_ns1_b3_add(act, wgt, a, alo, d, hmx_ns1_zero, c);
            else hmx_ns1_plain_add(act, wgt, a, d, c);
          } else {
            /* A.W^T requires W[j,k]=right[k,j], including nonsymmetric NCA. */
            ts3_slice(wh, t->right, t->right_rows, t->right_cols,
                      col, k, t->transpose_right);
            if (pair) {
              ts3_slice(wl, t->right_lo, t->right_rows, t->right_cols,
                        col, k, t->transpose_right);
              hmx_ns1_b3_add(act, wgt, a, alo, wh, wl, c);
            } else hmx_ns1_plain_add(act, wgt, a, wh, c);
          }
        }
      }
      if (pair) hmx_ns1_read_pair(act, wgt, pos, neg, recon, high, low, c);
      else hmx_ns1_read_actual(pos, neg, recon, high, c);
      for (int i = 0; i < 32; ++i) {
        const int off = (row + i) * cols + col;
        memcpy(dst->h + off, high + i * 32, 64);
        if (pair) memcpy(dst->l + off, low + i * 32, 64);
      }
      if (out) {
        hmx_ts3_store_result_tile(out, high, cols, row, col, coverage);
        if (pair) hmx_ts3_store_result_tile(out + HMX_TS3_L_BASE - HMX_TS3_H_BASE,
                                            low, cols, row, col, coverage);
      }
    }
  }
}

static __attribute__((noinline)) int ts3_arm(
    uint8_t *base, int pair, int shape, int *results, int *metadata,
    hmx_rs_cnt_t *c, volatile uint32_t *coverage) {
  int completed = 0;
  const int m = shape == 0 ? HMX_TS3_SHAPE0_M : HMX_TS3_SHAPE1_M;
  const int n = shape == 0 ? HMX_TS3_SHAPE0_N : HMX_TS3_SHAPE1_N;
  const int tall = m > n;
  const uint16_t *const w0_p = shape == 0 ? hmx_ts3_s0_w0_p : hmx_ts3_s1_w0_p;
  const uint16_t *const w0_l = shape == 0 ? hmx_ts3_s0_w0_l : hmx_ts3_s1_w0_l;
  const uint16_t *const a2_p = shape == 0 ? hmx_ts3_s0_a2_p : hmx_ts3_s1_a2_p;
  const uint16_t *const a2_l = shape == 0 ? hmx_ts3_s0_a2_l : hmx_ts3_s1_a2_l;
  const uint16_t *const nca_p = shape == 0 ? hmx_ts3_s0_nca_p : hmx_ts3_s1_nca_p;
  const uint16_t *const nca_l = shape == 0 ? hmx_ts3_s0_nca_l : hmx_ts3_s1_nca_l;
  /* momentum: beta*M (n t3_x n, right diagonal) + W A2 (m t3_x n, K=n)
     + I_m NCA (diagonal n t3_x n, left identity per 32-row tile). */
  const ts3_term mom[] = {
    {t3_momentum.h, t3_momentum.l, dbeta, hmx_ns1_zero,
     m, n, n, n, 0, 1, 0, 0, 1},
    {t3_weight.h, t3_weight.l, a2_p, a2_l,
     m, n, n, n, 0, 0, 0, 0, 1},
    {hmx_ns1_ident, hmx_ns1_zero, nca_p, nca_l,
     32, 32, m, n, 0, 0, 1, 0, 1}
  };
  /* G = X^T X (tall, K=m) or X X^T (wide, K=n); 64 t3_x 64. */
  const ts3_term g[] = {{t3_x.h, t3_x.l, t3_x.h, t3_x.l,
                         m, n, m, n,
                         tall, 0, 0, 0, tall}};
  /* G = X^T X (tall, K=m) or X X^T (wide, K=n); 64 t3_x 64.
     The k loop length is the right operand's row count for the
     transposed right slice, so tall right is m t3_x n. */
  const ts3_term g2[] = {{t3_gram.h, t3_gram.l, t3_gram.h, t3_gram.l,
                          64, 64, 64, 64, 0, 0, 0, 0, 1}};
  const ts3_term bm[] = {
    {t3_gram.h, t3_gram.l, hmx_ns1_db, hmx_ns1_zero,
     64, 64, 64, 64, 0, 1, 0, 0, 1},
    {t3_square.h, t3_square.l, hmx_ns1_dc, hmx_ns1_zero,
     64, 64, 64, 64, 0, 1, 0, 0, 1}
  };
  /* tall: X <- aX + X Bmat; wide: X <- aX + Bmat X. */
  /* tall: X <- aX + X Bmat (right multiply); wide: X <- aX + Bmat X
     (left multiply, Bmat is the n t3_x n factor). */
  const ts3_term ns[] = {
    {t3_x.h, t3_x.l, hmx_ns1_da, hmx_ns1_zero,
     m, n, n, n, 0, 1, 0, 0, 1},
    {tall ? t3_x.h : t3_poly.h, tall ? t3_x.l : t3_poly.l,
     tall ? t3_poly.h : t3_x.h, tall ? t3_poly.l : t3_x.l,
     m, tall ? n : m, tall ? n : m, n, 0, 0, 0, tall ? 0 : 1, 1}
  };
  const ts3_term update[] = {
    {t3_weight.h, t3_weight.l, hmx_ns1_ident, hmx_ns1_zero,
     m, n, m, n, 0, 1, 0, 0, 1},
    {t3_x.h, t3_x.l, dneglr, hmx_ns1_zero,
     m, n, n, n, 0, 1, 0, 0, 1}
  };
  const int result_base = shape * HMX_TS3_SHAPE_INTS +
                          (pair ? HMX_TS3_H_BASE : HMX_TS3_P_BASE);
  const int step_base = HMX_TS3_META_SHAPE_BASE +
                        shape * HMX_TS3_META_SHAPE_STRIDE +
                        HMX_TS3_META_STEP_BASE;
  memcpy(t3_weight.h, w0_p, (size_t)m * (size_t)n * 2u);
  memcpy(t3_weight.l, w0_l, (size_t)m * (size_t)n * 2u);
  memset(&t3_momentum, 0, sizeof(t3_momentum));
  *coverage = 0;
  for (int step = 0; step < HMX_TS3_STEPS; ++step) {
    const hmx_rs_cnt_t before = *c;
    const uint32_t start = *coverage;
    ts3_chain(base, pair, m, n, c, &t3_next, mom, 3, NULL, NULL);
    t3_momentum = t3_next;
    t3_x = t3_momentum;
    for (int it = 0; it < 5; ++it) {
      ts3_chain(base, pair, 64, 64, c, &t3_gram, g, 1, NULL, NULL);
      ts3_chain(base, pair, 64, 64, c, &t3_square, g2, 1, NULL, NULL);
      ts3_chain(base, pair, 64, 64, c, &t3_poly, bm, 2, NULL, NULL);
      ts3_chain(base, pair, m, n, c, &t3_next, ns, 2, NULL, NULL);
      t3_x = t3_next;
    }
    ts3_chain(base, pair, m, n, c, &t3_next, update, 2,
              results + result_base + step * (m * n), coverage);
    t3_weight = t3_next;
    int *block = metadata + step_base + step * HMX_TS3_META_STEP_STRIDE;
    if (pair) {
      hmx_ts3_put_counts(block, c, &before);
      block[HMX_TS3_V_COVERAGE] = (int)(*coverage - start);
    } else {
      block[HMX_TS3_V_COVERAGE_P] = (int)(*coverage - start);
    }
    /* rev4: count a completed step only after every result store of this
       step landed (the coverage counter increments after each complete tile
       store; P expects 8, B expects 16 per step). */
    if ((int)(*coverage - start) ==
        (pair ? HMX_TS3_COVERAGE_B_PER_STEP : HMX_TS3_COVERAGE_P_PER_STEP))
      ++completed;
  }
  return completed;
}

static int __attribute__((noinline)) run_mode54_ts3(
    uint8_t *base, int *results, int *metadata) {
  volatile uint32_t *coverage = (volatile uint32_t *)(void *)
      (base + HMX_TS3_VTCM_COVERAGE_OFFSET);
  uint8_t *const bias0 = base + HMX_RS_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_RS_BIAS1_OFFSET;
  uint8_t *const guard_lo = base + HMX_RS_VTCM_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_TS3_VTCM_GUARD_HI_OFFSET;
  uint8_t *const l2_guard_lo = hmx_rs_l2_arena + HMX_RS_L2_GUARD_LO_OFFSET;
  uint8_t *const l2_guard_hi = hmx_rs_l2_arena + HMX_RS_L2_GUARD_HI_OFFSET;
  int i;
  int init_sync = 0;
  int failure = HMX_RS_FAIL_NONE;
  int vtcm_guard_bad = 0, l2_guard_bad = 0;
  int address_gate = 0;
  uint16_t badword = 0;
  uint32_t echo_vtcm, echo_l2;
  hmx_rs_cnt_t cp[2], cb[2], zero;
  int done_p[2], done_b[2];
  int shp;
  memset(cp, 0, sizeof(cp));
  memset(cb, 0, sizeof(cb));
  memset(&zero, 0, sizeof(zero));

  for (i = 9; i < HMX_TS3_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_TS3_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_TS3_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_TS3_META_SCHEMA] = (int)HMX_TS3_SCHEMA;
  metadata[HMX_TS3_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_TS3_MODE, HMX_TS3_Q);
  metadata[HMX_TS3_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_TS3_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_TS3_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_TS3_META_LOG_LEN] = 3;
  metadata[HMX_TS3_META_BIAS_LOADS] = HMX_TS3_EXPECT_BIAS_LOADS;
  metadata[HMX_TS3_META_RS_PAIR] = (int)HMX_TS3_EXPECT_RS_PAIR;
  metadata[HMX_TS3_META_BIAS_SETS] = (int)HMX_TS3_EXPECT_BIAS_SETS;
  metadata[HMX_TS3_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_TS3_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_TS3_META_ITERS] = HMX_TS3_STEPS;
  metadata[HMX_TS3_META_GATE_POINTS] = HMX_TS3_STEPS;
  metadata[HMX_TS3_META_INIT_SYNC] = HMX_TS3_EXPECT_INIT_SYNC;
  metadata[HMX_TS3_META_SHAPES] = HMX_TS3_SHAPES;
  metadata[HMX_TS3_META_SHAPE_COUNTERS] = 1;

  hmx_ts3_init_results(results);
  metadata[HMX_TS3_META_PRISTINE_FNV] = (int)hmx_ts3_result_plane_fnv(results);
  {
    uint32_t total = 2166136261u;
    for (i = 0; i < HMX_TS3_RESULT_INTS; ++i) {
      const uint32_t w = (uint32_t)results[i];
      for (int b = 0; b < 4; ++b) {
        total ^= (w >> (8 * b)) & 0xFFu;
        total *= 16777619u;
      }
    }
    metadata[HMX_TS3_META_TOTAL_PRISTINE] = (int)total;
  }

  if (((uintptr_t)base & 127u) == 0) address_gate |= 1u;
  if (((HMX_RS_ACT_OFFSET | HMX_RS_WGT_OFFSET | HMX_RS_POS_OFFSET |
        HMX_RS_NEG_OFFSET | HMX_RS_RECON_OFFSET |
        HMX_RS_VTCM_GUARD_LO_OFFSET | HMX_TS3_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_RS_BIAS0_OFFSET | HMX_RS_BIAS1_OFFSET) & 255) == 0) address_gate |= 2u;
  if (HMX_RS_VTCM_USED <= HMX_TS3_VTCM_COVERAGE_OFFSET &&
      HMX_RS_VTCM_UNTOUCHED_OFFSET + HMX_RS_VTCM_UNTOUCHED_BYTES ==
          HMX_TS3_VTCM_COVERAGE_OFFSET &&
      HMX_TS3_VTCM_COVERAGE_OFFSET + HMX_TS3_VTCM_COVERAGE_BYTES ==
          HMX_TS3_VTCM_GUARD_HI_OFFSET &&
      HMX_TS3_VTCM_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_TS3_VTCM_BYTES) address_gate |= 4u;
  if (((uintptr_t)hmx_rs_l2_arena & 127u) == 0) address_gate |= 8u;
  if (HMX_RS_L2_ARENA_BYTES == 6400u &&
      HMX_RS_L2_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_L2_ARENA_BYTES) address_gate |= 16u;
  metadata[HMX_TS3_META_ADDRESS_GATE] = address_gate;
  if (address_gate != 0x1Fu) return HMX_ERR_VTCM;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_TS3_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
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
  hmx_ns1_fill_diag(hmx_ns1_da, HMX_TS3_COEFF_A_BITS);
  hmx_ns1_fill_diag(hmx_ns1_db, HMX_TS3_COEFF_B_BITS);
  hmx_ns1_fill_diag(hmx_ns1_dc, HMX_TS3_COEFF_C_BITS);
  hmx_ns1_fill_diag(dbeta, HMX_TS3_BETA_BITS);
  hmx_ns1_fill_diag(dneglr, HMX_TS3_NEG_LR_BITS);
  for (shp = 0; shp < HMX_TS3_SHAPES; ++shp) {
    done_p[shp] = ts3_arm(base, 0, shp, results, metadata, &cp[shp],
                          coverage + 2 * shp);
    done_b[shp] = ts3_arm(base, 1, shp, results, metadata, &cb[shp],
                          coverage + 2 * shp + 1);
  }
  /* rev4: the global COMPLETED_ITERS is the minimum completed-step count of
     the four arms; only when all four arms completed every step is it 24. */
  metadata[HMX_TS3_META_COMPLETED_ITERS] =
      hmx_ts3_min4(done_p[0], done_p[1], done_b[0], done_b[1]);
  metadata[HMX_TS3_META_COVERAGE_P] =
      (int)(coverage[0] + coverage[2]);
  metadata[HMX_TS3_META_COVERAGE_B] =
      (int)(coverage[1] + coverage[3]);
  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) vtcm_guard_bad = 1;
  if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) l2_guard_bad = 1;
  metadata[HMX_TS3_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_TS3_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_TS3_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  metadata[HMX_TS3_META_GUARD_ECHO_VTCM] = (int)echo_vtcm;
  metadata[HMX_TS3_META_GUARD_ECHO_L2] = (int)echo_l2;
  if (!metadata[HMX_TS3_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  if ((cb[0].restore_bad || cb[1].restore_bad) && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_RESTORE;
  if ((coverage[0] != HMX_TS3_EXPECT_COVERAGE_P ||
       coverage[2] != HMX_TS3_EXPECT_COVERAGE_P ||
       coverage[1] != HMX_TS3_EXPECT_COVERAGE_B ||
       coverage[3] != HMX_TS3_EXPECT_COVERAGE_B) &&
      failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_TS3_META_FAILURE] = failure;
  metadata[HMX_TS3_META_FIRST_BAD] = 0;
  metadata[HMX_TS3_META_CLEANUP] = 0;
  metadata[HMX_TS3_META_INIT_SYNC] = init_sync;
  metadata[HMX_TS3_META_TOTAL_SYNC] =
      init_sync + cp[0].sync + cp[1].sync + cb[0].sync + cb[1].sync;
  metadata[HMX_TS3_META_RESTORE_PRE] = (int)cb[0].restore_pre;
  metadata[HMX_TS3_META_RESTORE_POST] = (int)cb[0].restore_post;
  metadata[HMX_TS3_META_RESTORE_WGT] = (int)cb[0].restore_wgt;
  metadata[HMX_TS3_META_RESTORE_MATCH] =
      (cb[0].restore_pre == cb[0].restore_post &&
       cb[0].restore_pre == cb[0].restore_wgt &&
       cb[1].restore_pre == cb[1].restore_post &&
       cb[1].restore_pre == cb[1].restore_wgt &&
       !cb[0].restore_bad && !cb[1].restore_bad) ? 1 : 0;
  for (shp = 0; shp < HMX_TS3_SHAPES; ++shp) {
    const int sb = HMX_TS3_META_SHAPE_BASE + shp * HMX_TS3_META_SHAPE_STRIDE;
    hmx_ts3_put_counts(&metadata[sb + HMX_TS3_META_CUM_P_BASE], &cp[shp], &zero);
    hmx_ts3_put_counts(&metadata[sb + HMX_TS3_META_CUM_B_BASE], &cb[shp], &zero);
    metadata[sb + HMX_TS3_META_CUM_P_BASE + HMX_TS3_V_COVERAGE] =
        (int)coverage[2 * shp];
    metadata[sb + HMX_TS3_META_CUM_B_BASE + HMX_TS3_V_COVERAGE] =
        (int)coverage[2 * shp + 1];
    metadata[sb + HMX_TS3_META_SHAPE_ARM_P] = done_p[shp];
    metadata[sb + HMX_TS3_META_SHAPE_ARM_B] = done_b[shp];
  }
  qurt_hvx_unlock();
  return 0;
}

#endif