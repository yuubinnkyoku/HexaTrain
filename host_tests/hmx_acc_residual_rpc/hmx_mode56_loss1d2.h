// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// loss1d-1 (mode 56): single gated HMX B3/R2 NS5 replay of 12 frozen inputs
// (canonical wide 64xN f16 hi/lo pairs) on the ts-3 rev4.3 B3/R2 tile
// primitives.  No live training.  Four chains per NS5 iteration:
//   G    = split(B3(X, X^T))
//   G2   = split(B3(G, G))
//   poly = split(sc(G,b) + sc(G2,c))     (two terms SAME ACC)
//   next = split(sc(X,a) + B3(poly,X))   (two terms SAME ACC)
// with the scaled converter R(t) = RN16(RN16(64*t)/64) at every split
// boundary (high = R(acc), low = R(acc - high)), coefficient splits
// (RN16 high + residual low), explicit zero low on the identity operand.
// Binding preregistration: docs/hmx-v81-loss1d-1-device-prereg.md.

#ifndef HEXATRAIN_HMX_MODE56_LOSS1D2_H
#define HEXATRAIN_HMX_MODE56_LOSS1D2_H

#include "hmx_loss1d2_contract.h"
#include "hmx_loss1d2_cases.h"
#include "hmx_mode51_ns.h"
#include "hmx_mode54_ts3.h"
#include "hmx_loss1d2_meta.h"

/* Coefficient split bits for loss1d-1: a=3.4445, b=-4.775, c=2.0315 as
   RN16 high + residual low (a_hi=0x42E4, a_lo=0x92A8; b_hi=0xC4C6, b_lo=0x9666;
   c_hi=0x4010, c_lo=0x0C19). */
#define HMX_LOSS1D2_A_HI_BITS 0x42E4u
#define HMX_LOSS1D2_A_LO_BITS 0x92A8u
#define HMX_LOSS1D2_B_HI_BITS 0xC4C6u
#define HMX_LOSS1D2_B_LO_BITS 0x9666u
#define HMX_LOSS1D2_C_HI_BITS 0x4010u
#define HMX_LOSS1D2_C_LO_BITS 0x0C19u

static uint16_t l1d2_da_hi[1024], l1d2_da_lo[1024];
static uint16_t l1d2_db_hi[1024], l1d2_db_lo[1024];
static uint16_t l1d2_dc_hi[1024], l1d2_dc_lo[1024];

/* Scaled read_pair: R(t) = RN16(RN16(64*t)/64); high = R(acc),
   low = R(acc - high).  Two convert_and_read (cvt/store/sync/recon each) and
   one plain -high*identity MMA between. */
static void hmx_loss1d2_read_pair(uint8_t *act, uint8_t *wgt,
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

/* loss1d-1 chain: identical to ts3_chain but uses the scaled read_pair. */
static __attribute__((noinline)) void l1d2_chain(
    uint8_t *base, int rows, int cols, hmx_rs_cnt_t *c,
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
            ts3_slice(al, t->left_lo, t->left_rows, t->left_cols,
                      row, k, t->transpose_left);
          }
          if (t->right_multiply) {
            ts3_slice(wh, t->right, t->right_rows, t->right_cols,
                      col, k, t->transpose_right);
            ts3_slice(wl, t->right_lo, t->right_rows, t->right_cols,
                      col, k, t->transpose_right);
            hmx_ns1_b3_add(act, wgt, a, alo, wh, wl, c);
          } else if (t->diagonal) {
            const uint16_t *d = col == k ? t->right : hmx_ns1_zero;
            const uint16_t *dlo = col == k ? t->right_lo : hmx_ns1_zero;
            hmx_ns1_b3_add(act, wgt, a, alo, d, dlo, c);
          } else {
            ts3_slice(wh, t->right, t->right_rows, t->right_cols,
                      col, k, t->transpose_right);
            ts3_slice(wl, t->right_lo, t->right_rows, t->right_cols,
                      col, k, t->transpose_right);
            hmx_ns1_b3_add(act, wgt, a, alo, wh, wl, c);
          }
        }
      }
      hmx_loss1d2_read_pair(act, wgt, pos, neg, recon, high, low, c);
      for (int i = 0; i < 32; ++i) {
        const int off = (row + i) * cols + col;
        memcpy(dst->h + off, high + i * 32, 64);
        memcpy(dst->l + off, low + i * 32, 64);
      }
      if (out) {
        for (int i = 0; i < 32; ++i)
          for (int j = 0; j < 32; ++j)
            out[(row + i) * cols + col + j] = (int)high[i * 32 + j];
      }
      if (coverage) ++*coverage;
    }
  }
}

static __attribute__((noinline)) int run_mode56_loss1d2(
    uint8_t *base, int *results, int *metadata) {
  volatile uint32_t *coverage = (volatile uint32_t *)(void *)
      (base + HMX_LOSS1D2_VTCM_COVERAGE_OFFSET);
  uint8_t *const bias0 = base + HMX_RS_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_RS_BIAS1_OFFSET;
  uint8_t *const guard_lo = base + HMX_RS_VTCM_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_LOSS1D2_VTCM_GUARD_HI_OFFSET;
  uint8_t *const l2_guard_lo = hmx_rs_l2_arena + HMX_RS_L2_GUARD_LO_OFFSET;
  uint8_t *const l2_guard_hi = hmx_rs_l2_arena + HMX_RS_L2_GUARD_HI_OFFSET;
  int i, k;
  int init_sync = 0;
  int failure = HMX_RS_FAIL_NONE;
  int vtcm_guard_bad = 0, l2_guard_bad = 0;
  int address_gate = 0;
  uint16_t badword = 0;
  uint32_t echo_vtcm, echo_l2;
  hmx_rs_cnt_t cc[HMX_LOSS1D2_CASES];
  hmx_loss1d2_case_obs obs[HMX_LOSS1D2_CASES];
  hmx_loss1d2_restore_obs rest[HMX_LOSS1D2_CASES];
  int completed = 0;
  memset(cc, 0, sizeof(cc));
  memset(obs, 0, sizeof(obs));
  memset(rest, 0, sizeof(rest));
  memset(&t3_weight, 0, sizeof(t3_weight));
  memset(&t3_momentum, 0, sizeof(t3_momentum));
  memset(&t3_x, 0, sizeof(t3_x));
  memset(&t3_gram, 0, sizeof(t3_gram));
  memset(&t3_square, 0, sizeof(t3_square));
  memset(&t3_poly, 0, sizeof(t3_poly));
  memset(&t3_next, 0, sizeof(t3_next));

  for (i = 9; i < HMX_LOSS1D2_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_LOSS1D2_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_LOSS1D2_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_LOSS1D2_META_SCHEMA] = (int)HMX_LOSS1D2_SCHEMA;
  metadata[HMX_LOSS1D2_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_LOSS1D2_MODE, HMX_LOSS1D2_Q);
  metadata[HMX_LOSS1D2_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_LOSS1D2_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_LOSS1D2_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_LOSS1D2_META_LOG_LEN] = 3;
  /* bias loads are counted from the actual bias=mxmem2 operations below */
  metadata[HMX_LOSS1D2_META_BIAS_LOADS] = 0;
  metadata[HMX_LOSS1D2_META_RS_PAIR] = (int)HMX_LOSS1D2_EXPECT_RS_PAIR;
  metadata[HMX_LOSS1D2_META_BIAS_SETS] = (int)HMX_LOSS1D2_EXPECT_BIAS_SETS;
  metadata[HMX_LOSS1D2_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_LOSS1D2_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_LOSS1D2_META_ITERS] = HMX_LOSS1D2_NS_STEPS;
  metadata[HMX_LOSS1D2_META_GATE_POINTS] = HMX_LOSS1D2_CASES;
  metadata[HMX_LOSS1D2_META_INIT_SYNC] = HMX_LOSS1D2_EXPECT_INIT_SYNC;
  metadata[HMX_LOSS1D2_META_CASES] = HMX_LOSS1D2_CASES;
  metadata[HMX_LOSS1D2_META_CASE_COUNTERS] = 1;
  metadata[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_LO;
  metadata[HMX_LOSS1D2_META_INPUT_AGGREGATE_HI] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_HI;

  hmx_loss1d2_init_results(results);
  metadata[HMX_LOSS1D2_META_PRISTINE_FNV] = (int)hmx_loss1d2_result_plane_fnv(results);
  {
    uint32_t total = 2166136261u;
    for (i = 0; i < HMX_LOSS1D2_RESULT_INTS; ++i) {
      const uint32_t w = (uint32_t)results[i];
      for (int b = 0; b < 4; ++b) {
        total ^= (w >> (8 * b)) & 0xFFu;
        total *= 16777619u;
      }
    }
    metadata[HMX_LOSS1D2_META_TOTAL_PRISTINE] = (int)total;
  }

  if (((uintptr_t)base & 127u) == 0) address_gate |= 1u;
  if (((HMX_RS_ACT_OFFSET | HMX_RS_WGT_OFFSET | HMX_RS_POS_OFFSET |
        HMX_RS_NEG_OFFSET | HMX_RS_RECON_OFFSET |
        HMX_RS_VTCM_GUARD_LO_OFFSET | HMX_LOSS1D2_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_RS_BIAS0_OFFSET | HMX_RS_BIAS1_OFFSET) & 255) == 0) address_gate |= 2u;
  if (HMX_RS_VTCM_USED <= HMX_LOSS1D2_VTCM_COVERAGE_OFFSET &&
      HMX_RS_VTCM_UNTOUCHED_OFFSET + HMX_RS_VTCM_UNTOUCHED_BYTES ==
          HMX_LOSS1D2_VTCM_COVERAGE_OFFSET &&
      HMX_LOSS1D2_VTCM_COVERAGE_OFFSET + HMX_LOSS1D2_VTCM_COVERAGE_BYTES ==
          HMX_LOSS1D2_VTCM_GUARD_HI_OFFSET &&
      HMX_LOSS1D2_VTCM_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_LOSS1D2_VTCM_BYTES) address_gate |= 4u;
  if (((uintptr_t)hmx_rs_l2_arena & 127u) == 0) address_gate |= 8u;
  if (HMX_RS_L2_ARENA_BYTES == 6400u &&
      HMX_RS_L2_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_L2_ARENA_BYTES) address_gate |= 16u;
  metadata[HMX_LOSS1D2_META_ADDRESS_GATE] = address_gate;
  if (address_gate != 0x1Fu) return HMX_ERR_VTCM;
  /* Explicitly zero the VTCM coverage word after the address gate is valid
     and before the first coverage read. */
  coverage[0] = 0u;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_LOSS1D2_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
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
    metadata[HMX_LOSS1D2_META_BIAS_LOADS] += 1;
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b1) : "memory");
    metadata[HMX_LOSS1D2_META_BIAS_LOADS] += 1;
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
  hmx_ns1_fill_diag(l1d2_da_hi, HMX_LOSS1D2_A_HI_BITS);
  hmx_ns1_fill_diag(l1d2_da_lo, HMX_LOSS1D2_A_LO_BITS);
  hmx_ns1_fill_diag(l1d2_db_hi, HMX_LOSS1D2_B_HI_BITS);
  hmx_ns1_fill_diag(l1d2_db_lo, HMX_LOSS1D2_B_LO_BITS);
  hmx_ns1_fill_diag(l1d2_dc_hi, HMX_LOSS1D2_C_HI_BITS);
  hmx_ns1_fill_diag(l1d2_dc_lo, HMX_LOSS1D2_C_LO_BITS);

  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const hmx_loss1d2_case *cs = &hmx_loss1d2_cases[k];
    const int m = cs->rows, n = cs->cols;
    hmx_rs_cnt_t *c = &cc[k];
    const hmx_rs_cnt_t before = *c;
    const uint32_t start = *coverage;
    ts3_term g[1], g2[1], bm[2], ns[2];
    int it, observed_iters = 0;
    memcpy(t3_x.h, cs->hi, (size_t)m * (size_t)n * 2u);
    memcpy(t3_x.l, cs->lo, (size_t)m * (size_t)n * 2u);
    g[0].left = t3_x.h; g[0].left_lo = t3_x.l;
    g[0].right = t3_x.h; g[0].right_lo = t3_x.l;
    g[0].left_rows = m; g[0].left_cols = n; g[0].right_rows = m; g[0].right_cols = n;
    g[0].transpose_left = 0; g[0].diagonal = 0; g[0].identity_left = 0;
    g[0].right_multiply = 0; g[0].transpose_right = 0;
    g2[0].left = t3_gram.h; g2[0].left_lo = t3_gram.l;
    g2[0].right = t3_gram.h; g2[0].right_lo = t3_gram.l;
    g2[0].left_rows = 64; g2[0].left_cols = 64; g2[0].right_rows = 64; g2[0].right_cols = 64;
    g2[0].transpose_left = 0; g2[0].diagonal = 0; g2[0].identity_left = 0;
    /* G2 = B3(G, G): right stored as G (64x64) with transpose_right=1 reads
       G[k+j][col+i] -> G*G (ts-3 mode54 convention; the B3 output G is not
       exactly symmetric because of the hi*lo term). */
    g2[0].right_multiply = 0; g2[0].transpose_right = 1;
    bm[0].left = t3_gram.h; bm[0].left_lo = t3_gram.l;
    bm[0].right = l1d2_db_hi; bm[0].right_lo = l1d2_db_lo;
    bm[0].left_rows = 64; bm[0].left_cols = 64; bm[0].right_rows = 64; bm[0].right_cols = 64;
    bm[0].transpose_left = 0; bm[0].diagonal = 1; bm[0].identity_left = 0;
    bm[0].right_multiply = 0; bm[0].transpose_right = 0;
    bm[1].left = t3_square.h; bm[1].left_lo = t3_square.l;
    bm[1].right = l1d2_dc_hi; bm[1].right_lo = l1d2_dc_lo;
    bm[1].left_rows = 64; bm[1].left_cols = 64; bm[1].right_rows = 64; bm[1].right_cols = 64;
    bm[1].transpose_left = 0; bm[1].diagonal = 1; bm[1].identity_left = 0;
    bm[1].right_multiply = 0; bm[1].transpose_right = 0;
    ns[0].left = t3_x.h; ns[0].left_lo = t3_x.l;
    ns[0].right = l1d2_da_hi; ns[0].right_lo = l1d2_da_lo;
    ns[0].left_rows = m; ns[0].left_cols = n; ns[0].right_rows = n; ns[0].right_cols = n;
    ns[0].transpose_left = 0; ns[0].diagonal = 1; ns[0].identity_left = 0;
    ns[0].right_multiply = 0; ns[0].transpose_right = 0;
    ns[1].left = t3_poly.h; ns[1].left_lo = t3_poly.l;
    ns[1].right = t3_x.h; ns[1].right_lo = t3_x.l;
    /* poly is 64x64 (the poly chain is 64x64), so the left matrix stride is
       m (64), not n (128 for wide); ts-3 mode54 convention left_cols = m. */
    ns[1].left_rows = m; ns[1].left_cols = m; ns[1].right_rows = m; ns[1].right_cols = n;
    ns[1].transpose_left = 0; ns[1].diagonal = 0; ns[1].identity_left = 0;
    ns[1].right_multiply = 1; ns[1].transpose_right = 1;
    for (it = 0; it < HMX_LOSS1D2_NS_STEPS; ++it) {
      /* G = split(B3(X, X^T)); G2 = split(B3(G, G)) */
      l1d2_chain(base, 64, 64, c, &t3_gram, g, 1, NULL, NULL);
      l1d2_chain(base, 64, 64, c, &t3_square, g2, 1, NULL, NULL);
      /* poly = split(sc(G,b) + sc(G2,c)); next = split(sc(X,a) + B3(poly,X)) */
      l1d2_chain(base, 64, 64, c, &t3_poly, bm, 2, NULL, NULL);
      l1d2_chain(base, m, n, c, &t3_next, ns, 2, NULL, NULL);
      t3_x = t3_next;
      ++observed_iters;
    }
    /* Store the output hi/lo of this case (canonical wide 64xN) into the
       result planes: hi plane at k, lo plane at 12 + k.  Coverage counts the
       ACTUAL 32x32 tile stores of both planes: square 4 tiles x 2 = 8, wide
       8 tiles x 2 = 16 (total over 12 cases = 128). */
    {
      int *hi_plane = results + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
      int *lo_plane = results + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
      uint16_t tile_hi[1024], tile_lo[1024];
      for (int row = 0; row < m; row += 32) {
        for (int col = 0; col < n; col += 32) {
          for (int ti = 0; ti < 32; ++ti)
            for (int tj = 0; tj < 32; ++tj) {
              tile_hi[ti * 32 + tj] = t3_x.h[(row + ti) * n + col + tj];
              tile_lo[ti * 32 + tj] = t3_x.l[(row + ti) * n + col + tj];
            }
          hmx_loss1d2_store_result_tile(hi_plane, tile_hi, n, row, col, coverage);
          hmx_loss1d2_store_result_tile(lo_plane, tile_lo, n, row, col, coverage);
        }
      }
    }
    {
      /* Observed per-case metadata via the shared portable writer.
         hmx_ts3_put_counts writes dst[0..HMX_TS3_META_STEP_STRIDE-1] (stride
         16, skipping only index 14), so the scratch MUST be the full stride;
         a 13-int buffer would be a stack overflow.  Copy only the first 13
         counter fields into obs. */
      int counts_scratch[HMX_TS3_META_STEP_STRIDE];
      _Static_assert(sizeof(counts_scratch) / sizeof(counts_scratch[0]) == HMX_TS3_META_STEP_STRIDE,
                     "counts scratch must be the full step stride");
      _Static_assert(HMX_TS3_META_STEP_STRIDE >= 16, "step stride must cover dst[15]");
      memset(counts_scratch, 0, sizeof(counts_scratch));
      hmx_ts3_put_counts(counts_scratch, c, &before);
      for (i = 0; i < 13; ++i) obs[k].counts[i] = counts_scratch[i];
      obs[k].coverage = (int)(*coverage - start);
      obs[k].iters = observed_iters;
      obs[k].completed = 0;
      rest[k].restore_pre = c->restore_pre;
      rest[k].restore_post = c->restore_post;
      rest[k].restore_wgt = c->restore_wgt;
      rest[k].restore_bad = c->restore_bad;
      obs[k].completed = hmx_loss1d2_write_case_meta(metadata, k, &obs[k]);
      if (obs[k].completed) ++completed;
    }
  }
  metadata[HMX_LOSS1D2_META_COVERAGE] = (int)(coverage[0]);
  /* Per-plane pristine/padding check: every unused cell of each of the 24
     planes (cells..8191) must still hold the pristine sentinel pattern; and
     the metadata padding (after the 12 case blocks) must be zero. */
  {
    int plane_bad = 0, pad_bad = 0, p;
    for (p = 0; p < HMX_LOSS1D2_PLANES; ++p) {
      const int *plane = results + p * HMX_LOSS1D2_PLANE_INTS;
      const int cells = HMX_LOSS1D2_CASE_SHAPE[p % 12] == HMX_LOSS1D2_CASE_WIDE ? 64 * 128 : 64 * 64;
      for (i = cells; i < HMX_LOSS1D2_PLANE_INTS; ++i) {
        const int want = HMX_LOSS1D2_RESULT_SENTINELS[i & 3];
        if (plane[i] != want) { plane_bad = 1; break; }
      }
      /* Active cells: finite half (no NaN/Inf: (v & 0x7C00) != 0x7C00) and
         must not equal the pristine sentinel pattern (active FNV differs from
         the pristine hash of the active cells). */
      {
        uint32_t active_fnv = 2166136261u;
        uint32_t pristine_fnv = 2166136261u;
        int active_pristine = 1;
        for (i = 0; i < cells; ++i) {
          const int v = plane[i];
          if ((v & 0x7C00) == 0x7C00) { plane_bad = 1; break; }
          if (v != (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3]) active_pristine = 0;
          active_fnv ^= (uint32_t)(v & 0xFF); active_fnv *= 16777619u;
          active_fnv ^= (uint32_t)((v >> 8) & 0xFF); active_fnv *= 16777619u;
          {
            const uint32_t pv = (uint32_t)HMX_LOSS1D2_RESULT_SENTINELS[i & 3];
            pristine_fnv ^= (pv & 0xFF); pristine_fnv *= 16777619u;
            pristine_fnv ^= ((pv >> 8) & 0xFF); pristine_fnv *= 16777619u;
          }
        }
        if (active_pristine || active_fnv == pristine_fnv) plane_bad = 1;
      }
    }
    for (i = HMX_LOSS1D2_META_CASE_BASE + HMX_LOSS1D2_CASES * HMX_LOSS1D2_META_CASE_STRIDE;
         i < HMX_LOSS1D2_METADATA_LEN; ++i)
      if (metadata[i] != 0) { pad_bad = 1; break; }
    metadata[HMX_LOSS1D2_META_PLANE_PRISTINE] = plane_bad ? 0 : 1;
    metadata[HMX_LOSS1D2_META_META_PADDING] = pad_bad ? 0 : 1;
  }
  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) vtcm_guard_bad = 1;
  if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) l2_guard_bad = 1;
  metadata[HMX_LOSS1D2_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_LOSS1D2_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_LOSS1D2_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  metadata[HMX_LOSS1D2_META_GUARD_ECHO_VTCM] = (int)echo_vtcm;
  metadata[HMX_LOSS1D2_META_GUARD_ECHO_L2] = (int)echo_l2;
  if (!metadata[HMX_LOSS1D2_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  {
    int any_restore_bad = 0;
    for (i = 0; i < HMX_LOSS1D2_CASES; ++i) if (cc[i].restore_bad) any_restore_bad = 1;
    if (any_restore_bad && failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_RESTORE;
  }
  if ((int)(coverage[0]) != HMX_LOSS1D2_EXPECT_COVERAGE &&
      failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_LOSS1D2_META_FAILURE] = failure;
  metadata[HMX_LOSS1D2_META_FIRST_BAD] = 0;
  metadata[HMX_LOSS1D2_META_CLEANUP] = 0;
  metadata[HMX_LOSS1D2_META_INIT_SYNC] = init_sync;
  /* Aggregate observed case metadata: completed iters (min per case), completed
     cases, gate points, total sync, restore match over ALL 12 cases. */
  hmx_loss1d2_finalize_meta(metadata, obs, HMX_LOSS1D2_CASES, init_sync, rest, HMX_LOSS1D2_CASES);
  qurt_hvx_unlock();
  return 0;
}

#endif
