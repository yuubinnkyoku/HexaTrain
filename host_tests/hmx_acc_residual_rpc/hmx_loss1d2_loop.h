// SPDX-License-Identifier: Apache-2.0
// Portable shared loss1d-2 (mode 56) case loop: term definitions, K/tile
// scheduling, result stores and per-case metadata.  Used by the DSP handler
// (hmx_mode56_loss1d2.h) and by the host tests (probe_loss1d2_handler_emul.c)
// so both execute the identical loop.  No Hexagon dependency: the loop only
// calls function pointers / the portable chain and metadata writers.
#ifndef HEXATRAIN_HMX_LOSS1D2_LOOP_H
#define HEXATRAIN_HMX_LOSS1D2_LOOP_H

#include <stdint.h>
#include <string.h>
#include "hmx_loss1d2_contract.h"
#include "hmx_loss1d2_meta.h"
#include "hmx_ts3_contract.h"

/* Matrix storage: row-major rows x cols in h/l (max 64x128 = 8192). */
typedef struct { uint16_t h[8192], l[8192]; } hmx_loss1d2_matrix;

/* Chain term (mirror of ts3_term; the handler's l1d2_chain consumes it). */
typedef struct {
  const uint16_t *left, *left_lo, *right, *right_lo;
  int left_rows, left_cols, right_rows, right_cols;
  int transpose_left, diagonal, identity_left, right_multiply, transpose_right;
} hmx_loss1d2_term;

/* Per-case state used by the shared loop. */
typedef struct {
  hmx_loss1d2_matrix *t3_x, *t3_gram, *t3_square, *t3_poly, *t3_next;
  const uint16_t *da_hi, *da_lo, *db_hi, *db_lo, *dc_hi, *dc_lo;
  int *results;
  int *metadata;
  volatile uint32_t *coverage;
  hmx_rs_cnt_t *cc;                     /* [HMX_LOSS1D2_CASES] */
  hmx_loss1d2_case_obs *obs;            /* [HMX_LOSS1D2_CASES] */
  hmx_loss1d2_restore_obs *rest;        /* [HMX_LOSS1D2_CASES] */
} hmx_loss1d2_loop_state;

/* One chain: (rows x cols) output into dst using `count` terms.  The
   implementation (DSP l1d2_chain or the host emulation) is supplied by the
   caller and has the identical signature. */
typedef void (*hmx_loss1d2_chain_fn)(void *ctx, int rows, int cols,
                                     hmx_rs_cnt_t *c, hmx_loss1d2_matrix *dst,
                                     const hmx_loss1d2_term *terms, int count,
                                     int *out, volatile uint32_t *coverage);

/* Fill the four term sets for case k (m x n; n == m or n == 2*m).  This is the
   single definition of the chain schedule shared by DSP and host. */
static inline void hmx_loss1d2_setup_terms(const hmx_loss1d2_loop_state *st,
                                           int m, int n,
                                           hmx_loss1d2_term g[1],
                                           hmx_loss1d2_term g2[1],
                                           hmx_loss1d2_term bm[2],
                                           hmx_loss1d2_term ns[2]) {
  const hmx_loss1d2_matrix *X = st->t3_x;
  const hmx_loss1d2_matrix *G = st->t3_gram;
  const hmx_loss1d2_matrix *G2 = st->t3_square;
  const hmx_loss1d2_matrix *P = st->t3_poly;
  /* G = B3(X, X^T): left X (m x n), right X (m x n) transpose_right=0
     (wide reads X[col+i][k+j] = X^T[k+j][col+i]). */
  g[0].left = X->h; g[0].left_lo = X->l; g[0].right = X->h; g[0].right_lo = X->l;
  g[0].left_rows = m; g[0].left_cols = n; g[0].right_rows = m; g[0].right_cols = n;
  g[0].transpose_left = 0; g[0].diagonal = 0; g[0].identity_left = 0;
  g[0].right_multiply = 0; g[0].transpose_right = 0;
  /* G2 = B3(G, G): right G (64x64) transpose_right=1 (G is not exactly
     symmetric because of the hi*lo term). */
  g2[0].left = G->h; g2[0].left_lo = G->l; g2[0].right = G->h; g2[0].right_lo = G->l;
  g2[0].left_rows = 64; g2[0].left_cols = 64; g2[0].right_rows = 64; g2[0].right_cols = 64;
  g2[0].transpose_left = 0; g2[0].diagonal = 0; g2[0].identity_left = 0;
  g2[0].right_multiply = 0; g2[0].transpose_right = 1;
  /* poly = sc(G, b) + sc(G2, c) (diagonal terms on 64x64). */
  bm[0].left = G->h; bm[0].left_lo = G->l; bm[0].right = st->db_hi; bm[0].right_lo = st->db_lo;
  bm[0].left_rows = 64; bm[0].left_cols = 64; bm[0].right_rows = 64; bm[0].right_cols = 64;
  bm[0].transpose_left = 0; bm[0].diagonal = 1; bm[0].identity_left = 0;
  bm[0].right_multiply = 0; bm[0].transpose_right = 0;
  bm[1].left = G2->h; bm[1].left_lo = G2->l; bm[1].right = st->dc_hi; bm[1].right_lo = st->dc_lo;
  bm[1].left_rows = 64; bm[1].left_cols = 64; bm[1].right_rows = 64; bm[1].right_cols = 64;
  bm[1].transpose_left = 0; bm[1].diagonal = 1; bm[1].identity_left = 0;
  bm[1].right_multiply = 0; bm[1].transpose_right = 0;
  /* next = sc(X, a) + B3(poly, X). */
  ns[0].left = X->h; ns[0].left_lo = X->l; ns[0].right = st->da_hi; ns[0].right_lo = st->da_lo;
  ns[0].left_rows = m; ns[0].left_cols = n; ns[0].right_rows = n; ns[0].right_cols = n;
  ns[0].transpose_left = 0; ns[0].diagonal = 1; ns[0].identity_left = 0;
  ns[0].right_multiply = 0; ns[0].transpose_right = 0;
  ns[1].left = P->h; ns[1].left_lo = P->l; ns[1].right = X->h; ns[1].right_lo = X->l;
  /* poly is 64x64: left stride is m (64), not n. */
  ns[1].left_rows = m; ns[1].left_cols = m; ns[1].right_rows = m; ns[1].right_cols = n;
  ns[1].transpose_left = 0; ns[1].diagonal = 0; ns[1].identity_left = 0;
  ns[1].right_multiply = 1; ns[1].transpose_right = 1;
}

/* Run the NS iterations for one case (5 steps, 4 chains per step). */
static inline int hmx_loss1d2_run_ns(void *ctx, hmx_loss1d2_chain_fn chain,
                                     const hmx_loss1d2_loop_state *st,
                                     int m, int n,
                                     const hmx_loss1d2_term g[1],
                                     const hmx_loss1d2_term g2[1],
                                     const hmx_loss1d2_term bm[2],
                                     const hmx_loss1d2_term ns[2],
                                     hmx_rs_cnt_t *c) {
  int it, observed_iters = 0;
  for (it = 0; it < HMX_LOSS1D2_NS_STEPS; ++it) {
    chain(ctx, 64, 64, c, st->t3_gram, g, 1, NULL, NULL);
    chain(ctx, 64, 64, c, st->t3_square, g2, 1, NULL, NULL);
    chain(ctx, 64, 64, c, st->t3_poly, bm, 2, NULL, NULL);
    chain(ctx, m, n, c, st->t3_next, ns, 2, NULL, NULL);
    *st->t3_x = *st->t3_next;
    ++observed_iters;
  }
  return observed_iters;
}

/* Store the case output hi/lo planes (canonical wide 64xN) using actual 32x32
   tile stores (coverage counted by the store function): square 8, wide 16. */
static inline void hmx_loss1d2_store_case(const hmx_loss1d2_loop_state *st,
                                          int k, int m, int n) {
  int *hi_plane = st->results + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
  int *lo_plane = st->results + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
  uint16_t tile_hi[1024], tile_lo[1024];
  int row, col, ti, tj;
  for (row = 0; row < m; row += 32) {
    for (col = 0; col < n; col += 32) {
      for (ti = 0; ti < 32; ++ti)
        for (tj = 0; tj < 32; ++tj) {
          tile_hi[ti * 32 + tj] = st->t3_x->h[(row + ti) * n + col + tj];
          tile_lo[ti * 32 + tj] = st->t3_x->l[(row + ti) * n + col + tj];
        }
      hmx_loss1d2_store_result_tile(hi_plane, tile_hi, n, row, col, st->coverage);
      hmx_loss1d2_store_result_tile(lo_plane, tile_lo, n, row, col, st->coverage);
    }
  }
}

/* Record the observed per-case metadata (13 counts via the stride-16 scratch,
   coverage delta, observed iterations, restore observations) with the shared
   portable writer.  Returns 1 if the case is observed completed. */
static inline int hmx_loss1d2_record_case(const hmx_loss1d2_loop_state *st,
                                          int k,
                                          const hmx_rs_cnt_t *c,
                                          const hmx_rs_cnt_t *before,
                                          uint32_t start_coverage,
                                          int observed_iters) {
  int i;
  int counts_scratch[HMX_TS3_META_STEP_STRIDE];
  _Static_assert(sizeof(counts_scratch) / sizeof(counts_scratch[0]) == HMX_TS3_META_STEP_STRIDE,
                 "counts scratch must be the full step stride");
  _Static_assert(HMX_TS3_META_STEP_STRIDE >= 16, "step stride must cover dst[15]");
  memset(counts_scratch, 0, sizeof(counts_scratch));
  hmx_ts3_put_counts(counts_scratch, c, before);
  for (i = 0; i < 13; ++i) st->obs[k].counts[i] = counts_scratch[i];
  st->obs[k].coverage = (int)(*st->coverage - start_coverage);
  st->obs[k].iters = observed_iters;
  st->obs[k].completed = 0;
  st->rest[k].restore_pre = c->restore_pre;
  st->rest[k].restore_post = c->restore_post;
  st->rest[k].restore_wgt = c->restore_wgt;
  st->rest[k].restore_bad = c->restore_bad;
  st->obs[k].completed = hmx_loss1d2_write_case_meta(st->metadata, k, &st->obs[k]);
  return st->obs[k].completed;
}

#endif
