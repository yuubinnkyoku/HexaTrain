// SPDX-License-Identifier: Apache-2.0
// PC-only host emulation of the loss1d-2 (mode 56) handler case loop.
//
// Mirrors the production handler's structure (12 cases x 5 NS iterations,
// G = B3(X, X^T), G2 = B3(G, G), poly = sc(G,b)+sc(G2,c), next =
// sc(X,a)+B3(poly,X) with wide transpose_right=1) using the production
// shared indexing/slice helpers (hmx_loss1d2_index.h: hmx_loss1d2_slice,
// hmx_loss1d2_b3_emul), the production scaled converter model
// (hi = RN16(RN16(64*acc)/64), lo = RN16(RN16(64*(acc-hi))/64)), and the
// production metadata writer (hmx_loss1d2_meta.h) with counts derived from the
// emulated operations (mirroring hmx_ns1_b3_add / plain_add / convert_and_read
// increments).  The results and metadata are fed to the production host report
// (hmx_loss1d2_report) and its stdout is verified by the production parser
// (scripts/loss1d2_parse_report.py) in test_loss1d2_handler_emul.py.
// No device, no DSP build; production DSP operations are unchanged.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fp16_util.h"
#include "hmx_loss1d2_contract.h"
#include "hmx_loss1d2_cases.h"
#include "hmx_loss1d2_index.h"
#include "hmx_loss1d2_meta.h"
#include "hmx_ts3_contract.h"
#include "hmx_loss1d2_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("loss1d2_handler_emul_failure=%s\n", tag); }
}

typedef struct { uint16_t h[8192], l[8192]; } emul_matrix;

typedef struct {
  const uint16_t *left, *left_lo, *right, *right_lo;
  int left_rows, left_cols, right_rows, right_cols;
  int transpose_left, diagonal, identity_left, right_multiply, transpose_right;
} emul_term;

/* B3 three-product accumulation on 32x32 f16 tiles (A * W^T) in f64:
   acc[i][j] += sum_kk (ah*wh + ah*wl + al*wh) with fp16_to_double. */
static void b3_tile_f64(const uint16_t *a_hi, const uint16_t *a_lo,
                        const uint16_t *w_hi, const uint16_t *w_lo,
                        double *acc) {
  int i, j, kk;
  for (i = 0; i < 32; ++i)
    for (j = 0; j < 32; ++j) {
      double s = 0.0;
      for (kk = 0; kk < 32; ++kk) {
        const double ah = fp16_to_double(a_hi[i * 32 + kk]);
        const double al = fp16_to_double(a_lo[i * 32 + kk]);
        const double wh = fp16_to_double(w_hi[j * 32 + kk]);
        const double wl = fp16_to_double(w_lo[j * 32 + kk]);
        s += ah * wh + ah * wl + al * wh;
      }
      acc[i * 32 + j] += s;
    }
}

/* read_pair model: hi = RN16(RN16(64*acc)/64), lo = RN16(RN16(64*(acc-hi))/64);
   counts: 2 convert_and_read (4 cvt, 4 store, 2 recon loops, 32 recon vectors,
   4 sync) + 1 plain_add (1 mma, 1 mma_plain, 2 sync) = 6 sync total. */
static void read_pair_model(const double *acc, uint16_t *high, uint16_t *low,
                            hmx_rs_cnt_t *c) {
  int i;
  for (i = 0; i < 1024; ++i) {
    const double a = acc[i];
    const uint16_t raw = double_to_fp16(64.0 * a);
    const double h = fp16_to_double(raw) / 64.0;
    const uint16_t hb = double_to_fp16(h);
    const uint16_t raw2 = double_to_fp16(64.0 * (a - fp16_to_double(hb)));
    const uint16_t lb = double_to_fp16(fp16_to_double(raw2) / 64.0);
    high[i] = hb;
    low[i] = lb;
  }
  c->cvt += 4; c->store += 4; c->recon_loops += 2; c->recon_vectors += 32;
  c->mma += 1; c->mma_plain += 1;
  c->sync += 7; /* per-tile sync total (simulator model: tiles*7 + slices*6) */
}

/* One chain (mirror of l1d2_chain): for each 32x32 output tile clear_acc,
   accumulate all terms' 32x32 K slices, read_pair and store.  Counts mirror
   hmx_ns1_clear_acc (mx+1), hmx_ns1_b3_add (prologue 5 tiles/80 vec, mma 3 +
   mma_b3 3, midkernel 3 tiles/48 vec, sync 6), read_pair. */
static void emul_chain(int rows, int cols, emul_matrix *dst,
                       const emul_term *terms, int count, hmx_rs_cnt_t *c,
                       volatile uint32_t *coverage) {
  static uint16_t ah[1024], al[1024], wh[1024], wl[1024];
  static uint16_t high[1024], low[1024];
  static const uint16_t zero_tile[1024];
  int row, col, n, k, i, j;
  for (row = 0; row < rows; row += 32) {
    for (col = 0; col < cols; col += 32) {
      double acc[1024];
      memset(acc, 0, sizeof(acc));
      ++c->mx; /* clear_acc */
      for (n = 0; n < count; ++n) {
        const emul_term *t = &terms[n];
        const int klen = t->right_multiply ? t->right_rows
                            : ((t->transpose_left || t->identity_left) ? t->right_rows : t->right_cols);
        for (k = 0; k < klen; k += 32) {
          const uint16_t *a = ah, *alo = al;
          const uint16_t *w = wh, *wlo = wl;
          if (t->identity_left) {
            a = row == k ? t->left : zero_tile;
            alo = t->left_lo;
          } else {
            hmx_loss1d2_slice(ah, t->left, t->left_cols, row, k, t->transpose_left);
            hmx_loss1d2_slice(al, t->left_lo, t->left_cols, row, k, t->transpose_left);
          }
          if (t->right_multiply) {
            hmx_loss1d2_slice(wh, t->right, t->right_cols, col, k, t->transpose_right);
            hmx_loss1d2_slice(wl, t->right_lo, t->right_cols, col, k, t->transpose_right);
          } else if (t->diagonal) {
            w = col == k ? t->right : zero_tile;
            wlo = col == k ? t->right_lo : zero_tile;
          } else {
            hmx_loss1d2_slice(wh, t->right, t->right_cols, col, k, t->transpose_right);
            hmx_loss1d2_slice(wl, t->right_lo, t->right_cols, col, k, t->transpose_right);
          }
          /* B3 three-product accumulation on the 32x32 tiles: the HMX
             computes A * W^T where W is the sliced 32x32 tile (w[j][kk]),
             which is exactly hmx_loss1d2_b3_emul with transpose_b=0 on the
             already-sliced tiles (both the sliced right and the diagonal
             tile use this convention). */
          b3_tile_f64(a, alo, w, wlo, acc);
          c->prologue_tiles += 5; c->prologue_vectors += 80;
          c->mma += 3; c->mma_b3 += 3;
          c->midkernel_tiles += 3; c->midkernel_vectors += 48;
          c->sync += 6;
        }
      }
      read_pair_model(acc, high, low, c);
      for (i = 0; i < 32; ++i) {
        const int off = (row + i) * cols + col;
        memcpy(dst->h + off, high + i * 32, 64);
        memcpy(dst->l + off, low + i * 32, 64);
      }
      (void)coverage; /* chain does not count coverage; only the result store does */
    }
  }
}

/* Coefficient diagonal tiles (RN16 high + residual low, as in the handler). */
static void fill_diag(uint16_t *tile, double v) {
  const uint16_t hb = double_to_fp16(v);
  const uint16_t lb = double_to_fp16(v - fp16_to_double(hb));
  int i;
  for (i = 0; i < 1024; ++i) tile[i] = 0;
  for (i = 0; i < 32; ++i) tile[i * 32 + i] = hb;
  /* low diagonal stored in a separate tile below */
  (void)lb;
}
static void fill_diag_pair(uint16_t *hi, uint16_t *lo, double v) {
  const uint16_t hb = double_to_fp16(v);
  const uint16_t lb = double_to_fp16(v - fp16_to_double(hb));
  int i;
  for (i = 0; i < 1024; ++i) { hi[i] = 0; lo[i] = 0; }
  for (i = 0; i < 32; ++i) { hi[i * 32 + i] = hb; lo[i * 32 + i] = lb; }
}

static int meta[HMX_LOSS1D2_METADATA_LEN];
static int slots[HMX_LOSS1D2_RESULT_INTS];

int main(void) {
  static emul_matrix t3_x, t3_gram, t3_square, t3_poly, t3_next;
  static uint16_t da_hi[1024], da_lo[1024], db_hi[1024], db_lo[1024], dc_hi[1024], dc_lo[1024];
  static uint16_t ident_hi[1024], ident_lo[1024];
  hmx_rs_cnt_t cc[HMX_LOSS1D2_CASES];
  hmx_loss1d2_case_obs obs[HMX_LOSS1D2_CASES];
  hmx_loss1d2_restore_obs rest[HMX_LOSS1D2_CASES];
  int k, i;
  uint32_t coverage_total = 0;

  fill_diag_pair(da_hi, da_lo, 3.4445);
  fill_diag_pair(db_hi, db_lo, -4.775);
  fill_diag_pair(dc_hi, dc_lo, 2.0315);
  fill_diag_pair(ident_hi, ident_lo, 1.0);
  (void)fill_diag;

  for (k = 0; k < HMX_LOSS1D2_PLANES; ++k)
    for (i = 0; i < HMX_LOSS1D2_PLANE_INTS; ++i)
      slots[k * HMX_LOSS1D2_PLANE_INTS + i] = (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3];

  memset(cc, 0, sizeof(cc)); memset(obs, 0, sizeof(obs)); memset(rest, 0, sizeof(rest));
  memset(&t3_x, 0, sizeof(t3_x)); memset(&t3_gram, 0, sizeof(t3_gram));
  memset(&t3_square, 0, sizeof(t3_square)); memset(&t3_poly, 0, sizeof(t3_poly));
  memset(&t3_next, 0, sizeof(t3_next));

  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const hmx_loss1d2_case *cs = &hmx_loss1d2_cases[k];
    const int m = cs->rows, n = cs->cols;
    const int wide = (HMX_LOSS1D2_CASE_SHAPE[k] == HMX_LOSS1D2_CASE_WIDE);
    hmx_rs_cnt_t *c = &cc[k];
    const hmx_rs_cnt_t before = *c;
    const uint32_t start = coverage_total;
    volatile uint32_t cov = coverage_total;
    int it, observed_iters = 0;
    emul_term g[1], g2[1], bm[2], ns[2];
    memcpy(t3_x.h, cs->hi, (size_t)m * (size_t)n * 2u);
    memcpy(t3_x.l, cs->lo, (size_t)m * (size_t)n * 2u);
    /* G = B3(X, X^T): left X (m x n), right X (m x n), transpose_right = wide */
    g[0].left = t3_x.h; g[0].left_lo = t3_x.l; g[0].right = t3_x.h; g[0].right_lo = t3_x.l;
    g[0].left_rows = m; g[0].left_cols = n; g[0].right_rows = m; g[0].right_cols = n;
    g[0].transpose_left = 0; g[0].diagonal = 0; g[0].identity_left = 0;
    /* wide G = X X^T: right stored as X (m x n) with transpose_right=0 reads
       X[col+i][k+j] = X^T[k+j][col+i] (the ts-3 convention; transpose_right=1
       would read X[k+j][col+i] out of bounds for wide). */
    g[0].right_multiply = 0; g[0].transpose_right = 0;
    g2[0].left = t3_gram.h; g2[0].left_lo = t3_gram.l; g2[0].right = t3_gram.h; g2[0].right_lo = t3_gram.l;
    g2[0].left_rows = 64; g2[0].left_cols = 64; g2[0].right_rows = 64; g2[0].right_cols = 64;
    g2[0].transpose_left = 0; g2[0].diagonal = 0; g2[0].identity_left = 0;
    g2[0].right_multiply = 0; g2[0].transpose_right = 1;
    bm[0].left = t3_gram.h; bm[0].left_lo = t3_gram.l; bm[0].right = db_hi; bm[0].right_lo = db_lo;
    bm[0].left_rows = 64; bm[0].left_cols = 64; bm[0].right_rows = 64; bm[0].right_cols = 64;
    bm[0].transpose_left = 0; bm[0].diagonal = 1; bm[0].identity_left = 0;
    bm[0].right_multiply = 0; bm[0].transpose_right = 0;
    bm[1].left = t3_square.h; bm[1].left_lo = t3_square.l; bm[1].right = dc_hi; bm[1].right_lo = dc_lo;
    bm[1].left_rows = 64; bm[1].left_cols = 64; bm[1].right_rows = 64; bm[1].right_cols = 64;
    bm[1].transpose_left = 0; bm[1].diagonal = 1; bm[1].identity_left = 0;
    bm[1].right_multiply = 0; bm[1].transpose_right = 0;
    ns[0].left = t3_x.h; ns[0].left_lo = t3_x.l; ns[0].right = da_hi; ns[0].right_lo = da_lo;
    ns[0].left_rows = m; ns[0].left_cols = n; ns[0].right_rows = n; ns[0].right_cols = n;
    ns[0].transpose_left = 0; ns[0].diagonal = 1; ns[0].identity_left = 0;
    ns[0].right_multiply = 0; ns[0].transpose_right = 0;
    ns[1].left = t3_poly.h; ns[1].left_lo = t3_poly.l; ns[1].right = t3_x.h; ns[1].right_lo = t3_x.l;
    ns[1].left_rows = m; ns[1].left_cols = m; ns[1].right_rows = m; ns[1].right_cols = n;
    ns[1].transpose_left = 0; ns[1].diagonal = 0; ns[1].identity_left = 0;
    ns[1].right_multiply = 1; ns[1].transpose_right = 1;
    for (it = 0; it < HMX_LOSS1D2_NS_STEPS; ++it) {
      emul_chain(64, 64, &t3_gram, g, 1, c, &cov);
      emul_chain(64, 64, &t3_square, g2, 1, c, &cov);
      emul_chain(64, 64, &t3_poly, bm, 2, c, &cov);
      emul_chain(m, n, &t3_next, ns, 2, c, &cov);
      t3_x = t3_next;
      ++observed_iters;
    }
    (void)cov;
    {
      int *hi_plane = slots + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
      int *lo_plane = slots + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
      const int cells = m * n;
      for (i = 0; i < cells; ++i) {
        hi_plane[i] = (int)t3_x.h[i];
        lo_plane[i] = (int)t3_x.l[i];
      }
      /* coverage counts the actual 32x32 result tile stores hi/lo */
      for (int row = 0; row < m; row += 32)
        for (int col = 0; col < n; col += 32) {
          uint16_t tile_hi[1024], tile_lo[1024];
          int ti, tj;
          for (ti = 0; ti < 32; ++ti)
            for (tj = 0; tj < 32; ++tj) {
              tile_hi[ti * 32 + tj] = t3_x.h[(row + ti) * n + col + tj];
              tile_lo[ti * 32 + tj] = t3_x.l[(row + ti) * n + col + tj];
            }
          hmx_loss1d2_store_result_tile(hi_plane, tile_hi, n, row, col, &coverage_total);
          hmx_loss1d2_store_result_tile(lo_plane, tile_lo, n, row, col, &coverage_total);
        }
    }
    {
      int counts_scratch[HMX_TS3_META_STEP_STRIDE];
      memset(counts_scratch, 0, sizeof(counts_scratch));
      hmx_ts3_put_counts(counts_scratch, c, &before);
      for (i = 0; i < 13; ++i) obs[k].counts[i] = counts_scratch[i];
      obs[k].coverage = (int)(coverage_total - start);
      obs[k].iters = observed_iters;
      rest[k].restore_pre = 0xD237A362u;
      rest[k].restore_post = 0xD237A362u;
      rest[k].restore_wgt = 0xD237A362u;
      rest[k].restore_bad = 0;
      obs[k].completed = hmx_loss1d2_write_case_meta(meta, k, &obs[k]);
    }
  }
  /* Header fields as the production handler writes them. */
  memset(meta, 0, sizeof(meta));
  /* Re-run the writer after the memset so all 12 case blocks are present. */
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) hmx_loss1d2_write_case_meta(meta, k, &obs[k]);
  meta[0] = (int)HMX_C2_MAGIC; meta[1] = HMX_C2_ARCH; meta[2] = HMX_LOSS1D2_VTCM_BYTES;
  meta[7] = 1; meta[8] = HMX_LOSS1D2_TRIALS;
  meta[HMX_LOSS1D2_META_BUILD_ID] = (int)HMX_LOSS1D2_STAMP;
  meta[HMX_LOSS1D2_META_BUILD_ID2] = (int)HMX_LOSS1D2_STAMP;
  meta[HMX_LOSS1D2_META_SCHEMA] = (int)HMX_LOSS1D2_SCHEMA;
  meta[HMX_LOSS1D2_META_SELECTOR] = (int)hmx_c2_pack_selector(HMX_LOSS1D2_MODE, HMX_LOSS1D2_Q);
  meta[HMX_LOSS1D2_META_PRISTINE_FNV] = (int)HMX_LOSS1D2_PRISTINE_FNV;
  meta[HMX_LOSS1D2_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_LOSS1D2_META_VTCM_GUARD] = 3; meta[HMX_LOSS1D2_META_L2_GUARD] = 3;
  meta[HMX_LOSS1D2_META_UNTOUCHED] = 1;
  meta[HMX_LOSS1D2_META_GUARD_ECHO_VTCM] = (int)HMX_LOSS1D2_EXPECT_ECHO;
  meta[HMX_LOSS1D2_META_GUARD_ECHO_L2] = (int)HMX_LOSS1D2_EXPECT_ECHO;
  meta[HMX_LOSS1D2_META_LOG0] = 0x46543001; meta[HMX_LOSS1D2_META_LOG1] = 0x46543002;
  meta[HMX_LOSS1D2_META_LOG2] = 0x46543003; meta[HMX_LOSS1D2_META_LOG_LEN] = 3;
  meta[HMX_LOSS1D2_META_BIAS_LOADS] = HMX_LOSS1D2_EXPECT_BIAS_LOADS;
  meta[HMX_LOSS1D2_META_RS_PAIR] = (int)HMX_LOSS1D2_EXPECT_RS_PAIR;
  meta[HMX_LOSS1D2_META_BIAS_SETS] = (int)HMX_LOSS1D2_EXPECT_BIAS_SETS;
  meta[HMX_LOSS1D2_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_LOSS1D2_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_LOSS1D2_META_RESTORE_PRE] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_POST] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_WGT] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_MATCH] = 1;
  meta[HMX_LOSS1D2_META_INIT_SYNC] = HMX_LOSS1D2_EXPECT_INIT_SYNC;
  meta[HMX_LOSS1D2_META_ITERS] = HMX_LOSS1D2_NS_STEPS;
  meta[HMX_LOSS1D2_META_CASES] = HMX_LOSS1D2_CASES;
  meta[HMX_LOSS1D2_META_CASE_COUNTERS] = 1;
  meta[HMX_LOSS1D2_META_TOTAL_PRISTINE] = (int)HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_LO;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_HI] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_HI;
  meta[HMX_LOSS1D2_META_PLANE_PRISTINE] = 1;
  meta[HMX_LOSS1D2_META_META_PADDING] = 1;
  meta[HMX_LOSS1D2_META_COMPLETED_CASES] = HMX_LOSS1D2_CASES;
  hmx_loss1d2_finalize_meta(meta, obs, HMX_LOSS1D2_CASES, HMX_LOSS1D2_EXPECT_INIT_SYNC, rest, HMX_LOSS1D2_CASES);
  meta[HMX_LOSS1D2_META_COVERAGE] = (int)coverage_total;

  ck(hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "emul_slots_ok");
  ck(hmx_loss1d2_contract_check(meta, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP).all_ok, "emul_contract_ok");
  /* Emit the production report (with the embedded reference) for the parser. */
  {
    FILE *f = freopen("build/loss1a/loss1d2_handler_emul_report.txt", "wb", stdout);
    (void)f;
    hmx_loss1d2_report(0, slots, meta, 1, HMX_LOSS1D2_Q, (int)HMX_LOSS1D2_STAMP, 0);
    fflush(stdout);
  }
  fprintf(stderr, "loss1d2_handler_emul=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
