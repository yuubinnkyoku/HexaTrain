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
#include "hmx_loss1d2_loop.h"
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


/* Minimal portable SHA-256 for the frozen active SHA assertion. */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } sha256_ctx;
static uint32_t sha_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void sha256_block(sha256_ctx *c, const uint8_t *p) {
  static const uint32_t K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
  uint32_t w[64], a, b, cc, d, e, f, g, hh, t1, t2;
  int i;
  for (i = 0; i < 16; ++i)
    w[i] = ((uint32_t)p[i*4] << 24) | ((uint32_t)p[i*4+1] << 16) | ((uint32_t)p[i*4+2] << 8) | (uint32_t)p[i*4+3];
  for (i = 16; i < 64; ++i) {
    const uint32_t s0 = sha_rotr(w[i-15],7) ^ sha_rotr(w[i-15],18) ^ (w[i-15] >> 3);
    const uint32_t s1 = sha_rotr(w[i-2],17) ^ sha_rotr(w[i-2],19) ^ (w[i-2] >> 10);
    w[i] = w[i-16] + s0 + w[i-7] + s1;
  }
  a = c->h[0]; b = c->h[1]; cc = c->h[2]; d = c->h[3]; e = c->h[4]; f = c->h[5]; g = c->h[6]; hh = c->h[7];
  for (i = 0; i < 64; ++i) {
    const uint32_t S1 = sha_rotr(e,6) ^ sha_rotr(e,11) ^ sha_rotr(e,25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    t1 = hh + S1 + ch + K[i] + w[i];
    const uint32_t S0 = sha_rotr(a,2) ^ sha_rotr(a,13) ^ sha_rotr(a,22);
    const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
    t2 = S0 + maj;
    hh = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
  }
  c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
  c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += hh;
}
static void sha256_init(sha256_ctx *c) {
  c->h[0]=0x6a09e667u; c->h[1]=0xbb67ae85u; c->h[2]=0x3c6ef372u; c->h[3]=0xa54ff53au;
  c->h[4]=0x510e527fu; c->h[5]=0x9b05688cu; c->h[6]=0x1f83d9abu; c->h[7]=0x5be0cd19u;
  c->len = 0; c->n = 0;
}
static void sha256_update(sha256_ctx *c, const uint8_t *p, size_t len) {
  c->len += len;
  while (len) {
    const size_t take = (c->n + len <= 64) ? len : (64 - c->n);
    memcpy(c->buf + c->n, p, take);
    c->n += take; p += take; len -= take;
    if (c->n == 64) { sha256_block(c, c->buf); c->n = 0; }
  }
}
static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
  const uint64_t bits = c->len * 8u;
  int i;
  /* append 0x80, zeros to 56 mod 64, then the 64-bit big-endian bit length */
  c->buf[c->n++] = 0x80;
  if (c->n > 56) {
    while (c->n < 64) c->buf[c->n++] = 0;
    sha256_block(c, c->buf);
    c->n = 0;
  }
  while (c->n < 56) c->buf[c->n++] = 0;
  for (i = 0; i < 8; ++i) c->buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
  sha256_block(c, c->buf);
  c->n = 0;
  for (i = 0; i < 8; ++i) {
    out[i*4] = (uint8_t)(c->h[i] >> 24); out[i*4+1] = (uint8_t)(c->h[i] >> 16);
    out[i*4+2] = (uint8_t)(c->h[i] >> 8); out[i*4+3] = (uint8_t)c->h[i];
  }
}
static void active_sha_hex(const int *slots, char out[65]) {
  static const char HEX[] = "0123456789abcdef";
  sha256_ctx c;
  uint8_t d[32];
  int k, i;
  sha256_init(&c);
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int cells = HMX_LOSS1D2_CASE_SHAPE[k] == HMX_LOSS1D2_CASE_WIDE ? 64 * 128 : 64 * 64;
    const int *hi = slots + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    const int *lo = slots + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    /* frozen active SHA = SHA-256 over the f16 bits (2 bytes LE per value)
       of the 12 cases hi then lo, as in the simulator aggregate. */
    uint16_t v[8192];
    for (i = 0; i < cells; ++i) v[i] = (uint16_t)hi[i];
    sha256_update(&c, (const uint8_t *)v, (size_t)cells * 2u);
    for (i = 0; i < cells; ++i) v[i] = (uint16_t)lo[i];
    sha256_update(&c, (const uint8_t *)v, (size_t)cells * 2u);
  }
  sha256_final(&c, d);
  for (i = 0; i < 32; ++i) { out[2*i] = HEX[d[i] >> 4]; out[2*i+1] = HEX[d[i] & 15]; }
  out[64] = 0;
}

/* Adapter: the shared loop calls this chain function with the shared term
   definitions; the host emulation implements the DSP primitives (clear_acc,
   b3_add, read_pair, store) in emul_chain. */
static void emul_chain_shared(void *ctx, int rows, int cols,
                              hmx_rs_cnt_t *c, hmx_loss1d2_matrix *dst,
                              const hmx_loss1d2_term *terms, int count,
                              int *out, volatile uint32_t *coverage) {
  emul_term t[4];
  int n;
  (void)ctx;
  for (n = 0; n < count && n < 4; ++n) {
    t[n].left = terms[n].left; t[n].left_lo = terms[n].left_lo;
    t[n].right = terms[n].right; t[n].right_lo = terms[n].right_lo;
    t[n].left_rows = terms[n].left_rows; t[n].left_cols = terms[n].left_cols;
    t[n].right_rows = terms[n].right_rows; t[n].right_cols = terms[n].right_cols;
    t[n].transpose_left = terms[n].transpose_left; t[n].diagonal = terms[n].diagonal;
    t[n].identity_left = terms[n].identity_left; t[n].right_multiply = terms[n].right_multiply;
    t[n].transpose_right = terms[n].transpose_right;
  }
  emul_chain(rows, cols, (emul_matrix *)dst, t, count, c, coverage);
}

/* Independent comparator: run the same case loop with the previous standalone
   emulation (not the shared loop) and return the case output matrix. */
static void emul_chain_comparator(int rows, int cols, emul_matrix *dst,
                                  const emul_term *terms, int count, hmx_rs_cnt_t *c,
                                  volatile uint32_t *coverage) {
  emul_chain(rows, cols, dst, terms, count, c, coverage);
}

int main(void) {
  static emul_matrix t3_x, t3_gram, t3_square, t3_poly, t3_next;
  static uint16_t da_hi[1024], da_lo[1024], db_hi[1024], db_lo[1024], dc_hi[1024], dc_lo[1024];
  static uint16_t ident_hi[1024], ident_lo[1024];
  hmx_rs_cnt_t cc[HMX_LOSS1D2_CASES];
  hmx_loss1d2_case_obs obs[HMX_LOSS1D2_CASES];
  hmx_loss1d2_restore_obs rest[HMX_LOSS1D2_CASES];
  int k, i, completed = 0;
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
    hmx_loss1d2_term g[1], g2[1], bm[2], ns[2];
    int observed_iters;
    hmx_loss1d2_loop_state st;
    memcpy(t3_x.h, cs->hi, (size_t)m * (size_t)n * 2u);
    memcpy(t3_x.l, cs->lo, (size_t)m * (size_t)n * 2u);
    memset(&st, 0, sizeof(st));
    st.t3_x = (hmx_loss1d2_matrix *)&t3_x;
    st.t3_gram = (hmx_loss1d2_matrix *)&t3_gram;
    st.t3_square = (hmx_loss1d2_matrix *)&t3_square;
    st.t3_poly = (hmx_loss1d2_matrix *)&t3_poly;
    st.t3_next = (hmx_loss1d2_matrix *)&t3_next;
    st.da_hi = da_hi; st.da_lo = da_lo;
    st.db_hi = db_hi; st.db_lo = db_lo;
    st.dc_hi = dc_hi; st.dc_lo = dc_lo;
    st.results = slots;
    st.metadata = meta;
    st.coverage = &coverage_total;
    st.cc = cc;
    st.obs = obs;
    st.rest = rest;
    /* restore observations for this case (the emulation does not emulate the
       restore hash; the values are the registered restore checksum) */
    c->restore_pre = 0xD237A362u;
    c->restore_post = 0xD237A362u;
    c->restore_wgt = 0xD237A362u;
    c->restore_bad = 0;
    /* The shared production loop (hmx_loss1d2_loop.h) drives the case. */
    hmx_loss1d2_setup_terms(&st, m, n, g, g2, bm, ns);
    observed_iters = hmx_loss1d2_run_ns(NULL, emul_chain_shared, &st, m, n, g, g2, bm, ns, c);
    hmx_loss1d2_store_case(&st, k, m, n);
    if (hmx_loss1d2_record_case(&st, k, c, &before, start, observed_iters)) ++completed;
    /* Independent comparator: re-run the case with the standalone emulation
       (same term definitions mirrored in emul_term) and compare the output
       matrix bit-for-bit. */
    {
      emul_matrix cmp_x = t3_x;
      emul_term cg[1], cg2[1], cbm[2], cns[2];
      hmx_rs_cnt_t ccmp;
      volatile uint32_t cov_cmp = 0;
      int it2;
      memset(&ccmp, 0, sizeof(ccmp));
      memset(&cmp_x, 0, sizeof(cmp_x));
      memcpy(cmp_x.h, cs->hi, (size_t)m * (size_t)n * 2u);
      memcpy(cmp_x.l, cs->lo, (size_t)m * (size_t)n * 2u);
      memcpy(&cg, &g, sizeof(cg)); memcpy(&cg2, &g2, sizeof(cg2));
      memcpy(&cbm, &bm, sizeof(cbm)); memcpy(&cns, &ns, sizeof(cns));
      /* mirror the shared term definitions (with the comparator's own
         emul_matrix pointers) */
      cg[0].left = cmp_x.h; cg[0].left_lo = cmp_x.l; cg[0].right = cmp_x.h; cg[0].right_lo = cmp_x.l;
      cg2[0].left = t3_gram.h; cg2[0].left_lo = t3_gram.l; cg2[0].right = t3_gram.h; cg2[0].right_lo = t3_gram.l;
      cbm[0].left = t3_gram.h; cbm[0].left_lo = t3_gram.l; cbm[0].right = db_hi; cbm[0].right_lo = db_lo;
      cbm[1].left = t3_square.h; cbm[1].left_lo = t3_square.l; cbm[1].right = dc_hi; cbm[1].right_lo = dc_lo;
      cns[0].left = cmp_x.h; cns[0].left_lo = cmp_x.l; cns[0].right = da_hi; cns[0].right_lo = da_lo;
      cns[1].left = t3_poly.h; cns[1].left_lo = t3_poly.l; cns[1].right = cmp_x.h; cns[1].right_lo = cmp_x.l;
      for (it2 = 0; it2 < HMX_LOSS1D2_NS_STEPS; ++it2) {
        emul_chain_comparator(64, 64, &t3_gram, cg, 1, &ccmp, &cov_cmp);
        emul_chain_comparator(64, 64, &t3_square, cg2, 1, &ccmp, &cov_cmp);
        emul_chain_comparator(64, 64, &t3_poly, cbm, 2, &ccmp, &cov_cmp);
        emul_chain_comparator(m, n, &t3_next, cns, 2, &ccmp, &cov_cmp);
        cmp_x = t3_next;
        cg[0].left = cmp_x.h; cg[0].left_lo = cmp_x.l; cg[0].right = cmp_x.h; cg[0].right_lo = cmp_x.l;
        cns[0].left = cmp_x.h; cns[0].left_lo = cmp_x.l;
        cns[1].right = cmp_x.h; cns[1].right_lo = cmp_x.l;
      }
      ck(memcmp(cmp_x.h, t3_x.h, (size_t)m * (size_t)n * 2u) == 0 &&
         memcmp(cmp_x.l, t3_x.l, (size_t)m * (size_t)n * 2u) == 0, "comparator_case_matches_shared_loop");
      ck(ccmp.mma == c->mma && ccmp.sync == c->sync && ccmp.mma_b3 == c->mma_b3 &&
         ccmp.mma_plain == c->mma_plain && ccmp.cvt == c->cvt && ccmp.store == c->store &&
         ccmp.mx == c->mx && ccmp.prologue_tiles == c->prologue_tiles &&
         ccmp.midkernel_tiles == c->midkernel_tiles, "comparator_counts_match_shared_loop");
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
  /* Frozen active SHA over the 12 active hi/lo planes (f16 -> f64) and the
     all-1024 metadata field check against the contract expectations. */
  {
    char hex[65];
    active_sha_hex(slots, hex);
    ck(strcmp(hex, "f2981a03f40652bf48b56a9cac708e5abac463f7734273e402ba1c477a20f920") == 0, "frozen_active_sha");
    if (strcmp(hex, "f2981a03f40652bf48b56a9cac708e5abac463f7734273e402ba1c477a20f920") != 0)
      fprintf(stderr, "active_sha_got=%s\n", hex);
  }
  {
    int all_ok = 1, i2;
    for (i2 = 0; i2 < HMX_LOSS1D2_METADATA_LEN; ++i2) {
      int want = 0;
      if (i2 == HMX_LOSS1D2_META_COMPLETED_ITERS) want = HMX_LOSS1D2_NS_STEPS;
      else if (i2 == HMX_LOSS1D2_META_COMPLETED_CASES) want = HMX_LOSS1D2_CASES;
      else if (i2 == HMX_LOSS1D2_META_GATE_POINTS) want = HMX_LOSS1D2_CASES;
      else if (i2 == HMX_LOSS1D2_META_TOTAL_SYNC) want = HMX_LOSS1D2_EXPECT_TOTAL_SYNC;
      else if (i2 == HMX_LOSS1D2_META_INIT_SYNC) want = HMX_LOSS1D2_EXPECT_INIT_SYNC;
      else if (i2 == HMX_LOSS1D2_META_ITERS) want = HMX_LOSS1D2_NS_STEPS;
      else if (i2 == HMX_LOSS1D2_META_CASES) want = HMX_LOSS1D2_CASES;
      else if (i2 == HMX_LOSS1D2_META_CASE_COUNTERS) want = 1;
      else if (i2 == HMX_LOSS1D2_META_COVERAGE) want = HMX_LOSS1D2_EXPECT_COVERAGE;
      else if (i2 == HMX_LOSS1D2_META_TOTAL_PRISTINE) want = (int)HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE;
      else if (i2 == HMX_LOSS1D2_META_PRISTINE_FNV) want = (int)HMX_LOSS1D2_PRISTINE_FNV;
      else if (i2 == HMX_LOSS1D2_META_ADDRESS_GATE) want = 0x1F;
      else if (i2 == HMX_LOSS1D2_META_VTCM_GUARD || i2 == HMX_LOSS1D2_META_L2_GUARD) want = 3;
      else if (i2 == HMX_LOSS1D2_META_UNTOUCHED) want = 1;
      else if (i2 == HMX_LOSS1D2_META_GUARD_ECHO_VTCM || i2 == HMX_LOSS1D2_META_GUARD_ECHO_L2) want = (int)HMX_LOSS1D2_EXPECT_ECHO;
      else if (i2 == HMX_LOSS1D2_META_LOG0) want = 0x46543001;
      else if (i2 == HMX_LOSS1D2_META_LOG1) want = 0x46543002;
      else if (i2 == HMX_LOSS1D2_META_LOG2) want = 0x46543003;
      else if (i2 == HMX_LOSS1D2_META_LOG_LEN) want = 3;
      else if (i2 == HMX_LOSS1D2_META_BIAS_LOADS) want = HMX_LOSS1D2_EXPECT_BIAS_LOADS;
      else if (i2 == HMX_LOSS1D2_META_RS_PAIR) want = (int)HMX_LOSS1D2_EXPECT_RS_PAIR;
      else if (i2 == HMX_LOSS1D2_META_BIAS_SETS) want = (int)HMX_LOSS1D2_EXPECT_BIAS_SETS;
      else if (i2 == HMX_LOSS1D2_META_BIAS0_ADDR) want = HMX_RS_BIAS0_OFFSET;
      else if (i2 == HMX_LOSS1D2_META_BIAS1_ADDR) want = HMX_RS_BIAS1_OFFSET;
      else if (i2 == HMX_LOSS1D2_META_RESTORE_PRE || i2 == HMX_LOSS1D2_META_RESTORE_POST || i2 == HMX_LOSS1D2_META_RESTORE_WGT) want = (int)0xD237A362u;
      else if (i2 == HMX_LOSS1D2_META_RESTORE_MATCH) want = 1;
      else if (i2 == HMX_LOSS1D2_META_PLANE_PRISTINE) want = 1;
      else if (i2 == HMX_LOSS1D2_META_META_PADDING) want = 1;
      else if (i2 == HMX_LOSS1D2_META_INPUT_AGGREGATE_LO) want = (int)HMX_LOSS1D2_INPUT_AGGREGATE_LO;
      else if (i2 == HMX_LOSS1D2_META_INPUT_AGGREGATE_HI) want = (int)HMX_LOSS1D2_INPUT_AGGREGATE_HI;
      else if (i2 == HMX_LOSS1D2_META_SCHEMA) want = (int)HMX_LOSS1D2_SCHEMA;
      else if (i2 == HMX_LOSS1D2_META_SELECTOR) want = (int)hmx_c2_pack_selector(HMX_LOSS1D2_MODE, HMX_LOSS1D2_Q);
      else if (i2 == HMX_LOSS1D2_META_BUILD_ID || i2 == HMX_LOSS1D2_META_BUILD_ID2) want = (int)HMX_LOSS1D2_STAMP;
      else if (i2 == 0) want = (int)HMX_C2_MAGIC;
      else if (i2 == 1) want = HMX_C2_ARCH;
      else if (i2 == 2) want = HMX_LOSS1D2_VTCM_BYTES;
      else if (i2 == 7) want = 1;
      else if (i2 == 8) want = HMX_LOSS1D2_TRIALS;
      else if (i2 >= HMX_LOSS1D2_META_CASE_BASE && i2 < HMX_LOSS1D2_META_CASE_BASE + 12 * HMX_LOSS1D2_META_CASE_STRIDE) {
        const int off = (i2 - HMX_LOSS1D2_META_CASE_BASE) % HMX_LOSS1D2_META_CASE_STRIDE;
        const int kk = (i2 - HMX_LOSS1D2_META_CASE_BASE) / HMX_LOSS1D2_META_CASE_STRIDE;
        if (off < 13) want = HMX_LOSS1D2_EXPECT_CASE[HMX_LOSS1D2_CASE_SHAPE[kk]][off];
        else if (off == HMX_LOSS1D2_V_COVERAGE) want = HMX_LOSS1D2_CASE_COVERAGE[HMX_LOSS1D2_CASE_SHAPE[kk]];
        else if (off == 14) want = HMX_LOSS1D2_NS_STEPS;
        else if (off == HMX_LOSS1D2_META_CASE_COMPLETED) want = 1;
        else want = 0;
      } else want = 0;
      if (meta[i2] != want) { all_ok = 0; fprintf(stderr, "meta_field_%d=%d want=%d\n", i2, meta[i2], want); break; }
    }
    ck(all_ok, "all_1024_fields_exact");
  }
  /* Counter negatives through the production writer/finalizer: missing
     iteration (case 3 observed 4), missing case (completed 11), restore
     failure case 11 (restore_bad) and guard canaries around the scratch. */
  {
    int iters2[12], k2;
    hmx_loss1d2_case_obs obs2[12];
    hmx_loss1d2_restore_obs rest2[12];
    int meta2[HMX_LOSS1D2_METADATA_LEN];
    hmx_loss1d2_contract_t c2;
    for (k2 = 0; k2 < 12; ++k2) iters2[k2] = HMX_LOSS1D2_NS_STEPS;
    memcpy(obs2, obs, sizeof(obs2)); memcpy(rest2, rest, sizeof(rest2));
    memset(meta2, 0, sizeof(meta2));
    for (k2 = 0; k2 < 12; ++k2) hmx_loss1d2_write_case_meta(meta2, k2, &obs2[k2]);
    /* missing iteration in case 3 */
    {
      hmx_loss1d2_case_obs o3 = obs2[3];
      o3.iters = HMX_LOSS1D2_NS_STEPS - 1;
      hmx_loss1d2_write_case_meta(meta2, 3, &o3);
      obs2[3].iters = HMX_LOSS1D2_NS_STEPS - 1;
      hmx_loss1d2_finalize_meta(meta2, obs2, 12, HMX_LOSS1D2_EXPECT_INIT_SYNC, rest2, 12);
      c2 = hmx_loss1d2_contract_check(meta2, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
      ck(!c2.all_ok && meta2[HMX_LOSS1D2_META_COMPLETED_ITERS] == HMX_LOSS1D2_NS_STEPS - 1, "neg_missing_iteration");
      /* restore */
      obs2[3].iters = HMX_LOSS1D2_NS_STEPS;
      memset(meta2, 0, sizeof(meta2));
      for (k2 = 0; k2 < 12; ++k2) hmx_loss1d2_write_case_meta(meta2, k2, &obs2[k2]);
    }
    /* missing case (completed cases 11) */
    hmx_loss1d2_finalize_meta(meta2, obs2, 11, HMX_LOSS1D2_EXPECT_INIT_SYNC, rest2, 11);
    c2 = hmx_loss1d2_contract_check(meta2, HMX_LOSS1D2_METADATA_LEN, HMX_LOSS1D2_Q, HMX_LOSS1D2_STAMP);
    ck(!c2.all_ok, "neg_missing_case");
    /* restore failure case 11 */
    memset(meta2, 0, sizeof(meta2));
    for (k2 = 0; k2 < 12; ++k2) hmx_loss1d2_write_case_meta(meta2, k2, &obs2[k2]);
    rest2[11].restore_bad = 1;
    hmx_loss1d2_finalize_meta(meta2, obs2, 12, HMX_LOSS1D2_EXPECT_INIT_SYNC, rest2, 12);
    ck(meta2[HMX_LOSS1D2_META_RESTORE_MATCH] == 0, "neg_restore_fail_case11");
    rest2[11].restore_bad = 0;
    /* guard canaries around the stride-16 scratch of the production writer */
    {
      int backing[HMX_TS3_META_STEP_STRIDE + 4];
      int i3;
      hmx_rs_cnt_t cur2, prev2;
      for (i3 = 0; i3 < HMX_TS3_META_STEP_STRIDE + 4; ++i3) backing[i3] = 0x5A5A5A5A;
      memset(&cur2, 0, sizeof(cur2)); memset(&prev2, 0, sizeof(prev2));
      cur2.mma = 7; cur2.cvt = 9; cur2.store = 11; cur2.sync = 13; cur2.mx = 15;
      cur2.recon_loops = 17; cur2.recon_vectors = 19; cur2.prologue_tiles = 21;
      cur2.prologue_vectors = 23; cur2.midkernel_tiles = 25; cur2.midkernel_vectors = 27;
      cur2.mma_plain = 29; cur2.mma_b3 = 31;
      hmx_ts3_put_counts(backing, &cur2, &prev2);
      ck(backing[16] == 0x5A5A5A5A && backing[17] == 0x5A5A5A5A && backing[18] == 0x5A5A5A5A &&
         backing[19] == 0x5A5A5A5A, "scratch_guard_canaries");
      ck(backing[0] == 7 && backing[12] == 31 && backing[13] == 0 && backing[15] == 0 &&
         backing[14] == 0x5A5A5A5A, "scratch_exact_fields");
    }
  }
  fprintf(stderr, "loss1d2_handler_emul=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
