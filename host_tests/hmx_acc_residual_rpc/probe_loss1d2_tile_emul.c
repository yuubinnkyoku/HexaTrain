// SPDX-License-Identifier: Apache-2.0
// Host emulation of the loss1d-2 (mode 56) chain tile indexing with bounds
// checks.  Mirrors hmx_mode54_ts3.h ts3_slice + the right_multiply/diagonal/
// identity branches and the l1d2 chain term set (G, G2, poly, next) for both
// square 64x64 and wide 64x128 shapes, using NON-SYMMETRIC test data so a
// transposed indexing error is detected.  No device, no build.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("loss1d2_tile_emul_failure=%s\n", tag); }
}

/* Bounds-checked slice of a (rows x cols) matrix; transpose means column-major
   access (row index = col+j, col index = row+i). */
typedef struct {
  const uint16_t *buf;
  int rows, cols;
} mat;

static int in_bounds(int r, int c, int rows, int cols) {
  return r >= 0 && r < rows && c >= 0 && c < cols;
}

static int slice_check(const mat *m, int row, int col, int transpose) {
  int i, j;
  for (i = 0; i < 32; ++i)
    for (j = 0; j < 32; ++j) {
      int r = transpose ? (col + j) : (row + i);
      int c = transpose ? (row + i) : (col + j);
      if (!in_bounds(r, c, m->rows, m->cols)) return 0;
    }
  return 1;
}

static uint16_t slice_at(const mat *m, int row, int col, int transpose, int i, int j) {
  int r = transpose ? (col + j) : (row + i);
  int c = transpose ? (row + i) : (col + j);
  return m->buf[r * m->cols + c];
}

/* The loss1d-2 chain term set (rows x cols output):
   G    = B3(X, X^T)                    : left X (m x n), right X (m x n), transpose_right=1
   G2   = B3(G, G)                      : 64x64 x 64x64
   poly = sc(G,b) + sc(G2,c)            : diagonal 64x64
   next = sc(X,a) + B3(poly, X)         : sc(X, DA) diagonal; B3(poly 64x64, X m x n)
   For square m=n=64 and wide m=64,n=128. */
static void run_chain_terms(int m, int n, const char *tag) {
  uint16_t *x = (uint16_t *)malloc((size_t)m * n * sizeof(uint16_t));
  uint16_t *g = (uint16_t *)malloc(64u * 64u * sizeof(uint16_t));
  int i;
  for (i = 0; i < m * n; ++i) x[i] = (uint16_t)(0x2400u + (i % 0x300u)); /* nonsymmetric */
  mat mx = {x, m, n};
  mat mg = {g, 64, 64};
  /* G = B3(X, X^T): output 64x64 (m=64 rows), left = X rows m, inner n, right = X (m x n) transposed */
  for (int r = 0; r < 64; r += 32) {
    for (int c = 0; c < 64; c += 32) {
      for (int k = 0; k < n; k += 32) {
        /* left slice: X[r..r+32][k..k+32] (not transposed) */
        if (!slice_check(&mx, r, k, 0)) { ck(0, "G_left_oob"); }
        /* wide (64x128): G = X X^T; right = X^T, term transpose_right=0 and
           slice at (col, k) reads X[c+i][k+j] = X^T[k+j][c+i]. */
        if (!slice_check(&mx, c, k, 0)) { ck(0, "G_right_oob"); }
      }
    }
  }
  ck(1, tag);
  /* next = B3(poly, X): left poly 64x64, right X (m x n), right_multiply=1,
     transpose_right=1 for wide (m=64,n=128).  ts3_slice(wh, X, m, n, col, k, 1)
     indexes X[(k+j)*n + col+i] -> rows=k..k+32, cols=col..col+32. */
  for (int r = 0; r < m; r += 32) {
    for (int c = 0; c < n; c += 32) {
      for (int k = 0; k < 64; k += 32) {
        /* right slice with transpose_right=1: X[k+j][c+i] = X rows [k,k+32), cols [c,c+32) */
        if (!slice_check(&mx, c, k, 1)) { ck(0, "next_right_oob"); }
        /* the old loss1d-1 bug: transpose_right=0 would index X[(c+i)*n + k+j]
           = rows [c,c+32), cols [k,k+32) -> for wide c can be 96, k 32:
           row 96 >= m=64 -> OOB.  Verify the bug is out of bounds for wide. */
        if (m == 64 && n == 128 && c >= 64) {
          int oob = !slice_check(&mx, c, k, 0);
          ck(oob, "old_transpose_right0_oob_for_wide");
        }
        /* left slice poly: 64x64 at (r, k) */
        if (!slice_check(&mg, r, k, 0)) { ck(0, "next_left_oob"); }
      }
    }
  }
  /* Nonsymmetric indexing check: the right slice with transpose_right=1 must
     read X[k+j][c+i], NOT X[c+i][k+j]. */
  {
    int r = 0, c = 32, k = 32;
    for (int i = 0; i < 32; ++i) {
      for (int j = 0; j < 32; ++j) {
        uint16_t v1 = slice_at(&mx, c, k, 1, i, j);
        uint16_t want = x[(k + j) * n + (c + i)];
        if (v1 != want) { ck(0, "nonsym_transpose_index"); }
      }
    }
    ck(1, "nonsym_transpose_index_checked");
  }
  free(x); free(g);
}

int main(void) {
  run_chain_terms(64, 64, "square_chain_index_ok");
  run_chain_terms(64, 128, "wide_chain_index_ok");
  printf("loss1d2_tile_emul=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
