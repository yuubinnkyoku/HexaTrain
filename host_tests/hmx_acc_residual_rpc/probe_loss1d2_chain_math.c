// SPDX-License-Identifier: Apache-2.0
// Host emulation of the loss1d-2 chain math (B3 three-product accumulation)
// using the shared indexing helper hmx_loss1d2_index.h on NON-SYMMETRIC f16
// data, for both square 64x64 and wide 64x128 terms, with bounds checks.
// Compares the emulated chain result against a direct double-precision
// reference (hi*hi + hi*lo + lo*hi) so both indexing and the B3 product set
// are exercised.  No device, no build.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hmx_loss1d2_index.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("loss1d2_chain_math_failure=%s\n", tag); }
}

static uint16_t *rand_mat(int n, uint32_t seed) {
  uint16_t *m = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
  uint32_t x = seed;
  int i;
  for (i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    /* small normal f16 values around 2^-3..2^-1 (non-symmetric). */
    m[i] = (uint16_t)(0x3000u + ((x >> 16) % 0x0800u));
  }
  return m;
}

/* Direct reference: C = A*B where A is (rows x inner) and B is (inner x cols),
   with hi/lo pairs; compares against hmx_loss1d2_b3_emul tiled result. */
static void check_b3(int rows, int inner, int cols, int transpose_a, int transpose_b,
                     const char *tag) {
  uint16_t *a_hi = rand_mat(rows * inner, 1234u + rows + inner + cols);
  uint16_t *a_lo = rand_mat(rows * inner, 5678u + rows + inner + cols);
  uint16_t *b_hi = rand_mat(inner * cols, 9012u + rows + inner + cols);
  uint16_t *b_lo = rand_mat(inner * cols, 3456u + rows + inner + cols);
  double *acc = (double *)calloc((size_t)rows * cols, sizeof(double));
  double *ref = (double *)calloc((size_t)rows * cols, sizeof(double));
  int r0, c0, i, j, k, bad = 0;
  for (r0 = 0; r0 < rows; r0 += 32)
    for (c0 = 0; c0 < cols; c0 += 32) {
      double tile[32 * 32];
      memset(tile, 0, sizeof(tile));
      hmx_loss1d2_b3_emul(a_hi, a_lo, b_hi, b_lo, rows, inner, cols,
                          transpose_a, transpose_b, tile, 32, r0, c0);
      for (i = 0; i < 32 && r0 + i < rows; ++i)
        for (j = 0; j < 32 && c0 + j < cols; ++j)
          acc[(r0 + i) * cols + c0 + j] = tile[i * 32 + j];
    }
  /* direct reference */
  for (i = 0; i < rows; ++i)
    for (j = 0; j < cols; ++j)
      for (k = 0; k < inner; ++k) {
        const int a_idx = transpose_a ? (k) * inner + i : i * inner + k;
        const int b_idx = transpose_b ? k * cols + j : j * inner + k;
        ref[i * cols + j] += (double)a_hi[a_idx] * (double)b_hi[b_idx]
                            + (double)a_hi[a_idx] * (double)b_lo[b_idx]
                            + (double)a_lo[a_idx] * (double)b_hi[b_idx];
      }
  for (i = 0; i < rows * cols; ++i) {
    const double d = fabs(acc[i] - ref[i]);
    const double s = fabs(ref[i]) + 1.0;
    if (d > 1e-9 * s) { bad = 1; break; }
  }
  ck(!bad, tag);
  free(a_hi); free(a_lo); free(b_hi); free(b_lo); free(acc); free(ref);
}

int main(void) {
  /* square 64x64: G = X X^T with X 64x64; poly 64x64 x X 64x64 */
  check_b3(64, 64, 64, 0, 0, "square_b3_64x64_64x64");
  /* wide 64x128: G = X X^T where X is 64x128 (transpose_b=1 => B stored cols x inner) */
  check_b3(64, 128, 64, 0, 1, "wide_G_transpose_right1");
  /* wide next = poly(64x64) x X(64x128), right_multiply transpose_right=1:
     B stored as (cols=128 x inner=64) => b_rows=cols=128, inner=64 */
  check_b3(64, 64, 128, 0, 1, "wide_next_transpose_right1");
  /* sc(X, a): X 64x128 diagonal a (right-multiply): rows=64, inner=128, cols=128
     with B diagonal (cols x inner) -> test as B stored (cols x inner) transpose_b=1 */
  check_b3(64, 128, 128, 0, 1, "wide_sc_diag_64x128");
  printf("loss1d2_chain_math=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
