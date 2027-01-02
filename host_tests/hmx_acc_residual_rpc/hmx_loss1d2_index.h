// SPDX-License-Identifier: Apache-2.0
// Shared pure tile-indexing helpers for loss1d-2 (mode 56) chain math.
// Used by the host emulation tests (and mirrored by ts3_slice in the DSP
// handler).  No device/Hexagon dependency; compiles on any host C compiler.
#ifndef HEXATRAIN_HMX_LOSS1D2_INDEX_H
#define HEXATRAIN_HMX_LOSS1D2_INDEX_H

#include <stdint.h>

/* ts3_slice indexing: transpose=0 reads src[(row+i)*cols + col+j];
   transpose=1 reads src[(col+j)*cols + row+i]. */
static inline int hmx_loss1d2_index(int transpose, int cols, int row, int col, int i, int j) {
  return transpose ? (col + j) * cols + (row + i) : (row + i) * cols + (col + j);
}

/* Production 32x32 tile slice (shared by the DSP handler ts3_slice and the
   host tests).  transpose=0 reads src[(row+i)*cols + col+j]; transpose=1 reads
   src[(col+j)*cols + row+i]. */
static inline void hmx_loss1d2_slice(uint16_t *tile, const uint16_t *src,
                                     int cols, int row, int col, int transpose) {
  int i, j;
  for (i = 0; i < 32; ++i)
    for (j = 0; j < 32; ++j)
      tile[i * 32 + j] = src[hmx_loss1d2_index(transpose, cols, row, col, i, j)];
}

/* Bounds check for a 32x32 slice of a (rows x cols) matrix. */
static inline int hmx_loss1d2_slice_ok(int transpose, int rows, int cols, int row, int col) {
  int i, j;
  for (i = 0; i < 32; ++i)
    for (j = 0; j < 32; ++j) {
      const int idx = hmx_loss1d2_index(transpose, cols, row, col, i, j);
      const int r = transpose ? (col + j) : (row + i);
      const int c = transpose ? (row + i) : (col + j);
      if (r < 0 || r >= rows || c < 0 || c >= cols) return 0;
      if (idx < 0 || idx >= rows * cols) return 0;
    }
  return 1;
}

/* f16 conversion helpers (host: exact IEEE half via bit ops not required for
   index tests; the chain math emulation uses the same rounded f16 helpers as
   the host header). */

/* One B3 chain term accumulation in f64 on host over 32x32 K slices,
   using the shared indexing: A (rows x inner, transpose_a), right matrix
   stored per ts3_slice convention (transpose_b=0: cols x inner = B^T;
   transpose_b=1: inner x cols = B).  acc is a 32x32 output tile (acc_cols=32). */
static inline void hmx_loss1d2_b3_emul(const uint16_t *a_hi, const uint16_t *a_lo,
                                       const uint16_t *b_hi, const uint16_t *b_lo,
                                       int a_rows, int inner, int b_cols,
                                       int transpose_a, int transpose_b,
                                       double *acc, int acc_cols, int r0, int c0) {
  int k0, i, j;
  for (k0 = 0; k0 < inner; k0 += 32) {
    for (i = 0; i < 32; ++i) {
      for (j = 0; j < 32; ++j) {
        double s = 0.0;
        int kk;
        for (kk = 0; kk < 32; ++kk) {
          const int a_idx = transpose_a ? hmx_loss1d2_index(1, inner, r0, k0, i, kk)
                                        : hmx_loss1d2_index(0, inner, r0, k0, i, kk);
          /* right slice at (col=c0, k=k0): transpose_b=0 -> right[(c0+j)*inner + k0+kk];
             transpose_b=1 -> right[(k0+kk)*b_cols + c0+j] */
          const int b_idx = transpose_b ? (k0 + kk) * b_cols + (c0 + j) : (c0 + j) * inner + (k0 + kk);
          const double ah = a_hi[a_idx], al = a_lo[a_idx];
          const double bh = b_hi[b_idx], bl = b_lo[b_idx];
          s += ah * bh + ah * bl + al * bh;
        }
        acc[i * acc_cols + j] += s;
      }
    }
  }
}

#endif
