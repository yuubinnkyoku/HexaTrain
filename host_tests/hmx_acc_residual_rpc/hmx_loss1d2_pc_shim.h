// SPDX-License-Identifier: Apache-2.0
// Narrowly scoped PC compilation shim for the loss1d-2 production handler.
// Provides ONLY the Hexagon/SDK primitives the handler headers reference:
//   - HVX_Vector type + Q6_Vhf_vsub_VhfVhf (used by hmx_mode50_rs.h)
//   - qurt_hvx_lock / qurt_hvx_unlock / qurt_mem_syncht / QURT_HVX_MODE_128B
// Inline asm statements in the handler headers are not assembled by
// -fsyntax-only, so no asm shim is needed for the compile check.
// This header is for PC compile/syntax verification only; it does not emulate
// the DSP.
#ifndef HEXATRAIN_HMX_LOSS1D2_PC_SHIM_H
#define HEXATRAIN_HMX_LOSS1D2_PC_SHIM_H

#include <stdint.h>
#include <string.h>

/* Hexagon HVX vector register width on V81 is 128 bytes. */
typedef struct { uint8_t bytes[128]; } HVX_Vector;

static inline HVX_Vector Q6_Vhf_vsub_VhfVhf(HVX_Vector a, HVX_Vector b) {
  HVX_Vector r;
  const uint16_t *pa = (const uint16_t *)(const void *)a.bytes;
  const uint16_t *pb = (const uint16_t *)(const void *)b.bytes;
  uint16_t *pr = (uint16_t *)(void *)r.bytes;
  int i;
  for (i = 0; i < 64; ++i) pr[i] = (uint16_t)(pa[i] - pb[i]);
  return r;
}

#define QURT_HVX_MODE_128B 1
static inline int qurt_hvx_lock(int mode) { (void)mode; return 0; }
static inline void qurt_hvx_unlock(void) {}
static inline void qurt_mem_syncht(void) {}

#include "bias20.h"

/* Narrow shims for the probe_dsp.c file-scope enum values and helpers
   referenced by the included headers. */
enum {
  HMX_ERR_ARG = 14001, HMX_ERR_ALLOC = 14002, HMX_ERR_VTCM = 14003,
  HMX_ERR_LOCK = 14004, HMX_ERR_UNLOCK = 14005, HMX_ERR_POWER = 14006,
  HMX_ERR_UNLOCK2 = 14007, HMX_ERR_RELEASE = 14008, HMX_ERR_POWER_DOWN = 14009,
  HMX_ERR_HVX = 14010, BIAS_BYTES = 256
};
static uint32_t mode45_fnv1a(const uint8_t *p, size_t n) {
  uint32_t h = 2166136261u; size_t i;
  for (i = 0; i < n; ++i) { h ^= (uint32_t)p[i]; h *= 16777619u; }
  return h;
}
static void init_bias20(uint32_t *dst, uint16_t scale_bits,
                        uint16_t output_bias_bits, unsigned extra4,
                        unsigned shape) {
  memset(dst, 0, BIAS_BYTES);
  for (int ch = 0; ch < 32; ++ch) {
    dst[ch] = bias20_lo_cell(scale_bits, output_bias_bits);
    dst[32 + ch] = bias20_hi_cell(shape, extra4, 0);
  }
}

/* Narrow shims for the probe_dsp.c file-scope helpers referenced by
   hmx_mode47_c2.h (e3c1_rng / e3c1_rng_unit) and the Q6 vsplat intrinsic. */
#define E3C1_T8 32
#define E3C1_T8_CELLS (E3C1_T8 * E3C1_T8)
static uint64_t e3c1_rng;
static double e3c1_x[E3C1_T8_CELLS];
static double e3c1_w[E3C1_T8_CELLS];
static uint64_t e3c1_rng64(void) {
  uint64_t x = e3c1_rng;
  x ^= x << 13; x ^= x >> 7; x ^= x << 17;
  e3c1_rng = x;
  return x;
}
static double e3c1_rng_unit(void) {
  return (double)(e3c1_rng64() >> 11) * (1.0 / 9007199254740992.0);
}
static inline HVX_Vector Q6_V_vsplat_R(uint32_t word) {
  HVX_Vector r; uint32_t *p = (uint32_t *)(void *)r.bytes; int i;
  for (i = 0; i < 32; ++i) p[i] = word;
  return r;
}

/* The handler expects the same helper chain as probe_dsp.c (portable headers
   only; Hexagon SDK headers are replaced by the stubs above). */
#include "hmx_identity.h"
#include "hmx_n1_contract.h"
#include "hmx_ft_contract.h"
#include "fp16_util.h"
#include "hmx_mode47.h"
#include "hmx_mode47_c2.h"
#include "hmx_mode48_n1.h"
#include "hmx_mode49_ft.h"
#include "hmx_rs_contract.h"
#include "hmx_mode50_rs.h"
/* accum before the shared realshape helper: its CVT2 selector is retained
   (0x1001), as in probe_dsp.c. */
#include "hmx_mode50_accum.h"

#endif
