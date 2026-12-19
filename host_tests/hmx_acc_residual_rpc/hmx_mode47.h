// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 47 — the C2 minimal device experiment (revision 3).
//
// Shared DSP/host names. The machine-readable contract is hmx_c2_contract.h.
// Register encodings are copied from the mode 43/44/45/46 packets that already
// ran on this device; no numeric value is redefined here.

#ifndef HEXATRAIN_HMX_MODE47_H
#define HEXATRAIN_HMX_MODE47_H

#include "hmx_c2_contract.h"

#define HMX_MODE47_MODE HMX_C2_MODE
#define HMX_MODE47_RESULT_SLOTS HMX_C2_RESULT_SLOTS
#define HMX_MODE47_METADATA_LEN HMX_C2_METADATA_LEN
#define HMX_MODE47_TRIALS HMX_C2_TRIALS

#define HMX_MODE47_ACT_OFFSET HMX_C2_ACT_OFFSET
#define HMX_MODE47_WGT_OFFSET HMX_C2_WGT_OFFSET
#define HMX_MODE47_GUARD_LO_OFFSET HMX_C2_GUARD_LO_OFFSET
#define HMX_MODE47_X_OFFSET HMX_C2_X_OFFSET
#define HMX_MODE47_GUARD_HI_OFFSET HMX_C2_GUARD_HI_OFFSET
#define HMX_MODE47_BIAS0_OFFSET HMX_C2_BIAS0_OFFSET
#define HMX_MODE47_BIAS1_OFFSET HMX_C2_BIAS1_OFFSET
#define HMX_MODE47_GUARD_BYTES HMX_C2_GUARD_BYTES
#define HMX_MODE47_VECTOR_BYTES HMX_C2_VECTOR_BYTES
#define HMX_MODE47_TILE_VECTORS HMX_C2_TILE_VECTORS
#define HMX_MODE47_VTCM_BYTES HMX_C2_VTCM_BYTES

#define HMX_MODE47_SCALE64_BITS HMX_C2_SCALE64_BITS
#define HMX_MODE47_SHAPE0 HMX_C2_SHAPE0
#define HMX_MODE47_SHAPE4 HMX_C2_SHAPE4
#define HMX_MODE47_RS_CVT1 HMX_C2_RS_CVT1
#define HMX_MODE47_RS_CVT2 HMX_C2_RS_CVT2

#define HMX_MODE47_SENTINEL_X HMX_C2_SENTINEL_X
#define HMX_MODE47_SENTINEL_P HMX_C2_SENTINEL_P
#define HMX_MODE47_SENTINEL_G HMX_C2_SENTINEL_G

/* Register encodings, identical to mode 43/44/45/46. */
#define HMX_MODE47_SPATIAL_MASK (14u << 7)
#define HMX_MODE47_ACT_RT (HMX_MODE47_SPATIAL_MASK | (31u << 2))
#define HMX_MODE47_WGT_RT ((uint32_t)(2048 - 1))
#define HMX_MODE47_WR_RT HMX_MODE47_SPATIAL_MASK

/* First-bad guard region codes for HMX_C2_META_FIRST_BAD (bits 16..23). */
#define HMX_C2_GUARD_REGION_NONE 0
#define HMX_C2_GUARD_REGION_VTCM_LO 1
#define HMX_C2_GUARD_REGION_VTCM_HI 2
#define HMX_C2_GUARD_REGION_L2_LO 3
#define HMX_C2_GUARD_REGION_L2_HI 4
#define HMX_C2_GUARD_REGION_UNTOUCHED 5

static inline unsigned int hmx_mode47_first_bad_pack(int word, int region) {
  return ((unsigned int)word & 0xFFFFu) |
         (((unsigned int)region & 0xFFu) << 16);
}

/* Pack helper used by the host report for the 2-bit guard status words. */
static inline int hmx_c2_guard_bits(int lo_ok, int hi_ok) {
  return (lo_ok ? 1 : 0) | (hi_ok ? 2 : 0);
}

#endif /* HEXATRAIN_HMX_MODE47_H */
