// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 47 — C2 minimal device experiment (revision 3).
//
// Included by probe_dsp.c after the D8 handler so it can use init_bias20,
// e3c1_* fixture helpers and the fp16 helpers. Not a standalone TU.
//
// The sequence is docs/hmx-v81-cand-c-c2-device-prereg.md section 2:
//
//   prologue: pack act, pack wgt, bias sets 0/1 (+ the two bias loads),
//             fill X = A5A5, fill guard_lo/guard_hi = 5A5A,
//             fill P = DEAD, fill the two L2 P guards = 5A5A,
//             zero the 5,376 untouched bytes
//
//   critical: mxclracc
//             MMA (A_plain x W_plain)
//             Convert #1  Rs=0x0001  (set 0, shape 0, retain ACC)
//             Store #1    -> X
//             HVX copy    X -> P, 16 x 128 B
//             Convert #2  Rs=0x1000  (set 1, shape 4, clear+swap)
//             Store #2    -> X (the same 2,048 B)
//
// The critical interval contains no syncht, no barrier packet, no checksum,
// no host RPC and no scalar read of X or P. Reads of the guard/tail and the
// readback happen only AFTER Store #2.

/* The L2 arena is a normal, 128 B aligned DSP static. It is deliberately not
 * part of the 12 KiB VTCM block: P must survive while X is overwritten. The
 * allocator never sees these offsets (one VTCM allocation is requested); the
 * linker must honour aligned(128), which the disassembly audit checks. */
static uint8_t hmx_c2_l2_arena[HMX_C2_L2_ARENA_BYTES]
    __attribute__((aligned(128)));

/* Aligned source arrays for the two packs. The aligned vmem load floors its
 * address to 128 B, so these attributes are load-bearing (the D8 operand-FNV
 * defect was exactly this; see docs/hmx-v81-d8-pack-misalignment-cause.md). */
static uint16_t hmx_c2_act_local[HMX_B3_R2_CELLS]
    __attribute__((aligned(128)));
static uint16_t hmx_c2_wgt_local[HMX_B3_R2_CELLS]
    __attribute__((aligned(128)));

static void hmx_c2_pack_tile(uint8_t *dst_ptr, const uint16_t *src) {
  const uintptr_t dst = (uintptr_t)dst_ptr;
  int v;
  for (v = 0; v < HMX_MODE47_TILE_VECTORS; ++v) {
    const HVX_Vector chunk =
        *(const HVX_Vector *)((const uint8_t *)src +
                              (size_t)(v * HMX_MODE47_VECTOR_BYTES));
    asm volatile("vmem(%0) = %1\n"
                 : : "r"(dst + (uintptr_t)(v * HMX_MODE47_VECTOR_BYTES)),
                     "v"(chunk)
                 : "memory");
  }
}

/* Fill n 128-byte vectors with a repeated u16 word. n is a literal at every
 * call site; the disassembly audit expands the loops. */
static void hmx_c2_fill_vectors(uint8_t *dst, int vectors, uint16_t word) {
  const uintptr_t base = (uintptr_t)dst;
  const HVX_Vector pattern = Q6_V_vsplat_R((uint32_t)word);
  int v;
  for (v = 0; v < vectors; ++v) {
    asm volatile("vmem(%0) = %1\n"
                 : : "r"(base + (uintptr_t)(v * HMX_MODE47_VECTOR_BYTES)),
                     "v"(pattern)
                 : "memory");
  }
}

/* Revision 4: scalar 32-word (128 B) guard re-fill. The four calls are the
 * registered 4 x 32 memw operations. This is the same scalar-store mechanism
 * as the bias initialisation that rev3 proved landed; it is inserted after
 * the diagnostic echo and before the critical interval. */
static void hmx_c2_scalar_refill_guard(uint8_t *guard) {
  volatile uint32_t *w = (volatile uint32_t *)(void *)guard;
  int j;
#pragma clang loop unroll(disable)
  for (j = 0; j < HMX_C2_GUARD_BYTES / 4; ++j) w[j] = 0x5A5A5A5Au;
}

/* Rebuild the frozen G8 fixture statements verbatim in the DSP. a_plain is
 * ahi and w_plain is whi (the CPU model sets a_plain=ahi, w_plain=whi from the
 * same generator). The full-tile 4-tile D8 builder is not usable here because
 * its +4096/+6144 writes would land on the C2 gap/X areas. */
__attribute__((noinline))
static void hmx_c2_build_operands(uint8_t *base) {
  int idx;
  int s, o, i;

  e3c1_rng = 0xE3C0117E5EEDF00Dull;
  for (idx = 0; idx < E3C1_T8_CELLS; ++idx) {
    double u = e3c1_rng_unit();
    double v = u * 4.0;
    double val = v - 2.0;
    e3c1_w[idx] = val;
    u = e3c1_rng_unit();
    v = u * 4.0;
    val = v - 2.0;
    e3c1_x[idx] = val;
  }

  for (o = 0; o < E3C1_T8; ++o) {
    if (o <= 3 || o >= 28) {
      for (i = 0; i < E3C1_T8; ++i) e3c1_w[(long)o * E3C1_T8 + i] = 0.0;
    }
  }
  e3c1_w[0 * E3C1_T8 + 0] = 1.0 + 0x1p-11;
  e3c1_w[0 * E3C1_T8 + 1] = 0x1p-11;
  e3c1_w[0 * E3C1_T8 + 2] = 0x1p-13;
  e3c1_w[1 * E3C1_T8 + 0] = 1.0 - 0x1p-12;
  e3c1_w[2 * E3C1_T8 + 0] = 0x1p-9;
  e3c1_w[3 * E3C1_T8 + 0] = 1.0;
  e3c1_w[3 * E3C1_T8 + 1] = 1.0 + 0x1p-12;
  e3c1_w[28 * E3C1_T8 + 0] = 0x1p-10;
  e3c1_w[29 * E3C1_T8 + 0] = 0x1p-10 - 0x1p-21;
  e3c1_w[30 * E3C1_T8 + 0] = 3.0 * 0x1p-12;
  e3c1_w[31 * E3C1_T8 + 0] = 0x1p-13;

  for (s = 0; s <= 3; ++s)
    for (i = 0; i < E3C1_T8; ++i) e3c1_x[(long)s * E3C1_T8 + i] = 0.0;
  e3c1_x[0 * E3C1_T8 + 0] = 1.0 + 0x1p-11;
  e3c1_x[0 * E3C1_T8 + 1] = 0x1p-11;
  e3c1_x[0 * E3C1_T8 + 2] = 0x1p-13;
  for (i = 0; i < E3C1_T8; ++i)
    e3c1_x[1 * E3C1_T8 + i] = -e3c1_x[i];
  e3c1_x[2 * E3C1_T8 + 0] = 1.0 - 0x1p-12;
  e3c1_x[2 * E3C1_T8 + 1] = -(1.0 - 0x1p-12);
  e3c1_x[3 * E3C1_T8 + 0] = 0x1p-10;

  memset(hmx_c2_act_local, 0, HMX_C2_TILE_BYTES);
  memset(hmx_c2_wgt_local, 0, HMX_C2_TILE_BYTES);
  for (idx = 0; idx < E3C1_T8_CELLS; ++idx) {
    const int row = idx >> 5;
    const int col = idx & 31;
    const uint16_t ah = double_to_fp16(e3c1_x[idx]);
    const uint16_t wh = double_to_fp16(e3c1_w[idx]);
    hmx_c2_act_local[((row >> 1) * 64) + col * 2 + (row & 1)] = ah;
    hmx_c2_wgt_local[((col >> 1) * 64) + row * 2 + (col & 1)] = wh;
  }

  hmx_c2_pack_tile(base + HMX_C2_ACT_OFFSET, hmx_c2_act_local);
  hmx_c2_pack_tile(base + HMX_C2_WGT_OFFSET, hmx_c2_wgt_local);
}

static int hmx_c2_guard_first_bad_u16(const uint8_t *guard, uint16_t *word) {
  const uint16_t *w = (const uint16_t *)guard;
  int i;
  for (i = 0; i < HMX_C2_GUARD_BYTES / 2; ++i) {
    if (w[i] != HMX_C2_SENTINEL_G) {
      if (word) *word = w[i];
      return i;
    }
  }
  return -1;
}

static int hmx_c2_untouched_first_bad(const uint8_t *base, uint16_t *word) {
  int start[3];
  int count[3];
  int r, i;
  start[0] = HMX_C2_WGT_OFFSET + HMX_C2_TILE_BYTES; /* 4096 */
  count[0] = HMX_C2_GUARD_LO_OFFSET - (HMX_C2_WGT_OFFSET + HMX_C2_TILE_BYTES);
  start[1] = HMX_C2_GUARD_HI_OFFSET + HMX_C2_GUARD_BYTES; /* 8320 */
  count[1] = HMX_C2_BIAS0_OFFSET - (HMX_C2_GUARD_HI_OFFSET + HMX_C2_GUARD_BYTES);
  start[2] = HMX_C2_BIAS1_OFFSET + 256; /* 8960 */
  count[2] = HMX_C2_VTCM_BYTES - start[2];
  for (r = 0; r < 3; ++r) {
    for (i = 0; i < count[r]; ++i) {
      if (base[start[r] + i] != 0) {
        if (word) *word = (uint16_t)base[start[r] + i];
        return start[r] + i;
      }
    }
  }
  return -1;
}

/* One C2 trial. metadata[0..8] are run()-owned. This handler writes [9..29,
 * 31] (see hmx_c2_contract.h). metadata[30] is written by run() afterwards.
 * metadata[7]/[8] are also written by run(). */
static int run_mode47_c2_one_trial(uint8_t *base, int *results, int *metadata) {
  uint8_t *act = base + HMX_C2_ACT_OFFSET;
  uint8_t *wgt = base + HMX_C2_WGT_OFFSET;
  uint8_t *guard_lo = base + HMX_C2_GUARD_LO_OFFSET;
  uint8_t *x = base + HMX_C2_X_OFFSET;
  uint8_t *guard_hi = base + HMX_C2_GUARD_HI_OFFSET;
  uint32_t *bias0 = (uint32_t *)(void *)(base + HMX_C2_BIAS0_OFFSET);
  uint32_t *bias1 = (uint32_t *)(void *)(base + HMX_C2_BIAS1_OFFSET);
  uint16_t *p = (uint16_t *)(void *)(hmx_c2_l2_arena + HMX_C2_L2_P_OFFSET);
  uint8_t *p_guard_lo = hmx_c2_l2_arena + HMX_C2_L2_P_GUARD_LO;
  uint8_t *p_guard_hi = hmx_c2_l2_arena + HMX_C2_L2_P_GUARD_HI;

  const uintptr_t x_reg = (uintptr_t)x;
  const uintptr_t act_reg = (uintptr_t)act;
  const uintptr_t wgt_reg = (uintptr_t)wgt;
  const uintptr_t bias0_reg = (uintptr_t)bias0;
  const uintptr_t bias1_reg = ((uintptr_t)bias1) | 1u;

  int hvx_lock;
  int i, v;
  uint32_t fnv_act, fnv_wgt, wtail_pre, wtail_post;
  unsigned int addr_gate = 0;
  int first_bad = 0;
  uint16_t badword = 0;
  int vtcm_guard_bits = 0;
  int l2_guard_bits = 0;
  int untouched = 0;
  int failure = HMX_C2_FAIL_NONE;

  metadata[HMX_C2_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_C2_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_C2_META_SCHEMA] = (int)HMX_C2_SCHEMA;
  metadata[HMX_C2_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_C2_MODE, HMX_C2_Q);
  metadata[HMX_C2_META_FAILURE] = HMX_C2_FAIL_NONE;
  metadata[HMX_C2_META_FIRST_BAD] = 0;
  metadata[HMX_C2_META_BIAS_LOADS] = 0;
  metadata[HMX_C2_META_ADDRESS_GATE] = 0;
  metadata[HMX_C2_META_FNV_ACT] = 0;
  metadata[HMX_C2_META_FNV_WGT] = 0;
  metadata[HMX_C2_META_GUARD_ECHO_VTCM] = 0;
  metadata[HMX_C2_META_GUARD_ECHO_L2] = 0;
  metadata[HMX_C2_META_WTAIL_PRE] = 0;
  metadata[HMX_C2_META_WTAIL_POST] = 0;
  metadata[HMX_C2_META_COUNTS_A] = 0;
  metadata[HMX_C2_META_COUNTS_B] = 0;
  metadata[HMX_C2_META_RS_PAIR] = 0;
  metadata[HMX_C2_META_BIAS_PAIR] = 0;
  metadata[HMX_C2_META_STORE_ADDR_PAIR] = 0;
  metadata[HMX_C2_META_VTCM_GUARD] = 0;
  metadata[HMX_C2_META_L2_GUARD] = 0;
  metadata[HMX_C2_META_UNTOUCHED] = 0;

  hvx_lock = qurt_hvx_lock(QURT_HVX_MODE_128B);
  if (hvx_lock) {
    metadata[HMX_C2_META_FAILURE] = HMX_C2_FAIL_HVX_LOCK;
    return HMX_ERR_HVX;
  }

  /* Address audit, executed: the base is one 12 KiB allocation; every region
   * is a 128 B-aligned slice of it; all extents are inside the block; the L2
   * arena base is aligned. */
  if (((uintptr_t)base & 127u) == 0) addr_gate |= 1u;
  if (((HMX_C2_ACT_OFFSET | HMX_C2_WGT_OFFSET | HMX_C2_GUARD_LO_OFFSET |
        HMX_C2_X_OFFSET | HMX_C2_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_C2_BIAS0_OFFSET | HMX_C2_BIAS1_OFFSET) & 255) == 0) {
    addr_gate |= 2u;
  }
  if (HMX_C2_USED_BYTES <= HMX_C2_VTCM_BYTES &&
      HMX_C2_BIAS1_OFFSET + 256u <= HMX_C2_VTCM_BYTES) {
    addr_gate |= 4u;
  }
  if (((uintptr_t)hmx_c2_l2_arena & 127u) == 0) addr_gate |= 8u;
  if (HMX_C2_L2_ARENA_BYTES == 2560u &&
      HMX_C2_L2_P_GUARD_HI + HMX_C2_GUARD_BYTES == HMX_C2_L2_ARENA_BYTES) {
    addr_gate |= 16u;
  }
  metadata[HMX_C2_META_ADDRESS_GATE] = (int)addr_gate;
  if (addr_gate != HMX_C2_ADDRESS_GATE_PASS) {
    metadata[HMX_C2_META_FAILURE] = HMX_C2_FAIL_ADDRESS;
    qurt_hvx_unlock();
    return HMX_ERR_VTCM;
  }

  hmx_c2_build_operands(base);
  qurt_mem_syncht();
  fnv_act = mode45_fnv1a(act, HMX_C2_TILE_BYTES);
  fnv_wgt = mode45_fnv1a(wgt, HMX_C2_TILE_BYTES);
  wtail_pre = mode45_fnv1a(wgt + HMX_C2_TILE_BYTES - 128, 128);
  metadata[HMX_C2_META_FNV_ACT] = (int)fnv_act;
  metadata[HMX_C2_META_FNV_WGT] = (int)fnv_wgt;
  metadata[HMX_C2_META_WTAIL_PRE] = (int)wtail_pre;
  if (fnv_act != HMX_C2_FNV_ACT || fnv_wgt != HMX_C2_FNV_WGT ||
      wtail_pre != HMX_C2_FNV_WTAIL) {
    metadata[HMX_C2_META_FAILURE] = HMX_C2_FAIL_FNV;
    qurt_hvx_unlock();
    return 0;
  }

  init_bias20(bias0, HMX_MODE47_SCALE64_BITS, 0, 0, HMX_MODE47_SHAPE0);
  init_bias20(bias1, HMX_MODE47_SCALE64_BITS, 0, 0, HMX_MODE47_SHAPE4);
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias0_reg) : "memory");
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias1_reg) : "memory");
  metadata[HMX_C2_META_BIAS_LOADS] = 2;

  hmx_c2_fill_vectors(x, HMX_MODE47_TILE_VECTORS, HMX_C2_SENTINEL_X);
  hmx_c2_fill_vectors(guard_lo, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors(guard_hi, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors((uint8_t *)(void *)p, HMX_MODE47_TILE_VECTORS,
                      HMX_C2_SENTINEL_P);
  hmx_c2_fill_vectors(p_guard_lo, 1, HMX_C2_SENTINEL_G);
  hmx_c2_fill_vectors(p_guard_hi, 1, HMX_C2_SENTINEL_G);

  /* The 5,376 untouched bytes, in three registered runs: 1,920 + 128 + 3,328.
   * They are written after the declared regions and before mxclracc. */
  hmx_c2_fill_vectors(base + HMX_C2_WGT_OFFSET + HMX_C2_TILE_BYTES, 15, 0);
  hmx_c2_fill_vectors(base + HMX_C2_GUARD_HI_OFFSET + HMX_C2_GUARD_BYTES, 1, 0);
  hmx_c2_fill_vectors(base + HMX_C2_BIAS1_OFFSET + 256, 26, 0);
  qurt_mem_syncht();

  /* ======= revision 4: guard fill landing echo and scalar re-fill =======
   * Echo is diagnostic only (w29/w31 are NOT a contract gate). It records
   * the word0 of each of the four guard regions after the unchanged rev3
   * vmem fills and an explicit sync. Then the scalar memw re-fill guarantees
   * the sentinel exists at the critical-interval entrance even if the vmem
   * fill did not land. */
  {
    const uint16_t echo_vtcm_lo =
        *(const volatile uint16_t *)(const void *)guard_lo;
    const uint16_t echo_vtcm_hi =
        *(const volatile uint16_t *)(const void *)guard_hi;
    const uint16_t echo_l2_lo =
        *(const volatile uint16_t *)(const void *)p_guard_lo;
    const uint16_t echo_l2_hi =
        *(const volatile uint16_t *)(const void *)p_guard_hi;
    metadata[HMX_C2_META_GUARD_ECHO_VTCM] =
        (int)hmx_c2_pack_pair16(echo_vtcm_lo, echo_vtcm_hi);
    metadata[HMX_C2_META_GUARD_ECHO_L2] =
        (int)hmx_c2_pack_pair16(echo_l2_lo, echo_l2_hi);
  }
  hmx_c2_scalar_refill_guard(guard_lo);
  hmx_c2_scalar_refill_guard(guard_hi);
  hmx_c2_scalar_refill_guard(p_guard_lo);
  hmx_c2_scalar_refill_guard(p_guard_hi);
  qurt_mem_syncht();

  /* ===================== critical interval begins ===================== */
  asm volatile("mxclracc.hf\n" ::: "memory");

  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_MODE47_ACT_RT),
          "r"(wgt_reg), "r"(HMX_MODE47_WGT_RT)
      : "memory");

  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_MODE47_RS_CVT1) : "memory");
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(x_reg), "r"(HMX_MODE47_WR_RT) : "memory");

  /* The only thing between Store #1 and Convert #2: 16 x (128 B load, 128 B
   * store) from X (+6144) to P (L2 +384). */
#pragma clang loop unroll(disable)
  for (v = 0; v < HMX_MODE47_TILE_VECTORS; ++v) {
    HVX_Vector chunk;
    asm volatile("%0 = vmem(%1)\n"
                 : "=v"(chunk)
                 : "r"(x_reg + (uintptr_t)(v * HMX_MODE47_VECTOR_BYTES))
                 : "memory");
    asm volatile("vmem(%0) = %1\n"
                 : : "r"((uintptr_t)p +
                         (uintptr_t)(v * HMX_MODE47_VECTOR_BYTES)),
                     "v"(chunk)
                 : "memory");
  }

  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_MODE47_RS_CVT2) : "memory");
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(x_reg), "r"(HMX_MODE47_WR_RT) : "memory");
  /* ====================== critical interval ends ====================== */

  qurt_mem_syncht();

  /* Readback: P then X, both in decoded cell order s*32+o. The registered
   * convention (rev3 section 4.0) is decoded order directly; the host hashes
   * the returned slots without any reordering. */
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    results[i] = (int)p[(i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)];
  }
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    results[HMX_B3_R2_CELLS + i] =
        (int)((const uint16_t *)(const void *)x)[
            (i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)];
  }

  wtail_post = mode45_fnv1a(wgt + HMX_C2_TILE_BYTES - 128, 128);
  metadata[HMX_C2_META_WTAIL_POST] = (int)wtail_post;

  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0) {
    vtcm_guard_bits |= 1;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack((int)badword,
                                                 HMX_C2_GUARD_REGION_VTCM_LO);
    failure = HMX_C2_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) {
    vtcm_guard_bits |= 2;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack((int)badword,
                                                 HMX_C2_GUARD_REGION_VTCM_HI);
    failure = HMX_C2_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(p_guard_lo, &badword) >= 0) {
    l2_guard_bits |= 1;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack((int)badword,
                                                 HMX_C2_GUARD_REGION_L2_LO);
    failure = HMX_C2_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(p_guard_hi, &badword) >= 0) {
    l2_guard_bits |= 2;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack((int)badword,
                                                 HMX_C2_GUARD_REGION_L2_HI);
    failure = HMX_C2_FAIL_GUARD;
  }
  metadata[HMX_C2_META_VTCM_GUARD] =
      hmx_c2_guard_bits((vtcm_guard_bits & 1) == 0, (vtcm_guard_bits & 2) == 0);
  metadata[HMX_C2_META_L2_GUARD] =
      hmx_c2_guard_bits((l2_guard_bits & 1) == 0, (l2_guard_bits & 2) == 0);

  if (hmx_c2_untouched_first_bad(base, &badword) >= 0) {
    untouched = 0;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack((int)badword,
                                                 HMX_C2_GUARD_REGION_UNTOUCHED);
    if (failure == HMX_C2_FAIL_NONE) failure = HMX_C2_FAIL_FILL;
  } else {
    untouched = 1;
  }
  metadata[HMX_C2_META_UNTOUCHED] = untouched;

  if (wtail_post != wtail_pre) {
    if (failure == HMX_C2_FAIL_NONE) failure = HMX_C2_FAIL_GUARD;
  }
  if (fnv_act != HMX_C2_FNV_ACT || fnv_wgt != HMX_C2_FNV_WGT) {
    if (failure == HMX_C2_FAIL_NONE) failure = HMX_C2_FAIL_FNV;
  }

  metadata[HMX_C2_META_FIRST_BAD] = first_bad;
  metadata[HMX_C2_META_FAILURE] = failure;
  metadata[HMX_C2_META_COUNTS_A] =
      (int)hmx_c2_pack_counts_a(1, 1, 2, 2);
  metadata[HMX_C2_META_COUNTS_B] =
      (int)hmx_c2_pack_counts_b(1, HMX_MODE47_TILE_VECTORS, 2, 2);
  metadata[HMX_C2_META_RS_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_MODE47_RS_CVT1, HMX_MODE47_RS_CVT2);
  metadata[HMX_C2_META_BIAS_PAIR] = (int)(0u | (1u << 8));
  metadata[HMX_C2_META_STORE_ADDR_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_C2_X_OFFSET, HMX_C2_X_OFFSET);

  qurt_hvx_unlock();
  return 0;
}
