// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 50 — B3+R2 realshape stage 1.
// S0 = rev2 full-tile positive control (calls the unchanged Mode49 handler).
// S1 = 64x64 y K=64 multi-tile + k accumulation (plain then B3).
// S2 = 32x32 dX, transposed weight delivery.
// S3 = 32x32 dW, both operands transposed.
// Every B3 tile is a 32x32 block streamed with the Mode49 schedule.

#ifndef HEXATRAIN_HMX_MODE50_RS_H
#define HEXATRAIN_HMX_MODE50_RS_H

#include "hmx_rs_contract.h"
#include "hmx_rs_cases.h"
#include "hmx_mode49_ft.h"

static uint8_t hmx_rs_l2_arena[HMX_RS_L2_ARENA_BYTES]
    __attribute__((aligned(128)));
static uint16_t hmx_rs_tile[1024] __attribute__((aligned(128)));

typedef struct {
  int mx, mma, cvt, store, mma_plain, mma_b3;
  int recon_loops, recon_vectors;
  int sync;
  int prologue_tiles, prologue_vectors;
  int midkernel_tiles, midkernel_vectors;
  int restore_bad;
  uint32_t restore_pre, restore_post, restore_wgt;
} hmx_rs_cnt_t;

static void hmx_rs_copy_slice(uint16_t *dst, const uint16_t *src,
                              int stride, int row0, int col0) {
  int r, c;
  for (r = 0; r < 32; ++r) {
    for (c = 0; c < 32; ++c) {
      dst[r * 32 + c] = src[(row0 + r) * stride + col0 + c];
    }
  }
}

static uint32_t hmx_rs_load_act_slice(uint8_t *dst, const uint16_t *src,
                                      int stride, int row0, int col0) {
  hmx_rs_copy_slice(hmx_rs_tile, src, stride, row0, col0);
  return hmx_ft_load_act(dst, hmx_rs_tile);
}

static uint32_t hmx_rs_load_wgt_slice(uint8_t *dst, const uint16_t *src,
                                      int stride, int row0, int col0) {
  hmx_rs_copy_slice(hmx_rs_tile, src, stride, row0, col0);
  return hmx_ft_load_wgt(dst, hmx_rs_tile);
}

static uint32_t hmx_rs_stage_act_slice(uint8_t *dst, const uint16_t *src,
                                       int stride, int row0, int col0) {
  hmx_rs_copy_slice(hmx_rs_tile, src, stride, row0, col0);
  return hmx_ft_stage_act(dst, hmx_rs_tile);
}

static uint32_t hmx_rs_stage_wgt_slice(uint8_t *dst, const uint16_t *src,
                                       int stride, int row0, int col0) {
  hmx_rs_copy_slice(hmx_rs_tile, src, stride, row0, col0);
  return hmx_ft_stage_wgt(dst, hmx_rs_tile);
}

static void hmx_rs_sync(hmx_rs_cnt_t *c) {
  qurt_mem_syncht();
  ++c->sync;
}

static void hmx_rs_convert_and_read(uint8_t *out_pos, uint8_t *out_neg,
                                    uint8_t *out_recon, int *results,
                                    int slot_base, int cells, int cols,
                                    int row0, int col0, hmx_rs_cnt_t *c) {
  const uint32_t out_pos_reg = (uint32_t)(uintptr_t)out_pos;
  const uint32_t out_neg_reg = (uint32_t)(uintptr_t)out_neg;
  const uint32_t wr_rt = HMX_RS_WR_RT;
  int s, o, v;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_RS_RS_CVT1) : "memory");
  ++c->cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_pos_reg), "r"(wr_rt) : "memory");
  ++c->store;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_RS_RS_CVT2) : "memory");
  ++c->cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_neg_reg), "r"(wr_rt) : "memory");
  ++c->store;
  hmx_rs_sync(c);
  for (v = 0; v < 16; ++v) {
    const HVX_Vector pv = *(const HVX_Vector *)(out_pos + v * 128);
    const HVX_Vector nv = *(const HVX_Vector *)(out_neg + v * 128);
    *(HVX_Vector *)(out_recon + v * 128) =
        Q6_Vhf_vsub_VhfVhf(pv, nv);
  }
  ++c->recon_loops;
  c->recon_vectors += 16;
  hmx_rs_sync(c);
  for (s = 0; s < 32; ++s) {
    for (o = 0; o < 32; ++o) {
      const int didx = (row0 + s) * cols + (col0 + o);
      const int sidx = (s >> 1) * 64 + o * 2 + (s & 1);
      results[slot_base + didx] =
          (int)((const uint16_t *)(const void *)out_pos)[sidx];
      results[slot_base + cells + didx] =
          (int)((const uint16_t *)(const void *)out_neg)[sidx];
      results[slot_base + 2 * cells + didx] =
          (int)((const uint16_t *)(const void *)out_recon)[sidx];
    }
  }
}

static void hmx_rs_plain_tile(uint8_t *act, uint8_t *wgt,
                              uint8_t *out_pos, uint8_t *out_neg,
                              uint8_t *out_recon, int *results,
                              int slot_base, int cells, int cols,
                              int rb, int cb, const uint16_t *aplain,
                              const uint16_t *wplain, hmx_rs_cnt_t *c) {
  const uint32_t act_reg = (uint32_t)(uintptr_t)act;
  const uint32_t wgt_reg = (uint32_t)(uintptr_t)wgt;
  const int ksteps = cols / 32;
  int k;
  asm volatile("mxclracc.hf\n" ::: "memory");
  ++c->mx;
  for (k = 0; k < ksteps; ++k) {
    hmx_rs_load_act_slice(act, aplain, cols, rb * 32, k * 32);
    hmx_rs_load_wgt_slice(wgt, wplain, cols, cb * 32, k * 32);
    hmx_rs_sync(c);
    asm volatile(
        "{ activation.hf = mxmem(%0, %1)\n"
        "  weight.hf = mxmem(%2, %3) }\n"
        : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
            "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
        : "memory");
    ++c->mma;
    ++c->mma_plain;
    if (k + 1 < ksteps) hmx_rs_sync(c);
  }
  hmx_rs_convert_and_read(out_pos, out_neg, out_recon, results, slot_base,
                          cells, cols, rb * 32, cb * 32, c);
}

static void hmx_rs_b3_tile(uint8_t *act, uint8_t *wgt,
                           uint8_t *out_pos, uint8_t *out_neg,
                           uint8_t *out_recon, int *results,
                           int slot_base, int cells, int cols,
                           int rb, int cb, const uint16_t *ahi,
                           const uint16_t *alo, const uint16_t *whi,
                           const uint16_t *wlo, hmx_rs_cnt_t *c) {
  const uint32_t act_reg = (uint32_t)(uintptr_t)act;
  const uint32_t wgt_reg = (uint32_t)(uintptr_t)wgt;
  uint8_t *const st_alo = hmx_rs_l2_arena + HMX_RS_L2_STAGE_ALO_OFFSET;
  uint8_t *const st_wlo = hmx_rs_l2_arena + HMX_RS_L2_STAGE_WLO_OFFSET;
  uint8_t *const st_whi = hmx_rs_l2_arena + HMX_RS_L2_STAGE_WHI_OFFSET;
  const int ksteps = cols / 32;
  int k;
  asm volatile("mxclracc.hf\n" ::: "memory");
  ++c->mx;
  for (k = 0; k < ksteps; ++k) {
    uint32_t restore_pre;
    hmx_rs_load_act_slice(act, ahi, cols, rb * 32, k * 32);
    ++c->prologue_tiles; c->prologue_vectors += 16;
    hmx_rs_load_wgt_slice(wgt, whi, cols, cb * 32, k * 32);
    ++c->prologue_tiles; c->prologue_vectors += 16;
    hmx_rs_stage_act_slice(st_alo, alo, cols, rb * 32, k * 32);
    ++c->prologue_tiles; c->prologue_vectors += 16;
    hmx_rs_stage_wgt_slice(st_wlo, wlo, cols, cb * 32, k * 32);
    ++c->prologue_tiles; c->prologue_vectors += 16;
    restore_pre = hmx_rs_stage_wgt_slice(st_whi, whi, cols,
                                          cb * 32, k * 32);
    ++c->prologue_tiles; c->prologue_vectors += 16;
    hmx_rs_sync(c);
    asm volatile(
        "{ activation.hf = mxmem(%0, %1)\n"
        "  weight.hf = mxmem(%2, %3) }\n"
        : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
            "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
        : "memory");
    ++c->mma; ++c->mma_b3;
    hmx_rs_sync(c);
    hmx_c2_pack_tile(wgt, (const uint16_t *)(const void *)st_wlo);
    ++c->midkernel_tiles; c->midkernel_vectors += 16;
    hmx_rs_sync(c);
    asm volatile(
        "{ activation.hf = mxmem(%0, %1)\n"
        "  weight.hf = mxmem(%2, %3) }\n"
        : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
            "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
        : "memory");
    ++c->mma; ++c->mma_b3;
    hmx_rs_sync(c);
    hmx_c2_pack_tile(act, (const uint16_t *)(const void *)st_alo);
    hmx_c2_pack_tile(wgt, (const uint16_t *)(const void *)st_whi);
    c->midkernel_tiles += 2; c->midkernel_vectors += 32;
    hmx_rs_sync(c);
    c->restore_pre = restore_pre;
    c->restore_post = mode45_fnv1a(st_whi, 2048);
    c->restore_wgt = mode45_fnv1a(wgt, 2048);
    if (c->restore_pre != c->restore_post ||
        c->restore_pre != c->restore_wgt) c->restore_bad = 1;
    asm volatile(
        "{ activation.hf = mxmem(%0, %1)\n"
        "  weight.hf = mxmem(%2, %3) }\n"
        : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
            "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
        : "memory");
    ++c->mma; ++c->mma_b3;
    hmx_rs_sync(c);
  }
  hmx_rs_convert_and_read(out_pos, out_neg, out_recon, results, slot_base,
                          cells, cols, rb * 32, cb * 32, c);
}

static int hmx_rs_untouched_first_bad(const uint8_t *base, uint16_t *word) {
  int i;
  for (i = 0; i < HMX_RS_VTCM_UNTOUCHED_BYTES; ++i) {
    if (base[HMX_RS_VTCM_UNTOUCHED_OFFSET + i] != 0) {
      if (word) *word = (uint16_t)base[HMX_RS_VTCM_UNTOUCHED_OFFSET + i];
      return (int)(HMX_RS_VTCM_UNTOUCHED_OFFSET + i);
    }
  }
  return 0;
}

static int run_mode50_realshape(uint8_t *base, int *results, int *metadata) {
  uint8_t *const act = base + HMX_RS_ACT_OFFSET;
  uint8_t *const wgt = base + HMX_RS_WGT_OFFSET;
  uint8_t *const out_pos = base + HMX_RS_POS_OFFSET;
  uint8_t *const out_neg = base + HMX_RS_NEG_OFFSET;
  uint8_t *const out_recon = base + HMX_RS_RECON_OFFSET;
  uint8_t *const bias0 = base + HMX_RS_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_RS_BIAS1_OFFSET;
  uint8_t *const guard_lo = base + HMX_RS_VTCM_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_RS_VTCM_GUARD_HI_OFFSET;
  uint8_t *const l2_guard_lo = hmx_rs_l2_arena + HMX_RS_L2_GUARD_LO_OFFSET;
  uint8_t *const l2_guard_hi = hmx_rs_l2_arena + HMX_RS_L2_GUARD_HI_OFFSET;
  int tmp_ft[HMX_FT_METADATA_LEN];
  hmx_rs_cnt_t c1, c2, c3;
  int i, s, v;
  int total_sync;
  int sentinel_hits = 0;
  int first_bad = 0;
  int failure = HMX_RS_FAIL_NONE;
  int restore_bad = 0;
  unsigned int addr_gate = 0;
  uint16_t badword = 0;
  uint32_t last_rpre = 0, last_rpost = 0, last_rwgt = 0;
  int oldrc;

  /* Preserve probe_dsp's generic words 0..8 (magic, arch, VTCM, elapsed,
   * power, lock status, success, trials); only our mode-specific words are
   * initialized here. */
  for (i = 9; i < HMX_RS_METADATA_LEN; ++i) metadata[i] = 0;
  memset(&c1, 0, sizeof(c1)); memset(&c2, 0, sizeof(c2));
  memset(&c3, 0, sizeof(c3));

  /* S0: the unchanged Mode49 rev2 handler (positive control). */
  oldrc = run_mode49_fulltile(base, results, tmp_ft);
  if (oldrc != 0) {
    metadata[HMX_RS_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
    return oldrc;
  }
  metadata[HMX_RS_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_RS_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_RS_META_SCHEMA] = (int)HMX_RS_SCHEMA;
  metadata[HMX_RS_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_RS_MODE, HMX_RS_Q);
  metadata[HMX_RS_META_SENTINEL_HITS] = 0;
  metadata[HMX_RS_META_FAILURE] = 0;
  metadata[HMX_RS_META_FIRST_BAD] = 0;
  metadata[HMX_RS_META_CLEANUP] = 0;
  metadata[HMX_RS_META_VTCM_GUARD] = tmp_ft[HMX_FT_META_VTCM_GUARD];
  metadata[HMX_RS_META_L2_GUARD] = tmp_ft[HMX_FT_META_L2_GUARD];
  metadata[HMX_RS_META_UNTOUCHED] = tmp_ft[HMX_FT_META_UNTOUCHED];
  metadata[HMX_RS_META_BIAS_LOADS] = 4;
  metadata[HMX_RS_META_RS_PAIR] = (int)HMX_RS_EXPECT_RS_PAIR;
  metadata[HMX_RS_META_BIAS_SETS] = (int)HMX_RS_EXPECT_BIAS_SETS;
  metadata[HMX_RS_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_RS_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_RS_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_RS_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_RS_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_RS_META_LOG_LEN] = 3;
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_COUNTS_TOTAL)] =
      tmp_ft[HMX_FT_META_COUNTS_TOTAL];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_COUNTS_PLAIN)] =
      tmp_ft[HMX_FT_META_COUNTS_P];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_COUNTS_B3)] =
      tmp_ft[HMX_FT_META_COUNTS_B];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_RECON_LOOPS)] =
      tmp_ft[HMX_FT_META_RECON_LOOPS];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_RECON_VECTORS)] =
      tmp_ft[HMX_FT_META_RECON_VECTORS];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_MID_TILES)] =
      tmp_ft[HMX_FT_META_MIDKERNEL_TILES];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_MID_VECTORS)] =
      tmp_ft[HMX_FT_META_MIDKERNEL_VECTORS];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_PRO_TILES)] =
      tmp_ft[HMX_FT_META_PROLOGUE_TILES];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_PRO_VECTORS)] =
      tmp_ft[HMX_FT_META_PROLOGUE_VECTORS];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_SYNC)] =
      tmp_ft[HMX_FT_META_SYNC_COUNT];
  total_sync = tmp_ft[HMX_FT_META_SYNC_COUNT];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_FNV_AHI)] =
      tmp_ft[HMX_FT_META_FNV_AHI];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_FNV_ALO)] =
      tmp_ft[HMX_FT_META_FNV_ALO];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_FNV_WHI)] =
      tmp_ft[HMX_FT_META_FNV_WHI];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_FNV_WLO)] =
      tmp_ft[HMX_FT_META_FNV_WLO];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_FNV_PLAIN_ACT)] =
      tmp_ft[HMX_FT_META_FNV_P_ACT];
  metadata[HMX_RS_SUB_META(0, HMX_RS_SUB_FNV_PLAIN_WGT)] =
      tmp_ft[HMX_FT_META_FNV_P_WGT];
  metadata[HMX_RS_META_RESTORE_PRE] = tmp_ft[HMX_FT_META_RESTORE_FNV_PRE];
  metadata[HMX_RS_META_RESTORE_POST] = tmp_ft[HMX_FT_META_RESTORE_FNV_POST];
  metadata[HMX_RS_META_RESTORE_WGT] = tmp_ft[HMX_FT_META_RESTORE_WGT_FNV];
  metadata[HMX_RS_META_RESTORE_MATCH] = tmp_ft[HMX_FT_META_RESTORE_MATCH];
  last_rpre = (uint32_t)tmp_ft[HMX_FT_META_RESTORE_FNV_PRE];
  last_rpost = (uint32_t)tmp_ft[HMX_FT_META_RESTORE_FNV_POST];
  last_rwgt = (uint32_t)tmp_ft[HMX_FT_META_RESTORE_WGT_FNV];
  if (tmp_ft[HMX_FT_META_FAILURE] != HMX_FT_FAIL_NONE) {
    failure = tmp_ft[HMX_FT_META_FAILURE];
    first_bad = tmp_ft[HMX_FT_META_FIRST_BAD];
  }

  /* Address gate for the retained VTCM map and the new L2 arena. */
  if (((uintptr_t)base & 127u) == 0) addr_gate |= 1u;
  if (((HMX_RS_ACT_OFFSET | HMX_RS_WGT_OFFSET | HMX_RS_POS_OFFSET |
        HMX_RS_NEG_OFFSET | HMX_RS_RECON_OFFSET |
        HMX_RS_VTCM_GUARD_LO_OFFSET | HMX_RS_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_RS_BIAS0_OFFSET | HMX_RS_BIAS1_OFFSET) & 255) == 0) addr_gate |= 2u;
  if (HMX_RS_VTCM_USED <= HMX_RS_VTCM_BYTES &&
      HMX_RS_VTCM_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_VTCM_BYTES) addr_gate |= 4u;
  if (((uintptr_t)hmx_rs_l2_arena & 127u) == 0) addr_gate |= 8u;
  if (HMX_RS_L2_ARENA_BYTES == 6400u &&
      HMX_RS_L2_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_L2_ARENA_BYTES) addr_gate |= 16u;
  metadata[HMX_RS_META_ADDRESS_GATE] = (int)addr_gate;
  if (addr_gate != 0x1Fu) {
    metadata[HMX_RS_META_FAILURE] = HMX_RS_FAIL_ADDRESS;
    return HMX_ERR_VTCM;
  }

  /* Re-acquire HVX after Mode49 returns and reload the two bias sets. */
  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_RS_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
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
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b1) : "memory");
  }
  hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_rs_sync(&c1);
  {
    const uint16_t vtcm_lo =
        *(const volatile uint16_t *)(const void *)guard_lo;
    const uint16_t vtcm_hi =
        *(const volatile uint16_t *)(const void *)guard_hi;
    const uint16_t l2_lo =
        *(const volatile uint16_t *)(const void *)l2_guard_lo;
    const uint16_t l2_hi =
        *(const volatile uint16_t *)(const void *)l2_guard_hi;
    metadata[HMX_RS_META_GUARD_ECHO_VTCM] =
        (int)hmx_c2_pack_pair16(vtcm_lo, vtcm_hi);
    metadata[HMX_RS_META_GUARD_ECHO_L2] =
        (int)hmx_c2_pack_pair16(l2_lo, l2_hi);
  }
  hmx_c2_scalar_refill_guard(l2_guard_lo);
  hmx_c2_scalar_refill_guard(l2_guard_hi);
  hmx_rs_sync(&c1);

  /* ---- S1 plain: 2 x 2 output tiles, K=64 split into two k steps. */
  for (s = 0; s < 4; ++s) {
    int rb = (s >> 1) & 1, cb = s & 1;
    hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                      hmx_rs_slot_base(1, 0), 4096, 64, rb, cb,
                      hmx_rs_s1_ahi, hmx_rs_s1_whi, &c1);
  }
  /* S1 B3 */
  for (s = 0; s < 4; ++s) {
    int rb = (s >> 1) & 1, cb = s & 1;
    hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                   hmx_rs_slot_base(1, 1), 4096, 64, rb, cb,
                   hmx_rs_s1_ahi, hmx_rs_s1_alo, hmx_rs_s1_whi,
                   hmx_rs_s1_wlo, &c1);
  }
  /* S2 and S3 each one 32x32 tile, plain then B3. */
  hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                    hmx_rs_slot_base(2, 0), 1024, 32, 0, 0,
                    hmx_rs_s2_ahi, hmx_rs_s2_whi, &c2);
  hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                 hmx_rs_slot_base(2, 1), 1024, 32, 0, 0,
                 hmx_rs_s2_ahi, hmx_rs_s2_alo, hmx_rs_s2_whi,
                 hmx_rs_s2_wlo, &c2);
  hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                    hmx_rs_slot_base(3, 0), 1024, 32, 0, 0,
                    hmx_rs_s3_ahi, hmx_rs_s3_whi, &c3);
  hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                 hmx_rs_slot_base(3, 1), 1024, 32, 0, 0,
                 hmx_rs_s3_ahi, hmx_rs_s3_alo, hmx_rs_s3_whi,
                 hmx_rs_s3_wlo, &c3);
  last_rpre = c3.restore_pre;
  last_rpost = c3.restore_post;
  last_rwgt = c3.restore_wgt;
  if (c1.restore_bad || c2.restore_bad || c3.restore_bad) restore_bad = 1;

  /* Per-sub metadata 1..3. */
  {
    hmx_rs_cnt_t *cc[3] = {&c1, &c2, &c3};
    int sn;
    for (sn = 1; sn <= 3; ++sn) {
      hmx_rs_cnt_t *c = cc[sn - 1];
      const int mx_one_variant = (sn == 1) ? 4 : 1;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_COUNTS_TOTAL)] =
          (int)hmx_c2_pack_counts_a(c->mx, c->mma, c->cvt, c->store);
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_COUNTS_PLAIN)] =
          (int)hmx_c2_pack_counts_a(mx_one_variant, c->mma_plain,
                                     sn == 1 ? 8 : 2, sn == 1 ? 8 : 2);
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_COUNTS_B3)] =
          (int)hmx_c2_pack_counts_a(mx_one_variant, c->mma_b3,
                                     sn == 1 ? 8 : 2, sn == 1 ? 8 : 2);
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_RECON_LOOPS)] = c->recon_loops;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_RECON_VECTORS)] = c->recon_vectors;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_MID_TILES)] = c->midkernel_tiles;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_MID_VECTORS)] = c->midkernel_vectors;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_PRO_TILES)] = c->prologue_tiles;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_PRO_VECTORS)] = c->prologue_vectors;
      metadata[HMX_RS_SUB_META(sn, HMX_RS_SUB_SYNC)] = c->sync;
      total_sync += c->sync;
    }
  }
  metadata[HMX_RS_SUB_META(1, HMX_RS_SUB_FNV_AHI)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s1_ahi, sizeof(hmx_rs_s1_ahi));
  metadata[HMX_RS_SUB_META(1, HMX_RS_SUB_FNV_ALO)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s1_alo, sizeof(hmx_rs_s1_alo));
  metadata[HMX_RS_SUB_META(1, HMX_RS_SUB_FNV_WHI)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s1_whi, sizeof(hmx_rs_s1_whi));
  metadata[HMX_RS_SUB_META(1, HMX_RS_SUB_FNV_WLO)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s1_wlo, sizeof(hmx_rs_s1_wlo));
  metadata[HMX_RS_SUB_META(2, HMX_RS_SUB_FNV_AHI)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s2_ahi, sizeof(hmx_rs_s2_ahi));
  metadata[HMX_RS_SUB_META(2, HMX_RS_SUB_FNV_ALO)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s2_alo, sizeof(hmx_rs_s2_alo));
  metadata[HMX_RS_SUB_META(2, HMX_RS_SUB_FNV_WHI)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s2_whi, sizeof(hmx_rs_s2_whi));
  metadata[HMX_RS_SUB_META(2, HMX_RS_SUB_FNV_WLO)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s2_wlo, sizeof(hmx_rs_s2_wlo));
  metadata[HMX_RS_SUB_META(3, HMX_RS_SUB_FNV_AHI)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s3_ahi, sizeof(hmx_rs_s3_ahi));
  metadata[HMX_RS_SUB_META(3, HMX_RS_SUB_FNV_ALO)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s3_alo, sizeof(hmx_rs_s3_alo));
  metadata[HMX_RS_SUB_META(3, HMX_RS_SUB_FNV_WHI)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s3_whi, sizeof(hmx_rs_s3_whi));
  metadata[HMX_RS_SUB_META(3, HMX_RS_SUB_FNV_WLO)] =
      (int)mode45_fnv1a((const uint8_t *)hmx_rs_s3_wlo, sizeof(hmx_rs_s3_wlo));
  for (s = 1; s <= 3; ++s) {
    metadata[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_PLAIN_ACT)] =
        metadata[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_AHI)];
    metadata[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_PLAIN_WGT)] =
        metadata[HMX_RS_SUB_META(s, HMX_RS_SUB_FNV_WHI)];
  }

  metadata[HMX_RS_META_TOTAL_SYNC] = total_sync;
  metadata[HMX_RS_META_RESTORE_PRE] = (int)last_rpre;
  metadata[HMX_RS_META_RESTORE_POST] = (int)last_rpost;
  metadata[HMX_RS_META_RESTORE_WGT] = (int)last_rwgt;
  metadata[HMX_RS_META_RESTORE_MATCH] =
      (last_rpre == last_rpost && last_rpre == last_rwgt &&
       !restore_bad) ? 1 : 0;

  for (i = 0; i < HMX_RS_TOTAL_SLOTS; ++i)
    if ((uint16_t)results[i] == HMX_RS_OUTPUT_SENTINEL) ++sentinel_hits;
  metadata[HMX_RS_META_SENTINEL_HITS] = sentinel_hits;
  if (sentinel_hits != 0 && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_COUNTS;

  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
      hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) {
    if (failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_GUARD;
  }
  metadata[HMX_RS_META_VTCM_GUARD] =
      hmx_c2_guard_bits(hmx_c2_guard_first_bad_u16(guard_lo, 0) < 0,
                        hmx_c2_guard_first_bad_u16(guard_hi, 0) < 0);
  metadata[HMX_RS_META_L2_GUARD] =
      hmx_c2_guard_bits(hmx_c2_guard_first_bad_u16(l2_guard_lo, 0) < 0,
                        hmx_c2_guard_first_bad_u16(l2_guard_hi, 0) < 0);

  if (hmx_rs_untouched_first_bad(base, &badword) != 0) {
    metadata[HMX_RS_META_UNTOUCHED] = 0;
    if (failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_UNTOUCHED;
  } else {
    metadata[HMX_RS_META_UNTOUCHED] = 1;
  }

  if (restore_bad && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_RESTORE;
  metadata[HMX_RS_META_FAILURE] = failure;
  metadata[HMX_RS_META_FIRST_BAD] = first_bad;
  metadata[HMX_RS_META_CLEANUP] = 0;
  qurt_hvx_unlock();
  return 0;
}

#endif /* HEXATRAIN_HMX_MODE50_RS_H */
