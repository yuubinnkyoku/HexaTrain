// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Mode 49 — full-tile B3+R2 device trial, revision 1 (2026-12-20).
// Included by probe_dsp.c after the Mode 48 N1 handler.
//
// One invocation runs Subcase P (Plain+R2, 1 MMA) then Subcase B (B3+R2,
// 3 MMA with the CPU-preregistered streaming/Whi-restore sequence).  The
// CPU-preregistered VTCM map (10,752 B used) is kept verbatim; its 1,536 B
// margin is guarded.  The 3 x 2 KiB L2 stage is followed by two 128 B guards.
//
// This file uses the C2 rev4 guard echo/refill and the N1 rev3 corrected
// bias-set index (bias1_reg | 1u).

#ifndef HEXATRAIN_HMX_MODE49_FT_H
#define HEXATRAIN_HMX_MODE49_FT_H

#include "hmx_ft_contract.h"
#include "hmx_ft_cases.h"

static uint8_t hmx_ft_l2_arena[HMX_FT_L2_ARENA_BYTES]
    __attribute__((aligned(128)));

static void hmx_ft_pack_act_scratch(const uint16_t *src) {
  int s, i;
  for (s = 0; s < 32; ++s) {
    for (i = 0; i < 32; ++i) {
      hmx_c2_act_local[hmx_b3_r2_act_u16(s, i)] = src[s * 32 + i];
    }
  }
}

static void hmx_ft_pack_wgt_scratch(const uint16_t *src) {
  int o, i;
  for (o = 0; o < 32; ++o) {
    for (i = 0; i < 32; ++i) {
      hmx_c2_wgt_local[hmx_b3_r2_wgt_u16(o, i)] = src[o * 32 + i];
    }
  }
}

/* Pack decoded-order src in the local aligned buffer and copy it with the
 * same 16 x 128 B vmem loop shape as the C2/N1 handlers. */
static uint32_t hmx_ft_load_act(uint8_t *dst, const uint16_t *src) {
  hmx_ft_pack_act_scratch(src);
  hmx_c2_pack_tile(dst, hmx_c2_act_local);
  return mode45_fnv1a((const uint8_t *)hmx_c2_act_local, 2048);
}

static uint32_t hmx_ft_load_wgt(uint8_t *dst, const uint16_t *src) {
  hmx_ft_pack_wgt_scratch(src);
  hmx_c2_pack_tile(dst, hmx_c2_wgt_local);
  return mode45_fnv1a((const uint8_t *)hmx_c2_wgt_local, 2048);
}

static uint32_t hmx_ft_stage_act(uint8_t *dst, const uint16_t *src) {
  hmx_ft_pack_act_scratch(src);
  memcpy(dst, hmx_c2_act_local, 2048);
  return mode45_fnv1a((const uint8_t *)hmx_c2_act_local, 2048);
}

static uint32_t hmx_ft_stage_wgt(uint8_t *dst, const uint16_t *src) {
  hmx_ft_pack_wgt_scratch(src);
  memcpy(dst, hmx_c2_wgt_local, 2048);
  return mode45_fnv1a((const uint8_t *)hmx_c2_wgt_local, 2048);
}

static unsigned hmx_ft_untouched_first_bad(const uint8_t *base,
                                            uint16_t *word) {
  int i;
  for (i = 0; i < HMX_FT_VTCM_UNTOUCHED_BYTES; ++i) {
    if (base[HMX_FT_VTCM_UNTOUCHED_OFFSET + i] != 0) {
      if (word) *word = (uint16_t)base[HMX_FT_VTCM_UNTOUCHED_OFFSET + i];
      return (unsigned)(HMX_FT_VTCM_UNTOUCHED_OFFSET + i);
    }
  }
  return 0;
}

static int run_mode49_fulltile(uint8_t *base, int *results, int *metadata) {
  uint8_t *const act = base + HMX_FT_ACT_OFFSET;
  uint8_t *const wgt = base + HMX_FT_WGT_OFFSET;
  uint8_t *const out_pos = base + HMX_FT_POS_OFFSET;
  uint8_t *const out_neg = base + HMX_FT_NEG_OFFSET;
  uint8_t *const out_recon = base + HMX_FT_RECON_OFFSET;
  uint8_t *const bias0 = base + HMX_FT_BIAS0_OFFSET;
  uint8_t *const bias1 = base + HMX_FT_BIAS1_OFFSET;
  uint8_t *const guard_lo = base + HMX_FT_VTCM_GUARD_LO_OFFSET;
  uint8_t *const guard_hi = base + HMX_FT_VTCM_GUARD_HI_OFFSET;
  uint8_t *const st_alo = hmx_ft_l2_arena + HMX_FT_L2_STAGE_ALO_OFFSET;
  uint8_t *const st_wlo = hmx_ft_l2_arena + HMX_FT_L2_STAGE_WLO_OFFSET;
  uint8_t *const st_whi = hmx_ft_l2_arena + HMX_FT_L2_STAGE_WHI_OFFSET;
  uint8_t *const l2_guard_lo =
      hmx_ft_l2_arena + HMX_FT_L2_GUARD_LO_OFFSET;
  uint8_t *const l2_guard_hi =
      hmx_ft_l2_arena + HMX_FT_L2_GUARD_HI_OFFSET;
  uint32_t bias0_reg, bias1_reg, act_reg, wgt_reg;
  const uint32_t out_pos_reg = (uint32_t)(uintptr_t)out_pos;
  const uint32_t out_neg_reg = (uint32_t)(uintptr_t)out_neg;
  const uint32_t wr_rt = HMX_FT_WR_RT;
  int hvx_lock;
  int s, o, i, v;
  int count_mx = 0, count_mma = 0, count_cvt = 0, count_store = 0;
  int count_mma_p = 0, count_mma_b = 0;
  int recon_loops = 0, recon_vectors = 0;
  int sync_count = 0;
  int prologue_tiles = 0, prologue_vectors = 0;
  int midkernel_tiles = 0, midkernel_vectors = 0;
  int vtcm_guard_fail = 0, l2_guard_fail = 0;
  int untouched = 0, sentinel_hits = 0;
  int failure = HMX_FT_FAIL_NONE;
  unsigned int addr_gate = 0;
  int first_bad = 0;
  uint16_t badword = 0;
  uint32_t fnv_p_act = 0, fnv_p_wgt = 0;
  uint32_t fnv_ahi = 0, fnv_alo = 0, fnv_whi = 0, fnv_wlo = 0;
  uint32_t restore_pre = 0, restore_post = 0, restore_wgt = 0;

  metadata[HMX_FT_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_FT_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_FT_META_SCHEMA] = (int)HMX_FT_SCHEMA;
  metadata[HMX_FT_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_FT_MODE, HMX_FT_Q);
  metadata[HMX_FT_META_FAILURE] = HMX_FT_FAIL_NONE;
  metadata[HMX_FT_META_FIRST_BAD] = 0;
  metadata[HMX_FT_META_ADDRESS_GATE] = 0;
  metadata[HMX_FT_META_CLEANUP] = 0;
  metadata[HMX_FT_META_COUNTS_TOTAL] = 0;
  metadata[HMX_FT_META_COUNTS_P] = 0;
  metadata[HMX_FT_META_COUNTS_B] = 0;
  metadata[HMX_FT_META_RECON_LOOPS] = 0;
  metadata[HMX_FT_META_RECON_VECTORS] = 0;
  metadata[HMX_FT_META_BIAS_LOADS] = 0;
  metadata[HMX_FT_META_RS_PAIR] = 0;
  metadata[HMX_FT_META_BIAS_SETS] = 0;
  metadata[HMX_FT_META_BIAS0_ADDR] = 0;
  metadata[HMX_FT_META_BIAS1_ADDR] = 0;
  metadata[HMX_FT_META_VTCM_GUARD] = 0;
  metadata[HMX_FT_META_L2_GUARD] = 0;
  metadata[HMX_FT_META_UNTOUCHED] = 0;
  metadata[HMX_FT_META_GUARD_ECHO_VTCM] = 0;
  metadata[HMX_FT_META_GUARD_ECHO_L2] = 0;
  metadata[HMX_FT_META_LOG0] = 0;
  metadata[HMX_FT_META_LOG1] = 0;
  metadata[HMX_FT_META_LOG2] = 0;
  metadata[HMX_FT_META_LOG_LEN] = 0;
  metadata[HMX_FT_META_RESTORE_FNV_PRE] = 0;
  metadata[HMX_FT_META_RESTORE_FNV_POST] = 0;
  metadata[HMX_FT_META_RESTORE_WGT_FNV] = 0;
  metadata[HMX_FT_META_RESTORE_MATCH] = 0;
  metadata[HMX_FT_META_MIDKERNEL_TILES] = 0;
  metadata[HMX_FT_META_MIDKERNEL_VECTORS] = 0;
  metadata[HMX_FT_META_PROLOGUE_TILES] = 0;
  metadata[HMX_FT_META_PROLOGUE_VECTORS] = 0;
  metadata[HMX_FT_META_FNV_P_ACT] = 0;
  metadata[HMX_FT_META_FNV_P_WGT] = 0;
  metadata[HMX_FT_META_FNV_AHI] = 0;
  metadata[HMX_FT_META_FNV_ALO] = 0;
  metadata[HMX_FT_META_FNV_WHI] = 0;
  metadata[HMX_FT_META_FNV_WLO] = 0;
  metadata[HMX_FT_META_SYNC_COUNT] = 0;
  metadata[51] = 0; /* sentinel-hit observation (set below) */

  hvx_lock = qurt_hvx_lock(QURT_HVX_MODE_128B);
  if (hvx_lock) {
    metadata[HMX_FT_META_FAILURE] = HMX_FT_FAIL_HVX_LOCK;
    return HMX_ERR_HVX;
  }

  /* Static-address gate, same 5-bit structure as C2/N1. */
  if (((uintptr_t)base & 127u) == 0) addr_gate |= 1u;
  if (((HMX_FT_ACT_OFFSET | HMX_FT_WGT_OFFSET | HMX_FT_POS_OFFSET |
        HMX_FT_NEG_OFFSET | HMX_FT_RECON_OFFSET |
        HMX_FT_VTCM_GUARD_LO_OFFSET | HMX_FT_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_FT_BIAS0_OFFSET | HMX_FT_BIAS1_OFFSET) & 255) == 0) {
    addr_gate |= 2u;
  }
  if (HMX_FT_VTCM_USED <= HMX_FT_VTCM_BYTES &&
      HMX_FT_VTCM_GUARD_HI_OFFSET + HMX_FT_GUARD_BYTES ==
          HMX_FT_VTCM_BYTES) {
    addr_gate |= 4u;
  }
  if (((uintptr_t)hmx_ft_l2_arena & 127u) == 0) addr_gate |= 8u;
  if (HMX_FT_L2_ARENA_BYTES == 6400u &&
      HMX_FT_L2_GUARD_HI_OFFSET + HMX_FT_GUARD_BYTES ==
          HMX_FT_L2_ARENA_BYTES) {
    addr_gate |= 16u;
  }
  metadata[HMX_FT_META_ADDRESS_GATE] = (int)addr_gate;
  if (addr_gate != 0x1Fu) {
    metadata[HMX_FT_META_FAILURE] = HMX_FT_FAIL_ADDRESS;
    qurt_hvx_unlock();
    return HMX_ERR_VTCM;
  }

  init_bias20((uint32_t *)(void *)bias0, HMX_B3_R2_SCALE_BITS, 0, 0,
              HMX_B3_R2_SHAPE0);
  init_bias20((uint32_t *)(void *)bias1, HMX_B3_R2_SCALE_BITS, 0, 0,
              HMX_B3_R2_SHAPE4);
  bias0_reg = (uint32_t)(uintptr_t)bias0;
  bias1_reg = ((uintptr_t)bias1) | 1u; /* N1 rev3: set index 1 */
  act_reg = (uint32_t)(uintptr_t)act;
  wgt_reg = (uint32_t)(uintptr_t)wgt;
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias0_reg) : "memory");
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias1_reg) : "memory");
  metadata[HMX_FT_META_BIAS_LOADS] = 2;

  /* Fill the registered output sentinels, both guards, and zero untouched. */
  hmx_c2_fill_vectors(out_pos, 16, HMX_FT_OUTPUT_SENTINEL);
  hmx_c2_fill_vectors(out_neg, 16, HMX_FT_OUTPUT_SENTINEL);
  hmx_c2_fill_vectors(out_recon, 16, HMX_FT_OUTPUT_SENTINEL);
  hmx_c2_fill_vectors(guard_lo, 1, HMX_FT_GUARD_SENTINEL);
  hmx_c2_fill_vectors(guard_hi, 1, HMX_FT_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_FT_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_FT_GUARD_SENTINEL);
  hmx_c2_fill_vectors(base + HMX_FT_VTCM_UNTOUCHED_OFFSET, 10, 0);
  qurt_mem_syncht();
  ++sync_count;

  {
    const uint16_t echo_lo =
        *(const volatile uint16_t *)(const void *)guard_lo;
    const uint16_t echo_hi =
        *(const volatile uint16_t *)(const void *)guard_hi;
    const uint16_t echo_l2_lo =
        *(const volatile uint16_t *)(const void *)l2_guard_lo;
    const uint16_t echo_l2_hi =
        *(const volatile uint16_t *)(const void *)l2_guard_hi;
    metadata[HMX_FT_META_GUARD_ECHO_VTCM] =
        (int)hmx_c2_pack_pair16(echo_lo, echo_hi);
    metadata[HMX_FT_META_GUARD_ECHO_L2] =
        (int)hmx_c2_pack_pair16(echo_l2_lo, echo_l2_hi);
  }
  hmx_c2_scalar_refill_guard(guard_lo);
  hmx_c2_scalar_refill_guard(guard_hi);
  hmx_c2_scalar_refill_guard(l2_guard_lo);
  hmx_c2_scalar_refill_guard(l2_guard_hi);
  qurt_mem_syncht();
  ++sync_count;

  /* ---------------- Subcase P: Plain + R2 ---------------- */
  fnv_p_act = hmx_ft_load_act(act, hmx_ft_a_plain);
  fnv_p_wgt = hmx_ft_load_wgt(wgt, hmx_ft_w_plain);
  qurt_mem_syncht(); ++sync_count;

  asm volatile("mxclracc.hf\n" ::: "memory"); ++count_mx;
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_FT_ACT_RT),
          "r"(wgt_reg), "r"(HMX_FT_WGT_RT)
      : "memory");
  ++count_mma; ++count_mma_p;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_FT_RS_CVT1) : "memory");
  ++count_cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_pos_reg), "r"(wr_rt) : "memory");
  ++count_store;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_FT_RS_CVT2) : "memory");
  ++count_cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_neg_reg), "r"(wr_rt) : "memory");
  ++count_store;
  qurt_mem_syncht(); ++sync_count;

  for (v = 0; v < 16; ++v) {
    const HVX_Vector pv = *(const HVX_Vector *)(out_pos + v * 128);
    const HVX_Vector nv = *(const HVX_Vector *)(out_neg + v * 128);
    *(HVX_Vector *)(out_recon + v * 128) = Q6_Vhf_vsub_VhfVhf(pv, nv);
  }
  ++recon_loops; recon_vectors += 16;
  qurt_mem_syncht(); ++sync_count;

  for (s = 0; s < 32; ++s) {
    for (o = 0; o < 32; ++o) {
      const int didx = s * 32 + o;
      const int sidx = (s >> 1) * 64 + o * 2 + (s & 1);
      results[didx] = (int)((const uint16_t *)(const void *)out_pos)[sidx];
      results[1024 + didx] =
          (int)((const uint16_t *)(const void *)out_neg)[sidx];
      results[2048 + didx] =
          (int)((const uint16_t *)(const void *)out_recon)[sidx];
    }
  }

  /* Reset output sentinels before the B3 subcase overwrites them. */
  hmx_c2_fill_vectors(out_pos, 16, HMX_FT_OUTPUT_SENTINEL);
  hmx_c2_fill_vectors(out_neg, 16, HMX_FT_OUTPUT_SENTINEL);
  hmx_c2_fill_vectors(out_recon, 16, HMX_FT_OUTPUT_SENTINEL);
  qurt_mem_syncht(); ++sync_count;

  /* ---------------- Subcase B: B3 + R2 (streaming) ---------------- */
  fnv_ahi = hmx_ft_load_act(act, hmx_ft_ahi); ++prologue_tiles;
  fnv_whi = hmx_ft_load_wgt(wgt, hmx_ft_whi); ++prologue_tiles;
  fnv_alo = hmx_ft_stage_act(st_alo, hmx_ft_alo); ++prologue_tiles;
  fnv_wlo = hmx_ft_stage_wgt(st_wlo, hmx_ft_wlo); ++prologue_tiles;
  restore_pre = hmx_ft_stage_wgt(st_whi, hmx_ft_whi); ++prologue_tiles;
  prologue_vectors = prologue_tiles * 16;
  qurt_mem_syncht(); ++sync_count;

  asm volatile("mxclracc.hf\n" ::: "memory"); ++count_mx;
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_FT_ACT_RT),
          "r"(wgt_reg), "r"(HMX_FT_WGT_RT)
      : "memory");
  ++count_mma; ++count_mma_b;
  qurt_mem_syncht(); ++sync_count;   /* MMA #1 before Wlo overwrites wgt */

  hmx_c2_pack_tile(wgt, (const uint16_t *)(const void *)st_wlo);
  ++midkernel_tiles; midkernel_vectors += 16;
  qurt_mem_syncht(); ++sync_count;
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_FT_ACT_RT),
          "r"(wgt_reg), "r"(HMX_FT_WGT_RT)
      : "memory");
  ++count_mma; ++count_mma_b;
  qurt_mem_syncht(); ++sync_count;   /* MMA #2 before Alo/Whi restore */

  hmx_c2_pack_tile(act, (const uint16_t *)(const void *)st_alo);
  hmx_c2_pack_tile(wgt, (const uint16_t *)(const void *)st_whi);
  ++midkernel_tiles; midkernel_tiles += 2;
  midkernel_vectors += 32;
  qurt_mem_syncht(); ++sync_count;

  restore_post = mode45_fnv1a(st_whi, 2048);
  restore_wgt = mode45_fnv1a(wgt, 2048);

  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_FT_ACT_RT),
          "r"(wgt_reg), "r"(HMX_FT_WGT_RT)
      : "memory");
  ++count_mma; ++count_mma_b;
  qurt_mem_syncht(); ++sync_count;   /* MMA #3 before convert */
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_FT_RS_CVT1) : "memory");
  ++count_cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_pos_reg), "r"(wr_rt) : "memory");
  ++count_store;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_FT_RS_CVT2) : "memory");
  ++count_cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_neg_reg), "r"(wr_rt) : "memory");
  ++count_store;
  qurt_mem_syncht(); ++sync_count;

  for (v = 0; v < 16; ++v) {
    const HVX_Vector pv = *(const HVX_Vector *)(out_pos + v * 128);
    const HVX_Vector nv = *(const HVX_Vector *)(out_neg + v * 128);
    *(HVX_Vector *)(out_recon + v * 128) = Q6_Vhf_vsub_VhfVhf(pv, nv);
  }
  ++recon_loops; recon_vectors += 16;
  qurt_mem_syncht(); ++sync_count;

  for (s = 0; s < 32; ++s) {
    for (o = 0; o < 32; ++o) {
      const int didx = s * 32 + o;
      const int sidx = (s >> 1) * 64 + o * 2 + (s & 1);
      results[3072 + didx] = (int)((const uint16_t *)(const void *)out_pos)[sidx];
      results[3072 + 1024 + didx] =
          (int)((const uint16_t *)(const void *)out_neg)[sidx];
      results[3072 + 2048 + didx] =
          (int)((const uint16_t *)(const void *)out_recon)[sidx];
    }
  }

  for (i = 0; i < HMX_FT_RESULT_SLOTS; ++i) {
    if ((uint16_t)results[i] == HMX_FT_OUTPUT_SENTINEL) ++sentinel_hits;
  }
  metadata[HMX_FT_META_SENTINEL_HITS] = sentinel_hits;

  if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0) {
    vtcm_guard_fail |= 1;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_VTCM_LO);
    failure = HMX_FT_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) {
    vtcm_guard_fail |= 2;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_VTCM_HI);
    failure = HMX_FT_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0) {
    l2_guard_fail |= 1;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_L2_LO);
    failure = HMX_FT_FAIL_GUARD;
  }
  if (hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) {
    l2_guard_fail |= 2;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_L2_HI);
    failure = HMX_FT_FAIL_GUARD;
  }
  metadata[HMX_FT_META_VTCM_GUARD] =
      hmx_c2_guard_bits(vtcm_guard_fail == 0, (vtcm_guard_fail & 2) == 0);
  metadata[HMX_FT_META_L2_GUARD] =
      hmx_c2_guard_bits(l2_guard_fail == 0, (l2_guard_fail & 2) == 0);

  if (hmx_ft_untouched_first_bad(base, &badword) != 0) {
    untouched = 0;
    if (first_bad == 0)
      first_bad = (int)hmx_mode47_first_bad_pack(
          (int)badword, HMX_C2_GUARD_REGION_UNTOUCHED);
    if (failure == HMX_FT_FAIL_NONE) failure = HMX_FT_FAIL_UNTOUCHED;
  } else {
    untouched = 1;
  }
  metadata[HMX_FT_META_UNTOUCHED] = untouched;

  if (restore_pre != HMX_FT_FNV_WHI || restore_post != HMX_FT_FNV_WHI ||
      restore_wgt != HMX_FT_FNV_WHI) {
    if (failure == HMX_FT_FAIL_NONE) failure = HMX_FT_FAIL_RESTORE;
  }
  metadata[HMX_FT_META_RESTORE_FNV_PRE] = (int)restore_pre;
  metadata[HMX_FT_META_RESTORE_FNV_POST] = (int)restore_post;
  metadata[HMX_FT_META_RESTORE_WGT_FNV] = (int)restore_wgt;
  metadata[HMX_FT_META_RESTORE_MATCH] =
      (restore_pre == HMX_FT_FNV_WHI && restore_post == HMX_FT_FNV_WHI &&
       restore_wgt == HMX_FT_FNV_WHI) ? 1 : 0;

  metadata[HMX_FT_META_LOG0] = (int)HMX_FT_OPERAND_LOG_AHI_WHI;
  metadata[HMX_FT_META_LOG1] = (int)HMX_FT_OPERAND_LOG_AHI_WLO;
  metadata[HMX_FT_META_LOG2] = (int)HMX_FT_OPERAND_LOG_ALO_WHI;
  metadata[HMX_FT_META_LOG_LEN] = 3;
  metadata[HMX_FT_META_MIDKERNEL_TILES] = midkernel_tiles;
  metadata[HMX_FT_META_MIDKERNEL_VECTORS] = midkernel_vectors;
  metadata[HMX_FT_META_PROLOGUE_TILES] = prologue_tiles;
  metadata[HMX_FT_META_PROLOGUE_VECTORS] = prologue_vectors;
  metadata[HMX_FT_META_FNV_P_ACT] = (int)fnv_p_act;
  metadata[HMX_FT_META_FNV_P_WGT] = (int)fnv_p_wgt;
  metadata[HMX_FT_META_FNV_AHI] = (int)fnv_ahi;
  metadata[HMX_FT_META_FNV_ALO] = (int)fnv_alo;
  metadata[HMX_FT_META_FNV_WHI] = (int)fnv_whi;
  metadata[HMX_FT_META_FNV_WLO] = (int)fnv_wlo;

  metadata[HMX_FT_META_COUNTS_TOTAL] =
      (int)hmx_c2_pack_counts_a(count_mx, count_mma, count_cvt, count_store);
  metadata[HMX_FT_META_COUNTS_P] =
      (int)hmx_c2_pack_counts_a(1, count_mma_p, 2, 2);
  metadata[HMX_FT_META_COUNTS_B] =
      (int)hmx_c2_pack_counts_a(1, count_mma_b, 2, 2);
  metadata[HMX_FT_META_RECON_LOOPS] = recon_loops;
  metadata[HMX_FT_META_RECON_VECTORS] = recon_vectors;
  metadata[HMX_FT_META_RS_PAIR] =
      (int)hmx_c2_pack_pair16(HMX_FT_RS_CVT1, HMX_FT_RS_CVT2);
  metadata[HMX_FT_META_BIAS_SETS] = (int)(0u | (1u << 8));
  metadata[HMX_FT_META_BIAS0_ADDR] = HMX_FT_BIAS0_OFFSET;
  metadata[HMX_FT_META_BIAS1_ADDR] = HMX_FT_BIAS1_OFFSET;
  metadata[HMX_FT_META_SYNC_COUNT] = sync_count;
  metadata[HMX_FT_META_FIRST_BAD] = first_bad;
  metadata[HMX_FT_META_FAILURE] = failure;

  qurt_hvx_unlock();
  return 0;
}

#endif /* HEXATRAIN_HMX_MODE49_FT_H */
