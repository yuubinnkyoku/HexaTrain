// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// ACCUM-CVT1: multi-scale frame, 32x32, 8 seeds x 16 prefixes.
// acc_0=0, acc_n=acc_{n-1}+A_n*W_n. mxclracc once per chain only.
// Every prefix is converted/read to results. plain and B3 are separate
// chains over the same operands and the same oracle.

#ifndef HEXATRAIN_HMX_MODE50_ACCUM_H
#define HEXATRAIN_HMX_MODE50_ACCUM_H

#include "hmx_accum_contract.h"
#include "hmx_accum_cases.h"
/* The shared realshape helper reads ACC twice with bias sets 0 and 1.
   Its second convert (0x1000) has Rs[0]=0 (clear+swap).  For the
   accum-f1 chain both reads must retain: second selector becomes
   0x1001.  Override only this compilation unit; historical headers
   remain untouched. */
#undef HMX_RS_RS_CVT2
#define HMX_RS_RS_CVT2 HMX_ACCUM_RS_CVT2
#include "hmx_mode50_rs.h"

static void hmx_accum_convert_and_read_sel(uint8_t *out_pos, uint8_t *out_neg,
                                           uint8_t *out_recon, int *results,
                                           int slot_base, int cells, int cols,
                                           int row0, int col0,
                                           unsigned cvt1, unsigned cvt2,
                                           hmx_rs_cnt_t *c) {
  const uint32_t out_pos_reg = (uint32_t)(uintptr_t)out_pos;
  const uint32_t out_neg_reg = (uint32_t)(uintptr_t)out_neg;
  const uint32_t wr_rt = HMX_RS_WR_RT;
  int s, o, v;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(cvt1) : "memory");
  ++c->cvt;
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_pos_reg), "r"(wr_rt) : "memory");
  ++c->store;
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(cvt2) : "memory");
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

static void hmx_accum_convert_and_read_dual(uint8_t *out_pos,
                                            uint8_t *out_neg,
                                            uint8_t *out_recon, int *results,
                                            int slot_base, hmx_rs_cnt_t *c) {
  hmx_rs_convert_and_read(out_pos, out_neg, out_recon, results, slot_base,
                          1024, 32, 0, 0, c);
  hmx_accum_convert_and_read_sel(out_pos, out_neg, out_recon, results,
                                 slot_base + HMX_ACCUM_RESULT_INTS64,
                                 1024, 32, 0, 0, HMX_ACCUM_RS_CVT3,
                                 HMX_ACCUM_RS_CVT4, c);
}

static uint32_t hmx_accum_fnv16(const uint16_t *p, int n) {
  return mode45_fnv1a((const uint8_t *)p, (size_t)n * 2);
}

static void hmx_accum_plain_step(uint8_t *act, uint8_t *wgt,
                                 uint8_t *out_pos, uint8_t *out_neg,
                                 uint8_t *out_recon, int *results,
                                 int slot_base, const uint16_t *ahi,
                                 const uint16_t *whi, int first,
                                 int readout, hmx_rs_cnt_t *c) {
  const uint32_t act_reg = (uint32_t)(uintptr_t)act;
  const uint32_t wgt_reg = (uint32_t)(uintptr_t)wgt;
  if (first) { asm volatile("mxclracc.hf\n" ::: "memory"); ++c->mx; }
  hmx_rs_load_act_slice(act, ahi, 32, 0, 0);
  hmx_rs_load_wgt_slice(wgt, whi, 32, 0, 0);
  hmx_rs_sync(c);
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(act_reg), "r"(HMX_RS_ACT_RT),
          "r"(wgt_reg), "r"(HMX_RS_WGT_RT)
      : "memory");
  ++c->mma; ++c->mma_plain;
  if (readout)
    hmx_accum_convert_and_read_dual(out_pos, out_neg, out_recon, results,
                                    slot_base, c);
}

static void hmx_accum_b3_step(uint8_t *act, uint8_t *wgt,
                              uint8_t *out_pos, uint8_t *out_neg,
                              uint8_t *out_recon, int *results,
                              int slot_base, const uint16_t *ahi,
                              const uint16_t *alo, const uint16_t *whi,
                              const uint16_t *wlo, int first,
                              int readout, hmx_rs_cnt_t *c) {
  const uint32_t act_reg = (uint32_t)(uintptr_t)act;
  const uint32_t wgt_reg = (uint32_t)(uintptr_t)wgt;
  uint8_t *const st_alo = hmx_rs_l2_arena + HMX_RS_L2_STAGE_ALO_OFFSET;
  uint8_t *const st_wlo = hmx_rs_l2_arena + HMX_RS_L2_STAGE_WLO_OFFSET;
  uint8_t *const st_whi = hmx_rs_l2_arena + HMX_RS_L2_STAGE_WHI_OFFSET;
  uint32_t restore_pre;
  if (first) { asm volatile("mxclracc.hf\n" ::: "memory"); ++c->mx; }
  hmx_rs_load_act_slice(act, ahi, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_load_wgt_slice(wgt, whi, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_stage_act_slice(st_alo, alo, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  hmx_rs_stage_wgt_slice(st_wlo, wlo, 32, 0, 0);
  ++c->prologue_tiles; c->prologue_vectors += 16;
  restore_pre = hmx_rs_stage_wgt_slice(st_whi, whi, 32, 0, 0);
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
  if (readout)
    hmx_accum_convert_and_read_dual(out_pos, out_neg, out_recon, results,
                                    slot_base, c);
}

static void hmx_accum_put_variant(int *meta, int si, int v,
                                  const hmx_rs_cnt_t *c) {
  int b = HMX_ACCUM_META_COUNT_BASE +
          (si * 2 + v) * HMX_ACCUM_META_COUNT_FIELDS;
  meta[b + HMX_ACCUM_V_MMA] = c->mma;
  meta[b + HMX_ACCUM_V_CVT] = c->cvt;
  meta[b + HMX_ACCUM_V_STORE] = c->store;
  meta[b + HMX_ACCUM_V_SYNC] = c->sync;
  meta[b + HMX_ACCUM_V_MX] = c->mx;
  meta[b + HMX_ACCUM_V_RECON_LOOPS] = c->recon_loops;
  meta[b + HMX_ACCUM_V_RECON_VECTORS] = c->recon_vectors;
  meta[b + HMX_ACCUM_V_PRO_TILES] = c->prologue_tiles;
  meta[b + HMX_ACCUM_V_PRO_VECTORS] = c->prologue_vectors;
  meta[b + HMX_ACCUM_V_MID_TILES] = c->midkernel_tiles;
  meta[b + HMX_ACCUM_V_MID_VECTORS] = c->midkernel_vectors;
  meta[b + HMX_ACCUM_V_MMA_PLAIN] = c->mma_plain;
  meta[b + HMX_ACCUM_V_MMA_B3] = c->mma_b3;
}

static int run_mode50_accum(uint8_t *base, int *results, int *metadata) {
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
  int i, si, n, j;
  int total_sync = 0, init_sync = 0;
  int failure = HMX_RS_FAIL_NONE, first_bad = 0;
  int sentinel_hits = 0, vtcm_guard_bad = 0, l2_guard_bad = 0;
  int restore_bad_seen = 0;
  unsigned int addr_gate = 0;
  uint16_t badword = 0;
  uint32_t last_rpre = 0, last_rpost = 0, last_rwgt = 0;
  uint32_t last_echo_vtcm = 0, last_echo_l2 = 0;

  for (i = 9; i < HMX_ACCUM_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_ACCUM_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_ACCUM_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_ACCUM_META_SCHEMA] = (int)HMX_ACCUM_SCHEMA;
  metadata[HMX_ACCUM_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_ACCUM_MODE, HMX_ACCUM_Q);
  metadata[HMX_ACCUM_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_ACCUM_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_ACCUM_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_ACCUM_META_LOG_LEN] = 3;
  metadata[HMX_ACCUM_META_BIAS_LOADS] = HMX_ACCUM_EXPECT_BIAS_LOADS;
  metadata[HMX_ACCUM_META_RS_PAIR] = (int)HMX_ACCUM_EXPECT_RS_PAIR;
  metadata[HMX_ACCUM_META_RS_PAIR32] = (int)HMX_ACCUM_EXPECT_RS_PAIR32;
  metadata[HMX_ACCUM_META_BIAS_SETS] = (int)HMX_ACCUM_EXPECT_BIAS_SETS;
  metadata[HMX_ACCUM_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_ACCUM_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_ACCUM_META_BIAS2_ADDR] = HMX_ACCUM_BIAS2_OFFSET;
  metadata[HMX_ACCUM_META_BIAS3_ADDR] = HMX_ACCUM_BIAS3_OFFSET;
  metadata[HMX_ACCUM_META_SEED_COUNT] = HMX_ACCUM_NSEEDS;
  metadata[HMX_ACCUM_META_STEP_COUNT] = HMX_ACCUM_K;
  metadata[HMX_ACCUM_META_GATE_POINTS] = HMX_ACCUM_GATE_POINTS;

  for (i = 0; i < HMX_ACCUM_RESULT_INTS; ++i)
    results[i] = (int)HMX_RS_OUTPUT_SENTINEL;

  if (((uintptr_t)base & 127u) == 0) addr_gate |= 1u;
  if (((HMX_RS_ACT_OFFSET | HMX_RS_WGT_OFFSET | HMX_RS_POS_OFFSET |
        HMX_RS_NEG_OFFSET | HMX_RS_RECON_OFFSET |
        HMX_RS_VTCM_GUARD_LO_OFFSET | HMX_RS_VTCM_GUARD_HI_OFFSET) & 127) == 0 &&
      ((HMX_RS_BIAS0_OFFSET | HMX_RS_BIAS1_OFFSET |
        HMX_ACCUM_BIAS2_OFFSET | HMX_ACCUM_BIAS3_OFFSET) & 255) == 0)
    addr_gate |= 2u;
  if (HMX_RS_VTCM_USED <= HMX_RS_VTCM_BYTES &&
      HMX_RS_VTCM_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_VTCM_BYTES) addr_gate |= 4u;
  if (((uintptr_t)hmx_rs_l2_arena & 127u) == 0) addr_gate |= 8u;
  if (HMX_RS_L2_ARENA_BYTES == 6400u &&
      HMX_RS_L2_GUARD_HI_OFFSET + HMX_RS_GUARD_BYTES ==
          HMX_RS_L2_ARENA_BYTES) addr_gate |= 16u;
  metadata[HMX_ACCUM_META_ADDRESS_GATE] = (int)addr_gate;
  if (addr_gate != 0x1Fu) return HMX_ERR_VTCM;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_ACCUM_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
    return HMX_ERR_HVX;
  }
  init_bias20((uint32_t *)(void *)bias0, HMX_B3_R2_SCALE_BITS, 0, 0,
              HMX_B3_R2_SHAPE0);
  init_bias20((uint32_t *)(void *)bias1, HMX_B3_R2_SCALE_BITS, 0, 0,
              HMX_B3_R2_SHAPE4);
  init_bias20((uint32_t *)(void *)out_pos, 0x5000u, 0, 0,
              HMX_B3_R2_SHAPE0);
  init_bias20((uint32_t *)(void *)out_neg, 0x5000u, 0, 0,
              HMX_B3_R2_SHAPE4);
  {
    const uint32_t b0 = (uint32_t)(uintptr_t)bias0;
    const uint32_t b1 = ((uintptr_t)bias1) | 1u;
    const uint32_t b2 = ((uintptr_t)out_pos) | 2u;
    const uint32_t b3 = ((uintptr_t)out_neg) | 3u;
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b0) : "memory");
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b1) : "memory");
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b2) : "memory");
    asm volatile("bias = mxmem2(%0)\n" : : "r"(b3) : "memory");
  }
  hmx_c2_fill_vectors(guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(base + HMX_RS_VTCM_UNTOUCHED_OFFSET, 10, 0);
  qurt_mem_syncht(); ++init_sync;
  last_echo_vtcm = hmx_c2_pack_pair16(
      *(const volatile uint16_t *)(const void *)guard_lo,
      *(const volatile uint16_t *)(const void *)guard_hi);
  last_echo_l2 = hmx_c2_pack_pair16(
      *(const volatile uint16_t *)(const void *)l2_guard_lo,
      *(const volatile uint16_t *)(const void *)l2_guard_hi);
  hmx_c2_scalar_refill_guard(guard_lo);
  hmx_c2_scalar_refill_guard(guard_hi);
  hmx_c2_scalar_refill_guard(l2_guard_lo);
  hmx_c2_scalar_refill_guard(l2_guard_hi);
  qurt_mem_syncht(); ++init_sync;
  metadata[HMX_ACCUM_META_INIT_SYNC] = init_sync;
  total_sync = init_sync;

  for (si = 0; si < HMX_ACCUM_NSEEDS; ++si) {
    hmx_rs_cnt_t cc[2];
    uint32_t echo_vtcm, echo_l2;
    unsigned long long sv = HMX_ACCUM_SEEDS[si];
    const int stride = 16 * HMX_ACCUM_CELLS;
    const uint16_t *ah = hmx_accum_ahi + si * stride;
    const uint16_t *al = hmx_accum_alo + si * stride;
    const uint16_t *wh = hmx_accum_whi + si * stride;
    const uint16_t *wl = hmx_accum_wlo + si * stride;
    memset(cc, 0, sizeof(cc));
    metadata[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_LO] =
        (int)(unsigned)(sv & 0xFFFFFFFFull);
    metadata[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_HI] =
        (int)(unsigned)(sv >> 32);
    for (j = 0; j < HMX_ACCUM_K; ++j) {
      metadata[HMX_ACCUM_META_FNV_BASE + (si * HMX_ACCUM_K + j) * 4 + 0] =
          (int)hmx_accum_fnv16(ah + j * 1024, 1024);
      metadata[HMX_ACCUM_META_FNV_BASE + (si * HMX_ACCUM_K + j) * 4 + 1] =
          (int)hmx_accum_fnv16(al + j * 1024, 1024);
      metadata[HMX_ACCUM_META_FNV_BASE + (si * HMX_ACCUM_K + j) * 4 + 2] =
          (int)hmx_accum_fnv16(wh + j * 1024, 1024);
      metadata[HMX_ACCUM_META_FNV_BASE + (si * HMX_ACCUM_K + j) * 4 + 3] =
          (int)hmx_accum_fnv16(wl + j * 1024, 1024);
    }
    hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_RS_GUARD_SENTINEL);
    hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_RS_GUARD_SENTINEL);
    hmx_rs_sync(&cc[1]);
    echo_vtcm = hmx_c2_pack_pair16(
        *(const volatile uint16_t *)(const void *)guard_lo,
        *(const volatile uint16_t *)(const void *)guard_hi);
    echo_l2 = hmx_c2_pack_pair16(
        *(const volatile uint16_t *)(const void *)l2_guard_lo,
        *(const volatile uint16_t *)(const void *)l2_guard_hi);
    metadata[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_ECHO_VTCM] =
        (int)echo_vtcm;
    metadata[HMX_ACCUM_META_SEED_BASE + si * 4 + HMX_ACCUM_META_SEED_ECHO_L2] =
        (int)echo_l2;
    if (echo_vtcm != HMX_ACCUM_EXPECT_ECHO) vtcm_guard_bad = 1;
    if (echo_l2 != HMX_ACCUM_EXPECT_ECHO) l2_guard_bad = 1;
    hmx_c2_scalar_refill_guard(l2_guard_lo);
    hmx_c2_scalar_refill_guard(l2_guard_hi);
    hmx_rs_sync(&cc[1]);

    /* Fresh-chain read-frequency control: for each prefix n, start from
       a cleared ACC and run the first n steps with NO intermediate
       convert/store/readback. Only the last step of that fresh chain
       performs the retained two-convert readout. */
    for (n = 1; n <= HMX_ACCUM_K; ++n) {
      for (j = 0; j < n; ++j) {
        const int slot = (((si * 2) * HMX_ACCUM_K) + (n - 1)) * 3 * 1024;
        hmx_accum_plain_step(act, wgt, out_pos, out_neg, out_recon,
                             results, slot, ah + j * 1024,
                             wh + j * 1024, j == 0, j == n - 1, &cc[0]);
      }
    }
    for (n = 1; n <= HMX_ACCUM_K; ++n) {
      for (j = 0; j < n; ++j) {
        const int slot = (((si * 2 + 1) * HMX_ACCUM_K) + (n - 1)) * 3 * 1024;
        hmx_accum_b3_step(act, wgt, out_pos, out_neg, out_recon, results,
                          slot, ah + j * 1024, al + j * 1024,
                          wh + j * 1024, wl + j * 1024,
                          j == 0, j == n - 1, &cc[1]);
      }
    }
    hmx_accum_put_variant(metadata, si, 0, &cc[0]);
    hmx_accum_put_variant(metadata, si, 1, &cc[1]);
    total_sync += cc[0].sync + cc[1].sync;
    if (cc[0].restore_bad || cc[1].restore_bad) restore_bad_seen = 1;
    last_rpre = cc[1].restore_pre;
    last_rpost = cc[1].restore_post;
    last_rwgt = cc[1].restore_wgt;
    last_echo_vtcm = echo_vtcm;
    last_echo_l2 = echo_l2;
    if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
        hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) vtcm_guard_bad = 1;
    if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
        hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) l2_guard_bad = 1;
  }

  for (i = 0; i < HMX_ACCUM_RESULT_INTS; ++i)
    if ((uint16_t)results[i] == HMX_RS_OUTPUT_SENTINEL) ++sentinel_hits;
  metadata[HMX_ACCUM_META_SENTINEL_HITS] = sentinel_hits;
  metadata[HMX_ACCUM_META_TOTAL_SYNC] = total_sync;
  metadata[HMX_ACCUM_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_ACCUM_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_ACCUM_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  if (!metadata[HMX_ACCUM_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  if (restore_bad_seen && failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_RESTORE;
  if (sentinel_hits && failure == HMX_RS_FAIL_NONE) failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_ACCUM_META_FAILURE] = failure;
  metadata[HMX_ACCUM_META_FIRST_BAD] = first_bad;
  metadata[HMX_ACCUM_META_RESTORE_PRE] = (int)last_rpre;
  metadata[HMX_ACCUM_META_RESTORE_POST] = (int)last_rpost;
  metadata[HMX_ACCUM_META_RESTORE_WGT] = (int)last_rwgt;
  metadata[HMX_ACCUM_META_RESTORE_MATCH] =
      (last_rpre == last_rpost && last_rpre == last_rwgt &&
       !restore_bad_seen) ? 1 : 0;
  metadata[HMX_ACCUM_META_GUARD_ECHO_VTCM] = (int)last_echo_vtcm;
  metadata[HMX_ACCUM_META_GUARD_ECHO_L2] = (int)last_echo_l2;
  metadata[HMX_ACCUM_META_CLEANUP] = 0;
  qurt_hvx_unlock();
  return 0;
}

#endif
