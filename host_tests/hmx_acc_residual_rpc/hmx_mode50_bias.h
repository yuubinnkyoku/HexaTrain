// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Bias-1: Mode 50 realshape body, N=8 independent seeds in one invocation.
// Each seed runs S0->S1->S2->S3 (plain then B3) and gets the registered
// per-seed guard protocol.  Results: 8 * 43,008 slots.

#ifndef HEXATRAIN_HMX_MODE50_BIAS_H
#define HEXATRAIN_HMX_MODE50_BIAS_H

#include "hmx_bias_contract.h"
#include "hmx_bias_cases.h"
#include "hmx_mode50_rs.h"

static uint32_t hmx_bias_fnv16(const uint16_t *p, int n) {
  return mode45_fnv1a((const uint8_t *)p, (size_t)n * 2);
}

static unsigned long long hmx_bias_seed_value(int si) {
  return HMX_BIAS_SEEDS[si];
}

static void hmx_bias_fill_sub_meta(int *meta, int si, int sub,
                                   const hmx_rs_cnt_t *c,
                                   const uint16_t *ahi, const uint16_t *alo,
                                   const uint16_t *whi, const uint16_t *wlo,
                                   int ncell) {
  unsigned f[4];
  f[0] = hmx_bias_fnv16(ahi, ncell);
  f[1] = hmx_bias_fnv16(alo, ncell);
  f[2] = hmx_bias_fnv16(whi, ncell);
  f[3] = hmx_bias_fnv16(wlo, ncell);
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_TOTAL)] =
      (int)hmx_c2_pack_counts_a(c->mx, c->mma, c->cvt, c->store);
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_PLAIN)] =
      (int)hmx_c2_pack_counts_a(c->mx / 2, c->mma_plain,
                                c->cvt / 2, c->store / 2);
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_COUNTS_B3)] =
      (int)hmx_c2_pack_counts_a(c->mx / 2, c->mma_b3,
                                c->cvt / 2, c->store / 2);
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_RECON_LOOPS)] =
      c->recon_loops;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_RECON_VECTORS)] =
      c->recon_vectors;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_MID_TILES)] =
      c->midkernel_tiles;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_MID_VECTORS)] =
      c->midkernel_vectors;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_PRO_TILES)] =
      c->prologue_tiles;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_PRO_VECTORS)] =
      c->prologue_vectors;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_SYNC)] = c->sync;
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_AHI)] = (int)f[0];
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_ALO)] = (int)f[1];
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_WHI)] = (int)f[2];
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_WLO)] = (int)f[3];
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_PLAIN_ACT)] = (int)f[0];
  meta[HMX_BIAS_SUB_META(si, sub, HMX_BIAS_SUB_FNV_PLAIN_WGT)] = (int)f[2];
}

static int run_mode50_bias(uint8_t *base, int *results, int *metadata) {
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
  int i, sub, si, s;
  int total_sync = 0, init_sync = 0;
  int failure = HMX_RS_FAIL_NONE;
  int first_bad = 0;
  int sentinel_hits = 0;
  int vtcm_guard_bad = 0, l2_guard_bad = 0;
  int restore_bad_seen = 0;
  unsigned int addr_gate = 0;
  uint16_t badword = 0;
  uint32_t last_rpre = 0, last_rpost = 0, last_rwgt = 0;
  uint32_t last_echo_vtcm = 0, last_echo_l2 = 0;

  for (i = 9; i < HMX_BIAS_METADATA_LEN; ++i) metadata[i] = 0;
  metadata[HMX_BIAS_META_BUILD_ID] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_BIAS_META_BUILD_ID2] = (int)HMX_PROBE_BUILD_ID;
  metadata[HMX_BIAS_META_SCHEMA] = (int)HMX_BIAS_SCHEMA;
  metadata[HMX_BIAS_META_SELECTOR] =
      (int)hmx_c2_pack_selector(HMX_BIAS_MODE, HMX_BIAS_Q);
  metadata[HMX_BIAS_META_LOG0] = (int)HMX_RS_OPERAND_LOG_AHI_WHI;
  metadata[HMX_BIAS_META_LOG1] = (int)HMX_RS_OPERAND_LOG_AHI_WLO;
  metadata[HMX_BIAS_META_LOG2] = (int)HMX_RS_OPERAND_LOG_ALO_WHI;
  metadata[HMX_BIAS_META_LOG_LEN] = 3;
  metadata[HMX_BIAS_META_BIAS_LOADS] = 2;
  metadata[HMX_BIAS_META_RS_PAIR] = (int)HMX_BIAS_EXPECT_RS_PAIR;
  metadata[HMX_BIAS_META_BIAS_SETS] = (int)HMX_BIAS_EXPECT_BIAS_SETS;
  metadata[HMX_BIAS_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  metadata[HMX_BIAS_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  metadata[HMX_BIAS_META_SEED_COUNT] = HMX_BIAS_NSEEDS;

  for (i = 0; i < HMX_BIAS_RESULT_SLOTS; ++i)
    results[i] = (int)HMX_RS_OUTPUT_SENTINEL;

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
  metadata[HMX_BIAS_META_ADDRESS_GATE] = (int)addr_gate;
  if (addr_gate != 0x1Fu) return HMX_ERR_VTCM;

  if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
    metadata[HMX_BIAS_META_FAILURE] = HMX_RS_FAIL_HVX_LOCK;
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

  /* Global VTCM + L2 guard fill/echo/refill; further guard work per seed. */
  hmx_c2_fill_vectors(guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_RS_GUARD_SENTINEL);
  hmx_c2_fill_vectors(base + HMX_RS_VTCM_UNTOUCHED_OFFSET, 10, 0);
  qurt_mem_syncht();
  ++init_sync;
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
  qurt_mem_syncht();
  ++init_sync;
  metadata[HMX_BIAS_META_INIT_SYNC] = init_sync;
  total_sync = init_sync;

  for (si = 0; si < HMX_BIAS_NSEEDS; ++si) {
    hmx_rs_cnt_t cc[4];
    uint32_t echo_vtcm, echo_l2;
    unsigned long long sv = hmx_bias_seed_value(si);
    const int so = si * HMX_RS_TOTAL_SLOTS;
    const uint16_t *s0ahi = hmx_bias_s0_ahi + si * 1024;
    const uint16_t *s0alo = hmx_bias_s0_alo + si * 1024;
    const uint16_t *s0whi = hmx_bias_s0_whi + si * 1024;
    const uint16_t *s0wlo = hmx_bias_s0_wlo + si * 1024;
    const uint16_t *s1ahi = hmx_bias_s1_ahi + si * 4096;
    const uint16_t *s1alo = hmx_bias_s1_alo + si * 4096;
    const uint16_t *s1whi = hmx_bias_s1_whi + si * 4096;
    const uint16_t *s1wlo = hmx_bias_s1_wlo + si * 4096;
    const uint16_t *s2ahi = hmx_bias_s2_ahi + si * 1024;
    const uint16_t *s2alo = hmx_bias_s2_alo + si * 1024;
    const uint16_t *s2whi = hmx_bias_s2_whi + si * 1024;
    const uint16_t *s2wlo = hmx_bias_s2_wlo + si * 1024;
    const uint16_t *s3ahi = hmx_bias_s3_ahi + si * 1024;
    const uint16_t *s3alo = hmx_bias_s3_alo + si * 1024;
    const uint16_t *s3whi = hmx_bias_s3_whi + si * 1024;
    const uint16_t *s3wlo = hmx_bias_s3_wlo + si * 1024;

    memset(cc, 0, sizeof(cc));
    metadata[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS +
             HMX_BIAS_SEED_LO] = (int)(unsigned)(sv & 0xFFFFFFFFull);
    metadata[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS +
             HMX_BIAS_SEED_HI] = (int)(unsigned)(sv >> 32);

    /* Per-seed L2 guard protocol (vmem → syncht → echo → refill → syncht). */
    hmx_c2_fill_vectors(l2_guard_lo, 1, HMX_RS_GUARD_SENTINEL);
    hmx_c2_fill_vectors(l2_guard_hi, 1, HMX_RS_GUARD_SENTINEL);
    hmx_rs_sync(&cc[1]);
    echo_vtcm = hmx_c2_pack_pair16(
        *(const volatile uint16_t *)(const void *)guard_lo,
        *(const volatile uint16_t *)(const void *)guard_hi);
    echo_l2 = hmx_c2_pack_pair16(
        *(const volatile uint16_t *)(const void *)l2_guard_lo,
        *(const volatile uint16_t *)(const void *)l2_guard_hi);
    metadata[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS +
             HMX_BIAS_SEED_ECHO_VTCM] = (int)echo_vtcm;
    metadata[HMX_BIAS_SEED_BASE + si * HMX_BIAS_SEED_FIELDS +
             HMX_BIAS_SEED_ECHO_L2] = (int)echo_l2;
    if (echo_vtcm != HMX_BIAS_EXPECT_ECHO) vtcm_guard_bad = 1;
    if (echo_l2 != HMX_BIAS_EXPECT_ECHO) l2_guard_bad = 1;
    hmx_c2_scalar_refill_guard(l2_guard_lo);
    hmx_c2_scalar_refill_guard(l2_guard_hi);
    hmx_rs_sync(&cc[1]);

    /* S0 plain then B3 (generic helpers: sync11 for the subcase). */
    hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                      so + HMX_RS_SLOT_BASE[0], 1024, 32, 0, 0,
                      s0ahi, s0whi, &cc[0]);
    hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                   so + HMX_RS_SLOT_BASE[0] + 3072, 1024, 32, 0, 0,
                   s0ahi, s0alo, s0whi, s0wlo, &cc[0]);
    /* S1 plain then B3: 4 tiles, ksteps2. */
    for (s = 0; s < 4; ++s) {
      int rb = (s >> 1) & 1, cb = s & 1;
      hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                        so + HMX_RS_SLOT_BASE[1], 4096, 64, rb, cb,
                        s1ahi, s1whi, &cc[1]);
    }
    for (s = 0; s < 4; ++s) {
      int rb = (s >> 1) & 1, cb = s & 1;
      hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                     so + HMX_RS_SLOT_BASE[1] + 12288, 4096, 64, rb, cb,
                     s1ahi, s1alo, s1whi, s1wlo, &cc[1]);
    }
    hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                      so + HMX_RS_SLOT_BASE[2], 1024, 32, 0, 0,
                      s2ahi, s2whi, &cc[2]);
    hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                   so + HMX_RS_SLOT_BASE[2] + 3072, 1024, 32, 0, 0,
                   s2ahi, s2alo, s2whi, s2wlo, &cc[2]);
    hmx_rs_plain_tile(act, wgt, out_pos, out_neg, out_recon, results,
                      so + HMX_RS_SLOT_BASE[3], 1024, 32, 0, 0,
                      s3ahi, s3whi, &cc[3]);
    hmx_rs_b3_tile(act, wgt, out_pos, out_neg, out_recon, results,
                   so + HMX_RS_SLOT_BASE[3] + 3072, 1024, 32, 0, 0,
                   s3ahi, s3alo, s3whi, s3wlo, &cc[3]);

    hmx_bias_fill_sub_meta(metadata, si, 0, &cc[0], s0ahi, s0alo, s0whi, s0wlo, 1024);
    hmx_bias_fill_sub_meta(metadata, si, 1, &cc[1], s1ahi, s1alo, s1whi, s1wlo, 4096);
    hmx_bias_fill_sub_meta(metadata, si, 2, &cc[2], s2ahi, s2alo, s2whi, s2wlo, 1024);
    hmx_bias_fill_sub_meta(metadata, si, 3, &cc[3], s3ahi, s3alo, s3whi, s3wlo, 1024);

    for (sub = 0; sub < 4; ++sub) {
      total_sync += cc[sub].sync;
      if (cc[sub].restore_bad) restore_bad_seen = 1;
    }
    last_rpre = cc[3].restore_pre;
    last_rpost = cc[3].restore_post;
    last_rwgt = cc[3].restore_wgt;
    last_echo_vtcm = echo_vtcm;
    last_echo_l2 = echo_l2;

    if (hmx_c2_guard_first_bad_u16(guard_lo, &badword) >= 0 ||
        hmx_c2_guard_first_bad_u16(guard_hi, &badword) >= 0) {
      vtcm_guard_bad = 1;
    }
    if (hmx_c2_guard_first_bad_u16(l2_guard_lo, &badword) >= 0 ||
        hmx_c2_guard_first_bad_u16(l2_guard_hi, &badword) >= 0) {
      l2_guard_bad = 1;
    }
  }

  for (i = 0; i < HMX_BIAS_RESULT_SLOTS; ++i)
    if ((uint16_t)results[i] == HMX_RS_OUTPUT_SENTINEL) ++sentinel_hits;
  metadata[HMX_BIAS_META_SENTINEL_HITS] = sentinel_hits;
  metadata[HMX_BIAS_META_TOTAL_SYNC] = total_sync;
  metadata[HMX_BIAS_META_VTCM_GUARD] =
      hmx_c2_guard_bits(!vtcm_guard_bad, !vtcm_guard_bad);
  metadata[HMX_BIAS_META_L2_GUARD] =
      hmx_c2_guard_bits(!l2_guard_bad, !l2_guard_bad);
  metadata[HMX_BIAS_META_UNTOUCHED] =
      hmx_rs_untouched_first_bad(base, &badword) == 0 ? 1 : 0;
  if (!metadata[HMX_BIAS_META_UNTOUCHED] && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_UNTOUCHED;
  if (vtcm_guard_bad || l2_guard_bad) failure = HMX_RS_FAIL_GUARD;
  if (restore_bad_seen && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_RESTORE;
  if (sentinel_hits && failure == HMX_RS_FAIL_NONE)
    failure = HMX_RS_FAIL_COUNTS;
  metadata[HMX_BIAS_META_FAILURE] = failure;
  metadata[HMX_BIAS_META_FIRST_BAD] = first_bad;
  metadata[HMX_BIAS_META_RESTORE_PRE] = (int)last_rpre;
  metadata[HMX_BIAS_META_RESTORE_POST] = (int)last_rpost;
  metadata[HMX_BIAS_META_RESTORE_WGT] = (int)last_rwgt;
  metadata[HMX_BIAS_META_RESTORE_MATCH] =
      (last_rpre == last_rpost && last_rpre == last_rwgt &&
       !restore_bad_seen) ? 1 : 0;
  metadata[HMX_BIAS_META_GUARD_ECHO_VTCM] = (int)last_echo_vtcm;
  metadata[HMX_BIAS_META_GUARD_ECHO_L2] = (int)last_echo_l2;
  metadata[HMX_BIAS_META_CLEANUP] = 0;

  qurt_hvx_unlock();
  return 0;
}

#endif /* HEXATRAIN_HMX_MODE50_BIAS_H */
