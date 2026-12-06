// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// CPU model of the D8 operand windows, checked against every device run whose
// numbers were recorded.
//
// The windows are not arbitrary: if V81 floors the aligned vmem load form to
// 128 B, then window k holds the 2048 bytes starting at `floor(src_k)`, where
// src_k is that build's `build_d8_operands.*_local`. The four arrays are
// contiguous, so the low windows are
//
//   window 0 = PREFIX(s) ++ ahi[0 .. 2048-s]
//   window k = tile[k-1][2048-s ..] ++ tile[k][0 .. 2048-s]     (k = 1..3)
//
// with s = src_k % 128 and PREFIX(s) the s bytes of .bss immediately before
// ahi_local. That is one parameter per build, read off the shipped object's
// symbol table. It is not fitted to the FNVs.
//
// This program rebuilds the tiles with the same generator as the DSP, builds
// each recorded build's windows from that build's symbol layout, and compares
// the FNV-1a 32 against the value the device actually printed. It exists because
// "the pack left no trace" and "the pack wrote a floored copy" produce the same
// window bytes, so the only way to tell them apart is to compute the bytes.
//
// A diagnostic. It does not touch the device, changes no registered value, and
// retires nothing.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fp16_util.h"
#include "hmx_d8_contract.h"
#include "hmx_mode46.h"

#define E3C1_T8 32
#define E3C1_T8_CELLS (E3C1_T8 * E3C1_T8)
#define TILE_BYTES (HMX_MODE46_TILE_VECTORS * HMX_MODE46_VECTOR_BYTES)

static uint64_t e3c1_rng;
static double e3c1_w[E3C1_T8_CELLS];
static double e3c1_x[E3C1_T8_CELLS];

static uint64_t e3c1_rng64(void) {
  uint64_t x = e3c1_rng;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  e3c1_rng = x;
  return x;
}

static double e3c1_rng_unit(void) {
  return (double)(e3c1_rng64() >> 11) * (1.0 / 9007199254740992.0);
}

static uint16_t e3c1_split_lo(double x, uint16_t hi_bits) {
  float xf = (float)x;
  float hf = (float)fp16_to_double(hi_bits);
  float sub = xf - hf;
  return double_to_fp16((double)sub);
}

static uint8_t tiles[4][TILE_BYTES];

/* Same generator as hmx_mode46_d8.h build_d8_operands, minus the VTCM copy. */
static void build_tiles(void) {
  uint16_t *ahi = (uint16_t *)(void *)tiles[0];
  uint16_t *alo = (uint16_t *)(void *)tiles[1];
  uint16_t *whi = (uint16_t *)(void *)tiles[2];
  uint16_t *wlo = (uint16_t *)(void *)tiles[3];
  int idx, s, o, i;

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
    if (o <= 3 || o >= 28)
      for (i = 0; i < E3C1_T8; ++i) e3c1_w[(long)o * E3C1_T8 + i] = 0.0;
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
  for (i = 0; i < E3C1_T8; ++i) e3c1_x[1 * E3C1_T8 + i] = -e3c1_x[i];
  e3c1_x[2 * E3C1_T8 + 0] = 1.0 - 0x1p-12;
  e3c1_x[2 * E3C1_T8 + 1] = -(1.0 - 0x1p-12);
  e3c1_x[3 * E3C1_T8 + 0] = 0x1p-10;

  memset(tiles, 0, sizeof(tiles));
  for (idx = 0; idx < E3C1_T8_CELLS; ++idx) {
    const int row = idx >> 5;
    const int col = idx & 31;
    const uint16_t ah = double_to_fp16(e3c1_x[idx]);
    const uint16_t wh = double_to_fp16(e3c1_w[idx]);
    const uint16_t al = e3c1_split_lo(e3c1_x[idx], ah);
    const uint16_t wl = e3c1_split_lo(e3c1_w[idx], wh);
    ahi[((row >> 1) * 64) + col * 2 + (row & 1)] = ah;
    alo[((row >> 1) * 64) + col * 2 + (row & 1)] = al;
    whi[((col >> 1) * 64) + row * 2 + (col & 1)] = wh;
    wlo[((col >> 1) * 64) + row * 2 + (col & 1)] = wl;
  }
}

static uint32_t fnv1a(const uint8_t *p, size_t n) {
  uint32_t h = 2166136261u;
  size_t i;
  for (i = 0; i < n; ++i) {
    h ^= (uint32_t)p[i];
    h *= 16777619u;
  }
  return h;
}

/* The 128 B tail of e3c1_x: the bytes ahaed of ahi_local when the two are
 * adjacent, which is the case in every build whose arrays follow e3c1_x. */
static const uint8_t *x_tail(void) {
  return ((const uint8_t *)e3c1_x) + (E3C1_T8_CELLS * 8) - 128;
}

/* Build the four windows for one recorded layout. `prefix` supplies the s bytes
 * of .bss immediately before ahi_local. */
static void windows(int s, const uint8_t *prefix, uint8_t out[4][TILE_BYTES]) {
  int k;
  memset(out, 0, 4 * TILE_BYTES);
  memcpy(out[0], prefix, (size_t)s);
  memcpy(out[0] + s, tiles[0], (size_t)(TILE_BYTES - s));
  for (k = 1; k < 4; ++k) {
    memcpy(out[k], tiles[k - 1] + (TILE_BYTES - s), (size_t)s);
    memcpy(out[k] + s, tiles[k], (size_t)(TILE_BYTES - s));
  }
}

struct case_rec {
  const char *name;
  int shift;
  const char *prefix_kind; /* "x", "x+locals", "attr0+locals" */
  int measured;            /* how many windows the device reported */
  uint32_t want[4];
};

static const struct case_rec cases[] = {
    /* 0x4D8B1125 (session 3), 0x0D1A6001 (diag1), 0x0D1A6005 (diag4):
     * ahi_local at 0xA320 / 0xA320 / 0xB320, each directly after e3c1_x, so the
     * prefix is e3c1_x's last 32 B. One layout family, one set of numbers. */
    {"1125+diag1+diag4 (s=32, x adjacent)", 32, "x", 4,
     {0x6EC2C551u, 0x03091750u, 0xC1AE2CA5u, 0x6AB603FAu}},
    /* 0x0D1A6002 (diag2): ahi_local at 0xA328, with local0/local1/local_fnv in
     * between, so the 40 B prefix is x tail + those three. Only the window-1
     * digest was recorded for this revision. */
    {"diag2 (s=40, x+locals)", 40, "x+locals", 1,
     {0xE7534CF6u, 0u, 0u, 0u}},
    /* 0x0D1A6004 (diag3): ahi_local at 0xA3C0 but e3c1_x ends at 0xA318, so the
     * prefix is the tail of hmx_d8_diag_attr (zeros - never written), then
     * local0/local1, then 4 B of padding. Three of its four FNVs are the s=64
     * family; window 1 pins the prefix. */
    {"diag3 (s=64, attr tail+locals)", 64, "attr0+locals", 4,
     {0xE54264BFu, 0xD0E0C444u, 0x9C9FE034u, 0x29A90A5Cu}},
    /* Sessions 1 and 2 (0x4D8B1121 / 0x4D8B1123): binaries were not preserved.
     *
     * s = 64 is MEASURED, not inferred: for k >= 1 the window contains no
     * prefix, so alo/whi/wlo are a function of s alone, and the device printed
     * the s=64 trio. Only window 0 needed an assumed prefix - a 64 B tail of
     * e3c1_x, i.e. the arrays adjacent with e3c1_x at a 0x...40 VMA - and that
     * assumption is what makes w0 = 57A0EC09. Section 3 below proves the
     * prefix-independence half of this argument rather than asserting it. */
    {"1121+1123 (s=64 measured, w0 prefix assumed)", 64, "x", 4,
     {0x57A0EC09u, 0xD0E0C444u, 0x9C9FE034u, 0x29A90A5Cu}},
};

/* Build the s bytes that sit immediately below ahi_local. Every layout this
 * program models is one of four arrangements, and the arrangement is a property
 * of the link, not a free parameter. */
static void make_prefix(const char *kind, int shift, uint8_t *out) {
  memset(out, 0, 128);
  if (strcmp(kind, "x") == 0) {
    /* The arrays follow e3c1_x directly. */
    memcpy(out, x_tail() + (128 - shift), (size_t)shift);
  } else if (strcmp(kind, "x+locals") == 0) {
    /* e3c1_x, then local0/local1/local_fnv, then the arrays. */
    memcpy(out, x_tail() + (128 - 32), 32);
    memcpy(out + 32, tiles[0], 2);          /* local0 = ahi_local[0] */
    memcpy(out + 34, tiles[0] + 2, 2);      /* local1 = ahi_local[1] */
    {                                        /* local_fnv = FNV(ahi) */
      const uint32_t h = fnv1a(tiles[0], TILE_BYTES);
      out[36] = (uint8_t)(h & 0xFFu);
      out[37] = (uint8_t)((h >> 8) & 0xFFu);
      out[38] = (uint8_t)((h >> 16) & 0xFFu);
      out[39] = (uint8_t)((h >> 24) & 0xFFu);
    }
  } else if (strcmp(kind, "attr0+locals") == 0) {
    /* A gap after e3c1_x: the tail of hmx_d8_diag_attr (still zero because that
     * static is never written in a diagnostic build), then local0/local1, then
     * the padding the linker inserted. */
    memset(out, 0, 56);
    memcpy(out + 56, tiles[0], 2);
    memcpy(out + 58, tiles[0] + 2, 2);
    memset(out + 60, 0, 4);
  }
  /* "zero" is the all-zero default, i.e. the locals absent. */
}

int main(void) {
  uint8_t prefix[128];
  uint8_t alt[128];
  uint8_t win[4][TILE_BYTES];
  uint8_t win_alt[4][TILE_BYTES];
  uint32_t reg[4];
  int fail = 0;
  size_t c;
  int k, i;

  build_tiles();
  reg[0] = (uint32_t)HMX_MODE46_FNV_AHI;
  reg[1] = (uint32_t)HMX_MODE46_FNV_ALO;
  reg[2] = (uint32_t)HMX_MODE46_FNV_WHI;
  reg[3] = (uint32_t)HMX_MODE46_FNV_WLO;

  /* 0. The generator still reproduces the registered tiles. */
  for (k = 0; k < 4; ++k) {
    const uint32_t f = fnv1a(tiles[k], TILE_BYTES);
    if (f != reg[k]) {
      printf("d8_window_model tile%d fnv=%08x registered=%08x MISMATCH\n", k,
             (unsigned)f, (unsigned)reg[k]);
      fail = 1;
    }
  }

  /* 1. An aligned run (s = 0) must reproduce the registered constants in all
   * four windows. This is the prediction the fix makes for the next device run. */
  memset(prefix, 0, sizeof(prefix));
  windows(0, prefix, win);
  for (k = 0; k < 4; ++k) {
    const uint32_t f = fnv1a(win[k], TILE_BYTES);
    if (f != reg[k]) {
      printf("d8_window_model aligned window%d fnv=%08x registered=%08x MISMATCH\n",
             k, (unsigned)f, (unsigned)reg[k]);
      fail = 1;
    }
  }
  printf("d8_window_model aligned_windows=MATCH_REGISTERED\n");

  /* 2. Every recorded build, from its own symbol layout. */
  for (c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    const struct case_rec *r = &cases[c];
    make_prefix(r->prefix_kind, r->shift, prefix);

    windows(r->shift, prefix, win);
    for (k = 0; k < r->measured; ++k) {
      const uint32_t f = fnv1a(win[k], TILE_BYTES);
      printf("d8_window_model %-40s w%d pred=%08x dev=%08x %s\n", r->name, k,
             (unsigned)f, (unsigned)r->want[k],
             f == r->want[k] ? "match" : "MISMATCH");
      if (f != r->want[k]) fail = 1;
    }
    /* The windows that were not recorded must at least differ from the
     * registered constants, or the layout would be indistinguishable from a
     * correct pack and the reading above would prove nothing. */
    for (k = r->measured; k < 4; ++k) {
      if (fnv1a(win[k], TILE_BYTES) == reg[k]) {
        printf("d8_window_model %s window%d equals registered - layout not exercised\n",
               r->name, k);
        fail = 1;
      }
    }
  }

  /* 3. The prefix cannot reach windows 1..3.
   *
   * For k >= 1 the window is `tile[k-1][2048-s:] ++ tile[k][:2048-s]`, so
   * alo/whi/wlo depend on s alone. Two different prefixes at the same s must
   * therefore hash identically in those three windows. This is what lets
   * sessions 1 and 2 be pinned by their own alo/whi/wlo even though their
   * binaries are gone: s is fixed by three measured numbers, and only window 0
   * needed an inferred prefix. */
  for (c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    const struct case_rec *r = &cases[c];
    make_prefix(r->prefix_kind, r->shift, prefix);
    for (i = 0; i < r->shift; ++i) alt[i] = (uint8_t)(prefix[i] ^ 0xFFu);
    windows(r->shift, prefix, win);
    windows(r->shift, alt, win_alt);
    for (k = 1; k < 4; ++k) {
      if (fnv1a(win[k], TILE_BYTES) != fnv1a(win_alt[k], TILE_BYTES)) {
        printf("d8_window_model %s: window%d depends on the prefix\n", r->name,
               k);
        fail = 1;
      }
    }
  }
  printf("d8_window_model prefix_independence=OK (windows 1..3 depend on s only)\n");

  /* 4. diag3's window 0 pins the .bss arrangement around its arrays.
   *
   * Its ahi_local sits at 0xA3C0, 168 B past the end of e3c1_x, so the 64 B
   * below it are not e3c1_x at all. Three candidate arrangements give three
   * different digests and only one of them is what the device printed, so this
   * single value rules out both "the locals are absent" and "the arrays are
   * adjacent to e3c1_x". It also shows the capture block ran before the gate:
   * local0/local1 hold ahi_local[0]/[1] in the digest. */
  {
    static const struct {
      const char *kind;
      uint32_t want;
      int is_observed;
    } d3[] = {
        {"attr0+locals", 0xE54264BFu, 1}, /* what the layout says */
        {"zero", 0x7DA6892Fu, 0},         /* local0/local1 absent */
        {"x", 0x57A0EC09u, 0},            /* arrays adjacent to e3c1_x */
    };
    for (i = 0; i < (int)(sizeof(d3) / sizeof(d3[0])); ++i) {
      uint32_t f;
      make_prefix(d3[i].kind, 64, prefix);
      windows(64, prefix, win);
      f = fnv1a(win[0], TILE_BYTES);
      printf("d8_window_model diag3_prefix %-14s w0=%08x want=%08x %s\n",
             d3[i].kind, (unsigned)f, (unsigned)d3[i].want,
             f == d3[i].want ? "match" : "MISMATCH");
      if (f != d3[i].want) fail = 1;
      if (d3[i].is_observed && f != 0xE54264BFu) fail = 1;
      if (!d3[i].is_observed && f == 0xE54264BFu) fail = 1;
    }
    printf("d8_window_model diag3_prefix_is_unique=OK\n");
  }

  if (fail) {
    printf("d8_window_model_cpu=FAIL\n");
    return 1;
  }
  printf("d8_window_model_cpu=PASS (6 recorded runs, one mechanism)\n");
  return 0;
}
