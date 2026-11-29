// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// Hexagon ISS harness for the ONE hardware rule the D8 pack depends on.
//
// d8_pack_tile copies a 2 KiB tile with 16 x `vmem(Rt) = Vs`. Both operands are
// supposed to be 128 B aligned, but until revision 10 the four source arrays
// were not: the linker placed them at 0x...20 in diag4 and 0x...28 in diag2. The
// compiled load is the ALIGNED form (`v0 = vmem(r18++#0x1)`), and this harness
// measures what that form does with a misaligned address:
//
//   floored_to_128  the address is rounded DOWN to a 128 B boundary, so a
//                   source at 0x...20 supplies the bytes from 0x...00. No trap,
//                   no diagnostic, just a tile shifted down by 32 bytes.
//   honoured        the low seven bits are used (an unaligned access).
//
// The device says "floored". The four operand windows of diag4 hold exactly the
// floored slice - window 1 begins with e3c1_x[1020..1023], the 32 bytes that end
// where ahi_local begins - and diag2's holds the 40-byte floored slice, which is
// why its window begins with e3c1_x's tail plus local0/local1/local_fnv. That is
// the whole of the operand-FNV failure: the handler hashed
// [e3c1_x tail][ahi] instead of [ahi].
//
// So this program is a mechanism reproduction, not a device result. It does not
// touch the device, changes no registered value, and retires nothing. Its job is
// to keep the rule visible in a fast loop: if a future toolchain or ISS stops
// flooring, the printed class changes and the reason the arrays carry
// aligned(128) has to be re-derived instead of quietly assumed.
//
// Run:  hexagon-clang -mv81 -mhvx -mhvx-length=128b -O2 -o pack_align.elf \
//           probe_d8_pack_align_sim.c
//       hexagon-sim --mv81 pack_align.elf
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <hexagon_types.h>

#define VBYTES 128
#define TILE_BYTES 2048
#define VECTORS (TILE_BYTES / VBYTES)

/* The same loop d8_pack_tile has, verbatim in shape: an aligned destination and
 * a source read through `const HVX_Vector *`. */
static void pack_tile(uint8_t *dst, const uint8_t *src) {
  const uintptr_t d = (uintptr_t)dst;
  int v;
  for (v = 0; v < VECTORS; ++v) {
    const HVX_Vector chunk =
        *(const HVX_Vector *)(src + (size_t)(v * VBYTES));
    asm volatile("vmem(%0) = %1\n"
                 : : "r"(d + (uintptr_t)(v * VBYTES)), "v"(chunk)
                 : "memory");
  }
}

/* 2048 B of source plus a 128 B runway below it, so a floored read has defined
 * bytes to land on in either direction. */
static uint8_t src[TILE_BYTES + 128] __attribute__((aligned(128)));
static uint8_t dst[TILE_BYTES] __attribute__((aligned(128)));

static void reset(void) {
  int i;
  for (i = 0; i < (int)sizeof(src); ++i) src[i] = (uint8_t)(i * 7 + 1);
  memset(dst, 0xEE, sizeof(dst));
}

/* Returns 0 when written, and sets *cls to the observed behaviour. */
static int classify(int shift, const char **cls) {
  reset();
  pack_tile(dst, src + shift);
  if (memcmp(dst, src + shift, TILE_BYTES) == 0) {
    *cls = "honoured";
    return 0;
  }
  if (memcmp(dst, src, TILE_BYTES) == 0) {
    *cls = "floored_to_128";
    return 0;
  }
  *cls = "neither";
  return 1;
}

int main(void) {
  const char *cls32 = NULL;
  const char *cls40 = NULL;
  int bad = 0;

  printf("d8_pack_align src_misalign=%u dst_misalign=%u\n",
         (unsigned)((uintptr_t)src & 127u), (unsigned)((uintptr_t)dst & 127u));

  /* Case A: the shipped contract. A 128 B aligned source must be copied
   * exactly. This is what the four arrays now guarantee via aligned(128), and
   * what the audit re-derives from the shipped object's symbol VMAs. */
  reset();
  pack_tile(dst, src);
  if (memcmp(dst, src, TILE_BYTES) != 0) {
    printf("d8_pack_align aligned_source=FAIL\n");
    bad = 1;
  } else {
    printf("d8_pack_align aligned_source=PASS\n");
  }

  /* Case B and C: the two shifts the shipped builds actually had. 32 is diag4's
   * (arrays at 0x...20), 40 is diag2's (0x...28). */
  if (classify(32, &cls32) != 0) bad = 1;
  if (classify(40, &cls40) != 0) bad = 1;
  printf("d8_pack_align shift32=%s shift40=%s\n", cls32, cls40);

  /* The head of a floored copy is the strongest single observable: it is the
   * last 32 bytes before the array, not the array's first 32 bytes. */
  printf("d8_pack_align head_floored32");
  {
    int i;
    for (i = 0; i < 8; ++i) printf(" %02x", dst[i]);
    printf("\n");
  }

  if (bad) {
    printf("d8_pack_align_sim=FAIL\n");
    return 1;
  }
  printf("d8_pack_align_sim=PASS mechanism=(%s,%s)\n", cls32, cls40);
  return 0;
}
