// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// D8 Mode 46 handler: the Candidate B minimal device experiment.
//
// This file is included by probe_dsp.c after the mode 43/44/45 handlers, so it
// can use init_bias20, e3c1_* and the fp16 helpers. It is not a standalone
// translation unit.
//
// Registered order (docs/hmx-v81-cand-b-d8-device-prereg-rev3-proposal.md
// section 3.1, machine-checked by --d8-sequence-rev3):
//
//   PACK AHI, PACK ALO, PACK WHI, PACK WLO, BIAS 0, BIAS 1,
//   GUARD INIT 12, GUARD PRE, MXCLRACC,
//   MMA 1 AHI WHI, MMA 2 AHI WLO, MMA 3 ALO WHI,
//   FILL OUT, FILL WLO B C, FILL AHI B D, CONVERT 1, STORE OUT, GUARD POST
//
// The critical interval is MMA #1 .. FILL AHI. Nothing in it may synchronise:
// no syncht, no barrier, no DMA sync, no dummy cvt wait, no checksum loop and
// no scalar read of +0/+6144/+8192. The operand FNVs are therefore taken
// BEFORE MMA #1, and the guard post hash is taken AFTER Store #1.
//
// Ownership: this handler writes metadata[9..31] only. metadata[0..8] belong to
// run(), and metadata[30] (cleanup) is written by run() for mode 46.

/* ---- diagnostic build support (HMX_D8_DIAG) ------------------------------
 *
 * The device has stopped at the operand-FNV gate three times. The CPU and the
 * simulator both reproduce the registered constants, so the difference is in how
 * the device evaluates the generator. A diagnostic build returns the packed
 * tiles and the user status register so the difference can be bisected offline.
 *
 * This is NOT a D8 observation. It never issues mxclracc or anything after it,
 * so the critical interval does not run and the D8 question is not put to the
 * hardware. The sentinel in metadata[31] lets the host refuse a payload that
 * came from a normal build.
 */
#define HMX_D8_DIAG_SENTINEL 0x0D1A6005
#define HMX_D8_DIAG_LAYOUT 5

/* ---- declared scratch region (layout 5) --------------------------------
 *
 * out_pos (+8192, 2048 B) is dead in the diagnostic build. The operand-FNV
 * gate returns before mxclracc on both outcomes, so d8_fill_tile(out) is never
 * issued and nothing reads out_pos. Revision 9 uses 512 of those bytes as a
 * DECLARED scratch, which is what makes the D1 write-back and the D2 write
 * matrix possible at all: the registered layout tiles 0..12287 with no gap, so
 * no spare window exists inside it, and the disassembly audit rejects a vector
 * store whose address is not a declared window.
 *
 * The VTCM allocation stays at 12288 B. Raising it would change the request,
 * which could move base and so change the very phenomenon under diagnosis.
 *
 * All four windows are 128 B aligned, which is what vmem requires. */
#define HMX_D8_DIAG_SCRATCH_BASE (HMX_D8_OUT_OFFSET) /* 8192 */
#define HMX_D8_D2_WIN0 (HMX_D8_DIAG_SCRATCH_BASE + 0)
#define HMX_D8_D2_WIN1 (HMX_D8_DIAG_SCRATCH_BASE + 128)
#define HMX_D8_D2_WIN2 (HMX_D8_DIAG_SCRATCH_BASE + 256)
#define HMX_D8_D2_WIN(w) (HMX_D8_DIAG_SCRATCH_BASE + (w) * 128)
#define HMX_D8_D1_WRITEBACK (HMX_D8_DIAG_SCRATCH_BASE + 512)

/* C3: the marker encodes BOTH the write channel and the window it was aimed
 * at, not the channel alone. Nine values, arranged so marker(v,w) names the
 * pair directly: 0x0D1A5D<n>1 where n = 1 + 0x10*v + w.
 *
 * The point is attribution. If a vmem store aimed at window 0 lands in
 * window 1 instead, the read-out at window 1 says "(vmem, window 0) is here",
 * so the displacement is named rather than reported as a bare mismatch.
 *
 * None of the nine collides with a registered operand FNV (c6231266 /
 * 3b2d22d2 / 8b88609f / a66af695), the fill word (0xA5A5), the coherence
 * pattern (0x5AA5C33C), the zero-guard FNV (0xF5EBD5C5), the poison word
 * (0xB1AB1A5A), the schema (0x0D8A5003), any diagnostic stamp
 * (0x0D1A6001..0x0D1A6005) or either calibration pattern (0x0D1A5CA1,
 * 0x0D1A5CB2). */
#define HMX_D8_D2_MARK(v, w) \
  (0x0D1A5D00u + ((uint32_t)(v) << 4) + (uint32_t)(w) + 1u)

/* C2: self-calibration markers for the write-back channel. */
#define HMX_D8_CAL_SCALAR 0x0D1A5CA1u
#define HMX_D8_CAL_VMEMU 0x0D1A5CB2u

/* C4: the poison word. Chosen so it is neither a plausible pointer value nor
 * 128 B aligned, so a poisoned attr+0x8 can never be mistaken for a grant. */
#define HMX_D8_POISON 0xB1AB1A5Au
#define HMX_D8_POISON_WORDS 1024 /* 4 KiB, one 4 KiB frame */

/* C2 / D1 verdicts. */
#define HMX_D8_CAL_OK 1
#define HMX_D8_CAL_FAIL 0

/* D3 classification of what attr+0x8 held before any read of base. */
#define HMX_D8_POISON_NONE 0   /* zero / NULL: fail-closed, no mechanism */
#define HMX_D8_POISON_EXACT 1  /* exactly the poison word */
#define HMX_D8_POISON_PARTIAL 2 /* shares >= 2 bytes with the poison word */

/* D7: the gate verdict, recorded on both outcomes. RESERVED_29 is free in a
 * diagnostic build and is checked as 0 by the registered contract, which a
 * diagnostic build never satisfies anyway (it carries its own sentinel). */
#define HMX_D8_META_GATE_PASS HMX_D8_META_RESERVED_29

#if defined(HMX_D8_DIAG)
/* Read the user status register directly. qurt_event.h exposes only the
 * floating-point exception bits, and the rounding mode and flush-to-zero state
 * live in the same register, so the raw value is what the diagnostic needs. */
static uint32_t hmx_d8_diag_usr(void) {
  uint32_t usr = 0;
  __asm__ __volatile__("%0 = usr" : "=r"(usr));
  return usr;
}

/* The generator's own output, captured inside build_d8_operands before the
 * pack. The handler cannot see that function's locals, so the diagnostic
 * records them here. Comparing these against the CPU's values separates
 * "the generator produced something different" from "the pack put it
 * somewhere else". */
static uint16_t hmx_d8_diag_local0;
static uint16_t hmx_d8_diag_local1;
static uint32_t hmx_d8_diag_local_fnv;

/* The image-window anchor. This static is NOT a transport for the attribute
 * structure any more: revision 7 copied attr here and read it back in the
 * handler, which fails under the alias hypothesis because the pack's vector
 * stores land inside the image and can overwrite the snapshot before it is
 * echoed. run() now writes attr straight into results[0..15], which is host
 * shared memory and is not affected by writes into the base window.
 *
 * The static stays because it is the anchor the image-window test measures
 * against: it is in .bss, so its runtime address moves with the load base
 * exactly as the image does, and the two offsets in probe_dsp.c are relative to
 * it. Removing it would remove the only runtime-vs-runtime reference the gate
 * has. Its address is echoed in results[26] so the host can recompute the
 * window test independently. */
static compute_res_attr_t hmx_d8_diag_attr;
static int hmx_d8_diag_context;

/* ---- layout 5 machinery ------------------------------------------------
 *
 * Everything below runs OUTSIDE the critical interval. In a diagnostic build
 * the critical interval is not compiled in at all (see the D7 gate at the end
 * of the handler), so these helpers cannot perturb the registered experiment.
 */

static uint32_t d8_fnv_update(uint32_t h, const uint8_t *p, int n) {
  int i;
  for (i = 0; i < n; ++i) {
    h ^= (uint32_t)p[i];
    h *= 16777619u;
  }
  return h;
}

/* C1: the write-back channel is vmemu, never vmem.
 *
 * vmem is the channel under test - Q1 is literally "where do the pack's vmem
 * stores land". Carrying the measurement through the same channel would mean a
 * redirect in vmem silently corrupted the evidence about that redirect. vmemu
 * is independently established as scalar-visible by the diag3 coherence test
 * (both directions passed), so it is the only safe transport.
 *
 * The loop is 16 x 128 B so the result is comparable with the scalar FNV over
 * the same 2 KiB: FNV-1a is streaming, so hashing 16 chunks in order equals
 * hashing the window in one pass. */
static uint32_t d8_win_fnv_vmem(const uint8_t *win, uint8_t *wb) {
  const uintptr_t w = (uintptr_t)win;
  const uintptr_t s = (uintptr_t)wb;
  uint32_t h = 2166136261u;
  int k;
  for (k = 0; k < HMX_MODE46_TILE_VECTORS; ++k) {
    HVX_Vector v;
    asm volatile("%0 = vmem(%1)\n"
                 : "=v"(v)
                 : "r"(w + (uintptr_t)(k * HMX_MODE46_VECTOR_BYTES))
                 : "memory");
    asm volatile("vmemu(%0) = %1\n" : : "r"(s), "v"(v) : "memory");
    qurt_mem_syncht();
    h = d8_fnv_update(h, (const uint8_t *)wb, HMX_MODE46_VECTOR_BYTES);
  }
  return h;
}

static uint32_t d8_win_fnv_vmemu(const uint8_t *win, uint8_t *wb) {
  const uintptr_t w = (uintptr_t)win;
  const uintptr_t s = (uintptr_t)wb;
  uint32_t h = 2166136261u;
  int k;
  for (k = 0; k < HMX_MODE46_TILE_VECTORS; ++k) {
    HVX_Vector v;
    asm volatile("%0 = vmemu(%1)\n"
                 : "=v"(v)
                 : "r"(w + (uintptr_t)(k * HMX_MODE46_VECTOR_BYTES))
                 : "memory");
    asm volatile("vmemu(%0) = %1\n" : : "r"(s), "v"(v) : "memory");
    qurt_mem_syncht();
    h = d8_fnv_update(h, (const uint8_t *)wb, HMX_MODE46_VECTOR_BYTES);
  }
  return h;
}

/* C2: prove the write-back channel works before trusting any vector reading.
 *
 * The calibration writes a scalar marker, then overwrites it through vmemu,
 * then reads back scalar. If the vmemu store is not visible to a scalar load,
 * every vector FNV below is meaningless and is reported as invalid instead of
 * being emitted as a plausible-looking number. */
static int d8_calibrate_writeback(uint8_t *wb, int *results, int base_slot) {
  volatile uint32_t *w = (volatile uint32_t *)wb;
  const HVX_Vector v = Q6_V_vsplat_R(HMX_D8_CAL_VMEMU);
  w[0] = HMX_D8_CAL_SCALAR;
  asm volatile("vmemu(%0) = %1\n" : : "r"((uintptr_t)wb), "v"(v) : "memory");
  qurt_mem_syncht();
  results[base_slot + 0] = (int)HMX_D8_CAL_SCALAR;
  results[base_slot + 1] = (int)HMX_D8_CAL_VMEMU;
  results[base_slot + 2] = (int)w[0];
  results[base_slot + 3] =
      (w[0] == HMX_D8_CAL_VMEMU) ? HMX_D8_CAL_OK : HMX_D8_CAL_FAIL;
  return results[base_slot + 3];
}

/* D2 write channels. One 128 B cell each, stamped uniformly with a marker that
 * names the channel, so a read that lands on the wrong cell says which one. */
static void d8_cell_write_vmem(uint8_t *cell, uint32_t marker) {
  const HVX_Vector v = Q6_V_vsplat_R(marker);
  asm volatile("vmem(%0) = %1\n" : : "r"((uintptr_t)cell), "v"(v) : "memory");
}
static void d8_cell_write_vmemu(uint8_t *cell, uint32_t marker) {
  const HVX_Vector v = Q6_V_vsplat_R(marker);
  asm volatile("vmemu(%0) = %1\n" : : "r"((uintptr_t)cell), "v"(v) : "memory");
}
static void d8_cell_write_scalar(uint32_t *cell, uint32_t marker) {
  int i;
  for (i = 0; i < HMX_MODE46_VECTOR_BYTES / 4; ++i) cell[i] = marker;
}

/* D2 read channels: put the 128 B cell into eight scalars. The vector reads
 * go through the same vmemu write-back the calibration just validated. */
static void d8_cell_read_scalar(const uint32_t *cell, int *dst) {
  int i;
  for (i = 0; i < HMX_MODE46_VECTOR_BYTES / 4; ++i) dst[i] = (int)cell[i];
}
static void d8_cell_read_vmem(const uint8_t *cell, uint8_t *wb, int *dst) {
  HVX_Vector v;
  asm volatile("%0 = vmem(%1)\n" : "=v"(v) : "r"((uintptr_t)cell) : "memory");
  asm volatile("vmemu(%0) = %1\n" : : "r"((uintptr_t)wb), "v"(v) : "memory");
  qurt_mem_syncht();
  d8_cell_read_scalar((const uint32_t *)wb, dst);
}
static void d8_cell_read_vmemu(const uint8_t *cell, uint8_t *wb, int *dst) {
  HVX_Vector v;
  asm volatile("%0 = vmemu(%1)\n" : "=v"(v) : "r"((uintptr_t)cell) : "memory");
  asm volatile("vmemu(%0) = %1\n" : : "r"((uintptr_t)wb), "v"(v) : "memory");
  qurt_mem_syncht();
  d8_cell_read_scalar((const uint32_t *)wb, dst);
}

/* C4: the poison frame.
 *
 * Why this overlaps acquire's callee frame: this function is noinline, so the
 * compiler gives it a frame of its own below run()'s, and it returns before
 * acquire is called. The call to acquire then starts from the same stack
 * pointer, so its frame is laid down over exactly this region. Nothing zeroes
 * it in between, so a callee that reads uninitialised stack reads the poison.
 *
 * The array is volatile so the stores cannot be dropped as dead, and the
 * head/tail read-back into .bss statics is the liveness proof: if the poison
 * did not survive even inside this function, the liveness echo says so. */
static uint32_t hmx_d8_poison_head;
static uint32_t hmx_d8_poison_tail;
static uint32_t hmx_d8_poison_addr;

__attribute__((noinline)) static void d8_poison_frame(void) {
  volatile uint32_t buf[HMX_D8_POISON_WORDS];
  int i;
  for (i = 0; i < HMX_D8_POISON_WORDS; ++i) buf[i] = HMX_D8_POISON;
  hmx_d8_poison_head = buf[0];
  hmx_d8_poison_tail = buf[HMX_D8_POISON_WORDS - 1];
  /* The frame address is published so the host can classify base against the
   * stack: without it only image proximity can be tested, which leaves the (A)
   * hypothesis untestable. */
  hmx_d8_poison_addr = (uint32_t)(uintptr_t)buf;
  asm volatile("" ::: "memory");
}

/* D3 classification: does attr+0x8 hold the poison word? Only the class is
 * recorded, never a predicted value. */
static int d8_classify_poison(uint32_t w) {
  int i;
  int shared = 0;
  if (w == HMX_D8_POISON) return HMX_D8_POISON_EXACT;
  for (i = 0; i < 4; ++i) {
    if (((w >> (i * 8)) & 0xFFu) == ((HMX_D8_POISON >> (i * 8)) & 0xFFu)) ++shared;
  }
  return shared >= 2 ? HMX_D8_POISON_PARTIAL : HMX_D8_POISON_NONE;
}

#endif

/* Copy one 2 KiB tile into VTCM with 16 x 128 B HVX stores.
 *
 * The registration lists PACK as "16 x 128 B" per operand, and the
 * disassembly audit checks the real object for exactly that form. Writing the
 * cells straight into VTCM lowers to scalar memd/memw stores, which is a
 * different experiment, so the tiles are built in a local buffer and copied
 * with vector stores. The loop count is a literal so the audit can expand it
 * statically.
 *
 * CONTRACT: dst_ptr and src must both be 128 B aligned. The load below goes
 * through `const HVX_Vector *`, so the compiler emits the ALIGNED vmem form,
 * and V81 floors that form's address to 128 B rather than honouring the low
 * seven bits. A misaligned src therefore copies from `src & ~127` silently - no
 * trap, no diagnostic, just a tile shifted down by `src % 128` bytes. Both
 * operands are aligned here: dst_ptr is VTCM from HAP_compute_res (the caller
 * checks 128 B), and the callers' sources carry aligned(128). The four VBAs are
 * checked mechanically by scripts/audit_hmx_d8_disasm.ps1. */
static void d8_pack_tile(uint8_t *dst_ptr, const uint16_t *src) {
  const uintptr_t dst = (uintptr_t)dst_ptr;
  int v;
  for (v = 0; v < HMX_MODE46_TILE_VECTORS; ++v) {
    const HVX_Vector chunk =
        *(const HVX_Vector *)((const uint8_t *)src +
                              (size_t)(v * HMX_MODE46_VECTOR_BYTES));
    asm volatile("vmem(%0) = %1\n"
                 : : "r"(dst + (uintptr_t)(v * HMX_MODE46_VECTOR_BYTES)),
                     "v"(chunk)
                 : "memory");
  }
}

/* ---- D8 operand fixture -------------------------------------------------
 *
 * The registered operands are the ones the CPU model packs from the mode 42
 * fixture (seed 0xE3C0117E5EEDF00D, the anchor rows and lanes, then the
 * float-arithmetic split). The DSP must reproduce exactly that, because the
 * four FNVs and the four reference digests are registered against it.
 *
 * build_d8_operands() fills the four 2 KiB tiles in the PRM layout the MMA
 * reads: activation cell (spatial, in_ch) at ((spatial>>1)*64 + in_ch*2 +
 * (spatial&1)), weight cell (out_ch, in_ch) at ((in_ch>>1)*64 + out_ch*2 +
 * (in_ch&1)). Same mapping as mode 43.
 */
/* The four packs must stay four distinct calls.
 *
 * At -O0 the object calls d8_pack_tile four times with +0, +0x800, +0x1000 and
 * +0x1800, which is the registered form. At -O2 the compiler inlines this
 * function into the handler and folds the third pack onto the out_pos slot: the
 * emitted object then writes whi_local to +8192 and never writes +4096, which
 * the disassembly audit catches as pack_4096_count 0/16. Keeping the function
 * out of line preserves the four destinations. */
__attribute__((noinline))
static void build_d8_operands(uint8_t *base, uint16_t *ahi, uint16_t *alo,
                              uint16_t *whi, uint16_t *wlo) {
  /* The tiles are built in local buffers and then copied into VTCM with the
   * registered 16 x 128 B vector stores; writing the cells straight into VTCM
   * would lower to scalar stores, which is a different experiment.
   *
   * THE 128 B ALIGNMENT IS LOAD-BEARING. d8_pack_tile reads its source through
   * `const HVX_Vector *`, i.e. with the ALIGNED vmem form, and V81 floors the
   * address of that form to 128 B instead of honouring the low seven bits
   * (measured on the v81 ISS: host_tests/.../probe_d8_pack_align_sim.c). Without
   * the attribute the linker placed these arrays at 0x...20 (diag4) and 0x...28
   * (diag2), so every tile was copied from the 32 or 40 bytes BEFORE the array.
   * That is the whole of the operand-FNV failure: the handler hashed
   * [e3c1_x tail][ahi] instead of [ahi]. See
   * docs/hmx-v81-d8-pack-misalignment-cause.md. */
  static uint16_t ahi_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
  static uint16_t alo_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
  static uint16_t whi_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
  static uint16_t wlo_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
  int idx;
  int s, o, i;

  /* ---- t8_build port: statement order verbatim (mode 42/43) ---- */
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

  /* Special W rows: out-ch 0..3 case-class anchors, 28..31 s3 targets. */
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

  /* Special A lanes 0..3; lanes 4..31 stay seeded realistic. */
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

  /* Pack the four tiles. hi = RN16(value) is the plain operand; lo is the
   * float-arithmetic split residual, exactly e3c1_split_lo. */
  memset(ahi_local, 0, TILE_BYTES);
  memset(alo_local, 0, TILE_BYTES);
  memset(whi_local, 0, TILE_BYTES);
  memset(wlo_local, 0, TILE_BYTES);
  for (idx = 0; idx < E3C1_T8_CELLS; ++idx) {
    const int row = idx >> 5; /* activation spatial / weight output channel */
    const int col = idx & 31; /* input channel */
    const uint16_t ah = double_to_fp16(e3c1_x[idx]);
    const uint16_t wh = double_to_fp16(e3c1_w[idx]);
    const uint16_t al = e3c1_split_lo(e3c1_x[idx], ah);
    const uint16_t wl = e3c1_split_lo(e3c1_w[idx], wh);
    ahi_local[((row >> 1) * 64) + col * 2 + (row & 1)] = ah;
    alo_local[((row >> 1) * 64) + col * 2 + (row & 1)] = al;
    whi_local[((col >> 1) * 64) + row * 2 + (col & 1)] = wh;
    wlo_local[((col >> 1) * 64) + row * 2 + (col & 1)] = wl;
  }

  /* PACK AHI, PACK ALO, PACK WHI, PACK WLO: 16 x 128 B each, in that order.
   *
   * The third destination is derived from base at the call site rather than
   * from a pointer variable. The compiler otherwise copied the out_pos pointer
   * into the third pack's slot: the emitted object wrote whi_local to +8192 and
   * never wrote +4096, which the audit caught as pack_4096_count 0/16. */
#if defined(HMX_D8_DIAG)
  /* Capture the generator's output before the pack. */
  hmx_d8_diag_local0 = ahi_local[0];
  hmx_d8_diag_local1 = ahi_local[1];
  hmx_d8_diag_local_fnv = mode45_fnv1a((const uint8_t *)ahi_local, TILE_BYTES);
#endif

  d8_pack_tile(base + 0u, ahi_local);
  d8_pack_tile(base + 2048u, alo_local);
  d8_pack_tile(base + 4096u, whi_local);
  d8_pack_tile(base + 6144u, wlo_local);
}

/* FNV-1a 32 over a packed tile, byte order as stored (little endian u16). */
static uint32_t d8_tile_fnv(const uint16_t *tile) {
  return mode45_fnv1a((const uint8_t *)tile, TILE_BYTES);
}

/* Fill one 2 KiB tile with 0xA5A5 using 16 x 128 B HVX stores.
 *
 * The registered form is HMX_D8_FILL_FORM_16X128, and the disassembly audit
 * checks that the real object contains 16 vector stores rather than a scalar
 * loop or a memset. The volatile asm keeps the compiler from turning this into
 * a library call. */
static void d8_fill_tile(uint16_t *tile) {
  const uintptr_t base = (uintptr_t)tile;
  const HVX_Vector pattern = Q6_V_vsplat_R(HMX_MODE46_FILL_WORD);
  int v;
  for (v = 0; v < HMX_MODE46_TILE_VECTORS; ++v) {
    asm volatile("vmem(%0) = %1\n"
                 : : "r"(base + (uintptr_t)(v * HMX_MODE46_VECTOR_BYTES)),
                     "v"(pattern)
                 : "memory");
  }
}

/* Initialise the 1,536 B guard with 12 x 128 B zero stores. */
static void d8_guard_init(uint8_t *guard) {
  const uintptr_t base = (uintptr_t)guard;
  const HVX_Vector zero = Q6_V_vzero();
  int v;
  for (v = 0; v < HMX_MODE46_GUARD_VECTORS; ++v) {
    asm volatile("vmem(%0) = %1\n"
                 : : "r"(base + (uintptr_t)(v * HMX_MODE46_VECTOR_BYTES)),
                     "v"(zero)
                 : "memory");
  }
}

/* Byte-wise guard check. Returns the first differing byte offset, or
 * HMX_D8_GUARD_FIRST_BAD_NONE. Reads only the guard, never an operand or
 * out_pos, so it cannot serialise the reuse. */
static int d8_guard_first_bad(const uint8_t *guard) {
  int i;
  for (i = 0; i < HMX_MODE46_GUARD_BYTES; ++i) {
    if (guard[i] != 0) return i;
  }
  return HMX_D8_GUARD_FIRST_BAD_NONE;
}

/* ---- layout 5 diagnostic payload ---------------------------------------
 *
 * Compiled only in a diagnostic build. The registered build has no diagnostic
 * words at all, so there is nothing here that could perturb it.
 */
/* D2_RECORD: read one scratch window three ways and store the verdict plus the
 * eight words each path saw. A macro rather than a function so the stores stay
 * in the audited symbol; a call would move them out of reach of the audit. */
#define D2_RECORD(cl, w, ph)                                                  \
  do {                                                                        \
    for (rr = 0; rr < 3; ++rr) {                                              \
      if (rr == 0) {                                                          \
        d8_cell_read_scalar((const uint32_t *)(const void *)(cl), tmp);        \
      } else if (rr == 1) {                                                   \
        d8_cell_read_vmem((cl), wb, tmp);                                      \
      } else {                                                                \
        d8_cell_read_vmemu((cl), wb, tmp);                                     \
      }                                                                       \
      for (i = 0; i < 8; ++i) {                                               \
        results[154 + ((ph) * 9 + (w) * 3 + rr) * 8 + i] = tmp[i];            \
      }                                                                       \
      {                                                                       \
        const uint32_t seen = (uint32_t)tmp[0];                               \
        results[127 + (ph) * 9 + (w) * 3 + rr] =                              \
            ((rr != 0 && cal != HMX_D8_CAL_OK)                                \
                 ? -1                                                         \
                 : (seen == HMX_D8_D2_MARK((ph), (w))                         \
                        ? 1                                                   \
                        : (seen == 0u ? 0 : 2)));                             \
      }                                                                       \
    }                                                                         \
  } while (0)
#if defined(HMX_D8_DIAG)
static void run_d8_diagnostics(uint8_t *base, int *results, int *metadata,
                               int gate_pass, uint32_t fnv_ahi, uint32_t fnv_alo,
                               uint32_t fnv_whi, uint32_t fnv_wlo,
                               uint32_t guard_pre) {
  uint8_t *wb = base + HMX_D8_D1_WRITEBACK;
  const uint32_t before8 = (uint32_t)results[2];
  int inside, coh, cal;
  int i, ph, w, rd;

  /* --- 1. identity and addresses (all non-destructive) --- */
  inside = hmx_vtcm_inside_image(base);

  results[16] = (int)fnv_ahi;
  results[17] = (int)fnv_alo;
  results[18] = (int)fnv_whi;
  results[19] = (int)fnv_wlo;
  results[21] = (int)((uintptr_t)base & 127u);
  results[25] = (int)(uintptr_t)(const void *)&hmx_vtcm_inside_image;
  results[26] = (int)(uintptr_t)(const void *)&hmx_d8_diag_attr;
  results[27] = (int)(uint32_t)((uintptr_t)base & 0xFFFFFFFFu);
  results[28] = gate_pass ? 1 : 0;
  /* 29 belongs to run(): it writes &attr there before acquire. Writing the
   * anchor here instead made the payload disagree with the slot table - the
   * shipped diag4 run has [29] == [26] for exactly this reason. The stack-side
   * anchor is results[35], which is this function's to write. */
  results[30] = (int)hmx_d8_poison_head;
  results[31] = (int)hmx_d8_poison_tail;
  results[32] = (int)guard_pre;
  results[33] = (int)guard_pre;
  results[34] = (int)HMX_D8_GUARD_FIRST_BAD_NONE;
  results[35] = 0;

  /* --- C4 liveness echo and D3 classification ---
   * The poison head/tail prove the poison helper really stored its frame.
   * The classification says only what class attr+0x8 falls in - it never
   * predicts a value. */
  /* 52/53 belong to run(), which wrote them before acquire. Writing them here
   * again from the same statics would give two owners to one word, which the
   * slot-table harness exists to reject. */
  results[54] = d8_classify_poison(before8);
  results[35] = (int)hmx_d8_poison_addr;

  /* --- C2: validate the write-back channel before any vector reading --- */
  cal = d8_calibrate_writeback(wb, results, 123);

  /* --- D1: three read paths over each operand window --- */
  {
    const uint8_t *win[4];
    int w;
    win[0] = base + HMX_D8_AHI_OFFSET;
    win[1] = base + HMX_D8_ALO_OFFSET;
    win[2] = base + HMX_D8_WHI_OFFSET;
    win[3] = base + HMX_D8_WLO_OFFSET;

    for (w = 0; w < 4; ++w) {
      results[55 + w] = (int)d8_tile_fnv((const uint16_t *)win[w]);
      results[59 + w] = (int)d8_win_fnv_vmem(win[w], wb);
      results[63 + w] = (int)d8_win_fnv_vmemu(win[w], wb);
      results[67 + w] = cal;
      results[71 + w] = cal;
    }

    /* Ahi first 16 u16 by each path, so the host can see the actual words
     * rather than only their hash. */
    {
      const uint16_t *a = (const uint16_t *)win[0];
      HVX_Vector v;
      for (i = 0; i < 16; ++i) results[75 + i] = (int)a[i];
      /* Overwrite the vector columns with what the vector paths actually see:
       * load 128 B, write back through vmemu, read the first 16 u16. */
      asm volatile("%0 = vmem(%1)\n" : "=v"(v) : "r"((uintptr_t)win[0]) : "memory");
      asm volatile("vmemu(%0) = %1\n" : : "r"((uintptr_t)wb), "v"(v) : "memory");
      qurt_mem_syncht();
      {
        const uint16_t *bv = (const uint16_t *)wb;
        for (i = 0; i < 16; ++i) results[91 + i] = (int)bv[i];
      }
      asm volatile("%0 = vmemu(%1)\n" : "=v"(v) : "r"((uintptr_t)win[0]) : "memory");
      asm volatile("vmemu(%0) = %1\n" : : "r"((uintptr_t)wb), "v"(v) : "memory");
      qurt_mem_syncht();
      {
        const uint16_t *bv = (const uint16_t *)wb;
        for (i = 0; i < 16; ++i) results[107 + i] = (int)bv[i];
      }
    }
  }

  /* --- D2: 3 phases x 3 windows x 3 read paths = 27 cells ---
   *
   * One phase per write channel. At the start of a phase every window is
   * zeroed through the scalar channel, so any non-zero word read afterwards can
   * only have come from this phase's channel, and a window that still reads
   * zero means the phase's write did not land there at all.
   *
   * Every window is stamped with marker(channel, window). A read that lands in
   * the wrong window therefore names both the channel and the window it was
   * aimed at, instead of reporting a bare mismatch: that is the whole point of
   * having nine markers rather than three.
   *
   * The three windows and the three write channels are written out in full
   * rather than looped. A loop over the windows makes the destination a
   * register the disassembly audit cannot give a stride, so it could not check
   * where these stores land - which is the one thing this block exists to
   * measure. Unrolled, every destination is base plus a literal. */
  {
    uint8_t *c0 = base + HMX_D8_D2_WIN0;
    uint8_t *c1 = base + HMX_D8_D2_WIN1;
    uint8_t *c2 = base + HMX_D8_D2_WIN2;
    int tmp[8];
    int rr;

    /* phase 0: vmem */
    d8_cell_write_scalar((uint32_t *)(void *)c0, 0u);
    d8_cell_write_scalar((uint32_t *)(void *)c1, 0u);
    d8_cell_write_scalar((uint32_t *)(void *)c2, 0u);
    qurt_mem_syncht();
    d8_cell_write_vmem(c0, HMX_D8_D2_MARK(0, 0));
    d8_cell_write_vmem(c1, HMX_D8_D2_MARK(0, 1));
    d8_cell_write_vmem(c2, HMX_D8_D2_MARK(0, 2));
    qurt_mem_syncht();
    D2_RECORD(c0, 0, 0);
    D2_RECORD(c1, 1, 0);
    D2_RECORD(c2, 2, 0);

    /* phase 1: vmemu */
    d8_cell_write_scalar((uint32_t *)(void *)c0, 0u);
    d8_cell_write_scalar((uint32_t *)(void *)c1, 0u);
    d8_cell_write_scalar((uint32_t *)(void *)c2, 0u);
    qurt_mem_syncht();
    d8_cell_write_vmemu(c0, HMX_D8_D2_MARK(1, 0));
    d8_cell_write_vmemu(c1, HMX_D8_D2_MARK(1, 1));
    d8_cell_write_vmemu(c2, HMX_D8_D2_MARK(1, 2));
    qurt_mem_syncht();
    D2_RECORD(c0, 0, 1);
    D2_RECORD(c1, 1, 1);
    D2_RECORD(c2, 2, 1);

    /* phase 2: scalar */
    d8_cell_write_scalar((uint32_t *)(void *)c0, HMX_D8_D2_MARK(2, 0));
    d8_cell_write_scalar((uint32_t *)(void *)c1, HMX_D8_D2_MARK(2, 1));
    d8_cell_write_scalar((uint32_t *)(void *)c2, HMX_D8_D2_MARK(2, 2));
    qurt_mem_syncht();
    D2_RECORD(c0, 0, 2);
    D2_RECORD(c1, 1, 2);
    D2_RECORD(c2, 2, 2);
  }
  /* --- the diag3 coherence test, LAST (it writes base+0..0xFF) --- */
  coh = hmx_vtcm_coherent(base);
  results[22] = coh & 1;
  results[23] = (coh >> 1) & 1;
  results[24] = inside;

  /* --- D5: the words this function does not assign are explicitly zero ---
   *
   * 0..369 are assigned above. 370..386 belong to run(), which writes them
   * AFTER this returns (they are the post-handler attr snapshot and its change
   * mask), so zeroing them here would be overwritten and would make the
   * declared assignment ambiguous. Everything from 387 on is unassigned and is
   * written as zero so the host sees a defined word rather than stale memory.
   *
   * The harness checks both directions: a write outside the declared set fails,
   * and a declared word that was never written fails. */
  for (i = 387; i < HMX_D8_RESULT_SLOTS; ++i) results[i] = 0;

  /* --- metadata mirrors the verdicts the contract reads --- */
  metadata[HMX_D8_META_MXCLRACC] = (int)((uintptr_t)base & 127u);
  metadata[HMX_D8_META_MMA] = (int)(uint32_t)((uintptr_t)base & 0xFFFFFFFFu);
  metadata[HMX_D8_META_CONVERT] = cal;
  metadata[HMX_D8_META_STORE] = (int)fnv_ahi;
  metadata[HMX_D8_META_PACK] = (int)hmx_d8_diag_local0;
  metadata[HMX_D8_META_BIAS] = (int)hmx_d8_diag_local1;
  metadata[HMX_D8_META_FILL] = inside;
  metadata[HMX_D8_META_ADDRESS] = coh & 1;
  metadata[HMX_D8_META_SELECTOR] = (coh >> 1) & 1;
  metadata[HMX_D8_META_FNV_AHI] = (int)fnv_ahi;
  metadata[HMX_D8_META_FNV_ALO] = (int)fnv_alo;
  metadata[HMX_D8_META_FNV_WHI] = (int)fnv_whi;
  metadata[HMX_D8_META_FNV_WLO] = (int)fnv_wlo;
  metadata[HMX_D8_META_GUARD_PRE] = (int)guard_pre;
  metadata[HMX_D8_META_GUARD_POST] = (int)guard_pre;
  metadata[HMX_D8_META_RESERVED_29] = gate_pass ? 1 : 0; /* D7 GATE_PASS */
  metadata[HMX_D8_META_RESERVED_31] = (int)HMX_D8_DIAG_SENTINEL;
}
#endif /* HMX_D8_DIAG */

/* ---- the handler -------------------------------------------------------
 *
 * Returns 0 on success and on every contract failure that happens after
 * execution started (the reason goes to metadata[HMX_D8_META_FAILURE]).
 * Returns HMX_ERR_HVX only if the HVX lock fails before metadata[9] is
 * written, which is the S1 pre-execution case.
 */
static int run_mode46_d8_one_trial(uint8_t *base, int *results, int *metadata,
                                   int condition) {
  uint16_t *ahi = (uint16_t *)(base + HMX_MODE46_AHI_OFFSET);
  uint16_t *alo = (uint16_t *)(base + HMX_MODE46_ALO_OFFSET);
  uint16_t *whi = (uint16_t *)(base + HMX_MODE46_WHI_OFFSET);
  uint16_t *wlo = (uint16_t *)(base + HMX_MODE46_WLO_OFFSET);
  uint16_t *out = (uint16_t *)(base + HMX_MODE46_OUT_OFFSET);
  uint32_t *bias0 = (uint32_t *)(base + HMX_MODE46_BIAS0_OFFSET);
  uint32_t *bias1 = (uint32_t *)(base + HMX_MODE46_BIAS1_OFFSET);
  uint8_t *guard = (uint8_t *)(base + HMX_MODE46_GUARD_OFFSET);

  const uintptr_t ahi_reg = (uintptr_t)ahi;
  const uintptr_t alo_reg = (uintptr_t)alo;
  const uintptr_t whi_reg = (uintptr_t)whi;
  const uintptr_t wlo_reg = (uintptr_t)wlo;
  const uintptr_t out_reg = (uintptr_t)out;
  const uintptr_t bias0_reg = (uintptr_t)bias0;
  const uintptr_t bias1_reg = ((uintptr_t)bias1) | 1u;

  const int fill_mask = hmx_d8_fill_mask_for_condition(condition);
  int hvx_lock;
  int i;
  uint32_t fnv_ahi, fnv_alo, fnv_whi, fnv_wlo;
  uint32_t guard_pre, guard_post;
  int first_bad;

  /* ---- prologue: operands, bias, guard (outside the critical interval) ----
   *
   * The HVX context is taken FIRST. build_d8_operands and d8_guard_init issue
   * vmem stores, and vmem is an HVX instruction: issued without the lock they
   * do not land.
   *
   * The revision-3 run was read that way ("the four operand tiles hashed to
   * their untouched contents"). That reading is retracted: the tiles hashed to
   * the pack's FLOORED output, which is byte-identical to the .bss slice above
   * the arrays and so looks untouched. Revision 10 identified the real cause
   * (misaligned vector loads, docs/hmx-v81-d8-pack-misalignment-cause.md), and
   * diag2/diag4 held the lock and still failed the gate. The lock stays: it is
   * a precondition for issuing any HVX instruction and costs nothing.
   *
   * It is not an entry of the registered issued order (section 3.1), so taking
   * it first changes no registered target. */
  hvx_lock = qurt_hvx_lock(QURT_HVX_MODE_128B);
  if (hvx_lock) {
    return HMX_ERR_HVX;
  }

  build_d8_operands(base, ahi, alo, whi, wlo);

  init_bias20(bias0, HMX_MODE46_SCALE64_BITS, 0, 0, HMX_MODE46_SHAPE0);
  init_bias20(bias1, HMX_MODE46_SCALE64_BITS, 0, 0, HMX_MODE46_SHAPE4);

  /* Load the two bias sets. The registration lists BIAS 0 and BIAS 1 as
   * issued operations before mxclracc; writing the payload without loading it
   * would leave the convert with no registered bias state. The low two address
   * bits select the set on V81, so set 1 is addressed with |1. */
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias0_reg) : "memory");
  asm volatile("bias = mxmem2(%0)\n" : : "r"(bias1_reg) : "memory");

  d8_guard_init(guard);

  /* Fence the vector stores before the scalar reads below.
   *
   * build_d8_operands and d8_guard_init issue vmem stores; the guard hash and
   * the four operand FNVs then read the same VTCM with ordinary scalar loads.
   * qurt_mem_syncht does not return until every preceding memory transaction
   * from this thread is complete and globally observable (qurt_memory.h), which
   * is exactly the guarantee the read-back needs.
   *
   * This sits in the prologue, outside the registered synchronisation ban,
   * which covers [mxclracc, Store #1]. It therefore changes no registered
   * target: the issued order, the offsets, the fill form, the Convert Rs and the
   * critical interval are untouched.
   *
   * The device run of revision 3 could not distinguish this from the lock bug,
   * because the guard init writes zeros and a read that misses the store also
   * sees zeros. Both are fixed rather than one assumed to cover the other. */
  qurt_mem_syncht();

  guard_pre = mode45_fnv1a(guard, HMX_MODE46_GUARD_BYTES);

  /* The operand FNVs must be taken BEFORE MMA #1: hashing 8 KiB inside the
   * critical interval would insert reads the registered experiment does not
   * have. */
  fnv_ahi = d8_tile_fnv(ahi);
  fnv_alo = d8_tile_fnv(alo);
  fnv_whi = d8_tile_fnv(whi);
  fnv_wlo = d8_tile_fnv(wlo);

  /* Execution starts here: metadata[9] is the first D8-owned word. */
  metadata[HMX_D8_META_BUILD_ID] = HMX_PROBE_BUILD_ID;
  metadata[HMX_D8_META_MXCLRACC] = 0;
  metadata[HMX_D8_META_MMA] = 0;
  metadata[HMX_D8_META_CONVERT] = 0;
  metadata[HMX_D8_META_STORE] = 0;
  metadata[HMX_D8_META_PACK] = 0;
  metadata[HMX_D8_META_BIAS] = 0;
  metadata[HMX_D8_META_FILL] = 0;
  metadata[HMX_D8_META_ADDRESS] = 0;
  metadata[HMX_D8_META_SELECTOR] = (int)hmx_mode46_selector_echo(condition,
                                                                 condition + HMX_D8_Q_FIRST);
  metadata[HMX_D8_META_FNV_AHI] = (int)fnv_ahi;
  metadata[HMX_D8_META_FNV_ALO] = (int)fnv_alo;
  metadata[HMX_D8_META_FNV_WHI] = (int)fnv_whi;
  metadata[HMX_D8_META_FNV_WLO] = (int)fnv_wlo;
  metadata[HMX_D8_META_GUARD_PRE] = (int)guard_pre;
  metadata[HMX_D8_META_GUARD_POST] = 0;
  metadata[HMX_D8_META_GUARD_STATUS] = 0;
  metadata[HMX_D8_META_FAILURE] = HMX_D8_FAIL_NONE;
  metadata[HMX_D8_META_SCHEMA] = (int)HMX_D8_SCHEMA;
  metadata[HMX_D8_META_READBACK] = 0;
  metadata[HMX_D8_META_RESERVED_29] = 0;
  metadata[HMX_D8_META_RESERVED_31] = 0;

  /* The four packs are the four tile writes above; the two bias loads are the
   * two init_bias20 calls. Report them as issued. */
  metadata[HMX_D8_META_PACK] = 4;
  metadata[HMX_D8_META_BIAS] = 2;

  /* Operand FNV gate. The gate itself is unchanged: a mismatch means the tiles
   * are not the registered fixture, so the numeric result would be
   * meaningless.
   *
   * Revision 9 changes only what a DIAGNOSTIC build does with the answer. The
   * diagnostic payload IS the measurement, so it must be produced on both
   * outcomes; revision 8 produced it only on failure, so a passing run in a
   * diagnostic build reported nothing at all. */
  {
    const int gate_pass =
        (fnv_ahi == HMX_MODE46_FNV_AHI && fnv_alo == HMX_MODE46_FNV_ALO &&
         fnv_whi == HMX_MODE46_FNV_WHI && fnv_wlo == HMX_MODE46_FNV_WLO);

#if defined(HMX_D8_DIAG)
    /* D7: the critical interval is not reached on EITHER outcome, and this is
     * not a promise made by this line. HMX_D8_DIAG removes the whole block
     * below from the translation unit, so mxclracc is absent from the object
     * and the disassembly audit verifies the absence mechanically. */
    if (!gate_pass) {
      metadata[HMX_D8_META_FAILURE] = HMX_D8_FAIL_FNV;
      metadata[HMX_D8_META_GUARD_STATUS] = (int)hmx_mode46_guard_status(
          HMX_D8_GUARD_STATUS_OK, HMX_D8_GUARD_FIRST_BAD_NONE,
          HMX_D8_GUARD_INIT_HVX12, HMX_D8_GUARD_CHECK_BYTE);
      metadata[HMX_D8_META_GUARD_POST] = (int)guard_pre;
      metadata[HMX_D8_META_READBACK] = (int)hmx_mode46_readback_echo(0);
    }
    run_d8_diagnostics(base, results, metadata, gate_pass, fnv_ahi, fnv_alo,
                       fnv_whi, fnv_wlo, guard_pre);
    qurt_hvx_unlock();
    return 0;
#else
    if (!gate_pass) {
      metadata[HMX_D8_META_FAILURE] = HMX_D8_FAIL_FNV;
      metadata[HMX_D8_META_GUARD_STATUS] = (int)hmx_mode46_guard_status(
          HMX_D8_GUARD_STATUS_OK, HMX_D8_GUARD_FIRST_BAD_NONE,
          HMX_D8_GUARD_INIT_HVX12, HMX_D8_GUARD_CHECK_BYTE);
      metadata[HMX_D8_META_GUARD_POST] = (int)guard_pre;
      metadata[HMX_D8_META_READBACK] = (int)hmx_mode46_readback_echo(0);
      qurt_hvx_unlock();
      return 0;
    }
#endif
  }

  /* ===================== critical interval begins ===================== */
  /* No syncht, barrier, DMA sync, dummy cvt wait, checksum loop or scalar
   * read of +0/+6144/+8192 from here until FILL AHI. */

  asm volatile("mxclracc.hf\n" ::: "memory");
  metadata[HMX_D8_META_MXCLRACC] = 1;

  /* MMA #1: Ahi x Whi */
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(ahi_reg), "r"(HMX_MODE46_ACT_RT),
          "r"(whi_reg), "r"(HMX_MODE46_WGT_RT)
      : "memory");
  metadata[HMX_D8_META_MMA] = 1;

  /* MMA #2: Ahi x Wlo */
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(ahi_reg), "r"(HMX_MODE46_ACT_RT),
          "r"(wlo_reg), "r"(HMX_MODE46_WGT_RT)
      : "memory");
  metadata[HMX_D8_META_MMA] = 2;

  /* MMA #3: Alo x Whi */
  asm volatile(
      "{ activation.hf = mxmem(%0, %1)\n"
      "  weight.hf = mxmem(%2, %3) }\n"
      : : "r"(alo_reg), "r"(HMX_MODE46_ACT_RT),
          "r"(whi_reg), "r"(HMX_MODE46_WGT_RT)
      : "memory");
  metadata[HMX_D8_META_MMA] = 3;

  /* FILL OUT is mandatory for every condition. */
  d8_fill_tile(out);

  /* Condition fills: B and C fill Wlo, B and D fill Ahi, A fills neither. */
  if (fill_mask & HMX_D8_FILL_WLO) {
    d8_fill_tile(wlo);
  }
  if (fill_mask & HMX_D8_FILL_AHI) {
    d8_fill_tile(ahi);
  }

  /* Convert #1: bias set 0, retain ACC, no feedback. */
  asm volatile("cvt.hf = acc(%0)\n" : : "r"(HMX_MODE46_RS_CVT1) : "memory");
  metadata[HMX_D8_META_CONVERT] = 1;

  /* Store #1 into out_pos. */
  asm volatile("mxmem(%0, %1) = cvt\n"
               : : "r"(out_reg), "r"(HMX_MODE46_WR_RT) : "memory");
  metadata[HMX_D8_META_STORE] = 1;

  /* ====================== critical interval ends ====================== */

  /* Guard post hash and byte check, after Store #1 and before the readback. */
  guard_post = mode45_fnv1a(guard, HMX_MODE46_GUARD_BYTES);
  first_bad = d8_guard_first_bad(guard);

  metadata[HMX_D8_META_GUARD_POST] = (int)guard_post;
  metadata[HMX_D8_META_GUARD_STATUS] = (int)hmx_mode46_guard_status(
      (guard_pre == guard_post && first_bad == HMX_D8_GUARD_FIRST_BAD_NONE)
          ? HMX_D8_GUARD_STATUS_OK
          : HMX_D8_GUARD_STATUS_POST_CHANGED,
      first_bad, HMX_D8_GUARD_INIT_HVX12, HMX_D8_GUARD_CHECK_BYTE);

  metadata[HMX_D8_META_FILL] = (int)hmx_mode46_fill_echo(fill_mask);
  metadata[HMX_D8_META_ADDRESS] = (int)hmx_mode46_address_echo(condition);

  /* Readback: 1,024 slots, zero-extended u16 in DECODED cell order s*32+o
   * (evidence contract rev3 §2 item 9). out_pos is stored in the PRM
   * pair-interleaved crouton order, so slot s*32+o is out[store(s,o)],
   * store(s,o) = (s>>1)*64 + o*2 + (s&1)  (hmx_b3_r2_store_u16).
   *
   * c117515 returned results[i] = out[i], the raw crouton order, while the
   * host's d8_observed_sha hashes the returned order and the registered
   * references are sha256 of the decoded order. That is re-analysis R-1
   * (2026-12-19): no registered reference could match any device output.
   * This loop is the fix; the digest order is decoded, as the contract says. */
  for (i = 0; i < HMX_D8_RESULT_SLOTS; ++i) {
    /* s = i>>5, o = i&31; store(s,o) = (s>>1)*64 + o*2 + (s&1), written
     * directly in i so the loop is a single flat loop (the same shape as
     * the c117515 readback loop, which the audit resolves). */
    results[i] = (int)out[(i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)];
  }
  metadata[HMX_D8_META_READBACK] = (int)hmx_mode46_readback_echo(0);

  /* A dirty guard is a contract failure even when the numbers look right. */
  if (guard_pre != guard_post || first_bad != HMX_D8_GUARD_FIRST_BAD_NONE) {
    metadata[HMX_D8_META_FAILURE] = HMX_D8_FAIL_GUARD_POST;
  }

  qurt_hvx_unlock();
  return 0;
}
