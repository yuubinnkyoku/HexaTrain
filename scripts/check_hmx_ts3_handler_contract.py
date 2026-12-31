#!/usr/bin/env python3
"""Run the actual ts-3 handler (hmx_mode54_ts3.h) on CPU and contract-check the
metadata it generates, then verify that removing the COMPLETED_ITERS write from
the handler is detected as a contract failure.

This is not a re-implementation: the handler source text is included verbatim
(only the two DSP-only `bias = mxmem2(...)` inline asm lines are replaced by
no-ops because x86 cannot assemble them; they do not touch metadata).  The
hmx_ns1_* / hmx_c2_* / hmx_rs_* primitives are CPU stubs that reproduce the
counter increments of the DSP primitives so the handler-generated metadata is
checked by the real hmx_ts3_contract_check().
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests/hmx_acc_residual_rpc"

PRELUDE = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stddef.h>
/* Skip the DSP NS header; CPU stubs below replace its primitives. */
#define HEXATRAIN_HMX_MODE51_NS_H 1
#define HMX_PROBE_BUILD_ID HMX_TS3_STAMP
#define HMX_ERR_VTCM 14003
#define HMX_ERR_HVX 14010
#include "hmx_ts3_contract.h"
#include "hmx_ts3_cases.h"

typedef struct {
  int mx, mma, cvt, store, mma_plain, mma_b3;
  int recon_loops, recon_vectors;
  int sync;
  int prologue_tiles, prologue_vectors;
  int midkernel_tiles, midkernel_vectors;
  int restore_bad;
  uint32_t restore_pre, restore_post, restore_wgt;
} hmx_rs_cnt_t;

static uint8_t hmx_rs_l2_arena[HMX_RS_L2_ARENA_BYTES] __attribute__((aligned(128)));
static uint16_t hmx_ns1_ident[1024], hmx_ns1_zero[1024];
static uint16_t hmx_ns1_da[1024], hmx_ns1_db[1024], hmx_ns1_dc[1024];
static uint16_t hmx_ns1_neg[1024];
static double cpu_acc[1024], cpu_decode[65536];

static uint16_t cpu_bits(double x) {
  _Float16 v = (_Float16)x;
  uint16_t raw;
  memcpy(&raw, &v, sizeof(raw));
  return raw;
}
static void hmx_ns1_fill_diag(uint16_t *dst, uint16_t bits) {
  int i;
  for (i = 0; i < 1024; ++i) dst[i] = 0;
  for (i = 0; i < 32; ++i) dst[i * 32 + i] = bits;
}
static void hmx_ns1_clear_acc(hmx_rs_cnt_t *c) {
  memset(cpu_acc, 0, sizeof(cpu_acc));
  ++c->mx;
}
static void cpu_mma(const uint16_t *a, const uint16_t *w) {
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j) {
      double sum = 0;
      for (int k = 0; k < 32; ++k)
        sum += cpu_decode[a[i * 32 + k]] * cpu_decode[w[j * 32 + k]];
      cpu_acc[i * 32 + j] += sum;
    }
}
static void hmx_ns1_plain_add(uint8_t *u, uint8_t *v, const uint16_t *a,
                              const uint16_t *w, hmx_rs_cnt_t *c) {
  (void)u; (void)v;
  cpu_mma(a, w);
  ++c->mma; ++c->mma_plain;
  c->sync += 2;
}
static void hmx_ns1_b3_add(uint8_t *u, uint8_t *v, const uint16_t *a,
                           const uint16_t *l, const uint16_t *w,
                           const uint16_t *m, hmx_rs_cnt_t *c) {
  (void)u; (void)v;
  cpu_mma(a, w);
  cpu_mma(a, m);
  cpu_mma(l, w);
  c->mma += 3; c->mma_b3 += 3;
  c->sync += 6;
  c->prologue_tiles += 5; c->prologue_vectors += 80;
  c->midkernel_tiles += 3; c->midkernel_vectors += 48;
  c->restore_pre = c->restore_post = c->restore_wgt = 0xD237A362u;
}
static void hmx_ns1_read_actual(uint8_t *p, uint8_t *n, uint8_t *r,
                                uint16_t *h, hmx_rs_cnt_t *c) {
  (void)p; (void)n; (void)r;
  for (int i = 0; i < 1024; ++i) h[i] = cpu_bits(cpu_acc[i] / 64.0);
  c->cvt += 2; c->store += 2; c->sync += 2;
  c->recon_loops += 1; c->recon_vectors += 16;
}
static void hmx_ns1_read_pair(uint8_t *u, uint8_t *v, uint8_t *p, uint8_t *n,
                              uint8_t *r, uint16_t *h, uint16_t *l,
                              hmx_rs_cnt_t *c) {
  (void)u; (void)v; (void)p; (void)n; (void)r;
  for (int i = 0; i < 1024; ++i) {
    h[i] = cpu_bits(cpu_acc[i] / 64.0);
    l[i] = cpu_bits((cpu_acc[i] - cpu_decode[h[i]]) / 64.0);
  }
  c->cvt += 4; c->store += 4; c->sync += 6;
  c->recon_loops += 2; c->recon_vectors += 32;
  c->mma += 1; c->mma_plain += 1;
}
static void qurt_mem_syncht(void) {}
static int qurt_hvx_lock(int mode) { (void)mode; return 0; }
static void qurt_hvx_unlock(void) {}
#define QURT_HVX_MODE_128B 0
static void init_bias20(uint32_t *p, uint32_t a, int b, int c, int d) {
  (void)p; (void)a; (void)b; (void)c; (void)d;
}
static void hmx_c2_fill_vectors(uint8_t *dst, int vectors, uint16_t word) {
  for (int v = 0; v < vectors; ++v) {
    uint16_t *w = (uint16_t *)(void *)(dst + v * 128);
    for (int i = 0; i < 64; ++i) w[i] = word;
  }
}
static void hmx_c2_scalar_refill_guard(uint8_t *guard) {
  uint32_t *w = (uint32_t *)(void *)guard;
  for (int j = 0; j < 32; ++j) w[j] = 0x5A5A5A5Au;
}
static int hmx_c2_guard_first_bad_u16(const uint8_t *guard, uint16_t *word) {
  const uint16_t *w = (const uint16_t *)guard;
  for (int i = 0; i < 64; ++i) {
    if (w[i] != HMX_RS_GUARD_SENTINEL) { if (word) *word = w[i]; return i; }
  }
  return -1;
}
static inline int hmx_c2_guard_bits(int lo_ok, int hi_ok) {
  return (lo_ok ? 1 : 0) | (hi_ok ? 2 : 0);
}
static int hmx_rs_untouched_first_bad(const uint8_t *base, uint16_t *word) {
  for (int i = 0; i < HMX_RS_VTCM_UNTOUCHED_BYTES; ++i) {
    if (base[HMX_RS_VTCM_UNTOUCHED_OFFSET + i] != 0) {
      if (word) *word = (uint16_t)base[HMX_RS_VTCM_UNTOUCHED_OFFSET + i];
      return (int)(HMX_RS_VTCM_UNTOUCHED_OFFSET + i);
    }
  }
  return 0;
}
"""

MAIN = r"""
static uint8_t base[HMX_TS3_VTCM_BYTES] __attribute__((aligned(128)));
static int results[HMX_TS3_RESULT_INTS];
static int metadata[HMX_TS3_METADATA_LEN];

int main(int argc, char **argv) {
  int rc;
  hmx_ts3_contract_t c;
  const char *mode = argc > 1 ? argv[1] : "nominal";
  (void)mode;
  for (int i = 0; i < 65536; ++i) {
    uint16_t raw = (uint16_t)i;
    _Float16 v;
    memcpy(&v, &raw, sizeof(raw));
    cpu_decode[i] = v;
  }
  memset(metadata, 0, sizeof(metadata));
  memset(results, 0, sizeof(results));
  /* Generic words 0..8 are written by the DSP probe before the handler. */
  metadata[HMX_C2_META_GENERIC_MAGIC] = (int)HMX_C2_MAGIC;
  metadata[HMX_C2_META_GENERIC_ARCH] = HMX_C2_ARCH;
  metadata[HMX_C2_META_GENERIC_VTCM] = HMX_TS3_VTCM_BYTES;
  metadata[HMX_C2_META_GENERIC_POWER] = 0;
  metadata[HMX_C2_META_GENERIC_LOCK_A] = 0;
  metadata[HMX_C2_META_GENERIC_LOCK_B] = 0;
  metadata[HMX_C2_META_GENERIC_HMX] = 1;
  metadata[HMX_C2_META_GENERIC_TRIALS] = HMX_TS3_TRIALS;
  rc = run_mode54_ts3(base, results, metadata);
  c = hmx_ts3_contract_check(metadata, HMX_TS3_METADATA_LEN, HMX_TS3_Q,
                             HMX_TS3_STAMP);
  printf("handler_rc=%d contract_all_ok=%d first_bad=%s completed=%d arms=%d,%d,%d,%d\n",
         rc, c.all_ok, c.first_bad, metadata[HMX_TS3_META_COMPLETED_ITERS],
         metadata[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_ARM_P],
         metadata[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_ARM_B],
         metadata[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE + HMX_TS3_META_SHAPE_ARM_P],
         metadata[HMX_TS3_META_SHAPE_BASE + HMX_TS3_META_SHAPE_STRIDE + HMX_TS3_META_SHAPE_ARM_B]);
  if (c.all_ok) {
    if (rc != 0) return 10;
    return 0;
  }
  return 1;
}
"""


def load_handler():
    src = (RPC / "hmx_mode54_ts3.h").read_text(encoding="utf8")
    # Replace only the two DSP-only bias register loads (inline asm that x86
    # cannot assemble; they do not write metadata).
    for var in ("b0", "b1"):
        old = 'asm volatile("bias = mxmem2(%0)\\n" : : "r"(' + var + ') : "memory");'
        if old not in src:
            raise SystemExit("ts3_handler_contract=FAIL missing bias asm for " + var)
        src = src.replace(old, "(void)" + var + ";")
    return src


def build_c(handler_src):
    return PRELUDE + handler_src + MAIN


def run_c(code, build, tag):
    with __import__("tempfile").TemporaryDirectory(dir=build) as tmp:
        Path(tmp, "handler_check.c").write_text(code, encoding="utf8")
        exe = Path(tmp, "handler_check.exe" if os.name == "nt" else "handler_check")
        subprocess.run(["gcc", "-O2", "-std=gnu11", "-ffp-contract=off", "-I", str(RPC),
                        "handler_check.c", "-o", str(exe)], cwd=tmp, check=True)
        proc = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True)
        return proc.returncode, proc.stdout.strip()


def main():
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    handler = load_handler()
    code = build_c(handler)
    rc, out = run_c(code, build, "nominal")
    print("ts3_handler_contract_nominal: " + out)
    if rc != 0 or "contract_all_ok=1" not in out or "first_bad=ok" not in out:
        raise SystemExit("ts3_handler_contract=FAIL nominal handler metadata rejected")
    if "completed=24 arms=24,24,24,24" not in out:
        raise SystemExit("ts3_handler_contract=FAIL nominal completion counts wrong")

    # Mutation 1: remove the COMPLETED_ITERS write from the actual handler.
    line = "  metadata[HMX_TS3_META_COMPLETED_ITERS] =\n      hmx_ts3_min4(done_p[0], done_p[1], done_b[0], done_b[1]);\n"
    if line not in handler:
        raise SystemExit("ts3_handler_contract=FAIL mutation anchor missing")
    mut = handler.replace(line, "")
    rc, out = run_c(build_c(mut), build, "mut_completed")
    print("ts3_handler_contract_mut_completed_removed: " + out)
    if rc == 0 or "contract_all_ok=0" not in out or "first_bad=iters" not in out:
        raise SystemExit("ts3_handler_contract=FAIL mutation completed_removed NOT detected")
    print("ts3_handler_mutation_completed_removed=DETECTED")

    # Mutation 2: remove the per-arm completed write for the P arm.
    line2 = "    metadata[sb + HMX_TS3_META_SHAPE_ARM_P] = done_p[shp];\n"
    if line2 not in handler:
        raise SystemExit("ts3_handler_contract=FAIL arm mutation anchor missing")
    mut2 = handler.replace(line2, "")
    rc, out = run_c(build_c(mut2), build, "mut_arm")
    print("ts3_handler_contract_mut_arm_removed: " + out)
    if rc == 0 or "contract_all_ok=0" not in out:
        raise SystemExit("ts3_handler_contract=FAIL mutation arm_removed NOT detected")
    print("ts3_handler_mutation_arm_removed=DETECTED")

    print("ts3_handler_contract=PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"ts3_handler_contract=FAIL ({exc})", file=sys.stderr)
        sys.exit(1)