#!/usr/bin/env python3
"""Execute the Mode 54 C scheduling code with CPU arithmetic in place of HMX."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests/hmx_acc_residual_rpc"
sys.path.insert(0, str(RPC))
import hmx_ts3_cpu_test as ref

PRELUDE = r"""
#include <stdio.h>
#include "hmx_ts3_contract.h"
#include "hmx_ts3_cases.h"

typedef int hmx_rs_cnt_t;
static uint16_t hmx_ns1_zero[1024], hmx_ns1_ident[1024];
static uint16_t hmx_ns1_da[1024], hmx_ns1_db[1024], hmx_ns1_dc[1024];
static double acc[1024], decode[65536];

static uint16_t bits(double x) {
  _Float16 v = (_Float16)x;
  uint16_t raw;
  memcpy(&raw, &v, sizeof(raw));
  return raw;
}
static void hmx_ns1_clear_acc(int *c) { memset(acc, 0, sizeof(acc)); }
static void hmx_ns1_plain_add(uint8_t *u, uint8_t *v, const uint16_t *a,
                              const uint16_t *w, int *c) {
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j) {
      double sum = 0;
      for (int k = 0; k < 32; ++k)
        sum += decode[a[i*32+k]] * decode[w[j*32+k]];
      acc[i*32+j] += sum;
    }
}
static void hmx_ns1_b3_add(uint8_t *u, uint8_t *v, const uint16_t *a,
                           const uint16_t *l, const uint16_t *w,
                           const uint16_t *m, int *c) {
  hmx_ns1_plain_add(u,v,a,w,c);
  hmx_ns1_plain_add(u,v,a,m,c);
  hmx_ns1_plain_add(u,v,l,w,c);
}
static void hmx_ns1_read_actual(uint8_t *p, uint8_t *n, uint8_t *r,
                                uint16_t *h, int *c) {
  for (int i = 0; i < 1024; ++i) h[i] = bits(acc[i]);
}
static void hmx_ns1_read_pair(uint8_t *u, uint8_t *v, uint8_t *p, uint8_t *n,
                              uint8_t *r, uint16_t *h, uint16_t *l, int *c) {
  hmx_ns1_read_actual(p,n,r,h,c);
  for (int i = 0; i < 1024; ++i) l[i] = bits(acc[i] - decode[h[i]]);
}
static void hmx_ts3_put_counts(int *a, const int *b, const int *c) {}
"""
MAIN = r"""
int main(void) {
  static uint8_t base[HMX_TS3_VTCM_BYTES];
  static int results[HMX_TS3_RESULT_INTS], metadata[HMX_TS3_METADATA_LEN];
  volatile uint32_t coverage[4];
  int cp[2] = {0, 0}, cb[2] = {0, 0};
  int done_p[2] = {0, 0}, done_b[2] = {0, 0};
  int shp = 0;
  for (int i = 0; i < 65536; ++i) {
    uint16_t raw = (uint16_t)i;
    _Float16 value;
    memcpy(&value, &raw, sizeof(raw));
    decode[i] = value;
  }
  hmx_ts3_init_results(results);
  /* RUN_ARMS */
  if (coverage[0] != 192 || coverage[1] != 384 ||
      coverage[2] != 192 || coverage[3] != 384) return 2;
  FILE *fp = fopen("slots.bin", "wb");
  if (!fp || fwrite(results, sizeof(results), 1, fp) != 1) return 3;
  return fclose(fp);
}
"""


def extract_source(src, ns):
    diag = ns[ns.index("static void hmx_ns1_fill_diag"):ns.index("static int run_mode51_ns")]
    schedule = src[src.index("typedef struct { uint16_t h[8192]"):src.index("static int __attribute__")]
    arms = src[src.index("  hmx_ns1_fill_diag(hmx_ns1_ident"):src.index("  metadata[HMX_TS3_META_COVERAGE_P]")]
    return PRELUDE + diag + schedule + MAIN.replace("/* RUN_ARMS */", arms)


def run_c(code, build):
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        Path(tmp, "check.c").write_text(code, encoding="utf8")
        exe = Path(tmp, "check.exe" if os.name == "nt" else "check")
        subprocess.run(["gcc", "-O2", "-std=gnu11", "-ffp-contract=off", "-I", str(RPC),
                        "check.c", "-o", str(exe)], cwd=tmp, check=True)
        subprocess.run([str(exe)], cwd=tmp, check=True)
        return np.fromfile(Path(tmp, "slots.bin"), dtype="<i4")


def slots_of(raw):
    half = raw.size // 2
    return [raw[:half].reshape(3, 24, 64, 128),
            raw[half:].reshape(3, 24, 128, 64)]


def main():
    src = (RPC / "hmx_mode54_ts3.h").read_text(encoding="utf8")
    ns = (RPC / "hmx_mode51_ns.h").read_text(encoding="utf8")
    code = extract_source(src, ns)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    Path("build/ts3-debug-check.c").write_text(code, encoding="utf8")
    raw = run_c(code, build)
    slots = slots_of(raw)
    data = [ref.fixture_for(ref.SEED, m, n) for m, n in ref.SHAPES]
    expected = []
    for (m, n), (w, a2, nca) in zip(ref.SHAPES, data):
        p = ref.trajectory(w[0], a2[0], nca[0], ref.BETA, ref.LR, ref.COEFF, store=ref.r16)
        pairs = ref.paired_trajectory(w, a2, nca, ref.BETA, ref.LR, ref.COEFF, raw_pair=True)
        expected.append(np.stack((p, pairs[:, 0], pairs[:, 1])).astype("<f2").view("<u2"))
    mismatches = [int((slots[s] != expected[s]).sum()) for s in range(2)]
    print("ts3_cpu_schedule_mismatches_by_shape=", mismatches)
    if any(mismatches):
        raise SystemExit("ts3_cpu_schedule=FAIL")
    print("ts3_cpu_schedule=PASS 1179648 bit-exact slots, coverage=192/384 per shape")
    # Real mutations: remove the right-side transpose and the left-side
    # transpose; each must be detected as a schedule mismatch.
    mutants = (
        ("transpose_right_removed",
         lambda c: c.replace("col, k, t->transpose_right", "col, k, 0")
                   .replace("t->transpose_right ? t->right_rows", "t->right_rows")),
        ("transpose_left_removed",
         lambda c: c.replace("row, k, t->transpose_left", "row, k, 0")),
    )
    for label, mutate in mutants:
        mutant = mutate(code)
        if mutant == code:
            raise SystemExit(f"ts3_mutation_{label}=NOT_APPLIED")
        mslots = slots_of(run_c(mutant, build))
        mm = [int((mslots[s] != expected[s]).sum()) for s in range(2)]
        print(f"ts3_mutation_{label}_mismatches={mm}")
        if not any(mm):
            raise SystemExit(f"ts3_mutation_{label}=NOT_DETECTED")
    print("ts3_mutations=DETECTED transpose_right_removed transpose_left_removed")

if __name__ == "__main__":
    main()
