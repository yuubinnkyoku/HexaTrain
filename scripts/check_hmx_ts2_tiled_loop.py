#!/usr/bin/env python3
"""Execute the Mode 53 C scheduling code with CPU arithmetic in place of HMX."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests/hmx_acc_residual_rpc"
sys.path.insert(0, str(RPC))
import hmx_ts2_cpu_test as ref

PRELUDE = r"""
#include <stdio.h>
#include "hmx_ts2_contract.h"
#include "hmx_ts2_cases.h"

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
static void hmx_ts2_put_counts(int *a, const int *b, const int *c) {}
"""
MAIN = r"""
int main(void) {
  static uint8_t base[HMX_TS2_VTCM_BYTES];
  static int results[HMX_TS2_RESULT_INTS], metadata[HMX_TS2_METADATA_LEN];
  volatile uint32_t coverage[2];
  int cp = 0, cb = 0;
  for (int i = 0; i < 65536; ++i) {
    uint16_t raw = (uint16_t)i;
    _Float16 value;
    memcpy(&value, &raw, sizeof(raw));
    decode[i] = value;
  }
  hmx_ts2_init_results(results);
  /* RUN_ARMS */
  if (coverage[0] != 96 || coverage[1] != 192) return 2;
  FILE *fp = fopen("slots.bin", "wb");
  if (!fp || fwrite(results, sizeof(results), 1, fp) != 1) return 3;
  return fclose(fp);
}
"""


def main():
    src = (RPC / "hmx_mode53_ts2.h").read_text(encoding="utf8")
    ns = (RPC / "hmx_mode51_ns.h").read_text(encoding="utf8")
    diag = ns[ns.index("static void hmx_ns1_fill_diag"):ns.index("static int run_mode51_ns")]
    schedule = src[src.index("typedef struct { uint16_t h[4096]"):src.index("static int __attribute__")]
    arms = src[src.index("  hmx_ns1_fill_diag(hmx_ns1_ident"):src.index("  metadata[HMX_TS2_META_COVERAGE_P]")]
    code = PRELUDE + diag + schedule + MAIN.replace("/* RUN_ARMS */", arms)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        Path(tmp, "check.c").write_text(code, encoding="utf8")
        exe = Path(tmp, "check.exe" if os.name == "nt" else "check")
        subprocess.run(["gcc", "-O2", "-std=gnu11", "-ffp-contract=off", "-I", str(RPC),
                        "check.c", "-o", str(exe)], cwd=tmp, check=True)
        subprocess.run([str(exe)], cwd=tmp, check=True)
        slots = np.fromfile(Path(tmp, "slots.bin"), dtype="<i4").reshape(3, 24, 64, 64)
    params = (0.89990234375, 0.0200042724609375, (3.4453125, -4.7734375, 2.03125))
    data = ref.fixture()
    p = ref.trajectory(*(m[0] for m in data), *params, store=ref.r16)
    pairs = ref.paired_trajectory(*data, *params, raw_pair=True)
    expected = np.stack((p, pairs[:, 0], pairs[:, 1])).astype("<f2").view("<u2")
    equal = slots == expected
    print("ts2_cpu_schedule_mismatches_by_plane=", (~equal).sum(axis=(1, 2, 3)).tolist())
    if not equal.all():
        raise SystemExit("ts2_cpu_schedule=FAIL")
    print("ts2_cpu_schedule=PASS 294912 bit-exact slots, coverage=96/192")


if __name__ == "__main__":
    main()
