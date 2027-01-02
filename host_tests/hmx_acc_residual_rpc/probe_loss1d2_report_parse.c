// SPDX-License-Identifier: Apache-2.0
// PC-only selftest: run the actual loss1d-2 host report against synthetic
// scaled output (positive), contract failure and out-of-band negatives, then
// parse its stdout exactly like the runner does (loss1d2_contract=PASS /
// loss1d2_label=... / loss1d2_slots= / loss1d2_meta=) and check full
// slots/meta lengths.  No device, no build, no runner execution.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hmx_loss1d2_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("loss1d2_report_parse_failure=%s\n", tag); }
}

static int meta[HMX_LOSS1D2_METADATA_LEN];
static int slots[HMX_LOSS1D2_RESULT_INTS];

static void fill_meta(unsigned build) {
  int i, k;
  memset(meta, 0, sizeof(meta));
  meta[0] = (int)HMX_C2_MAGIC;
  meta[1] = HMX_C2_ARCH;
  meta[2] = HMX_LOSS1D2_VTCM_BYTES;
  meta[7] = 1;
  meta[8] = HMX_LOSS1D2_TRIALS;
  meta[HMX_LOSS1D2_META_BUILD_ID] = (int)build;
  meta[HMX_LOSS1D2_META_BUILD_ID2] = (int)build;
  meta[HMX_LOSS1D2_META_SCHEMA] = (int)HMX_LOSS1D2_SCHEMA;
  meta[HMX_LOSS1D2_META_SELECTOR] = (int)hmx_c2_pack_selector(HMX_LOSS1D2_MODE, HMX_LOSS1D2_Q);
  meta[HMX_LOSS1D2_META_PRISTINE_FNV] = (int)HMX_LOSS1D2_PRISTINE_FNV;
  meta[HMX_LOSS1D2_META_ADDRESS_GATE] = 0x1F;
  meta[HMX_LOSS1D2_META_VTCM_GUARD] = 3;
  meta[HMX_LOSS1D2_META_L2_GUARD] = 3;
  meta[HMX_LOSS1D2_META_UNTOUCHED] = 1;
  meta[HMX_LOSS1D2_META_GUARD_ECHO_VTCM] = (int)HMX_LOSS1D2_EXPECT_ECHO;
  meta[HMX_LOSS1D2_META_GUARD_ECHO_L2] = (int)HMX_LOSS1D2_EXPECT_ECHO;
  meta[HMX_LOSS1D2_META_LOG0] = 0x46543001;
  meta[HMX_LOSS1D2_META_LOG1] = 0x46543002;
  meta[HMX_LOSS1D2_META_LOG2] = 0x46543003;
  meta[HMX_LOSS1D2_META_LOG_LEN] = 3;
  meta[HMX_LOSS1D2_META_BIAS_LOADS] = HMX_LOSS1D2_EXPECT_BIAS_LOADS;
  meta[HMX_LOSS1D2_META_RS_PAIR] = (int)HMX_LOSS1D2_EXPECT_RS_PAIR;
  meta[HMX_LOSS1D2_META_BIAS_SETS] = (int)HMX_LOSS1D2_EXPECT_BIAS_SETS;
  meta[HMX_LOSS1D2_META_BIAS0_ADDR] = HMX_RS_BIAS0_OFFSET;
  meta[HMX_LOSS1D2_META_BIAS1_ADDR] = HMX_RS_BIAS1_OFFSET;
  meta[HMX_LOSS1D2_META_RESTORE_PRE] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_POST] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_WGT] = (int)0xD237A362u;
  meta[HMX_LOSS1D2_META_RESTORE_MATCH] = 1;
  meta[HMX_LOSS1D2_META_TOTAL_SYNC] = HMX_LOSS1D2_EXPECT_TOTAL_SYNC;
  meta[HMX_LOSS1D2_META_INIT_SYNC] = HMX_LOSS1D2_EXPECT_INIT_SYNC;
  meta[HMX_LOSS1D2_META_ITERS] = HMX_LOSS1D2_NS_STEPS;
  meta[HMX_LOSS1D2_META_COMPLETED_ITERS] = HMX_LOSS1D2_NS_STEPS;
  meta[HMX_LOSS1D2_META_GATE_POINTS] = HMX_LOSS1D2_CASES;
  meta[HMX_LOSS1D2_META_COVERAGE] = HMX_LOSS1D2_EXPECT_COVERAGE;
  meta[HMX_LOSS1D2_META_CASES] = HMX_LOSS1D2_CASES;
  meta[HMX_LOSS1D2_META_CASE_COUNTERS] = 1;
  meta[HMX_LOSS1D2_META_TOTAL_PRISTINE] = (int)HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_LO] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_LO;
  meta[HMX_LOSS1D2_META_INPUT_AGGREGATE_HI] = (int)HMX_LOSS1D2_INPUT_AGGREGATE_HI;
  meta[HMX_LOSS1D2_META_PLANE_PRISTINE] = 1;
  meta[HMX_LOSS1D2_META_META_PADDING] = 1;
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int blk = HMX_LOSS1D2_META_CASE_BASE + k * HMX_LOSS1D2_META_CASE_STRIDE;
    for (i = 0; i < 13; ++i) meta[blk + i] = HMX_LOSS1D2_EXPECT_CASE[HMX_LOSS1D2_CASE_SHAPE[k]][i];
    meta[blk + HMX_LOSS1D2_V_COVERAGE] = HMX_LOSS1D2_CASE_COVERAGE[HMX_LOSS1D2_CASE_SHAPE[k]];
    meta[blk + HMX_LOSS1D2_META_CASE_COMPLETED] = 1;
  }
}

/* Simulated scaled output: reconstruct the reference scaled by (1+delta) and
   split to f16 hi/lo; relL2 ~ delta (within band for delta 1e-5). */
static void fill_results(double delta) {
  int k, i;
  hmx_loss1d2_init_results(slots);
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int cells = hmx_loss1d2_cases[k].rows * hmx_loss1d2_cases[k].cols;
    int *hi = slots + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    int *lo = slots + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    for (i = 0; i < cells; ++i) {
      const double v = hmx_loss1d2_ref[k * 8192 + i] * (1.0 + delta);
      const uint16_t h = double_to_fp16(v);
      const uint16_t l = double_to_fp16(v - fp16_to_double(h));
      hi[i] = (int)h;
      lo[i] = (int)l;
    }
  }
}

/* Parse the report stdout from a file: returns 1 if contract PASS and the
   label matches the expected one; checks slots/meta line lengths. */
static int parse_report(const char *path, const char *want_label, int *has_contract_pass,
                        int *slots_len, int *meta_len) {
  FILE *f = fopen(path, "rb");
  char *line = (char *)malloc(4 * 1024 * 1024);
  int ok = 0;
  if (!f) { free(line); return 0; }
  *has_contract_pass = 0; *slots_len = 0; *meta_len = 0;
  while (fgets(line, 4 * 1024 * 1024, f)) {
    size_t n = strlen(line);
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
    if (strncmp(line, "loss1d2_contract=PASS", 21) == 0) *has_contract_pass = 1;
    if (strncmp(line, "loss1d2_label=", 14) == 0) {
      ok = strcmp(line + 14, want_label) == 0;
    }
    if (strncmp(line, "loss1d2_slots=", 14) == 0) {
      int c = 0; const char *p = line + 14;
      if (*p) { ++c; for (; *p; ++p) if (*p == ',') ++c; }
      *slots_len = c;
    }
    if (strncmp(line, "loss1d2_meta=", 13) == 0) {
      int c = 0; const char *p = line + 13;
      if (*p) { ++c; for (; *p; ++p) if (*p == ',') ++c; }
      *meta_len = c;
    }
  }
  fclose(f);
  free(line);
  return ok;
}

int main(void) {
  int pass, sl, ml;
  if (!hmx_loss1d2_load_ref(NULL)) {
    printf("loss1d2_report_parse=SKIP no_ref\n");
    return 0;
  }
  /* Positive: scaled output within band. */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_results(1e-5);
  {
    FILE *tmp = freopen("build/loss1a/loss1d2_report_pos.txt", "wb", stdout);
    (void)tmp;
  }
  hmx_loss1d2_report(0, slots, meta, 1, HMX_LOSS1D2_Q, (int)HMX_LOSS1D2_STAMP, 0);
  fflush(stdout);
  ck(parse_report("build/loss1a/loss1d2_report_pos.txt", "LOSS1D_NS5_WITHIN_PREREG_BAND",
                  &pass, &sl, &ml), "positive_label");
  ck(pass == 1, "positive_contract_pass");
  ck(sl == HMX_LOSS1D2_RESULT_INTS, "positive_slots_len");
  ck(ml == HMX_LOSS1D2_METADATA_LEN, "positive_meta_len");
  /* Out-of-band negative: large delta. */
  fill_results(1e-2);
  {
    FILE *tmp = freopen("build/loss1a/loss1d2_report_oob.txt", "wb", stdout);
    (void)tmp;
  }
  hmx_loss1d2_report(0, slots, meta, 1, HMX_LOSS1D2_Q, (int)HMX_LOSS1D2_STAMP, 0);
  fflush(stdout);
  ck(parse_report("build/loss1a/loss1d2_report_oob.txt", "LOSS1D_NS5_OUT_OF_SET",
                  &pass, &sl, &ml), "oob_label");
  ck(pass == 1, "oob_contract_pass");
  ck(sl == HMX_LOSS1D2_RESULT_INTS && ml == HMX_LOSS1D2_METADATA_LEN, "oob_lengths");
  /* Contract failure negative: mutated pristine FNV. */
  fill_meta(HMX_LOSS1D2_STAMP);
  meta[HMX_LOSS1D2_META_PRISTINE_FNV] ^= 1;
  fill_results(1e-5);
  {
    FILE *tmp = freopen("build/loss1a/loss1d2_report_fail.txt", "wb", stdout);
    (void)tmp;
  }
  hmx_loss1d2_report(0, slots, meta, 1, HMX_LOSS1D2_Q, (int)HMX_LOSS1D2_STAMP, 0);
  fflush(stdout);
  ck(parse_report("build/loss1a/loss1d2_report_fail.txt", "LOSS1D_NS5_CONTRACT_FAILED",
                  &pass, &sl, &ml), "contract_failed_label");
  ck(pass == 0, "contract_failed_no_pass");
  printf("loss1d2_report_parse=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
}
