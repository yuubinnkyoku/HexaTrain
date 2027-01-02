// SPDX-License-Identifier: Apache-2.0
// PC-only selftest: run the actual loss1d-2 host report with the EMBEDDED
// pinned FP64 reference (no fallback), scaled simulator output bytes
// (build/loss1a/scaled_out.json.hi_lo.bin, ignored private) and realistic
// sentinel padding; parse its stdout exactly like the runner; require the
// real PASS verdict; then run mutated negatives (case-base overlap 48, wrong
// shape, dirty padding, pristine active plane, out-of-band, contract fail).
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
  meta[HMX_LOSS1D2_META_COMPLETED_CASES] = HMX_LOSS1D2_CASES;
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int blk = HMX_LOSS1D2_META_CASE_BASE + k * HMX_LOSS1D2_META_CASE_STRIDE;
    for (i = 0; i < 13; ++i) meta[blk + i] = HMX_LOSS1D2_EXPECT_CASE[HMX_LOSS1D2_CASE_SHAPE[k]][i];
    meta[blk + HMX_LOSS1D2_V_COVERAGE] = HMX_LOSS1D2_CASE_COVERAGE[HMX_LOSS1D2_CASE_SHAPE[k]];
    meta[blk + 14] = HMX_LOSS1D2_NS_STEPS;
    meta[blk + HMX_LOSS1D2_META_CASE_COMPLETED] = 1;
  }
}

/* Fill slots from the scaled simulator hi/lo bytes (12 cases, canonical wide,
   hi then lo LE per case) with realistic sentinel padding on inactive cells. */
static int fill_from_sim(const char *path) {
  FILE *f = fopen(path, "rb");
  int k, i;
  if (!f) return 0;
  for (k = 0; k < HMX_LOSS1D2_PLANES; ++k) {
    int *plane = slots + k * HMX_LOSS1D2_PLANE_INTS;
    for (i = 0; i < HMX_LOSS1D2_PLANE_INTS; ++i) plane[i] = (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3];
  }
  for (k = 0; k < HMX_LOSS1D2_CASES; ++k) {
    const int cells = hmx_loss1d2_cases[k].rows * hmx_loss1d2_cases[k].cols;
    uint16_t *hi = (uint16_t *)malloc((size_t)cells * 2), *lo = (uint16_t *)malloc((size_t)cells * 2);
    int *h = slots + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    int *l = slots + HMX_LOSS1D2_LO_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    if (fread(hi, 2, (size_t)cells, f) != (size_t)cells || fread(lo, 2, (size_t)cells, f) != (size_t)cells) {
      free(hi); free(lo); fclose(f); return 0;
    }
    for (i = 0; i < cells; ++i) { h[i] = (int)hi[i]; l[i] = (int)lo[i]; }
    free(hi); free(lo);
  }
  fclose(f);
  return 1;
}

/* Parse the report stdout: returns the label (or "") and sets contract_pass;
   verifies the exact unique lines and lengths. */
static int parse_report(const char *path, char *label_out, size_t label_sz,
                        int *has_contract_pass, int *has_contract_fail,
                        int *slots_len, int *meta_len, int *n_cases) {
  FILE *f = fopen(path, "rb");
  char *line = (char *)malloc(4 * 1024 * 1024);
  int label_seen = 0;
  if (!f) { free(line); return 0; }
  *has_contract_pass = 0; *has_contract_fail = 0; *slots_len = 0; *meta_len = 0; *n_cases = 0;
  label_out[0] = 0;
  while (fgets(line, 4 * 1024 * 1024, f)) {
    size_t n = strlen(line);
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
    if (strcmp(line, "loss1d2_contract=PASS") == 0) *has_contract_pass = 1;
    else if (strcmp(line, "loss1d2_contract=FAIL") == 0) *has_contract_fail = 1;
    else if (strncmp(line, "loss1d2_label=", 14) == 0) {
      strncpy(label_out, line + 14, label_sz - 1); label_out[label_sz - 1] = 0; label_seen = 1;
    } else if (strncmp(line, "loss1d2_slots=", 14) == 0) {
      int c = 0; const char *p = line + 14;
      if (*p) { ++c; for (; *p; ++p) if (*p == ',') ++c; }
      *slots_len = c;
    } else if (strncmp(line, "loss1d2_meta=", 13) == 0) {
      int c = 0; const char *p = line + 13;
      if (*p) { ++c; for (; *p; ++p) if (*p == ',') ++c; }
      *meta_len = c;
    } else if (strncmp(line, "loss1d2_case=", 13) == 0) {
      ++*n_cases;
    }
  }
  fclose(f); free(line);
  return label_seen;
}

static void run_report(const char *path, char *label, size_t ls, int *cp, int *cf,
                       int *sl, int *ml, int *nc) {
  FILE *tmp = freopen(path, "wb", stdout);
  (void)tmp;
  hmx_loss1d2_report(0, slots, meta, 1, HMX_LOSS1D2_Q, (int)HMX_LOSS1D2_STAMP, 0);
  fflush(stdout);
  parse_report(path, label, ls, cp, cf, sl, ml, nc);
}

int main(void) {
  char label[128];
  int cp, cf, sl, ml, nc;
#if !defined(HMX_LOSS1D2_REF_EMBEDDED)
  printf("loss1d2_report_parse=FAIL embedded_reference_missing\n");
  return 1;
#else
  if (!hmx_loss1d2_load_ref(NULL)) { printf("loss1d2_report_parse=FAIL ref_load\n"); return 1; }
  ck(hmx_loss1d2_ref_fnv_check() == 0, "embedded_ref_checksum_ok");
  fill_meta(HMX_LOSS1D2_STAMP);
  if (!fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin")) {
    printf("loss1d2_report_parse=FAIL sim_bytes_missing\n");
    return 1;
  }
  ck(hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "sim_slots_ok");
  /* Positive: real PASS with scaled simulator bytes + sentinel padding. */
  run_report("build/loss1a/loss1d2_report_pos.txt", label, sizeof(label), &cp, &cf, &sl, &ml, &nc);
  ck(cp == 1 && cf == 0, "positive_contract_pass");
  ck(strcmp(label, "LOSS1D_NS5_WITHIN_PREREG_BAND") == 0, "positive_label_within_band");
  ck(sl == HMX_LOSS1D2_RESULT_INTS && ml == HMX_LOSS1D2_METADATA_LEN, "positive_lengths");
  ck(nc == 12, "positive_12_summaries");
  /* Negative: case-base overlap 48 (META_META_PADDING aliased). */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin");
  meta[48] = HMX_LOSS1D2_EXPECT_CASE[0][0]; /* case 0 MMA written over padding */
  run_report("build/loss1a/loss1d2_report_neg48.txt", label, sizeof(label), &cp, &cf, &sl, &ml, &nc);
  ck(cp == 0 && cf == 1 && strcmp(label, "LOSS1D_NS5_CONTRACT_FAILED") == 0, "neg_case_base_overlap_48");
  /* Negative: wrong shape (case 5 is wide; use square coverage). */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin");
  meta[HMX_LOSS1D2_META_CASE_BASE + 5 * HMX_LOSS1D2_META_CASE_STRIDE + HMX_LOSS1D2_V_COVERAGE] = HMX_LOSS1D2_COVERAGE_PER_CASE_SQUARE;
  run_report("build/loss1a/loss1d2_report_negshape.txt", label, sizeof(label), &cp, &cf, &sl, &ml, &nc);
  ck(cp == 0 && cf == 1 && strcmp(label, "LOSS1D_NS5_CONTRACT_FAILED") == 0, "neg_wrong_shape");
  /* Negative: dirty padding in an active plane (inactive cell mutated). */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin");
  slots[HMX_LOSS1D2_HI_BASE + 0 * HMX_LOSS1D2_PLANE_INTS + 64 * 64 + 3] = 0x1234;
  ck(!hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "neg_dirty_padding");
  /* Negative: half NaN/Inf in an active cell of the positive report. */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin");
  slots[HMX_LOSS1D2_HI_BASE + 0 * HMX_LOSS1D2_PLANE_INTS + 5] = 0x7C00; /* NaN */
  ck(!hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "neg_active_half_nan");
  slots[HMX_LOSS1D2_HI_BASE + 0 * HMX_LOSS1D2_PLANE_INTS + 5] = 0x7C01;
  ck(!hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "neg_active_half_nan2");
  slots[HMX_LOSS1D2_HI_BASE + 0 * HMX_LOSS1D2_PLANE_INTS + 5] = 0xFC00; /* -Inf */
  ck(!hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "neg_active_half_inf");
  /* Negative: pristine active plane (all sentinel). */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin");
  for (int i = 0; i < 64 * 64; ++i) slots[HMX_LOSS1D2_HI_BASE + 0 * HMX_LOSS1D2_PLANE_INTS + i] = (int)HMX_LOSS1D2_RESULT_SENTINELS[i & 3];
  ck(!hmx_loss1d2_results_ok(slots, HMX_LOSS1D2_RESULT_INTS), "neg_pristine_active_plane");
  /* Negative: out-of-band output (scale the hi values by 1.02). */
  fill_meta(HMX_LOSS1D2_STAMP);
  fill_from_sim("build/loss1a/scaled_out.json.hi_lo.bin");
  for (int k = 0; k < 12; ++k) {
    const int cells = hmx_loss1d2_cases[k].rows * hmx_loss1d2_cases[k].cols;
    int *h = slots + HMX_LOSS1D2_HI_BASE + k * HMX_LOSS1D2_PLANE_INTS;
    for (int i = 0; i < cells; ++i) {
      const double v = fp16_to_double((uint16_t)h[i]) * 1.02;
      h[i] = (int)double_to_fp16(v);
    }
  }
  run_report("build/loss1a/loss1d2_report_negoob.txt", label, sizeof(label), &cp, &cf, &sl, &ml, &nc);
  ck(cp == 1 && cf == 0 && strcmp(label, "LOSS1D_NS5_OUT_OF_SET") == 0, "neg_out_of_band");
  fprintf(stderr, "loss1d2_report_parse=%s checks=%d fails=%d\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
  return fails == 0 ? 0 : 1;
#endif
}
