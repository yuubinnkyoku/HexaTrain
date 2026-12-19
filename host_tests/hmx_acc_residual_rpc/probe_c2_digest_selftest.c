// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// C2 revision 3 host digest self-test.
//
// D8 r2 learned that a reference-vs-model comparison cannot see a mismatch
// between the host's *serialisation order* and the reference order. This test
// runs the host's own SHA-256 path on the decoded exact-double arrays and on
// the same arrays written in raw store-crouton order:
//
//   - decoded P hashes to f0d5969d… (rev3 device expectation)
//   - decoded X hashes to 3fcddb24… (chain-invariant)
//   - raw-crouton-order P hashes to f16b548e… and is not allowed
//   - raw-crouton-order X hashes to 0e908149… and is not allowed
//   - the embedded arrays equal the independent Python reference dump.
//
// CPU only. argv[1] may override the reference dump path.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hmx_mode47_host.h"

static int g_checks;
static int g_fail;

static void check(int cond, const char *tag) {
  g_checks++;
  if (!cond) {
    g_fail++;
    printf("FAIL %s\n", tag);
  }
}

static int store_index(int s, int o) {
  return ((s >> 1) * 64) + (o * 2) + (s & 1);
}

int main(int argc, char **argv) {
  const char *path = argc > 1
                         ? argv[1]
                         : "build/hmx_c2_exact_reference_arrays.txt";
  static int file_p[HMX_B3_R2_CELLS];
  static int file_x[HMX_B3_R2_CELLS];
  static int slots[HMX_C2_RESULT_SLOTS];
  static int raw[HMX_B3_R2_CELLS];
  int seen_p = 0, seen_x = 0, cur = -1;
  int s, o, i;
  char line[256];
  char hex[65];
  const char *exact_p =
      "f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e";
  const char *exact_x =
      "3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309";
  const char *raw_p =
      "f16b548e569918b404ba7b00e51d6a9cea917a9725380a5ba0baaec0939fa386";
  const char *raw_x =
      "0e908149530e54db0fefe11de5e9bffc60dee98c70b0d66c76e7154b43d66065";
  FILE *f = fopen(path, "r");

  check(f != NULL, "open_reference_dump");
  if (!f) {
    printf("c2_digest_selftest_checks=%d fail=%d\n", g_checks, g_fail);
    printf("c2_digest_selftest=FAIL\n");
    return 1;
  }
  while (fgets(line, sizeof(line), f)) {
    if (strncmp(line, "section=", 8) == 0) {
      char *p = line + 8;
      char *e = p + strlen(p);
      while (e > p && (e[-1] == '\n' || e[-1] == '\r')) *--e = '\0';
      cur = strcmp(p, "P") == 0 ? 0 : (strcmp(p, "X") == 0 ? 1 : -1);
      continue;
    }
    if (line[0] == '#' || line[0] == '\n' || cur < 0) continue;
    if (cur == 0 && seen_p < HMX_B3_R2_CELLS) {
      unsigned v;
      if (sscanf(line, "%x", &v) == 1) file_p[seen_p++] = (int)v;
    } else if (cur == 1 && seen_x < HMX_B3_R2_CELLS) {
      unsigned v;
      if (sscanf(line, "%x", &v) == 1) file_x[seen_x++] = (int)v;
    }
  }
  fclose(f);
  check(seen_p == HMX_B3_R2_CELLS, "reference_p_1024_cells");
  check(seen_x == HMX_B3_R2_CELLS, "reference_x_1024_cells");
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    if (file_p[i] != (int)hmx_c2_expected_p[i]) check(0, "embedded_p_matches_dump");
    if (file_x[i] != (int)hmx_c2_expected_x[i]) check(0, "embedded_x_matches_dump");
    slots[i] = file_p[i];
    slots[HMX_B3_R2_CELLS + i] = file_x[i];
  }

  check(hmx_c2_results_ok(slots, HMX_C2_RESULT_SLOTS), "result_values_are_u16");
  hmx_c2_observed_sha(slots, hex);
  check(strcmp(hex, exact_p) == 0, "decoded_p_sha_equals_rev3_expected");
  hmx_c2_observed_sha(slots + HMX_B3_R2_CELLS, hex);
  check(strcmp(hex, exact_x) == 0, "decoded_x_sha_equals_expected");

  memset(raw, 0, sizeof(raw));
  for (s = 0; s < 32; ++s) {
    for (o = 0; o < 32; ++o) {
      raw[store_index(s, o)] = file_p[s * 32 + o];
    }
  }
  hmx_c2_observed_sha(raw, hex);
  check(strcmp(hex, raw_p) == 0, "raw_order_p_negative_control");
  check(strcmp(hex, exact_p) != 0, "raw_order_p_is_not_the_registered_digest");

  memset(raw, 0, sizeof(raw));
  for (s = 0; s < 32; ++s) {
    for (o = 0; o < 32; ++o) {
      raw[store_index(s, o)] = file_x[s * 32 + o];
    }
  }
  hmx_c2_observed_sha(raw, hex);
  check(strcmp(hex, raw_x) == 0, "raw_order_x_negative_control");
  check(strcmp(hex, exact_x) != 0, "raw_order_x_is_not_the_registered_digest");

  check(store_index(0, 0) == 0 && store_index(1, 0) == 1 &&
            store_index(0, 1) == 2 && store_index(2, 0) == 64,
        "store_index_matches_registered_crouton");

  printf("c2_digest_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail != 0) {
    printf("c2_digest_selftest=FAIL\n");
    return 1;
  }
  printf("c2_digest_selftest=PASS decoded-order exact refs; raw-order negative control\n");
  return 0;
}
