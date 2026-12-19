// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// D8 host digest self-test — the gate the 2026-12-19 re-analysis R-1 was missing.
//
// The c117515 registration compared the host's d8_observed_sha (over the
// returned slots, which the handler wrote in raw crouton order) with the four
// registered reference digests (sha256 of the decoded cell order s*32+o).
// The reference/model comparison could not see it. This program exercises the
// host's own serialisation/comparison path against the exact-double reference
// arrays of the next registration (docs/hmx-v81-d8-body-prereg-r2.md §4.3):
//
//   - each exact reference array, hashed by d8_observed_sha, equals d8_ref_sha
//     and d8_match_reference returns its index;
//   - the same `safe` array written in raw crouton order (what the c117515
//     handler returned for this exact array) hashes to 9c3f35bb… and matches
//     none of the four (the negative control; that is the digest the one
//     device condition-A run printed);
//   - the old c117515 safe digest c9abf30e… is no longer in the allowed set;
//   - the decoded<->crouton mapping is the registered store(s,o) formula.
//
// CPU only. Reads build/hmx_d8_exact_reference_arrays.txt (written by
// hmx_d8_exact_refs_test.py). argv[1] may name another path.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hmx_d8_contract.h"
#include "hmx_mode46.h"
#include "hmx_mode46_host.h"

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

static int name_index(const char *name) {
  int i;
  for (i = 0; i < 4; ++i) {
    if (strcmp(name, d8_ref_name[i]) == 0) return i;
  }
  return -1;
}

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1]
                              : "build/hmx_d8_exact_reference_arrays.txt";
  static int arr[4][HMX_D8_RESULT_SLOTS];
  static int raw[HMX_D8_RESULT_SLOTS];
  int seen[4] = {0, 0, 0, 0};
  int cur = -1;
  int i, s, o;
  char line[256];
  char hex[65];
  FILE *f = fopen(path, "r");

  check(f != NULL, "open_reference_dump");
  if (!f) {
    printf("d8_digest_selftest_checks=%d fail=%d\n", g_checks, g_fail);
    printf("d8_digest_selftest=FAIL\n");
    return 1;
  }
  while (fgets(line, sizeof(line), f)) {
    if (strncmp(line, "section=", 8) == 0) {
      char *p = line + 8;
      char *e = p + strlen(p);
      while (e > p && (e[-1] == '\n' || e[-1] == '\r')) *--e = '\0';
      cur = name_index(p);
      continue;
    }
    if (line[0] == '#' || cur < 0) continue;
    if (seen[cur] < HMX_D8_RESULT_SLOTS) {
      unsigned v;
      if (sscanf(line, "%x", &v) == 1) arr[cur][seen[cur]++] = (int)v;
    }
  }
  fclose(f);
  for (i = 0; i < 4; ++i) check(seen[i] == HMX_D8_RESULT_SLOTS, "dump_1024_cells");

  /* 1. the four exact-double references pass the host's own path */
  for (i = 0; i < 4; ++i) {
    d8_observed_sha(arr[i], hex);
    check(strcmp(hex, d8_ref_sha[i]) == 0, "observed_sha_equals_ref");
    check(d8_match_reference(hex) == i, "match_reference_index");
    for (s = 0; s < 32; ++s) {
      for (o = 0; o < 32; ++o) {
        if (arr[i][s * 32 + o] < 0 || arr[i][s * 32 + o] > 0xFFFF) {
          check(0, "reference_cell_range");
        }
      }
    }
  }

  /* 2. negative control: the raw crouton order (what c117515 returned for a
   *    perfect safe) must hash to 13e5e336… and match none of the four. */
  for (s = 0; s < 32; ++s) {
    for (o = 0; o < 32; ++o) {
      raw[store_index(s, o)] = arr[0][s * 32 + o];
    }
  }
  d8_observed_sha(raw, hex);
  check(strcmp(hex, "9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a") == 0,
        "negative_control_raw_order_digest");
  check(d8_match_reference(hex) == -1, "negative_control_not_allowed");

  /* 3. the c117515 safe digest is no longer accepted */
  check(d8_match_reference(
            "c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d") == -1,
        "old_c117515_safe_not_allowed");

  /* 4. decoded<->crouton mapping is the registered store(s,o) formula and is
   *    a bijection (the decode the handler now performs is its inverse). */
  {
    static int hit[HMX_D8_RESULT_SLOTS];
    int ok = 1;
    memset(hit, 0, sizeof(hit));
    for (s = 0; s < 32; ++s) {
      for (o = 0; o < 32; ++o) {
        int k = store_index(s, o);
        if (k < 0 || k >= HMX_D8_RESULT_SLOTS) ok = 0;
        else if (hit[k]) ok = 0;
        else hit[k] = 1;
      }
    }
    check(ok, "store_index_bijection");
    for (i = 0; i < HMX_D8_RESULT_SLOTS; ++i) {
      if (!hit[i]) check(0, "store_index_surjective");
    }
  }

  printf("d8_digest_selftest_checks=%d fail=%d\n", g_checks, g_fail);
  if (g_fail != 0) {
    printf("d8_digest_selftest=FAIL\n");
    return 1;
  }
  printf("d8_digest_selftest=PASS (exact-double references; raw-order negative control)\n");
  return 0;
}
