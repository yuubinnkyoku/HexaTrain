// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
//
// C2 (Mode 47) host-side evidence gate and classifier — revision 3.
//
// Included by probe_host.c after the D8 host block. It reads the captured
// c2_slots/c2_meta and prints the c2_* keys. The classifier is the literal
// order of docs/hmx-v81-cand-c-c2-device-prereg.md section 9 (rev3).
//
// The digest/order convention is unambiguous and is tested by
// probe_c2_digest_selftest.c:
//   results[0..1023]   = P, u16 values, DECODED cell order s*32+o
//   results[1024..2047]= X, u16 values, same order
//   sha256 = u16 little endian of exactly those 1,024 values, in order.
// There is no host-side reordering. (D8 r2's R-1 defect was a host hash over a
// different order from the reference; this self-test has a raw-order negative
// control.)

#ifndef HEXATRAIN_HMX_MODE47_HOST_H
#define HEXATRAIN_HMX_MODE47_HOST_H

#include "hmx_mode47.h"
#include "hmx_c2_expected_arrays.h"

/* --------------------------------------------------------------- SHA-256 */

typedef struct {
  uint32_t h[8];
  uint64_t len;
  unsigned char buf[64];
  size_t used;
} hmx_c2_sha256_t;

static uint32_t hmx_c2_rotr(uint32_t x, int n) {
  return (x >> n) | (x << (32 - n));
}

static void hmx_c2_sha256_block(hmx_c2_sha256_t *s, const unsigned char *p) {
  static const uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  uint32_t w[64];
  uint32_t a, b, c, d, e, f, g, h;
  int i;
  for (i = 0; i < 16; ++i) {
    w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
           ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
  }
  for (i = 16; i < 64; ++i) {
    const uint32_t s0 = hmx_c2_rotr(w[i - 15], 7) ^
                        hmx_c2_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = hmx_c2_rotr(w[i - 2], 17) ^
                        hmx_c2_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  a = s->h[0]; b = s->h[1]; c = s->h[2]; d = s->h[3];
  e = s->h[4]; f = s->h[5]; g = s->h[6]; h = s->h[7];
  for (i = 0; i < 64; ++i) {
    const uint32_t S1 = hmx_c2_rotr(e, 6) ^ hmx_c2_rotr(e, 11) ^
                        hmx_c2_rotr(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t t1 = h + S1 + ch + k[i] + w[i];
    const uint32_t S0 = hmx_c2_rotr(a, 2) ^ hmx_c2_rotr(a, 13) ^
                        hmx_c2_rotr(a, 22);
    const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = S0 + mj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
  s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void hmx_c2_sha256_init(hmx_c2_sha256_t *s) {
  s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
  s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
  s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
  s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
  s->len = 0;
  s->used = 0;
}

static void hmx_c2_sha256_update(hmx_c2_sha256_t *s, const unsigned char *p,
                                 size_t n) {
  s->len += (uint64_t)n;
  while (n > 0) {
    const size_t take = (s->used + n <= 64) ? n : (64 - s->used);
    memcpy(s->buf + s->used, p, take);
    s->used += take;
    p += take;
    n -= take;
    if (s->used == 64) {
      hmx_c2_sha256_block(s, s->buf);
      s->used = 0;
    }
  }
}

static void hmx_c2_sha256_final(hmx_c2_sha256_t *s, char *out_hex) {
  const uint64_t bits = s->len * 8u;
  unsigned char pad = 0x80;
  unsigned char zero = 0x00;
  unsigned char lenbuf[8];
  int i;
  hmx_c2_sha256_update(s, &pad, 1);
  while (s->used != 56) hmx_c2_sha256_update(s, &zero, 1);
  for (i = 0; i < 8; ++i) lenbuf[i] = (unsigned char)(bits >> (56 - 8 * i));
  hmx_c2_sha256_update(s, lenbuf, 8);
  for (i = 0; i < 8; ++i) sprintf(out_hex + i * 8, "%08x", (unsigned)s->h[i]);
  out_hex[64] = '\0';
}

/* SHA-256 over 1,024 slots, each a zero-extended u16 serialised LE. */
static void hmx_c2_observed_sha(const int *slots, char *out_hex) {
  hmx_c2_sha256_t s;
  unsigned char row[2];
  int i;
  hmx_c2_sha256_init(&s);
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    const unsigned v = (unsigned)slots[i] & 0xFFFFu;
    row[0] = (unsigned char)(v & 0xFFu);
    row[1] = (unsigned char)((v >> 8) & 0xFFu);
    hmx_c2_sha256_update(&s, row, 2);
  }
  hmx_c2_sha256_final(&s, out_hex);
}

/* ----------------------------------------------------------- classifier */

typedef struct hmx_c2_observation {
  int deadic_cells;
  int c1_cells;
  int c2_nonzero_cells;
  int c2_zero_cells;
  int ambiguous_subnormal;
  int zero_loss_other;
  int payload_match_cells;
  int unknown_cells;
  int x_mismatch_cells;
} hmx_c2_observation_t;

static int hmx_c2_is_subnormal_fp16(uint16_t bits) {
  return ((bits >> 10) & 31u) == 0u && (bits & 1023u) != 0u;
}

/* Revision 4: decoded cell 260 is explicitly registered as model-uncertain.
 * For the registered exact expectation 0x27D5 the additional observed value
 * 0x27D6 is in the allowed set. No other cell gets an alternative value. */
static int hmx_c2_expected_p_accepts(int i, uint16_t pv) {
  if (i == HMX_C2_CELL260_INDEX &&
      hmx_c2_expected_p[i] == HMX_C2_CELL260_ALLOWED_0 &&
      pv == HMX_C2_CELL260_ALLOWED_1) {
    return 1;
  }
  return pv == hmx_c2_expected_p[i];
}

/* Literal port of the section-9 cell classification order. */
static void hmx_c2_observe_host(const int *slots, hmx_c2_observation_t *o) {
  int i;
  memset(o, 0, sizeof(*o));
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    if ((unsigned)slots[HMX_B3_R2_CELLS + i] !=
        (unsigned)hmx_c2_expected_x[i]) {
      o->x_mismatch_cells++;
    }
  }
  for (i = 0; i < HMX_B3_R2_CELLS; ++i) {
    const uint16_t pv = (uint16_t)((unsigned)slots[i] & 0xFFFFu);
    if (pv == HMX_C2_SENTINEL_P) {
      o->deadic_cells++;
    } else if (pv == HMX_C2_SENTINEL_X) {
      o->c1_cells++;
    } else if (hmx_c2_expected_p_accepts(i, pv)) {
      o->payload_match_cells++;
    } else if (pv == 0u && hmx_c2_expected_p[i] != 0u) {
      if (hmx_c2_expected_x[i] == 0u) {
        if (hmx_c2_is_subnormal_fp16(hmx_c2_expected_p[i]))
          o->ambiguous_subnormal++;
        else
          o->c2_zero_cells++;
      } else {
        o->zero_loss_other++;
      }
    } else if (hmx_c2_expected_p[i] != hmx_c2_expected_x[i] &&
               pv == hmx_c2_expected_x[i]) {
      o->c2_nonzero_cells++;
    } else {
      o->unknown_cells++;
    }
  }
}

/* Same enum values and order as hmx_b3_r2.h's hmx_c2_class_t. */
enum hmx_c2_host_class_enum {
  HMX_C2_HOST_CLASS_CONTRACT_FAILED = 0,
  HMX_C2_HOST_CLASS_COPY_NOT_EXECUTED = 1,
  HMX_C2_HOST_CLASS_STORE2_PATH_BROKEN = 2,
  HMX_C2_HOST_CLASS_MIXED_SIGNATURE = 3,
  HMX_C2_HOST_CLASS_C1_SIGNATURE = 4,
  HMX_C2_HOST_CLASS_C2_SIGNATURE = 5,
  HMX_C2_HOST_CLASS_SUBNORMAL_OR_ZERO_LOSS = 6,
  HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE = 7,
  HMX_C2_HOST_CLASS_SUPPORTED = 8
};

static int hmx_c2_c1_branch(const hmx_c2_observation_t *o) {
  if (o->ambiguous_subnormal > 0 || o->zero_loss_other > 0 ||
      o->c2_zero_cells > 0 || o->unknown_cells > 0) {
    return HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE;
  }
  return HMX_C2_HOST_CLASS_C1_SIGNATURE;
}

static int hmx_c2_classify_host(const hmx_c2_observation_t *o,
                                int contract_ok) {
  if (!contract_ok) return HMX_C2_HOST_CLASS_CONTRACT_FAILED;
  if (o->deadic_cells > 0) return HMX_C2_HOST_CLASS_COPY_NOT_EXECUTED;
  if (o->x_mismatch_cells > 0) return HMX_C2_HOST_CLASS_STORE2_PATH_BROKEN;
  if (o->c1_cells > 0 && o->c2_nonzero_cells > 0)
    return HMX_C2_HOST_CLASS_MIXED_SIGNATURE;
  if (o->c1_cells > 0) return hmx_c2_c1_branch(o);
  if (o->c2_nonzero_cells > 0) return HMX_C2_HOST_CLASS_C2_SIGNATURE;
  if (o->ambiguous_subnormal > 0) {
    if (o->c2_zero_cells == 0 && o->zero_loss_other == 0 &&
        o->unknown_cells == 0) {
      return HMX_C2_HOST_CLASS_SUBNORMAL_OR_ZERO_LOSS;
    }
    return HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE;
  }
  if (o->c2_zero_cells > 0 || o->zero_loss_other > 0 ||
      o->unknown_cells > 0) {
    return HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE;
  }
  if (o->payload_match_cells == HMX_B3_R2_CELLS)
    return HMX_C2_HOST_CLASS_SUPPORTED;
  return HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE;
}

static const char *hmx_c2_host_class_name(int cls) {
  switch (cls) {
    case HMX_C2_HOST_CLASS_CONTRACT_FAILED:
      return "C2_PREREG_CONTRACT_FAILED";
    case HMX_C2_HOST_CLASS_COPY_NOT_EXECUTED:
      return "C2_COPY_NOT_EXECUTED";
    case HMX_C2_HOST_CLASS_STORE2_PATH_BROKEN:
      return "C2_STORE2_PATH_BROKEN";
    case HMX_C2_HOST_CLASS_MIXED_SIGNATURE:
      return "C2_CAUSE_INCONCLUSIVE";
    case HMX_C2_HOST_CLASS_C1_SIGNATURE:
      return "C1_STORE_VISIBILITY_SUSPECT";
    case HMX_C2_HOST_CLASS_C2_SIGNATURE:
      return "C2_ORDERING_VIOLATED";
    case HMX_C2_HOST_CLASS_SUBNORMAL_OR_ZERO_LOSS:
      return "C2_SUBNORMAL_OR_ZERO_LOSS";
    case HMX_C2_HOST_CLASS_CAUSE_INCONCLUSIVE:
      return "C2_CAUSE_INCONCLUSIVE";
    case HMX_C2_HOST_CLASS_SUPPORTED:
      return "C2_MINIMAL_SEQUENCE_SUPPORTED";
    default:
      return "C2_UNCLASSIFIED";
  }
}

/* --------------------------------------------------------------- report */

static const char *hmx_c2_host_state(int rpc_status, int captured,
                                     const int *meta, int close_status) {
  if (!captured) return "C2_HOST_EVIDENCE_FAILED";
  if (rpc_status != 0) return "C2_HOST_RPC_FAILED";
  if (close_status != 0) return "C2_HOST_CLOSE_FAILED";
  if (meta[HMX_C2_META_CLEANUP] != 0) return "C2_CONTRACT_FAILED_CLEANUP";
  if (meta[HMX_C2_META_FAILURE] != HMX_C2_FAIL_NONE)
    return "C2_PREREG_CONTRACT_FAILED";
  return "C2_CONTRACT_OK";
}

/* Print the full evidence block; return 1 when the contract is valid (any
 * section-9 terminal class except CONTRACT_FAILED is a scientific outcome). */
static int hmx_c2_report(int rpc_status, const int *slots, const int *meta,
                         int captured, int requested_q, int expected_build_id,
                         int close_status) {
  const hmx_c2_contract_t c =
      hmx_c2_contract_check(meta, HMX_C2_METADATA_LEN, requested_q,
                            expected_build_id);
  const int results_ok = hmx_c2_results_ok(slots, HMX_C2_RESULT_SLOTS);
  const int contract_ok = c.all_ok && results_ok && rpc_status == 0 &&
                          captured && close_status == 0;
  const char *first_bad =
      contract_ok ? "ok"
                  : (!c.all_ok ? c.first_bad
                               : (!results_ok
                                      ? "results_range"
                                      : (rpc_status != 0
                                             ? "rpc_status"
                                             : (!captured ? "capture"
                                                          : "close_status"))));
  hmx_c2_observation_t obs;
  int cls;
  char sha_p[65], sha_x[65];
  unsigned int ca, cb, rs, bias, st, fp;
  int i;

  memset(&obs, 0, sizeof(obs));
  hmx_c2_observed_sha(slots, sha_p);
  hmx_c2_observed_sha(slots + HMX_B3_R2_CELLS, sha_x);
  if (contract_ok) {
    hmx_c2_observe_host(slots, &obs);
    cls = hmx_c2_classify_host(&obs, 1);
  } else {
    cls = HMX_C2_HOST_CLASS_CONTRACT_FAILED;
  }

  ca = (unsigned)meta[HMX_C2_META_COUNTS_A];
  cb = (unsigned)meta[HMX_C2_META_COUNTS_B];
  rs = (unsigned)meta[HMX_C2_META_RS_PAIR];
  bias = (unsigned)meta[HMX_C2_META_BIAS_PAIR];
  st = (unsigned)meta[HMX_C2_META_STORE_ADDR_PAIR];
  fp = (unsigned)meta[HMX_C2_META_FIRST_BAD];

  printf("c2_rpc_status=%d\n", rpc_status);
  printf("c2_capture=%d\n", captured);
  printf("c2_host_class=%s\n",
         hmx_c2_host_state(rpc_status, captured, meta, close_status));
  printf("c2_contract=%s first_bad=%s\n",
         contract_ok ? "PASS" : "FAIL", first_bad);
  printf("c2_selector mode=%u q_echo=%d\n",
         (unsigned)((unsigned)meta[HMX_C2_META_SELECTOR] & 0xFFu),
         c.q_echo);
  printf("c2_counts mxclracc=%u mma=%u convert=%u store=%u "
         "copy_loops=%u copy_vectors=%u bias_sets=%u readbacks=%u bias_loads=%d\n",
         ca & 0xFFu, (ca >> 8) & 0xFFu, (ca >> 16) & 0xFFu, (ca >> 24) & 0xFFu,
         cb & 0xFFu, (cb >> 8) & 0xFFu, (cb >> 16) & 0xFFu,
         (cb >> 24) & 0xFFu, meta[HMX_C2_META_BIAS_LOADS]);
  printf("c2_rs=0x%04x,0x%04x\n", rs & 0xFFFFu, (rs >> 16) & 0xFFFFu);
  printf("c2_bias_sets=%u,%u\n", bias & 0xFFu, (bias >> 8) & 0xFFu);
  printf("c2_store_addresses=%u,%u\n", st & 0xFFFFu, (st >> 16) & 0xFFFFu);
  printf("c2_guards vtcm=0x%x l2=0x%x untouched=%d\n",
         (unsigned)meta[HMX_C2_META_VTCM_GUARD],
         (unsigned)meta[HMX_C2_META_L2_GUARD],
         meta[HMX_C2_META_UNTOUCHED]);
  printf("c2_guard_echo vtcm=0x%08x l2=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_C2_META_GUARD_ECHO_VTCM],
         (unsigned)meta[HMX_C2_META_GUARD_ECHO_L2],
         HMX_C2_GUARD_ECHO_EXPECTED);
  printf("c2_guard_echo_match vtcm=%d l2=%d\n",
         hmx_c2_u32(meta[HMX_C2_META_GUARD_ECHO_VTCM]) ==
             HMX_C2_GUARD_ECHO_EXPECTED,
         hmx_c2_u32(meta[HMX_C2_META_GUARD_ECHO_L2]) ==
             HMX_C2_GUARD_ECHO_EXPECTED);
  printf("c2_weight_tail pre=0x%08x post=0x%08x fnv_act=0x%08x fnv_wgt=0x%08x\n",
         (unsigned)meta[HMX_C2_META_WTAIL_PRE],
         (unsigned)meta[HMX_C2_META_WTAIL_POST],
         (unsigned)meta[HMX_C2_META_FNV_ACT],
         (unsigned)meta[HMX_C2_META_FNV_WGT]);
  printf("c2_first_bad region=%u word=0x%04x\n",
         (fp >> 16) & 0xFFu, fp & 0xFFFFu);
  printf("c2_failure=%d name=%s\n", meta[HMX_C2_META_FAILURE],
         hmx_c2_failure_name(meta[HMX_C2_META_FAILURE]));
  printf("c2_schema=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_C2_META_SCHEMA], HMX_C2_SCHEMA);
  printf("c2_address_gate=0x%08x expected=0x%08x\n",
         (unsigned)meta[HMX_C2_META_ADDRESS_GATE],
         HMX_C2_ADDRESS_GATE_PASS);
  printf("c2_cleanup=%d\n", meta[HMX_C2_META_CLEANUP]);
  printf("c2_build_id dsp=0x%08x dsp2=0x%08x host_expected=0x%08x\n",
         (unsigned)meta[HMX_C2_META_BUILD_ID],
         (unsigned)meta[HMX_C2_META_BUILD_ID2],
         (unsigned)expected_build_id);
  printf("c2_results_ok=%d\n", results_ok);
  printf("c2_observed_sha256_p=%s\n", sha_p);
  printf("c2_observed_sha256_x=%s\n", sha_x);
  printf("c2_expected_sha256_p=%s\n",
         "f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e");
  printf("c2_expected_sha256_x=%s\n",
         "3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309");
  printf("c2_digest_match p=%d x=%d\n",
         strcmp(sha_p,
                "f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e") == 0,
         strcmp(sha_x,
                "3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309") == 0);
  printf("c2_cell260 observed=0x%04x allowed=0x%04x,0x%04x in_set=%d "
         "digest_value=0x%04x\n",
         (unsigned)slots[HMX_C2_CELL260_INDEX],
         HMX_C2_CELL260_ALLOWED_0, HMX_C2_CELL260_ALLOWED_1,
         hmx_c2_expected_p_accepts(HMX_C2_CELL260_INDEX,
                                   (uint16_t)slots[HMX_C2_CELL260_INDEX]),
         (unsigned)hmx_c2_expected_p[HMX_C2_CELL260_INDEX]);
  printf("c2_observation deadic=%d c1=%d c2_nonzero=%d c2_zero=%d "
         "ambiguous=%d zero_loss=%d match=%d unknown=%d x_mismatch=%d\n",
         obs.deadic_cells, obs.c1_cells, obs.c2_nonzero_cells,
         obs.c2_zero_cells, obs.ambiguous_subnormal, obs.zero_loss_other,
         obs.payload_match_cells, obs.unknown_cells, obs.x_mismatch_cells);
  printf("c2_label=%s\n", hmx_c2_host_class_name(cls));
  printf("c2_scope=one_build_one_instant_one_run no_proven_no_full_tile "
         "no_performance\n");

  if (!contract_ok) {
    if (!c.meta_len_ok) printf("c2_contract_fail=meta_len\n");
    if (!c.generic_ok) printf("c2_contract_fail=generic\n");
    if (!c.schema_ok) printf("c2_contract_fail=schema\n");
    if (!c.build_id_ok) printf("c2_contract_fail=build_id\n");
    if (!c.selector_ok) printf("c2_contract_fail=selector\n");
    if (!c.counts_ok) printf("c2_contract_fail=counts\n");
    if (!c.rs_ok) printf("c2_contract_fail=rs\n");
    if (!c.bias_ok) printf("c2_contract_fail=bias\n");
    if (!c.store_addr_ok) printf("c2_contract_fail=store_address\n");
    if (!c.vtcm_guard_ok) printf("c2_contract_fail=vtcm_guard\n");
    if (!c.l2_guard_ok) printf("c2_contract_fail=l2_guard\n");
    if (!c.untouched_ok) printf("c2_contract_fail=untouched\n");
    if (!c.wtail_ok) printf("c2_contract_fail=weight_tail\n");
    if (!c.fnv_ok) printf("c2_contract_fail=operand_fnv\n");
    if (!c.failure_ok) printf("c2_contract_fail=failure_code\n");
    if (!c.first_bad_ok) printf("c2_contract_fail=first_bad\n");
    if (!c.bias_loads_ok) printf("c2_contract_fail=bias_loads\n");
    if (!c.address_gate_ok) printf("c2_contract_fail=address_gate\n");
    if (!c.cleanup_ok) printf("c2_contract_fail=cleanup\n");
    if (!c.reserved_ok) printf("c2_contract_fail=reserved\n");
    if (!results_ok) printf("c2_contract_fail=results_range\n");
    if (rpc_status != 0) printf("c2_contract_fail=rpc_status\n");
    if (close_status != 0) printf("c2_contract_fail=close_status\n");
    if (!captured) printf("c2_contract_fail=capture\n");
  }

  printf("c2_slots=");
  for (i = 0; i < HMX_C2_RESULT_SLOTS; ++i) {
    printf("%s%d", i ? "," : "", slots[i]);
  }
  printf("\n");
  printf("c2_meta=");
  for (i = 0; i < HMX_C2_METADATA_LEN; ++i) {
    printf("%s%d", i ? "," : "", meta[i]);
  }
  printf("\n");

  return contract_ok ? 1 : 0;
}

#endif /* HEXATRAIN_HMX_MODE47_HOST_H */
