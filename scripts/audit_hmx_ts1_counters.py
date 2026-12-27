#!/usr/bin/env python3
"""Source-level counter enumeration for ts-1 (24-step P + B3 pair arms)."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode52_ts.h").read_text()
ct = (ROOT / "host_tests/hmx_acc_residual_rpc/hmx_ts1_contract.h").read_text()
checks = fails = 0


def ck(c, tag):
    global checks, fails
    checks += 1
    if not c:
        fails += 1
        print("FAIL " + tag)


def num(name):
    m = re.search(rf"(?:#define\s+{name}\s+|{name}\s*=\s*)(\d+)", ct)
    if not m:
        raise KeyError(name)
    return int(m.group(1))


def array(name):
    m = re.search(rf"{name}\[13\]\s*=\s*\{{(.*?)\}};", ct, re.S)
    return [int(x) for x in re.findall(r"-?\d+", m.group(1))]


def region(a, b):
    i = src.index(a)
    j = src.index(b, i) if b else len(src)
    return src[i:j]


STEPS = num("HMX_TS1_STEPS")
NS = 5
ck(STEPS == 24, "steps24")
ck(src.count("for (k = 1; k <= HMX_TS1_STEPS; ++k)") == 2,
   "two_24step_loops")
ck(src.count("for (it = 0; it < 5; ++it)") == 2, "two_ns5_loops")

p_ns = region("static void hmx_ts1_ns5_p", "/* One NS5 run on the B3")
b_ns = region("static void hmx_ts1_ns5_b", "static int run_mode52_ts")
p_main = region("/* Arm P: plain f16 loop. */", "/* Arm B: B3 hi/lo pair loop. */")
b_main = region("/* Arm B: B3 hi/lo pair loop. */", "for (i = 0; i < HMX_TS1_RESULT_INTS; ++i)")

ck(p_ns.count("hmx_ns1_clear_acc(c);") == 4, "ns5p_clear4")
ck(p_ns.count("hmx_ns1_plain_add(") == 6, "ns5p_plain6")
ck(p_ns.count("hmx_ns1_read_actual(") == 4, "ns5p_read4")
ck(b_ns.count("hmx_ns1_clear_acc(c);") == 4, "ns5b_clear4")
ck(b_ns.count("hmx_ns1_b3_add(") == 6, "ns5b_b3_6")
ck(b_ns.count("hmx_ns1_read_pair(") == 4, "ns5b_readpair4")

ck(p_main.count("hmx_ns1_clear_acc(&cp);") == 2, "plain_main_clear2")
ck(p_main.count("hmx_ns1_plain_add(") == 5, "plain_main_plain5")
ck(p_main.count("hmx_ns1_read_actual(") == 2, "plain_main_read2")
ck(b_main.count("hmx_ns1_clear_acc(&cb);") == 2, "b_main_clear2")
ck(b_main.count("hmx_ns1_b3_add(") == 5, "b_main_b3_5")
ck(b_main.count("hmx_ns1_read_pair(") == 2, "b_main_readpair2")

# Costs of one ns-1-style read_actual and read_pair call.
# read_actual: 1 cvt-store pair, 1 recon loop/16 vectors, 2 sync.
# read_pair: 2 convert-reads, 1 plain subtract, 2 sync each.
READ_ACTUAL = {"mma":0, "cvt":2, "store":2, "sync":2, "mx":0,
               "recon_loops":1, "recon_vectors":16, "prologue_tiles":0,
               "prologue_vectors":0, "midkernel_tiles":0,
               "midkernel_vectors":0, "mma_plain":0, "mma_b3":0}
READ_PAIR = {"mma":1, "cvt":4, "store":4, "sync":6, "mx":0,
             "recon_loops":2, "recon_vectors":32, "prologue_tiles":0,
             "prologue_vectors":0, "midkernel_tiles":0,
             "midkernel_vectors":0, "mma_plain":1, "mma_b3":0}
PLAIN = {"mma":1, "cvt":0, "store":0, "sync":2, "mx":0,
         "recon_loops":0, "recon_vectors":0, "prologue_tiles":0,
         "prologue_vectors":0, "midkernel_tiles":0, "midkernel_vectors":0,
         "mma_plain":1, "mma_b3":0}
B3 = {"mma":3, "cvt":0, "store":0, "sync":6, "mx":0,
      "recon_loops":0, "recon_vectors":0, "prologue_tiles":5,
      "prologue_vectors":80, "midkernel_tiles":3, "midkernel_vectors":48,
      "mma_plain":0, "mma_b3":3}
CLEAR = dict(mx=1)


def add(out, c, mult=1):
    for k, v in c.items():
        out[k] = out.get(k, 0) + v * mult


# per step (NS5 is 5 iterations)
P = {}
for _ in range(NS):
    add(P, CLEAR, 4); add(P, PLAIN, 6); add(P, READ_ACTUAL, 4)
add(P, CLEAR, 2); add(P, PLAIN, 3); add(P, READ_ACTUAL, 1)
add(P, PLAIN, 2); add(P, READ_ACTUAL, 1)

B = {}
for _ in range(NS):
    add(B, CLEAR, 4); add(B, B3, 6); add(B, READ_PAIR, 4)
add(B, CLEAR, 2); add(B, B3, 3); add(B, READ_PAIR, 1)
add(B, B3, 2); add(B, READ_PAIR, 1)

ORDER = ["mma", "cvt", "store", "sync", "mx", "recon_loops", "recon_vectors",
         "prologue_tiles", "prologue_vectors", "midkernel_tiles",
         "midkernel_vectors", "mma_plain", "mma_b3"]
ck([P.get(k, 0) for k in ORDER] == array("HMX_TS1_EXPECT_STEP_P"),
   "step_p_expected")
ck([B.get(k, 0) for k in ORDER] == array("HMX_TS1_EXPECT_STEP_B"),
   "step_b_expected")
ck([P.get(k, 0) * STEPS for k in ORDER] == array("HMX_TS1_EXPECT_CUM_P"),
   "cum_p_expected")
ck([B.get(k, 0) * STEPS for k in ORDER] == array("HMX_TS1_EXPECT_CUM_B"),
   "cum_b_expected")

for k in ORDER:
    name = {"prologue_tiles": "PRO_TILES", "prologue_vectors": "PRO_VECTORS",
            "midkernel_tiles": "MID_TILES", "midkernel_vectors": "MID_VECTORS"}.get(k, k.upper())
    ck(num("HMX_TS1_EXPECT_" + name) == (P[k] + B[k]) * STEPS,
       "contract_" + name)
ck(num("HMX_TS1_EXPECT_TOTAL_SYNC") == (P["sync"] + B["sync"]) * STEPS + 2,
   "total_sync")
ck(num("HMX_TS1_EXPECT_INIT_SYNC") == 2, "init_sync2")
ck(num("HMX_TS1_RESULT_INTS") == 24 * 3 * 1024, "result_ints")
ck(num("HMX_TS1_METADATA_LEN") == 1024, "metadata_len")
ck(num("HMX_TS1_META_STEP_P_BASE") + 24 * num("HMX_TS1_META_STEP_STRIDE") <=
   num("HMX_TS1_META_STEP_B_BASE"), "step_p_block_fits")
ck(num("HMX_TS1_META_STEP_B_BASE") + 24 * num("HMX_TS1_META_STEP_STRIDE") <=
   num("HMX_TS1_METADATA_LEN"), "step_b_block_fits")

print("ts1_counter_per_step_p:", {k: P.get(k, 0) for k in ORDER})
print("ts1_counter_per_step_b:", {k: B.get(k, 0) for k in ORDER})
print("ts1_counter_total mma=%d cvt=%d store=%d sync=%d mx=%d recon=%d/%d "
      "pro=%d/%d mid=%d/%d plain=%d b3=%d total_sync=%d" %
      ((P["mma"]+B["mma"])*24, (P["cvt"]+B["cvt"])*24,
       (P["store"]+B["store"])*24, (P["sync"]+B["sync"])*24,
       (P["mx"]+B["mx"])*24, (P["recon_loops"]+B["recon_loops"])*24,
       (P["recon_vectors"]+B["recon_vectors"])*24,
       (P["prologue_tiles"]+B["prologue_tiles"])*24,
       (P["prologue_vectors"]+B["prologue_vectors"])*24,
       (P["midkernel_tiles"]+B["midkernel_tiles"])*24,
       (P["midkernel_vectors"]+B["midkernel_vectors"])*24,
       (P["mma_plain"]+B["mma_plain"])*24,
       (P["mma_b3"]+B["mma_b3"])*24,
       (P["sync"]+B["sync"])*24+2))
print("ts1_counter_audit_checks=%d fail=%d" % (checks, fails))
print("ts1_counter_audit=" + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
