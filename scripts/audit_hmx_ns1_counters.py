#!/usr/bin/env python3
"""Source-level counter enumeration for ns-1 (NS5 plain + B3-pair)."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode51_ns.h").read_text()
ct = (ROOT / "host_tests/hmx_acc_residual_rpc/hmx_ns1_contract.h").read_text()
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


I = 16  # overwritten below to HMX_NS1_ITERS
I = num("HMX_NS1_ITERS")
K = 5  # unused placeholder

# Per P iteration: 4 clears, 6 one-term products, 4 read_actual calls.
# Per B iteration: 4 clears, 6 three-term products, 4 read_pair calls,
# each read_pair adds 1 plain subtraction product + 2 convert/read calls.
P = {"mx": 4 * I, "mma": 6 * I, "cvt": 8 * I, "store": 8 * I,
     "reconloops": 4 * I, "reconvec": 64 * I, "sync": 20 * I}
B = {"mx": 4 * I, "mma": 18 * I + 4 * I, "mma_b3": 18 * I,
     "mma_plain": 4 * I, "cvt": 16 * I, "store": 16 * I,
     "reconloops": 8 * I, "reconvec": 128 * I, "sync": 60 * I,
     "pro": 30 * I, "provec": 480 * I, "mid": 18 * I,
     "midvec": 288 * I}

ck(src.count("for (k = 1; k <= HMX_NS1_ITERS; ++k)") == 1, "one_ns5_loop")
ck(src.count("hmx_ns1_clear_acc(&c);") == 8, "eight_clear_sites")
ck(src.count("hmx_ns1_plain_add(") == 8, "six_plain_calls_plus_helper")
ck(src.count("hmx_ns1_read_actual(") == 5, "four_read_actual_plus_helper")
ck(src.count("hmx_ns1_read_pair(") == 5, "four_read_pair_plus_helper")
ck(src.count("hmx_ns1_b3_add(") == 7, "six_b3_plus_helper")
ck(src.count("hmx_rs_convert_and_read(") == 3,
   "three_convert_helper_callsites")
ck("mxclracc.hf" in src and src.count("mxclracc.hf") == 1,
   "mxclracc_only_in_clear_helper")
ck("static void hmx_ns1_b3_add" in src and
   src.count("++c->mma_b3") == 3, "b3_three_products")
ck("double_to_fp16(fp16_to_double(raw) / 64.0)" in src and
   src.count("double_to_fp16(fp16_to_double(raw) / 64.0)") == 3,
   "exact_rescale_on_both_read_paths")

for name, val in {
    "MMA": P["mma"] + B["mma"], "CVT": P["cvt"] + B["cvt"],
    "STORE": P["store"] + B["store"], "SYNC": P["sync"] + B["sync"],
    "MX": P["mx"] + B["mx"],
    "RECON_LOOPS": P["reconloops"] + B["reconloops"],
    "RECON_VECTORS": P["reconvec"] + B["reconvec"],
    "PRO_TILES": B["pro"], "PRO_VECTORS": B["provec"],
    "MID_TILES": B["mid"], "MID_VECTORS": B["midvec"],
    "MMA_PLAIN": P["mma"] + B["mma_plain"], "MMA_B3": B["mma_b3"],
}.items():
    ck(num("HMX_NS1_EXPECT_" + name) == val, "contract_" + name)

ck(num("HMX_NS1_EXPECT_TOTAL_SYNC") == P["sync"] + B["sync"] + 2,
   "total_sync_402")
ck(num("HMX_NS1_EXPECT_INIT_SYNC") == 2, "init_sync2")
ck(num("HMX_NS1_EXPECT_BIAS_LOADS") == 2, "bias_loads2")
ck(num("HMX_NS1_ITERS") == 5, "iters5")

print("ns1_counter_per_arm plain:", P)
print("ns1_counter_per_arm b3:", B)
print("ns1_counter_total mma=%d cvt=%d store=%d sync=%d mx=%d recon=%d/%d "
      "pro=%d/%d mid=%d/%d mma_plain=%d mma_b3=%d total_sync=%d" %
      (P["mma"] + B["mma"], P["cvt"] + B["cvt"], P["store"] + B["store"],
       P["sync"] + B["sync"], P["mx"] + B["mx"],
       P["reconloops"] + B["reconloops"], P["reconvec"] + B["reconvec"],
       B["pro"], B["provec"], B["mid"], B["midvec"],
       P["mma"] + B["mma_plain"], B["mma_b3"],
       P["sync"] + B["sync"] + 2))
print("ns1_counter_audit_checks=%d fail=%d" % (checks, fails))
print("ns1_counter_audit=" + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
