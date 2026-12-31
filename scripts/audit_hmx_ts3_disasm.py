#!/usr/bin/env python3
"""Disassembly audit for the ts-3 (mode 54) handler object."""
from pathlib import Path
import sys

import hashlib
import re
import subprocess

root = Path(__file__).resolve().parents[1]
rev = sys.argv[1] if len(sys.argv) > 1 else "rev4"
if rev == "rev1":
    image = root / "build/d8skel/ts3-body-r1.so"
    runner_path = root / "scripts/run_ts3_body.sh"
elif rev == "rev2":
    image = root / "build/d8skel/ts3-rev2-body-r1.so"
    runner_path = root / "scripts/run_ts3_rev2_body.sh"
elif rev == "rev3":
    image = root / "build/d8skel/ts3-rev3-body-r1.so"
    runner_path = root / "scripts/run_ts3_rev3_body.sh"
else:
    image = root / "build/d8skel/ts3-rev4-body-r1.so"
    runner_path = root / "scripts/run_ts3_rev4_body.sh"
runner = runner_path.read_text(encoding="utf8")
digest = hashlib.sha256(image.read_bytes()).hexdigest()
if f'EXPECT_SHA="{digest}"' not in runner:
    sys.exit("FAIL unregistered skel")
print("ts3_disasm_sha256=" + digest)
asm = subprocess.check_output(["hexagon-llvm-objdump", "-d", str(image)], text=True)


def symbol(name):
    matches = re.findall(rf"^[0-9a-f]+ <{name}>:.*?(?=^\s*$|\Z)", asm, re.M | re.S)
    if len(matches) != 1:
        sys.exit(f"FAIL missing or duplicate symbol {name}")
    return matches[0]


t, arm, chain, pa, b3, ra, rp, cv = map(symbol, (
    "run_mode54_ts3", "ts3_arm", "ts3_chain", "hmx_ns1_plain_add",
    "hmx_ns1_b3_add", "hmx_ns1_read_actual", "hmx_ns1_read_pair",
    "hmx_rs_convert_and_read"))
checks = fails = 0


def ck(c, tag):
    global checks, fails
    checks += 1
    if not c:
        fails += 1
        print("FAIL " + tag)


ck(t.count("<ts3_arm>") == 2, "two_arm_sites_inside_shape_loop")
ck(t.count("syncht") == 2, "two_init_syncht")
ck(t.count("bias = mxmem2") == 2, "two_bias_loads")
ck(arm.count("<ts3_chain>") == 6, "momentum_four_ns_sites_update")
ck(chain.count("mxclracc.hf") == 1, "single_tile_clear_site")
ck(chain.count("<hmx_ns1_plain_add>") == 3 and chain.count("<hmx_ns1_b3_add>") == 3,
   "three_dense_paths_per_arm")
ck(chain.count("<hmx_ns1_read_actual>") == 1 and chain.count("<hmx_ns1_read_pair>") == 1,
   "one_read_site_per_arm")
ck(pa.count("activation.hf = mxmem") == 1 and pa.count("syncht") == 2,
   "plain_helper_one_product_two_sync")
ck(b3.count("activation.hf = mxmem") == 3 and b3.count("syncht") == 6,
   "b3_helper_three_products_six_sync")
ck("mxclracc.hf" not in pa and "mxclracc.hf" not in b3,
   "helpers_do_not_clear_acc")
ck(ra.count("hmx_rs_convert_and_read") == 1 and
   rp.count("hmx_rs_convert_and_read") == 2 and
   rp.count("hmx_ns1_plain_add") == 1,
   "pair_read_two_converts_plus_plain_subtract")
ck(cv.count("cvt.hf = acc") == 2 and cv.count("syncht") == 2 and
   "0x1001" in cv, "shared_convert_two_cvt_and_retained_cvt2")

print("ts3_disasm_audit_checks=%d fail=%d" % (checks, fails))
print("ts3_disasm_audit=" + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)