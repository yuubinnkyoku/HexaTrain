#!/usr/bin/env python3
"""Disassembly audit for the ts-1 (mode 52) handler object."""
from pathlib import Path
import sys

d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/ts1_disasm")
t = (d / "run_mode52_ts.txt").read_text(encoding="utf-8", errors="replace")
pa = (d / "hmx_ns1_plain_add.txt").read_text(encoding="utf-8", errors="replace")
b3 = (d / "hmx_ns1_b3_add.txt").read_text(encoding="utf-8", errors="replace")
ra = (d / "hmx_ns1_read_actual.txt").read_text(encoding="utf-8", errors="replace")
rp = (d / "hmx_ns1_read_pair.txt").read_text(encoding="utf-8", errors="replace")
cv = (d / "hmx_rs_convert_and_read.txt").read_text(encoding="utf-8", errors="replace")
checks = fails = 0


def ck(c, tag):
    global checks, fails
    checks += 1
    if not c:
        fails += 1
        print("FAIL " + tag)


ck("run_mode52_ts" in t, "handler_symbol")
# The ns5 helpers were inlined, so 4 ns5 sites + 2 main sites per arm appear
# in the handler symbol. Helper modules themselves must not clear.
ck(t.count("mxclracc.hf") == 12, "twelve_static_clear_sites_after_inlining")
ck(t.count("syncht") == 2, "two_init_syncht")
ck(t.count("bias = mxmem2") == 2, "two_bias_loads")
ck(t.count("hmx_ns1_plain_add") == 11, "eleven_plain_call_sites")
ck(t.count("hmx_ns1_b3_add") == 11, "eleven_b3_call_sites")
ck(t.count("hmx_ns1_read_actual") == 6, "six_read_actual_calls")
ck(t.count("hmx_ns1_read_pair") == 6, "six_read_pair_calls")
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

print("ts1_disasm_audit_checks=%d fail=%d" % (checks, fails))
print("ts1_disasm_audit=" + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
