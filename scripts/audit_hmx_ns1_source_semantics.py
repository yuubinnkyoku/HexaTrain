#!/usr/bin/env python3
"""Semantic source audit for ns-1 B3 diagonal constants (Phase B F1)."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode51_ns.h").read_text()
checks = fails = 0


def ck(c, tag):
    global checks, fails
    checks += 1
    if not c:
        fails += 1
        print("FAIL " + tag)


flat = re.sub(r"\s+", " ", src)
calls = [re.sub(r"\s+", " ", m.group(1)).strip()
         for m in re.finditer(r"hmx_ns1_b3_add\((act, wgt,.*?)\);",
                              src, re.S)]
ck(len(calls) == 6, "six_b3_call_sites")

diag = [c for c in calls if any(x in c for x in
        ("hmx_ns1_db", "hmx_ns1_dc", "hmx_ns1_da"))]
ck(len(diag) == 3, "three_diagonal_constant_calls")
ck(all("hmx_ns1_zero" in c for c in diag),
   "diagonal_constant_wlo_is_zero")
ck(all("hmx_ns1_ident" not in c for c in calls),
   "no_b3_call_uses_ident")
ck(all("hmx_ns1_zero" not in c for c in calls if c not in diag),
   "zero_only_used_for_diagonal_constants")

# The weight low part must be the counterpart high part for real products:
# X^T X, G G, X B. (G and G^2 are symmetric; the code uses the same pair.)
expect = [
    "act, wgt, hmx_ns1_xht, hmx_ns1_xlt, hmx_ns1_xht, hmx_ns1_xlt, &c",
    "act, wgt, hmx_ns1_gh, hmx_ns1_gl, hmx_ns1_gh, hmx_ns1_gl, &c",
    "act, wgt, hmx_ns1_gh, hmx_ns1_gl, hmx_ns1_db, hmx_ns1_zero, &c",
    "act, wgt, hmx_ns1_g2h, hmx_ns1_g2l, hmx_ns1_dc, hmx_ns1_zero, &c",
    "act, wgt, hmx_ns1_xh, hmx_ns1_xl, hmx_ns1_da, hmx_ns1_zero, &c",
    "act, wgt, hmx_ns1_xh, hmx_ns1_xl, hmx_ns1_bh, hmx_ns1_bl, &c",
]
ck(sorted(calls) == sorted(expect), "exact_six_call_operands")

# The -h*I correction inside read_pair is a plain (single-term) product and
# still correctly uses ident. This must not have been swept into zero.
ck("hmx_ns1_plain_add(act, wgt, hmx_ns1_neg, hmx_ns1_ident, c);" in flat,
   "read_pair_subtract_still_uses_ident")
ck("static uint16_t hmx_ns1_zero[1024];" in src and
   "hmx_ns1_zero[i] = 0;" in src, "zero_array_initialized")

print("ns1_source_semantics_audit_checks=%d fail=%d" % (checks, fails))
print("ns1_source_semantics_audit=" + ("FAIL" if fails else "PASS"))
print("ns1_diagonal_b3_wlo=zero (F1 fixed)")
sys.exit(1 if fails else 0)
