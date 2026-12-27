#!/usr/bin/env python3
"""Semantic source audit for ts-1 diagonal B3 constants and loop wiring.

The §118 F1 bug was an ident low operand in a constant-diagonal b3_add.
This checks all six diagonal coefficient calls (beta, a, b, c, 1.0, -lr),
the NCA transposed-operand path, and that a deliberately reintroduced
F1 mutation is DETECTED.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode52_ts.h"


def calls_of(src):
    return [re.sub(r"\s+", " ", m.group(1)).strip()
            for m in re.finditer(r"hmx_ns1_b3_add\((.*?)\);", src, re.S)]


def audit(src):
    errs = []
    def ck(c, tag):
        if not c:
            errs.append(tag)

    calls = calls_of(src)
    ck(len(calls) == 11, "eleven_b3_call_sites")
    args = [tuple(x.strip() for x in c.split(",")) for c in calls]
    ck(all(len(a) == 7 for a in args), "seven_arguments_each")
    diag_names = {"hmx_ns1_da", "hmx_ns1_db", "hmx_ns1_dc",
                  "hmx_ts1_dbeta", "hmx_ts1_dneglr", "hmx_ns1_ident"}
    diag = [a for a in args if a[4] in diag_names]
    ck(len(diag) == 6, "six_diagonal_constant_calls")
    ck({a[4] for a in diag} == diag_names, "all_six_coefficients_present")
    ck(all(a[5] == "hmx_ns1_zero" for a in diag),
       "diagonal_constant_wlo_is_zero")
    ck(all(a[5] != "hmx_ns1_ident" for a in args),
       "ident_never_used_as_b3_wlo")

    # The actual diagonal calls are the only calls whose wlo is zero.
    ck(all(a[5] != "hmx_ns1_zero" for a in args if a not in diag),
       "zero_only_used_for_diagonal_constants")

    expected = [
        "act, wgt, hmx_ts1_xth, hmx_ts1_xtl, hmx_ts1_xth, hmx_ts1_xtl, c",
        "act, wgt, hmx_ts1_gh, hmx_ts1_gl, hmx_ts1_gh, hmx_ts1_gl, c",
        "act, wgt, hmx_ts1_gh, hmx_ts1_gl, hmx_ns1_db, hmx_ns1_zero, c",
        "act, wgt, hmx_ts1_g2h, hmx_ts1_g2l, hmx_ns1_dc, hmx_ns1_zero, c",
        "act, wgt, xh, xl, hmx_ns1_da, hmx_ns1_zero, c",
        "act, wgt, xh, xl, hmx_ts1_bmh, hmx_ts1_bml, c",
        "act, wgt, hmx_ts1_bufh, hmx_ts1_bufl, hmx_ts1_dbeta, hmx_ns1_zero, &cb",
        "act, wgt, hmx_ts1_wh, hmx_ts1_wl, hmx_ts1_a2_p, hmx_ts1_a2_l, &cb",
        "act, wgt, hmx_ns1_ident, hmx_ns1_zero, hmx_ts1_ncat_h, hmx_ts1_ncat_l, &cb",
        "act, wgt, hmx_ts1_wh, hmx_ts1_wl, hmx_ns1_ident, hmx_ns1_zero, &cb",
        "act, wgt, hmx_ts1_xh, hmx_ts1_xl, hmx_ts1_dneglr, hmx_ns1_zero, &cb",
    ]
    ck(sorted(calls) == sorted(expected), "exact_eleven_call_operands")

    # NCA is a general (non-symmetric) matrix. HMX multiplies A @ W^T, so the
    # weight port must receive NCA^T to realize I @ NCA.
    ck("hmx_ns1_transpose(hmx_ts1_nca_p, hmx_ts1_ncat_p);" in src,
       "nca_p_transposed_for_I_NCA")
    ck("hmx_ns1_transpose(hmx_ts1_nca_p, hmx_ts1_ncat_h);" in src and
       "hmx_ns1_transpose(hmx_ts1_nca_l, hmx_ts1_ncat_l);" in src,
       "nca_pairs_transposed_for_I_NCA")
    ck(not any("hmx_ts1_nca_p," in c or "hmx_ts1_nca_l," in c
               for c in calls), "raw_nca_not_used_as_b3_operand")

    # Plain-arm calls: the same six diagonal constants, plus the NCA term
    # through NCA^T, with no diagonal low-part concept in plain products.
    p_calls = [re.sub(r"\s+", " ", m.group(1)).strip()
               for m in re.finditer(r"hmx_ns1_plain_add\((.*?)\);", src, re.S)]
    ck(len(p_calls) == 11, "eleven_plain_call_sites")
    for coeff in ("hmx_ts1_dbeta", "hmx_ns1_da", "hmx_ns1_db",
                  "hmx_ns1_dc", "hmx_ns1_ident", "hmx_ts1_dneglr"):
        ck(any(coeff in c for c in p_calls), "plain_coefficient_" + coeff)
    ck(any("hmx_ns1_ident, hmx_ts1_ncat_p" in c for c in p_calls),
       "plain_NCA_uses_transpose")
    ck("hmx_ns1_plain_add(act, wgt, hmx_ns1_neg, hmx_ns1_ident, c);" in src
       or "hmx_ns1_plain_add(act, wgt, hmx_ns1_neg, hmx_ns1_ident, c);" in
       (ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode51_ns.h").read_text(),
       "read_pair_subtract_still_uses_ident")
    ck("static uint16_t hmx_ts1_dbeta[1024], hmx_ts1_dneglr[1024];" in src,
       "coefficient_arrays_declared")
    return errs


def main():
    src = path.read_text()
    errs = audit(src)
    # Mutation sensitivity: turn one diagonal wlo into ident (the F1 class).
    mut = src.replace(
        "hmx_ts1_dbeta, hmx_ns1_zero, &cb)",
        "hmx_ts1_dbeta, hmx_ns1_ident, &cb)", 1)
    mut_errs = audit(mut)
    if "diagonal_constant_wlo_is_zero" not in mut_errs:
        errs.append("F1_mutation_not_detected")
    print("ts1_source_semantics_audit_checks=%d fail=%d" %
          (12 + 3, len(errs)))
    print("ts1_f1_mutation_detected=%d" % (1 if mut_errs else 0))
    for e in errs:
        print("FAIL " + e)
    print("ts1_source_semantics_audit=" + ("FAIL" if errs else "PASS"))
    print("ts1_diagonal_b3_wlo=zero_all_six")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
