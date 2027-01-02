#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the loss-1d B3/R2 NS5 replay simulator.

Uses the ignored private loss-1d fixture when available.  Never touches a
device, ADB, the gate or a build.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d_ns5_simulator as S  # noqa: E402

FIXTURE = os.path.join(ROOT, "build", "private-data", "loss1d-fixture")
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    if not os.path.isfile(os.path.join(FIXTURE, "fixture.json")):
        print("SKIP loss-1d fixture not present")
        return 0
    # 1. coefficient splits: RN16 high + residual low
    a_hi, a_lo = S.split_coeff(3.4445)
    b_hi, b_lo = S.split_coeff(-4.775)
    c_hi, c_lo = S.split_coeff(2.0315)
    check("split_a", a_hi == S.rn16(3.4445) and a_lo == S.rn16(3.4445 - a_hi))
    check("split_b", b_hi == S.rn16(-4.775) and b_lo == S.rn16(-4.775 - b_hi))
    check("split_c", c_hi == S.rn16(2.0315) and c_lo == S.rn16(2.0315 - c_hi))
    check("split_residual_nonzero", a_lo != 0.0 and b_lo != 0.0 and c_lo != 0.0)
    check("split_reconstruct", abs((a_hi + a_lo) - 3.4445) < 1e-6 and
          abs((b_hi + b_lo) + 4.775) < 1e-6 and abs((c_hi + c_lo) - 2.0315) < 1e-6)
    # 2. FTZ branch: subnormal low flushed to zero; normal keeps it
    check("ftz_flushes_subnormal", S.ftz(2.0 ** -20) == 0.0 and S.ftz(2.0 ** -15) == 0.0)
    check("ftz_keeps_normal", S.ftz(2.0 ** -13) == 2.0 ** -13)
    # 3. reference norms frozen (Astra) and FP64 recomputation matches
    out = S.run(FIXTURE)
    check("case_count", len(out["results"]) == 12)
    check("case_order", [r["case"] for r in out["results"]] == S.CASE_ORDER)
    ok_astra = all(abs(r["astra_ref_norm"] - S.ASTRA_REF_NORMS[i]) < 1e-12
                   for i, r in enumerate(out["results"]))
    check("astra_norms_frozen", ok_astra)
    check("fp64_ref_matches_astra", all(abs(r["fp64_ref_norm"] - r["astra_ref_norm"]) < 1e-12
                                        for r in out["results"]))
    # 4. simulator outputs are close to FP64 reference (B3 f16 precision)
    check("simulator_rel_l2_small", all(r["rel_l2_vs_fp64"] < 2e-2 for r in out["results"]))
    check("simulator_norm_near_ref", all(abs(r["norm"] - r["astra_ref_norm"]) / r["astra_ref_norm"] < 2e-2
                                         for r in out["results"]))
    # 5. counters and range/overflow
    c0 = out["results"][0]["counters"]
    check("counters_tiles_positive", c0["tiles"] > 0 and c0["mma"] > 0 and c0["recon_loops"] > 0)
    check("counters_no_overflow_nonfinite", all(r["counters"]["overflow"] == 0 and r["counters"]["nonfinite"] == 0
                                                for r in out["results"]))
    # 6. determinism
    out2 = S.run(FIXTURE)
    check("deterministic_aggregate", out2["aggregate_sha256"] == out["aggregate_sha256"])
    # 7. negative: old ts-3 coefficients -> relL2 range (Astra)
    # FP64-only ts-3 coefficient negative control (Astra range)
    fixture = json.load(open(os.path.join(FIXTURE, "fixture.json"), encoding="utf-8"))
    fp64_ts3 = []
    for case in fixture["cases"]:
        hi, lo, rows, cols = S.load_case(FIXTURE, case)
        x64 = [float(h) + float(l) for h, l in zip(hi, lo)]
        mat = [x64[r * cols:(r + 1) * cols] for r in range(rows)]
        ref = S.fp64_ns5(mat, S.COEFF)
        ref_flat = [v for row in ref for v in row]
        alt = S.fp64_ns5(mat, S.TS3_COEFF)
        alt_flat = [v for row in alt for v in row]
        fp64_ts3.append(S.rel_l2(alt_flat, ref_flat))
    check("ts3_coeff_fp64_rel_l2_range",
          abs(min(fp64_ts3) - S.TS3_NEG_RANGE[0]) < 1e-12 and abs(max(fp64_ts3) - S.TS3_NEG_RANGE[1]) < 1e-12)
    ts3 = S.run(FIXTURE, coeff=S.TS3_COEFF)
    check("ts3_coeff_aggregate_differs", ts3["aggregate_sha256"] != out["aggregate_sha256"])
    # 8. negative: lost low (plain f16 operands) differs from the B3 result
    lost = S.run(FIXTURE, lost_low=True)
    check("lost_low_aggregate_differs", lost["aggregate_sha256"] != out["aggregate_sha256"])
    check("lost_low_rel_l2_worse_or_different",
          any(r["rel_l2_vs_fp64"] != o["rel_l2_vs_fp64"] for r, o in zip(lost["results"], out["results"])))
    # 9. FTZ branch differs from normal (or is reported separately)
    ftz = S.run(FIXTURE, flush_low=True)
    check("ftz_branch_reported", ftz["flush_low"] is True)
    print("loss1d_ns5_simulator_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
