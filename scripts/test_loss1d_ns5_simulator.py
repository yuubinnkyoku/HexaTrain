#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the loss-1d B3/R2 NS5 replay simulator.

Uses the ignored private loss-1d fixture when available.  Never touches a
device, ADB, the gate or a build.
"""
import hashlib
import json
import os
import struct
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
    # 3. raw fixture aggregate recompute (hi+lo bytes of the 12 cases)
    fixture = json.load(open(os.path.join(FIXTURE, "fixture.json"), encoding="utf-8"))
    agg = hashlib.sha256()
    for name in S.CASE_ORDER:
        case = [c for c in fixture["cases"] if c["case"] == name][0]
        raw = open(os.path.join(FIXTURE, case["file"]), "rb").read()
        agg.update(raw)
    check("raw_fixture_aggregate", agg.hexdigest() == S.FROZEN_AGGREGATE)
    # 4. reference norms frozen (Astra) and FP64 recomputation matches
    out = S.run(FIXTURE)
    check("case_count", len(out["results"]) == 12)
    check("case_order", [r["case"] for r in out["results"]] == S.CASE_ORDER)
    check("astra_norms_frozen", all(abs(r["astra_ref_norm"] - S.ASTRA_REF_NORMS[i]) < 1e-12
                                    for i, r in enumerate(out["results"])))
    check("fp64_ref_matches_astra", all(abs(r["fp64_ref_norm"] - r["astra_ref_norm"]) < 1e-12
                                        for r in out["results"]))
    # 5. tight agreement with Astra's independent normal relL2
    # Astra values are printed to 10 significant digits; require agreement
    # to the printed digits (relative 1e-9) and within 1e-14 absolute.
    check("normal_rel_l2_tight", all(abs(r["rel_l2_vs_fp64"] - r["astra_normal_rel_l2"])
                                     <= 1e-9 * r["astra_normal_rel_l2"] + 1e-14 for r in out["results"]))
    # 6. cancellation: the B3 result is much closer to the FP64 ref than the
    # plain (lost-low) and old-coefficient variants (same nominal ref)
    lost = S.run(FIXTURE, lost_low=True)
    ts3 = S.run(FIXTURE, coeff=S.TS3_COEFF)
    ftz = S.run(FIXTURE, flush_low=True)
    check("cancellation_normal_vs_lost_low",
          all(r["rel_l2_vs_fp64"] * 100 < l["rel_l2_vs_fp64"]
              for r, l in zip(out["results"], lost["results"])))
    check("cancellation_normal_vs_ts3",
          all(r["rel_l2_vs_fp64"] * 100 < t["rel_l2_vs_fp64"]
              for r, t in zip(out["results"], ts3["results"])))
    check("cancellation_normal_vs_ftz",
          all(r["rel_l2_vs_fp64"] * 100 < f["rel_l2_vs_fp64"]
              for r, f in zip(out["results"], ftz["results"])))
    # 7. counters: modeled vs actual, physical K slices incl zero diagonal tiles
    c0 = out["results"][0]["counters"]
    check("counters_actual_positive", c0["actual_slices"] > 0 and c0["actual_b3_mma"] > 0
          and c0["actual_sc_mma"] > 0 and c0["actual_read_pairs"] > 0)
    check("counters_modeled_chains", c0["modeled_chains"] == 4 * S.NS_STEPS)
    check("counters_modeled_terms", c0["modeled_terms"] == 4 * S.NS_STEPS)  # poly(2)+next(2) per iteration
    check("counters_read_pairs_per_tile", c0["actual_read_pairs"] == c0["actual_output_tiles"])
    check("counters_no_overflow_nonfinite",
          all(r["counters"]["overflow"] == 0 and r["counters"]["nonfinite"] == 0
              for r in out["results"]))
    # 8. determinism
    out2 = S.run(FIXTURE)
    check("deterministic_aggregate", out2["aggregate_sha256"] == out["aggregate_sha256"])
    # 9. negatives: ts-3 coefficient FP64 range (Astra), aggregate differences
    fp64_ts3 = []
    for name in S.CASE_ORDER:
        case = [c for c in fixture["cases"] if c["case"] == name][0]
        hi, lo, rows, cols = S.load_case(FIXTURE, case)
        x64 = [float(h) + float(l) for h, l in zip(hi, lo)]
        mat = [x64[r * cols:(r + 1) * cols] for r in range(rows)]
        ref = S.fp64_ns5(mat, S.COEFF)
        alt = S.fp64_ns5(mat, S.TS3_COEFF)
        fp64_ts3.append(S.rel_l2([v for row in alt for v in row], [v for row in ref for v in row]))
    check("ts3_coeff_fp64_rel_l2_range",
          abs(min(fp64_ts3) - S.TS3_NEG_RANGE[0]) < 1e-12 and abs(max(fp64_ts3) - S.TS3_NEG_RANGE[1]) < 1e-12)
    check("ts3_coeff_aggregate_differs", ts3["aggregate_sha256"] != out["aggregate_sha256"])
    check("lost_low_aggregate_differs", lost["aggregate_sha256"] != out["aggregate_sha256"])
    check("ftz_aggregate_differs", ftz["aggregate_sha256"] != out["aggregate_sha256"])
    check("ftz_branch_reported", ftz["flush_low"] is True)
    # 10. all variants compare the same nominal FP64 ref (original input)
    for variant in (lost, ts3, ftz):
        check("same_nominal_ref_" + variant["coeff"].__str__()[:8],
              all(abs(a["fp64_ref_norm"] - b["fp64_ref_norm"]) < 1e-12
                  for a, b in zip(variant["results"], out["results"])))
    print("loss1d_ns5_simulator_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
