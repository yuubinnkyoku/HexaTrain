#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the loss-1d B3/R2 NS5 replay simulator (normal + scaled
converter model).  Uses the ignored private loss-1d fixture when available.
Never touches a device, ADB, the gate or a build.
"""
import hashlib
import json
import math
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
    # 1. coefficient splits: RN16 high + residual low (unchanged)
    a_hi, a_lo = S.split_coeff(3.4445)
    b_hi, b_lo = S.split_coeff(-4.775)
    c_hi, c_lo = S.split_coeff(2.0315)
    check("split_a", a_hi == S.rn16(3.4445) and a_lo == S.rn16(3.4445 - a_hi))
    check("split_b", b_hi == S.rn16(-4.775) and b_lo == S.rn16(-4.775 - b_hi))
    check("split_c", c_hi == S.rn16(2.0315) and c_lo == S.rn16(2.0315 - c_hi))
    check("split_residual_nonzero", a_lo != 0.0 and b_lo != 0.0 and c_lo != 0.0)
    # 2. FTZ branch
    check("ftz_flushes_subnormal", S.ftz(2.0 ** -20) == 0.0 and S.ftz(2.0 ** -15) == 0.0)
    check("ftz_keeps_normal", S.ftz(2.0 ** -13) == 2.0 ** -13)
    # 3. scaled converter R(t) = RN16(RN16(64*t)/64)
    check("r_scaled_tiny", S.r_scaled(3e-8) == 0.0 and S.rn16(3e-8) != 0.0)
    check("r_scaled_normal", S.r_scaled(0.3333333333) == S.rn16(0.3333333333))
    check("r_scaled_scale", S.r_scaled(1.0) == 1.0 and S.r_scaled(-2.0) == -2.0)
    # 4. raw fixture aggregate recompute
    fixture = json.load(open(os.path.join(FIXTURE, "fixture.json"), encoding="utf-8"))
    agg = hashlib.sha256()
    for name in S.CASE_ORDER:
        case = [c for c in fixture["cases"] if c["case"] == name][0]
        raw = open(os.path.join(FIXTURE, case["file"]), "rb").read()
        agg.update(raw)
    check("raw_fixture_aggregate", agg.hexdigest() == S.FROZEN_AGGREGATE)
    # 5. normal branch
    out = S.run(FIXTURE)
    check("case_count", len(out["results"]) == 12)
    check("case_order", [r["case"] for r in out["results"]] == S.CASE_ORDER)
    check("astra_norms_frozen", all(abs(r["astra_ref_norm"] - S.ASTRA_REF_NORMS[i]) < 1e-12
                                    for i, r in enumerate(out["results"])))
    check("fp64_ref_matches_astra", all(abs(r["fp64_ref_norm"] - r["astra_ref_norm"]) < 1e-12
                                        for r in out["results"]))
    check("normal_rel_l2_tight", all(abs(r["rel_l2_vs_fp64"] - r["astra_normal_rel_l2"])
                                     <= 1e-9 * r["astra_normal_rel_l2"] + 1e-14 for r in out["results"]))
    # 6. scaled converter branch: matches Astra scaled predictions (%.17g)
    sc = S.run(FIXTURE, scaled=True)
    check("scaled_rel_l2_tight", all(abs(r["rel_l2_vs_fp64"] - r["astra_scaled_rel_l2"])
                                     <= 1e-9 * r["astra_scaled_rel_l2"] + 1e-14 for r in sc["results"]))
    check("scaled_differs_from_normal", sc["aggregate_sha256"] != out["aggregate_sha256"])
    # 7. counters: semantic terms 6/iter = 30 (G, G2, poly x2, next x2); DSP
    # EXPECT per case (square 240/80/80/160, wide 440/100/100/200)
    for r in out["results"]:
        sq = (r["rows"] == 64 and r["cols"] == 64)
        c = r["counters"]
        exp = S.dsp_expect(sq)
        check("modeled_terms_" + r["case"], c["modeled_terms"] == 6 * S.NS_STEPS)
        check("modeled_chains_" + r["case"], c["modeled_chains"] == 4 * S.NS_STEPS)
        check("dsp_expect_" + r["case"], all(c.get(k) == v for k, v in exp.items()))
    sq0 = out["results"][0]["counters"]
    check("square_k_slices_240", sq0["actual_slices"] == 240)
    check("square_pairs_80", sq0["actual_read_pairs"] == 80)
    check("square_plain_sub_80", sq0["plain_sub_mma"] == 80)
    check("square_convert_and_read_160", sq0["convert_and_read"] == 160)
    wd = [r for r in out["results"] if r["rows"] == 64 and r["cols"] == 128][0]["counters"]
    check("wide_k_slices_440", wd["actual_slices"] == 440)
    check("wide_pairs_100", wd["actual_read_pairs"] == 100)
    check("wide_plain_sub_100", wd["plain_sub_mma"] == 100)
    check("wide_convert_and_read_200", wd["convert_and_read"] == 200)
    # 8. scaled overflow: no f16 overflow / nonfinite in scaled branch either
    check("scaled_no_overflow_nonfinite",
          all(r["counters"]["overflow"] == 0 and r["counters"]["nonfinite"] == 0 for r in sc["results"]))
    # 9. negatives (same nominal FP64 ref on original input)
    lost = S.run(FIXTURE, lost_low=True)
    ts3 = S.run(FIXTURE, coeff=S.TS3_COEFF)
    ftz = S.run(FIXTURE, flush_low=True)
    ftz_sc = S.run(FIXTURE, flush_low=True, scaled=True)
    lost_sc = S.run(FIXTURE, lost_low=True, scaled=True)
    ts3_sc = S.run(FIXTURE, coeff=S.TS3_COEFF, scaled=True)
    check("cancellation_normal_vs_lost_low",
          all(r["rel_l2_vs_fp64"] * 100 < l["rel_l2_vs_fp64"]
              for r, l in zip(out["results"], lost["results"])))
    check("cancellation_normal_vs_ts3",
          all(r["rel_l2_vs_fp64"] * 100 < t["rel_l2_vs_fp64"]
              for r, t in zip(out["results"], ts3["results"])))
    check("cancellation_normal_vs_ftz",
          all(r["rel_l2_vs_fp64"] * 100 < f["rel_l2_vs_fp64"]
              for r, f in zip(out["results"], ftz["results"])))
    check("cancellation_scaled_vs_ftz",
          all(r["rel_l2_vs_fp64"] * 100 < f["rel_l2_vs_fp64"]
              for r, f in zip(sc["results"], ftz_sc["results"])))
    check("cancellation_scaled_vs_lost_low",
          all(r["rel_l2_vs_fp64"] * 100 < l["rel_l2_vs_fp64"]
              for r, l in zip(sc["results"], lost_sc["results"])))
    check("cancellation_scaled_vs_ts3",
          all(r["rel_l2_vs_fp64"] * 100 < t["rel_l2_vs_fp64"]
              for r, t in zip(sc["results"], ts3_sc["results"])))
    check("ftz_aggregate_differs", ftz["aggregate_sha256"] != out["aggregate_sha256"])
    check("ftz_scaled_aggregate_differs", ftz_sc["aggregate_sha256"] != sc["aggregate_sha256"])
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
    # 10. same nominal ref across all variants
    for variant in (lost, ts3, ftz, sc, ftz_sc, lost_sc, ts3_sc):
        check("same_nominal_ref_" + str(variant["coeff"])[:8] + str(variant["scaled"]) + str(variant["lost_low"]) + str(variant["flush_low"]),
              all(abs(a["fp64_ref_norm"] - b["fp64_ref_norm"]) < 1e-12
                  for a, b in zip(variant["results"], out["results"])))
    print("loss1d_ns5_simulator_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
