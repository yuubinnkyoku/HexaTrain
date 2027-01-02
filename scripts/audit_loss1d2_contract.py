#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline audit for the loss1d-1 (mode 55) registration.

Checks: counter enumeration (EXPECT_CASE vs the simulator DSP EXPECT),
capacity (RESULT_INTS / METADATA_LEN / VTCM), frozen predictions and FTZ
diagnostic values, input aggregate, per-case pins vs the private packer
fixture, and that the generated fixture header matches the fixture.  Never
touches a device, ADB, the gate or a build.
"""
import hashlib
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

CONTRACT = os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_loss1d2_contract.h")
HOSTH = os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_loss1d2_host.h")
FIXTURE = os.path.join(ROOT, "build", "private-data", "loss1d-fixture")
GEN = os.path.join(ROOT, "build", "loss1d2gen", "hmx_loss1d2_cases.h")
CASE_ORDER = [("step%d.%s" % (s, suf)) for s in (1, 2)
              for suf in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2")]
SHAPES = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]
FROZEN_AGG = "40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b"
SCALED_PRED = [
    7.8804970486241486e-06, 7.7086417630786667e-06, 1.5842013548067648e-05,
    1.3712187967370093e-05, 6.2809716271773282e-06, 7.2390146652336894e-06,
    6.2049883552543548e-06, 6.2751256217514545e-06, 1.2083312808915161e-05,
    1.0705580909886559e-05, 6.026846090646296e-06, 6.1112065968555361e-06,
]
FTZ_DIAG = [
    0.0029627522291112572, 0.003345794074667229, 0.0039211610565663543,
    0.0036699120430206639, 0.0017666205746719845, 0.0015157619975601259,
    0.0024665634380931015, 0.002878987384647611, 0.0034235442691749611,
    0.0032097300664779963, 0.0016754411134867213, 0.0013839491357949003,
]
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    c = open(CONTRACT, encoding="utf-8").read()
    h = open(HOSTH, encoding="utf-8").read()
    # 1. constants
    check("mode56", "#define HMX_LOSS1D2_MODE 56" in c)
    check("q6", "#define HMX_LOSS1D2_Q 6" in c)
    check("schema", "#define HMX_LOSS1D2_SCHEMA 0x0C2A501Bu" in c)
    check("stamp", "#define HMX_LOSS1D2_STAMP 0x0C2A6018u" in c)
    check("trials1", "#define HMX_LOSS1D2_TRIALS 1" in c)
    check("cases12", "#define HMX_LOSS1D2_CASES 12" in c)
    check("ns5", "#define HMX_LOSS1D2_NS_STEPS 5" in c)
    # 2. capacity checks
    check("capacity_result_ints", "HMX_LOSS1D2_RESULT_INTS (HMX_LOSS1D2_PLANES * HMX_LOSS1D2_PLANE_INTS)" in c and
          "HMX_LOSS1D2_PLANES 24" in c and "HMX_LOSS1D2_PLANE_INTS HMX_LOSS1D2_CELLS" in c and "HMX_LOSS1D2_CELLS 8192" in c)
    m = re.search(r"#define HMX_LOSS1D2_META_CASE_BASE (\d+)", c)
    m2 = re.search(r"#define HMX_LOSS1D2_META_CASE_STRIDE (\d+)", c)
    m3 = re.search(r"#define HMX_LOSS1D2_METADATA_LEN (\d+)", c)
    check("capacity_metadata", int(m.group(1)) + 12 * int(m2.group(1)) <= int(m3.group(1)))
    check("meta_case_base_56", int(m.group(1)) == 56)
    check("meta_nonoverlap_asserts", "_Static_assert(HMX_LOSS1D2_META_CASE_BASE >= 49" in c and "HMX_LOSS1D2_META_CASE_BASE + HMX_LOSS1D2_CASES * HMX_LOSS1D2_META_CASE_STRIDE <= HMX_LOSS1D2_METADATA_LEN" in c)
    check("meta_spare_guard", 'L1D2_FAIL("meta_spare")' in c)
    check("case_spare_guard", 'L1D2_FAIL("case_spare")' in c)
    check("meta_tail_guard", 'L1D2_FAIL("meta_tail")' in c)
    check("results_ok_active_pristine", "pristine_all" in c and "HMX_LOSS1D2_RESULT_SENTINELS[i & 3]" in c)
    check("shape_uses_case_shape", "HMX_LOSS1D2_CASE_SHAPE[case_idx]" in c)
    check("results_ok_half_nan_reject", "(v & 0x7C00) == 0x7C00" in c)
    check("results_ok_pristine_fnv_compare", "pristine_fnv" in c and "active_fnv == pristine_fnv" in c)
    check("case_iters_guard", "case_iters" in c and "case_spare_15" in c)
    hsrc = open(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_mode56_loss1d2.h"), encoding="utf-8").read()
    check("handler_include_meta", '#include "hmx_loss1d2_meta.h"' in hsrc)
    lsrc = open(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_loss1d2_loop.h"), encoding="utf-8").read()
    check("handler_write_case_meta", "hmx_loss1d2_write_case_meta(st->metadata, k, &st->obs[k])" in lsrc)
    check("handler_uses_shared_loop", "hmx_loss1d2_setup_terms(&st, m, n, g, g2, bm, ns);" in hsrc and "hmx_loss1d2_run_ns(base, l1d2_chain_shared, &st, m, n," in hsrc)
    check("handler_finalize_meta", "hmx_loss1d2_finalize_meta(metadata, obs, HMX_LOSS1D2_CASES, init_sync, rest, HMX_LOSS1D2_CASES)" in hsrc)
    check("handler_observed_iters", "++observed_iters;" in lsrc and "st->obs[k].iters = observed_iters;" in lsrc)
    check("handler_no_stale_completed", "metadata[HMX_LOSS1D2_META_COMPLETED_ITERS] = completed;" not in hsrc)
    check("handler_restore_all12", "for (i = 0; i < HMX_LOSS1D2_CASES; ++i) if (cc[i].restore_bad) any_restore_bad = 1;" in hsrc)
    check("handler_counts_scratch_stride", "int counts_scratch[HMX_TS3_META_STEP_STRIDE];" in lsrc and "hmx_ts3_put_counts(counts_scratch, c, before);" in lsrc)
    check("handler_counts_scratch_assert", "_Static_assert(sizeof(counts_scratch) / sizeof(counts_scratch[0]) == HMX_TS3_META_STEP_STRIDE" in lsrc)
    check("handler_no_counts13_oob", "int counts13[13]" not in hsrc and "int counts13[13]" not in lsrc)
    check("handler_g2_transpose_right_1", "g2[0].transpose_right = 1;" in lsrc)
    check("handler_ns1_left_cols_m", "ns[1].left_rows = m; ns[1].left_cols = m; ns[1].right_rows = m; ns[1].right_cols = n;" in lsrc)
    rc_src = open(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_rs_contract.h"), encoding="utf-8").read()
    ts3_src = open(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_ts3_contract.h"), encoding="utf-8").read()
    check("rs_cnt_t_portable", "typedef struct {" in rc_src and "hmx_rs_cnt_t;" in rc_src)
    check("put_counts_portable", "hmx_ts3_put_counts" in ts3_src and "HMX_TS3_META_STEP_STRIDE" in ts3_src)
    # 3. counter enumeration: EXPECT_CASE vs simulator DSP EXPECT
    try:
        import loss1d_ns5_simulator as S
        sq = S.dsp_expect(True)
        wd = S.dsp_expect(False)
        keys = ["mma", "cvt", "store", "sync", "mx", "recon_loops", "recon_vectors",
                "prologue_tiles", "prologue_vectors", "midkernel_tiles", "midkernel_vectors",
                "mma_plain", "mma_b3"]
        sq_row = [sq[k] for k in keys]
        wd_row = [wd[k] for k in keys]
        mm = re.search(r"HMX_LOSS1D2_EXPECT_CASE\[2\]\[13\] = \{\s*\{([^}]*)\},\s*\{([^}]*)\}\}", c)
        hdr_sq = [int(x) for x in mm.group(1).split(",")] if mm else []
        hdr_wd = [int(x) for x in mm.group(2).split(",")] if mm else []
        check("counter_enumeration_square", hdr_sq == sq_row)
        check("counter_enumeration_wide", hdr_wd == wd_row)
    except Exception as exc:  # pragma: no cover
        check("counter_enumeration_import", False)
        print("counter_enumeration_error", exc)
    # 4. frozen predictions and FTZ diagnostic in the host header
    pred_m = re.search(r"HMX_LOSS1D2_PRED\[12\] = \{([^}]*)\}", h)
    ftz_m = re.search(r"HMX_LOSS1D2_FTZ\[12\] = \{([^}]*)\}", h)
    if pred_m:
        pred = [float(x) for x in pred_m.group(1).replace("\n", " ").split(",") if x.strip()]
        check("frozen_scaled_pred_verbatim", pred == SCALED_PRED)
    else:
        check("frozen_scaled_pred_verbatim", False)
    if ftz_m:
        ftz = [float(x) for x in ftz_m.group(1).replace("\n", " ").split(",") if x.strip()]
        check("ftz_diagnostic_verbatim", ftz == FTZ_DIAG)
    else:
        check("ftz_diagnostic_verbatim", False)
    # 5. input aggregate
    check("input_aggregate_lo", "#define HMX_LOSS1D2_INPUT_AGGREGATE_LO 0x40c1a1dfu" in c)
    check("input_aggregate_hi", "#define HMX_LOSS1D2_INPUT_AGGREGATE_HI 0x331b7c8du" in c)
    check("input_aggregate_value", FROZEN_AGG[:8] == "40c1a1df" and FROZEN_AGG[8:16] == "331b7c8d")
    # 6. fixture pins vs private packer fixture
    if os.path.isfile(os.path.join(FIXTURE, "fixture.json")) and os.path.isfile(GEN):
        fx = json.load(open(os.path.join(FIXTURE, "fixture.json"), encoding="utf-8"))
        cases = {x["case"]: x for x in fx["cases"]}
        gen = open(GEN, encoding="utf-8").read()
        ok = True
        for name in CASE_ORDER:
            if cases[name]["hi_lo_sha256"] not in gen:
                ok = False
        check("fixture_pins_in_generated_header", ok)
        check("fixture_aggregate", fx["aggregate_sha256"] == FROZEN_AGG)
        check("generated_header_aggregate_comment", FROZEN_AGG in gen)
    else:
        print("SKIP fixture_pins (private fixture/generated header absent)")
    # 7. host verdict strings
    check("verdict_within", "LOSS1D_NS5_WITHIN_PREREG_BAND" in h)
    check("verdict_out_of_set", "LOSS1D_NS5_OUT_OF_SET" in h)
    check("verdict_contract_failed", "LOSS1D_NS5_CONTRACT_FAILED" in h)
    check("band_div3_mul3", "HMX_LOSS1D2_BAND_LOW_DIV 3.0" in h and "HMX_LOSS1D2_BAND_HIGH_MUL 3.0" in h)
    # 8. contract negatives (mutations are tested in the C selftest; here verify
    #    the check function covers the guard names)
    for guard in ["pristine_fnv", "address_gate", "guard_echo_vtcm", "restore_checksum",
                  "sync_count", "coverage_total", "input_aggregate", "case_counts",
                  "case_coverage", "case_completed", "selector", "build_id", "schema"]:
        check("guard_" + guard, ('"' + guard + '"') in c)
    print("loss1d2_contract_audit=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
