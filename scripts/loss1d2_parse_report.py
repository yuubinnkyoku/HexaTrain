#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hardened pure exact parser for the loss1d-2 body report (used by the runner
AND the offline tests).  Pinned by SHA-256 in the runner before the gate.

Enforces, strictly:
  * exactly one `loss1d2_contract=PASS|FAIL`, one `loss1d2_label=<L>`, one
    `loss1d2_verdict=<V>` with L == V; PASS requires L in
    {LOSS1D_NS5_WITHIN_PREREG_BAND, LOSS1D_NS5_OUT_OF_SET}; FAIL requires
    L == LOSS1D_NS5_CONTRACT_FAILED and no numeric lines.
  * exactly one `loss1d2_slots=` line with 196608 ints in 0..0xFFFF, each a
    finite half (v & 0x7C00) != 0x7C00; active cells of each of the 24 planes
    must not equal the pristine sentinel pattern; padding cells must equal the
    pristine sentinel pattern exactly.
  * exactly one `loss1d2_meta=` line with 1024 ints; header fields (magic,
    arch, vtcm, schema, build id, selector, address gate, guards, echo, log,
    bias loads, rs pair, bias sets, bias addr, restore, sync, iters, gate
    points, coverage 128, cases 12, case counters, total pristine, plane
    pristine 1, meta padding 1, input aggregate) and per-case counters
    (13 counts, coverage 8 square / 16 wide, completed 1) are validated;
    spare words 49..55, within-case spare 14,15 and 17..79 and tail must be 0.
  * exactly 12 `loss1d2_case=<k> rel_l2=<v> pred=<p> in_band=<b>` lines,
    k = 0..11, strict decimal grammar, finite nonnegative rel_l2, pred equal
    to the frozen scaled-normal prediction (exact float equality), in_band
    equal to the recomputed inclusive band flag, and the terminal label equal
    to the recomputed terminal (WITHIN_PREREG_BAND iff all in_band else
    OUT_OF_SET).
Exit 0 and print `contract=... label=... verdict=... slots=... meta=... cases=...`
on success; exit 1 with `malformed=<reason>` otherwise.
"""
import math
import re
import sys

SLOTS_LEN = 196608
META_LEN = 1024
N_CASES = 12
N_PLANES = 24
PLANE_INTS = 8192
CASE_BASE = 56
CASE_STRIDE = 80
CASE_SHAPE = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]  # 0 square 64x64, 1 wide 64x128
CASE_COVERAGE = [8, 16]
EXPECT_CASE = {
    0: [800, 320, 320, 2000, 80, 160, 2560, 1200, 19200, 720, 11520, 80, 720],
    1: [1420, 400, 400, 3340, 100, 200, 3200, 2200, 35200, 1320, 21120, 100, 1320],
}
SENTINELS = [0xA5A5, 0x5A5A, 0xA55A, 0x5AA5]
FROZEN_PRED = [
    7.8804970486241486e-06, 7.7086417630786667e-06, 1.5842013548067648e-05,
    1.3712187967370093e-05, 6.2809716271773282e-06, 7.2390146652336894e-06,
    6.2049883552543548e-06, 6.2751256217514545e-06, 1.2083312808915161e-05,
    1.0705580909886559e-05, 6.026846090646296e-06, 6.1112065968555361e-06,
]
BAND_LOW_DIV = 3.0
BAND_HIGH_MUL = 3.0
PASS_LABELS = ("LOSS1D_NS5_WITHIN_PREREG_BAND", "LOSS1D_NS5_OUT_OF_SET")
FAIL_LABEL = "LOSS1D_NS5_CONTRACT_FAILED"
CASE_RE = re.compile(
    r"^loss1d2_case=([0-9]+) rel_l2=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?) "
    r"pred=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?) in_band=([01])$")
INT_RE = re.compile(r"^[0-9]+$")
SINT_RE = re.compile(r"^-?[0-9]+$")
# Frozen contract expectations (mirror of hmx_loss1d2_contract.h).
MAGIC = 0x46543001  # HMX_C2_MAGIC (metadata[0])
ARCH = 81
VTCM_BYTES = None  # filled from the header? keep flexible: read from expected constant below
# Header expectations (fixed by contract).
EXP_META = {
    0: 0x484D5831, 1: 81, 2: 0x3080, 7: 1, 8: 1, 9: 0x0C2A6018, 10: 0x638,
    11: 0x0C2A501B, 12: 0x0C2A6018, 13: 0x6E80FDC5, 16: 0x1F, 18: 3, 19: 3,
    20: 1, 21: 0x5A5A5A5A, 22: 0x5A5A5A5A, 23: 0x46543001, 24: 0x46543002,
    25: 0x46543003, 26: 3, 27: 2, 28: 0x10010001, 29: 0x100, 30: 0x2800,
    31: 0x2900, 36: 29362, 37: 2, 38: 5, 39: 5, 40: 12, 41: 128, 42: 12,
    43: 1, 44: 0xC2859DC5, 45: 0x40C1A1DF, 46: 0x331B7C8D, 47: 1, 48: 1,
    49: 12,
}
# meta[2] (VTCM bytes), meta[9] (build id), meta[10] (selector), meta[12]
# (build id2), meta[13] (pristine fnv), meta[32..35] (restore) checked
# structurally (equal pairs / non-zero).
EXP_PRISTINE_FNV = 0x6E80FDC5


def _finite(v):
    return isinstance(v, float) and math.isfinite(v) and v >= 0.0


def _validate_meta(arr):
    if len(arr) != META_LEN:
        return "meta_length"
    vals = []
    for v in arr:
        if not SINT_RE.match(v):
            return "meta_non_integer"
        vals.append(int(v) & 0xFFFFFFFF)
    for idx, want in EXP_META.items():
        if vals[idx] != want:
            return "meta_header_%d" % idx
    if vals[2] <= 0:
        return "meta_vtcm"
    if vals[9] != vals[12] or vals[9] <= 0:
        return "meta_build_id"
    sel = vals[10]
    if (sel & 0xFF) != 56 or ((sel >> 8) & 0xFF) != 6 or (sel >> 16) != 0:
        return "meta_selector"
    if vals[13] != EXP_PRISTINE_FNV:
        return "meta_pristine_fnv"
    if vals[14] != 0 or vals[15] != 0 or vals[17] != 0:
        return "meta_failure_fields"
    if vals[32] != vals[33] or vals[32] != vals[34] or vals[35] != 1:
        return "meta_restore"
    for i in range(50, CASE_BASE):
        if vals[i] != 0:
            return "meta_spare"
    for k in range(N_CASES):
        blk = CASE_BASE + k * CASE_STRIDE
        shape = CASE_SHAPE[k]
        for i in range(13):
            if vals[blk + i] != EXPECT_CASE[shape][i]:
                return "case_counts_%d" % k
        if vals[blk + 13] != CASE_COVERAGE[shape]:
            return "case_coverage_%d" % k
        if vals[blk + 14] != 5:
            return "case_iters_%d" % k
        if vals[blk + 15] != 0:
            return "case_spare_15_%d" % k
        if vals[blk + 16] != 1:
            return "case_completed_%d" % k
        for i in range(17, CASE_STRIDE):
            if vals[blk + i] != 0:
                return "case_spare_%d" % k
    for i in range(CASE_BASE + N_CASES * CASE_STRIDE, META_LEN):
        if vals[i] != 0:
            return "meta_tail"
    return None


def _validate_slots(arr):
    if len(arr) != SLOTS_LEN:
        return "slots_length"
    vals = []
    for v in arr:
        if not INT_RE.match(v):
            return "slots_non_integer"
        vals.append(int(v))
    for p in range(N_PLANES):
        plane = vals[p * PLANE_INTS:(p + 1) * PLANE_INTS]
        cells = 64 * 128 if CASE_SHAPE[p % 12] == 1 else 64 * 64
        pristine_all = True
        for i, v in enumerate(plane):
            if v < 0 or v > 0xFFFF:
                return "slots_range_%d" % p
            if (v & 0x7C00) == 0x7C00:
                return "slots_nonfinite_half_%d" % p
            if i < cells:
                if v != SENTINELS[i & 3]:
                    pristine_all = False
            else:
                if v != SENTINELS[i & 3]:
                    return "slots_padding_%d" % p
        if pristine_all:
            return "slots_active_pristine_%d" % p
    return None


def parse_text(text):
    contract = []
    label = []
    verdict = []
    slots = []
    meta = []
    cases = {}
    malformed = None
    for line in text.splitlines():
        line = line.rstrip("\r")
        if not line.startswith("loss1d2_"):
            continue
        if line in ("loss1d2_contract=PASS", "loss1d2_contract=FAIL"):
            contract.append(line.split("=", 1)[1])
        elif line.startswith("loss1d2_label="):
            label.append(line.split("=", 1)[1])
        elif line.startswith("loss1d2_verdict="):
            verdict.append(line.split("=", 1)[1])
        elif line.startswith("loss1d2_slots="):
            slots.append(line.split("=", 1)[1].split(","))
        elif line.startswith("loss1d2_meta="):
            meta.append(line.split("=", 1)[1].split(","))
        elif line.startswith("loss1d2_case="):
            m = CASE_RE.match(line)
            if not m:
                malformed = "bad_case_line"
                continue
            k = int(m.group(1))
            if k in cases:
                malformed = "duplicate_case"
            cases[k] = (m.group(2), m.group(3), m.group(4))
        elif line.startswith("loss1d2_contract_detail="):
            pass
        else:
            malformed = "unknown_loss1d2_line"
    if malformed:
        return None, malformed
    if len(contract) != 1:
        return None, "contract_count=%d" % len(contract)
    if len(label) != 1 or len(verdict) != 1:
        return None, "label_verdict_count"
    if label[0] != verdict[0]:
        return None, "label_verdict_mismatch"
    if contract[0] == "FAIL":
        if label[0] != FAIL_LABEL:
            return None, "fail_with_bad_label"
        if slots or meta or cases:
            return None, "fail_with_numeric_lines"
        return (contract[0], label[0], verdict[0], 0, 0, 0), None
    if label[0] not in PASS_LABELS:
        return None, "pass_with_bad_label"
    if len(slots) != 1 or len(meta) != 1:
        return None, "slots_meta_count"
    err = _validate_slots(slots[0])
    if err:
        return None, err
    err = _validate_meta(meta[0])
    if err:
        return None, err
    if sorted(cases.keys()) != list(range(N_CASES)):
        return None, "case_summaries"
    # Numeric checks: strict finite nonnegative, frozen pred, recomputed band.
    all_in_band = True
    for k in range(N_CASES):
        rel_s, pred_s, band_s = cases[k]
        if not _finite(float(rel_s)):
            return None, "case_rel_l2_nonfinite_%d" % k
        if not _finite(float(pred_s)):
            return None, "case_pred_nonfinite_%d" % k
        rel = float(rel_s)
        pred = float(pred_s)
        if pred != FROZEN_PRED[k]:
            return None, "case_pred_frozen_mismatch_%d" % k
        if rel < 0.0:
            return None, "case_rel_l2_negative_%d" % k
        in_band = 1 if (rel >= pred / BAND_LOW_DIV and rel <= pred * BAND_HIGH_MUL) else 0
        if int(band_s) != in_band:
            return None, "case_in_band_recomputed_mismatch_%d" % k
        if not in_band:
            all_in_band = False
    expect_label = "LOSS1D_NS5_WITHIN_PREREG_BAND" if all_in_band else "LOSS1D_NS5_OUT_OF_SET"
    if label[0] != expect_label:
        return None, "terminal_recomputed_mismatch"
    return (contract[0], label[0], verdict[0], SLOTS_LEN, META_LEN, N_CASES), None


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print("usage: loss1d2_parse_report.py <body-stdout-file>", file=sys.stderr)
        return 2
    try:
        text = open(argv[0], "r", encoding="utf-8", errors="replace").read()
    except OSError:
        print("malformed=unreadable")
        return 1
    res, err = parse_text(text)
    if err:
        print("malformed=%s" % err)
        return 1
    contract, label, verdict, sl, ml, nc = res
    print("contract=%s label=%s verdict=%s slots=%d meta=%d cases=%d" % (contract, label, verdict, sl, ml, nc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
