#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure offline tests for the loss-1d host fixture packer.

Uses the pinned capture-11 export when available (private, ignored).  Never
touches a device, ADB, the gate or a build.  Negative tests cover: wrong
manifest, stale/incorrect shape or transpose, corruption.
"""
import copy
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d_pack_fixture as P  # noqa: E402

CAPTURE = os.path.join(ROOT, "build", "private-data", "loss1c-device-c11",
                       "run-9fceeca5-7668-432b-94a5-7cb6d9ffa685")

fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def expect_error(name, fn):
    try:
        fn()
    except P.FixtureError:
        print("PASS %s" % name)
        return
    global fails
    fails += 1
    print("FAIL %s (no FixtureError)" % name)


def main():
    if not os.path.isdir(CAPTURE):
        print("SKIP capture-11 export not present")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        result = P.pack(CAPTURE, out)
        check("pack_12_cases", len(result["cases"]) == 12)
        names = [c["case"] for c in result["cases"]]
        expected = ["step%d.%s" % (s, suf) for s in (1, 2) for suf in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2")]
        check("case_order", names == expected)
        check("manifest_pinned", result["source_capture_manifest_sha256"] == P.PINNED_MANIFEST_SHA)
        check("momentum_zero_all", all(c["momentum_rel_l2"] == 0.0 for c in result["cases"]))
        check("post_w_small_all", all(c["post_w_rel_l2"] < 1e-7 for c in result["cases"]))
        check("ffn_w2_transposed", [c["transposed"] for c in result["cases"] if c["suffix"] == "ffn_w2"] == [True, True])
        check("others_not_transposed", all(not c["transposed"] for c in result["cases"] if c["suffix"] != "ffn_w2"))
        check("digest_format", all(len(c["hi_lo_sha256"]) == 64 and len(c["hi_sha256"]) == 64 and len(c["lo_sha256"]) == 64 for c in result["cases"]))
        check("fixture_json_written", os.path.isfile(os.path.join(out, "fixture.json")))
        # frozen independent aggregate SHA-256 (concatenated 12 raw cases)
        check("frozen_aggregate_sha256", result["aggregate_sha256"] == P.FROZEN_AGGREGATE_SHA256)
        check("frozen_aggregate_sha256_value",
              P.FROZEN_AGGREGATE_SHA256 == "40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b")
        # actual raw bytes on disk: hi then lo LE, 12 cases, aggregate matches
        agg = hashlib.sha256()
        for c in result["cases"]:
            path = os.path.join(out, c["file"])
            check("raw_file_exists_" + c["case"], os.path.isfile(path))
            raw = open(path, "rb").read()
            check("raw_file_sha_" + c["case"], hashlib.sha256(raw).hexdigest() == c["hi_lo_sha256"])
            agg.update(raw)
        check("raw_files_aggregate", agg.hexdigest() == P.FROZEN_AGGREGATE_SHA256)
        # norm near 1: the packed input is the normalized Nesterov gradient
        # (frobenius_x ~ 1 for hi+lo reconstruction)
        ok_norm = True
        for c in result["cases"]:
            raw = open(os.path.join(out, c["file"]), "rb").read()
            half = len(raw) // 2
            hi = struct.unpack("<%de" % (half // 2), raw[:half])
            lo = struct.unpack("<%de" % (half // 2), raw[half:])
            x = [float(h) + float(l) for h, l in zip(hi, lo)]
            nrm = math.sqrt(sum(v * v for v in x))
            if not (0.999 < nrm < 1.001):
                ok_norm = False
        check("packed_input_norm_near_1", ok_norm)
        # deterministic re-run
        out2 = os.path.join(tmp, "out2")
        result2 = P.pack(CAPTURE, out2)
        check("deterministic_digests", [c["hi_lo_sha256"] for c in result["cases"]] == [c["hi_lo_sha256"] for c in result2["cases"]])
        check("deterministic_aggregate", result2["aggregate_sha256"] == P.FROZEN_AGGREGATE_SHA256)

        # --- negatives -----------------------------------------------------
        # 1. wrong manifest sha
        expect_error("neg_wrong_manifest_sha", lambda: P.pack(CAPTURE, os.path.join(tmp, "n1"), expected_sha="0" * 64))

        # 2. stale/incorrect shape in a mutated copy of the manifest
        copy_dir = os.path.join(tmp, "cap_shape")
        shutil.copytree(CAPTURE, copy_dir)
        manifest_path = os.path.join(copy_dir, "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as h:
            manifest = json.load(h)
        manifest["steps"][0]["tensors"][0]["shape"] = [128, 64]  # wrong shape
        with open(manifest_path, "w", encoding="utf-8") as h:
            json.dump(manifest, h)
        expect_error("neg_wrong_shape", lambda: P.pack(copy_dir, os.path.join(tmp, "n2"), expected_sha=None))

        # 3. stale/incorrect transpose flag (fan_out/fan_in swapped)
        copy_dir = os.path.join(tmp, "cap_transpose")
        shutil.copytree(CAPTURE, copy_dir)
        manifest_path = os.path.join(copy_dir, "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as h:
            manifest = json.load(h)
        for t in manifest["steps"][0]["tensors"]:
            if t["suffix"] == "ffn_w1":
                t["fan_out"], t["fan_in"] = t["fan_in"], t["fan_out"]
        with open(manifest_path, "w", encoding="utf-8") as h:
            json.dump(manifest, h)
        expect_error("neg_wrong_transpose_convention", lambda: P.pack(copy_dir, os.path.join(tmp, "n3"), expected_sha=None))

        # 4. corruption: flip a byte in a tensor file
        copy_dir = os.path.join(tmp, "cap_corrupt")
        shutil.copytree(CAPTURE, copy_dir)
        victim = os.path.join(copy_dir, "step1.pre_w.wq.f32")
        with open(victim, "r+b") as h:
            data = bytearray(h.read())
            data[0] ^= 0x01
            h.seek(0)
            h.write(bytes(data))
        expect_error("neg_corruption_sha", lambda: P.pack(copy_dir, os.path.join(tmp, "n4"), expected_sha=None))

        # 5. continuity corruption: step2 pre_w != step1 post_w (manifest + hash updated)
        copy_dir = os.path.join(tmp, "cap_cont")
        shutil.copytree(CAPTURE, copy_dir)
        victim = os.path.join(copy_dir, "step2.pre_w.wq.f32")
        with open(victim, "rb") as h:
            data = bytearray(h.read())
        data[0] ^= 0x01
        with open(victim, "wb") as h:
            h.write(bytes(data))
        new_sha = hashlib.sha256(bytes(data)).hexdigest()
        manifest_path = os.path.join(copy_dir, "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as h:
            manifest = json.load(h)
        for t in manifest["steps"][1]["tensors"]:
            if t["name"] == "step2.pre_w.wq":
                t["sha256"] = new_sha
        with open(manifest_path, "w", encoding="utf-8") as h:
            json.dump(manifest, h)
        expect_error("neg_continuity_corruption", lambda: P.pack(copy_dir, os.path.join(tmp, "n5"), expected_sha=None))

        # 6. initial momentum not zero (manifest + hash updated)
        copy_dir = os.path.join(tmp, "cap_mom")
        shutil.copytree(CAPTURE, copy_dir)
        victim = os.path.join(copy_dir, "step1.pre_momentum.wq.f32")
        with open(victim, "rb") as h:
            data = bytearray(h.read())
        data[0:4] = struct.pack("<f", 1e-3)
        with open(victim, "wb") as h:
            h.write(bytes(data))
        new_sha = hashlib.sha256(bytes(data)).hexdigest()
        manifest_path = os.path.join(copy_dir, "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as h:
            manifest = json.load(h)
        for t in manifest["steps"][0]["tensors"]:
            if t["name"] == "step1.pre_momentum.wq":
                t["sha256"] = new_sha
        with open(manifest_path, "w", encoding="utf-8") as h:
            json.dump(manifest, h)
        expect_error("neg_initial_momentum_nonzero", lambda: P.pack(copy_dir, os.path.join(tmp, "n6"), expected_sha=None))

        # 6b. wrong order: swapping the case order changes the aggregate
        cases = result["cases"]
        swapped = [cases[1], cases[0]] + cases[2:]
        agg_swapped = hashlib.sha256()
        for c in swapped:
            agg_swapped.update(open(os.path.join(out, c["file"]), "rb").read())
        check("neg_wrong_order_aggregate", agg_swapped.hexdigest() != P.FROZEN_AGGREGATE_SHA256)

        # 6c. NS5 output must not be the packed input: digesting the scaled NS5
        # output gives a different digest and a different aggregate.
        manifest = json.load(open(os.path.join(CAPTURE, "manifest.json"), "r", encoding="utf-8"))
        pre_m, _ = P.load_tensor(CAPTURE, manifest, 1, "pre_momentum", "wq")
        grad, _ = P.load_tensor(CAPTURE, manifest, 1, "gradient", "wq")
        beta = P.f32(P.MOMENTUM_NOMINAL)
        v, n = P.fp32_momentum_nesterov(pre_m, grad, beta)
        x_wide, info = P.canonical_input(n, (64, 64))
        y, scale = P.fp64_muon_ns5(x_wide, (64, 64))
        hi, lo = P.split_f16(y)
        y_raw = struct.pack("<%de" % len(hi), *hi) + struct.pack("<%de" % len(lo), *lo)
        y_digest = hashlib.sha256(y_raw).hexdigest()
        check("neg_ns5_output_not_packed", y_digest != result["cases"][0]["hi_lo_sha256"])

        # 6d. transpose negative: ffn_w2 packed untransposed gives a different
        # digest (the transpose must happen BEFORE the row-major split).
        pre_m2, _ = P.load_tensor(CAPTURE, manifest, 1, "pre_momentum", "ffn_w2")
        grad2, _ = P.load_tensor(CAPTURE, manifest, 1, "gradient", "ffn_w2")
        v2, n2 = P.fp32_momentum_nesterov(pre_m2, grad2, beta)
        n64 = [float(v) for v in n2]
        nrm = math.sqrt(sum(v * v for v in n64))
        xn = [v / (nrm + P.EPS) for v in n64]
        # untransposed (128x64 row-major) split
        hi2, lo2 = P.split_f16(xn)
        raw_untr = struct.pack("<%de" % len(hi2), *hi2) + struct.pack("<%de" % len(lo2), *lo2)
        ffn_w2_case = [c for c in result["cases"] if c["case"] == "step1.ffn_w2"][0]
        check("neg_transpose_before_split", hashlib.sha256(raw_untr).hexdigest() != ffn_w2_case["hi_lo_sha256"])

        # 7. missing tensor file
        copy_dir = os.path.join(tmp, "cap_missing")
        shutil.copytree(CAPTURE, copy_dir)
        os.remove(os.path.join(copy_dir, "step1.gradient.wo.f32"))
        expect_error("neg_missing_tensor", lambda: P.pack(copy_dir, os.path.join(tmp, "n7"), expected_sha=None))

    print("loss1d_pack_fixture_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
