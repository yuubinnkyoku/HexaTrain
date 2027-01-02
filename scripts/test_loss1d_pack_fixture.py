#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure offline tests for the loss-1d host fixture packer.

Uses the pinned capture-11 export when available (private, ignored).  Never
touches a device, ADB, the gate or a build.  Negative tests cover: wrong
manifest, stale/incorrect shape or transpose, corruption.
"""
import copy
import json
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
        # deterministic re-run
        out2 = os.path.join(tmp, "out2")
        result2 = P.pack(CAPTURE, out2)
        check("deterministic_digests", [c["hi_lo_sha256"] for c in result["cases"]] == [c["hi_lo_sha256"] for c in result2["cases"]])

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
        import hashlib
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

        # 7. missing tensor file
        copy_dir = os.path.join(tmp, "cap_missing")
        shutil.copytree(CAPTURE, copy_dir)
        os.remove(os.path.join(copy_dir, "step1.gradient.wo.f32"))
        expect_error("neg_missing_tensor", lambda: P.pack(copy_dir, os.path.join(tmp, "n7"), expected_sha=None))

    print("loss1d_pack_fixture_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
