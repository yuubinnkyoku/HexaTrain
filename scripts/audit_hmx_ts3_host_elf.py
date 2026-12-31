#!/usr/bin/env python3
"""Fail-closed offline ELF audit for ts-3 host/stub/skel (Android NDK llvm-readelf)."""
from pathlib import Path
import hashlib
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NDK = Path(os.environ.get("LOCALAPPDATA", "")) / "Android/Sdk/ndk/27.2.12479018/toolchains/llvm/prebuilt/windows-x86_64/bin"
READELF = NDK / "llvm-readelf.exe"
TS2_HOST = ROOT / "build/n1host/hexatrain_hmx_acc_residual_test"
TS2_SKEL = ROOT / "build/d8skel/ts2-body-r1.so"
STUB = ROOT / "build/n1host/libhexatrain_hmx_acc_residual.so"

EXPECTED_HOST_NEEDED = {
    "libhexatrain_hmx_acc_residual.so",
    "libcdsprpc.so",
    "libm.so",
    "libdl.so",
    "liblog.so",
    "libc.so",
}
EXPECTED_STUB_NEEDED = {"libcdsprpc.so", "libdl.so", "libc.so"}
ANDROID_INTERP = "/system/bin/linker64"


class Audit:
    def __init__(self):
        self.checks = 0
        self.fails = 0

    def check(self, cond, tag):
        self.checks += 1
        if not cond:
            self.fails += 1
            print("FAIL " + tag)

    def report(self, name):
        print(f"{name}_checks={self.checks} fail={self.fails}")
        print(name + ("=FAIL" if self.fails else "=PASS"))
        return self.fails == 0


def run_readelf(*args):
    if not READELF.exists():
        raise FileNotFoundError(f"llvm-readelf not found: {READELF}")
    proc = subprocess.run([str(READELF), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"readelf failed: {args} rc={proc.returncode} {proc.stderr.strip()}")
    return proc.stdout


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header(path):
    text = run_readelf("-h", str(path))
    fields = {}
    for key in ("Class", "Type", "Machine", "Flags"):
        m = re.search(rf"^\s*{key}:\s*(.+?)\s*$", text, re.M)
        fields[key] = m.group(1) if m else ""
    return fields


def dynamic(path):
    text = run_readelf("-d", str(path))
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s*\[([^\]]*)\]", text)
    soname = re.findall(r"\(SONAME\)\s+Library soname:\s*\[([^\]]*)\]", text)
    rpaths = re.findall(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s*\[([^\]]*)\]", text)
    return needed, soname, rpaths


def interp(path):
    text = run_readelf("-l", str(path))
    m = re.search(r"Requesting program interpreter:\s*([^\]\s]+)", text)
    return m.group(1).strip() if m else ""


def parse_runner_digests(runner):
    text = runner.read_text(encoding="utf8")
    out = {}
    for key in ("EXPECT_SHA", "EXPECT_HOST_SHA", "EXPECT_STUB_SHA"):
        m = re.search(rf'^{key}="([0-9a-f]{{64}})"$', text, re.M)
        if not m:
            raise ValueError(f"missing {key} in {runner}")
        out[key] = m.group(1)
    return out


def bad_name(name):
    return ("/" in name) or ("\\" in name) or name.startswith(".") or not name


def audit_host(a, host, expected_sha, ts2_closure):
    a.check(Path(host).exists(), f"host_exists:{host}")
    if not Path(host).exists():
        return
    if expected_sha is not None:
        a.check(sha256(host) == expected_sha, "host_sha256_digest_binding")
    h = header(host)
    a.check(h["Class"] == "ELF64", "host_elf64")
    a.check("DYN" in h["Type"], "host_type_dyn_pie")
    a.check(h["Machine"] == "AArch64", "host_machine_aarch64")
    a.check(interp(host) == ANDROID_INTERP, "host_android_interpreter")
    needed, _soname, rpaths = dynamic(host)
    a.check(len(needed) == len(set(needed)), "host_needed_unique")
    for n in needed:
        a.check(not bad_name(n), f"host_needed_bare_basename:{n}")
    a.check(set(needed) == EXPECTED_HOST_NEEDED, "host_needed_exact_set")
    a.check(not rpaths, "host_no_rpath_runpath")
    if ts2_closure is not None:
        a.check(set(needed) == ts2_closure["needed"], "host_runtime_closure_matches_ts2")
        a.check(interp(host) == ts2_closure["interp"], "host_interpreter_matches_ts2")


def audit_stub(a, stub, expected_sha):
    a.check(Path(stub).exists(), f"stub_exists:{stub}")
    if not Path(stub).exists():
        return
    if expected_sha is not None:
        a.check(sha256(stub) == expected_sha, "stub_sha256_digest_binding")
    h = header(stub)
    a.check(h["Class"] == "ELF64", "stub_elf64")
    a.check("DYN" in h["Type"], "stub_type_dyn")
    a.check(h["Machine"] == "AArch64", "stub_machine_aarch64")
    needed, _soname, rpaths = dynamic(stub)
    for n in needed:
        a.check(not bad_name(n), f"stub_needed_bare_basename:{n}")
    a.check(set(needed) == EXPECTED_STUB_NEEDED, "stub_needed_exact_set")
    a.check(not rpaths, "stub_no_rpath_runpath")


def audit_skel(a, skel, expected_sha):
    a.check(Path(skel).exists(), f"skel_exists:{skel}")
    if not Path(skel).exists():
        return
    if expected_sha is not None:
        a.check(sha256(skel) == expected_sha, "skel_sha256_digest_binding")
    h = header(skel)
    a.check(h["Class"] == "ELF32", "skel_elf32")
    a.check("DYN" in h["Type"], "skel_type_dyn")
    a.check(h["Machine"] == "Qualcomm Hexagon", "skel_machine_hexagon")
    a.check(h["Flags"].strip() == "0x81", "skel_flags_v81")
    needed, _soname, rpaths = dynamic(skel)
    a.check(not needed, "skel_no_needed")
    a.check(not rpaths, "skel_no_rpath_runpath")


def ts2_closure():
    needed, _soname, rpaths = dynamic(TS2_HOST)
    return {"needed": set(needed), "interp": interp(TS2_HOST), "rpaths": rpaths}


def audit_registered(a, rev="rev4"):
    if rev == "rev3":
        runner = ROOT / "scripts/run_ts3_rev3_body.sh"
        host = ROOT / "build/n1host/ts3rev3/hexatrain_hmx_acc_residual_test"
        skel = ROOT / "build/d8skel/ts3-rev3-body-r1.so"
    else:
        runner = ROOT / "scripts/run_ts3_rev4_body.sh"
        host = ROOT / "build/n1host/ts3rev4/hexatrain_hmx_acc_residual_test"
        skel = ROOT / "build/d8skel/ts3-rev4-body-r1.so"
    digests = parse_runner_digests(runner)
    stub = STUB
    closure = ts2_closure()
    a.check(closure["needed"] == EXPECTED_HOST_NEEDED, "ts2_known_good_closure")
    a.check(closure["interp"] == ANDROID_INTERP, "ts2_known_good_interp")
    a.check(not closure["rpaths"], "ts2_known_good_no_rpath")
    audit_host(a, host, digests["EXPECT_HOST_SHA"], closure)
    audit_stub(a, stub, digests["EXPECT_STUB_SHA"])
    audit_skel(a, skel, digests["EXPECT_SHA"])


def audit_ts2_known_good(a):
    digests = parse_runner_digests(ROOT / "scripts/run_ts2_body.sh")
    closure = ts2_closure()
    a.check(closure["needed"] == EXPECTED_HOST_NEEDED, "ts2_known_good_closure")
    audit_host(a, TS2_HOST, digests["EXPECT_HOST_SHA"], closure)
    audit_stub(a, STUB, digests["EXPECT_STUB_SHA"])
    audit_skel(a, TS2_SKEL, digests["EXPECT_SHA"])


def audit_bad_host(a, host):
    a.check(Path(host).exists(), f"bad_host_exists:{host}")
    if not Path(host).exists():
        return
    probe = Audit()
    audit_host(probe, host, None, ts2_closure())
    a.check(probe.fails > 0, f"bad_host_rejected:{Path(host).parent.name}")
    print(f"bad_host_{Path(host).parent.name}_audit_fails={probe.fails}")


def main():
    a = Audit()
    mode = sys.argv[1] if len(sys.argv) > 1 else "registered"
    if mode == "registered":
        audit_registered(a, "rev4")
        return 0 if a.report("ts3_elf_audit") else 1
    if mode == "rev3":
        audit_registered(a, "rev3")
        return 0 if a.report("ts3_elf_audit_rev3") else 1
    if mode == "selftest":
        a2 = Audit()
        print("-- known good ts2 --")
        audit_ts2_known_good(a2)
        ok_ts2 = a2.report("ts3_elf_audit_ts2_known_good")
        print("-- bad ts3 hosts --")
        for bad in (ROOT / "build/n1host/ts3/hexatrain_hmx_acc_residual_test",
                    ROOT / "build/n1host/ts3rev2/hexatrain_hmx_acc_residual_test"):
            b = Audit()
            audit_bad_host(b, bad)
            ok_bad = b.report(f"ts3_elf_audit_bad_{bad.parent.name}")
            a2.fails += b.fails
            a2.checks += b.checks
        ok = a2.report("ts3_elf_audit_selftest")
        return 0 if ok else 1
    print("usage: audit_hmx_ts3_host_elf.py [registered|selftest]")
    return 2


if __name__ == "__main__":
    sys.exit(main())