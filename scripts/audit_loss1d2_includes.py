#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline include audit for the loss1d-2 (mode 56) build.

Parses the ACTUAL include arguments of the two build recipes separately:
  - skel: scripts/build_hmx_loss1d2_skel.ps1  (probe_dsp.c, Hexagon clang)
  - host: scripts/build_hmx_loss1d2.ps1       (probe_host.c, NDK clang)
Each command's `-I` arguments (plus the Hexagon SDK/toolchain dirs for the
skel) form its own include list; every transitive local #include must resolve
within that command's own list.  A host build without the legacy loss1d1
include dir MUST fail (negative test).  Also checks embedded reference header
availability for the host, symbol/macro collisions between modes 55/56, and
host link inputs / compiler flags.  No build, no device.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SDK = r"C:\Qualcomm\Hexagon_SDK\6.6.0.0"
SDK_DIRS = [
    SDK + r"\incs", SDK + r"\incs\stddef",
    SDK + r"\rtos\qurt\computev81\include", SDK + r"\rtos\qurt\computev81\include\qurt",
    SDK + r"\ipc\fastrpc\include",
    SDK + r"\libs\qhl\include", SDK + r"\libs\qhl\include\qhl", SDK + r"\libs\qhl\include\HAP",
    SDK + r"\libs\qhl\include\qurt", SDK + r"\libs\qhl\include\sys", SDK + r"\libs\qhl\include\stdlib",
    SDK + r"\libs\qhl\include\string", SDK + r"\libs\qhl\include\math", SDK + r"\libs\qhl\include\stddef",
    SDK + r"\libs\qhl\include\stdint", SDK + r"\libs\qhl\include\hexagon", SDK + r"\libs\qhl\include\hvx",
    SDK + r"\tools\HEXAGON_Tools\19.0.07\Tools\target\hexagon\include",
]
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def norm(d):
    d = d.strip().strip('"').strip("'")
    d = d.replace("$gen", os.path.join("build", "loss1d2gen"))
    d = d.replace("$Sdk", SDK)
    d = d.replace("\\", "/")
    if not os.path.isabs(d):
        d = os.path.join(ROOT, d)
    return os.path.normpath(d)


def extract_include_args(script_text):
    """Extract the -I include directories from the clang/hexagon-clang
    command in a recipe script (only the command lines)."""
    dirs = []
    for m in re.finditer(r'"-I([^"]+)"', script_text):
        dirs.append(m.group(1))
    for m in re.finditer(r'-I\s+([^\s`"\']+)', script_text):
        d = m.group(1)
        if not d.startswith("-"):
            dirs.append(d)
    out = []
    for d in dirs:
        if d.startswith("$") and "$Sdk" not in d and "$gen" not in d:
            continue
        out.append(norm(d))
    return out


def walk(starts, inc_dirs):
    seen = set()
    missing = []

    def resolve(name):
        for d in inc_dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
        return None

    def rec(path):
        if path in seen:
            return
        seen.add(path)
        try:
            txt = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            return
        for m in re.finditer(r'^#include\s+"([^"]+)"', txt, re.M):
            name = m.group(1)
            r = resolve(name)
            if r is None:
                try:
                    rel = os.path.relpath(path, ROOT)
                except ValueError:
                    rel = path
                missing.append((rel, name))
            else:
                rec(r)

    for st in starts:
        rec(st)
    return seen, missing


def main():
    skel_txt = open(os.path.join(HERE, "build_hmx_loss1d2_skel.ps1"), encoding="utf-8").read()
    host_txt = open(os.path.join(HERE, "build_hmx_loss1d2_host_only.ps1"), encoding="utf-8").read()
    # skel command includes (the hexagon-clang command block)
    skel_inc = extract_include_args(skel_txt) + [norm(d) for d in SDK_DIRS]
    host_inc = extract_include_args(host_txt) + [norm(d) for d in SDK_DIRS]
    print("skel_include_dirs=%d host_include_dirs=%d" % (len(skel_inc), len(host_inc)))
    check("skel_has_loss1d2gen", any("loss1d2gen" in d for d in skel_inc))
    check("skel_has_loss1d1gen", any("loss1d1gen" in d for d in skel_inc))
    check("host_has_loss1d2gen", any("loss1d2gen" in d for d in host_inc))
    check("host_has_loss1d1gen", any("loss1d1gen" in d for d in host_inc))
    check("host_has_sdk_incs", any(d.endswith(os.path.join("incs")) for d in host_inc))
    check("host_has_stub_link", "-lhexatrain_hmx_acc_residual" in host_txt and "build\\n1host" in host_txt)
    check("host_pinned_skel_reused", "loss1d2-body-r1.so" in host_txt and "0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db" in host_txt)
    check("host_has_cdsprpc", "-lcdsprpc" in host_txt)
    check("host_has_build_id", "-DHMX_PROBE_BUILD_ID=$Stamp" in host_txt)
    check("host_has_pie", "-fPIE" in host_txt and "-pie" in host_txt)
    check("host_no_skel_build", "build_hmx_loss1d2_skel.ps1" not in host_txt and "hexagon-clang" not in host_txt)
    # walk the actual entry points with their own include lists
    skel_seen, skel_missing = walk([os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "probe_dsp.c")], skel_inc)
    host_seen, host_missing = walk([os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "probe_host.c")], host_inc)
    check("skel_includes_resolve", not skel_missing)
    for m in skel_missing[:10]:
        print("  skel_missing_include:", m)
    check("host_includes_resolve", not host_missing)
    for m in host_missing[:10]:
        print("  host_missing_include:", m)
    # negative: host include list without the legacy loss1d1 dir MUST fail
    host_no_legacy = [d for d in host_inc if "loss1d1gen" not in d]
    _, neg_missing = walk([os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "probe_host.c")], host_no_legacy)
    check("negative_host_without_legacy_fails", len(neg_missing) > 0)
    # embedded reference header must be in the host include list and present
    check("host_has_ref_embed", any(os.path.isfile(os.path.join(d, "hmx_loss1d2_ref_embed.h")) for d in host_inc))
    # symbol / macro collisions between modes 55 and 56 and shared loop
    def syms(p):
        s = open(p, encoding="utf-8").read()
        n = set(re.findall(r"\b(?:static\s+(?:const\s+)?(?:inline\s+)?(?:void|int|uint16_t|uint32_t|double|const\s+uint16_t)\s+)([A-Za-z_][A-Za-z0-9_]*)\s*\(", s))
        n |= set(re.findall(r"static\s+(?:const\s+)?(?:uint16_t|uint32_t|int|double)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[", s))
        return n
    a = syms(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_mode55_loss1d1.h"))
    b = syms(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_mode56_loss1d2.h"))
    c = syms(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_loss1d2_loop.h"))
    check("no_symbol_collision_55_56", not (a & b))
    check("no_symbol_collision_loop_56", not (c & b))
    # macro prefixes
    def macros(p):
        s = open(p, encoding="utf-8").read()
        return set(re.findall(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)", s, re.M))
    ma = macros(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_mode55_loss1d1.h"))
    mb = macros(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_mode56_loss1d2.h"))
    check("no_macro_collision_55_56", not (ma & mb))
    print("loss1d2_include_audit=%s fails=%d skel_files=%d host_files=%d" % (
        "PASS" if fails == 0 else "FAIL", fails, len(skel_seen), len(host_seen)))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
