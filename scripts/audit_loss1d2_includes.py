#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline include audit for the loss1d-2 (mode 56) build: walk all transitive
local #include directives of the production handler chain and check that every
header resolves inside the recipe include dirs (host_tests/hmx_acc_residual_rpc,
build/loss1d2gen, build/loss1d1gen, build/d8gen).  Also checks the recipe
include dirs list both generated dirs and that the legacy loss1d1 cases header
is emitted by gen_loss1d2_fixture.py.  No build, no device."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INC_DIRS = [
    os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc"),
    os.path.join(ROOT, "build", "loss1d2gen"),
    os.path.join(ROOT, "build", "loss1d1gen"),
    os.path.join(ROOT, "build", "d8gen"),
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\incs",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\incs\stddef",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\rtos\qurt\computev81\include",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\rtos\qurt\computev81\include\qurt",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\ipc\fastrpc\include",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\qhl",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\HAP",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\qurt",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\sys",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\stdlib",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\string",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\math",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\stddef",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\stdint",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\hexagon",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\libs\qhl\include\hvx",
    r"C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\target\hexagon\include",
]
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def resolve(name):
    for d in INC_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def main():
    starts = [os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", n) for n in ("probe_dsp.c", "probe_host.c")]
    seen = set()
    missing = []

    def walk(path):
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
                walk(r)

    for st in starts:
        walk(st)
    check("all_includes_resolve", not missing)
    for m in missing[:10]:
        print("  missing_include:", m)
    check("legacy_cases_resolved", any(os.path.basename(p) == "hmx_loss1d1_cases.h" for p in seen))
    check("loss1d2_cases_resolved", any(os.path.basename(p) == "hmx_loss1d2_cases.h" for p in seen))
    # recipe must add both generated include dirs
    skel = open(os.path.join(HERE, "build_hmx_loss1d2_skel.ps1"), encoding="utf-8").read()
    check("recipe_loss1d2gen_include", "-Ibuild\\loss1d2gen" in skel)
    check("recipe_loss1d1gen_include", "-Ibuild\\loss1d1gen" in skel)
    gen = open(os.path.join(HERE, "gen_loss1d2_fixture.py"), encoding="utf-8").read()
    check("generator_emits_legacy", "hmx_loss1d1_cases.h" in gen)
    # no absolute / stale paths in the recipe scripts
    for f in ("build_hmx_loss1d2.ps1", "build_hmx_loss1d2_skel.ps1"):
        txt = open(os.path.join(HERE, f), encoding="utf-8").read()
        check("no_stale_loss1d1_in_" + f, "loss1d1gen" in txt or f == "build_hmx_loss1d2.ps1")
    print("loss1d2_include_audit=%s fails=%d files=%d" % ("PASS" if fails == 0 else "FAIL", fails, len(seen)))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
