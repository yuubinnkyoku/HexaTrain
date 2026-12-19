#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 yuubinnkyoku
"""C2 revision-3 exact-double reference derivation (CPU only).

The D8 37-bit-ACC observation matches the exact-double chain and differs from
the old float32 chain at exactly one decoded cell. C2 rev3 therefore moves the
device expectation to the exact chain (P digest f0d5969d…); the float32 digest
82107d6e… stays as CPU-model history and is still re-derived here.

Reads   build/hmx_b3_r2_registered_arrays.txt (from run_hmx_b3_r2_sim.ps1)
Writes  build/hmx_c2_exact_reference_arrays.txt (P and X, 1,024 u16 hex lines)
"""

import hashlib
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hmx_c2_independent_classifier_test as indep  # noqa: E402

EXACT_SHA_P = "f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e"
F32_SHA_P = "82107d6e53e2e6d7d07bf007357d722fdfcb4a17c00a3582c3b514e90f76ffb8"
SHA_X = "3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309"

CHECKS = [0, 0]


def check(cond, tag):
    CHECKS[0] += 1
    if not cond:
        CHECKS[1] += 1
        print("FAIL " + tag)


def main():
    dump = os.path.join(indep.REPO, "build", "hmx_b3_r2_registered_arrays.txt")
    out = os.path.join(indep.REPO, "build", "hmx_c2_exact_reference_arrays.txt")
    if not os.path.exists(dump):
        print("SKIP (no dump at %s - run scripts/run_hmx_b3_r2_sim.ps1 first)" % dump)
        return 2
    sections, _header = indep.read_dump(dump)
    ops = sections["operands_deploy"]
    words = list(struct.unpack("<%dH" % (len(ops) // 2), ops))
    a_plain = words[4 * indep.CELLS:5 * indep.CELLS]
    w_plain = words[5 * indep.CELLS:6 * indep.CELLS]
    pos_f32, neg_f32 = indep.derive_plain_pos_neg(a_plain, w_plain)
    pos, neg = indep.derive_plain_pos_neg_exact(a_plain, w_plain)
    sha_pos = hashlib.sha256(indep.pack_u16_le(pos)).hexdigest()
    sha_neg = hashlib.sha256(indep.pack_u16_le(neg)).hexdigest()
    sha_pos_f32 = hashlib.sha256(indep.pack_u16_le(pos_f32)).hexdigest()
    check(sha_pos == EXACT_SHA_P, "exact_p_sha")
    check(sha_neg == SHA_X, "x_sha")
    check(sha_pos_f32 == F32_SHA_P, "f32_p_sha_history")
    check(neg == neg_f32, "x_chain_invariant")
    diff = [i for i in range(indep.CELLS) if pos[i] != pos_f32[i]]
    check(diff == [260], "exact_f32_diff_only_cell_260")
    check(pos[260] == 0x27D5 and pos_f32[260] == 0x27D4, "cell_260_values")
    check((pos[260] & 0x8000) == 0 and pos[260] != 0 and
          not indep.is_subnormal(pos[260]), "cell_260_positive_normal")
    check(neg[260] == 0, "cell_260_negative_zero")

    with open(out, "w", encoding="ascii", newline="\n") as f:
        f.write("# C2 exact-double reference arrays (rev 3, 2026-12-19)\n")
        f.write("# sha256_p=%s\n" % sha_pos)
        f.write("# sha256_x=%s\n" % sha_neg)
        f.write("section=P\n")
        for v in pos:
            f.write("%04x\n" % v)
        f.write("section=X\n")
        for v in neg:
            f.write("%04x\n" % v)

    print("c2_exact_refs_checks=%d fail=%d" % (CHECKS[0], CHECKS[1]))
    if CHECKS[1]:
        print("c2_exact_refs=FAIL")
        return 1
    print("c2_exact_refs=PASS exact P f0d5969d…; f32 history 82107d6e…; "
          "diff cell 260 only; X chain-invariant")
    return 0


if __name__ == "__main__":
    sys.exit(main())
