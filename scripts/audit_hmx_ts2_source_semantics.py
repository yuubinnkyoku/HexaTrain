#!/usr/bin/env python3
"""Audit Mode 53 operands, chain boundaries and F1 mutation sensitivity."""
from pathlib import Path
import re
import sys

PROBE = Path(__file__).resolve().parents[1] / "host_tests/hmx_acc_residual_rpc"


def c_text(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(encoding="utf8"), flags=re.S)


def body(src, name):
    match = re.search(rf"\b{name}\s*\([^;{{}}]*\)\s*\{{", src)
    if not match:
        raise ValueError(f"missing function {name}")
    depth = 1
    for i in range(match.end(), len(src)):
        depth += (src[i] == "{") - (src[i] == "}")
        if depth == 0:
            return src[match.end():i]
    raise ValueError(f"unclosed {name}")


def calls(src, name):
    return re.findall(rf"\b{name}\s*\(([^;]*)\)\s*;", src)


class Audit:
    def __init__(self):
        self.checks = self.fails = 0

    def check(self, condition, tag):
        self.checks += 1
        if not condition:
            self.fails += 1
            print("FAIL", tag)

    def report(self, name):
        print(f"{name}_checks={self.checks} fail={self.fails}")
        print(name + ("=FAIL" if self.fails else "=PASS"))
        return int(bool(self.fails))


def compact(s):
    return re.sub(r"\s+", "", s)


DIAGS = ("dbeta", "hmx_ns1_ident", "dneglr", "hmx_ns1_da", "hmx_ns1_db", "hmx_ns1_dc")


def diagonal_ok(src):
    fields = re.findall(r"\{[\w.]+,[\w.]+,(\w+),(\w+),0,1,0\}", src)
    return (sorted(fields) == sorted((d, "hmx_ns1_zero") for d in DIAGS)
            and "if(t->diagonal){constuint16_t*d=col==k?t->right:hmx_ns1_zero;"
                "if(pair)hmx_ns1_b3_add(act,wgt,a,alo,d,hmx_ns1_zero,c);" in src)


def main():
    audit = Audit()
    src = c_text(PROBE / "hmx_mode53_ts2.h")
    run = compact(body(src, "run_mode53_ts2"))
    arm = compact(body(src, "ts2_arm"))
    chain = compact(body(src, "ts2_chain"))
    code = arm + chain
    audit.check(diagonal_ok(code), "all_six_diagonal_zero_wlo")
    for d, bits in zip(DIAGS, ("BETA_BITS", "1", "NEG_LR_BITS", "COEFF_A_BITS",
                                "COEFF_B_BITS", "COEFF_C_BITS")):
        val = "0x3C00u" if bits == "1" else "HMX_TS2_" + bits
        audit.check(f"hmx_ns1_fill_diag({d},{val});" in run, "constant_" + d)
        mutant = code.replace(f",{d},hmx_ns1_zero,0,1,0", f",{d},hmx_ns1_ident,0,1,0")
        audit.check(mutant != code and not diagonal_ok(mutant), "F1_" + d)
    mutant = code.replace("alo,d,hmx_ns1_zero,c", "alo,d,hmx_ns1_ident,c")
    audit.check(mutant != code and not diagonal_ok(mutant), "F1_weight_port")
    if not audit.fails:
        print("ts2_F1_mutations=DETECTED six descriptors and actual B3 weight port")
    for token in (
        "hmx_ns1_fill_diag(hmx_ns1_zero,0);",
        "ts2_arm(base,0,results,metadata,&cp,coverage);ts2_arm(base,1,results,metadata,&cb,coverage+1);",
        "hmx_ts2_init_results(results);", "memset(&momentum,0,sizeof(momentum));",
        "for(intstep=0;step<HMX_TS2_STEPS;++step)", "for(intit=0;it<5;++it)",
        "{hmx_ns1_ident,hmx_ns1_zero,hmx_ts2_nca_p,hmx_ts2_nca_l,0,0,1}",
        "{weight.h,weight.l,hmx_ts2_a2_p,hmx_ts2_a2_l,0,0,0}",
        "a=row==k?t->left:hmx_ns1_zero;alo=t->left_lo;",
        "ts2_slice(wh,t->right,col,k,1);", "ts2_slice(wl,t->right_lo,col,k,1);",
        "{x.h,x.l,x.h,x.l,1,0,0}", "{gram.h,gram.l,gram.h,gram.l,0,0,0}",
        "{x.h,x.l,poly.h,poly.l,0,0,0}", "momentum=next;x=momentum;", "x=next;", "weight=next;",
        "for(introw=0;row<64;row+=32){for(intcol=0;col<64;col+=32){hmx_ns1_clear_acc(c);",
        "for(intn=0;n<count;++n)", "for(intk=0;k<64;k+=32)",
        "}}if(pair)hmx_ns1_read_pair(", "elsehmx_ns1_read_actual(",
        "hmx_ts2_store_result_tile(out,high,row,col,coverage);",
        "if(pair)hmx_ts2_store_result_tile(out+HMX_TS2_L_BASE-HMX_TS2_H_BASE,low,row,col,coverage);",
    ):
        audit.check((run + code).count(token) == 1, token)
    audit.check(re.findall(r"ts2_chain\(base,pair,c,&(\w+),(\w+),(\d)", arm) == [
        ("next", "mom", "3"), ("gram", "g", "1"), ("square", "g2", "1"),
        ("poly", "bm", "2"), ("next", "ns", "2"), ("next", "update", "2")], "schedule")
    audit.check(run.count("hmx_c2_scalar_refill_guard(") == 4, "guard_refill")
    audit.check(chain.count("hmx_ns1_clear_acc(") == 1, "one_clear")
    return audit.report("ts2_source_semantics_audit")


if __name__ == "__main__":
    sys.exit(main())
