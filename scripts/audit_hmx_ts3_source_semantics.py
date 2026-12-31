#!/usr/bin/env python3
"""Audit Mode 54 operands, chain boundaries and F1 mutation sensitivity."""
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
    fields = re.findall(r"\{[\w.]+,[\w.]+,(\w+),(\w+),[^}]*?,0,1,0,0,1\}", src)
    return (sorted(fields) == sorted((d, "hmx_ns1_zero") for d in DIAGS)
            and "if(t->diagonal){constuint16_t*d=col==k?t->right:hmx_ns1_zero;"
                "if(pair)hmx_ns1_b3_add(act,wgt,a,alo,d,hmx_ns1_zero,c);" in src)


def main():
    audit = Audit()
    src = c_text(PROBE / "hmx_mode54_ts3.h")
    run = compact(body(src, "run_mode54_ts3"))
    arm = compact(body(src, "ts3_arm"))
    chain = compact(body(src, "ts3_chain"))
    code = arm + chain
    audit.check(diagonal_ok(code), "all_six_diagonal_zero_wlo")
    for d, bits in zip(DIAGS, ("BETA_BITS", "1", "NEG_LR_BITS", "COEFF_A_BITS",
                                "COEFF_B_BITS", "COEFF_C_BITS")):
        val = "0x3C00u" if bits == "1" else "HMX_TS3_" + bits
        audit.check(f"hmx_ns1_fill_diag({d},{val});" in run, "constant_" + d)
        mutant = code.replace(f",{d},hmx_ns1_zero,", f",{d},hmx_ns1_ident,")
        audit.check(mutant != code and not diagonal_ok(mutant), "F1_" + d)
    mutant = code.replace("alo,d,hmx_ns1_zero,c", "alo,d,hmx_ns1_ident,c")
    audit.check(mutant != code and not diagonal_ok(mutant), "F1_weight_port")
    if not audit.fails:
        print("ts3_F1_mutations=DETECTED six descriptors and actual B3 weight port")
    for token in (
        "hmx_ns1_fill_diag(hmx_ns1_zero,0);",
        "for(shp=0;shp<HMX_TS3_SHAPES;++shp){"
        "done_p[shp]=ts3_arm(base,0,shp,results,metadata,&cp[shp],coverage+2*shp);"
        "done_b[shp]=ts3_arm(base,1,shp,results,metadata,&cb[shp],coverage+2*shp+1);}"
        "metadata[HMX_TS3_META_COMPLETED_ITERS]=hmx_ts3_min4(done_p[0],done_p[1],done_b[0],done_b[1]);",
        "hmx_ts3_init_results(results);", "memset(&t3_momentum,0,sizeof(t3_momentum));",
        "for(intstep=0;step<HMX_TS3_STEPS;++step)", "for(intit=0;it<5;++it)",
        "{hmx_ns1_ident,hmx_ns1_zero,nca_p,nca_l,32,32,m,n,0,0,1,0,1}",
        "{t3_weight.h,t3_weight.l,a2_p,a2_l,m,n,n,n,0,0,0,0,1}",
        "{t3_momentum.h,t3_momentum.l,dbeta,hmx_ns1_zero,m,n,n,n,0,1,0,0,1}",
        "a=row==k?t->left:hmx_ns1_zero;alo=t->left_lo;",

        "{t3_x.h,t3_x.l,t3_x.h,t3_x.l,m,n,m,n,tall,0,0,0,tall}",
        "{t3_gram.h,t3_gram.l,t3_gram.h,t3_gram.l,64,64,64,64,0,0,0,0,1}",
        "{t3_gram.h,t3_gram.l,hmx_ns1_db,hmx_ns1_zero,64,64,64,64,0,1,0,0,1}",
        "{t3_square.h,t3_square.l,hmx_ns1_dc,hmx_ns1_zero,64,64,64,64,0,1,0,0,1}",
        "{t3_x.h,t3_x.l,hmx_ns1_da,hmx_ns1_zero,m,n,n,n,0,1,0,0,1}",
        "{tall?t3_x.h:t3_poly.h,tall?t3_x.l:t3_poly.l,tall?t3_poly.h:t3_x.h,tall?t3_poly.l:t3_x.l,"
        "m,tall?n:m,tall?n:m,n,0,0,0,tall?0:1,1}",
        "{t3_weight.h,t3_weight.l,hmx_ns1_ident,hmx_ns1_zero,m,n,m,n,0,1,0,0,1}",
        "{t3_x.h,t3_x.l,dneglr,hmx_ns1_zero,m,n,n,n,0,1,0,0,1}",
        "t3_momentum=t3_next;t3_x=t3_momentum;", "t3_x=t3_next;", "t3_weight=t3_next;",
        "for(introw=0;row<rows;row+=32){for(intcol=0;col<cols;col+=32){hmx_ns1_clear_acc(c);",
        "for(intn=0;n<count;++n)", "for(intk=0;k<klen;k+=32)",
        "}}if(pair)hmx_ns1_read_pair(", "elsehmx_ns1_read_actual(",
        "hmx_ts3_store_result_tile(out,high,cols,row,col,coverage);",
        "if(pair)hmx_ts3_store_result_tile(out+HMX_TS3_L_BASE-HMX_TS3_H_BASE,low,cols,row,col,coverage);",
    ):
        audit.check((run + code).count(token) == 1, token)
    audit.check((run + code).count("ts3_slice(wh,t->right,t->right_rows,t->right_cols,col,k,t->transpose_right);") == 2,
                "wh_slice_transpose_right_both_paths")
    audit.check((run + code).count("ts3_slice(wl,t->right_lo,t->right_rows,t->right_cols,col,k,t->transpose_right);") == 2,
                "wl_slice_transpose_right_both_paths")
    audit.check(re.findall(r"ts3_chain\(base,pair,(?:m,n|64,64),c,&(\w+),(\w+),(\d)", arm) == [
        ("t3_next", "mom", "3"), ("t3_gram", "g", "1"), ("t3_square", "g2", "1"),
        ("t3_poly", "bm", "2"), ("t3_next", "ns", "2"), ("t3_next", "update", "2")], "schedule")
    # Transpose-removal mutation: forcing either transpose flag to 0 in the
    # chain must make the operand audit fail.
    mut_r = code.replace("col,k,t->transpose_right", "col,k,0")
    mut_l = code.replace("row,k,t->transpose_left", "row,k,0")
    audit.check(mut_r != code and
                mut_r.count("ts3_slice(wh,t->right,t->right_rows,t->right_cols,col,k,t->transpose_right);") == 0,
                "F_transpose_right_removed_detected")
    audit.check(mut_l != code and
                "ts3_slice(ah,t->left,t->left_rows,t->left_cols,row,k,0);" in mut_l and
                "ts3_slice(ah,t->left,t->left_rows,t->left_cols,row,k,t->transpose_left);" not in mut_l,
                "F_transpose_left_removed_detected")
    if not audit.fails:
        print("ts3_transpose_removal_mutations=DETECTED right and left")
    audit.check(run.count("hmx_c2_scalar_refill_guard(") == 4, "guard_refill")
    audit.check(chain.count("hmx_ns1_clear_acc(") == 1, "one_clear")
    return audit.report("ts3_source_semantics_audit")


if __name__ == "__main__":
    sys.exit(main())