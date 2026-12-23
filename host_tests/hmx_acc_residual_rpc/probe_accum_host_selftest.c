// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 yuubinnkyoku
// CPU-only selftest for accum-1 contract and classification.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hmx_accum_host.h"

static int checks, fails;
static void ck(int cond, const char *tag) {
  ++checks;
  if (!cond) { ++fails; printf("FAIL %s\n", tag); }
}
static int meta[HMX_ACCUM_METADATA_LEN];
static int slots[HMX_ACCUM_RESULT_INTS];

static void base_meta(unsigned build) {
  int si, j, v, k;
  memset(meta, 0, sizeof(meta));
  meta[0]=(int)HMX_C2_MAGIC; meta[1]=HMX_C2_ARCH; meta[2]=HMX_C2_VTCM_BYTES;
  meta[7]=1; meta[8]=HMX_ACCUM_TRIALS;
  meta[HMX_ACCUM_META_BUILD_ID]=(int)build;
  meta[HMX_ACCUM_META_BUILD_ID2]=(int)build;
  meta[HMX_ACCUM_META_SCHEMA]=(int)HMX_ACCUM_SCHEMA;
  meta[HMX_ACCUM_META_SELECTOR]=(int)hmx_c2_pack_selector(HMX_ACCUM_MODE, HMX_ACCUM_Q);
  meta[HMX_ACCUM_META_ADDRESS_GATE]=0x1F;
  meta[HMX_ACCUM_META_VTCM_GUARD]=3; meta[HMX_ACCUM_META_L2_GUARD]=3;
  meta[HMX_ACCUM_META_UNTOUCHED]=1;
  meta[HMX_ACCUM_META_GUARD_ECHO_VTCM]=(int)HMX_ACCUM_EXPECT_ECHO;
  meta[HMX_ACCUM_META_GUARD_ECHO_L2]=(int)HMX_ACCUM_EXPECT_ECHO;
  meta[HMX_ACCUM_META_LOG0]=0x46543001; meta[HMX_ACCUM_META_LOG1]=0x46543002;
  meta[HMX_ACCUM_META_LOG2]=0x46543003; meta[HMX_ACCUM_META_LOG_LEN]=3;
  meta[HMX_ACCUM_META_BIAS_LOADS]=HMX_ACCUM_EXPECT_BIAS_LOADS;
  meta[HMX_ACCUM_META_RS_PAIR]=(int)HMX_ACCUM_EXPECT_RS_PAIR;
  meta[HMX_ACCUM_META_RS_PAIR32]=(int)HMX_ACCUM_EXPECT_RS_PAIR32;
  meta[HMX_ACCUM_META_BIAS_SETS]=(int)HMX_ACCUM_EXPECT_BIAS_SETS;
  meta[HMX_ACCUM_META_BIAS0_ADDR]=HMX_RS_BIAS0_OFFSET;
  meta[HMX_ACCUM_META_BIAS1_ADDR]=HMX_RS_BIAS1_OFFSET;
  meta[HMX_ACCUM_META_BIAS2_ADDR]=HMX_ACCUM_BIAS2_OFFSET;
  meta[HMX_ACCUM_META_BIAS3_ADDR]=HMX_ACCUM_BIAS3_OFFSET;
  meta[HMX_ACCUM_META_RESTORE_PRE]=(int)0x8B88609Fu;
  meta[HMX_ACCUM_META_RESTORE_POST]=(int)0x8B88609Fu;
  meta[HMX_ACCUM_META_RESTORE_WGT]=(int)0x8B88609Fu;
  meta[HMX_ACCUM_META_RESTORE_MATCH]=1;
  meta[HMX_ACCUM_META_TOTAL_SYNC]=HMX_ACCUM_EXPECT_TOTAL_SYNC;
  meta[HMX_ACCUM_META_SEED_COUNT]=8; meta[HMX_ACCUM_META_INIT_SYNC]=2;
  meta[HMX_ACCUM_META_STEP_COUNT]=16; meta[HMX_ACCUM_META_GATE_POINTS]=5;
  for (si=0;si<8;++si) {
    meta[HMX_ACCUM_META_SEED_BASE+si*4]= (int)(unsigned)HMX_ACCUM_SEEDS[si];
    meta[HMX_ACCUM_META_SEED_BASE+si*4+1]= (int)(unsigned)(HMX_ACCUM_SEEDS[si]>>32);
    meta[HMX_ACCUM_META_SEED_BASE+si*4+2]=(int)HMX_ACCUM_EXPECT_ECHO;
    meta[HMX_ACCUM_META_SEED_BASE+si*4+3]=(int)HMX_ACCUM_EXPECT_ECHO;
    for (j=0;j<16;++j) for (k=0;k<4;++k)
      meta[HMX_ACCUM_META_FNV_BASE+(si*16+j)*4+k]=(int)hmx_accum_step_fnv[si][j][k];
    for (v=0;v<2;++v) {
      int b=HMX_ACCUM_META_COUNT_BASE+(si*2+v)*16;
      meta[b+HMX_ACCUM_V_MMA]=HMX_ACCUM_EXPECT_MMA[v];
      meta[b+HMX_ACCUM_V_CVT]=HMX_ACCUM_EXPECT_CVT[v];
      meta[b+HMX_ACCUM_V_STORE]=HMX_ACCUM_EXPECT_STORE[v];
      meta[b+HMX_ACCUM_V_SYNC]=HMX_ACCUM_EXPECT_SYNC[v];
      meta[b+HMX_ACCUM_V_MX]=HMX_ACCUM_EXPECT_MX[v];
      meta[b+HMX_ACCUM_V_RECON_LOOPS]=HMX_ACCUM_EXPECT_RECON_LOOPS[v];
      meta[b+HMX_ACCUM_V_RECON_VECTORS]=HMX_ACCUM_EXPECT_RECON_VECTORS[v];
      meta[b+HMX_ACCUM_V_PRO_TILES]=HMX_ACCUM_EXPECT_PRO_TILES[v];
      meta[b+HMX_ACCUM_V_PRO_VECTORS]=HMX_ACCUM_EXPECT_PRO_VECTORS[v];
      meta[b+HMX_ACCUM_V_MID_TILES]=HMX_ACCUM_EXPECT_MID_TILES[v];
      meta[b+HMX_ACCUM_V_MID_VECTORS]=HMX_ACCUM_EXPECT_MID_VECTORS[v];
      meta[b+HMX_ACCUM_V_MMA_PLAIN]=HMX_ACCUM_EXPECT_MMA_PLAIN[v];
      meta[b+HMX_ACCUM_V_MMA_B3]=HMX_ACCUM_EXPECT_MMA_B3[v];
    }
  }
}

static void fill_base(void) {
  int si,v,j,c;
  for (si=0;si<8;++si) for (v=0;v<2;++v) for (j=0;j<16;++j) {
    int blk=(si*2+v)*16+j, rb=blk*3*1024, pb=blk*1024;
    for (c=0;c<1024;++c) {
      slots[rb+c]=0; slots[rb+1024+c]=0;
      slots[rb+2048+c]=(int)hmx_accum_baseline[pb+c];
      slots[HMX_ACCUM_RESULT_INTS64+rb+2048+c]=
          (int)((hmx_accum_baseline[pb+c]-0x0400u)&0xFFFFu);
    }
  }
}

static const char *label_now(void) {
  hmx_accum_contract_t c=hmx_accum_contract_check(meta,HMX_ACCUM_METADATA_LEN,
       HMX_ACCUM_Q,0x0C2A600Eu,&hmx_accum_step_fnv[0][0][0]);
  hmx_accum_observation_t o;
  if (!c.all_ok) return "B3_R2_ACC_CONTRACT_FAILED";
  hmx_accum_observe_host(slots,&o);
  return hmx_accum_class_from_observation(&c,&o);
}

int main(void) {
  const unsigned build=0x0C2A600Eu;
  hmx_accum_contract_t c;
  hmx_accum_observation_t o;
  int t[HMX_ACCUM_METADATA_LEN];
  int si,v,j,cidx;
  base_meta(build);
  c=hmx_accum_contract_check(meta,HMX_ACCUM_METADATA_LEN,6,build,
                             &hmx_accum_step_fnv[0][0][0]);
  ck(c.all_ok,"nominal_contract_pass");
  ck(HMX_ACCUM_RESULT_INTS==1572864 &&
     HMX_ACCUM_RESULT_INTS64==786432 && HMX_ACCUM_METADATA_LEN==896,
     "shape_1572864_896");
  ck(HMX_ACCUM_POLICY_SLOTS==262144,"logical_slots_262144");
  ck(HMX_ACCUM_EXPECT_TOTAL_SYNC==8658 && HMX_ACCUM_EXPECT_SYNC[1]==882,
     "sync_table");
  ck(HMX_ACCUM_EXPECT_BOUNDARY_TOTAL==131522,"boundary_total");
  ck(HMX_ACCUM_EXPECT_RS_PAIR==0x10010001u && HMX_ACCUM_RS_CVT2==0x1001u,
     "retain_second_convert_pair");
  ck(HMX_ACCUM_EXPECT_RS_PAIR32==0x30012001u &&
     HMX_ACCUM_RS_CVT3==0x2001u && HMX_ACCUM_RS_CVT4==0x3001u,
     "scale32_convert_pair");

#define MUT(idx,val,tag) do { memcpy(t,meta,sizeof(t)); t[(idx)]=(val); \
  c=hmx_accum_contract_check(t,HMX_ACCUM_METADATA_LEN,6,build,&hmx_accum_step_fnv[0][0][0]); \
  ck(!c.all_ok,tag); } while(0)
  MUT(HMX_ACCUM_META_TOTAL_SYNC,1425,"reject_total_sync");
  MUT(HMX_ACCUM_META_INIT_SYNC,1,"reject_init_sync");
  MUT(HMX_ACCUM_META_COUNT_BASE+3,199,"reject_plain_sync");
  MUT(HMX_ACCUM_META_COUNT_BASE+16+3,881,"reject_b3_sync");
  MUT(HMX_ACCUM_META_FNV_BASE,0,"reject_step_fnv");
  MUT(HMX_ACCUM_META_SEED_BASE+4,0,"reject_seed_id");
  MUT(HMX_ACCUM_META_VTCM_GUARD,0,"reject_guard");
  MUT(HMX_ACCUM_META_ADDRESS_GATE,0,"reject_address_gate");
  MUT(HMX_ACCUM_META_SCHEMA,0x0C2A500D,"reject_schema");
  MUT(HMX_ACCUM_META_SELECTOR,(int)hmx_c2_pack_selector(HMX_ACCUM_MODE,7),"reject_q7");

  fill_base();
  ck(strcmp(label_now(),"B3_R2_ACC_ROUNDING_DOMINATED")==0,"baseline_rounding_dominated");
  hmx_accum_observe_host(slots,&o);
  ck(o.out_of_set_cells==0 && o.g3a_fail_count==0 && !o.g3b_bad && !o.g3c_fail,
     "baseline_gates_clean");
  hmx_accum_observe_host_scale(slots, HMX_ACCUM_RESULT_INTS64, 32.0,
                               0x0400u, &o);
  ck(o.out_of_set_cells==0 && o.g3a_fail_count==0 && !o.g3b_bad && !o.g3c_fail,
     "baseline32_gates_clean");
  printf("accum_baseline_boundary_total=%d\n",o.boundary_total);
  ck(o.boundary_total==65761,"boundary_unique_65761");
  ck(o.boundary_b3_dev_total==0 && o.boundary_plain_dev_total==0,"baseline_boundary_dev0");
  printf("accum_baseline_max_abs_mean=%.12f seed=%d prefix=%d\n",
         o.max_abs_mean,o.max_abs_seed,o.max_abs_prefix);
  printf("accum_baseline_g3 pooled n1=%.12f n16=%.12f delta=%.12f\n",
         o.pooled_meanabs[0],o.pooled_meanabs[15],o.meanabs_delta_16_1);

  fill_base();
  si=0; v=1; j=0; cidx=3;
  slots[((si*2+v)*16+j)*3*1024+2048+cidx]=
      (int)(hmx_accum_allowed_high[(si*2+v)*16*1024+j*1024+cidx]+1);
  ck(strcmp(label_now(),"B3_R2_ACC_CELL_OUT_OF_SET")==0,"g2_out_of_set_label");

  {
    hmx_accum_observation_t g;
    memset(&g,0,sizeof(g)); g.g3a_fail_count=1; g.g3_growth=0;
    c.all_ok=1;
    ck(strcmp(hmx_accum_class_from_observation(&c,&g),"B3_R2_ACC_OUT_OF_BAND")==0,
       "g3_nonmonotonic_out_of_band");
    g.g3_growth=1;
    ck(strcmp(hmx_accum_class_from_observation(&c,&g),"B3_R2_ACC_ERROR_GROWTH_DETECTED")==0,
       "g3_growth_label");
    g.g3a_fail_count=0; g.g3b_bad=1; g.g3c_fail=1; g.g3_growth=1;
    ck(strcmp(hmx_accum_class_from_observation(&c,&g),"B3_R2_ACC_ERROR_GROWTH_DETECTED")==0,
       "g3b_c_growth_label");
    g.out_of_set_cells=1;
    ck(strcmp(hmx_accum_class_from_observation(&c,&g),"B3_R2_ACC_CELL_OUT_OF_SET")==0,
       "g2_precedes_g3");
    c.all_ok=0;
    ck(strcmp(hmx_accum_class_from_observation(&c,&g),"B3_R2_ACC_CONTRACT_FAILED")==0,
       "contract_precedes_all");
  }
  printf("accum_host_selftest_checks=%d fail=%d\n",checks,fails);
  if (fails) { printf("accum_host_selftest=FAIL\n"); return 1; }
  printf("accum_host_selftest=PASS\n"); return 0;
}
