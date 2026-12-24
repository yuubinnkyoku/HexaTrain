# ns-1 static note — HMX v81 ACC→f32 direct store (PRM/ISA check)

Date: 2026-12-24. **CPU/document-only static audit; no device run.**
This addresses §97 design reservation ② (f32 direct output) without
adding an ns-1 device arm.

## Sources

- Qualcomm Hexagon V81 HMX PRM 80-N2040-62 Rev. AA, as quoted and
  indexed in `docs/hmx-v81-prm-layout-e3c-diagnosis.md` §1.4–1.5
  (ACC 32 spatial × 32 output channel × 37-bit; PRM §2.2.3/Fig.9,
  §2.2.4/Fig.10, §2.3/Fig.16).
- `docs/hmx-v81-r2-acc-reuse-feasibility.md` §2.2–2.5 (convert reads
  ACC and writes the convert-state register; the write-convert-state
  instruction stores **FP16 data in convert state**, PRM p.17;
  store reads convert state, does not modify it; store maps 32x32
  convert state through `store_u16(s,o)=(s>>1)*64+o*2+(s&1)`).

## Result

The documented HMX v81 path is:

```text
37-bit ACC(s,o) --cvt.hf = acc(Rs)--> FP16 convert state
                 --store--> pair-interleaved VTCM, 16-bit elements
```

The convert instruction produces the FP16 convert state; the only
store described in the PRM audit reads that FP16 convert state.
The reviewed PRM/ISA material gives **no ACC-to-f32 (32-bit) direct
store instruction**, no `mxmem(...)=acc` form, and no 32-bit store
variant of the convert-state store. Thus **a direct f32 readout of the
37-bit ACC is not available through the documented HMX v81 convert/store
path**. Any f32 output would need a different ISA path or a new static
audit/devices result; it remains a future arm candidate only.

ns-1 therefore uses the registered f16 sign-split conversion and
records the limitation. This static finding does not change ns-1's
band or terminal rules.
