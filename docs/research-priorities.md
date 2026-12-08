# HexaTrain 技術候補・優先順位

> **研究内容の最終更新: 2026-12-08 JST**
>
> この文書は研究上の現在地と優先順位を管理する。単なる docs / refactor commit では更新せず、baseline・研究結果・研究優先順位が変わったときに更新する。
>
> **2026-10-04 更新**: `headwise_g1_sigmoid` を **current research baseline** へ昇格（`PROMOTE_WITH_RUNTIME_FOLLOWUP`）。legacy control（`attention_gate=none` / 758,528 params / `NPRTCKPTV4`）は historical anchor として保持し、**production / default behavior は変更していない**。詳細は「学習baseline」節と [headwise-g1-gated-attention.md](headwise-g1-gated-attention.md) の `## Baseline promotion`。
>
> **2026-10-20 研究候補追記**: [Muse Glimmer 30B技術レポート](https://arxiv.org/abs/2610.24628)を踏まえ、同一runのcheckpoint平均化をP1候補へ、Dense対MoEのメモリ制約付き比較・MQA・蒸留・推論重みの精度配分・DFlashを既存の研究課題へ統合。**新規の実機検証結果やbaseline変更を意味しない**。
>
> **2026-10-28 研究候補追記**: [Liquid AI LFM3発表](https://www.liquid.ai/blog/lfm3)を踏まえ、短畳み込みとAttentionの混成をP1 feasibility / P2実験候補へ、実機を使った探索を既存P1構造探索へ統合。G1 / Partial RoPE / Sandwich Norm / Local-Globalの位置づけを整理。**新規実装・実機測定・baseline変更・学習実行は行っていない**。
>
> **2026-10-30 研究候補追記**: [Stacking Your Transformers（NeurIPS 2024）](https://arxiv.org/abs/2405.15319)を踏まえ、**Progressive Depth Growth / Layer Stacking**をPhase 8へP1 host診断→P2実機比較の候補として追加。SNS上のQwen3.5-9B/27B重み継承説は独立未検証の着想と区別する。**実装・実機測定・baseline変更・学習実行は行っていない**。
>
> **2026-10-30 研究候補追記**: [Cartesia「From Tokens to Bytes」第1部](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)・[第2部](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)を踏まえ、文脈依存の学習型バイト分割 **H-Net** をText RepresentationのP2候補へ追加。まず小規模CPU検証と公平なbyte基準比較を行い、HTP移植は条件付きとする。**今回の変更は研究計画のみで、実装・実機測定・baseline変更・学習実行は行っていない**。
>
> **2026-11-08 研究候補追記**: [Thinking Machines Lab「Introducing Inkling 2 Small」](https://thinkingmachines.ai/news/inkling-2-small/)を踏まえ、段階的なデータ選別・終盤の高品質データ配分を既存Phase 13のP1成立性調査へ、NVFP4の数値配置を既存Phase 12のP2検証へ、外部教師の学習軌跡選別をP2〜P3へ統合。長時間の自動研究は研究方針（Phase 16）と開発基盤（`engineering-backlog.md` E2）に切り分ける。**NOW枠の追加、実装・実機測定、baseline/defaultの変更は行っていない**。
>
> **2026-11-13 研究候補追記**: [Thinking Machines Lab「End-to-End 4-Bit Training」](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)を踏まえ、公表されたNVFP4詳細recipe（forwardのみNVFP4・backwardはMXFP8再量子化＋確率的丸め・末尾層のMXFP8保持・RHT＋S2F6の通信量子化）をPhase 12のP2検証に統合し、ブロックスケールの転置不整合と丸めbiasをop単位検証の測定軸へ加える。**NOW枠の追加、実装・実機測定、baseline/defaultの変更は行っていない**。
>
> **2026-11-14 研究候補追記**: Hexagon HTP上の外部LLM実装（llama.cpp QNN-HTP / Hexagon backend、MobiInfer-Android、llm.npu、llama.cpp-npu、snapdragon-npu-llm）を調査し、VTCM獲得改善・persistent graph / multi-graph共存を評価engine高速化とthroughput laneの参照へ、HTP0+HTP1 dual-session分割とshared buffer同期をPhase 9 graph partition / persistent APP buffersの実測比較へ、同一実機のllama.cpp INT4+INT8 accumulation kernelをPhase 12低bit検証の外部parity対照へ、MobiInferのGated Delta Net HTP実装をPhase 14 GDN候補のfeasibility証拠へ、cDSP 32bit VA / single-session制約をD8/C2・graph共存の設計資料へ、それぞれ参照として統合。推論専用技術（DSpark・DSA・DiT）とMoE専門家ストリーミングは対象外とする。**NOW枠の追加、実装・実機測定、baseline/defaultの変更は行っていない**。
>
> **2026-11-30 研究候補追記**: [One Token, Many Lessons: Sliding-Window Attention within Gated Delta Networks（SWGDN、arXiv 2611.33257、2026-11-24公開）](https://arxiv.org/abs/2611.33257)を踏まえ、Delta-Rule線形attentionのShort Convをsliding-window attentionによる内容依存の局所集約へ置換するSWGDN改変（状態更新式・chunkwise並列アルゴリズムは不変で既存線形attentionカーネルをそのまま再利用可、GDN2とKDAの双方でbaseline超えと報告）をPhase 14 GDN候補の比較variantへ統合。340M・RULER 1K級の公開結果はHexaTrainのT32条件へ外挿せず、既存P1手順（CPU oracle・QNN/HVX/CPU別のgraphと費用測定）のままで評価する。**NOW枠の追加、実装・実機測定、baseline/defaultの変更は行っていない**。
>
> **2026-12-08 研究候補追記**: [Pixel（Summer110622/Pixel、tokenizer-free RGB言語モデリング研究フレームワーク）](https://github.com/Summer110622/Pixel)を踏まえ、UTF-8 byte列を3-byte RGBユニットへ固定束化して`pixel_values`から直接学習する表現を、Text Representation（byte-BPE vs raw byte / GBST / BLT / H-Net）の比較資料へ参照として統合。同一条件のmatched比較（118k級Transformer・3 seed・元UTF-8 byteあたりbits基準）ではRGB triplet予測は0.752 bits/byteと、next-byte 0.222・BPE 0.210に大きく劣後しており、3-byte固定束化がper-byte品質を損なう外部の負の結果として記録する。448模板文・118k paramsの玩具スケールでありHexaTrainのT32/V1024条件へは外挿しない。同repoのLean/Mathlib容量証明はカーディナリティ（24N bits）のみで意味圧縮・学習品質・スケーリングを含まない。**NOW枠の追加、実装・実機測定、baseline/defaultの変更は行っていない**。
>
> 開発基盤・コード構造の改善候補は [`engineering-backlog.md`](engineering-backlog.md) で別管理する。特定のHEADをこの文書全体の固定anchorにはせず、各研究結果は対応する実験文書・evidenceを参照する。
>
> **Limite注記:** 2026-09-22時点ではLimite 1B - Violettoの正式Technical Report本文は未公開。Limite関連の優先順位は、公式release / Hugging Face config・model card / Value Model文書 / 公式vLLM実装 / Paradigma speedrun回顧で確認できる範囲に限定し、未公開のtraining recipeは推測しない。
>

## 方針

1か月前と最も大きく変わったのは、研究の中心が「**学習演算をQNN HTP graphへ載せる**」だけではなく、**QNN HTP・HVX・必要最小限のCPUを、演算の数値特性とデータ移動コストに応じて配置する**段階へ進んだことである。

Forward / Loss / Backward / Adamは引き続きQNN opを明示的に構築する。一方、MuonのNewton–SchulzではQNN HTP MatMulの内部精度がボトルネックになり、同じ数学をHVX FP32で実装するとCPU oracleに極めて近い精度で成立した。したがって「すべてをQNN graphへ押し込む」こと自体を目的にしない。

最終的には次の7層を共同最適化する。

1. **Model Architecture** 
   - D / FFN / L / H
   - Query head / KV head / head dimension
   - Attention / recurrent operator / layer layout
   - tied embedding / memory layer / sparse structure
2. **Text Representation** 
   - byte-BPEを現行基準とし、raw byte / GBST / BLT / H-Net等を比較
   - vocabulary sizeではなく、元UTF-8 byteあたりの品質・時間で比較
3. **Gradient / Optimizer** 
   - Exact BP / segmented BP / ZO / hybrid BP+ZO
   - Adam / Muon+Aux Adam / quantized / stateless / low-rank
4. **Training Graph / Memory** 
   - algebraically equivalent graph / kernel
   - graph partition / fusion / KEEP / spill / RECOMPUTE
5. **Precision / Representation** 
   - storage dtype と compute dtype を分離
   - tensor/opごとのFP / INT8 / INT4 / INT2
   - scale granularity / outlier transform / rounding
6. **Backend Placement** 
   - QNN HTP / HVX / CPUのどこで演算するか
   - FastRPC境界、pack/unpack、shared buffer、worker数、power voteも探索対象
   - 「QNNで実行できるか」だけでなく「要求精度を満たす最速経路か」で決める
7. **Hardware Objective** 
   - validation / development / frozen-final bpb
   - ms/update / original UTF-8 bytes/s
   - Forward / Backward / Optimizer / RPC / kernel時間
   - peak RAM / tensor bytes moved
   - graph create/finalize時間
   - thermal / energy
   - QNN/HVX failure / non-finite / fallback
   - CPU oracleとの差

## 2026-09-26 現在地

### 学習baseline

用語を固定する。以降 docs で「baseline」は曖昧にせず、次のように呼ぶ。

| 名称 | `attention_gate` | 位置づけ |
|---|---|---|
| **legacy control / ungated control** | `none` | historical anchor / regression reference。**削除しない**（実装・`NPRTCKPTV4`・ungated regression test・ungated generation/eval 互換を維持） |
| **current research baseline** | `headwise_g1_sigmoid` | 2026-10-04 昇格。**以後の architecture candidate を比較する parent** |

既存 script / API の識別子（`ARM_IDENTITY["control"]`、runner の `-Arm Control`、
成果物 directory `control/`、`attention_gate=none`）は**rename しない**。既に公開済みの
evidence の追跡性を壊すため。

- **current research baseline = `headwise_g1_sigmoid`（V1024/T32/D64/FFN128/L19/H2 + head-wise
  sigmoid gate、760,960 parameters、NPRTCKPTV5）。** 昇格判定は
  `PROMOTE_WITH_RUNTIME_FOLLOWUP`。詳細は [headwise-g1-gated-attention.md](headwise-g1-gated-attention.md) の
  `## Baseline promotion`、一次 evidence は [g1-1p5x-multiseed-3000.md](g1-1p5x-multiseed-3000.md) と
  [g1-1p5x-baseline-promotion-cost.md](g1-1p5x-baseline-promotion-cost.md)。
- **legacy control = `attention_gate=none`、758,528 parameters、NPRTCKPTV4。** 引き続き保持する。
- tokenizerは決定的**Byte-BPE V=1024**。tokenizer / cache / checkpoint / evaluationのidentityをSHA-256等で結び、互換しないartifactはfail-closedで拒否する。
- Adamは`LR=0.0022`をstep 4000まで維持し、step 8000で`0.0001`へlinear decayする **S4000** を独立した安定controlとして保持する。
- untouched final sampleは既存のread-once結果を研究候補の選別へ逆流させない。新候補はVal/Devで比較する。
- parameter identity / shape / optimizer role / fan-in・fan-out semanticsは`transformer_parameter_metadata`へ集約され、Muon / Aux Adamの分割をname substringへ依存しないSSOTとして扱える。

**今回の昇格で変えないもの:** production / default behavior。script の
`-AttentionGate` 既定値、Kotlin 呼び出し側の既定値、device runner の既定値、
checkpoint format policy はすべて `none` のまま維持する。昇格の意味は
「**以後の architecture research で比較対象となる parent baseline を G1 へ変更**」のみである。

### Muon — 「候補」から正式baselineへ

- Matrix 114個 / 622,592 parametersを**Original Muon**、残り135,936 parametersを**Auxiliary Adam**へ分けるmixed optimizerを実装済み。checkpointは**NPRTCKPTV4**。
- Forward / Backwardは**QNN HTP**、Original Muonは**Hexagon HVX FP32 / 8 workers**、Aux AdamはCPUというheterogeneous training構成で8,000 stepを完走済み。
- 8,000-step × 2 seedのBalanced bpbは、Adam S4000平均`2.409512`に対してHVX Muon平均`2.343970`、差は**-0.065542 bpb**。両seedでVal / Devとも改善。
- HVX Muon側はRPC failure / fallback / non-finite=`0 / 0 / 0`。同一backendでのuninterrupted vs resumeはbitwise一致。
- seed 2のfresh 8,000-step wallは約`10,552.95 s ≈ 2.93 h`、2 seedの平均は約**1.313 s/update**。過去Adam S4000 tailとの単純なend-to-end実測比較は約3.66xだが、runner世代等が異なるためoptimizer primitive単体の倍率とはみなさない。
- **QNN HTP-native Muonは引き続きBLOCKED**。Newton–Schulz反復でQNN HTP MatMulの誤差が増幅し、NS5でrelative L2が約`5.2e-2`まで拡大する。Original Muonの品質baselineはHVX FP32経路とする。
- 単一stepではHVX FP32 MuonはCPU oracleへmaxAbs約`1.49e-8`、relative L2約`4.4e-8`で一致する一方、複数stepではFP32/CPU-doubleの軌道差が増える。長期near-bitwise parityは要件にしない。

### MiMo-V2.6を受けて新しく見えるoptimizer課題

MiMo-V2.6は、AdamW事前学習から大batch RLへ直行せず、**mid-trainingでhidden weight matrixをMuownへ移行してから大規模RLへ接続**する設計を採用した。Technical Reportでは、大batch化に伴うAdamWの最適化効率低下を問題として挙げ、Muon系のmatrix-aware updateを選びつつ、Muownのrow-norm controlでspectral-norm driftとweight-decay感度を抑える。

HexaTrainではこの第一問はすでに決着した。既存HVX Original-Muon checkpointの2 seed監査で、

- `corr(max row norm, spectral norm)` mean ≈ **0.99**
- max semantic row normはstep 250→8000でmedian **約2.4倍**
- spectral normはmedian **約2.7倍**
- mean angular updateは後半に大きく縮小

し、**Muownが狙うrow-geometry driftが現行baselineでも明確に存在する**ことを確認した。詳細は [muon-row-geometry-audit.md](muon-row-geometry-audit.md) を正とする。

したがって次の問いは、

1. **Muownでrow magnitudeを分離制御すると、bpb・後半の改善速度・学習率頑健性が改善するか**
2. **Original Muon + weight decayだけで同じdriftをどこまで抑えられるか**
3. Q/K/Vをhead単位に分ける**Muon Split / per-head orthogonalization**で、H2のhead間update-scale差を減らせるか
4. effective batchを増やしたとき、Adam / Original Muon / Muownのどれが**同一original-byte budgetあたりの品質**を維持するか

である。

Muon導入そのものは終了した研究課題であり、以後は**optimizer geometryの分解実験**へ進む。

### Limite 1B - Violettoから見えるarchitecture課題

2026-09-22時点でLimite 1B - Violettoの正式Technical Report本文は未公開で、pretraining optimizer / exact data mixture / SFT・RL actor recipe等は確定できない。一方、公式release、Hugging Faceのconfig / model card、Value Modelの`MODEL_DETAILS.md`、公式vLLM実装から、**network structureについてはかなり高い解像度で確認できる**。

Violettoで確認できる主要要素は、

- 48-layer / hidden 1280 / 10 query heads / 2 KV headsのGQA
- local sliding-window attentionと周期的full/global attention
- RoPE + QK RMS normalization
- per-head attention output gate
- **XSA (Exclusive Self Attention)**
- token-dependent **Value Embedding**
- 限定layerでの**MUDD dynamic dense residual mixing**
- learned residual / branch scales
- SwiGLU
- tied input/output embedding
- 131k context

である。

ただしHexaTrainは現在**T32 / D64 / L19 / H2 / 758k**であり、Violettoの形を縮小コピーするのは目的ではない。重要なのは、Paradigmaが1B級モデルでも採っている「**小さい追加parameterで情報経路を制御する**」「**長文脈コストをlocal/globalで分ける**」「**projection/layoutを融合して実行効率を稼ぐ**」という設計原理である。

HexaTrainへ直近で落とし込む問いは次の5つ。

1. ~~既存G1 gateの改善がstep 2000以降も残るか~~【multi-seed lane で完了。残留・反転の記述は
   [g1-1p5x-multiseed-3000.md](g1-1p5x-multiseed-3000.md) の combined interpretation を参照】
   残る具体問いは **reduced-channel gate**（Limite型の reduced gate channels）のみで、
   これは G1 を parent とする candidate として扱う
2. XSAをlearnable strengthかつzero-initで加えたとき、T32でもattentionの自己成分依存を減らしてbpbが改善するか
3. Value Embeddingを直接増設する前に、既存Vを再利用する**Value Residual**で同じ方向の効果を安く得られるか
4. MUDDのような重いdense residual mixingへ行く前に、learned residual scale / branch scaleで深さ19の情報流を改善できるか
5. Q/K/Vを別MatMul + selector/scatterで扱う現行graphを、**packed QKV + reshape/slice/concat**へ寄せて品質を変えずにwall timeを削れるか

また、Paradigmaのpretraining speedrun系で使われたsingle-head multi-token supervision、終盤RRE/Anderson extrapolationはVioletto本体の確定仕様と同一視しないが、Limiteの設計系譜としてHexaTrainの低コスト候補へ加える。ReLU²はmatched A/Bで否定済みのため候補から除外する（`docs/relu2-experiment.md`）。

### GLM-5 / GLM-5.3-Flashから見えるsequence・residual・optimizer課題

GLM-5.3-Flashの公開model card / configでは、**34 KDA + 11 KPool-DSA、4-stream mHC、288 routed + 1 shared expert、top-8 routing、1-layer MTP**という構成が確認できる。Flashは新規baseから事前学習されたモデルであり、GLM-5.3本体の単純な圧縮版ではない。一方、Flash固有のoptimizer・学習率・batch・data mixture等は公開されていないため、GLM-5のMuon Splitやpost-training recipeをFlash採用済みとして扱わない。

HexaTrainへの重要な示唆は、KDA / DSA / mHC / MoEをそのまま縮小コピーすることではない。現行は**T32 / D64 / L19 / H2**であり、T² Attention costよりprojection / FFN / graph固定費の比率がまだ大きい。したがって、

- KDA / Gated DeltaNetは、まずFull/Skip Attentionで不要layerを特定した後に**SimpleGDN型のweight-preserving変換**として試す
- KDA本体はT64/T128/T256へcontextを伸ばし、recurrent stateの利点を測れる段階で昇格
- DSA / KPool / IndexCacheはT32では実装しない。代わりに既存attention mapから**4-token pooled-index oracle**を作り、poolingで重要領域を失わないかを実装前に測る
- 4-stream mHCは後回しにし、**learned residual scale → Value Residual → 2-stream constrained residual mixing → full mHC**の順で寄与を分離
- GLM-5のMuon SplitはMLA系up-projectionでの結果であり、現行H2 MHAへ効果を直接外挿しない。まず**checkpoint-only head診断 + deterministic 1-step replay → CPU reference**で分割する意味があるか判定する
- MTPはfuture tokenを同じsoft targetへ混ぜるだけでなく、**horizonを区別する小さいadapter/head**を先に試す。ただしlow-rank horizon adapterはGLMの既存手法そのものではなく、HexaTrain独自の縮約仮説として扱う
- Dense checkpointから新sequence operatorへ移るときは、既存weightを最大限再利用する**low-disruption architecture migration**を標準protocolにする。初期forwardが数学的に同一な移行と、weightは再利用するが関数が変わる移行を区別する

という順序が妥当。

この資料群から得るべき中心原理は、巨大モデルの部品表ではなく、**既存の学習済み表現を壊さずに新しい計算経路へ段階的に移行すること**である。

### HySparse2から見えるKV共有 / Sparse Attention課題

2026-09-22公開の[HySparse2](https://arxiv.org/abs/2609.26368)は、long-horizon / multi-turn agent workloadを主対象に、**二段のKV共有**を導入している。

- **KV Bridging**: YOCO型self-decoder / cross-decoder構造で、cross-decoderのfull-attention K/Vをself-decoder側hidden stateから構成し、prefillをself-decoder完了時点でexitできるようにする
- **KV Reuse**: 1つのfull-attention layerが作ったK/Vとselection indexを、後続sparse layerが共有する
- **token-level selection**: block単位ではなくtoken単位でglobal tokenを選ぶ
- **forced local window**: 別SWA branchを持たず、recent tokenをsparse selectionへ強制的に含めてlocal/globalを同一KV cacheへ載せる

80B-A3B設定では1M token時のprefill FLOPsをHybrid SWA比5.02x、HySparse比2.92x削減し、KV cacheは2.69 GBと報告されている。ただし比較ではHybrid SWA / HySparseがQ/KV=64/4のGQA、HySparse2が64/1のMQAでhead dimensionも異なる。したがって、**KV cache削減量をcross-layer sharing単独の効果とはみなさない**。HexaTrainではMQA、layer sharing、token sparsityを分離して測る。

現行HexaTrainとの距離は大きい。

- training / FORWARD_ONLY graphは各layerが独立したWq/Wk/Wvを持ち、attention score / probabilityは[T,T]
- current prepared generationはruntime / finalized graph / parameterを再利用するが、**per-layer KV cacheは保持せず、生成tokenごとにrolling T32全体を19層再計算**する
- cross-layer KV reuseをtrainingへ入れると、複数の下流layerから同じsource K/Vへgradientが戻るため、現行の手書きbackwardにはcross-layer gradient accumulationが必要になる
- T32ではsparse indexer / mask / gather / layoutの固定費を回収しにくい

したがって、HySparse2を一括移植しない。順序を分ける。

1. **Hq2/Hkv1 MQA**を独立A/Bし、K/V projectionとparameter readを削れるか確認
2. 現行のhead-wise attention probability出力を使い、**Cross-Layer Top-k Reuse診断**を実装前に行う
3. Full AttentionのTを段階的に増やし、T^2 costが実ボトルネックになる地点をV81で測る
4. token / block / recent+global selectionをhost-side oracle simulatorで比較
5. QAIRT 2.48.40上でTopK / index selection / gather相当 + small MatMulのmicrobenchmarkを行い、演算可能性ではなく実wall timeで判定
6. generationではHySparse2型圧縮より先に**標準的なincremental KV-cache decode**を成立させる
7. その後に1 full + 1 sparseの最小blockでKV/index reuseを試し、複数sparse layer / KV Bridgingへ拡張する

HySparse2から前倒しするのは**本格sparse attentionではなく、MQAとreuse可能性の診断**である。

### DeepSeek-V4.1-Flashから見えるoptimizer・memory・inference課題

DeepSeek-V4.1-Flashは、CSA2 / CED / Engram / Single-Pass mHC / DSpark / low-bit KVだけでなく、**parameterの意味に応じてoptimizerを分ける設計**まで公開している。HexaTrainにとって重要なのは552B級の構成を縮小コピーすることではなく、既存の758k baselineへ独立factorとして落とせる部分を切り出すことである。

確認できる重要点は、

- 主要なlinear weight matrixはMuon、RMSNorm等の非行列parameterはAdamW
- token embedding / prediction head / Engram embeddingは**momentum + Sinkhorn-balanced update**
- Query / Keyには**head-wise Muon**を使い、headごとにpreconditionerを分ける
- CSA2は**Full / Reindex / Reuse**に分かれ、KV共有とindex共有を分離できる
- hierarchical sparse indexerでは、浅いFull層の候補集合を後続Reindex層へ渡して全context走査を繰り返さない
- mHCはSingle-Pass化し、mixing coefficientの依存を1 blockずらしてmemory trafficとkernel passを減らす
- Engramは条件付きN-gram lookupをearly layerへ挿入し、計算量より静的memory容量を増やす軸を持つ
- V4.1 backbone pre-trainingではMTPを外し、**DSparkをbackbone事前学習後に別学習**する
- FP4 KVは「4bitで演算する」ことより、**low-bitで保存してattention前にdequantizeするstorage/compute分離**が重要

という点である。

現行HexaTrainでは、`token_embedding` 65,536 parameters + `output_projection` 65,536 parameters = **131,072 parameters**がAux Adamであり、Aux Adam総数135,936の**約96.42%**を占める。したがってV4.1型Sinkhorn updateは、巨大モデル専用のstate削減ではなく、HexaTrainでもoptimizer-state / memory trafficを直接減らせる候補である。FP32でAdamの`m+v` 2本をmomentum 1本へ置き換えるだけなら、この2行列で約**512 KiB**のstate削減余地がある。

また現行H2ではWq/Wkをsemantic headごとに`64x32`へ分けられるため、V4.1型head-wise Muonの最小実験を作りやすい。GLM-5由来のMuon Split診断とは区別し、**Wq/Wkのみをhead-wise化するV4.1-faithful arm**と、Wq/Wk/Wvを分ける探索armを分離する。

一方でCED / CSA2本実装 / FP4 KV / DSparkは、通常のincremental KV cacheが未実装の現状では順番が逆である。推論系の依存関係は、

`incremental KV cache → MQA / low-bit KV → cross-layer KV/index reuse → CSA2 / CED → DSpark`

とする。

### Muse Glimmer 30Bから見えるmemory制約付き設計・学習終盤の課題（2026-10-20）

Metaの[Muse Glimmer 30B Technical Report](https://arxiv.org/abs/2610.24628)（2026-10公開）は、約29.6Bの**端末推論向け**Denseモデルであり、HexaTrainの**端末内でのscratch training**とは目的が異なる。直接の縮小移植や精度・速度倍率の外挿はしない。

- **同一推論メモリ上限でDenseとMoEを比較**。32GB枠・事前学習計算予算に対するarchitecture ladderでは、Denseが1:8 / 1:16 sparse MoEより約2〜2.5倍高い計算効率と報告（§2.3 / Fig.1）。これはMetaの大規模GPU上の推定結果であり、T32/D64のHTPへ倍率を転用しない。HexaTrainでは当面Dense shape searchを先行し、parameter数だけでなく**training RAM・推論RAM・wall time・bpb**の制約を併記する。
- **GQA Q32/KV2・Local×3→Global×1・LocalのみRoPE、Globalは位置埋め込みなし（NoPE）**（§2）。MQAのP1実験を後押しするが、Metaがglobal層で試した簡易MLAはRULERなどでGQAに劣った。T32では2048幅の局所窓に効果がないため、Local/Global混合と位置情報の層別化はT拡大後のP3のまま。
- **学習終盤のsame-run checkpoint averaging**（§4.2）。最終5%で200 stepごとに保存して方法を比較し、最終的に「最後の1個＋過去600 step刻み3個」の単純重み平均を採用。単独最終checkpointに対して報告したperplexity評価すべてで改善。HexaTrainでは**異なるseed/runのmergeとは分離**し、既存の同一run snapshotから評価専用のweight soupを作る低コストpilotをP1 Candidate Poolへ。
- **Muse Spark上位256 logitsによる蒸留**（§4.2）。学習の95%をKL、最後の5%を正解tokenのCEに切り替え、top-k教師分布の打切り偏りを回避する。HexaTrainのV1024と教師のV202048ではtoken identityが一致しないため、**同一語彙の教師を用意する等の整合手段がない限りlogitを直接比較しない**。外部教師を使う研究は単体scratch trainingと独立のP2 track。
- **推論用の役割別量子化**（§7.1）。Q4_K/Q5_K/Q6_Kを重み群ごとに割当て、校正KL悪化と節約byteの関係を探索。EvoPressの15課題平均正答率75.6%はBF16の75.7%に近いが、**post-training量子化の結果であり、HTPでの学習演算精度を保証しない**。まず役割別のoffline fake-quant感度を測り、その後V81の実wallと互換性を見る。
- **DFlashによる先読み生成**（§7.2）は通常の逐次生成・KV-cache成立後のP3に置く。Gated Attention採用は既存G1の独立再検証や、ReLU²の棄却の取り消しを正当化しない。

### LFM3から見える短畳み込み・実機探索課題（2026-10-28）

[LFM3公式発表](https://www.liquid.ai/blog/lfm3)によると、LFM3-1.7Bは24層中 **gated short convolution 13層 / sliding-window attention（window=256）5層 / global attention 6層** の三種混成。短畳み込みのkernel幅は7（LFM2は3）。Global Attentionはheadの高周波側半分だけにRoPE、SWAにはFull RoPEを適用する。Head-wise sigmoid gateとblock入出力のSandwich Normも採用。22T tokensの事前学習や終盤3.5Tの高品質データ段階も同時に変更しているため、公開ベンチマークから**構造単独の品質改善**は断定しない。

**HexaTrain（V1024/T32/D64/FFN128/L19/H2 + G1 research baseline）への判断**:

- **短畳み込みだけを新規の独立候補にする**。softmax/T²演算を省ける一方で、追加の線形変換・畳み込み・ゲート・backwardとgraph固定費が発生する。**T32で高速・省parameterとは予測しない**。kernel3/7・1/2/4層だけの置換と、Full/Skip Attentionを比較する。
- **G1は既存の成果と重複**。LFM3型head-wise sigmoid gateはattention head出力をoutput projection前で制御する点が現行G1に近い。G1の昇格やidentity-init / fixed-halfの既存負例を巻き戻さず、LFM3全体の成績をゲート単独の効果として数えない。
- **Partial RoPE / Sandwich Normは既存課題に統合**。Globalで半分RoPE・LocalでFull RoPEという層別化はT拡大後。Sandwich Normは現行LayerNorm対RMSNormの分離検証後に、branch出力側の追加normとしてP2で検討する。いずれも畳み込みと同時に変えない。
- **Local/Global混成はP3維持**。T32ではwindow=256のSWAとGlobalが同じ過去範囲を見る。13/5/6の比率をそのまま縮小コピーしない。
- **hardware-in-the-loopは探索手法として取り込む**。Liquid AIはQualcomm Hexagon NPUを含む14 device/backend組合せを構造探索に使用したが、公開した優位性は主に**推論**。HexaTrainではForward / Backward / Optimizer / FastRPC・tensor転送 / graph準備の**学習全体の実測**を評価し、推論の倍率を転用しない。
- 128K語彙・256K context・マルチモーダル化・大規模agentic RLは現行scratch LMの直接候補にしない。終盤のデータ配合は既存Data Mix研究の独立因子とする。

**実験ゲート**: 既存6031 / G1 formal backwardの検証とは独立して、まずCPUでcausal convolutionのforward/backward・finite difference・padding/境界条件を数値照合する。QAIRT上の対応op / HTP・HVX代替を調べ、単体microbenchmarkで実wall・parity・転送量を判定。その後のみP2の短期matched A/Bへ進む。既存G1 checkpoint・negative control・正式証拠を上書きせず、QNN failure・fallback・nonfiniteではfail closedとする。長期runは未承認。

### Inkling 2 Smallから見えるデータ配分・低精度化・自動研究の課題（2026-11-08）

[Thinking Machines Labの発表](https://thinkingmachines.ai/news/inkling-2-small/)によると、594B総量/17B有効のMoEをH1（8.4T、広い事前学習）→H2（3.8T、新規かつ高品質）→H3（約320B、推論/agent軌跡と事前学習データの再投入）→H4（約34B、選別済み軌跡）で学習し、続いて統合RLを実施した。H3/H4の軌跡は過去の教師モデル等から生成し、正確性と振る舞いに基づき選別したもの。**H4の単独効果を示す比較ではなく、端末の小型scratch LMへ品質改善率を外挿しない**。

- **前倒しするのは学習データの選別手順の検証**: Nicopediaの既存train内で、一様抽出・終盤の選別例重点配分・選別例＋一様再投入を、同一元UTF-8 byte budgetと同一学習recipeで比較する。選別は評価データのlossやfinal結果で行わず、重複・破損・文章のまとまり等を学習データだけで判定する。
- **低精度化は形式と数値契約を分ける**: NVFP4はGB300上の事前学習実績であり、HTP V81の対応や精度を保証しない。既存Muon Newton–SchulzのHTP内部誤差を踏まえ、量子化保存・通常MatMul・活性化の個別検証から始め、HVX FP32 Original Muonは正式対照として維持する。
- **自動研究は制御面を研究テーマにする**: 正答率だけでなく失敗の分類、独立オラクル、実機計測、停止・保全を要求する。Inkling 2 SmallのGPU kernel最適化・自動追加学習の能力をHTP/V81の実証済み能力とみなさない。実装上の管理は`engineering-backlog.md` E2に統合する。
- **現行対象外**: 大規模MoE・画像入力・17M超rolloutの統合RL・長文脈prefix cache。通常のincremental KV-cacheやT拡大、外部教師trackの分離後に再評価する。

### End-to-End 4-Bit Trainingから見える低精度学習の検証論点（2026-11-13）

[Thinking Machines Labのrecipe詳細](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)によると、Inkling 2 Smallの学習は事前学習からRLまで同一の数値構成で通される。forwardはMoE expert層のみNVFP4（活性化は4/6適応block scaling、重み・活性化はper-expert / per-tokenのouter scale）、backwardはforwardで保存した量子化テンソルを高精度に復元・転置し、確率的丸めでMXFP8へ再量子化する。末尾16.6%の層はMXFP8のまま高精度で保持し、expert並列のcombine通信は32次元RHT→S2F6で8.25 bit/valueに圧縮した。結果は、事前学習のwall-clockがフルMXFP8比で8%高速、RLで20%高速、事前学習のcompute efficiencyに約2%のコスト。**これらはNVFP4 GEMM・確率的丸め・S2F6変換を命令で持つGB300前提の数値であり、HTP V81の対応や精度を保証しない**。

- **forwardとbackwardで精度契約を分ける設計例**: 「forwardは低bit・backwardは高bit、ただしbackwardはforwardの量子化テンソルを使う」構成は、既存の「storage dtype / compute dtype / 丸め / 勾配の誤差をop単位で検証する」方針の実例になる。ただし低bit化の対象はMoE expert層であり、Dense scratch LMではどのop/layerから低bit化するかのfake-quant感度を先に測る既存手順を変えない。
- **ブロックスケールの転置不整合**: 1×16のblock scaleは転置でグルーピングが変わり、backwardの再量子化なしにはforwardと一致しない。NVIDIAの16×16 tile統一スケールはビット一致するが外れ値で小値が潰れ、TMはビット一致でなく期待値一致（E[w_q] = E[(w_q^T)^T]）で緩和した。Phase 12の低bit MatMul検証では、forward/backwardで使う量子化テンソルの一致要件（ビット一致か期待値一致か）を先に決めてから測る。これはB3/R2（D8/C2）の同期問題と同じ「演算とデータの前後関係」の系譜だが、別の問題であり、実験結果を流用しない。
- **丸めのbiasと分散を区別する**: backwardはバッチ方向の平均化でランダムな丸め誤差は薄まるが、一方向に偏った丸めは層・ステップをまたいで蓄積する。Stochastic Roundingの比較に「丸めbiasの方向」を測定軸として加える。Blackwellは確率的丸めを命令で持つが、V81ではHVX実装の演算コストを見積もってから候補にする。
- **外れ値処理と通信の低bit化は既存候補と同じ方向**: RHTは既存Quantization-Friendly Reparameterization（Hadamard系）と同系統で、combine通信をRHT＋S2F6で8bit化する構成は、bytes read / writeとFastRPC境界を重視するData-Movement-Aware Search（P1）の通信側・転送量の論点と直結する。HexaTrainではまず学習数値へのRHTの効果をCPU数値モデルで測る。

**実験ゲート**: Phase 12の既存op単位検証（量子化保存・通常MatMul・活性化、Muon NS5のHVX FP32対照）を維持し、まずCPU数値モデルでblock scaleの転置誤差と丸めbiasを測定する。実機は承認制のまま。

### Hexagon外部実装からの参照技術（2026-11-14）

Hexagon HTP上の外部LLM実装（いずれも学習機能なし）を、HexaTrainの各課題の**参照実装・比較対照**として位置づける。推論専用技術（DSpark投機サンプリング・DSA/IndexCache・DiT文生図）と、MoE専門家ストリーミング（MoE候補を実際に動かす段階までは不要）は対象外とする。

- **評価engine高速化 / throughput lane**: llama.cppのHexagon backend改善履歴にはVTCM獲得改善によるinter-op overhead削減の報告があり、one-window-per-graph固定費とhost側QNN execute検査（実測 約47–50 ms）の削減調査の第一参照にする。QNN-HTP backendのpersistent graph / multi-graph共存もgraph prepare amortizationの比較対象
- **Phase 9 — graph partition / APP buffers**: MobiInferのHTP0+HTP1 dual-session（layer/tensor split）とllm.npuのshared buffer同期を、学習graph分割とspill設計の実測比較に使う。学習はgraph間で勾配を渡すためsync・transfer costの実測が前提で、node数からruntimeを予測しない原則を適用する
- **Phase 12 — 低bit検証の外部parity**: 同一実機でllama.cpp QNN-HTP（INT4 + INT8 accumulation）が動くことを利用し、op単位低bit検証に自作実装と独立実装の対照比較を加える
- **Phase 14 — GDN候補のfeasibility**: MobiInferのv81 HTP上Gated Delta Net実装を、recurrent state演算のHTP成立性の一実証として参照する（kernel設計や学習品質の証明ではない）
- **D8/C2・graph共存の制約条件**: llama.cpp-npuの「cDSPは32bit仮想アドレス空間」「single session + 動的VA mapping/unmappingの限界（fastrpc#137）」を、graph分割・persistent graph設計の制約資料として参照する

本節は参照の追加であり、実装・実機測定・baseline/defaultの変更を含まない。

### 推論・Android基盤

- model configの一般化、Material 3 Expressive UI、学習表示、推論GUIは実装済み。
- FORWARD_ONLY graphとprepared generation engineにより、同一checkpointのwarm再生成ではcreate/finalizeを再利用する経路が成立。
- 長時間学習はWorkManager経路と4時間級soak検証、8,000-step級runまで進んでいる。

### 現在見えている本当のボトルネック

- Muon backend単体ではHVX kernel最適化だけでなく、**pack/unpack・validation・state copy・Aux Adam・FastRPC境界**を含めたend-to-end設計が重要。kernelだけの高速化では不十分。
- full評価はone-window-per-graph executionの固定費が大きく、**評価engineのbatch化・persistent graph化**が研究iteration速度を制限している。
- D64/FFN128は容量増で小さく一貫した改善を示すが、FFN幅だけをさらに増やすより、parameter-matched shape searchの情報量が高い。
- Muon row-geometry診断は**完了済み**で、2 seedともrow norm / spectral norm driftが強く同期した。ここは「診断待ち」ではなく、**Muown CPU reference・Muon+WD control・Muon Split診断へ進む段階**。
- 現行generalized HTP graphは各layerでQ/K/Vを**3本の別MatMul**として作り、H2分割でもselector/scatter MatMulを使う。optimizer/checkpoint上のWq/Wk/Wv identityは保ったまま、実行用packed cacheを持つ余地がある。
- current prepared generationはgraph / parameterをwarm reuseする一方、tokenごとのforwardはrolling T32全体を再実行する。**incremental KV cacheが未実装**なので、HySparse2型KV圧縮より前に通常のKV-cache decodeが大きな改善余地を持つ。
- T32ではKDA / DSA / 131k context / full sparse attentionの固定費を回収しにくい。一方、**Muon Split診断、G1、learned residual scale、horizon-specific MTP-lite、XSA**は短文脈でも比較しやすい。2-stream residual mixingやdifficulty-aware samplingは、より安い候補の結果を見てからでよい。
- architecture候補は**同じLRで比較するだけでは不十分**。Gated Attentionやoptimizer変更で安定なLR / batch領域そのものが動く可能性があるため、短期stress harnessと`time-to-bpb`を長期品質runの前段へ置く。
- architecture候補を毎回scratch 8000-stepで比較すること自体が高コスト。**low-disruption architecture migration + short adaptation**を正式な研究手法にし、長期runへ上げる候補を早く刈り込む。
- Aux Adam 135,936 parametersのうち、token embedding + output projectionだけで131,072 parameters（約96.42%）を占める。**embedding/head optimizer stateが「その他parameter」ではなく独立したmemory・optimizer設計問題**になっている。
- V4.1のhead-wise Muonにより、現行H2のWq/Wk `64x64`を2本の`64x32`へ分ける実験は、単なるGLM由来仮説ではなく別系統の大規模採用例でも裏付けられた。ただし効果をH2へ直接外挿せずCPU referenceで確認する。

# 優先順位

この節は技術カタログではなく、**次に何へ手を付けるかを決める実行キュー**として扱う。NOWは同時に最大5件とし、新しい候補を追加するときは既存NOWのどれを完了・降格・保留へ移すかも決める。

## 固定済み / 完了した研究ゲート

- **formal quality baseline**
  - V1024/T32/D64/FFN128/L19/H2
  - QNN HTP Forward/Backward + HVX W8 Original Muon + CPU Aux Adam
  - Adam S4000を独立controlとして保持
  - tokenizer / dataset / order / checkpoint / QAIRT identityを固定
  - final splitは既存read-once結果をcandidate tuningへ逆流させない
- **Muon row-geometry audit【済】**
  - [muon-row-geometry-audit.md](muon-row-geometry-audit.md) の2 seed結果を確定evidenceとする
  - `corr(max row norm, spectral norm)` ≈ 0.99、250→8000でrow/spectral normが約2.4〜2.7倍
  - 同じ診断は繰り返さず、Muown / Muon+WD / Muon Splitの原因分解へ進む
- **V4.1 optimizer split diagnostic【HOLD】**
  - Wq/Wk Head-wise Muon: exact updateはfull-matrixから大きく分岐（1-step cosine≈0.75–0.83）
  - 500-step matched A/Bでは一時的改善（canonical ΔBalanced 2500=`-0.0058`）
  - 2000-step matched A/BではΔBalancedが2500/3000/3500/4000で`-0.0058 / +0.0127 / -0.0107 / +0.0037`と振動
  - numerically stableだが一貫したquality gainなし。seed2 / 8000 / HVX化は保留
  - Embedding/head optimizer: semantic vocab axisと512 KiB state削減余地は確認
  - current momentum/Sinkhorn referenceはscale/LR不整合（cold-start update過小、Sinkhorn scale非保存でloss explosion）
  - scale-preserving Sinkhorn + LR-matched momentum再設計まで保留
  - evidence: [v41-optimizer-split-diagnostic.md](v41-optimizer-split-diagnostic.md) / [v41-optimizer-reference.md](v41-optimizer-reference.md) / [wqwk-headwise-muon-500.md](wqwk-headwise-muon-500.md) / [wqwk-headwise-muon-2000.md](wqwk-headwise-muon-2000.md)
  - quality metric: `bits/UTF-8 byte`をcanonical、`bits/BPE token`はhistorical reference
- **negative evidenceも固定**
  - QNN HTP Newton–Schulzは新しいprecision evidenceが出るまで再試行しない
  - Muon scratchのVTCM化は現行実測ではDDRより遅いため再試行しない

## NOW — Active Queue【最大5件】

1. **評価engine高速化**
   - one-window-per-graphをbatch / persistent executionへ寄せる
   - windows/s、original UTF-8 bytes/s、graph prepare amortizationを測る
   - full-final相当を現実的な時間で読める経路を作り、以後の研究iteration自体を短縮する

2. **Gated Attention: G1 lane【完了 — research baseline 昇格（2026-10-04）】**
   - **最終判定 = `PROMOTE_WITH_RUNTIME_FOLLOWUP`。`headwise_g1_sigmoid` を current research baseline へ昇格。**
   - 完了した工程: multi-seed quality lane（seed 2 / 4 preregistered）、seed 3 exploratory
     tie-breaker、systems cost gate。**G1 自体の追加 seed・長期再検証は行わない**（原則終了）。
     HTP runtime 最適化は下記 3 の**別lane**として扱う。
   - **昇格の意味は「以後の architecture candidate を比較する parent baseline を G1 へ変更」までで、
     production / default behavior は変えない。** legacy control（`attention_gate=none`）は
     historical anchor / regression reference として削除しない。
   - **seed 1（reference）の当初予定**: stress grid（`PROMOTE_G1_GATE_VARIANTS`）→ identity-init
     （`KEEP_CURRENT_G1`、lane閉）→ fixed 0.5（`KEEP_CURRENT_G1_LEARNED_GATE`、replacement閉）→
     **1.5x long-horizon 2000（`PROMOTE_G1_1P5X_4000STEP`）**。
   - `headwise_g1_sigmoid`のseed1 matched runはstep 8000まで完了。ΔBalancedはstep 500 / 1000 / 1500 / 2000 / 2500 / 3000 / 3500 / 4000 / 5000 / 6000 / 7000 / 8000で `-0.032712 / -0.036686 / -0.021864 / -0.007113 / -0.016147 / -0.017483 / -0.007219 / -0.007490 / +0.004985 / +0.008981 / +0.009498 / -0.000367`
   - 結論は、**早期sample-efficiency gainは強いが、8000ではbaselineと実質tie**。したがって「4000まで延長」は完了済みで、同一LRの長期runを追加しても情報量は低い
    - ただし「強い早期gain」を一貫した汎化品質改善とは扱わない。**balanced bpb上では早期gainが確認される一方、step 1750 / 3000ではVal/Dev間でNLL差の符号が反転し、val/dev top-1も悪化している**（step 1750: Δval NLL −0.030889 に対し Δdev NLL +0.018780、top-1 は val 0.1340→0.1248・dev 0.1052→0.0988 がいずれもG1で低下。step 3000: Δval NLL −0.053659 に対し Δdev NLL +0.025505、top-1 は val 0.1598→0.1543・dev 0.1274→0.1255 がいずれもG1で低下。一次レポートはいずれも `status=SUCCESS`、両splitの `nonfinite_chunks=0`）。いずれもseed 1単独であり、seed noise / split-specific interaction / 一時的なtrajectory差のいずれかは未同定。したがってG1を一貫した汎化品質改善とは扱わず、高LR stress gridで安定領域・time-to-bpb・split間挙動を追加検証する。詳細は [1.5x full-run の split-level 留保](results/g1-1p5x-full-8000-2026-09/README.md)
   - **高LR stress grid（1.0x/1.25x/1.5x/2.0x × Control/G1、seed1、500 step、eval 100/200/300/400/500）を完了。** 詳細は [g1-lr-stress.md](g1-lr-stress.md)
   - 安定領域は **Control=G1=2.0x** で拡大なし（500-step stress region）
   - 同一LRのcanonical Balanced bpbは **全LR・全eval pointでG1優位**（1.0x step500でhistorical sanityと完全一致）
   - time-to-bpb: target 2.90 で G1 step400 vs Control step500（1.5x、20% step削減）。checkpoint cumulative training wallはstep500 endpoint以外 `NOT_MEASURED` のため wall 改善は主張しない
   - **decision = `PROMOTE_G1_GATE_VARIANTS`**（learned gate variants の探索を継続）
   - **split-level audit 完了（2026-09-28）**: 一次 eval レポートから 20 matched cell を再計算し、`quality-paired.csv` と ≤1e-9 で一致。bpb / NLL は Val・Dev **とも 20/20 で G1 改善**し、1.5x full-8000 で出た split 間の符号反転は 500-step では観測されない。ただしlate-stepの利得はVal偏重で、1.25x step500は ΔDev bpb `−0.002972` / ΔDev NLL `−0.004908` まで縮み、Dev mean rank `+0.904`・Val top-1 `−29 tokens` が同じ cell に揃う。Val top-1 は 3 cell、Dev mean rank は 1 cell で悪化するため「全指標・全 split で一貫改善」とは表現しない。安定領域は 2.0x で拡大なし、`device-health.csv` の thermal status は全 arm 0。詳細は [stress grid evidence README](results/g1-lr-stress-2026-09/README.md)
   - **identity-init A/B 完了（2026-09-27）**: Current G1 vs `2*sigmoid`+`Wg=0` を LR1.5x / seed1 / 500 step で比較。ΔBalanced = Identity−Current は step100/200/300/400/500 で `+0.100 / +0.035 / +0.019 / +0.038 / +0.005`。早期 gain を失い target 2.90 は 400→500 step。**decision = `KEEP_CURRENT_G1`**（identity lane は閉じる）。詳細は [g1-identity-init-500.md](g1-identity-init-500.md)
   - **fixed 0.5 A/B 完了（2026-09-27）**: Current G1 vs `Yh=0.5*Ah`（Wg なし / 758,528 params）を同条件で比較。ΔBalanced = Fixed−Current は `+0.024 / +0.006 / +0.002 / +0.028 / +0.006`。0.5 suppression prior が早期 gain の大半を説明するが、learned adaptation が残余の優位を説明。target 2.90 は Current 400 vs Fixed 500。**decision = `KEEP_CURRENT_G1_LEARNED_GATE`**（fixed-scale lane は replacement として閉じる）。詳細は [g1-fixed-half-500.md](g1-fixed-half-500.md)
   - **1.5x long-horizon 2000 完了（2026-09-27）**: stress-grid step500 から continuation。ΔBalanced = G1−Control は 500/750/1000/1250/1500/1750/2000 で `-0.030 / -0.033 / -0.042 / -0.046 / -0.033 / -0.003 / -0.025`。**全7点でG1優位**、mean ΔBalanced ≈ `-0.030`。target 2.80 は G1 が 250 step 早い。**decision = `PROMOTE_G1_1P5X_4000STEP`**。詳細は [g1-1p5x-long-2000.md](g1-1p5x-long-2000.md)
   - **multi-seed replication 完了（2026-10-04、4 arm 揃い / analyzer exit 0）**: best arm は 1.5x に確定済み。seed 2 / 4 の fresh step-0 / 3000 step を 4 arm すべて完走。eval 一次 report **28/28**、`problems=0`、6031 再発 0、累積 96,000 graphExecute 成功（seed 3 まで含む 6 arm 合計で 144,000）。全 arm `status=SUCCESS` / graphExecute `24000/24000` / failure 0 / QNN success / finite / HVX 0/0/0 / CPU fallback なし。`dataset_hash` と **`training_order_hash=fnv1a64:e7991d7250fc3428` は 4 arm 同一**（`training_order_seed=20260806` 固定の設計どおり）。**R1（500 step 付近の Val/Dev 同時改善）は 2/2 seed で再現**。**R2（1750–3000 の Dev 反転）は 1/2 seed のみ**（seed 4 の step 2500 一点、ΔDev bpb `+0.001603`）で、**seed 2 は 7 checkpoint すべて両 split 改善・反転 0**。seed 1 参照の 1750 / 3000 の 2 点反転は seed 4 では 2500 の 1 点にずれ、seed 2 では出現せず。R4 は seed 4 で mixed（Val +13 / Dev −29 token）。**R5 は `no_peak`**（反転 step 2500 の完全 Suppress head 5 が前後の 2000=8 / 3000=11 を下回る = seed 1 と同じ「gate saturation と反転の対応なし」側）。**decision = `ambiguous_tie_breaker`**。seed 1 は reference のまま preregistered decision には混ざっていない。**exploratory tie-breaker として seed 3 も 2 arm 実行済み**（Control 先行 → G1、health PASS・eval 14/14、`dataset_hash` / `training_order_hash` は seed 2/4 と同一）。analyzer は `EXPLORATORY_SEED_EXCLUDED seeds=[3]` と明示して除外し、**`ambiguous_tie_breaker` は変更していない**。seed 3 は **R1 pass 2/2 / R2 not_reproduced 0/5**（7 checkpoint すべて両 split 改善、late reversal なし）。**初期 Val/Dev 同時改善は 4/4 seed で再現（G1 の初期 sample-efficiency 優位は安定）一方、late Dev reversal は 2/4 seed でしか出ず（seed 1 が 1750+3000 の 2 点、seed 4 が 2500 の 1 点、seed 2/3 は 0 点）、観測時も位置が一致しないため「安定した構造的事象」ではなく seed / trajectory 依存と読む。high-LR final quality lane を閉じる根拠はない。**G1 multi-seed lane はここで閉じる**（seed 5 等は追加しない）。**この quality lane の結論は baseline 昇格の入力であり、単独では昇格判定ではない**（systems cost gate と合わせて下記 promotion 項で判定する）。詳細は [g1-1p5x-multiseed-3000.md](g1-1p5x-multiseed-3000.md)
   - **eval evidence 復旧（2026-10-03）**: arms 1–3 は training SUCCESS 後、**host セッションの中断**により checkpoint pull / eval 遷移まで到達せず一次 report が 0 件だった。device 側に checkpoint 12 本 × 3 arm が健在で残っていたため、**training を再実行せずに**既存 checkpoint から登録済み EvalSteps のみを評価して 21 本を生成した（seed 4/G1 step500 を最小再現として V5 / V4 両経路を先に検証）。arm 4 は初回実行で host 環境 annotation だけ欠落して analyzer が fail closed したため、**arm 4 のみ**再実行して正当な result を得た。**6031 / QNN / device 不具合ではなく host 側の lifecycle 中断**（logcat・tombstone 該当なし、exit code 1 の stdout に `OK (1 test)` が無い = assertion 失敗でない）
   - **6031 incident = `UNRESOLVED / DORMANT / WATCH`（2026-10-04、watch 状態へ移行）**: 追加原因究明を主作業とする継続を停止し、**当面は G1 multi-seed 研究 > 6031 追加原因究明**を優先する（**6031 が再発した瞬間に反転**）。根拠は **Control 128-step 診断が full trace 2 本 + flight trace 2 本の計 4 本連続成功**（各 `graphExecute 1024/1024`、6031 = 0、finite、CPU fallback なし、HVX failure なし、`qnn_signal_argument_nonnull_count=0` / `hexatrain_signal_trigger_count=0` / `trace_overflow_count=0`）。**root cause は未同定のまま**であり、非再現は negative evidence にすぎず **「直った」「修正済み」とは記載しない**。QAIRT profiling / heartbeat A/B / FastRPC A/B は再発して新しい timing evidence が得られた場合に初めて検討し、現時点では追加 incident run を無意味に増やさない。通常 quality run では incident trace を常時有効化せず、**G1 Tier 3 は従来の通常条件で実行**した（6031 回避のために quality の timing を変えない）。**6031 が 1 回でも再発したら即座に Tier 3 を BLOCKED に戻し**、後続 arm を開始せず品質値を読まず private incident evidence を保存（failure execute index / step / batch / api trace / status / health / preceding checkpoint・progress を先に記録）して、完成済みの flight recorder を使う incident lane へ戻る。品質 run を後付けで成功扱いしない。6031 以外の QNN error / nonfinite / fallback / identity mismatch も fail closed とし**別の failure として分類**する。incident tooling（full trace / flight recorder / incident analyzer / signal invariant / synthetic selftest / diagnostic runner / legacy evidence / fail-closed guards）は削除・簡略化せず保持する。詳細は [g1-1p5x-multiseed-tier2-incident.md](g1-1p5x-multiseed-tier2-incident.md)
   - **G1 baseline promotion / systems cost 判定（2026-10-04、既存 artifact のみ・training 追加なし）**: seed 2 / 3 / 4 の paired Control vs G1 から architecture / runtime / time-to-bpb を抽出。**parameter overhead +0.321%**（+2,432、Muon は不変で Aux Adam 側のみ）、memory・checkpoint overhead は実用上無視可能。**wall/update は native per-update で median −4.76%**（seed 2 −7.49% / seed 4 −4.76% で G1 が速い、seed 3 のみ +10.23%）。**time-to-bpb は Control 全 7 checkpoint を target として median +4.76%、G1 勝ち 17/21**。一方 **HTP execute / mean QNN execute は +9.95%（median）で明確**、HVX Muon は +2.10%、parameter transfer は +20.07%。seed 3 は run-wide 条件差で絶対値が外れ値（Control 単独で seed 2 の 3.64 倍）だが **arm 間 ratio は健全**なので paired 比較には採用し、cross-seed 絶対値比較は行わない。host 事故（session interruption / eval recovery / detached launcher / stale lock / undrained pipe / PS5.1 / arm 4 annotation）は **architecture cost ではなく**、run-total wall は `HOST_ORCHESTRATION_CONTAMINATED` として比較に使わず device-side per-update のみを使用。**判定 = `PROMOTE_WITH_RUNTIME_FOLLOWUP`**（`headwise_g1_sigmoid` を **current research baseline** として採用し、HTP execute と parameter transfer の runtime optimization lane を別laneとして残す。production / default behavior は変更しない）。seed 3 の絶対 runtime は **`CROSS_SEED_ABSOLUTE_RUNTIME_NOT_COMPARABLE`** として扱い、paired Control/G1 ratio のみ利用し、原因を DVFS 等に断定しない。`+399 nodes / +476 tensors` 等は **resource estimator / structural count** であり、RSS・ORT・physical checkpoint file-size delta の**実測ではない**（いずれも `NOT_MEASURED`）。詳細は [g1-1p5x-baseline-promotion-cost.md](g1-1p5x-baseline-promotion-cost.md)、昇格記録は [headwise-g1-gated-attention.md](headwise-g1-gated-attention.md) の `## Baseline promotion`
   - reduced-channel gate は未実装（本 task 対象外）

3. **G1 HTP runtime optimization【別 lane / 2026-10-04 開設 → CLOSED / NO_SAFE_GAIN】**
   - **G1 の再検証 lane ではない。** 主目的 = **G1 の quality を変えず**に HTP `graphExecute`
     overhead（現状 median **+9.95%**、paired Control/G1 ratio）を削減すること。
   - 現状の構造的分岐（`transformer_resource_estimator.h` と
     `app/src/main/cpp/qnn/qnn_runtime_transformer_training_generalized.inc` からの分類）:
     - forward は layer あたり `2 + 2*H = 6` nodes（gate projection MatMul / `QNN_OP_SIGMOID` /
       per-head select MatMul + broadcast multiply）。`H2` なので後者 4 node と小さいが、
       `H` に比例して増える
     - backward は layer あたり `5*H + 5 = 15` nodes（per-head `dAh` / `dGh` product /
       reduce / scatter の各 `H` 個 + `1-G` / `G(1-G)` / `dZ` / `dWg` / `dN_gate` /
       **`dLN1 = dLN1_qkv + dN_gate` の accumulation**）
     - tensors は layer あたり `9 + 8*H = 25` + `attention_gates` の global `APP_READ` slot 1
     - 合計 **+399 nodes / +476 tensors**（estimator の構造数。実測ではない）
   - 候補（今回は**実装しない**。分類と設計のみ）:
     - gate projection / sigmoid / broadcast multiply の fusion
     - `1-G` / `G(1-G)` などの unnecessary intermediate tensor の削減
     - per-head select/scatter MatMul を減らし `[T,H]` 型の broadcast へ寄せる
     - backward chain の fusion、LN1 gradient accumulation との統合
     - parameter transfer overhead（実測 median **+20.07%** — HTP graph よりここが大きい）
     - static な small-shape `[64,2]` gate の扱い
     - graph construction overhead
   - **成功条件（最低）**: G1 の mathematical definition 不変 / checkpoint compatibility 維持 /
     parameter hash・deterministic parity / 既存 quality evidence を無効化しない /
     HTP execute overhead 削減 / fallback なし / finite / 6031 の新 signal なし
   - **結果（2026-10-04 追記）**: Split/Concat 置換で node `+399 → +342` /
     tensor `+476 → +382` まで削減できたが、実機 median overhead は
     **+9.06% → +10.11%** で改善せず、**全 source 変更を revert** した。
     判定 = **`NO_SAFE_GAIN`**。
   - **得到的知見（重要）**: **QNN node / tensor count だけでは HTP runtime を予測できない。**
     実機 telemetry を正本として扱うこと。この知見は下記の throughput lane の
      candidacy ranking（node 数ではなく host wall time と実測比で判断）に反映済み。
   - 背景と成功后続の正本: [headwise-g1-gated-attention.md](headwise-g1-gated-attention.md) の
     `### Remaining runtime follow-up`、negative result の詳細は
     [g1-htp-runtime-optimization.md](g1-htp-runtime-optimization.md)

4. **End-to-end training throughput【別 lane / 2026-10-04 開設、STRONG_GAIN 採用済み】**
   - **研究課題ではない。** optimizer / architecture / quality を変えず、
     1 training update 全体の wall time を縮める runtime lane。
   - **結果**: host 側（training loop と QNN host binding/validation の
     `-O2` + `-ffp-contract=off`、DSP finite 検査の整数bit分類）を最適化し、
     同一 session の matched A/B で `training_step_ms` を
     **Control -52.3% / G1 -50.2%**（paired median、3 / 4 pair）。
     全 checkpoint が **byte 一致**、`final_parameter_hash` 一致、
     `all_steps_finite=true`、QNN/HVX failure 0。更新回数は **約2.1〜2.3倍**。
   - G1 overhead は **-5.25% → -1.07%**。global optimization として
     Control / G1 ほぼ同率で効き、モデル間 gap を広げない。
   - 当時の次候補は **optimizer update wall ~62–64 ms/update**。
     2026-10-07 の最新main再profileでは optimizer は約55–59 ms、
     内包する DSP execution span は約17 msだった。「DSP kernel 主体」
     という帰属は訂正する。optimizer外の state move 約25–26 msと
     gradient registry 約26 msにもまたがる、未最適化の共有CPU処理が
     大きな改善機会だった。
   - **2026-10-07 branch内追補**: 共有CPU translation unitだけを元の
     FP contraction設定のまま `-O2` にし、最新mainとのbalanced 4 pairで
     **Control -57.1% / G1 -56.7%**（paired median）。checkpoint・記録済み
     loss曲線はbyte一致。残る optimizer wallは約73–75 ms、DSP spanは
     約17 ms、QNN execute / APP_READ検査は約47–50 ms。
     追加finite-check群は12 pairの信頼区間がゼロを跨いだためrevert。
     この追補はmain未mergeで、前回の絶対時間をbeforeに再利用していない。
   - **未実施**: worker 再balance、非同期 update、transfer overlap、
     HTP node 変更。これらは残存 optimizer 時間に比べ小さいか、
     順序・failure 风险が大きい。
   - 正本: [training-throughput-optimization.md](training-throughput-optimization.md)
     ／追加調査: [optimizer-throughput-optimization.md](optimizer-throughput-optimization.md)

5. **Cross-Layer Attention Reuse + pooled-index / CSA2 oracle**
   - 現行L19/H2で取得できる38 headのattention probabilityから、adjacent / 2-layer / 3-layerのTop-k Jaccard、target attention mass capture、sparse contextのL2 / cosineを測る
   - k=4/8/16、recent window=4/8/16、token Top-k / block Top-k / recent+globalを比較
   - CSA2を模して **Full（KV/index自前） / Reindex（source KV共有・index再計算） / Reuse（KV/index共有）** の3 oracleを分け、KV共有とindex共有の誤差を別々に測る
   - 追加でT32を4-token単位にpoolし、mean poolingと単純weighted poolingで**pooled-index oracle**を作る
   - shallow Full layerの粗いcandidate poolだけを後続Reindex oracleへ渡す**hierarchical candidate-pool**もhost側で評価する
   - pooling前後でattention mass recall / context cosine / relative L2を測り、coarse index化が成立するかを見る
   - これはGLM-5.3-Flash IndexPool / DeepSeek-V4.1 CSA2の完全再現ではなく、**新規QNN graphを作る前の分解診断**として扱う

6. **品質非変更のlayout microbenchmark**
   - optimizer/checkpoint上のWq/Wk/Wv identityは維持したまま、QNN実行用packed QKV cacheを作る
   - H2 selector/scatter MatMulとreshape / slice / concatをV81で比較する
   - node数ではなくexecute latency、APP tensor traffic、pack/update costを含む実wall timeで判定する

### P0共通基盤 — Training Stability Stress Harness

通常recipeの品質比較とは別に、**候補がどこで壊れるかを見る短期stress test**を共通化する。architectureごとに最適learning rateが変わる可能性があるため、「同一LRで最終bpbが同じ」を理由に候補を早期棄却しない。

最初の対象:

- Gated Attention（none / G1 / 後続gate variant）
- Muown / Original Muon+WD
- learned residual / branch scale
- 将来のRMSNorm / QK Norm

共通出力:

- `time-to-bpb` / `time-to-NLL`
- step / wall-time / original-byte budgetごとのVal/Dev
- loss spike / non-finite / fallback
- global / parameter-group gradient norm
- update norm / update-to-parameter ratio
- Muon semantic row norm / spectral norm / angular update
- gate系はmean / saturation fraction
- thermal / RPC / backend time

stress runは長期品質runの代替ではない。**安定領域と収束速度の候補選別**に限定し、通過候補だけを500 / 2000 / 8000 stepへ昇格する。

### NOW共通の測定規約

- bpb / ms/update / original UTF-8 bytes/s / RAM / thermal / parity
- RPC external / DSP worker imbalance / optimizer geometryを必要な実験で標準telemetryへ
- architecture変更とoptimizer変更とsampling変更を同じA/Bへ混ぜない
- architecture A/Bでは同一recipe比較に加え、必要ならstress harnessで**最適LR領域が移動していないか**を確認する
- **新しい architecture candidate の parent は `headwise_g1_sigmoid`（current research baseline）とする。**
  candidate が G1 を上回らなければ採用しない。legacy control（`attention_gate=none`）を
  parent に新規 architecture を組む場合は、その理由を experiment manifest に明示する
  （G1 側の独立因子だけを孤立させたい場合と、G1 自身の effect を測りたい場合で使い分ける）
- production / default behavior は `attention_gate=none` のまま維持する。**research baseline の
  昇格と default の変更は別の commit で行う**

## P1 — NOWのゲート通過後【実行順】

1. **Muown reference + Original Muon+WD control**
   - row-geometry gateは肯定済み
   - Muown CPU oracleをAlgorithm 1に忠実に実装し、`g/r/m_g/v_g` stateを明示する
   - Original Muon / Original Muon+WD / MuownをNS5固定・同一budgetで比較
   - 1 / 8 / 32 step correctness → 500 / 2000 step Val/Dev
   - 改善が無ければHVX化しない

2. **Sinkhorn-Balanced Embedding / Prediction Head Update**【HOLD】
   - `token_embedding` + `output_projection` = 131,072 parametersで、現Aux Adam 135,936の約96.42%を占める
   - FP32 stateはAdam `m+v` 2本からmomentum 1本へ減るため、この2行列だけで約512 KiBのstate削減余地がある
   - semantic vocabulary axisはSSOTから一意（embedding=axis0, output_projection=axis1）
   - **現referenceではHOLD**: momentum-onlyはcold-start updateがAdamより極端に小さい / momentum+Sinkhornはscale非保存でloss explosion（output_projection norm 33.6→555.8）
   - 再開条件: **scale-preserving Sinkhorn**（balancing後に元updateのRMS/Frobenius scaleを復元）と **LR-matched momentum-only**（Adam→momentum変更時のeffective step sizeを合わせる）を新しいreferenceとして設計してから
   - 現referenceをそのまま再試行しない

3. **Head-wise Muon**【HOLD】
   - Wq/WkだけをH2のsemantic head単位 `64x32`へ分けるV4.1-faithful armを第一候補にする
   - exact updateはfull-matrixから大きく分岐するが、2000-step matched A/Bで一貫したquality gainは確認できず
   - **現行H2 / current LR / current shapeではbaseline変更しない**
   - 再評価条件: H2→H4以上のshape searchでhead構造が変わった / head間geometry差が増えた / Muown等と組み合わせる明確な仮説が出た / 高LR stressでfull-matrix Muonより安定領域が広い証拠が出た
   - formal baselineは引き続き現行Original Muon + Aux Adam

4. **ReLU²**【Rejected】
   - matched seed1 A/B（500/1000/1500/2000）でΔBalancedが一貫せず2000でも実質tie
   - QNN pathで大きなruntime regressionも観測。4000/8000へは昇格しない
   - 詳細は `docs/relu2-experiment.md`。runtime penaltyはReLU²固有算術コストとは断定しない

5. **Hq2/Hkv1 MQA**
   - 現行H2 MHAをQ heads=2 / KV heads=1 / head_dim=32へ一般化
   - Muse GlimmerはQ32/KV2のGQAを採り、簡易MLAは長文脈評価でGQAより悪化（§2.3）。**小規模HTPでのMQA品質・速度は未検証**のまま、まず既定のA/Bを進める
   - Wk/Wv削減そのものと、浮いたparameterをFFN / depthへ戻すparameter-matched案を分離比較
   - config / checkpoint / metadataにquery/KV head数とKV dimensionを明示する

### P1 Candidate Pool【空きslotが出たら昇格】

- **Inkling 2 Small型・終盤データ品質配分の成立性調査【研究計画のみ】**
  - Phase 13の既存Difficulty-Aware Samplingを拡張。まずtrain-onlyの選別基準・候補件数・重複率・元byte数の分布をhostで検査し、比較可能な学習量が確保できない場合はHOLD
  - 評価engineを整備した後、uniform / 終盤選別重視 / 終盤選別＋uniform再投入を短期同条件で比較。詳細な実験契約は「Data / Post-Training Strategy」を正とする
  - **NOWは増やさない**。優位な短期結果なしに長期run・新checkpoint形式・既存baseline変更へ進まない

- **LFM3型短畳み込みの成立性調査【新規・未実装】**
  - CPU oracleでkernel3/7の因果的短畳み込み、gate、forward/backward、finite differenceを照合。最初は最小の単層演算から
  - L19中1/2/4層の候補配置とFull/Skip比較を事前登録。parameter-matchedと同一step/byte budgetは別比較にする
  - QNN HTP / HVX / CPUごとにgraph準備・Forward/Backward・RPC/転送・peak RAM・CPU parityを測る。T32では固定費を回収できない可能性を明記
  - 新weight・optimizer role・checkpoint schema・architecture identityを分離し、G1研究基準と過去checkpointの互換性を壊さない
  - 数値・実機の両ゲートを通過した場合にのみP2の短期品質実験へ昇格。NOWの5件枠は増やさない

- **Same-run Checkpoint Averaging / Weight Soup【新規・評価専用pilot】**
  - Meta Muse Glimmerの§4.2を参考に、**既存学習runの利用可能な終盤checkpoint**だけで単独最終checkpoint / 近接2点平均 / 3〜4点平均を比較。600-step等の間隔はMetaの実験値であり、HexaTrainに存在しないsnapshotを仮定しない
  - **同一run / seed / dataset・順序 / tokenizer hash / architecture / parameter metadata / checkpoint schema / optimizer identity**の一致を強制。G1 V5とungated V4、異なるseedや別recipeは混ぜない
  - **モデルparameterのみ**を安定な精度で平均。Muon momentumやAux Adam m/v等のoptimizer stateを平均せず、元checkpointを上書きしない。まず「推論・Val/Dev評価だけ」に限定し、学習再開は別protocol
  - checksum / tensor shape / finite / load-eval parityを事前確認し、Val / Dev別bpb・Balanced・top-1・eval wall/RAMを最終checkpoint単体と比較。untouched finalは候補選択へ使わない
  - 既存snapshotで成立し、複数split・可能なら複数seedで改善が見えた場合のみ再評価。**異なるrunを統合するP2のModel Mergingとは別仮説**。学習pipelineの変更や8000-step追加runは現段階で不要
- **Incremental KV-cache generation【inference speed track】**
  - prepared generationのgraph / parameter warm reuseを保ったまま、各tokenのT32全再計算をper-layer KV cacheへ置き換える
  - first-token prefill / 1-token decodeを分離し、KV RAM / ms-token / APP tensor bytes / graph execute時間を測る
  - MQA / low-bit KV / cross-layer sharing / CSA2 / CED / DSparkの前提baselineとする
- **Learned Residual / Branch Scale**
  - `x' = λ_resid x + λ_branch f(x)`をidentity初期化し、multi-stream residualより先に試す
- **xIPReLU short A/B**
  - ReLU²の棄却とは独立に、負側gradient + layer-wise trainable `αp / αn` の寄与を検証
  - まず500 / 1000 / 2000 step。2000でtieでもparameter分化とloss trendが改善方向なら4000へ延長
- **Parameter-Matched Shape Search**
  - D / FFN / L / H / head_dim / Q-KVを総parameterを近づけ、bpb・wall time・original-byte throughput・RAMのParetoで比較する
  - Muse GlimmerのDense対MoE比較（§2.3）は**推論メモリ上限を揃えた大規模モデルの結果**。HexaTrainではparameter-matchedに加えて学習・推論双方のメモリ上限を揃えた候補も別集計するが、Dense/MoEの優劣を小規模HTPで既証明とは扱わない
- **Horizon-Specific MTP-lite**
  - t+1 headを維持し、t+2から小さいlow-rank horizon adapterを挟む
  - rank4 adapterはHexaTrain独自の縮約仮説であり、GLM等のMTP実装そのものとは扱わない
- **Learnable XSA**
  - `alpha=0`でzero-effect初期化し、6-layer subset → 全19層
- **Value Residual**
  - 別Value Embedding tableより先に既存Vを再利用する
- RMSNorm / RoPE / QK Norm / Zero-Centered RMSNorm / Z-Loss diagnostic
- tied embedding
- Training Memory Planner（KEEP / low-bit KEEP / spill / RECOMPUTE）
- QNN/HVX Superoptimization
- Learning Rate × Effective Batch × OptimizerはMuown short A/Bが成立した後に昇格する
- Attention normalizer（Softmax / Sigmoid / ReLU系）は上記低コスト候補より後


## P2 — Muown / architecture基礎実験の後

- **LFM3型短畳み込み×Attention混成【P1成立後のみ】**
  - G1研究基準を親にし、1/2/4層置換・kernel3/7を独立因子として比較。位置表現・norm・gate・data mixを同時変更しない
  - 正式学習の許可を得るまで長期runは行わず、成立後も短期stress → matched 500/2000 step → 必要時だけ長期へ。Balanced bpb / Val・Dev NLL、ms/update、time-to-bpb、RAM、QNN health、graph準備時間を記録

- **Learning Rate × Effective Batch × Optimizer**
  - Muown short A/Bが有望な場合のみ、physical B8固定でaccumulation 1 / 2 / 4 / 8を比較
  - batchだけを動かさず、各optimizerについて短期proxyでLRの安定領域も同時に探索する
  - 全組合せを長期runせず、250〜500 step stress/proxy → Pareto frontier候補だけ500 / 2000 → 必要なものだけ8000へ昇格する
  - optimizer step数ではなく同一original-byte / token budgetでAdam / Original Muon / Muownを比べる
  - qualityだけでなくtime-to-bpb、wall time、optimizer invocation数、RAM、row geometryを保存する
- **Difficulty-Aware Sampling**
  - architecture / optimizerの主要差分が固まってから別factorとして導入する
  - uniform成分を残し、validation / Dev / final samplingは従来どおり固定する
  - sampler version / bucket threshold / RNG seed / cursorをcheckpoint identityへ含める
- **Muon Orthogonalization Accuracy / Polar Express**
  - Muownのrow magnitude / direction分離をNS5固定で評価した後にだけ開始する
  - current NS5 / Polar Express系係数 / NS8相当を、同一入力・同一iteration budgetまたは同一wall budgetで比較する
  - CPU high-precision oracleとの差、update cosine、orthogonality defect、HVX wall time、500 / 2000-step bpbを分離記録する
  - QNN HTP-native Newton–Schulz再試行とは切り離し、HVX FP32専用の数値アルゴリズム探索とする
- **AngularMuown**
  - Muownのdirection row normが暗黙にangular step-sizeを減衰させるという解析をHexaTrainで検証
  - rowごとの更新角`theta`とbpb改善速度を追い、必要ならangular multiplierを明示制御
- **Adam → Muon / Muown移行protocol**
  - scratch baselineでは不要
  - 将来Adam checkpointを再利用する場合だけ、同一parentからAdam継続 / Muon / Muownをbranchし、optimizer mismatchを1/8/32/100/500 stepで測る
  - MiMo-V2.6のようなmid-training bridgeを候補にする
- **Text Representation Searchの第2段階**
  - 現行byte-BPE V1024を基準にraw byte / larger BPE / GBST / 簡易BLT
- **MicroEngram / Engram-lite**
  - TRAIN-only n-gram統計から、頻出top-K explicit entry + hashed long tailのsmall tableを作る
  - 4K〜16K entries、memory width 8 / 16 / 32、early single insertionから始める
  - table build identityをdataset / tokenizer / checkpoint identityへ結び、Val / Dev / finalをtable構築へ使わない
  - V1024 + MicroEngramをV2048 / V4096とparameter / application-visible memory budgetで揃え、output projection / softmax costまで含めて比較する
  - table bytes / explicit-hit率 / hash collision / mmap・host-backed access / prefetch / added latency / ordinary next-token bpbを測る
- **Sparse Attention実装前feasibility**
  - Full Attention mapからtoken Top-k / block Top-k / recent-only / recent+globalのoracle sparse outputをhost側で再構成
  - QAIRT 2.48.40でTopK / index selection / gather相当 + small MatMulをmicrobenchmarkし、node固定費とtensor移動を測る
  - DeepSelectの設計思想を参考に、**indices-only / unsorted / contiguous scan**を明示的な比較条件にし、不要なvalue返却や全sortを避けた場合のwall timeを測る
  - T32でwall timeが悪化する場合は実装を進めず、T拡大後に再評価
- Exact BP vs Apple MeBP / Qualcomm QZO-FF / Google Addax
- Quantized Adam / optimizer-state低bit化
- INT8 / INT4 / balanced INT2 / ternary training baseline
- Gated DeltaNet + Attention hybrid
- **MUDD-lite / dynamic dense residual mixing**
  - Violetto同様に全層へ入れず、まず2箇所程度・3 taps・小内部幅で試す
  - history activation保持、extra node/tensor、backward固定費がD64では相対的に大きいため、learned residual scale / Value Residualの後
- Gated Residual / multi-stream residual
- Hymba型 Hybrid-Head
- Attention Skip → recurrent operator置換
- Partial RoPE
- Full MTP / NEXTN heads
  - P1 Candidate PoolのHorizon-Specific MTP-liteでfuture-horizon補助予測の価値を確認した後、追加headを持つMTPへ進む
  - training auxiliary + speculative decodingを一体評価
- Meta Token
- Mixture-of-Depths
- AltUp
- GaLore / SWAN / RACS / Alice / AdEMAMix比較
- COAT型activation/optimizer state低bit保存
- **Role-wise Post-Training Quantization Sensitivity【Muse Glimmer参考】**
  - inference weightの量子化割当とtrain-time HTP precisionを混同せず、まずQ/K/V/O・FFN・embedding/headをsemantic role別にoffline量子化→復元してNLL感度 / saved byteを測る
  - QNN V81の対応dtype・転送量・実wallが有利な場合のみ推論実装候補へ昇格。小型V1024ではグラフ固定費・KV再計算の優先度を上回る証拠が必要
- FPTQuant / QuaRot / SpinQuant / Hadamard
- stochastic rounding
- IR-QLoRA / LR-QAT / QZO-LoRA
- Weight Reuse / Minitron / pruning + distillation
- Quality-Diversity Architecture Search
- Memory Layer / UltraMem
- **MOPD / MOPD²型distillation**
  - external teacher利用を許す別研究trackとして、T32 suffix windowやprefix再利用へ小型化
  - Muse Glimmerのtop-256 logit KL→終盤CE（95% / 5%）はteacher-target truncation対策の比較条件。まずV1024でteacherとstudentのtoken identityを一致させるか、byte-level整合を独立検証する
  - top-k以外の確率質量 / student側tailの扱いと、KLのみ・KL+CE・終盤CEの差を分離評価。**外部教師あり**の結果はon-device scratch-onlyの品質主張へ混入しない
- **Muon Turbo等の別algorithm**
  - Muownとの比較軸が揃った後に着手

## P3 — 長文脈・疎構造・RL / 独自architecture

- Cross-Layer KV Sharing / YOCO / **HySparse2 KV Bridging / DeepSeek CED**
- **HySparse2型 KV Reuse + Cross-Layer Index Sharing / CSA2**
- token-level sparse selection + forced recent window
- hierarchical sparse indexer / candidate-pool reuse
- Local / Global hybrid / Bounded Replay
  - LFM3のSWA window=256 / Global混成はT32では参照範囲の差が出ないため、T拡大後に限る。13/5/6配置を流用しない
  - Muse Glimmerの[Local(RoPE)×3 → Global(NoPE)]をT拡大後の比較候補に追加。T32ではwindow=2048がFullと等価なため採用しない
- KV low-bit storage（INT8/INT4/FP4相当）+ dequantize-before-attention
- **DSpark / DFlash / post-hoc speculative drafter**（通常KV-cache＋通常逐次decode成立後に比較。Muse GlimmerはDFlashを別学習）
- NAMM / KeyDiff / KVP
- CommVQ / ShadowKV / LaCache
- Trellis / Lattice
- Block Sparse / FlexPrefill
- QSA / DSA型 indexed sparse attention
- sparse + linear/recurrent attention hybrid
- SimpleGDN / Gated DeltaNet詳細化
- HTP/HVX専用Delta / recurrent operator
- N\:M sparsity / Sparse-BitNet
- Direct Low-Bit MatMul
- PIE / STRING / long-context position処理
- HMX直接利用
- **GRS / GAR型groupwise grading**
  - long-horizon RLを始めた場合に、pass/fail以外のtrajectory品質・短さをrewardへ入れる
- **R3 / Router freeze**
  - 現行Dense Transformerには適用先なし。MoE化した場合だけtrain/inference routing整合性の優先課題にする
- 7k+ agent environment / multi-harness RLは、現行のscratch LM architecture研究とは別track

## 今はやらない / 優先度を落とすもの

- **ReLU²**【Rejected】
  - V1024/T32/D64/FFN128/L19/H2 + Headwise G1、Original Muon条件のmatched seed1 A/Bで500/1000/1500/2000 stepを比較
  - ΔBalanced: -0.0007 / +0.0196 / -0.0005 / -0.0027
  - 品質改善・sample-efficiency改善は一貫せず、2000 stepでも実質tie
  - 現行QNN pathでは大きなruntime regressionも観測されたため、4000/8000へ昇格せず終了
  - runtime penaltyはReLU²固有算術コストとは断定しない（詳細: `docs/relu2-experiment.md`）

- **同じQNN HTP MatMul経路でのNewton–Schulz再挑戦**
  - precision failureの原因が十分に局在しているため、新しいbackend/precision機構なしの再試行は情報量が低い
- **Muon scratchのVTCM化**
  - 実測でDDR scratchより大幅に遅かった
- **FFN幅だけをさらに増やす探索**
  - FFN128の追加容量は改善するが費用対効果が小さい
- **T32のまま本格sparse attention / HySparse2 / Limiteの長文脈構成を一括移植**
  - indexer・mask・layout固定費を回収しにくい。長文脈化後でよい
  - HySparse2の主要結果は80B-A3B・32k pretrain → 256k post-trainの条件で、HexaTrainのT32/D64へ直接外挿しない
  - HySparse2のKV-cache比較にはGQA 64/4 → MQA 64/1のhead構成差も含まれるため、KV Bridging / KV Reuse単独の倍率として扱わない
  - ただし**MQAとCross-Layer Top-k Reuse診断だけは前倒し**する
  - Violettoの36 local + 12 globalという層配置もT32の根拠にはしない
- **MUDD / Value EmbeddingをViolettoと同じ規模で一括導入**
  - D64では追加graph/tensor/tableの固定費が相対的に大きい
  - residual scale → Value Residual → XSA → 限定MUDDの順で寄与を分離する
- **Limiteのactor-critic / value-model recipeを現行scratch pretrainingへ持ち込む**
  - post-training目的と現行next-token pretrainingの目的が違う。RL track開始時まで保留
- **MiMo-V2.6のRL stackをそのまま移植**
  - 1,568 prompts × 16 rollouts、multi-agent sandbox、grader cluster等はHexaTrainの現スケールと目的が違う
  - 取り込むのはoptimizer / data-mixture / distillation / reward設計の**縮約可能な原理**に限定する

## 主要LLMリリースからの差分（2026-09-26〜）

2026年9月以降の公開モデルをHexaTrainの観点で読み直すと、単発の新奇技術よりも、**同じ方向の技術が複数の大規模モデルで同時に採用され始めたこと**が重要。

| モデル | 確認できた技術 | HexaTrainでの扱い |
| --- | --- | --- |
| **LFM3-1.7B（2026-10-27発表）** | 13 gated short conv + 5 SWA(window256) + 6 global、head-wise sigmoid gate、global Partial RoPE、Sandwich Norm、Hexagon NPUを含む14環境探索 | **短畳み込み成立性をP1候補へ、混成短期A/BをP2へ**。G1は既存研究基準を維持。SWA/GlobalはT拡大後P3、Sandwich NormはRMSNorm検証後P2。公表倍率をHTP学習へ外挿しない |
| **Inkling 2 Small（2026-11-05発表）** | H1→H4の段階的なデータ配分（後半に選別済み軌跡）、NVFP4事前学習、統合RL、長時間自動研究・kernel最適化 | **train-onlyの終盤選別比較をP1成立性候補**、精度配置をP2、外部教師・RLをP2〜P3。AI実験の検証・停止はE2/Phase 16へ。H4単独の改善効果・HTPのNVFP4対応・MoEの小型効果は未確認 | 
| **Muse Glimmer 30B（2026-10-19論文公開）** | 32GB inference memory制約でDense優位（対象ladder比）、Q32/KV2 GQA、Local×3/Global×1、Local RoPE/Global NoPE、Gated Attention、same-run checkpoint soup、top-256 logit蒸留→終盤CE、重み役割別PTQ、DFlash | **checkpoint soup評価専用pilotをP1候補へ**。MQA/parameter-matched searchはP1維持、蒸留/PTQはP2、local/global・DFlashはP3。MetaのGPU倍率・推論PTQ結果をHTP学習へ外挿しない |
| **MiMo-V2.6** | AdamW pretrain → Muown mid-training、large-batch fully-async RL、1,568 prompts × 16 rollouts、GRS/GAR、MOPD²、mixed-task ratio安定化、MoE router freeze | **Muon→MuownをP0/P1へ昇格**。まずrow-geometry診断。MOPD²はP2、GRS/GARとrouter系はP3 |
| **HySparse2** | two-level KV sharing（KV Bridging + KV Reuse）、token-level sparse selection、forced local window、MQA、self/cross-decoder early-exit prefill | **本格sparseはP3据え置き**。ただしHq2/Hkv1 MQAとCross-Layer Top-k Reuse診断をP0/P1へ前倒し。generationは通常KV cacheを先に成立させる |
| **Limite 1B - Violetto** | 1B Dense、48L/D1280、10Q/2KV GQA、local/global attention、QK RMS norm、head-wise gate、XSA、Value Embedding、限定MUDD、learned residual scale、SwiGLU、tied embedding、131k context | G1継続をP0、XSA / residual scale / Value Residual / packed QKVをP1、MUDD-liteをP2、local/global長文脈をP3。正式Technical Report未公開のためtraining recipeは未確定として扱う |
| Qwen3.8-Flash-Next | Gated DeltaNet + QSA、4-way Gated Residual、N-gram Embedding、Muon | GDN hybridはP2。Gated ResidualをP2。QSAとN-gram memoryはP3で小型化 |
| GLM-5.3-Flash | 34 KDA + 11 KPool-DSA、4-stream mHC、MoE、1-layer MTP。Flash固有optimizer recipeは未公開 | KDA/DSAの直接移植はT拡大後。Muon SplitはGLM-5側の独立候補としてP1、mHCは2-stream Hres-only liteから、MTPはhorizon別adapterから試す |
| Hy4-preview | Gated DSA、IndexCache、iHC、MTP | indexed sparse attention + index reuseをP3へ。MTPのtraining/inference両用を強化 |
| DeepSeek-V4.1-Flash | CED、CSA2 Full/Reindex/Reuse、hierarchical sparse indexer、Engram、Single-Pass mHC、head-wise Muon、embedding/headのSinkhorn-balanced update、low-bit KV、DSpark | **Sinkhorn updateとWq/Wk head-wise MuonをP0/P1へ追加**。Engram-liteをP2へ前倒し。CSA2/CED/low-bit KV/DSparkは通常KV cache成立後のP3。V4.1 backbone pre-trainingはMTPではなくDSparkを別学習するため、MTP採用例として数えない |
| dots3-note Preview | 13 DSA + 33 SWA、shared MTP | sparse/dense混成layoutとMTP speculative decodingの実用例 |
| MiniCPM5-2B | 2.5B級Dense、on-device志向、学習データ群公開 | HexaTrainの小型モデル比較・data pipeline・再現性のreference |
| K2 Horizon | 0.9B〜375Bのscale family、data/code/method/intermediate checkpoints公開方針 | scale ladderと再現可能な実験protocolのreference |
| Granite 4.2 | controllable thinking、tool use | architectureではなくinference/evaluation側のbudget制御候補 |
| Ornith-1.5 / Smaug | self-generated task loop、agent trajectory中心のpost-training | P3以降のpost-training/data generation候補 |

HySparse2から特に重要なのは、**Sparse Attentionそのものより先に、KV head・KV生成元・selection indexをlayer間でどこまで共有できるかを分解して測る**ことである。HexaTrainではT32のままTop-k sparse graphを先に作らず、MQA → reuse診断 → incremental KV cache → long-context Full baseline → sparse/KV-sharingの順に進める。

Limiteから特に重要なのは、**1Bモデルの個々の部品をコピーすることではなく、追加parameterや追加MatMulを小さく保ちながらattention / residual / value経路を制御し、実行layoutも同時に最適化すること**である。

HexaTrainでは、

- ~~既存G1を4000まで延長~~【完了】~~、Limite型`2 * sigmoid`~~【identity-init lane で否定済み】
  - 残るのは **reduced-channel gate**（D64全部 vs 8 / 16 channel subset）で、
    これは **G1 baseline → candidate** の比較として行う
- packed QKVとhead split/concatのlayout最適化を品質非変更のspeed trackとして独立評価
- learned residual scale / Horizon-Specific MTP-liteを低コストquality trackとして追加（ReLU²は終了）
- XSAをzero-init learnable strengthで小さく導入
- learned residual scale / Value ResidualをMUDDより先に比較
- MUDDは全層ではなく限定2箇所程度から
- tied embeddingはV1024×D64で65,536 parameters（現行総数の約8.6%）を節約できる候補として、品質とのtrade-offを実測
- 131k / local-global attentionはT32の間は優先しない

へ落とす。

MiMo-V2.6から特に重要なのは、**Muon系を使ったこと自体ではなく、「大batchへ移る前にmid-trainingでoptimizer状態を作る」「row magnitudeとdirectionを分離する」「複数task/harnessを一つのrunへ混ぜるときsample ratioとgrader signalまで設計する」**という橋渡しの発想である。

HexaTrainではこれをそのまま巨大RLへ拡張せず、

- Original Muon checkpointからrow-norm driftを診断
- Muownをsemantic fan-out rowで実装
- effective batchを小さく段階拡大
- 複数corpusを混ぜる場合はsource ratioをidentity化
- 外部teacherを使うtrackではprefix再利用型distillationを検討

へ落とす。

参考:

- [MiMo-V2.6 Technical Report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/MiMo_V2_6_technical_report.pdf)
- [MiMo-V2.6 Official Release](https://mimo.mi.com/docs/en-US/news/latest/v2-6)
- [Muown: Row-Norm Control for Muon Optimization](https://arxiv.org/abs/2605.10797)
- [Muown Implicitly Performs Angular Step-size Decay](https://arxiv.org/abs/2606.23637)
- [Can Muon Fine-tune Adam-Pretrained Models?](https://arxiv.org/abs/2605.10468)
- [MOPD](https://arxiv.org/abs/2606.30406)
- [R3: Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)
- [Qwen3.8-Flash-Next GitHub](https://github.com/QwenLM/Qwen3.8-Flash-Next)
- [GLM-5 GitHub](https://github.com/zai-org/GLM-5)
- [Hy4-preview](https://huggingface.co/tencent/Hy4-preview)
- [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [dots3-note Preview](https://github.com/studio-dots-ai/dots3-note-prev)
- [MiniCPM](https://github.com/OpenBMB/MiniCPM)
- [IFM K2 Horizon](https://ifm.ai/)

## 最終的なHexaTrain独自技術候補

- **Heterogeneous Training Backend Planner**
  - QNN HTP / HVX / CPUをop・tensor・phase単位で選択
  - precision gateとdata-movement costを同時に扱う
- **Matrix-Optimizer Geometry Lab**
  - Original Muon / Muown / 将来AngularMuownを、row geometry・spectral norm・angular update・qualityで比較
  - semantic fan-out orientationをparameter metadata SSOTから取得
- **HVX Optimizer Backend**
  - Original Muonを最初の正式実証とし、persistent RPC arena / multi-HVX / fail-closed state publicationを一般化
  - Muownが有望ならdirection updateをHVXへ拡張
- **HTP Training Architecture Search**
  - D / F / L / H / Q-KV / head_dim / attention placement
  - G1 / XSA / residual scale / Value Residualを独立factorとして扱う（ReLU²は終了）
- **Dense Supervision Planner**
  - next-token one-hotだけでなく、same-head multi-future soft targetの重み・horizon・cache spanを探索
  - full MTP headを増やす前に、既存HTP CE graphを再利用できる範囲を最大化
- **Projection / Head Layout Planner**
  - Wq/Wk/Wvのoptimizer identityとQNN実行layoutを分離
  - packed QKV、reshape/slice/concat、selector/scatter除去をdevice latencyで選択
- **HTP/HVX Gradient Strategy Search**
  - BP / segmented BP / ZO / hybrid BP+ZO
- **Training Memory Planner**
  - FP KEEP / Quantized KEEP / spill / RECOMPUTE / backend boundary
- **QNN Graph + HVX Kernel Superoptimizer**
  - algebraic rewrite + graph partition + backend placement + device autotune
- **Tensor Representation Planner**
  - storage dtype / compute dtype / group size / transform / rounding
- **Evaluation Execution Planner**
  - batch size / graph reuse / checkpoint reuse / input packingを自動選択
- **Direct Low-Bit MatMul**
- **Hybrid Sequence Operator**
  - Attention / Skip / Gated DeltaNet / recurrentをlayer/head単位で選択
- **Reproducible Data-Mix Planner**
  - source ratio / order / cursor / curriculumをcheckpoint identityへ含める
- **FAST / BALANCED / LOW MEMORY / BEST QUALITY presetの自動生成**

---

# 基礎

## GUI / Android実行基盤

### 実装済み

- Material 3 Expressive化
- 推論GUI
- 学習中のphase / seed / step / loss / CPU・HTP担当表示
- Fwd+Backward / Adam時間表示
- model configの一般化
- checkpointを使ったHTP generation
- prepared generation engine + FORWARD_ONLY graph
- 長時間WorkManager training経路
- 4時間級soak / reliability検証

### 追加したいtelemetry

- peak / current RAM
- 累積original UTF-8 bytes/s
- RPC / kernel / pack / unpack / Aux Adam内訳
- HVX worker imbalance / pcycles
- Z-Loss / grad norm / Attention logit max

## アプリ単体化

長時間training runnerやcheckpoint/resume基盤はかなり成熟したが、**dataset原本からtokenizer/cache生成までを完全に端末UIだけで完結する部分**は引き続き別課題として扱う。

- `nicopedia_2024`等の入力directoryをアプリ内で変換
- dataset選択 → tokenizer/cache生成 → training
- checkpoint / resume / evaluation / generationを同じUIから扱う

## D / FFN Capacity — 一段落

→ **milestone達成。以後はP1のparameter-matched shape search**

この parameter-matched capacity 探索で identity を確立した時点の legacy control は
**V1024/T32/D64/FFN128/L19/H2 = 758,528 parameters**。**現在の research baseline は
この shape に `headwise_g1_sigmoid` gate を加えた 760,960 parameters である**
（gate 分 +2,432 / +0.321%）。つまり、shape / capacity は legacy control の根拠のまま確立済みであり、baseline 昇格は shape 選定の結論を変えない。

D64/FFN64 → D64/FFN128ではparametersが約25.8%増えた一方、256+256 held-outのBalanced改善は比較方法により約`0.0054〜0.0100 bpb`だった。改善は小さいが一貫しており、FFN64に多少のcapacity bottleneckがあった可能性はある。ただし次にFFN160/256へ直進する根拠は弱い。

次は総parameterを近づけて、

- D
- FFN
- L
- H
- head dimension
- Attention placement

を入れ替え、**quality / wall-time / original-byte throughput / RAM**のParetoで見る。

## Text Representation Search

→ **現行baseline確立済み。追加探索はP2**

現在の基準は決定的な**Byte BPE V=1024**。tokenizer SHA-256をcache/checkpoint/eval/generationへbindingし、異なるtokenizerのartifactはfail-closedで拒否する。

今後の候補:

### A. Raw Byte

- V=256
- 未知文字なし
- 日本語UTF-8ではsequenceが長くなる

### B. Byte BPE

- **V=1024: 現行baseline**
- V=512 / 2048 / 4096は必要なら再探索
- [BPE論文](https://arxiv.org/abs/1508.07909)
- [SentencePiece](https://github.com/google/sentencepiece)
- [Byte-level BPE](https://arxiv.org/abs/1909.03341)

### C. GBST / Charformer系

- byte入力を維持しながらlearned downsampling
- global Transformerへ渡すsequence lengthを減らす
- [Google: Efficient Sequence Modeling for On-Device ML](https://research.google/blog/efficient-sequence-modeling-for-on-device-ml/)

### D. BLT系

- entropyに応じた可変長byte patch
- 現状では実装・backward・HTP costが大きいため、GBST/簡易patchの後
- [Byte Latent Transformer](https://ai.meta.com/research/publications/byte-latent-transformer-patches-scale-better-than-tokens/)

### E. H-Net（文脈依存の学習型バイト分割）

→ **P2：PC上で小規模な数値・計算量検証を先行。HTP移植は効果確認後に判断**

- 生のbyte列をencoderで読み、学習した境界で可変長のまとまりへ圧縮し、内側のモデルで処理した後にdechunking / decoderでbyte位置へ戻す。固定BPEや、局所的な圧縮だけを目的とする方式とは異なり、分割境界そのものを文脈依存でend-to-endに学習する。
- [Cartesia「From Tokens to Bytes I」（2026-10-28）](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)では、内側のTransformerや計算量などを対応させた1-stage H-Netが、BPE基準に対して同等のvalidation bpbへ約1.28倍、OLMES上のbpbへ約2.06倍の計算効率を示した。より大規模な2-stageの比較ではSmolLM3の最終平均評価に約10分の1のデータ・計算量で到達したが、3.67B対3.08B parameterの別条件であり、HexaTrainの小規模モデルへの外挿は禁止する。
- [第2部](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)では、raw byteの汎化上の利点とBPEの系列圧縮の利点を両立しうると報告。仮説として扱い、Nicopediaの日本語UTF-8と小規模・短文脈でも成立するか独立に検証する。
- 大規模2-stage版では外側のencoder / decoderが学習FLOPsの約43%を占める。**分割による短縮が外側の処理費用を上回るとは限らない**。2026-10-28の発表で用いた改良版は公開予定とされ、[公開済みの初期H-Net実装](https://github.com/goombalab/hnet)だけで新報告の数値を再現できると仮定しない。

段階的な比較・採否条件:

1. **CPU oracle / 小規模1-stageから開始**。現行Byte BPE V1024をcontrolとし、Raw Byte / GBST / 簡易BLTと区別した独立armにする。多段H-NetやHTP実装への直行はしない。
2. **比較単位を元UTF-8 byteに固定**。文書境界・学習データ・評価集合・seedを揃え、parameter数だけでなくtraining FLOPs/original byte、圧縮率、内側・外側の計算量、総wall time、bpb、original bytes/s、peak RAMを記録する。同一条件にできない項目は差として明示する。token単位lossやstep数だけで優劣を判定しない。
3. **日本語と短文脈の効果を検証**。UTF-8多バイト文字・語境界・未知語での分割例、実効圧縮率、global sequence長を可視化する。現行T32との元byte被覆範囲の違いを明記し、文脈量の差を学習効果と取り違えない。
4. **学習・生成の正しさを先に確認**。causal性（未来byteの混入禁止）、dechunkingと復元位置、可変長境界のmask / padding、境界学習を含むbackwardの数値照合、決定的再実行、chunker設定・パラメータを含むcheckpoint identityを必須とする。
5. **HTP移植の条件**。小規模で再現可能なbpb対wall / compute改善が出た場合のみ、動的shape、graph再生成、padding・pack/unpack、CPU↔HTP同期、Forward/Backward数値誤差をmicrotestで測る。正式なG1 / HTP検証や既存の保護資産は変更せず、独立研究laneで扱う。効果が出なければP2に据え置くか見送る。

評価指標はtokenizer間で直接比較できるよう、

- **bits per original UTF-8 byte (bpb)**
- original UTF-8 bytes / model step
- original UTF-8 bytes / second
- global Transformer sequence length / 実効byte圧縮率
- encoder・chunker・decoderを含む計算量（H-Net候補）
- output projection cost
- embedding / optimizer-state bytes
- end-to-end training wall time

を中心にする。

---

# Core Transformer Block Candidates

ここは既存の外部モデルへの互換化を目的とせず、**現行V1024/D64/F128 baselineから一要素ずつ変え、QNN HTP上の速度・RAM・数値安定性・学習品質を比較する独立候補**として扱う。Forward/Backwardは原則QNN HTPを基準にし、QNN内部精度が要件を満たさない演算だけHVX等へ配置する。

## RMSNorm

→ **P1**

- [RMSNorm](https://arxiv.org/abs/1910.07467)
- Violettoはblock normとQ/Kの正規化にRMS系を使う。HexaTrain側にも`QNN_OP_RMS_NORM`の存在確認はあるが、正式baseline経路ではdevice-testedではないため、まずmicrotestを通す

比較:

- 現行LayerNorm
- RMSNorm
- weightless RMSNorm
- Zero-Centered RMSNorm

見るもの:

- Forward / Backward node数
- Reduce / centering opの数
- ms/step
- parity error
- gamma / scaleの最大値
- 深層化時の数値安定性

Limiteを根拠にQK Normまで同時変更せず、**block normだけを先に分離A/B**する。

LFM3のSandwich Normは追加候補（P2）。既存norm比較を終えてから残差加算前のbranch出力側normだけを独立因子で試し、QNN backward・reduction・activation scale・wallの増分を測る。畳み込み置換と同時に導入しない。

## FFN Activation / Gating

→ **P1**

Violetto本体はSwiGLUだが、Paradigmaのspeedrun系ではReLU²も使われている。HexaTrainでは matrix shape を変えない ReLU² を先に試したが、matched seed1 A/B で否定された（`docs/relu2-experiment.md`）。

比較順（ReLU² は negative evidence として終了）:

1. 現行ReLU FFN（control）
2. ~~ReLU²~~【Rejected】500/1000/1500/2000 で改善が一貫せず、2000 でも実質tie
3. **xIPReLU**（独立candidate。まずshort matched A/B）
4. Gated ReLU / ReGLU（独立candidate）
5. SwiGLU（独立candidate）

ReLU²のnegative evidenceはxIPReLUを直接否定しない。ReLU²で変えたのは主に正側の二次形状だが、xIPReLUは負側も捨てず、layerごとのtrainable scalar `αp / αn` で勾配形状を適応させる。

```text
x > 0:  f(x) = αp * x^2 + 0.5 * x
x <= 0: f(x) = αn * x^2 + 0.5 * x
```

論文設定は `αp = αn = 0.8` 初期化で、正値制約はsoftplus。L19なら追加parameterは38 scalarだけなので、projectionを増やすSwiGLU / ReGLUより先に「activation shapeそのもの」の寄与を低コストで切り分けやすい。一方、論文の主実験は1.1B / 3B Llamaを125B tokens学習した条件で、改善は学習後半に強くなるため、HexaTrainの小規模・短期runへそのまま外挿しない。

最初のxIPReLU A/Bでは、qualityだけでなく次を同時記録する。

- matched seed / initial weights / data orderでReLU controlと比較
- 500 / 1000 / 2000 stepのVal / Dev / Balanced
- layer別 `αp / αn` の移動量と深さ方向の分化
- `FF1 < 0` 比率、activation RMS、gradient RMS
- QNN graph node / tensor増分とfwd/bwd wall time
- ReLU²で観測したcross-phase runtime anomalyと混同しないよう、quality判定とruntime原因調査を分離

2000 stepでqualityがtieでも `αp / αn` が系統的に動き、loss trendが改善方向なら4000まで延長する。parameterがほぼ初期値のままでqualityもtieなら早期終了する。

SwiGLU / ReGLUはprojectionが増えるため、品質だけでなくHTP上のMatMul増加・Muon/Aux Adam role・checkpoint payloadを必ず測る。

参考:

- [Deriving Activation Functions Using Integration — xIPReLU](https://arxiv.org/abs/2411.13010)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Paradigma: A Retrospective on Our World Records](https://paradigma.inc/blog/a-retrospective-on-our-world-records/)

## RoPE

→ **P1**

比較:

1. 現行position方式
2. Full RoPE
3. Partial RoPE
4. 将来: layer-wise RoPE / NoPE

RoPEを採用すること自体は前提にしない。

## Zero-Centered RMSNorm

→ **P1〜P2**

Qwen3-NextでQK-Normのnorm weightが大きくなる問題への対策として採用された。

- [https://qwen.ai/blog?id=e34c4305036ce60d55a0791b170337c2b70ae51d](https://qwen.ai/blog?id=e34c4305036ce60d55a0791b170337c2b70ae51d)

比較時は、

- norm gamma max
- gamma RMS
- gradient norm
- validation NLL
- HTP/CPU差

を記録する。

---

# Hardware-Aware Architecture Search

## 基本探索

→ **P1**

現行`yuubinnkyoku/HexaTrain`のV1024/T32/D64/FFN128/L19/H2をcontrolに、総parameterを近づけたshape比較を行う。

探索parameter:

- D
- FFN
- L
- H
- Query head数
- KV head数
- head dimension
- Attentionを置くlayer
- residual / compute width
- context length
- text compression rate

評価:

- validation / development NLL
- ms/step
- Forward / Backward / Optimizer個別時間
- tokens/s / original UTF-8 bytes/s
- peak RAM
- tensor bytes moved
- graph node / tensor count
- graph create/finalize時間
- thermal / energy
- finite / QNN failure / CPU fallback
- HTP/CPU parity

### Meta MobileLLM-Flashからの教訓

- deep-and-thinが品質上有利でも、実機latencyでは不利な場合がある
- FLOPs/parameter数はlatency proxyとして弱い
- Attentionを一部layerから丸ごと外す`Skip Attention`も探索対象になり得る

参考:

- [https://arxiv.org/abs/2603.15954](https://arxiv.org/abs/2603.15954)

最初はparameter数を近づけて、

- shallow / wide
- medium
- deep / narrow

をV81で比較する。

## Attention Placement Search

→ **P0〜P1**

最初の安価な探索:

- Full Attention
- Skip Attention

例:

- AAAAA...
- AASAA...
- ASASA...
- 3層以上連続Skipは別途品質確認

その後、

- Gated Attention
- GQA
- Local
- Gated DeltaNet
- recurrent operator

へ拡張する。


LFM3型gated short convolutionへの置換は、上記Full/Skip探索の後にP1の数値・実機成立性検査を通過した場合だけP2として追加する。

## Gated Attention

→ **完了 / G1 は current research baseline（2026-10-04）**

現行HexaTrainにはすでに`headwise_g1_sigmoid`が実装され、HTP Forward/Backward、NPRTCKPTV5、resume、FORWARD_ONLY generationまで通っている。Candidate2000はlegacy controlに対しBalanced `-0.007113`で、早期500〜1000 stepでは約`-0.03`台のgainがあった。

**2026-10-04 に `headwise_g1_sigmoid` を current research baseline へ昇格した**（判定 `PROMOTE_WITH_RUNTIME_FOLLOWUP`）。詳細は [headwise-g1-gated-attention.md](headwise-g1-gated-attention.md) の `## Baseline promotion`。

現行（昇格済み）:

`O' = O * sigmoid(LN1(X) W_g)`

**この lane で今後行うこと:**

- HTP `graphExecute` overhead（現状 +9.95% median）の削減。**G1 の quality を変えない**ことが最優先。
  独立laneとして扱う。詳細は NOW の「G1 HTP runtime optimization」
- reduced-channel gate など gate variant の追加探索（`PROMOTE_G1_GATE_VARIANTS` の継続分）。
  いずれも **`headwise_g1_sigmoid` を parent として**比較する
- 既に否定済みの lane は開けない: identity init（`KEEP_CURRENT_G1`）、
  fixed 0.5（`KEEP_CURRENT_G1_LEARNED_GATE`）

Limite/Violetto実装ではper-head gateをoutput projection前へ置き、`2 * sigmoid(...)`を使う。HexaTrainではscale 1 vs 2 の分離比較を既に identity-init lane として実施済みで、`2 * sigmoid` は否定的（初期の sample-efficiency gain を失う）だった。残るのは:

- input channels D64全部 vs 8 / 16 channel subset（reduced-channel gate。**未実装**）
- gate trajectoryのsaturation / sparsity

**これらは G1 baseline に対する candidate であり、G1 より上回らなければ採用しない。**

追加演算が比較的小さいため、GDN/Sparse Attentionより先に扱う。

測定:

- Forward / Backward ms
- gate projectionコスト
- validation / development bpb
- activation RMS / max
- gate mean / std / <0.1 / >0.9
- attention sink指標
- parity error

LFM3もhead-wise sigmoid gateを出力射影の前で用いるが、既存G1に近い設計の別事例であり、G1の品質改善をLFM3から独立に再実証したものではない。

参考:

- [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708)
- [Limite vLLM implementation](https://github.com/paradigma-inc/limite-violetto)
- [HexaTrain G1 experiment](headwise-g1-gated-attention.md)

## HTP-Aligned GQA / MQA

→ **P1**

既存LLMのhead比率をコピーせず、V81実測で決める。HySparse2が64Q/1KVのMQAを採り、KV容量とtoken-sparse kernel効率を狙っていることから、HexaTrainでは**Hq2/Hkv1を最初の具体的A/B**にする。Muse Glimmer（Q32/KV2）は共有比率を強くした実例だが、簡易MLAより良かったという長文脈結果が小さなT32でのMQA優位を証明するわけではない。

現行D64/H2ではhead_dim=32。Hq2/Hkv1ならWq/Woは維持し、Wk/WvだけをD64→KV_DIM32へ縮められるため、L19全体で77,824 parametersを削減できる。

比較:

1. 現行MHA: Hq2 / Hkv2
2. **MQA: Hq2 / Hkv1**
3. 必要なら中間のGQA比率を、head数を増やすshape searchと一緒に評価
4. MQAで浮いたparameterをFFN / depthへ戻したparameter-matched model

探索:

- Q heads / KV heads / head dimension
- Wk/Wv projection時間とgradient時間
- selector/scatter/reshapeコスト
- parameter bytes / activation bytes / 将来KV RAM
- Forward / Backward双方
- validation / development bpb
- QNN/CPU parity

実装時はnumHeads一個で済ませず、`numQueryHeads / numKvHeads / KV_DIM`をconfig・parameter metadata・resource estimator・checkpoint identityへ通す。

参考:

- [GQA](https://arxiv.org/abs/2305.13245)
- [HySparse2](https://arxiv.org/abs/2609.26368)

## Cross-Layer KV / Index Reuse Diagnostics

→ **P0〜P1（実装前診断）**

HySparse / HySparse2の「full-attention layerをoracle indexerとして使い、後続layerがK/Vとselection indexを再利用する」という部分だけを、まず現行modelの観測で検証する。

L19/H2の現行graphはhead-wise attention probabilityを観測できるため、38 head mapから次を計算する。

- adjacent / 2-layer / 3-layer distanceでのTop-k Jaccard
- source Top-kがtarget layerのattention massを何%回収するか
- token Top-k vs block Top-k
- recent window + global Top-k
- sparse再正規化後のattention contextとfull contextのL2 / cosine
- layer/headごとのlocalityとattention distance分布

k=4/8/16、recent window=4/8/16を最初の小さいsweepとする。T32でreuse相関が弱ければ本格Cross-Layer KV / Index SharingはP3据え置きにし、T拡大後まで実装しない。

この診断は**新しいtraining runより先に行える**ことを重視する。

参考:

- [HySparse](https://arxiv.org/abs/2602.03560)
- [HySparse2](https://arxiv.org/abs/2609.26368)

## Tied Input / Output Embedding

→ **P1**

小型Qwen / Apple AFM / MobileLLMに加え、Violettoの公開vLLM実装でもLM headはinput embeddingを共有する。

`Embedding[V,D]` と `Output[D,V]` を共有し、

`2VD → VD`

へ近づける。

現行V1024/D64では**65,536 parameters**を削減でき、758,528 parametersに対して約**8.6%**。ただしModded-NanoGPT系ではuntied headが品質改善に使われた例もあるため、節約量だけで採用せず、

- tied baseline
- untied baseline
- 浮いた65,536 paramsをFFN / depthへ再配分したparameter-matched model

を比較する。

## MatFormer / Elastic Model Search

→ **P1〜P2**

Google MatFormer / Gemma 3n、NVIDIA Flextron / LLaMaFlexの方向。

1 checkpoint内に複数FFN幅やsubmodelをnestし、

- FAST
- BALANCED
- QUALITY

を切り出せる可能性がある。

まず独立モデルのsweepをbaselineとして作り、その後MatFormerが順位を再現できるか確認する。

参考:

- [https://arxiv.org/abs/2310.07707](https://arxiv.org/abs/2310.07707)
- [https://proceedings.mlr.press/v235/cai24e.html](https://proceedings.mlr.press/v235/cai24e.html)

## Puzzle / Distillation-Based NAS

→ **P1〜P2**

NVIDIA Puzzle:

- block候補をteacherからlocal distillation
- 候補ごとのhardware costを実測
- 全モデルをfull pretrainせず組合せ探索

HexaTrain候補block:

Attention:

- Full
- Skip
- Gated
- GQA
- later GDN

FFN:

- ReLU
- Gated ReLU
- width F32 / F64 / F96 / ...

最初はOptuna/direct sweep、その後探索空間が大きくなったら導入する。

参考:

- [https://arxiv.org/abs/2411.19146](https://arxiv.org/abs/2411.19146)

## AltUp / Representation-Compute Width Separation

→ **P2**

Google AltUp / Recycled-AltUpから、

`D_repr != D_compute`

を探索する。

例:

- D_repr=64, D_compute=16
- D_repr=64, D_compute=32
- D_repr=128, D_compute=32

表現容量とHTPが実際に処理するMatMul幅を分離できる可能性がある。

参考:

- [https://research.google/blog/alternating-updates-for-efficient-transformers/](https://research.google/blog/alternating-updates-for-efficient-transformers/)

## Data-Movement-Aware Search

→ **P1**

FLOPsだけでなく、

- transpose
- reshape
- scatter / gather
- APP_READ / APP_WRITE
- parameter upload
- activation spill
- graph boundary
- bytes read / write

を重視する。

参考:

- PFN TensorLayout
- Microsoft Ladder
- NVIDIA hardware/model co-design

## 多目的探索

→ **P1**

最初はOptuna等。

目的:

- maximize: held-out quality
- minimize: step latency
- minimize: peak RAM
- minimize: energy / thermal cost
- minimize: graph init/finalize cost

最終的にPareto frontを保存する。

---

# 学習安定化

## QK Norm

→ **P1**

Qwen3 / PLaMo等で学習安定化目的に採用。

比較:

- no QK Norm
- RMS QK-Norm
- per-head QK Norm
- Zero-Centered RMSNorm版

Qwen3-Nextでは一部norm weightが大きくなる問題が観測され、Zero-Centered RMSNorm + norm-weight decayへ移行している。

必ず記録:

- Q norm gamma max
- K norm gamma max
- gamma RMS
- max attention logit
- grad norm
- non-finite
- HTP/CPU差

## Z-Loss

→ **P1 / 最初はdiagnosticのみ**

PLaMo-100B等を参考に、

- CE
- Z-Loss
- grad norm
- max attention logit
- non-finite count

を記録。

必要なら後から`CE + λ Z`を比較。

## QK-Clip / Attention Logit Stabilization

→ **P2**

MuonClip / QK Clip等はQK-Norm・Gated Attentionで不足した場合に追加。

---

# Gradient Strategy / On-Device Training Method

HexaTrainではQNNのBackwardを明示実装できる点が強みだが、**全てをExact BPに固定する必要もない**。

## A. Exact Backpropagation

→ **baseline**

現在のHexaTrain training baselineの中心。

- exact gradient
- scratch training
- architecture比較の基準

## B. Apple MeBP型 Segmented Backprop

→ **P2（RAMが先に制約になった場合はP1へ昇格）**

`Memory-Efficient Backpropagation for Fine-Tuning LLMs on Resource-Constrained Mobile Devices`を参考に、

- layer単位にForward/Backward graphを分割
- checkpoint
- mmap / spill
- 必要layerだけload
- activationをmemory hierarchyへ逃がす

という経路を検討する。

HexaTrainでは、

`巨大1 graph`

vs

`per-layer / segment graph`

を比較する。

参考:

- [https://arxiv.org/abs/2510.03425](https://arxiv.org/abs/2510.03425)

## C. Qualcomm QZO-FF / sign-m-SPSA

→ **P2 / personalization優先**

Backwardを使わず、perturbationした2回のForwardからgradient方向を推定。

HexaTrainでは、

- Exact BP
- SPSA
- sign-SPSA
- sign-m-SPSA

を同一checkpoint / datasetで比較する。

見るもの:

- loss decrease / step
- loss decrease / second
- RAM
- energy
- total convergence time

fine-tuning / personalization用途では特に有力。

参考:

- [https://arxiv.org/abs/2411.04036](https://arxiv.org/abs/2411.04036)

## D. Google Addax

→ **P2**

First-order gradientとZeroth-order gradientを混ぜる。

HexaTrainでは将来的に、

- sample-wise BP/ZO
- layer-wise BP/ZO
- tensor-wise BP/ZO

へ拡張できるか検討。

参考:

- [https://research.google/pubs/addax-utilizing-zeroth-order-gradients-to-improve-memory-efficiency-and-performance-of-sgd-for-fine-tuning-language-models/](https://research.google/pubs/addax-utilizing-zeroth-order-gradients-to-improve-memory-efficiency-and-performance-of-sgd-for-fine-tuning-language-models/)

## QZO-LoRA / LR-QAT / IR-QLoRA

→ **P2 / personalization**

全weightではなく低rank adapterだけを更新することで、

- ZOの探索次元削減
- low-bit base model維持
- on-device personalization

を狙う。

参考:

- Qualcomm LR-QAT: [https://arxiv.org/abs/2406.06385](https://arxiv.org/abs/2406.06385)
- ByteDance IR-QLoRA: [https://arxiv.org/abs/2402.05445](https://arxiv.org/abs/2402.05445)

---

# Training Memory / Recomputation

## 目標: HTP Memory Planner

→ **P1**

各tensorについて、

```text
KEEP FP
KEEP low-bit
SPILL / mmap
RECOMPUTE


```

から実機cost最小のものを選ぶ。

統合する先行研究:

- PFN FastSA / MN-Core recomputation
- Meta MODeL
- Apple MeBP
- NVIDIA COAT
- PrismMLのmean-centered low-bit storage

## Selective Activation Recompute

候補tensor:

- Q / K / V
- attention score
- probability
- context
- Norm intermediates
- FFN pre/post activation

単純に「RAMが減るか」だけでなく、

- save/write時間
- read時間
- recompute時間
- HTP kernel効率

を測る。

## Xiaomi MiMo

- MiMo-V2.6
- **HySparse / HySparse2**
  - Full Attentionをoracle indexerとして使うKV / index reuse
  - KV Bridgingによるself/cross-decoder間共有
  - token-level sparse selection + forced recent window
  - MQAをKV圧縮軸として分離評価
- AdamW → Muown mid-training bridge
- large-batch fully asynchronous RL
- Groupwise Reward Synthesis / Advantage Redistribution
- MOPD / MOPD²
- stable mixed-task sample ratio
- router freeze / R3系のtrain-inference consistency
- 7k+ RL task environments / composable harness公開方針

HexaTrainでは特に**Muown・effective batch・MOPD²の縮約**に加え、HySparse2から**MQAとcross-layer reuse診断**を取り込む。本格Sparse / KV Bridgingは長文脈化後とし、MoE router技術は現行Denseモデルへは適用しない。

## PFN Transfer-Aware Recomputation

PFN MN-CoreではDRAM転送より再計算した方が速いケースを利用している。

HexaTrainでも、

`memory bytes saved / extra HTP recompute time`

だけでなく、**step latency自体が改善するか**を見る。

参考:

- [https://tech.preferred.jp/ja/blog/mncore-compiler-optimization-with-recompute/](https://tech.preferred.jp/ja/blog/mncore-compiler-optimization-with-recompute/)

## FastSA型自動探索

計算graph上の保存/再計算配置を自動探索。

HexaTrainでは最初はheuristic、その後simulated annealing等へ。

参考:

- [https://openreview.net/forum?id=fbpTObq6TW](https://openreview.net/forum?id=fbpTObq6TW)

## Meta MODeL型 Lifetime / Placement最適化

tensor lifetime、placement、spill、rematerialization、reduced precisionを一つの問題として扱う。

参考:

- [https://ai.meta.com/research/publications/model-memory-optimizations-for-deep-learning/](https://ai.meta.com/research/publications/model-memory-optimizations-for-deep-learning/)

## Quantized Activation Checkpointing

候補:

- FP32 / FP16相当
- INT8
- INT4
- 将来INT2
- RECOMPUTE

さらに、

- per-tensor
- per-channel
- per-group

を比較する。

NVIDIA COATでは非線形/Norm周辺で細粒度group量子化を使うため、HexaTrainでもtensor種類ごとにgranularityを変える。

参考:

- [https://research.nvidia.com/labs/eai/publication/coat/](https://research.nvidia.com/labs/eai/publication/coat/)

## Mean-Centered Activation Quantization

PrismML KV cacheのmean-centeringをactivation保存へ応用。

`x - mean → quantize → save → dequantize → +mean`

をA/Bする。

## Token-Selective / Mixed Precision Activation

Qualcomm STaMPの思想を応用し、

- 大部分token: low-bit
- 重要token: higher precision

を将来比較する。

## Graph Partition Search

巨大1 graphが必ず最速とは仮定しない。

比較:

- 1 graph / step
- Forward | Backward | Optimizer
- per-layer
- several-layer segment
- sequence chunk × layer segment

評価:

- execute latency
- APP tensor traffic
- peak RAM
- QNN internal scheduling
- create/finalize
- resume/checkpointとの相性

---

# QNN / HVX Graph・Kernel Optimization

## Heterogeneous Superoptimization

→ **P0〜P1**

HexaTrainではForward/Backward/Adamの数式をQNN opへ明示的に落とせる一方、Muon Newton–SchulzではQNN HTPの内部精度が要求を満たさず、HVX FP32が有効だった。したがって探索空間を

```text
math
  → equivalent mathematical forms
  → QNN graph candidates / HVX kernel candidates
  → boundary & layout candidates
  → V81 profiling

```

へ広げる。

対象:

- RMSNorm forward/backward
- Softmax forward/backward
- Gated Attention
- Attention backward
- FFN backward
- Adam
- Muon / matrix optimizer
- Gated DeltaNet

各variantについて、

- compile/finalize成功
- CPU oracleとの差
- non-finite / fallback
- execute / RPC / kernel latency
- pack/unpack / candidate copy
- RAM / tensor traffic
- node count / worker数

を測る。

### Muonから得た実測上の教訓

- QNNでFLOAT32 tensorを宣言しても、反復MatMulの実効数値精度がCPU FP32相当とは限らない。
- backend precision gateは「最終lossが有限」より前に置く。
- HVXは8 workerまでmatrix-level parallelismが効き、kernelではW1→W8で約6.31x、RPC込みでも約3.33xまで伸びた。
- VTCMは常に速いわけではなく、今回のMuon scratchではDDRより遅かった。
- accelerator kernelを速くした後は、host pack/unpack・FastRPC・state copyが次のボトルネックになる。

## Qwen FlashQLAからの教訓

FlashQLAではGated DeltaNetのForward/Backwardを数式のまま実装せず、hardware-friendlyになるよう代数的に再定式化している。

HexaTrainでも「同じ数学 = 同じgraph/kernel」と考えない。ただし数式rewriteでCPU oracleとの同値性を失わないことを最優先する。

参考:

- https://github.com/QwenLM/FlashQLA
- [https://qwen.ai/blog?id=flashqla](https://qwen.ai/blog?id=flashqla)

## Prism / Equality Saturation

Prismのrewrite / equivalence class / target profilingを参考にする。CUDA固有scheduleをコピーするのではなく、QNN graph・HVX kernel・host boundaryを含む候補集合に適用する。

参考:

- [https://arxiv.org/abs/2604.15272](https://arxiv.org/abs/2604.15272)

## Ladder型 Storage / Compute dtype分離

- storage dtype
- compute dtype
- conversion location
- memory hierarchy

を分けて探索する。QNNとHVX間の共有bufferでも同じ原則を使う。

## Tensor Layout / Data-Movement Rewrite

対象:

- transpose
- reshape
- head split/concat
- selector/scatter
- Q/K/V projection fusion / packed execution weight
- KV layout
- contiguous / non-contiguous representation
- QNN APP_READ/APP_WRITE
- RPC wire layout
- HVX canonical matrix layout

Muonでpack planeの不要なresize初期化を除いただけでactual optimizer update medianが`126.333 → 104.137 ms`まで短縮したため、layout/data movementは補助最適化ではなくP0/P1の研究対象とする。

Violettoの公開vLLM実装はQKVを1つのprojectionへまとめる。HexaTrainではoptimizer/checkpoint identityを壊さず、更新後にpacked execution cacheを作る方式を優先して検証する。また現行H2経路のhead selector/scatter MatMulがreshape/slice/concatより本当に速いかをV81で直接測る。

---

# Multi-Token Prediction

## Future-Mixture Supervision

→ **P2 diagnostic / MTPとは別物**

同じlanguage-model logitsに複数future targetをsoft targetとして混ぜる、

`Y = α1 onehot(t+1) + α2 onehot(t+2) + ...`

という方法は、現行HTP CE backward `dlogits=(P-Y)/N`をほぼそのまま再利用できる。ただし**一つの確率分布に複数horizonを同時に要求するため、horizonを区別できない**。

そのため、これは`Same-Head MTP-lite`ではなく**future-mixture supervision**として独立管理する。

候補:

- `1/3, 1/3, 1/3`
- `0.5, 0.3, 0.2`

実装費が非常に小さいためdiagnosticとしては残すが、これでgainが無いことを理由にMTP全体を棄却しない。

## Horizon-Specific MTP-lite

→ **P1**

HexaTrainではfull MTP headを増やす前に、**future horizonごとに小さいadapterを持ち、巨大なoutput projectionは共有する**。

最初の候補:

```text
h_t ──────────────── Wout → CE(t+1)
  └─ low-rank A2 ─── Wout → CE(t+2)
```

D64 / rank4なら`A2`を`64x4 + 4x64`で構成して約512 parameters。MTP-2だけなら総parameter増加は小さく、`t+1`と`t+2`が別logitsを持つためfuture-mixtureより本来のMTPに近い。

必要変更:

- cache / target builderを少なくとも`context+2`へ拡張
- MTP auxiliary lossとordinary next-token lossを別々に記録
- adapter parameterのoptimizer role / checkpoint identityをSSOTへ追加
- final quality判定は通常next-token bpb

順序:

1. MTP-2 rank4
2. rank / aux-loss weight sweep
3. 有望ならMTP-3
4. shared recurrent MTP / NEXTN
5. speculative decodingへ再利用

参考:

- [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
- [DeepSeek-V3](https://arxiv.org/abs/2412.19437)
- [GLM-5](https://arxiv.org/abs/2602.15763)

## MTP-1 / NEXTN head

→ **P2**

Horizon-Specific MTP-liteで「未来tokenを別horizonとして補助予測する」価値を確認した後、独立した追加head / NEXTN blockを比較する。

- [DeepSeek-V3 GitHub](https://github.com/deepseek-ai/DeepSeek-V3)
- [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780)
- [Step 3.5 Flash](https://arxiv.org/abs/2602.10604)
- [GLM-5](https://arxiv.org/abs/2602.15763)
- [Hy4-preview](https://huggingface.co/tencent/Hy4-preview)
- [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [dots3-note Preview](https://github.com/studio-dots-ai/dots3-note-prev)

MTPは単なるtraining auxiliaryではなく、**学習時の追加costを推論時のdraft token生成で回収できるか**まで一体評価する。

## Shared MTP

→ **P2後半**

GLM-5では複数段MTPでparameterを共有し、段数増加によるparameter memory増加を抑える。HexaTrainではHorizon-Specific MTP-liteの次に、同じ小blockをhorizon間で共有する方式を比較する。

## Staged MTP Expansion / Weight Copy

→ **P2後半**

Step 3.5 Flashのように、最初から多段MTPを持たず、MTP-1/2で大半を学習してから後半にweight copyしてhorizonを増やす。

## MTP → Speculative Decoding

→ **P2 / inference連携**

training中のMTP/NEXTN headをdraftへ流用し、

- acceptance rate
- extra head / adapter cost
- end-to-end latency
- TPOT
- ordinary generation quality

を測る。

MTPの採否をvalidation NLLだけで決めない。

---

# Optimizer

Optimizerは**quality / state RAM / accelerator placement / end-to-end wall time / update geometry**で比較する。現在はAdamとOriginal Muonが二本の実証済みbaselineであり、MiMo-V2.6を受けてMuownを次の主要研究候補へ上げる。

## Adam baseline

→ **production-quality control**

現行V1024/T32/D64/FFN128/L19/H2では、S4000 schedule

```text
LR 0.0022 through step 4000
→ linear decay
→ LR 0.0001 at step 8000
```

を凍結controlとして保持する。Muon/Muownやarchitecture変更の比較では、Adam側を追従チューニングして基準を動かさない。

## Muon + Auxiliary Adam

→ **formal quality baseline / production**

### Parameter split

- Muon: Wq / Wk / Wv / Wo / W1 / W2、19層で114 matrices、622,592 parameters
- Aux Adam: embedding / output / norm等、135,936 parameters
- total: 758,528 parameters（**legacy control / ungated、`attention_gate=none`**）
- **current research baseline は head-wise gate を足した 760,960 parameters**
  （Muon 114 matrices / 622,592 は不変、追加 +2,432 は Aux Adam 側）。
  gate を含む checkpoint は `NPRTCKPTV5`、ungated は `NPRTCKPTV4`。両形式とも保持する
- checkpoint: NPRTCKPTV4、Adam V3とのcross-resumeは拒否
- role / shape / fan-in / fan-outはparameter metadata SSOTから取得

### Quality evidence

8,000-step × 2 seed:

| optimizer | seed 1 | seed 2 | mean |
| --- | ---: | ---: | ---: |
| Adam S4000 Balanced | 2.413116 | 2.405908 | **2.409512** |
| HVX Muon Balanced | **2.337821** | **2.350119** | **2.343970** |
| Muon − Adam | -0.075295 | -0.055789 | **-0.065542 bpb** |

- 両seedでVal / Devとも改善
- RPC failure / fallback / non-finite=`0 / 0 / 0`
- HVX uninterrupted vs HVX resumeはbitwise PASS
- 2 seed平均約`1313.29 ms/update`

Muonは「将来候補」ではなく、architecture研究に使える正式baselineである。

### QNN HTP-native Muon

→ **BLOCKED / 同経路の再試行は停止**

QNN graph自体は成功しfinite/no-fallbackだが、Newton–SchulzのMatMulでprecision errorが増幅する。

- normalized 64x64 relative L2: 約`8.3e-4`
- NS1: 約`2.15e-3`
- NS5: 約`5.22e-2`

新しいprecision機構や別backend evidenceなしにthresholdを緩めて採用しない。

### HVX FP32 Original Muon

→ **formal baseline**

Original Muonの数学を保ったHVX FP32 W8実装。single-updateでは114/114 weight/momentum comparisonを通過し、worst maxAbs約`1.49e-8`、worst relative L2約`4.4e-8`。

長期ではCPU double oracleと同一trajectoryにはならないため、評価基準を

1. single-update correctness
2. training quality / stability
3. same-backend resume reproducibility
4. end-to-end wall time

に分離する。

## Head-wise Muon / V4.1-style QK Split

→ **P1**

DeepSeek-V4.1-FlashではQuery / Keyへhead-wise Muonを適用し、headごとに独立したpreconditionerを持たせる。これはGLM-5のMLA up-projection splitとは対象が異なるため、HexaTrainでも別candidateとして扱う。

現行H2ではWq/Wkのstored `64x64`をsemantic head単位の`64x32 + 64x32`へ分けられる。

比較順:

1. full-matrix Original Muon
2. Wq/Wkのみhead-wise Muon（V4.1-faithful）
3. 必要ならWq/Wk/Wv head-wise Muon（exploratory）

最初からHVX packingを変更せず、CPU referenceで1 / 8 / 32 step correctnessとupdate cosine / relative L2を確認する。500 stepでbpb差が確認できた場合だけbackend実装へ進む。

head別gradient RMSやmomentum RMSの差は診断材料にはするが、**scale差が小さいことだけで棄却しない**。matrixを分けることでNewton–Schulz / orthogonalizationのpreconditioner自体が変わるためである。

## Muown

→ **diagnostic完了 / P1 implementation**

MiMo-V2.6で重要な追加候補。MuownはMuonのdirection updateを残しつつ、weight matrixを

`W = Diag(g / ||R||row) R`

とみなし、**row magnitude `g`をAdam、direction `R`をMuon**で更新する。

### Row-geometry gate【済】

既存HVX Muon quality checkpointを2 seedで監査した結果、

- `corr(max row norm, spectral norm)` mean: seed1 **0.9927** / seed2 **0.9923**
- max-row-norm ratio 250→8000 median: **2.462 / 2.428**
- spectral-norm ratio median: **2.694 / 2.658**
- late mean angular updateは約0.45 rad級から約0.07 radまで縮小

となり、Muownが狙うmagnitude driftを現行HexaTrainでも明確に確認した。

詳細は [muon-row-geometry-audit.md](muon-row-geometry-audit.md) を正とする。**「まず診断する」段階は終了した。**

### Semantic rowの定義

Muownのrowは**出力neuron**に対応する。保存layoutの単純な先頭dimensionをrowとみなさない。

現行metadataの`fan_out_axis` / `fan_in_axis`を唯一のorientation sourceにする。

- `ffn_w1`: stored `[MODEL, FEED_FORWARD]` → output countはFFN側
- `ffn_w2`: stored `[FEED_FORWARD, MODEL]` → output countはMODEL側

Muon Newton–Schulzの計算都合によるtranspose orientationと、Muown magnitudeのsemantic orientationを分離する。

### 追加state

現行114 matricesの出力row総数は、

`19 × (Wq64 + Wk64 + Wv64 + Wo64 + W1 128 + W2 64) = 8,512`

Muown Algorithm 1のrow state `g / r / m_g / v_g`をFP32で持つと、

`8,512 × 4 × 4 bytes = 136,192 bytes ≈ 133 KiB`

程度。端末RAM上は第一の障害ではない。

### 実装方針

1. CPU referenceを論文Algorithm 1に忠実に実装
2. Original Muon `keller_original_64560829_fp32`を変更しない
3. Muown専用optimizer identityを追加
4. 新checkpoint schemaで`g/r/m_g/v_g`を明示
5. 1 / 8 / 32 step correctness
6. 500 / 2000 step Val/Dev
7. **Original Muon / Original Muon+WD / Muown**を同じbudgetで比較
8. 有望ならHVX direction pathへ接続

最初のA/BではNS5固定。row control以外の変更を同時に入れない。

参考:

- [Muown: Row-Norm Control for Muon Optimization](https://arxiv.org/abs/2605.10797)
- [MiMo-V2.6 Technical Report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/MiMo_V2_6_technical_report.pdf)

## Sinkhorn-Balanced Embedding / Prediction Head Update

→ **P1**

DeepSeek-V4.1-Flashでは、主要matrixをMuon、非行列parameterをAdamWとしつつ、token embedding / prediction head / Engram embeddingをmomentum + Sinkhorn-balanced updateへ分離している。

HexaTrainでは現行metadata上、

- `token_embedding`: 1024 × 64 = 65,536
- `output_projection`: 64 × 1024 = 65,536
- 合計: **131,072 parameters**
- 現Aux Adam総数: 135,936 parameters
- 対象比率: **約96.42%**

であり、Aux Adamのほぼ全stateを占める。

実装では保存layoutをそのままrow semanticsとみなさない。token embeddingではvocabulary axisがaxis 0だが、output projectionではvocabulary axisがaxis 1である。parameter metadataへ**semantic vocabulary axis / feature axis**を追加し、optimizer側で名前判定しない。

最初の比較:

1. current Auxiliary Adam
2. Nesterov / momentum only
3. momentum + Sinkhorn balancing

1 / 8 / 32 stepのCPU reference correctness後、500 / 2000 step Val/Devへ進む。品質だけでなく、

- optimizer-state bytes
- update norm / row・column norm
- CPU wall time
- QNN/HVX boundaryへの転送bytes
- checkpoint state増減

を測る。

FP32 stateでAdamの`m+v` 2本をmomentum 1本へ置き換える場合、この2行列だけで約**512 KiB**のoptimizer-state削減余地がある。tied embedding候補とは効果を混ぜず、まずuntied baselineのままoptimizer差だけを測る。

## AngularMuown

→ **P2**

Muownの後続解析では、direction parameterのrow normが育つことで、同じ加算updateでも実際のrow方向回転角が小さくなり、**暗黙のangular step-size decay**が生じると解釈される。

HexaTrainでは先にMuown/Original Muonへangular telemetryを追加し、

- row norm
- update angle
- bpb改善速度

の関係を見る。明確な減衰が品質停滞と結び付く場合のみAngularMuownを実装する。

参考:

- [Muown Implicitly Performs Angular Step-size Decay](https://arxiv.org/abs/2606.23637)

## Adam → Muon / Muown移行

→ **P2 / checkpoint transferを使う場合のみ**

現行のscratch Muon baselineにはoptimizer mismatch問題は直接当たらない。一方、将来Adam-pretrained checkpointをMuon/Muownへ切り替える場合、naive switchでpretrained knowledgeを崩す可能性が報告されている。

比較:

- Adam continue
- Adam → Muon
- Adam → Muown
- 必要なら短いmid-training bridge

同一parent checkpointからbranchし、1/8/32/100/500 stepでbpb、parameter displacement、forgetting指標を測る。

MiMo-V2.6はAdamW pretrainingからMuown mid-trainingを挟んでlarge-batch RLへ移っており、**optimizer変更を独立した移行stageとして扱う**実例として参考にする。

参考:

- [Can Muon Fine-tune Adam-Pretrained Models?](https://arxiv.org/abs/2605.10468)

## Effective Batch × Optimizer

→ **P1〜P2**

MiMo-V2.6 Technical Reportは、大batch側でAdamWの最適化効率が落ち、matrix-aware optimizerが有利になる観察をMuown移行の理由にしている。

HexaTrainでは規模が桁違いなので、その結論をコピーしない。physical B8を基準に、

- B8 × accumulation 1
- B8 × accumulation 2
- B8 × accumulation 4
- B8 × accumulation 8

を候補にし、**同一token / original-byte budget**でAdam / Muon / Muownを比較する。

見るもの:

- bpb / byte
- bpb / wall time
- optimizer update回数
- Forward/Backward回数
- peak RAM
- gradient norm / noise proxy
- row geometry

## Quantized Adam / COAT-like

→ **P2**

Muon/Muownと比較基準を揃えた後、Adam state RAMがscale制約になった時点でFP16/INT16/INT8 stateとDynamic Range Expansionを比較する。

参考:

- [NVIDIA COAT](https://research.nvidia.com/labs/eai/publication/coat/)

## Gradient Multi-Normalization / SWAN

→ **P2**

stateless training候補。Adam / Muon / Muownの実測基準が揃った後、loss/secondとstate RAMで比較する。

## RACS / Alice

→ **P2**

低state optimizer候補。

## GaLore / 8-bit GaLore

→ **P2**

low-rank投影でstate削減。SVD/basis updateをQNN/HVX/CPUのどこへ置くかもコストに含める。

## AdEMAMix

→ **P2**

Adam系の比較候補。state増加とのtrade-offを見る。

## Turbo Muon / 別Muon variants

→ **P2後半以降**

Original Muonの正式baselineが成立したため実験可能ではあるが、MiMo-V2.6を受けた次の情報量はMuownの方が高い。Muon → Muown → 必要ならAngularMuownを先に比較し、その後に別Muon familyへ進む。

---

# Meta Token

→ **P2**

- [Step 3.5 Flash §A.3](https://arxiv.org/abs/2602.10604)

training sample先頭へ、

- content type
- language
- domain
- source

等をmetadata tokenとして付与。

例:

`<type=code><lang=ja><domain=cpp> ...`

metadata自身のlossをmaskし、本文予測の条件として利用する方式も比較。

追加計算量が小さいため、モデル基本構造確定後に試す。

---

# Attention Block

## Attention Normalizer Search

→ **P1〜P2**

比較:

### Softmax

baseline。

### Sigmoid Attention

Appleの研究。

- row-wise normalization/reductionが不要
- HTPで有利かは実測

参考:

- [https://machinelearning.apple.com/research/sigmoid-self-attention](https://machinelearning.apple.com/research/sigmoid-self-attention)

### ReLU / FLARE系

Google Research。

- SoftmaxをReLU系へ
- mobile/edge向けの演算簡略化

参考:

- [https://research.google/pubs/flare-fine-tuned-long-context-acceleration-with-relu-enhanced-fire/](https://research.google/pubs/flare-fine-tuned-long-context-acceleration-with-relu-enhanced-fire/)

測定:

- Forward
- Backward
- node数
- reduction数
- NLL
- 数値安定性

## Per-Head QK Norm

QK Normの粒度をhead単位でも比較する。

## Partial RoPE

→ **P1〜P2**

候補:

- 100%
- 50%
- 25%
- 0%

Qwen3-Nextはhead dimensionの一部のみRoPEを使う。

LFM3はGlobal Attentionの高周波側半分にRoPE、SWAにはFull RoPEを使用。T32ではまず現行position方式 / Full / Partialを単独で比較し、層別化はT拡大後に回す。

短いTでは効果が見えにくいため、速度だけ先に測り、

長文脈品質評価はT拡大後。

## Attention Output Gate / Head-wise Gate

→ **P0**

詳細は上のGated Attention節と[実験記録](headwise-g1-gated-attention.md)を正とする。Limiteを受けた追加比較は`2 * sigmoid`、identity init、reduced gate channels。

## Exclusive Self Attention / XSA

→ **P1**

XSAはattention outputから現在token自身のvalue方向成分を除き、context由来成分を使わせる方向の補正。

HexaTrainでは固定100%除去ではなく、

`Y' = Y - tanh(alpha[l,h]) * proj_vself(Y)`

のlearnable strengthを使い、`alpha=0`初期化でbaselineと同じforwardから開始する。

順序:

1. CPU oracle + gradient check
2. 6層subset
3. 全19層
4. G1との組み合わせは単独効果確認後

T32では長文脈論文のgainを外挿せず、bpb / wall time / parityで採否を決める。

参考:

- [Exclusive Self Attention](https://arxiv.org/abs/2603.09078)
- [Limite vLLM implementation](https://github.com/paradigma-inc/limite-violetto)

---

# Residual / 層間接続

## Learned Residual / Branch Scale

→ **P1**

Violettoのlearned joinから、まず各layerごとに

`x' = lambda_resid * x + lambda_branch * branch`

を使い、`lambda_resid=lambda_branch=1`でidentity initializationする。attention側2 scalar + FFN側2 scalarなら19層で76 scalar程度。

MUDDやmulti-stream residualより圧倒的に安いため、深さ19の情報流改善を調べる第一候補。

## Value Residual / Value Routing

→ **P1〜P2**

別value embedding tableを増設する前に、既存layerのVを再利用する。

- `V_l' = V_l + beta_l * V_0`
- `V_l' = lambda_l * V_l + beta_l * V_0`
- 3〜4層おきだけvalue residual

参考:

- [Value Residual Learning](https://arxiv.org/abs/2410.17897)
- [Limite vLLM implementation](https://github.com/paradigma-inc/limite-violetto)

## 2-Stream Constrained Residual Mixing

→ **P2**

GLM-5.3-Flashの4-stream mHCをそのまま移植しない。まず**residual stream mixingの効果だけ**を小さく切り出す。これはfull mHCの実装・再現とは区別する。

最小候補は2 streamで、mixingを

```text
H = [ a    1-a ]
    [1-a    a  ]
```

のような2x2 doubly-stochastic形へ制限する。`a≈1`から始めればidentityに近く、一般のSinkhorn iterationや大きいprojectionを最初から必要としない。

比較順:

1. ordinary residual
2. learned scalar residual / branch scale
3. 2-stream constrained residual mixing
4. **Single-Pass-inspired variant**: layer `l`で作ったmixing coefficientをlayer `l+1`で消費し、同一block内のdata dependencyを減らす
5. read/write gateを含む2-stream
6. 必要なら4-stream mHC

Single-Pass-inspired variantはV4.1 mHCの完全再現ではなく、**coefficient生成と適用を1 blockずらしてkernel pass / activation memory trafficを減らせるか**だけを切り出す。

見るもの:

- activation RAM / tensor数
- extra memory movement
- Forward/Backward latency
- gradient flow / norm
- bpb
- HTP/CPU parity

## MUDD-lite / Dynamic Dense Residual Mixing

→ **P2**

Violetto同様に全層へ入れず、

- 2箇所程度
- 3 taps
- 小さいinternal width

から始める。

順序は**Learned Residual Scale → Value Residual → 2-stream constrained residual mixing → MUDD-lite**。

参考:

- [MUDDFormer](https://arxiv.org/abs/2502.12170)

## Gated Residual / Multi-Stream Residual

→ **P2**

Qwen3.8-Flash-Nextの4-way Gated Residualを縮小し、

- ordinary residual
- 1-stream + scalar/channel gate
- 2-stream gated residual
- later 4-stream

の順で増やす。

2-stream constrained residual mixingとの違いは、mixing制約より**動的read/write gate**を主題にすること。

参考:

- [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next)

## Attention Residuals / AttnRes

→ **P3**

固定`x = x + layer(x)`ではなく、過去layer出力を深さ方向Attentionで混合。

- [Attention Residuals](https://arxiv.org/abs/2603.15031)
- [Moonshot Repo](https://github.com/MoonshotAI/Attention-Residuals)
- [Kimi K3](https://arxiv.org/abs/2607.24653)

## Manifold-Constrained Hyper-Connections / mHC

→ **P3以降**

- [mHC](https://arxiv.org/abs/2512.24880)
- [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)

単一residual streamを複数経路へ拡張し、混合行列へmanifold制約を掛ける。巨大モデル側で実用例は増えたが、HexaTrainではgraph/tensor/data-movement固定費が相対的に大きい。

**2-stream constrained residual mixingでresidual mixing自体のgainを確認できた場合のみfull mHCへ進む。**

---

# Attention Architecture

## Full / Skip

→ **P0〜P1**

Meta MobileLLM-Flash型。

特殊sparse kernelなしで、Attentionを置くlayerそのものを減らす。

## Multi-Scale Local Attention

→ **P3**

Tが大きくなってから。

## Local / Global Hybrid

→ **P2〜P3（実装はT拡大後、P3優先）**

Gemma 3の`5 local : 1 global`に加えて、Muse Glimmerの`3 local(RoPE) : 1 global(NoPE)`を長文脈時の独立候補とする（2026-10-20論文§2）。各要素はlocal window / global frequency / RoPE/NoPEを別因子で比較する。

現在T=32ではwindow=2048のLocalがFullと同じ参照範囲なので**着手しない**。

## Shared K=V / MQA系

GQA / MQAの一部として比較。

## Cross-Layer KV Sharing

→ **P2**

Apple AFM / Gemma 3n / Hymbaで実用例。

一部layerでK/V projectionとcacheを共有する。

効果:

- KV RAM
- K/V projection MatMul削減
- prefill短縮可能性

## YOCO

→ **P2〜P3**

Microsoft。

global KVを一度だけ作り、後段layerで共有。

Cross-Layer KV Sharingのさらに強い比較対象。

参考:

- [https://www.microsoft.com/en-us/research/publication/you-only-cache-once-decoder-decoder-architectures-for-language-models/](https://www.microsoft.com/en-us/research/publication/you-only-cache-once-decoder-decoder-architectures-for-language-models/)

## Hybrid Attention Layout

→ **P2〜P3**

layer単位:

- Full
- Skip
- Local
- Gated DeltaNet
- recurrent

## Search-Based Attention Layout

→ **P2〜P3**

最初:

- Full / Skip

次:

- Full / GDN

その後:

- Local / recurrent / sparse

## QSA / DSA型 Indexed Sparse Attention

→ **P3**

2026年8〜9月の公開モデルでは、単なる固定window sparseより**小さなindexerで重要blockを選ぶ方式**が目立つ。

- Qwen3.8-Flash-Next: Gated DeltaNet + Qwen Sparse Attention（QSA）、micro-block選択
- Hy4-preview: Gated DSA + IndexCache
- DeepSeek-V4.1-Flash: sparse attention + compressed indexer
- dots3-note Preview: 13 DSA + 33 sliding-window attention

HexaTrainでは長文脈化後、最初から複雑なlearned sparsityを作らず、

1. fixed block size
2. fixed Top-K budget
3. cheap score/indexer
4. block Gather
5. Full Attention teacherとのA/B

から始める。

測定:

- indexer Forward / Backward ms
- TopK / Gather / Scatter ms
- selected KV bytes
- attention本体ms
- recall / validation NLL
- `indexer overhead > saved attention cost`になっていないか
- layer間でindexを再利用した場合の効果

IndexCacheは**Cross-Layer Index Sharingの実モデル側の根拠**として扱い、QNN上でindex再計算よりcache/reuseが速いかを測る。

参考:

- [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next)
- [Hy4-preview](https://huggingface.co/tencent/Hy4-preview)
- [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [dots3-note Preview](https://github.com/studio-dots-ai/dots3-note-prev)

## FlexPrefill型 Head-Adaptive Attention

→ **P3**

ByteDance Seed。

head / inputごとにsparsity patternとbudgetを変える。

Tが十分大きくなってから。

参考:

- [https://arxiv.org/abs/2502.20766](https://arxiv.org/abs/2502.20766)

## Mixture-of-Depths

→ **P2**

Google DeepMind。

固定capacity `k` tokenだけをlayerで処理し、残りをskipする。

static tensor shapeを維持できるのがQNN向き。

ただしTopK / Gather / ScatterのHTP costを必ず測る。

参考:

- [https://arxiv.org/abs/2404.02258](https://arxiv.org/abs/2404.02258)

## Evolutionary Data-Flow Search

SakanaのData Flow Spaceの考え方を転用。

各layer/headのsequence operatorを探索する。

## Cross-Layer Attention

長文脈時の候補。

---

# Linear / Recurrent Attention

2026年8月のQwen3.8-Flash-Nextは`Gated DeltaNet + QSA`、GLM-5.3-Flashは`sparse + linear attention`を採用した。巨大モデル側でも**Attentionを全layerで同じ形に固定せず、線形/recurrent系と疎Attentionを組み合わせる**方向が強まっている。

HexaTrainではこの事実を「GDNを採用すべき」という結論ではなく、**Hybrid Sequence Operator Searchを優先する根拠**として扱う。

## recurrent memory head

→ **P2〜P3**

Attention以外の固定state型sequence operatorを比較する入口。

## SimpleGDN

→ **P2 / architecture migration優先**

GLM-5系で重要なのは、linear/recurrent operatorをscratchで一から学習することより、**既存Dense AttentionのQ/K/Vを可能な範囲で再利用してcontinued trainingへ移る**発想。

HexaTrainでは、

1. formal Dense checkpointをparentにする
2. existing Q/K/V/O weightを可能な限り再利用
3. 新しいgate/state parameterはzero-effect / identity寄りで初期化
4. 変換直後のforward deltaをCPU oracleで測る
5. 500 / 2000 step adaptation
6. scratch SimpleGDNはmigration候補が有望な場合の確認実験

とする。

Full Attention → Skipで不要層を先に探し、**Skipで品質が落ちるがFull Attentionほどの計算が不要そうな位置**をSimpleGDN置換の第一候補にする。

## Gated DeltaNet

→ **P2**

Qwen3-Next / Qwen3.5/3.6に加え、Qwen3.8-Flash-Nextでも主要sequence operatorとして採用。

元技術はNVIDIA Research等のGated Delta Networks。

SWGDN（2026-11-30追加参照）は、状態に流れ込む学習ペアの構成（short convをsliding-window attentionによる内容依存の局所集約へ置換）だけを変え、状態更新式もchunkwise並列アルゴリズムも変えない。既存GDN kernelをそのまま再利用できるため、HTP/HVX移植時の差分が局所集約部に限定される点を移植費用の評価軸とする。

比較:

- Full Attention
- Gated Attention
- Gated DeltaNet
- 3 GDN : 1 Attention hybrid
- SWGDN（short convをsliding-window attentionへ置換、2026-11-30）

見るもの:

- Forward / Backward
- state RAM
- sequence scaling
- recall
- parity

参考:

- [https://research.nvidia.com/publication/2025-04_gated-delta-networks-improving-mamba2-delta-rule](https://research.nvidia.com/publication/2025-04_gated-delta-networks-improving-mamba2-delta-rule)
- [https://qwen.ai/blog?id=e34c4305036ce60d55a0791b170337c2b70ae51d](https://qwen.ai/blog?id=e34c4305036ce60d55a0791b170337c2b70ae51d)
- [One Token, Many Lessons / SWGDN（arXiv 2611.33257）](https://arxiv.org/abs/2611.33257)（2026-11-30追加）

## Kimi Delta Attention / KDA

→ **P3 / context拡大後**

GLM-5.3-Flashで34/45層を占める主要sequence operatorだが、現行T32では有限recurrent stateの利点を固定費が上回る可能性が高い。

HexaTrainでは、

- SimpleGDN
- Gated DeltaNet
- Attention/GDN hybrid

を先に成立させ、T64/T128/T256のcontext curriculumでsequence scalingを測ってからKDAへ進む。

KDAを試す場合も大規模実装をコピーせず、

- recurrent state bytes
- chunk size
- gate granularity
- forward/backward node数
- state update precision
- HTP/HVX placement

をV81向けに独立探索する。

参考:

- [Kimi Linear / KDA](https://arxiv.org/abs/2510.26692)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)

## Hymba Hybrid-Head

→ **P2**

同一layerのheadを、

- Attention heads
- recurrent / SSM heads

に分ける。

layer-wise hybridより細かい探索。

さらにHymbaではmeta tokens / cross-layer KV sharingも併用される。

参考:

- [https://research.nvidia.com/publication/2025-04_hymba-hybrid-head-architecture-small-language-models](https://research.nvidia.com/publication/2025-04_hymba-hybrid-head-architecture-small-language-models)

## Nemotron-H型 Hybrid

→ **P2〜P3**

少数Attention + 多数Mamba/recurrent layer。

`Attention Skip`のskip部分をrecurrent operatorへ置換する発展として扱う。

## Griffin / RecurrentGemma

→ **P2**

Google DeepMind。

gated linear recurrence + local attentionの強い比較対象。

参考:

- [https://arxiv.org/abs/2402.19427](https://arxiv.org/abs/2402.19427)

## HTP専用Delta Attention

→ **P3 / 独自候補**

Gated DeltaNet等の標準baselineを先に実装・比較した後、

- QNN op数
- recurrent state layout
- elementwise/reduction構成
- V81 shape

に合わせて簡略化した独自variantを設計する。

---

# Learned Memory Eviction / KV Memory

長文脈では「一つのKV圧縮法」にまとめず、問題を分解する。

```text
WHAT to store?     → Cross-Layer KV / YOCO
WHICH to keep?     → KeyDiff / NAMM / KVP
HOW to compress?   → INT4 / CommVQ / low-rank / Trellis
WHERE to place?    → ShadowKV / RAM hierarchy
WHEN to reposition?→ PIE / STRING


```

## NAMM

→ **P3**

Sakana AI。

attention historyからtokenをkeep/forgetするlearned policy。

## HTP-NAMM Lite

まずは、

- EMA(attention received)
- recent attention
- token age

等の安いscoreで比較。

## KeyDiff

→ **P3**

Qualcomm。

Key同士のcosine similarityから特徴的なKeyを残すtraining-free eviction。

NAMMより先に試せる。

## KVP

Appleのper-head policy系。

学習policyを使うKV evictionとして比較。

## CommVQ

→ **P3**

Apple。

RoPEと可換になるようなvector quantizationでKVを強く圧縮。

## ShadowKV

→ **P3**

ByteDance Seed。

- hot/low-rank/index情報
- cold value cache

を異なるmemory階層へ置く考え。

HexaTrainではHTP / RAM / 将来UFSの階層へ読み替える。

## LaCache

→ **P3**

NVIDIA。

token方向だけでなくlayer方向にもcache budgetを配分する。

## Trellis / Lattice

→ **P3**

Google。

- Trellis: KVを固定サイズmemoryへlearned recurrent compression
- Lattice: 重複方向を抑え、新規情報中心にmemory更新

## PIE / STRING

→ **P3**

ByteDance。

- PIE: RoPE付きK cacheのpositionを再変換して再利用
- STRING: relative position分布を再配置して長文脈外挿を改善

---

# Multi-Matrix / Output Projection候補

## Multi-Matrix Factorization Attention

→ **P3以降**

- [MFA](https://arxiv.org/abs/2412.19255)
- [Step-3](https://arxiv.org/abs/2507.19427)
- [Step-3 GitHub](https://github.com/stepfun-ai/Step3)

## Grouped Low-Rank Output Projection

→ **P3以降**

- [DeepSeek-V4](https://arxiv.org/abs/2606.19348)

head groupごとにlow-rank projectionを挟んでからDへ戻し、`Wo`計算を減らす候補。

---

# Compressed Attention

## Compressed Sparse Attention / CSA

→ **P3**

- [DeepSeek-V4](https://arxiv.org/abs/2606.19348)

`複数token KV → compressed KV → indexer → Top-K → Sparse Attention`

直近tokenは生KVを別branchで保持。

## Heavily Compressed Attention / HCA

→ **P3**

強くKVを圧縮し、Indexerを使わず圧縮KV全体へDense Attention。

候補:

- 4 token → 1 compressed KV
- 16 token → 1 compressed KV
- 直近32 token → 生KV

---

# Sparse Attention

Qwen3.8-Flash-Next、GLM-5.3/5.3-Flash、Hy4-preview、DeepSeek-V4.1-Flash、dots3-note Previewまで、**sparse/indexed attentionは長文脈の実用系モデルで連続して採用**されている。

ただしHexaTrainの現在の短いTではindexerやGatherの固定費が支配的になりやすい。したがってP3据え置きで、Tを伸ばした段階で**Full / Local / Block Sparse / Indexed Sparse**を同一HTP graph条件で比較する。

## Streaming-Aware Attention

→ **P3**

- [LongCat Sparse Attention](https://arxiv.org/abs/2608.01662)
- [LongCat-2.0](https://github.com/meituan-longcat/LongCat-2.0)

理論FLOPsよりmemory accessの連続性を重視。

## Block Sparse GQA

→ **P3**

- [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)
- [MSA](https://github.com/MiniMax-AI/MSA)

token単位でなく連続block単位で選択し、不規則Gatherを減らす。

## Hierarchical Indexing

→ **P3**

1. 粗いblock選択
2. block内部を詳細選択

## Cross-Layer Index Sharing

→ **P3**

K/Vそのものではなく、`どのtoken/blockを見るか`をlayer間共有。

- [You Only Index Once](https://arxiv.org/abs/2606.06467)

## Indexer Distillation

→ **P3**

1. Full Attention modelを学習
2. 本体固定
3. Indexerだけ蒸留
4. Sparseへ切替
5. 全体追加学習

## Spectral-Aware Block Selection

→ **P3後半**

RoPE後のQ/Kを単純mean poolingすると位置の高周波成分を失う可能性があるため、low/high frequencyを分けてblock importanceを推定する方向。

- [Prism: Spectral-Aware Block-Sparse Attention](https://arxiv.org/abs/2602.08426)

Tが十分大きくなってから。

---

# Memory

## N-gram Embedding / Engram-lite / MicroEngram

→ **P2**

- [Engram](https://arxiv.org/abs/2601.07372)
- [Engram GitHub](https://github.com/deepseek-ai/Engram)
- [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next)
- [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

Qwen3.8-Flash-NextとDeepSeek-V4.1-Flashはいずれも、**計算量を大きく増やさず静的memory容量を増やす**方向としてN-gram lookupを採用している。V4.1ではEngramをearly layerへ置き、lookup可能なmemoryをbackbone計算とは別軸で増やしている。

HexaTrainでは巨大tableをコピーせず、最初は

`TRAIN-only n-gram statistics → top-K explicit entries + hashed tail → small lookup → early single insertion`

という**MicroEngram**から始める。validation / Dev / finalをtable構築へ混ぜず、dataset/tokenizer identityとtable build identityをcheckpointへ結び付ける。

初期候補:

- bigram / trigram
- 4K / 8K / 16K entries
- memory width 8 / 16 / 32
- 高頻度n-gramはexplicit slot、低頻度long tailだけhashed bucketへ送るfrequency-aware variant
- causal convolutionなし
- 1箇所だけ挿入
- CPU/host lookup + prefetchを最初のoracleとする

特に比較したいのは、**出力語彙を増やさず入力側memoryだけ増やす案**である。Byte-BPE V1024のままMicroEngramを足す場合、V2048 / V4096のようにoutput projectionとsoftmax/CEまで拡張せずに容量を増やせる。

比較軸:

- table bytes / optimizer-state bytes
- hit/access pattern / explicit-hit率 / hashed-tail衝突率
- APP/HTP transfer bytes
- mmap / host-backed table
- prefetch有無
- NLL / ordinary next-token bpb / generation quality / added latency
- tokenizer方式（byte-BPE）との相互作用
- **V1024 + MicroEngram vs V2048 / V4096**をparameter / application-visible memory budgetで揃えた比較
- 同parameter増のFFN / depthとのparameter-matched比較

table sizeを増やしたときはtraining lossだけを見ない。大規模系ではlookup容量増とdownstream gainが単調一致しない可能性があるため、Val/Dev bpbと生成品質を独立に残す。

Engram / N-gramを**静的・連想memory**、recurrent memoryを**動的memory**として別軸に扱う。758k scaleでの効果は大規模モデルから直接外挿せないため、P1へ上げずP2のsmall oracleから始める。

---

# 低精度化

## 原則

「モデル全体をINT4」のような1個のdtypeで考えない。

探索対象:

- tensor/op
- storage dtype
- compute dtype
- scale granularity
- group size
- outlier transform
- rounding
- QAT recipe

## Operation / Tensor-Wise Precision Search

→ **P2**

Inkling 2 Smallの事前学習はNVIDIA GB300上でNVFP4を採用した。[詳細recipeは2026-11-13に「End-to-End 4-Bit Training」として公開](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)され、forwardはMoE expert層のみNVFP4、backwardはMXFP8への再量子化＋確率的丸め、末尾16.6%の層はMXFP8、通信はRHT＋S2F6という構成である。これは**HTP V81のNVFP4直接対応や、学習すべての演算を4bitで処理できる根拠ではない**。新しいformatを一括導入せず、storage dtypeとcompute dtype、scale、丸め、勾配の誤差をop単位で検証する。Muon NS5の正式HVX FP32経路は変更せず、HTP MatMulの既知の誤差増幅を回避する。


Muse Glimmerの§7.1は**学習後の推論重み**についてQ4_K/Q5_K/Q6_Kをrole別に割り当て、校正KLの増分 / 節約byteを比較した。HexaTrainではまずoffline fake-quant感度・bpb・復元誤差を確認し、V81の対応形式・graph固定費・推論実wallを別途確認する。**学習activation / backward / optimizerの数値精度保証とは扱わない**。

候補例:

- QKV projection
- QK MatMul
- Attention normalizer
- AV MatMul
- FFN
- RMSNorm
- LM head
- gradient
- optimizer m/v
- checkpointed activation

Apple / PLaMo / NVIDIAの結果から、SoftmaxやLM head等は高precisionに残した方がよい場合がある。

## INT2 / Ternary Baseline

→ **P2**

比較:

### Apple Balanced 2-bit

`{-1.5s, -0.5s, +0.5s, +1.5s}`

- learnable scale
- balanced zero-centered levels
- weight decay等のrecipeも比較対象

### BitNet b1.58

`{-s, 0, +s}`

training from scratch向けの強いternary baseline。

### Ordinary INT2

QNN/HTPで実際に使える表現へ合わせる。

重要:

低bit「保存形式」とHTPが実際に使うcompute kernelは分けて検証する。

## Progressive Quantization

Qualcomm UPQを参考に、

`FP → INT4 → INT2`

の段階的学習を比較する。

## QAT Oscillation Monitoring

QualcommのQAT oscillation研究から、

- quantized value flip count
- flip rate / parameter group

を記録。

必要ならdampening / iterative freezingを比較。

## Scale Granularity

候補:

- per-tensor
- per-channel
- group 16 / 32 / 64 / 128 / 256
- micro-block

Meta mobileはgroup=32、PrismML等では128の例があるが、V81で探索する。

NVFP4（group 16・E4M3 scale）では、16×16 tileへの統一スケールは外れ値で小値が潰れて精度劣化が大きく、1×16のまま転置時に再量子化する構成が報告されている（[Thinking Machines 2026-11-13](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)）。group sizeとscale factorの精度（E4M3 vs E8M0）を別軸で測る。

## Quantization-Friendly Reparameterization

→ **P2**

比較:

- mean center
- Hadamard
- QuaRot
- SpinQuant
- FPTQuant

目的:

outlierを分散/変換し、同じbit数でも量子化誤差を減らす。

## Stochastic Rounding

→ **P2**

NVIDIA NVFP4 training等を参考に、

- nearest
- stochastic

を比較。

小さいgradientが低bit丸めで系統的に消える問題を抑えられるか見る。

丸めのbiasも別軸で測る。backwardはバッチ方向の平均化でランダム誤差は薄まるが、一方向に偏る丸めは層・ステップをまたいで蓄積する。[Thinking Machines 2026-11-13](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)は、forwardのテンソルをdequant→転置→確率的丸めで再量子化し、期待値一致を保つ構成を報告している。Blackwellは確率的丸めを命令で持つが、V81ではHVX実装のコストを見積もる。

## COAT-Style Activation / Optimizer Compression

低bitをMatMulだけに限定せず、

- saved activation
- Adam m/v

にも適用。

## STaMP / Token-Wise Mixed Precision

→ **P2〜P3**

一部tokenだけ高precisionに残す。

## IR-QLoRA / LR-QAT

→ **P2**

低bit base + low-rank adaptation。

ByteDance IR-QLoRA:

information retentionを基準にquantizerを補正。

Qualcomm LR-QAT:

low-rank parameterだけでQAT。

## Ladder-Style Storage/Compute dtype

storage bit数とcompute bit数を分離し、変換位置を探索。

## HTP Direct Low-Bit MatMul

→ **P3 / 独自候補**

比較:

A. packed low-bit → FP/INTへ展開 → MatMul

B. packed low-bit → native higher-bit primitiveへ変換

C. custom packed/LUT/bitwise path

Microsoft T-MAC / Ladderを設計参考にする。

## N\:M Sparsity × Ternary

→ **P3**

Sparse-BitNet / SlideSparseの方向。

QNN HTPで対応primitiveが確認できる場合のみ優先度を上げる。

---

# Model Scaling / Weight Transfer

## Low-Disruption Architecture Migration

→ **P1〜P2 / research protocol**

新architecture候補を毎回scratch 8,000-stepで比較せず、既存formal checkpointからweight / stateを可能な限り継承して短いcontinued trainingへ移す。ただし、**初期forwardを数学的に同一にできる移行**と、**weightは再利用できるが関数が変わる移行**を混同しない。

### A. Exact / Identity-Preserving

初期forwardをbaselineと一致させられる候補。

- `2 * sigmoid` gate + `Wg=0`
- learned residual / branch scaleのidentity initialization
- XSAの`alpha=0`
- ordinary next-token pathを変えないauxiliary adapter

### B. Weight-Preserving / Non-Identity

既存weightは再利用するが、演算自体が変わる候補。

- Dense Attention → SimpleGDN
- 将来のDense → Sparse / recurrent operator
- operator置換を伴うarchitecture surgery

protocol:

1. parent checkpoint identityを固定
2. migration classを`exact_identity` / `weight_preserving_non_identity`で明示
3. 新parameterは可能な限りzero-effect / identity寄りで初期化
4. 変換直後のCPU oracleでoutput deltaを測る
   - exact classは規定tolerance内の一致をgateにする
   - non-identity classはdeltaを記録するが、0であることを要求しない
5. 1 / 8 / 32 update correctness
6. 500 / 2000 step adaptation
7. 有望な候補だけscratch long-runと比較

architecture surgery用checkpointは通常resumeと区別し、**明示的migration record**へparent hash / source architecture / target architecture / migration class / initializer versionを保存する。

## Context-Length Curriculum / Explicit Migration

→ **P1〜P2**

長文脈sequence operatorを評価する前に、

`T32 → T64 → T128 → T256`

の段階的拡張を可能にする。

現行checkpointではTがmodel identityに含まれるため、通常resumeで黙ってTを変えない。代わりに、

- parameter shape / optimizer stateを継承
- graph shape / data cursor / sequence packingをtarget Tへ変更
- source T / target T / migration versionをidentity化

する**explicit context migration**を用意する。

Tが数百へ伸びてAttentionのT²部分が実コストになってから、Gated DeltaNet / KDA / local-global / sparse attentionの速度比較を本格化する。

## Weight Reuse

→ **P2**

小→大へ既存weightを埋め込んで継続学習。

例:

`D16 F32 → D32 F64 → D64 F128`

architecture searchで小モデルを先に試し、有望構造を育てる用途。

## Scale Ladder / Intermediate Checkpoints

→ **P2**

K2 Horizonは0.9B / 3.7B / 7B / 32B / 36B-MoE / 375B-MoEの複数scaleを同時に出し、data / method / code / intermediate checkpointsまで追跡可能にする方針を示した。

HexaTrainでは絶対scaleは桁違いだが、研究方法はそのまま使える。

- `tiny → small → medium`のshape ladderを固定
- 各scaleで同じA/Bを短く実施
- 小scaleでの順位が大scaleでも保たれるかを見る
- architecture変更前後のintermediate checkpointを保存
- failed runもconfig付きで残す

これにより、単一の「最終best model」だけでなく、**どの技術がscaleして効いたか**を検証できる。

参考:

- [IFM K2 Horizon](https://ifm.ai/)

## Structured Pruning + Distillation

→ **P2**

PFN PLaMo / Meta MobileLLM-Flash / NVIDIA Minitron系を参考にする。

大きいparentから、

- D
- FFN
- layer
- attention block

を削減し、teacherで回復。

## Puzzle / Minitron / miniPuzzle

候補architectureをscratchから全て長時間学習せず、

- parent
- prune / local distill
- short continuation
- HTP profile

で探索コストを下げる。

## Top-K / Sparse Logit Distillation

PLaMo / Gemma等。Muse Glimmer（§4.2）はMuse Sparkの上位256 logitsでKLのみを最初の95%に使い、残り5%は正解token CEに切替えてtop-k切詰め偏りに対処した。ただし**教師と学生の語彙が一致する前提をHexaTrainへ無断で持ち込まない**。V1024の同一token ID教師を用意するか、byte確率への投影の妥当性を検証する必要がある。

vocabularyが大きくなった場合、全teacher logitsを保存せず、

- Top-K
- sampled logits
- residual mass

で蒸留memoryを削減。

## Model Merging during Pre-training

→ **P2 / 実験**（**P1のsame-run checkpoint averagingとは別**）

ByteDance Seed。Muse Glimmerで行ったのは同一学習軌道の近接checkpointの重み平均であり、独立run・異なるseedのcheckpoint mergeとは同一視しない。評価専用same-run soupはP1 Candidate Poolの低コストpilotを先に試す。

shape互換checkpointを複数短時間学習してmergeし、

有望性評価や学習短縮に使えるか検証。

端末間の疎結合checkpoint mergeはHexaTrain独自応用候補。

## Flextron / LLaMaFlex / MatFormer

1 checkpointから複数submodelを切り出すelastic modelとして比較。

---

# Quality-Diversity / Evolutionary Search

## CycleQD型Quality-Diversity Architecture Search

→ **P2**

- [Sakana AI CycleQD](https://sakana.ai/cycleqd/)

CycleQDは「一番良い1個」ではなく、異なるBehavior Characteristicsを持つ高品質な個体群を維持する。

HexaTrainへの転用:

Behavior Characteristics例:

- step latency
- peak RAM
- energy
- parameter count
- long-context score

Quality例:

- validation NLL
- generation quality

結果として、

- FAST
- BALANCED
- LOW MEMORY
- BEST QUALITY

のような複数nicheを残す。

最初からCycleQDを使わず、通常の多目的探索が成立してから導入する。

## Evolutionary Data-Flow Search

SakanaのEvolutionary Model Mergeの「Data Flow Space」探索をarchitectureへ転用。

各layerの種類を遺伝子とする。

---

# Data / Post-Training Strategy

HexaTrainの中心はHTP上のscratch trainingだが、2026年8〜9月の小型・open modelでは**architectureだけでなくdata / post-trainingの公開度と設計**が性能差として大きい。

## Reproducible Data Pipeline

→ **P0〜P1 / research protocol**

MiniCPM5-2BはUltra-FineWeb / UltraData-Math / UltraData-Code / SFT-Agent / RLなど、モデルと結び付いたdata群を公開している。K2 Horizonもpretrain / midtrain dataを含む再現性重視の公開方針を採る。

HexaTrainではNicopediaを基準にしつつ、

- raw source manifest
- preprocessing version
- tokenizer model/hash
- train/dev split hash
- sample order / seed
- curriculum stage
- exact checkpoint parent

を固定する。

外部dataを使う場合も、**データ追加とarchitecture変更を同時に行わない**。

参考:

- [MiniCPM](https://github.com/OpenBMB/MiniCPM)
- [UltraData](https://ultradata.openbmb.cn/)
- [IFM K2 Horizon](https://ifm.ai/)

## Difficulty-Aware Sampling / Loss Curriculum

→ **P1〜P2**

GLM-4.5V系のCurriculum Samplingから、RLそのものではなく**既に簡単になったsampleへ端末stepを使い続けない**という原理を取り込む。

HexaTrainでは同じNicopedia training setのwindowへ、直近modelによるloss EMA等を付けて、

- easy
- medium
- hard

へ粗く分ける。

最初からhard exampleだけへ偏らせず、例として

- uniform 20%
- medium 50%
- hard 30%

のようにuniform成分を残す。

必要条件:

- validation / Dev / final samplingは従来どおりuniform固定
- sampler version / bucket threshold / RNG seed / cursorをcheckpoint identityへ含める
- architecture変更とsampling変更を同じA/Bで混ぜない
- quality / original byteだけでなく、同じwall timeでどれだけbpbを下げられるかを見る

有効なら将来のmulti-source data mixでもsource difficultyと組み合わせる。

### Inkling 2 Smallを参考にした終盤データ選別【P1成立性 → Phase 13】

大規模モデルのH1〜H4の比率や長文脈長をコピーしない。H2では新規・高品質データ、H3では過去データの再投入、H4では正確性等で選別した軌跡を使っているが、**H4単独の改善量は未提示**。HexaTrainで検証する仮説は「同じ端末学習予算で、後半に学習例の配分を変えるとVal/Devのbpbが改善するか」に限る。

1. **A: uniform control** — 現行データ・順序の仕様に従った一様抽出を全期間維持。
2. **B: late curated** — 最後の一定割合（例: 後半20%。事前登録で固定）のみtrain内の選別例の比率を上げる。
3. **C: late curated + replay** — 後半に選別例と元の一様分布を固定比率で混合し、忘却・分布偏りを検証。

選別指標はtrainの重複・文字化け・文書まとまり等の学習前情報を優先し、model lossによる難例抽出を併用するなら**別因子**として分離する。validation/development/finalの内容や指標で選別基準を調整しない。source manifest、selector version/hash、train sample IDs、source比率、order seed、stage境界、cursor、tokenizer/checkpoint identityを監査可能に固定し、resumeで選別列が変わる場合は**別実験identity**として扱う。

最初はhost監査→seed固定の500/1000 step探索（必要なら複数seed）→Val/Devで合格した候補だけ2000/8000へ。**総stepだけでなく同一original UTF-8 byte処理量と端末wall time**でbpbを比較し、品質・非finite・6031/その他QNN障害・実行速度を併記する。評価engineの処理能力が足りない、または選別候補が少なすぎる場合は着手しない。untouched finalは候補選択に使用しない。

## Stable Multi-Source Data Mix

→ **P1〜P2 / 複数corpusを混ぜる時点**

MiMo-V2.6はmulti-task RLでtask sample ratioを安定化させる仕組みを明示している。HexaTrainでも日本語本文 / code / math / conversation等を混ぜる場合、単純shuffleだけに依存しない。

checkpoint identityへ、

- source manifest/hash
- target source ratio
- source cursor
- source-specific order seed
- curriculum stage

を含め、resume後もmix比率を再現する。

## MOPD / MOPD²

→ **P2〜P3 / external-teacher track**

MOPDはdomain-specific teacherを別々に作り、**student自身のon-policy rollout**上でteacherのdense token-level signalを使って能力を統合する。MiMo-V2-Flashで実運用され、MiMo-V2.6ではMOPD²へ発展している。

MOPD²ではstudentの通常rolloutだけでなく、Teacher-Prefix / SFT-Prefixの履歴を再利用したsingle-turn rolloutを混ぜ、重要なdecision pointを学習するためにprefix全体を毎回再生成する費用を減らす。

HexaTrainへの縮約候補:

1. stronger teacherでtrajectoryをオフライン生成
2. 重要位置の直前T32 prefixを切り出す
3. teacher next-token / Top-K distributionを保存
4. studentをT32の既存training pathでdistill
5. ordinary SFT / offline distillation / on-policy-liteを比較

これは「端末だけで知識を獲得する」scratch-training trackとは研究目的が違うため、明示的に別trackとする。Inkling 2 SmallのH3/H4での外部モデル由来の軌跡選別（正確性・振る舞い）を参考にする際も、教師の語彙・出力確率とV1024の対応を無検証で流用せず、まず短い教師あり例を独立に試す。選別手順はtrain-onlyで固定し、最終評価結果で調整しない。

参考:

- [MOPD](https://arxiv.org/abs/2606.30406)
- [MiMo-V2.6 Technical Report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/MiMo_V2_6_technical_report.pdf)

## GRS / GAR型 Groupwise Grading

→ **P3 / long-horizon RL開始後**

MiMo-V2.6ではbinary pass/failだけでなく、同一promptの成功trajectory同士を比較してreward/advantageを再配分し、より短いpath・少ないtokenで成功するtrajectoryを優先する。

現行next-token LMには直接の挿入点がない。将来reasoning / code agent / Android tool-use RLへ進んだ場合に、

- correctness
- path length
- token count
- tool-call count
- verifier confidence

を分離してreward化する。

## MoE Router Consistency / R3

→ **現状対象外 / MoE化時P0級**

MiMo-V2.6は大規模RLでMoE routerをfreezeし、MiMo系R3研究ではinference時routingをtrainingへreplayしてtrain/inference不整合を抑える。

現行HexaTrainはDenseなので実装しない。将来tiny MoEへ進む場合は、expert selectionを離散stateとしてcheckpoint / rollout / backward間で整合させる。

参考:

- [R3](https://arxiv.org/abs/2510.11370)

## Self-Improvement / Synthetic Curriculum

→ **P3**

Ornith-1.5は、

`task proposal → scaffold generation → rollout → RL`

のself-improvement loopを採用する。

HexaTrainでは端末上で全ループを回す必要はなく、将来、

- small modelが苦手例を抽出
- teacher / stronger modelが課題・解答を生成
- HexaTrainでshort SFT / RL
- 次のhard-example mining

という外部teacher併用版を比較できる。

## Agent Trajectory Post-Training

→ **P3 / personalization以降**

Smaug系は人手選別した実環境agent trajectoryと難例由来のsynthetic dataを重視する。

HexaTrainがtool use / Android操作へ進む場合、

- result token
- tool call
- observation
- hidden reasoning相当部分

のどこへlossを掛けるかを明示し、通常SFTと比較する。

現時点では**HTP training architecture探索より後**。

---

# Task Adaptation / Personalization

## LoRA baseline

on-device adaptationでfull weight更新より軽い基準。

## QZO-LoRA

Qualcomm QZO-FFをlow-rank parameterへ限定し、ZOの探索次元を減らす。

## LR-QAT

Qualcomm。

low-rank parameterでquantization-aware adaptation。

## IR-QLoRA

ByteDance Seed。

量子化時のinformation retentionを改善。

## Transformer² / Singular Value Finetuning

→ **P3**

SVDのsingular value方向だけをtask adapterとして更新。

LoRA/QZO-LoRAと比較。

## Titans / Test-Time Memory

→ **P3〜P4**

Google。

推論中にneural memory自体を更新する。

HexaTrainは端末上training pathを持つため、将来的には普通のinference-only frameworkより検証しやすい可能性がある。

---

# Inference側

学習研究とは分けるが、同じmodel/graph技術を再利用できるものを残す。

## Thinking / Compute Budget Control

→ **P2〜P3 / inference policy**

Granite 4.2はthinkingの有無や低い推論量を指定できる形を標準化している。

HexaTrainでは専用architectureを作る前に、

- direct answer
- short scratchpad / limited reasoning tokens
- tool call allowed
- max generation budget

を同一modelで切り替え、

- quality
- wall-clock latency
- energy
- generated tokens

のParetoを見る。

小型端末モデルでは「常に長く考える」より、**taskごとに計算budgetを制御する方が実用上重要**な可能性がある。

参考:

- [Granite 4.2 language models](https://github.com/ibm-granite/granite-4.2-language-models)

## Quantized KV Cache

候補:

- FP16相当
- INT8
- INT4
- CommVQ
- mean-center calibration

PrismMLの4-bit KVはmean-centering biasを利用。

## Cross-Layer KV / YOCO

KVを全layer分保持しない。

## KV Eviction

- KeyDiff
- NAMM
- KVP

## KV Placement

- ShadowKV
- LaCache

## Speculative Decoding

Muse Glimmer（§7.2）はDFlashの別学習drafterを使う。これを既存のDSpark / MTPと混同せず、**incremental KV-cacheと逐次decodeの正確性・実wallが成立してから**候補を比較する。

候補:

- separate drafter
- **MTP / NEXTN head** 
  - training時のauxiliary headをそのままdraftへ再利用できるか比較
- LayerSkip/self-speculative
- OmniDraft

## LayerSkip / Early Exit

Meta。

training時にearly-exitしやすい表現を作り、

同一modelの前半layerをdraftとして使う。

## Fast BLT / multi-byte generation

byte-level/latent tokenizationを採用した場合の将来候補。

---

# 比較実験の実行順

## Phase 0 — 2026-09 baseline凍結【済】

固定済み:

- V1024/T32/D64/FFN128/L19/H2
- Byte BPE tokenizer identity
- dataset split / training order
- Adam S4000 control
- Val/Dev protocol
- untouched final sampleのread-once評価
- QAIRT `2.48.40.260702151143` / V81

final結果を今後のcandidate tuningへ使い戻さない。

## Phase 1 — HVX Original Muon formal baseline【済】

- QNN HTP Forward / Backward
- HVX FP32 W8 Original Muon
- CPU Aux Adam
- 1-step correctness
- same-backend resume reproducibility
- 8,000 step × 2 seed
- Adam S4000とのmatched Val/Dev比較

結果: Muon平均`2.343970` vs Adam平均`2.409512`、**-0.065542 bpb**。Muon+Aux Adamをformal quality baselineへ昇格済み。

## Phase 2 — Muon Geometry Audit【済】

**完了（2026-09-22）。** 結果は [muon-row-geometry-audit.md](muon-row-geometry-audit.md)。
seed1/seed2 とも `max row norm ↑` と `spectral norm ↑` が corr≈0.99 で同期し、
step 250→8000 で約2.4〜2.7倍に成長。late の angular update も縮む。
**Muown の優先度は下げない。** Phase 4 へ進んでよい。

監査は終了したため、ここでは新規runを行わない。今後はこの結果を固定evidenceとして、Muown / Muon+WD / Muon Splitの原因分解へ進む。

## Phase 3 — Evaluation Engine + Active Diagnostic Lane【P0並行】

Evaluation:

- persistent evaluator graph
- multi-window batching
- checkpoint/graph reuse
- original UTF-8 bytes/s
- full-final相当の推定所要時間

NOWのactive queueとして、長いimplementation chainを必要としない項目を並行して閉じる。

- G1: stress grid（`PROMOTE_G1_GATE_VARIANTS`）→ identity-init（`KEEP_CURRENT_G1`、lane閉）→ fixed 0.5（`KEEP_CURRENT_G1_LEARNED_GATE`、replacement閉）→ **1.5x long-horizon 2000（`PROMOTE_G1_1P5X_4000STEP`）**。1.5x は 8000 step まで完了済みで、split-level の留保（step 1750 / 3000 の Dev 反転）だけが残っている。次は 4000 step 延長ではなく **seed 2 / 4 の multi-seed 3000 step replication（設計のみ確定、Tier 3 未承認）**。詳細は [g1-lr-stress.md](g1-lr-stress.md) / [g1-identity-init-500.md](g1-identity-init-500.md) / [g1-fixed-half-500.md](g1-fixed-half-500.md) / [g1-1p5x-long-2000.md](g1-1p5x-long-2000.md) / [g1-1p5x-multiseed-3000.md](g1-1p5x-multiseed-3000.md)
- Muon Split checkpoint-only診断 + deterministic 1-step replay
- Cross-Layer Attention Reuse + 4-token pooled-index oracle
- packed QKV / selector-scatter除去のquality-neutral microbenchmark

上記のslotが空いたら、NEXTからlearned residual scale、Horizon-Specific MTP-liteの順に昇格する（ReLU²は終了）。

研究iteration速度そのものを改善しながら、実装費用の大きい候補へ進む前に情報量の高い診断を回収する。

## Phase 4 — Muown CPU Reference / Short A/B

geometry auditは肯定済み。NOWの診断laneと競合しない範囲で進める。

- semantic fan-out row orientation
- `g/r/m_g/v_g` state
- 新optimizer identity / checkpoint schema
- NS5固定
- 1 / 8 / 32-step correctness
- 500 / 2000-step Val/Dev
- **Original Muon / Original Muon+WD / Muown / Adam control**
- 並行してMuon Splitのhead-wise CPU referenceを500-stepまで判定

ここで改善が無ければHVX化しない。

## Phase 5 — Muown HVX Promotion + Orthogonalization Accuracy Lane

CPU/reference Muownが有望な場合のみ、まずMuownそのものを現行NS5で昇格する。

- direction Muonの既存HVX primitive再利用可能性を検証
- row-state updateをCPU/HVXのどこへ置くかprofile
- pack/RPC/state trafficを含むactual path
- resume reproducibility
- 8,000-step seed 1 → seed 2

**Muownのrow-norm制御効果をNS5固定で分離した後**に、Muonのorthogonalization近似そのものを別laneで比較する。Muownと同時変更しない。

候補:

- current fixed-coefficient NS5
- [Polar Express](https://arxiv.org/abs/2505.16932) 系の係数 / polynomial scheduleを同じiteration budgetへ縮約したvariant
- NS8相当の追加反復

比較軸:

- 同一normalized momentum入力に対するCPU high-precision oracleとの差
- update cosine / maxAbs / relative L2
- orthogonality / matrix-sign approximation defect
- HVX kernel time / RPC込みwall time
- 500 / 2000 stepでのbpb、row norm、angular update

QNN HTP-native Newton–Schulzを再開する意味ではない。**HVX FP32上で精度と反復回数のParetoを探す**laneとして扱う。

## Phase 6 — Learning Rate × Effective Batch × Optimizer

- physical B8を固定し、effective batch 8 / 16 / 32 / 64
- Adam / Original Muon / Muown
- optimizerごとにLRを固定せず、短期stress/proxyで安定領域を探す
- same original-byte budget
- quality / `time-to-bpb` / wall time / RAM / optimizer invocation count
- semantic row norm / spectral norm / angular updateもoptimizer geometryとして併記する

まず250〜500 stepの安価なgridで不安定領域を落とし、Pareto frontier候補だけ500 / 2000、必要なものだけ8,000 stepへ上げる。MiMo-V2.6 / Qwen3.8系で見える「optimizer / architecture変更に伴って最適batch・LR自体が移る」可能性を、tiny on-device trainingでも分離して測る。

## Phase 7 — Architecture A/B

一度に一つ変更。Phase 3で早期判定した候補は、ここで正式な長期比較へ昇格する。

- Full vs Skip Attention
- Gated Attention（現行G1 / Limite-style scale2・identity-init）
- RMSNorm
- ReLU²はnegative evidenceとして終了。FFN activation系を再開する場合はSwiGLU/ReGLUを独立candidateとして扱う
- Learnable XSA
- Learned Residual / Branch Scale
- Value Residual
- 2-stream constrained residual mixing（scalar residual / Value Residualでgainを確認した場合）
- RoPE
- QK Norm / Zero-Centered RMSNorm
- tied embedding

MUDD-liteは上記の軽量residual/value候補が不十分な場合のみ追加する。

最初に固定するのは現行D64/F128/L19/H2（NPRTCKPTV5、`headwise_g1_sigmoid`）とする。

**parent baseline の変更（2026-10-04）**: G1 が current research baseline に昇格したため、
**これ以降の新しい architecture candidate は `G1 baseline → candidate` で比較する**
（candidate が G1 を上回らなければ採用しない）。**既存の過去実験は再解釈しない。**

ただし **legacy control（`attention_gate=none`）も引き続き有効な arm である**。G1 に
対する独立 factor（gate 以外の要素のみを変える arm）を取る場合は
`G1 baseline → candidate` を使い、G1 自体の effect を求めたい historical 比較の
目的では legacy control を引き続き用いる。production / default behavior は
`none` のままである点にも注意する。

## Phase 8 — Parameter-Matched Shape Search

- D / FFN / L / H
- MHA / GQA / MQA
- head dimension
- Attention placement
- shallow/wide vs deep/narrow
- parameter-matchedに加え、**同一推論メモリ上限**と**同一学習メモリ上限**の比較を分ける（Muse Glimmerの32GB inference-only条件との区別）

parameter数/FLOPsではなく、bpb・wall time・original-byte throughput・RAMのParetoを保存する。

### Progressive Depth Growth / Layer Stacking【P1 host診断 → P2実機比較】

[Stacking Your Transformers（NeurIPS 2024、arXiv:2405.15319）](https://arxiv.org/abs/2405.15319)は、浅い学習済みTransformerの層を複製して深いモデルを初期化し、追加学習する`G_stack`を検証した。7B級では同程度の損失への到達がscratch 300B tokens対growth 194B tokensで、論文は**FLOPs換算の54.6% speedup**を報告する。これは**wall timeの54.6%削減ではなく**、約76万parameterのHexaTrainやスマートフォン実機で同じ効果がある証拠でもない。

Qwen3.5-9B/27Bの公開重みの対応から「中間層複製後に追加学習した」とするSNS上の推定は**独立未検証の着想**であり、公式のtraining recipeとして扱わない。複製後に各層を独立更新する方式を、同じ重みを繰り返し共有する**Looped Transformer**とも区別する。重みを複製しただけでは元の入出力関数が保存されるとは限らない。

**問い:** L19を最初から学習するよりも、浅いモデルの学習済み表現を残して段階的にL19まで成長させる方が、**総学習wall time・品質・RAM**の実測上有利になるか。

**比較案（すべて候補値、production設定は変更しない）:**

1. 親条件は現行**G1 research baseline**（V1024/T32/D64/FFN128/H2、最終L19、NPRTCKPTV5）。tokenizer・dataset identity・データ分割・評価器・optimizerと学習率の選択条件を揃え、legacy controlとproduction/defaultを維持する。
2. **A: Scratch-L19**、**B: Stacking 7→13→19**（学習済み中間層の決定的な対応表に基づく複製、複製層は独立parameter）、**C: Identity-growth 7→13→19**（追加残差枝のゼロ出力初期化と関数保存性のCPU検証）を比較する。B/Cは成長時点と最終形状を一致させ、効果を混同しない。
3. **optimizer stateは重みとは別に扱う。** 残存層の状態継承、追加層のMuon momentum・Aux Adam stateの初期化を明示し、複製state引継ぎ対resetは必要な場合のみ独立armで比べる。学習率や成長タイミングも同時には変えない。
4. **異なる層数のcheckpointを通常resumeとして読み込ませない。** 元・先のconfig、層対応表、parameter registry、shape、state、hashを記録したversioned migration artifactを別に作り、読み戻し一致・finite・CPU forwardをfail-closed検査する。Bの成長直後の出力は元モデルと異なり得る。
5. **P1:** host-only CPUで重み移植、決定性、forward/backward数値照合、成長直後の損失跳ね上がり・勾配・層別表現、資源見積もりを先に検証する。**P2:** P1通過後のみ、固定QAIRT・active-run保護・既存Tier条件に従い短期matched実機A/Bへ進む。既存G1/6031 formal laneを侵さず、未承認の長時間学習は開始しない。

**採否:** Val/Dev bpb（final holdoutは選別に使わない）、`time-to-bpb`、**浅い段階と成長後を合算した**wall time/FLOPs推定、original UTF-8 bytes/s、graph create/finalize・migration固定費、peak RAM、推論品質/速度、非有限・QNN/HVX failure・fallbackを記録する。**同一原文byte予算**と**同一総wall time**は別比較として示す。複数seedでScratch-L19と同等以上の品質を保ち、目標bpb到達時間かRAMの明確な改善が得られた場合のみ昇格する。失敗はnegative evidenceとして保存し、既定動作を変えない。

## Phase 9 — Memory / Data Movement

- KEEP / low-bit KEEP / RECOMPUTE / spill
- graph partition
- persistent APP buffers
- direct RPC layout
- shared arena / double buffering
- pack/unpack transpose除去
- HTP0+HTP1 dual-session分割とshared buffer同期（llama.cpp系layer/tensor split・llm.npuを比較参照、2026-11-14）

## Phase 10 — Text Representation / Static Memoryの再探索

現在のByte BPE V1024をcontrolに、必要なら

- raw byte
- BPE V512/2048/4096
- GBST
- simplified BLT
- **1-stage H-Net（P2、まずCPU oracle。小規模で改善を確認できた場合のみHTP費用検証）**
- **V1024 + MicroEngram**

をbpbとoriginal-byte/sで比較する。

特にlarger BPEとMicroEngramは、parameter数だけでなく**output projection / softmax cost、application-visible memory、host lookup traffic**まで含めて比較する。H-Netは元byteあたりの品質・総FLOPs・wall・RAMと動的分割の実装費用を同時に測り、論文の大規模改善率を小規模HTPでの予測値として使わない。

## Phase 11 — Gradient / Optimizer alternatives

- MeBP
- QZO-FF
- Addax
- Quantized Adam
- SWAN / Gradient Multi-Normalization
- GaLore / RACS / Alice / AdEMAMix
- AngularMuown（Muownで暗黙angle decayが確認された場合）

Adam / Original Muon / Muownのcontrolを残す。

## Phase 12 — Low Precision

- INT8 / INT4 / balanced INT2 / ternary
- storage dtype != compute dtype
- activation checkpoint precision
- optimizer-state precision
- stochastic rounding / outlier transform
- **外部parity対照（2026-11-14）**: 同一実機のllama.cpp QNN-HTP（INT4 q4_0/q4_K_M + INT8 accumulation）をop単位低bit検証の独立実装対照に使う。逐層混合精度＋専門家連続再配置（MobiInfer）はstorage layout軸の実例として参照

QNN HTP内部精度の実測を無視して「FP32 tensorだから安全」と仮定しない。

## Phase 13 — Data Curriculum / Distillation / Data-Mix

scratch-training側:

- difficulty-aware sampling / loss curriculum
- Inkling 2 Small型の終盤データ選別（uniform / curated / curated+replay、同一byte・wall予算で比較。H4単独の優位は未証明）
- deterministic source mix
- sampler stateのcheckpoint identity化

外部teacher trackを有効にする場合:

- Top-K / sparse-logit distillation（top-k外の確率質量と終盤CE切替を検証。Muse Glimmer§4.2はtop256・95% KL→5% CE）
- MOPD-lite
- prefix reuse / MOPD²-lite
- domain teacher integration

scratch-training trackと結果を混同しない。

## Phase 14 — Hybrid Sequence Operators

- **LFM3型短畳み込み**: P1でCPU数値・QNN/HVX実行費用とcheckpoint identityを確認し、成立時のみP2のkernel3/7・1/2/4層の短期matched A/Bへ進む。6031とG1 formalの問題は別laneとし、T32で高速化すると仮定しない

- Full/Skip Attentionで置換候補layerを特定
- **Dense checkpoint → SimpleGDN weight-preserving / low-disruption migration**
- Gated DeltaNet（MobiInferがv81 HTPでの実装を公開済み — feasibilityの一実証として参照、2026-11-14）
- **SWGDN型Short Conv置換**: Delta-Ruleのshort convをsliding-window attentionによる内容依存の局所集約へ置き換える。状態更新式・chunkwise並列アルゴリズムは不変で既存カーネルを再利用可、GDN2/KDAの双方で有効との報告 — P1のCPU oracle・実機費用測定の比較対象として統合（2026-11-30）
- Attention/GDN hybrid
- context拡大後にKDA
- Gated Residual
- Hymba hybrid-head
- Mixture-of-Depths
- MTP + speculative decoding

## Phase 15 — Long Context / Sparse / RL

まずexplicit context migrationで`T32 → T64 → T128 → T256`を段階的に試し、sequence lengthを通常resumeとは別identityで扱う。

MQAとCross-Layer Attention Reuse診断はP0/P1で先行する。本格KDA / Sparse実装は、Tを増やしてT² costが実ボトルネックになり、QAIRT microbenchmarkでも固定費を回収できる段階まで待つ。

generation側は、まず通常のincremental KV-cache decodeをbaselineとして成立させる。その上で、

- Local / Global
- token-level / block-level sparse selection
- forced recent window + global Top-k
- Cross-Layer KV Reuse / Cross-Layer Index Sharing
- YOCO / HySparse2 KV Bridging
- QSA / DSA
- FlexPrefill
- KV compression / eviction

へ進む。

実装順は**oracle sparse simulator → QNN microbenchmark → 1 Full + 1 Sparse最小block → 複数Sparse layer reuse → KV Bridging**とし、training backwardのcross-layer gradient accumulationを最初から大規模に導入しない。

long-horizon RLを始める場合のみGRS/GAR型reward設計を追加し、MoE化する場合のみR3/router consistencyを追加する。

## Phase 16 — Automated Co-Search

探索parameter:

- architecture
- backend placement
- attention placement
- precision
- optimizer
- memory/recompute
- graph/kernel rewrite
- tensor/RPC layout
- effective batch
- data mix

最終的にはPareto / Puzzle / MatFormer / QD / Evolutionary Searchへ接続する。

Inkling 2 Smallの長時間自動研究・kernel最適化は、HexaTrainにおける**AIの候補提案能力ではなく、検証を通過した候補だけを残す制御設計**として取り込む。実行前に評価方法・計算予算・停止条件を固定し、CPU oracle→Fast/Host→短期実機→独立した品質判定の順に段階昇格する。性能はノード数や単体kernel倍率ではなく、数値許容差・end-to-end wall・bpb・RAM/電力・温度で判定。QNN失敗（6031を含む）・non-finite・fallback・identity mismatchでは**即停止・証拠保全・自動続行禁止**とし、既存のread-once finalや保護済み成果物を書き換えない。実装上の小規模試行は[engineering-backlog.md](engineering-backlog.md) E2に限定し、無人で学習を連続起動する仕組みはまだ作らない。

---

# 研究機関別に取り込んだ主な技術

## Paradigma

- Limite 1B - Violetto
- head-wise attention gate / reduced-channel gate
- Exclusive Self Attention (XSA)
- Value Embedding
- MUDD selective placement
- learned residual / branch scale
- packed/fused QKV implementation
- pretraining speedrun系のReLU² / same-head multi-token supervision / RRE
- 「モデル構造と実行layoutを同時に詰める」設計のreference

## Liquid AI

- LFM3-1.7Bはgated short convolution / SWA / global attentionの混成。HexaTrainでは短畳み込み単層から因果的backwardと実機固定費を比較する
- Hexagon NPUを含む14環境のhardware-in-loop探索は推論主体。HexaTrainでは学習update全体のquality / latency / RAMのParetoを正本とする
- G1 / Partial RoPE / Sandwich Norm / Local-Globalは既存候補に統合し、重複実装しない

## Qualcomm AI Research

- QZO-FF / sign-m-SPSA
- LR-QAT
- UPQ: INT4→INT2
- QAT oscillation / freezing
- FPTQuant
- STaMP
- DONNA hardware-in-loop NAS
- KeyDiff

## Apple Machine Learning Research

- MeBP
- balanced 2-bit QAT
- Cross-Layer KV Sharing
- Cut Cross-Entropy
- Sigmoid Attention
- AdEMAMix
- CommVQ / KVP / EpiCache
- tied embedding

## Microsoft Research / MSRA

- BitNet b1.58 / a4.8
- Gradient Multi-Normalization / SWAN
- RACS / Alice / COSMOS
- Ladder
- T-MAC
- QuaRot
- YOCO
- Q-Sparse / Sparse-BitNet
- Cross-Layer Shared Routing

## ByteDance Seed

- IR-QLoRA
- UltraMem
- FlexPrefill
- ShadowKV
- PIE / STRING
- pretraining checkpoint merge

## Meta FAIR / Meta GenAI

- MobileLLM-Flash
- Attention Skip
- BLT / Compute-Optimal Tokenization
- MODeL
- Muse Glimmer 30B（Dense vs MoE / GQA / same-run checkpoint soup / top-k蒸留 / PTQ / DFlash）
- GaLore
- Memory Layers
- LayerSkip
- MobileLLM quantization
- tied embedding

## Google Research / DeepMind

- Addax
- MatFormer / Gemma 3n
- AltUp
- GBST / Charformer
- FLARE
- Mixture-of-Depths
- Griffin / RecurrentGemma
- Trellis / Lattice
- Titans

## NVIDIA Research

- COAT
- NVFP4 training recipeの設計思想
- Puzzle
- Hymba
- Gated DeltaNet
- Nemotron-H
- Minitron / Flextron
- LatentMoE
- LaCache

## Alibaba Qwen Team

- Gated Attention
- QK Norm
- Zero-Centered RMSNorm
- Partial RoPE
- MTP
- Gated DeltaNet + Attention hybrid
- FlashQLA
- tied embedding / GQA
- long-context chunking / head-wise sparse config

## DeepSeek

- CED / CSA2 Full-Reindex-Reuse / hierarchical sparse indexer
- N-gram associative memory / Engram
- Single-Pass mHC
- head-wise Muon
- embedding / prediction headのSinkhorn-balanced update
- low-bit KV storage + dequantize-before-attention
- DSpark
- V4.1-Flashは**MTPをbackbone pre-trainingから外し、DSparkをpost-hoc drafterとして別学習**する例

## Tencent

- Hy4-preview
- Gated DSA
- IndexCache
- iHC
- MTP

## IFM

- K2 Horizon scale family
- data / method / code / intermediate checkpoint公開
- reproducible training protocolのreference

## OpenBMB / ModelBest

- MiniCPM5-2B
- on-device small model設計
- UltraData群
- pretrain → midtrain/SFT → RLまでの公開pipeline

## IBM Granite

- controllable thinking / reasoning budget
- tool-use evaluation
- small/medium Dense familyのdeployment reference

## dots studio / Xiaohongshu

- DSA + sliding-window hybrid
- shared MTP
- MTP / NEXTN speculative decoding

## Ornith AI / Abacus.AI

- self-improvement loop
- agent trajectory / synthetic hard-example post-training
- architectureだけでなくpost-training data設計を比較するreference

## PFN

- FastSA
- transfer-aware recomputation
- TensorLayout
- QK Norm / Z-Loss（PLaMo）
- weight reuse
- structured pruning/distillation

## Sakana AI

- CycleQD
- Evolutionary Data-Flow Search
- NAMM
- Transformer²
- adaptive computeの発想

## Prism / PrismML

- Quantized activation/KV保存のmean-center
- ternary/1-bit deploymentの設計
- symbolic tensor-program superoptimization
- speculative drafter

---

# 最終的に目指す形

```text
Dataset / Text Representation
  Byte BPE baseline / Raw byte / GBST / BLT
        ↓
Model Search
  D / F / L / H / Q-KV / head_dim
  Attention placement / recurrent / sparse
        ↓
Gradient + Optimizer
  Exact BP / segmented / ZO / hybrid
  Adam / Muon+Aux Adam / low-state
        ↓
Mathematical Rewrite
  equivalent forward/backward/optimizer forms
        ↓
Backend Placement
  QNN HTP  |  HVX  |  CPU
       ↘ precision gate ↙
        ↓
Graph / Kernel / Boundary Search
  fusion / partition / worker count
  APP tensors / FastRPC / pack / shared buffers
        ↓
Memory + Precision Planner
  KEEP / low-bit / spill / recompute
  storage dtype / compute dtype / rounding
        ↓
Evaluation Engine
  persistent graph / batch / checkpoint reuse
  bpb / original UTF-8 bytes/s
        ↓
V81 Device Profiling
  latency / RAM / transfer / power / thermal / parity
        ↓
Automated Search
  Pareto / Puzzle / QD / Evolution
        ↓
Presets
  FAST / BALANCED / LOW MEMORY / BEST QUALITY

```

HexaTrainの研究主張は、

> **Android上で学習を成立させるだけでなく、モデル構造・optimizer・数式表現・QNN graph・HVX kernel・backend境界・memory・precisionを、Snapdragon実機の品質とwall timeに基づいて共同最適化する**

ことへ広げる。

Muonで得られた結果は、この方向をかなり明確にしている。QNN HTPが得意なForward/Backwardと、数値精度を明示的に制御できるHVXを組み合わせる方が、単一backendへ統一するより実機上の最適解に近い可能性が高い。MiMo-V2.6がMuownで示したように、次はbackendだけでなく**optimizer内部のgeometry（row magnitude / direction / angular step）**まで共同最適化の対象へ広げる。

Limite 1B - Violettoからは、さらに**attention / value / residualの情報経路と、QKV・head layoutの実行形を別々に最適化する**視点を加える。HexaTrainでは巨大モデルの構成を縮小コピーせず、G1・learned residual scale・Horizon-Specific MTP-lite・XSA・Residual/Value routingの順に、追加costの小さい候補からV81実機で選別する（ReLU²は終了）。

DeepSeek-V4.1-Flashからは、もう一段**parameter roleとruntime representationを分離する**視点を加える。Wq/Wkはhead単位Muon、embedding/headはSinkhorn-balanced update、KVはlow-bit storageとcompute dtypeを分離し、sparse attentionではKV共有とindex共有をFull/Reindex/Reuseへ分解する。HexaTrainでも「全parameterを同じoptimizerへ入れる」「全tensorを同じprecisionで保持する」「全layerが独立に同じmetadataを作る」という前提を一つずつ外し、品質と実wall timeで採否を決める。

---

# 2026-09-26 一次資料

## HexaTrain

- [HexaTrain repository](https://github.com/yuubinnkyoku/HexaTrain)
- [HVX FP32 Muon / formal baseline](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/nicopedia-hvx-muon.md)
- [Muon quality pilot](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/nicopedia-v1024-d64-ffn128-muon-pilot.md)
- [HTP-native Muon investigation](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/nicopedia-htp-muon.md)
- [Headwise G1 gated-attention experiment](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/headwise-g1-gated-attention.md)
- [Transformer parameter metadata SSOT](https://github.com/yuubinnkyoku/HexaTrain/blob/main/metadata/transformer_parameter_metadata.json)
- [V1024/D64/FFN128 frozen final evaluation](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/nicopedia-v1024-d64-ffn128-final-evaluation.md)
- [D64/FFN128 capacity experiment](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/nicopedia-byte-bpe-v1024-d64-ffn128.md)

- [Muon Row-Geometry Audit](https://github.com/yuubinnkyoku/HexaTrain/blob/main/docs/muon-row-geometry-audit.md)

## Liquid AI / LFM3（2026-10-28追加）

- [LFM3公式発表（英語・実機探索の詳細）](https://www.liquid.ai/blog/lfm3)
- [LFM3公式発表（日本語）](https://www.liquid.ai/ja/blog/lfm3)
- [LFM3-1.7Bモデルカード](https://huggingface.co/LiquidAI/LFM3-1.7B)
- [LFM3-1.7B-Baseモデルカード](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)

## Muse Glimmer / Meta（2026-10-20追加）

- [Muse Glimmer 30B: An On-Device Agentic Model — Technical Report](https://arxiv.org/abs/2610.24628)（§2.3 Dense対MoE・MQA/GQA、§4.2 top-k蒸留・same-run soup、§7.1 PTQ、§7.2 DFlash）
- [Meta公式論文ページ](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/)
- [Muse Glimmer 30B model card](https://huggingface.co/meta-models/Muse-Glimmer-30B)

## Thinking Machines Lab / Inkling 2 Small（2026-11-05追加）

- [Introducing Inkling 2 Small — 原文](https://thinkingmachines.ai/news/inkling-2-small/)（H1〜H4・NVFP4・統合RL・自動研究・推論系の計測値）
- [AlphaXiv overview](https://www.alphaxiv.org/overview/2611.inkling-2-smallv1)
- [End-to-End 4-Bit Training — 原文](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)（NVFP4詳細recipe・転置再量子化・確率的丸め・RHT＋S2F6通信量子化・BBBK kernel・速度/CE測定値）（2026-11-13追加）

## Hexagon外部LLM実装（2026-11-14追加）

- [llama.cpp（QNN-HTP / Hexagon backend）](https://github.com/ggml-org/llama.cpp) — HTP上INT4 + INT8 accumulation、VTCM獲得改善、persistent graph
- [MobiInfer-Android（IPADS-SAI）](https://github.com/IPADS-SAI/Mobiinfer-Android) — ggml-hexagon、HTP0+HTP1分割、Gated Delta Net HTP実装、LES / O_DIRECT、逐層混合精度
- [llm.npu: Fast On-device LLM Inference with NPUs（ASPLOS 2025）](https://arxiv.org/html/2407.05858v2) — chunked prefill、shared buffer同期、NPU/CPU分担
- [llama.cpp-npu（haozixu）](https://github.com/haozixu/llama.cpp-npu) — Scaling LLM Test-Time Compute with Mobile NPU、cDSP 32bit VA制約
- [snapdragon-npu-llm（avisre）](https://github.com/avisre/snapdragon-npu-llm) — Hexagon v69でのLLM動作・skel運用の資料

## GLM / KDA / DSA / mHC

- [GLM-5.3-Flash Model Card](https://huggingface.co/zai-org/GLM-5.3-Flash)
- [GLM-5.3-Flash config.json](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)
- [GLM-5.3-Flash official article](https://z.ai/blog/glm-5.3-flash)
- [GLM-5 Technical Report](https://arxiv.org/abs/2602.15763)
- [Kimi Linear / KDA](https://arxiv.org/abs/2510.26692)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [One Token, Many Lessons / SWGDN](https://arxiv.org/abs/2611.33257)（2026-11-30追加）
- [DeepSeek-V3.2-Exp / DSA](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)
- [IndexCache](https://arxiv.org/abs/2603.12201)
- [mHC](https://arxiv.org/abs/2512.24880)
- [Multi-Token Prediction](https://arxiv.org/abs/2404.19737)
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)

## DeepSeek V4 / V4.1

- [DeepSeek-V4.1-Flash Technical Report](https://arxiv.org/abs/2609.19969)
- [DeepSeek-V4 Technical Report](https://arxiv.org/abs/2606.19348)
- [DeepSeek-V4.1-Flash model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [Engram](https://arxiv.org/abs/2601.07372)
- [DSpark](https://arxiv.org/abs/2607.05147)
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- [Gradient Multi-Normalization](https://arxiv.org/abs/2502.06742)
- [DeepSelect](https://github.com/deepseek-ai/DeepSelect)
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)

## Limite / Paradigma

- [Limite 1B - Violetto release](https://paradigma.inc/blog/limite-1b-violetto/)
- [Limite 1B - Violetto model](https://huggingface.co/paradigma-inc/limite-1b-violetto)
- [Limite Value Model MODEL_DETAILS.md](https://huggingface.co/paradigma-inc/limite-1b-value-model/blob/main/MODEL_DETAILS.md)
- [Limite Violetto vLLM implementation](https://github.com/paradigma-inc/limite-violetto)
- [Paradigma: A Retrospective on Our World Records](https://paradigma.inc/blog/a-retrospective-on-our-world-records/)
- [Exclusive Self Attention](https://arxiv.org/abs/2603.09078)
- [MUDDFormer](https://arxiv.org/abs/2502.12170)
- [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708)
- [Value Residual Learning](https://arxiv.org/abs/2410.17897)

## MiMo / Optimizer / Sparse Attention

- [HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing](https://arxiv.org/abs/2609.26368)
- [HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing](https://arxiv.org/abs/2602.03560)
- [MiMo-V2.6 Official Release](https://mimo.mi.com/docs/en-US/news/latest/v2-6)
- [MiMo-V2.6 Technical Report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/MiMo_V2_6_technical_report.pdf)
- [MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL)
- [MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL)
- [Muown: Row-Norm Control for Muon Optimization](https://arxiv.org/abs/2605.10797)
- [Muown official implementation](https://github.com/kcc-lion/muown)
- [Muown Implicitly Performs Angular Step-size Decay](https://arxiv.org/abs/2606.23637)
- [Can Muon Fine-tune Adam-Pretrained Models?](https://arxiv.org/abs/2605.10468)
- [MOPD: Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2606.30406)
- [Stabilizing MoE RL by Aligning Training and Inference Routers / R3](https://arxiv.org/abs/2510.11370)


