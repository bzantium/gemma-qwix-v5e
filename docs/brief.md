# Brief (series)

Revised 2026-12-05 after owner feedback at Gate A (four messages relayed by the coordinator): go
beyond "trying JAX quantization"; GPTQ, AWQ, RTN and Google's QAT checkpoint are baselines only;
pursue three own-contribution angles (number formats, Gemma-specific failure and fix, agent
search) as a series on one repo; first establish what TPU v5e natively supports; include a light
training side that fits one 16 GB chip. No claims about hardware we cannot run. The first-round brief
(single post, 12B vs E4B decision table) is in git history (commit 2663862).

- **Stage:** Gemma 4 12B-it on one Colab TPU v5e-1 (15.75 GiB HBM, 47 GB host RAM). bf16 weights
  are 22.2 GiB text-only (P2), so nothing runs without compression, and full QAT is impossible.
- **Stack:** jax 0.11.x, flax 0.12.x, qwix 0.1.10 (PyPI 2026-11-13), Tunix main 29989b5 (Gemma 4
  NNX model). Local: WSL CPU (7.9 GB RAM, one light process), Gemma 3 270M as the stand-in.
- **Reader:** an ML engineer who quantizes models for one accelerator, knows int8/int4, GPTQ and
  AWQ by name, and wants to know what actually works on a TPU in JAX and why.
- **Series promise:** on one 16 GB v5e, what 4-bit Gemma 4 12B really costs and how far one person
  can push it past the standard recipes: which formats the chip runs natively, and what the
  quality data says a 4-bit format should look like if you could design one into an accelerator
  (Part 1), where Gemma 4 breaks at 4 bits and a fix aimed at that cause, with and without a
  little training, measured against Google's QAT checkpoint (Part 2), and whether an agent finds
  better per-layer recipes than a greedy rule at the same eval budget (Part 4).
- **Part 1 framing (owner, 2026-12-05, after T0a):** the post should give insight for future
  accelerator design, not only "what to use on v5e". Its payoff is a closing section, working
  title "If I could add one 4-bit format to an accelerator": the trade-offs the data supports
  between quality, scale overhead and hardware complexity (shift-only power-of-two scales vs FP8
  scale multiplies), with measured and inferred clearly apart and no area or power claims beyond
  cited sources. The v5e measurements (int4 packed at 0.5 B/elem, int4 x int4 no faster than
  int8 x int8, decode bandwidth-bound) are the hardware data points. Side comparisons that do not
  feed this payoff are cut or moved to the repo.

## What v5e supports (opens Part 1)

| mode | documented | inferred from source | P7 measures |
|---|---|---|---|
| bf16 MXU | 197 TFLOPs, fp32 accumulate ([v5e](https://docs.cloud.google.com/tpu/docs/v5e)) | | achievable share of peak |
| int8 x int8 MXU | 393 TOPS ([v5e](https://docs.cloud.google.com/tpu/docs/v5e)); "int8 ... twice the FLOPs of bf16" (Pallas matmul doc) | `jax/_src/tpu_info.py` lists s8 x s8 native | TOPS, int32 accumulate |
| int8 weight x bf16 act | none | not in v5e native list; qwix feeds int8 into the dot (convert fused) | bf16 rate, bandwidth gain only? |
| int4 storage | none | XLA sub-byte packing (`sub_byte_normalization.h`); qwix KV int4 3.9x memory (`kv_cache.md`); qwix issue #328 says 1 byte (`nbytes`) | HBM bytes per element |
| int4 x int4 compute | none | `tpu_info.py`: 7.88e14 ops/s on v5e (2x int8) | real TOPS |
| fp8 compute | FP8 named for v5p and TPU7x only ([architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)) | contradictory: `tpu_info.py` fp8 ops = 0 for v5e yet e5m2/e4m3b11fnuz listed as supported dtypes | native or widened to bf16, per format |
| MXFP4 / NVFP4 / NF4 / codebook | none | qwix: MX formats "via JAX emulation" on v5e; NF4 emulated (slow path) | treated as quality-only simulation |

Rule for the series: a format gets speed and memory numbers only if P7 shows it native on v5e;
everything else is a quality-only simulation, said so in the text.

## Parts

| part | angle | main question | own contribution | training |
|---|---|---|---|---|
| 1 | number formats as design variables (RTN only; int8 as reference) | which design choices of a 4-bit format (block size, scale format, element format) buy quality per effective bit on Gemma 4 12B, what does v5e actually run, and what format would the data argue for in new hardware? | a block x scale x element sweep with scale overhead counted, the quality vs effective-bits frontier with the named formats placed on it, and a per-layer-type sensitivity check | none |
| 2 | Gemma-specific failure and fix (GPTQ/AWQ/QAT baselines live here) | which Gemma 4 parts break at 4 bits (QK-norm, k=v global layers, sliding vs global, embeddings, down_proj outliers), and does a fix aimed at that cause beat GPTQ/AWQ? | the diagnosis and a targeted fix; then block-wise learned scales/clipping (OmniQuant / EfficientQAT Block-AP style) and LoRA recovery on a frozen int4 base, against Google's QAT int4 | light, block by block / LoRA |
| 3 | what int4 buys at decode on v5e (Pallas kernel), revised 2026-12-06 (owner) | what does int4 actually buy on a v5e for Gemma 4 12B decode, in speed and memory, and how much of it does Part 2's best recipe (online Hadamard rotation + GPTQ, int4 g128 asym) give back? No vLLM (owner, 2026-12-06). See "Part 3 (Gate A, 2026-12-06)" below | an optimization journey: XLA baseline, a fused Pallas kernel step by step, the rotation's cost, whole-model tokens/s and HBM; the per-shape latency table Part 4 uses | none |
| 4 | (dropped 2026-12-07, owner: series ends at Part 3; parked in notes.md) agent search | under a KL budget, does an LLM agent proposing per-layer format/bits/method minimize measured v5e decode latency (Part 3's per-shape latency table) better than greedy sensitivity, ILP and random search at equal eval count? | the search setup and the equal-budget comparison | none |

Order 1 -> 2 -> 3 -> 4: each part's levers feed the next (formats -> fixes -> the fast path for the
chosen format -> the agent's action space).

Part 3 (fused kernel) added 2026-12-06, approved in principle by the owner (relayed by the
coordinator), placed after Part 2 and before the agent-search part, which becomes Part 4. Not
started: it gets its own Gate A (design, compute cap) after Part 2 wraps.

### Novelty check (literature and code, 2026-12-05)

- Angle 1: INT vs FP at fine granularity is studied (Chen et al. 2025,
  https://arxiv.org/abs/2510.25602, ICML 2026: FP4 ahead at 4 bit, NVINT4 can beat NVFP4 with
  Hadamard); per-layer INT/FP choice exists (MoFQ, https://arxiv.org/abs/2305.12356); non-uniform
  codebooks (SqueezeLLM). New here only: Gemma 4, TPU v5e native vs simulated, qwix. Honest framing:
  a reproduction plus a per-layer-type rule on a new model family and chip. Null risk low, novelty low.
- Angle 2: no published 4-bit failure analysis of Gemma 4 found; Gemma 3 has documented massive
  activations from stacked norms (https://arxiv.org/abs/2503.22329); outlier locations in other
  models (https://arxiv.org/abs/2506.01967). New: the Gemma 4 diagnosis and a targeted fix. Risk:
  the cause is generic (down_proj outliers), then the fix is a known one (keep or rotate).
- Angle 3: AutoML mixed precision exists (AMQ, EMNLP 2025, https://arxiv.org/abs/2509.12019);
  LLM agents for quantization hyperparameters (HAQA, https://arxiv.org/abs/2601.03484) and
  compression (ProfilingAgent, https://arxiv.org/abs/2509.05584). An equal-budget agent vs greedy
  vs random comparison on per-layer format/method is not found. Null risk high (agent ~ greedy);
  a null result is still reportable.

### Baselines (shared by all parts)

- RTN = plain qwix PTQ (verified: `quantize_params` absmax per channel or per tile, no data).
- GPTQ and AWQ: already in qwix (`qwix.contrib.gptq` since 2025-11, `awq` since 2026-02;
  also `smooth_quant`, `hadamard_rot`, `qep`). Not ported. P6 on the Tunix NNX Gemma: GPTQ fails on
  bf16 weights (`gptq_core.py:164`, bf16 buffer gets fp32 values), AWQ fails to load its scales
  into an NNX model (`WithAux` immutable; qwix's AWQ tests are Linen only). Fixes are the first
  struggle; upstream via fork PR + review first, no upstream PR without the owner. qwix GPTQ is
  single-pass (Hessians from the float model, no act-order); sequential/act-order are candidate
  improvements. Validated against a PyTorch reference on a small model (repo check).
- Google `gemma-4-12B-it-qat-q4_0-unquantized` (bf16, QAT for q4_0, block 32) under qwix int4
  tile 32: the ceiling ("can PTQ or light training close the gap to QAT?").

### Data and quality judged the same way in every part

Scope note (framing change, 2026-12-05): Part 1 uses KL (primary) and MMLU-Pro as the task anchor;
MATH-500 and the long-context suite run in Part 2. KL text is chat-formatted (UltraChat test_sft,
assistant targets only) since raw WikiText is off-distribution for the instruction-tuned model
(journal, Round 4); WikiText is a secondary column.

- Calibration and fine-tune: C4 en (allenai/c4, ODC-BY): 128 x 2048 tokens for calibration
  (GPTQ/AWQ convention); about 10M tokens for LoRA recovery and block-wise reconstruction.
- Eval suite (revised 2026-12-05 after the owner flagged GSM8K as likely at ceiling for 12B),
  disjoint from calibration, thinking OFF everywhere (stated in every table; thinking traces
  would multiply generation cost several times on one v5e, and Google's card numbers are with
  thinking, so ours sit lower and leave headroom):
  1. **Primary: KL to the 12B bf16 reference** (+ NLL) on 64 UltraChat-200k `test_sft` windows of
     512 tokens in Gemma 4's chat format with thinking off (the empty thought block restored),
     assistant targets only; bf16 from a layer-streamed forward, cached top-128 log-probs +
     logsumexp. WikiText-2 (CC BY-SA) is a secondary, repo-only column.
  2. **MMLU-Pro** (TIGER-Lab/MMLU-Pro, MIT per its HF card), log-prob scoring
     over the 10 options, zero-shot, fixed subject-stratified subset of 2,500 of 12,032 questions.
     Prefill only, so a true 12B bf16 row is possible by layer streaming. Card: 12B 77.2% (with
     thinking).
  3. **MATH-500** (HuggingFaceH4/MATH-500: no license tag on HF; drawn from MATH (Hendrycks et al.), MIT), greedy generation up to 1,024 tokens,
     exact match after normalisation. Resident rows only.
  4. **Long context**: RULER-style synthetic needle retrieval (generated by our script from the
     RULER recipe, Apache-2.0 code), 100 items each at 8k, 16k, 32k, sliding-window cache on,
     chunked prefill. Card: MRCR v2 8-needle 128k 43.4% for 12B. Resident rows only.
  GSM8K is dropped (likely near ceiling for 12B; few discordant pairs).
  Power (paired McNemar, alpha 0.05 two-sided, power 0.8, n ~ 7.84 d / delta^2 with d the share
  of items that flip): at d = 0.10 to 0.15, a 3-point drop needs about 870 to 1,300 items and a
  2-point drop about 1,960 to 2,940. So MMLU-Pro 2,500 resolves about 2 to 2.5 points; MATH-500
  resolves only about 4 to 5 points; long context (300) only large drops (about 6 points). The
  text says which differences are resolved. d is measured on the first rows and n revisited.
  Part 4's search proxy: KL on 16 C4 validation windows, never the final eval.

- **Hypotheses (Part 1, the first post; Parts 2 and 3 get theirs at their own Gate A refresh):**
  - H1: on v5e, int8 x int8 runs near 2x bf16 TOPS and int4 storage is packed (0.5 B/elem in HBM);
    fp8 and int4 x int4 matmuls run no faster than bf16 (false if P7 shows any of them native).
  - H4 (design variables, added with the framing change; restated after plan check 3): over block
    size {16, 32, 64, 128} x scale format {E8M0 power of two, FP8 E4M3 two-level, bf16} x element
    {int4, E2M1; NF4 as a codebook reference; asymmetric int4 for the g128 recipes}, effective bits
    = 4 + (scale bits + zero bits) / block, compared only at matched bits: 4.125 (int4/128/bf16 vs
    64/e8m0 vs 64/e4m3), 4.25 (64/bf16 vs 32/e8m0 vs 32/e4m3), 4.5 (32/bf16 vs 16/e8m0 vs 16/e4m3).
    (a) At matched bits, spending the bits on a smaller block with an 8-bit scale beats a larger
    block with a bf16 scale (false if the paired bootstrap CI of the KL difference includes 0 or
    favours bf16 in two of the three slices). (b) E4M3 scales beat E8M0 at the same block (false if
    the CI includes 0 at blocks 16 and 32; that would mean shift-only scales cost no quality).
    E8M0 gets a fair search (round up or one or two steps down); the OCP rounding is a separate
    row that carries the MXFP4 label. Frontier membership is reported as the share of bootstrap
    resamples of the 48 score windows in which a config is on the front.
    Scope of the verdict: weight storage for bandwidth-bound decode (weights fake-quantized,
    activations bf16); 4-bit compute (W4A4) is not measured, and the closing section says so.
  - H2 (now one slice of H4): at 4.25 bits, E2M1 and NF4 elements keep KL lower than int4.
  - H3 (demoted to a supporting check): the best element format differs by layer type enough
    that a per-type rule, picked on 16 windows and scored on 48 at no higher mean bits, beats the
    best uniform format (false if the paired bootstrap CI includes 0). Reported briefly; it feeds
    the closing section only if per-layer-type mixing changes the hardware argument.
  - Branch (P2-14): if int4 is not packed in v5e HBM, 4-bit saves no memory over int8 through
    qwix, and Part 1 says so.
- **Narrative style:** Part 1: explainer opening (what the chip does, measured), then a design-space
  study (the sweep and the frontier), ending with the "one 4-bit format" argument.
  Part 2: investigation (failure -> cause -> fix) then a short journey (training). Part 3: optimization journey (the kernel). Part 4:
  comparison with a fair-budget protocol.
- **Title candidates (Part 1):** "Four Bits, Many Formats: What a TPU v5e Really Runs for Gemma 4
  12B" (approved for now at Gate A); after the framing change also "If I Could Add One 4-bit
  Format: Lessons from Gemma 4 12B on a TPU v5e"; "Block, Scale, Element: Designing a 4-bit Format
  with Gemma 4 on TPU v5e". The title is settled at Gate B.
- **Out of scope (Parts 1 and 2):** any hardware not accessible; KV cache quantization; 26B-A4B
  MoE and 31B; multi-chip. Kernels for non-native formats and a serving stack (vLLM TPU) are Part 3.
- **Companion repo:** `gemma-qwix-v5e` (approved), github.com/bzantium/gemma-qwix-v5e, private.
- **Part 1 compute used:** about 20 to 25 units (runtime gqv5e-c3, 13:15 to about 18:15 UTC on
  2026-12-05, 4.0 to 5.0 h at 5 units/h); runtime released.
- **Published:** merged 2026-12-15 (#83, #84, #85), live 12-16, 12-19, 12-22 09:00 KST; **Announced:** not yet
- **Going public:** 2026-12-15 (owner approved making the repo public ahead of all three parts)

## Series arc (2026-12-06, independent arc review; owner-approved with changes)

- **Autonomy rule (owner, 2026-12-06):** run Parts 2 -> 3 -> 4 in sequence without stopping at
  each gate for approval. Part 3's design is revised from Part 2's results and Part 4's from Parts 2
  and 3; each gate still gets its plan review, then proceeds on the recommended design. Ask the
  owner (through the coordinator) only when a decision would change something already decided: a
  part's promise or main question, dropping or swapping a part, a result that makes a headline
  claim false, the vLLM-vs-JAX ending if it changes the agreed plan, or anything else that reverses
  an owner decision. Also ask for: compute beyond the remaining Colab balance (84.17 units at the
  start of Part 2; Part 2 within 70), buying units, and anything public (repo visibility, blog PR
  merges, upstream PRs, posts). Progress reports at milestones only. Part 1's publication steps on
  2026-12-12 go through the coordinator.
- **Eval protocol (owner decision, 2026-12-06):** keep the eval as is: thinking off everywhere,
  MMLU-Pro zero-shot with log-prob scoring of the answer letters, no thinking-on rows.
- **Working rule (owner, 2026-12-06):** feasibility first, cheaply: `docs/feasibility.md` keeps,
  per part, the riskiest assumptions, what was checked with zero-unit probes (docs, source, tiny
  local runs under `scripts/capped.sh`, existing data) and a go / risk / blocker verdict. Execution
  stays strictly sequential: finish Part 2; revise Part 3's design from Part 2's results at its
  Gate A; revise Part 4 from Parts 2 and 3 at its Gate A. The feasibility doc feeds those gates and
  commits to nothing.

This section wins over older text above where they differ.

- **Through-line:** on a chip without FP4, the scale decides both quality and cost. Working series
  title (internal, not in Part 1): "The Scale Decides: 4-bit Gemma 4 on One TPU v5e".
- **Published text:** no forward reference beyond the next part, and no fixed part count. Part 1
  says only that it is the first post of a series and hands off to Part 2.
- **Navigation rule:** when a later part publishes, each earlier part gets a dated series-list link
  at its end.
- **Publish dates (owner, 2026-12-07, 3-day spacing):** Part 1 2026-12-12, Part 2 2026-12-15,
  Part 3 2026-12-18, each 15:00 KST. Series-list links use these dates.
- **Part 1** hand-off: even the v5e-shaped recipe (int4, block 32, E4M3 scale) lands at MXFP4's KL
  (0.165), so format alone does not close the gap; the next post looks inside the model.
- **Part 2** ends on the hand-off question: fixed models and fine scales still lose 30 to 60% of
  the decode gain at XLA level; can a kernel remove that cost? P2-6 (fix cost on v5e, resident
  run) moves to the start of Part 3 as its baseline. P2-2b is closed (not run; the end-to-end type
  rows answer it). The stacked-GPTQ rows moved into the body after the Round 23 rule and story A
  (review P5).
  The training section stays short.
- **Part 3** (revised 2026-12-06 by the owner, relayed by the coordinator; wins over the older
  text in this bullet's place, kept in git history): the question is what int4 actually buys on a
  v5e for Gemma 4 12B decode, in speed and memory, and how much of it Part 2's best recipe
  (online Hadamard rotation + GPTQ) gives back. Narrative: optimization journey; the fused Pallas
  kernel is the main lever, the rotation's cost is one section, an NVFP4-like lookup only if it
  serves the story cheaply. **No vLLM** (owner decision 2026-12-06; the survey
  `results/probe/p30_vllm_tpu_survey.md` also found serving Gemma 4 12B on vLLM TPU v5e blocked).
  The closing "in a real server" section is dropped. W8A8/W4A8 prefill and speculative decoding
  stay parked (notes.md).
- **Part 4 gate (what Part 3 must deliver for Part 4 to be worth doing):** (1) a per-shape latency
  table: each of Gemma 4 12B's nine linear shapes x {bf16, int8 per channel, int4 per channel,
  int4 g128 asym, int4 g32} x {XLA, kernel} x batch {1, 8}, with and without the online rotation,
  medians with run-to-run spread; (2) an additivity check: the per-shape times summed over the 48
  layers predict the measured whole-model decode step within 15%, so the table can stand in for a
  measured objective; (3) formats that differ in latency on the kernel path by more than the
  run-to-run spread (if every 4-bit layout runs at the same speed, latency collapses to bytes and
  Part 4's objective is the Part 1 bytes axis again, so Part 4 is re-scoped at its gate). If (2)
  fails, Part 4 measures latency end to end per candidate (costlier) or is re-scoped.
- **Part 4 gate result (Part 3 Phase 2, 2026-12-06): fails on (2); Part 4 is re-scoped at its
  gate.** (1) delivered with gaps: per-shape table for 7 shapes x {bf16, int8 pc, int4 pc, XLA int4
  g128 best-of} and kernel {g128, per channel, g32} x batch {1, 8}, rotation per K, 3 processes
  (results/probe/p3_5/; kernel g32 for down missing, VMEM). (2) fails: summed over the 48 layers the
  table predicts the kernel at 1.10x int8 (scan harness) or 1.51x (unrolled harness), while the
  measured full-model step is 1.68x (results/probe/p3_7/, journal Rounds 43-44): small isolated
  decode matmuls on v5e are not additive and misrank formats. (3) on the full model: kernel g128
  12.31, per channel 12.12, g32 16.70 ms per token at batch 1 (spread under 0.1%), so layouts do
  differ, mostly by bytes (g32 is the exception). What Part 4 does instead (end-to-end latency per
  candidate, or the bytes axis) is the owner's call through the coordinator; not decided here.
  The Part 3 post uses full-model numbers for every speed claim.
- **Series ends at Part 3 (2026-12-07, owner, verbatim "진행" on the coordinator's plan after reading
  Parts 1-3 side by side).** No Part 4; the agent-search part moves to notes.md (parked). The Part 3
  post closes the story with a backward-looking paragraph tying the three posts through the scale,
  with no promise of more posts and no announced end ("no fixed part count" in the series arc stays
  true). Part 3 revision asked at the same time: Part 2 references cut to 3-4, earlier posts named one
  way ("the first post" / "the previous post"), TL;DR to 3 bullets, no new runs.
- **Part 4** objective: minimize measured v5e decode latency (from Part 3's per-shape latency
  table, see the Part 4 gate above) under a KL budget, not bytes; served as JAX, no vLLM. Before planning it, write down why an agent could beat ILP
  here: KL interactions across layers are not additive, which an ILP over per-layer costs assumes.

## Probe results

- P2 abstract footprint (local CPU, `results/probe/p2_footprint.*`), text-only GiB: 12B 22.18
  bf16 / 12.03 int8 / int4 12.03 by JAX itemsize, 6.96 if packed; E4B 14.0 / 10.31; 31B 16.3 even
  packed; 26B-A4B experts unmatched and tile 128 fails on 2112.
- P1b CPU sanity (`p1b_cpu_sanity.*`): qwix PTQ runs on a tiny random Gemma 4; int4 leaves report
  1.0 B/elem (`nbytes`).
- P4 Gemma 3 270M-it on CPU (`p4_cpu_gemma3.py`, `p4_cpu_gemma3_270m_it.{log,json}`), 8 x 256
  WikiText-2 windows: NLL bf16 4.703; int8_w 4.698 (top-1 agree 94.2%); int4_w per-channel 6.116
  (39.1%); int4_w g128 5.527 (55.5%); w8a8 4.767 (85.1%). int4 is badly hurt on this small model;
  group size matters.
- P5 API surface (`p5_api_surface_{qwix,aqt}.txt`): qwix 0.1.10 public API and contrib; AQT
  (aqtp 0.9.0) still installs, end-of-life per its README.
- P6 qwix GPTQ/AWQ on the Tunix NNX Gemma 3 270M (`p6_cpu_gptq_awq.*`): both fail as shipped
  (see Baselines). P6b (GPTQ with fp32 weights on 270M) was stopped at the coordinator's request
  (5 GB RSS on this PC; `p6b_cpu_gptq_fp32.log` has only the bf16 row). P6c on a tiny random
  2-layer Gemma 3 layout (`p6c_tiny_gptq_awq.*`, peak RSS about 1.6 GB): RTN int4 rel. error
  0.227; GPTQ on bf16 weights fails the same way; GPTQ on fp32 weights did not finish within the
  600 s limit on CPU (the column loop is slow on CPU), AWQ not reached. GPTQ/AWQ checks move to a
  bigger host (L2).
- P7 v5e dtype matrix (`p7_v5e_dtype_matrix.py`): written, CPU smoke run passes (s4 x s4 is
  rejected by the CPU backend, kept as data). **Pending TPU**: first job, ~0.3 h.
- **Pending TPU** (scripts ready): P0 install, P1 E2B quant (~0.3 h), P3 int4 HBM (~0.05 h).
  No v5e-1 could be created on 2026-12-05 (17 attempts, FAILED_PRECONDITION; owner: no Colab
  compute now; no further attempts).

## Gate A

- **Approved:** 2026-12-05, by the owner (relayed by the coordinator). 3-part series approved (extended to 4 parts on 2026-12-06, see Series arc); Parts 2 and 3 get a
  short re-approval after Part 1 data. Recommendations accepted: if int4 is not packed in HBM,
  report it plainly (quality + that fact); Part 2 training methods decided after Part 1 data; L2
  reference comparison may use a Colab CPU high-mem runtime (small units); repo name
  `gemma-qwix-v5e`; title candidate 1 for now. Quality suite as revised (KL/NLL primary, MMLU-Pro
  2,500 log-prob, MATH-500 and long context on resident rows, thinking off).
- **Compute cap:** Part 1: TPU v5e-1 for at most 18 h (about 90 units at the assumed 5 units/h),
  including the L2 CPU high-mem run. The Colab budget is 100 compute units; units tracked per
  session in the journal (estimated from runtime hours when the API shows no balance). If Part 1
  would pass about 90 units: stop and ask.

## Part 2 (Gate A refresh, 2026-12-06)

Owner approval of scope and compute (relayed by the coordinator):
scope 1, compute A. This section is Part 2's brief; where it differs from the series sections
above (Parts table, eval suite, P2-* plan row), this section wins.

- **Reader:** the Part 1 reader, now holding a format they cannot change.
- **Motive (owner answer, 2026-12-06, F2):** "1편에 이어서 쓰는 글이니까 1편 진행하면서 생긴 의문점으로
  보면 되지 않을까?" Part 2 opens by linking Part 1 and stating the question Part 1 left me with,
  in first person, built only from what Part 1 says: in Part 1 I changed the format around a fixed
  model and no format closed the gap (even the v5e-shaped recipe, int4 block 32 with E4M3 scales,
  stayed at MXFP4's KL); so where inside the model do the lost points go, and does a fix aimed
  there win them back (Part 1's last paragraph promises this). No new personal backstory, no
  abstract curiosity; "I" throughout, as in Part 1.
- **Promise:** int4 with group-128 scales and MXFP4's power-of-two scales are the 4-bit formats
  hardware and kernels already ship, and on Gemma 4 12B they lose about 6 and 5 MMLU-Pro points
  (Part 1: 51.9 and 52.8 against 57.9 for bf16). Part 2 finds where in the model those points go
  and why, and tests whether a fix aimed at that cause beats cause-agnostic fixes at the same bytes
  (keeping the most sensitive tensors in higher precision, Hadamard rotation), with RTN, GPTQ, AWQ
  and Google's QAT checkpoint as baselines and one light training method on top.
- **Main question:** if the format is fixed and coarse, where does Gemma 4 break, and is knowing
  the cause worth more than a generic fix?
- **Narrative style:** investigation (failure, cause, fix) then a short journey (training), per
  the series plan. Opening: Part 1's two coarse formats and their lost points, then "the format
  is fixed; fix the model".
- **Why the format is fixed (opening, needs naming):** int4 g128 is what GPU int4 kernels and the
  GPTQ/AWQ checkpoint ecosystem ship; MXFP4 is the OCP format gpt-oss ships its MoE weights in and
  that MX-capable silicon runs. The opening introduces Part 1's 51.9 (int4 g128 asym, a repo row in
  Part 1) and explains its 4.156 bits (the 4-bit zero point; Part 1's body quotes symmetric
  int4 g128 at 4.125). On v5e both are emulated, so the cost paragraph says "where no kernel
  exists".
- **Bridge from Part 1:** Part 1 changed the format around a fixed model; Part 2 holds the format
  fixed. Part 1's measurement setup (layer-streamed bf16 reference, chat KL with the thought block,
  MMLU-Pro 2,500) is linked, not retold.
- **Structure (draft):**
  | section | carries |
  |---|---|
  | Two coarse formats, five and six points lost | the hook, Part 1 numbers, why the format is fixed in practice |
  | Where the points go | per-layer x per-type error map for both formats; the few places that carry most of it |
  | Why there | the cause: weight or activation outliers, scale rounding, which layers and why (Gemma 4 architecture) |
  | A fix aimed at the cause, against two that aren't | story A (Round 25, review P5): per format four rows with bits, RTN, targeted under RTN, GPTQ + targeted, GPTQ + Hadamard; one sentence that under RTN the targeted fix beats AWQ, Hadamard and keep-k (repo table linked); then rotation + GPTQ wins in both formats, and why as far as the data shows (h6rot check); QAT and GPTQ as baseline columns; predicted winner written down first. Knob grid, keep-k interpolation and half-gap rule stay in the repo |
  | A little training | int4 g128 only: one method (Block-AP or LoRA, chosen by the memory dry run and the cause), KL to the bf16 teacher, against QAT re-quantized to g128 |
  | What the fix costs on the chip | one paragraph: each fix's decode-time cost on v5e (table in the repo), and the final model resident on the chip: HBM, tokens/s, a profiler trace |
  | (ending) | measured vs inferred; what a format designer and a model owner should each take away |
- **Hypotheses (predictions written before the runs; restated after plan review P4):**
  - H5 (localization, in bytes): ranking tensors by local output error per parameter (with only
    that tensor quantized, bf16 inputs; picked on windows 0-15), restoring the top tensors to bf16
    recovers at least 3x their byte share of the KL gap at a byte share of 2% and 5% (false if the
    recovery is within the random-tensor control at matched bytes, 3 seeds). Whole-type rows (all
    o, all kv, all down) are the second control. Prediction: per byte the attention projections
    carry the loss (Part 1 E5: kv 20% of the summed gap from 6% of linear parameters, o 17% from
    8%, the global k=v projection 7% from 0.15%), not down_proj (25% from 26%).
    Branch if H5 is false (the loss is diffuse): the cause is tested on all tensors, the contest is
    channel scaling vs Hadamard everywhere, and the post's point becomes "Gemma 4 has no weak spot
    at 4 bits; the cost is spread out, so a generic fix is the right one".
  - H6 (cause, interventional): on each flagged tensor, with cached calibration inputs, the local
    error is re-measured with bf16 kept for (a) the weight columns of the top input channels by
    activation magnitude, (b) an equal number of weights in the top-max blocks, (c) for MXFP4, the
    exact (unrounded) block scale. The cause is the intervention that removes the most error at
    equal parameters (activation outliers, weight outliers, scale rounding). Prediction: (a) for
    int4 g128, (a) then (c) for MXFP4. Checked against the end-to-end ranking: Spearman of local
    error vs single-layer KL (48 layers per format, repo).
  - H7 (fix): at equal bytes, the cause-targeted fix beats AWQ, Hadamard and the keep-k curve
    interpolated at the same bits, on KL (paired bootstrap, windows 16-63), and closes at least
    half of the KL gap to the reference row of the same family (NVFP4-like for MXFP4; int4 g16
    E4M3 for int4 g128). MMLU-Pro is reported as a paired difference with its interval and called
    resolved or not (2,500 items resolve about 2 to 2.5 points). How the targeted fix differs from
    AWQ is written down before the run (only the flagged tensors, scales from the H6 statistics,
    the cause-specific form, e.g. per-block exceptions for weight outliers). Every arm gets the
    same knob budget, fixed in advance and picked on windows 0-15 (scaling alpha grid; Hadamard on
    flagged inputs vs all; keep-k k in {1, 3, 10}). Predicted winner, journaled first: the targeted
    fix, then Hadamard, then AWQ, then keep-k. False if Hadamard or AWQ is within its CI or ahead;
    then the post says knowing the cause bought nothing over a generic fix. Stacked rows for the
    int4 track: targeted fix + GPTQ and Hadamard + GPTQ (QuaRot style, Hessians rotated).
    MXFP4's searched E8M0 scale is not rerun: Part 1 already has it (KL 0.160 vs 0.165 for the
    OCP rule) and it is cited as the rounding-only fix.
  - H8 (training, int4 g128 only): one training method on top of the best PTQ row (picked on
    windows 0-15) closes at least half of the KL gap between that row and Google's QAT checkpoint
    re-quantized to int4 g128 (equal bytes), without lowering MMLU-Pro (false if under a quarter).
    If the QAT row is no better than the best PTQ row, H8 is restated against the bf16 gap and the
    post says QAT did not transfer to group-128 scales. Note: training on KL to the teacher
    optimizes the scoring metric, so MMLU-Pro is the check that it generalized.
    Placement 2026-12-06: H8 moved to `repo` (owner cut, off the main line). Result in
    results.md P2-5; the post has no training section.
- **Equal bytes:** every comparison is at the same effective bits as the format it fixes (int4
  g128 asym 4.156 with its 4-bit zero point, MXFP4 4.25); a fix that adds bytes (keep-k, outlier
  exceptions) pays for them by the same bytes taken elsewhere or is reported at its true bits on
  the frontier. Google's QAT checkpoint is for q4_0 (block 32): it is scored at int4 g32 (4.5) and
  also re-quantized to the two coarse formats. This replaces ledger P2-12's "all rows at g32".
- **Eval:** KL on windows 16-63 (16 picked, 48 scored, as in Part 1), MMLU-Pro 2,500 on headline
  rows. MATH-500 and long context dropped (compute A).
- **Training (compute A):** one method. Prior: Block-AP (learned clipping and scales block by block
  against cached bf16 block outputs), because the layer-streamed harness already runs one block at
  a time and a 12B LoRA needs the whole int4 model plus activations and optimizer state on one
  15.75 GiB chip. The memory dry run (a 2-layer 12B slice) decides; if the cause is localized to
  a few tensors, training only those is the cheaper variant. KL to the teacher, never C4 LM loss.
- **Compute cap (Part 2):** 70 Colab units (about 14 h of v5e-1 at the assumed 5 units/h), of about
  75 remaining. Estimate in plan.md. If Part 2 would pass 70: stop and ask.
- **Out of scope:** formats other than the two coarse ones (NVFP4-like is a reference row only),
  W4A4, KV cache, other models, MATH-500 and long context, a second training method.
- **Title candidates:** "The Format Is Fixed: Where Gemma 4 Breaks at 4 Bits"; "Five Points
  Lost: Tracing Gemma 4's 4-bit Failure to Its Cause"; "When You Can't Change the Format: Fixing
  Gemma 4 for Coarse 4-bit Scales".
- **Title candidates after the results (draft, 2026-12-06, revised after review D7):** rotation
  alone helps int4 slightly end to end (KL 0.181 to 0.171, resolved) and hurts MXFP4 (0.165 to
  0.226); with GPTQ it is the lowest-KL row in both (int4 0.087 to 0.046, MXFP4 0.101 to 0.074).
  So "only with GPTQ" overstates int4 and was dropped. Candidates: (1) "A Few Loud Channels: Why
  Rotation Helps 4-bit Gemma 4 Most With GPTQ" (in the draft); (2) "A Few Loud Channels: Why
  Rotation Pays Off for 4-bit Gemma 4 Once GPTQ Joins It". Earlier candidates "Only With GPTQ",
  "Rotation Alone Made It Worse" and "Rotation Needs GPTQ to Fix It" overclaim for int4.
- **Title (owner pick 2026-12-06):** "A Few Loud Channels: Why Rotation Alone Isn't Enough for
  4-bit Gemma 4". Chosen for the story: the twist (rotation alone barely helps int4 and hurts
  MXFP4) in the title, GPTQ as the payoff in the body.
- **Cover (owner's choice for this post, 2026-12-06):** B of the photoreal round, the console's
  meter bridge twice (two of sixteen meters pinned above, all sixteen even below), without the
  message line; meter lights drawn in code (`analysis/cover_ai_p2_composite.py`). A per-post
  decision: the site's "one message line" rule is unchanged.
- **Gate A (Part 2) approved:** 2026-12-06, by the owner (relayed by the coordinator), as written
  above: scope 1 (trace and fix the coarse formats), compute A (one training method), estimate
  about 62 units, cap 70. Also approved: the Part 1 title stays; state files may be public once
  owner quotes are paraphrased; the public history is rewritten (scrubbed) and force-pushed just
  before the repo goes public, with a fresh scan reported first. No upstream PR (fork PR and
  review only).
- **Series revision (owner, 2026-12-07):** rotation plus GPTQ is described as closest to bf16 (lowest KL), never best or a win; MMLU-Pro noise gets equal weight; no "not run" or "did not time" asides in posts (repo only).

## Part 3 (Gate A, 2026-12-06)

Written for Part 3's Gate A from the owner's direction of 2026-12-06 (relayed by the coordinator),
which wins over the Parts table's older Part 3 text and over the vLLM section once planned here.
Part 2's final title: "A Few Loud Channels: Why Rotation Alone Isn't Enough for 4-bit Gemma 4".

- **Reader:** the Part 2 reader, now holding a recipe (int4 g128 asym, GPTQ + online block
  Hadamard) and asking what it buys on the chip. Knows what a matmul kernel and HBM bandwidth are;
  has not written Pallas.
- **Motive (from Part 2's ending, in first person):** Part 2's best recipe keeps every weight in 4
  bits, but the first post found v5e's int4 matmul no faster than int8 and timed the per-block
  scale eating much of int4's saving at XLA level, and the recipe adds a rotation at every decode
  step. So: what does 4-bit actually buy on this chip, and what does it take to get it?
- **Promise (draft, to be settled by the runs):** on a TPU v5e, int4 Gemma 4 12B decodes slower than
  int8 as XLA compiles it, because of the per-block scales and zero points; a fused Pallas kernel
  that unpacks the 4-bit codes and applies the block scales in VMEM turns int4's half-size weights
  into a real decode speedup over int8 (H10 decides how much), the online rotation of Part 2's
  recipe costs little on top (H11), and half-size weights free about 4.8 GiB of HBM for KV cache
  and batch (H12). (P32 v2: 1.8x slower than int8 at XLA level in the linear layers; first-cut
  kernel already 1.45x faster than XLA's g128.)
- **Main question:** where does int4's speed go on a v5e, and how much of it can one hand-written
  kernel win back for Part 2's recipe?
- **Narrative style:** optimization journey (structure.md 2), because the material is a baseline
  (XLA) and a sequence of kernel changes each with its gain on the same chip, and the reader
  (a practitioner) wants the recipe and which steps mattered. One section borrows the explainer
  (what a decode step should cost: the bytes model). Grouped by cause, not a changelog.
- **Prior work:**
  - Marlin (Frantar et al., https://arxiv.org/abs/2408.11743): FP16 x INT4 GPU kernel for
    decode that fuses unpacking and dequantization into the GEMM and reaches near-ideal 4x at small
    batch on GPUs. The TPU analogue is what this post builds; the Pallas TPU docs
    (https://docs.jax.dev/en/latest/pallas/tpu/details.html) say "the hardware generally only
    supports elementwise computation using 32-bit types" and list jnp.int4 as unsupported (uint4
    passes, P32), so the unpack runs as 32-bit vector ops.
  - tokamax `gmm_v2` and tpu-inference `blockwise_kernel.py` (survey p30): Pallas TPU kernels that
    dequantize int4 tiles in VMEM, and on v5e only for groups smaller than 128; group 128 and per
    channel fall back to XLA dequantize-then-matmul. No decode numbers for v5e (no v5e CI, issue
    #3543).
  - JAX Pallas TPU matmul guide (https://docs.jax.dev/en/latest/pallas/tpu/matmul.html): tiling,
    pipelining, v5e as the reference chip (819 GB/s, 197 TFLOP/s bf16); no int4.
  - Part 1 E0 / E4 of this series: int4 packed in HBM at 0.5 B/elem; s4 x s4 at the int8 rate;
    block scales in XLA at 8192^2, M = 8: int4 g128 0.161 ms vs bf16 0.209.
- **What this post adds:** the measured cost of 4-bit weights on a v5e for a real 12B model at
  decode, XLA vs a kernel built step by step with each step's cause, the cost of the online
  rotation, and whole-model tokens/s and HBM; plus the per-shape latency table (repo) Part 4 needs.
- **Probe results (Part 3, 2026-12-06):**
  - P31 (`results/probe/p31_kernel_cpu.{py,json}`): the first-cut kernel (`q/w4kernel.py`, int4
    codes x bf16, per-128-block scale and zero point applied to each block's partial sum) matches a
    float reference in Pallas interpret mode on CPU (relative error 0.3%, bf16 rounding), for both
    weight carriers (jnp.uint4 as is; int32 with 8 nibbles unpacked by shift and mask).
  - P32 (`results/probe/p32_tpu_shapes.py`, runtime gqv5e-p2a3, about 15 min of TPU over four
    runs). v1 (`p32/p32.jsonl`, `p32_n3840.jsonl`) had two flaws found by plan review P8: XLA's int4
    g128 at batch 1 ran unpadded while the kernel pads to 8 rows, and the activation was loop-invariant
    so x-only work could be hoisted. **v2** (`p32/p32_v2.jsonl`, summary `p32_summary.py`) gives each
    scan step its own activation and also times XLA with the batch padded to 8. ms per weight at
    batch 1 (scan over 8 weights; the per-op floor, `noop`, is 0.017 to 0.025 ms and is included):

    | shape (K x N) | bf16 | int8 per channel | int4 per channel | int4 g128 asym, XLA (best of 4) | first-cut kernel |
    |---|---:|---:|---:|---:|---:|
    | q, kv (3840 x 4096) | 0.071 | 0.050 | 0.042 | 0.062 | 0.056 |
    | q global (3840 x 8192) | 0.112 | 0.070 | 0.058 | 0.136 | 0.084 |
    | gate, up (3840 x 15360) | 0.186 | 0.109 | 0.091 | 0.226 | 0.141 |
    | o (4096 x 3840) | 0.078 | 0.055 | 0.045 | 0.065 | 0.061 |
    | down (15360 x 3840) | 0.185 | 0.108 | 0.091 | 0.225 | 0.151 |

    Summed over the 48 layers at batch 1: bf16 37.6 ms per token (does not fit), int8 per channel
    23.2, int4 per channel 19.4, **int4 g128 asym through XLA 42.2 (1.8x slower than int8)**,
    first-cut kernel 29.2 (1.26x slower than int8, 1.45x faster than XLA's g128). At batch 8 XLA's
    g128 is 44.8 and int8 23.5. Unpadded at batch 1, XLA's g128 would be 116.6 ms (its per-block
    dot at M = 1 is 3x slower than at M = 8 on the wide shapes), which v1 had reported as "5x".
    The online block Hadamard (block 256 for K = 3840, 1024 otherwise), now on a fresh activation
    every step, times at the per-op floor (0.018 to 0.029 ms vs noop 0.017 to 0.028): its own work
    is below what this harness resolves; its cost in the whole model (four extra ops per layer) is
    H11's to measure. int8 per channel reaches about 530 GB/s on the big shapes, int4 per channel
    about 320 (XLA's int4 unpack already falls short of bandwidth without any blocks), the
    first-cut kernel about 215 in int4 bytes.
  - P33 (`results/probe/p33_bytes_model.{py,json}`): bytes a batch-1 decode step reads, text
    weights: linear 10.90 B params, tied embedding 1.01 B (bf16 lm_head, 1.88 GiB). int8 per
    channel 12.03 GiB, int4 g128 asym 7.15 GiB (lm_head 26% of it), NVFP4-like 7.59. At 642 GB/s
    (bf16's measured rate in Part 1 E4): int8 about 50 tokens/s, int4 g128 about 84, so the ideal
    int4 over int8 speedup at batch 1 is about 1.68x with the lm_head kept in bf16.
  - Colab balance: about 40 units at about 13:55 UTC (owner, from the Colab UI). Part 2 started at
    84.17 with runtime gqv5e-p2a3 up from 00:51 UTC, so the real burn is about (84.17 - 40) / 13.1 h
    = **3.4 units per hour** of runtime, used or idle (not the assumed 5).
- **Hypotheses (predictions written before the Phase 2 runs; restated after plan review P8):**
  - H9 (XLA baseline): with Part 2's int4 g128 asym weights held in HBM, whole-model batch-1 decode
    through XLA (the best of unpadded and padded-to-8, dequantize and per-block dot, and qwix's own
    int4 path) is slower than int8 per channel (false if its tokens/s is above int8's by more than
    the run-to-run spread). P32 v2 predicts about 1.8x slower in the linear layers.
  - H10 (the kernel): a fused Pallas kernel brings int4 g128 asym, stored at its true bytes (4-bit
    zero point), to at least 1.4x int8 per channel's batch-1 decode tokens/s end to end (ideal 1.68x
    from P33) and above int4 per channel through XLA (false if under 1.2x int8). Steps follow the
    stop rule in plan.md (P3-2).
  - H11 (rotation): the online block Hadamard of Part 2's recipe (four rotated inputs per layer:
    attention input, o input, MLP input, down input), as a separate op, costs under 5% of the decode
    step on the kernel path (false if over 10%); only if it is over 5% is a fused prologue built.
  - H12 (memory, made testable after P8-4): with the sliding-window KV cache on (a ring of 1024 for
    the 40 sliding layers, stated), int4 g128 frees about 4.8 GiB of HBM over int8 (measured after
    load, `memory_stats`), and the largest batch at 8k context matches free HBM / measured KV bytes
    per sequence within one sequence for both formats (false otherwise), at least 2x int8's
    (false if under 1.5x). Tokens/s at 8k at each format's largest batch says what the memory buys.
  - P3-0 check (P8-6, decides whether the kernel story stands): int4 per channel already decodes
    faster than int8 through plain XLA (P32 v2: 19.4 vs 23.2 ms). The recipe keeps g128 blocks
    because they cost less quality; P3-0 measures how much: KL of int4 per channel with RTN and with
    GPTQ + Hadamard. Prediction: per-channel GPTQ + Hadamard lands well above the recipe's 0.046
    (outside its interval). If it does not, the blocks buy nothing with rotation and GPTQ, the kernel
    is not needed for this recipe, and the promise changes: stop and ask.
- **Structure (draft):**

  | part | section | job | words |
  |---|---|---|---:|
  | hook | The recipe that runs slower than int8 | Part 2's recipe at XLA level vs int8, batch-1 tokens/s (H9); the question | 300 |
  | explainer | What a decode step should cost | bytes per token per format (P33), the ideal int4 speedup with the bf16 lm_head, why XLA misses it (where the scale and zero point land) | 350 |
  | journey 1 | Unpack inside the kernel | the first fused kernel: codes to the MXU, scale and zero point on each block's partial sum; its gain over XLA and why it is still short of int8 | 450 |
  | journey 2..n | grouped by cause | e.g. the unpack cost on a vector unit that computes only in 32-bit types, weight layout and tiling, the zero point fold, pipelining; each with a profile number and the per-shape gain (running chart) | 900 |
  | rotation | The rotation's bill | online Hadamard cost per token as a separate op on the kernel path; fused only if over 5% (H11) | 300 |
  | result | The whole model on one v5e | tokens/s at batch 1 (and 8), HBM, largest batch at 8k context and its tokens/s: int8, int4 per channel (XLA, with its KL from P3-0), int4 g128 XLA, int4 kernel, int4 kernel + rotation (H10, H12); outputs match the XLA path | 450 |
  | ending | What int4 buys on a v5e | cumulative table, two or three bold lessons, measured vs inferred; hand-off to the next part only | 300 |

  After exp-review-1 (E9, 2026-12-07): journey 1 and 2..n merge into about 500 to 600 words. The
  two kept changes (magic-number unpack, scales per grid step with whole-K tiles) are told by
  mechanism; the zero-point fold and three-deep buffering get one line. Only the final kernel was
  timed in the whole model: step gains are named as per-shape microbenchmark sums that the model
  need not reproduce (P3-7), and the numbers the journey lands on are the whole-model endpoints
  (XLA g128 35.54 ms, kernel 12.31 ms, int8 20.66 ms). No per-step running chart, or one labelled as
  microbenchmark. The XLA int4 per channel row is marked unpadded at batch 1 (padded at most about
  16.5 ms, not timed); at batch 8 it matches the kernel, so the kernel's batch 8 gain is g128
  quality at per-channel speed. "Outputs match the XLA path" narrows to the full-sequence forward.
  The 8k numbers carry their method (one 16-token run) and H12's "within one sequence" is reported
  as failed for the kernel (19 predicted, 16 measured).

- **Title candidates:** (1) "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e";
  (2) "Where int4's Speed Goes on a TPU v5e, and a Pallas Kernel That Wins It Back"; (3) "Half the
  Bytes, Not Half the Time: A 4-bit Decode Kernel for Gemma 4 on TPU v5e". Settled at Gate B.
- **Cover idea:** the relation is "half the bytes help only if unpacking keeps up". Message line:
  "Half the bytes, once unpacking keeps up." Three pictures: (a) a conveyor of small vacuum-packed
  parcels piling up at one slow unpacking station while the belt beyond it runs half empty; (b) the
  same belt with the unpacking done on the belt itself, parcels flowing at full width; (c) two
  pipes into one funnel, a narrow full one (4-bit) and a wide half-empty one (8-bit), the narrow one
  choked at a valve.
- **Out of scope:** vLLM and any serving stack (owner, 2026-12-06); W4A4 / W4A8 / int8 activations;
  prefill speed beyond one line; KV cache quantization; speculative decoding; multi-chip; other
  models; quality (Part 2's numbers stand; the kernel is checked to reproduce the XLA path's
  outputs, so quality is unchanged); MXFP4 kernels (no E2M1 or E8M0 hardware on v5e; an NVFP4-like
  lookup parked, P8-14; P33's bytes give one sentence if needed); quantizing the bf16 lm_head (one sentence on
  its 26% share).
- **Weights used for speed:** decode speed depends on the format, the shapes and the rotation, not
  on the code values, so the speed runs use RTN int4 g128 asym codes of the real 12B with the
  rotation applied online exactly as Part 2's recipe does (`had_block`: block 256 for K = 3840,
  1024 otherwise); the end-to-end correctness check compares the kernel path against the XLA
  dequantize path on the same weights (logits and greedy tokens on the 64 chat windows' prompts).
- **Companion repo:** `gemma-qwix-v5e` (same repo), branch `part3` (worktree), private.

### Gate A (Part 3)

- **Approved:** 2026-12-06 (about 15:00 UTC), by the owner (relayed by the coordinator: "proceed as
  recommended"): cap 30 units; release (stop/delete) of runtime gqv5e-p2a3 approved for the end of
  Phase 2's runs only, ask again before any later Part 3 runtime; speed runs on RTN codes of the real
  12B with the online rotation, P3-0's per-channel GPTQ + Hadamard the only GPTQ build. Title open
  until Gate B (coordinator recommends candidate 1). Stop and ask if P3-0 puts per-channel GPTQ +
  Hadamard inside the recipe's interval, or if the kernel cannot beat int8 by the stop rule.
- **Compute cap (Part 3):** 30 Colab units (about 8.9 h of v5e-1 runtime at about 3.4 units per hour).
