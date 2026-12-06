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
| 3 | fused 4-bit decode kernel (Pallas, v5e), then the same formats in vLLM TPU | can a kernel that unpacks 4-bit codes and applies the per-block scales inside VMEM recover the 30 to 60% of int4's decode gain that the per-block scale cost ate at XLA level (Part 1 T0a, P1-E5), and can NVFP4-like storage (E2M1 codes through a 16-entry lookup, E4M3 block-16 scales) reach int4 decode speed, so NVFP4 quality comes at int4 speed? Target formats: int4 g128, NVFP4-like, and the Part 2 fix paths (mixed int8/int4, online rotation) | the kernel and its decode tokens/s against the XLA paths; a closing vLLM TPU section | none |
| 4 | agent search | under a KL budget, does an LLM agent proposing per-layer format/bits/method minimize measured v5e decode latency (Part 3's per-shape latency table) better than greedy sensitivity, ILP and random search at equal eval count? | the search setup and the equal-budget comparison | none |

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
- **Published:** not yet (PR open); **Announced:** not yet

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
- **Part 1** hand-off: even the v5e-shaped recipe (int4, block 32, E4M3 scale) lands at MXFP4's KL
  (0.165), so format alone does not close the gap; the next post looks inside the model.
- **Part 2** ends on the hand-off question: fixed models and fine scales still lose 30 to 60% of
  the decode gain at XLA level; can a kernel remove that cost? P2-6 (fix cost on v5e, resident
  run) moves to the start of Part 3 as its baseline. P2-2b is closed (not run; the end-to-end type
  rows answer it). The stacked-GPTQ rows moved into the body after the Round 23 rule and story A
  (review P5).
  The training section stays short.
- **Part 3** targets int4 g128, NVFP4-like, and the Part 2 fix paths (mixed int8/int4, online
  rotation). W8A8/W4A8 prefill and speculative decoding are parked (notes.md). Owner decision: a
  closing "in a real server" section with vLLM's TPU backend only (no SGLang, no Ollama): (1) which
  4-bit weight formats vLLM TPU supports on v5e today and which kernels run them; (2) Gemma 4 12B
  served at 4 bits on one v5e-1, decode tokens/s, TTFT and HBM; (3) whether the fused kernel's
  microbenchmark gain survives inside vLLM, or what blocks plugging it in. A zero-unit support
  survey from docs and source starts now (results/probe/p30_vllm_tpu_survey.md, versions pinned);
  no TPU time for Part 3 before its Gate A.
- **Part 4** objective: minimize measured v5e decode latency (from Part 3's per-shape latency
  table) under a KL budget, not bytes. Before planning it, write down why an agent could beat ILP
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
