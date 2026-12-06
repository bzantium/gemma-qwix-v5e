# Experiment plan (series)

Revised after owner feedback (see brief). Plan round 1 gaps that still apply are kept in the
ledger (sliding-window KV cache, top-k reference cache, layer-streamed reference check, McNemar).
Task suite revised (brief, Eval suite): KL primary, MMLU-Pro, MATH-500, RULER-style long context;
GSM8K dropped. Shared machinery (T0) is built once.

## Local first (no TPU; WSL CPU, one light process, MemAvailable checked, RSS < 2 GB)

| id | what | serves | where | status |
|---|---|---|---|---|
| L1 | GPTQ and AWQ per layer on the q/grid.py formats (q/gptq_awq.py, tests/test_gptq_awq.py: identity Hessian = RTN, beats RTN on output error, matches qwix gptq_core on int4 fp32); qwix GPTQ bf16 fix on a fork branch with a minimal repro | Part 2 baselines, struggle | repo + upstream log | done (fork PR pending) |
| L2 | qwix GPTQ/AWQ vs a PyTorch reference on Gemma 3 270M (needs a Colab CPU high-mem or the TPU host: 270M on JAX CPU peaks at 3.4 to 5 GB RSS, too much for this PC) | Part 2 how it was measured | repo | open |
| L3 | Matched format grid on qwix qtypes (int4, nf4, E2M1 via tile 64; mxint4, mxfp4; nvfp4) plus an MSE clip search shared by all; unit tests on small tensors | Part 1 | repo | open |
| L4 | Layer-streamed pipeline (bf16 reference with top-128 cache, per-layer quantize and propagate) on a tiny random Gemma layout; equals the normal forward | T0 | repo | open |
| L6 | P7 fixes: per-dot operand dtypes parsed from the fusion, fori_loop over distinct weights for decode shapes, separate keys | T0a | repo | open |

## TPU v5e-1 (when a runtime exists)

| id | question | serves | where | thread | est. h | status |
|---|---|---|---|---|---:|---|
| T0a | P7 dtype matrix: native vs widened per format; int4/fp8 HBM bytes | Part 1 opening table, H1 | body | T0 | 0.3 | pending TPU |
| P1-E5 | Scale cost on v5e (plan check 3, finding 9): M=8 decode matmul with dequant inside the jit at block 32 and 128, power-of-two (shift) scale vs bf16 scale, same harness as T0a; labelled XLA-level, not a kernel | Part 1 closing | body | T1 | 0.2 | open |
| P1-E6 | Metric guard (finding 4): thought-block template accepted on bf16 checks only (NLL range, top-128 mass, HF parity on 2 chat windows), frozen before the sweep; rank stability (Spearman) of chat KL vs WikiText KL vs MMLU letter-KL over about 8 spread configs | Part 1 how measured | body (one line) / repo | T1 | 0.2 | open |
| T0b | Bootstrap, P0/P1/P3, 12B loader (per-layer read + quantize), bf16 OOM as data, layer-streamed reference cache, time of one streamed pass | all parts | repo | T0 | 2.5 | pending TPU |
| P1-E1 | merged into P1-E4 (plan check 3): its matched grid is a subset of the sweep; int8 and Hadamard rows stay as anchors | Part 1 | body | T1 | 0.5 (anchors) | merged |
| P1-E4 | H4 (framing change): design-variable sweep, block {16, 32, 64, 128} x scale {E8M0, FP8 E4M3, bf16} x element {int4, E2M1, NF4 reference} = 36 configs on the streamed KL harness, effective bits = 4 + scale bits / block; frontier picked on windows 0-15, KL reported on 16-63 with bootstrap CI; named formats (MXFP4, NVFP4, int4 g128, ...) placed on the frontier figure | Part 1 payoff | body | T1 | 2.0 | open |
| P1-E2 | per-layer-type sensitivity rows (int4 g64 on one linear type at a time, already run on the old text, rerun on the frozen text: 6 configs); the per-type rule moves to Part 2 | Part 1 support | repo (one sentence in body) | T1 | 0.3 | open |
| P1-E3 | Task anchor: MMLU-Pro 2,500 (log-prob, letter-KL as the continuous measure) on bf16, int8, the named formats and the best and worst frontier points only; MATH-500 and long context move to Part 2 | Part 1 results | body (short) / repo | T1 | 1.0 | open |
| P2-0 | memory dry run on a 2-layer 12B slice: Block-AP (cached block outputs, learned clip/scale) and LoRA r16 on the int4 slice, peak HBM and step time; time one GPTQ layer (down_proj Hessian about 0.9 GB fp32) and re-derive P2-1 before the session | picks the training method; keeps the estimate honest | repo | T2 | 0.5 | done 2026-12-06 (journal Round 16): Block-AP 11.5 GB / 0.17 s per step, LoRA 2.0 GB / 0.05 s; GPTQ inverse Hessian on host for K > 4096; method Block-AP |
| P2-1 | baseline columns, int4 g128 asym track: RTN (Part 1 row), GPTQ (qwix after L1), AWQ (after L1; dropped and said so if L1 is not done), Google QAT re-quantized to int4 g128; repo only: QAT at g32 (4.5 bits, off-bytes), AWQ scaling + MXFP4 rounding. MXFP4 track: RTN (Part 1 row) | Fix table columns | body / repo | T2 | 1.5 | open |
| P2-2 | H5 + H6 in one streamed pass per format: local output error per (layer, type) with only that tensor quantized, per parameter; cause statistics in the same pass (weight block max/rms, input-channel magnitudes on C4 128 x 2048, E8M0 rounding ratio); then KL with the top tensors restored at 2% and 5% byte share, against random tensors at matched bytes (3 seeds) and whole-type rows; H6 interventions (top-channel columns, top-max blocks, exact scale) local on cached inputs | Where the points go; Why there | body | T2 | 1.3 | open |
| P2-2b | rank check: Spearman of local error vs single-layer KL, 48 layers per format | how it was measured | repo only | T2 | 0.6 | closed, not run (review P5: the end-to-end type rows show local error misranks q and o) |
| P2-3 | merged into P2-2 (plan review P4, scope) | - | - | - | 0 | merged |
| P2-4 | H7 at equal bytes, both formats: targeted fix (differs from AWQ as journaled before the run), AWQ, Hadamard (flagged vs all), keep-k curve k in {1, 3, 10} at true bits; same knob budget per arm picked on windows 0-15; int4 track also targeted + GPTQ and Hadamard + GPTQ (Hessians rotated); predicted winner journaled first; KL 16-63 on all, MMLU-Pro on the winners and RTN | Fix section | body | T2 | 1.6 | open |
| P2-5 | H8, int4 g128 only: one method from P2-0 on the best PTQ row (picked on 0-15), KL to the cached bf16 teacher (teacher cache included), C4 text disjoint from eval; stop rule journaled first (halt when KL on 0-15 is flat for N steps); MXFP4 training only if margin remains, else named as not run | Training section | repo (owner cut, off the main line) | T2 | 3.0 | done 2026-12-06 (journal Rounds 30-35): Block-AP raised KL at both rates (0.046 to 0.154 and 0.072); results.md P2-5; owner cut it from the post, off the main line |
| P2-6 | (a) each fix's decode-time cost on v5e on the Part 1 matmul harness: keep-k mixed path (int8 tensors next to int4), Hadamard online rotation of the activation, channel scaling (folded, expected free), XLA-level; repo rows plus one body line. (b) the final Part 2 model HBM-resident once: HBM used, decode tokens/s at batch 1, one profiler trace (owner-approved, about 5 units) | What the fix costs on the chip | body (one line each) / repo | T2 | 1.3 | moved to Part 3 (P3-0 baseline; arc review 2026-12-06) |
| P2-7 | GPTQ/AWQ check vs a PyTorch reference on Gemma 3 270M (L2), on a Colab CPU runtime or the TPU host CPU while the TPU is busy | how it was measured | repo | T2 | 0 TPU | open |
| P2-8 | MMLU-Pro power: discordant share d from Part 1 pairs; resolves about 2 to 2.5 points at 2,500 items; text states which gaps are resolved | how it was measured | repo | T2 | 0 | open |
| P3-0 | baseline from Part 2: each fix's decode cost on v5e at XLA level (keep-k mixed path, online Hadamard, channel scaling) and the final Part 2 model resident once (HBM, decode tokens/s, profiler trace) | Part 3 opening | body | T3 | at its Gate A | moved from P2-6 |
| P3-* | fused 4-bit dequant-matmul Pallas kernel for decode on int4 g128, NVFP4-like (E2M1 via 16-entry lookup + E4M3 block-16 scales) and the Part 2 fix paths (mixed int8/int4, online rotation), against the XLA paths; per-shape latency table | Part 3 | body | T3 | at its Gate A | approved in principle; Gate A after Part 2 |
| P3-v | vLLM TPU section: support survey (zero units, now), Gemma 4 12B at 4 bits on one v5e-1 (decode tokens/s, TTFT, HBM), the fused kernel inside vLLM or what blocks it | Part 3 closing | body | T3 | survey 0; rest at Gate A | survey running |
| P4-* | agent vs greedy vs ILP vs random under a KL budget, objective = measured v5e decode latency from P3's per-shape table; 3 seeds, equal proxy evals, counted agent tokens, held-out rescoring; first write down why non-additive cross-layer KL favors an agent over ILP | Part 4 | body | T4 | about 12 | later (Part 4 refresh) |

If P7/P3 show int4 is not packed in v5e HBM: 4-bit saves no memory over int8 on v5e through qwix;
Part 1 says so and reports 4-bit quality as what a packed path would buy (P2-14).

Framing change (owner, 2026-12-05): Part 1 now pays off in a "one 4-bit format for an accelerator"
section, so P1-E4 (+2.0 h) is added and paid for by trimming P1-E2 (4.0 -> 2.0 h, per-type rule
becomes a supporting check) and P1-E3 (3.0 -> 1.5 h, MATH-500 and long context move to Part 2).
Net Part 1 estimate 13.8 -> 12.3 h; the 18 h cap is unchanged. Plan check 3 (scope + method on the
change) then merged P1-E1 into P1-E4, cut the per-type rule to Part 2, and added P1-E5 and P1-E6:
Part 1 estimate about 7 h of TPU, well under the 18 h cap.

## Compute

| scope | estimate h | cap with ~30% | units at assumed 5/h |
|---|---:|---:|---:|
| Part 1 (T0a, T0b, P1-E1..E6) | about 7 | 18 | about 90 (cap) |
| Part 2 (after plan review P4 and the owner's two additions: P2-0..P2-6 about 9.8 h + loads 1.5 h + bootstrap and restarts 1.0 h; P2-2b 0.6 h if margin) | about 12.3 | 14 | 70 (cap, owner) |
| Part 3 (fused kernel) | set at its Gate A | set at its Gate A | set at its Gate A |
| Part 4 (agent search) | 12 | 16 | about 80 |
| series (without Part 3) | 43 | 56 | about 280 |

Part 2 accounting starts from a Colab balance of 84.17 units (owner, 2026-12-06); the Part 2 cap
stays 70. Part 3's cap is set at its Gate A from what remains.

The unit price is not shown by the API; 5 units/h for a v5e-1 is an assumption. Gate A asks for
the Part 1 cap now; Parts 2 and 3 get their own cap at a short Gate A refresh with Part 1's data.

## Part 2 (refresh 2026-12-06)

Scope 1 and compute A approved by the owner. P2-0..P2-8 replace the old P2-* row. MATH-500 and
long context are dropped; one training method. Each server process loads the checkpoint in 10 to
13 minutes; about seven loads are budgeted (1.5 h). KL costs about 18 to 35 s per config and
MMLU-Pro about 90 s more (Part 1 journal), so evaluation is cheap; GPTQ Hessians, AWQ search and
training dominate. Estimate about 12.3 h, cap 14 h (70 units at the assumed 5 units/h), margin
about 14%. Order: P2-0 and L1 (local) first, then one runtime session for P2-1..P2-4, a second
for P2-5 and P2-6.

Plan review P4 (method, promise, scope; docs/reviews/P4/): H5 restated in bytes with a
random-tensor control; H6 made interventional; H7 decided on KL with AWQ as a contender, an equal
knob budget, a keep-k curve at true bits and stacked GPTQ rows; H8 on int4 g128 only against QAT
re-quantized to g128; P2-3 merged into P2-2; training on one format; cost section to the repo.
New estimate about 11.3 h (57 units) against the 14 h (70 units) cap, margin about 20%; P2-2b,
MXFP4 training and the resident run use the margin only if it remains.

Owner additions (2026-12-06): P2-6 (a) the decode-time cost of the fixes
on v5e as repo rows plus one body line, (b) the final model resident on the chip once (HBM,
tokens/s, a profiler trace). Estimate about 12.3 h (62 units) of the 70-unit cap, margin about 12%;
P2-2b and MXFP4 training are the first things cut if the margin shrinks.

Arc review (2026-12-06, owner-approved): P2-6 moves to Part 3 as P3-0, so the Part 2 estimate drops
by about 1.3 h (about 6.5 units) to about 11 h (55 units) of the 70-unit cap. P2-2b is closed (review
P5); the stacked GPTQ rows moved into the body with story A (review P5). Part 2's body ends on the kernel hand-off question.

## Part 3 (Gate A, 2026-12-06; revised after plan review P8)

Replaces the P3-0 / P3-* / P3-v rows above (P3-v dropped: no vLLM, owner 2026-12-06). Thread T3.
Unit rate: about 3.4 units per hour of runtime life, used or idle (brief.md, Part 3 probe
results); the runtime burns while drafting too unless the owner lets it go after Phase 2.
Review P8 changes: P8-1 (padded XLA baseline + qwix row), P8-3 (parameterized kernel), P8-4
(ring KV cache, measured H12), P8-6 (int4 per channel end to end and its quality, P3-0), P8-7
(8k throughput row), P8-8 (gmm_v2, optional), P8-10..P8-14 (trimmed grid, stop rule, merged
rotation runs, dropped and parked rows).

| id | question (hypothesis) | serves | where | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---|---:|---:|---|
| P3-0 | do Part 2's g128 blocks earn their speed cost? (P8-6) | one sentence and one row in the result section: what per channel would cost in quality | body | T3 | Part 2 streamed KL harness (windows 16-63, same reference): int4 per channel (asym, scale and zero per output column) RTN, and GPTQ + Hadamard (QuaRot's layout); needs a per-channel block option in `q/grid.py` | KL [95%] vs the recipe's 0.046 | 1 | 0.9 | done (results.md P3-0: 0.064 vs 0.046, outside the interval; promise holds); **if per-channel GPTQ + Hadamard is inside the recipe's interval, the promise changes: stop and ask** |
| P3-1 | H9: Part 2's int4 g128 asym through XLA decodes slower than int8 per channel | hook; result table | body | T3 | resident decode of the 12B text model (Tunix Gemma 4, KV cache with `use_sliding_window_kv_cache=True`, stated), weights quantized once on the host and saved packed; batch 1 and 8, 256-token prompt, 128 decoded tokens; rows: int8 per channel, int4 per channel (XLA), int4 g128 asym XLA as the best of {M = 1, padded to 8} x {dequantize, per-block dot}, and qwix's own int4 tiled path as the library row | decode ms per token (median of 3 runs after warm-up), HBM in use (`memory_stats`); HLO check that the dequantize stays in the loop and HBM matches the packed size (P8-9) | 3 | 1.5 | done (results.md P3-1) |
| P3-2 | H10: kernel steps, per shape | journey sections; running chart | body | T3 | `q/w4kernel.py`, block size and sym/asym as parameters (P8-3); v0 = P32's first cut, then one change per named cause: (a) unpack ops per weight, (b) carrier layout and tiles (N = 3840 shapes included), (c) zero point stored as 4 bits with s * z formed in the kernel (true Part 2 bytes, P8-4), (d) pipelining depth / buffers; per-step activations (P32 v2 harness), bf16 / int8 / XLA int4 rows in the same process | ms per weight (scan; `noop` floor reported), GB/s of int4 bytes; profile of the first and last step | 3 | 2.5 | done (results.md P3-2; stop rule (2)); **stop rule (P8-11):** stop at the first of (1) the per-shape sum projects 1.4x int8 per channel at batch 1, (2) two steps in a row each under the run-to-run spread, (3) 3 h of P3-2 wall time; causes beyond (a)-(d) go to notes.md |
| P3-4 | H10, H11, H12: the whole model on the kernel | rotation section; result section | body | T3 | P3-1's harness with the kernel in every linear layer: no rotation, and rotation as a separate op on the four rotated inputs per layer (paired runs, P8-12); fused prologue only if the separate op costs over 5% of the step; largest batch at 8k context per format and tokens/s at int8's and int4's max batch (P8-7); free HBM after load and KV bytes per sequence logged; outputs vs the XLA path | tokens/s batch 1 and 8, HBM, max batch at 8k vs free HBM / KV per sequence, tokens/s at 8k | 3 | 1.2 | done (results.md P3-1 rotation and 8k rows, P3-4) |
| P3-5 | Part 4 gate: per-shape latency table and additivity | Part 4 (repo table), one line in "how it was measured" | repo | T3 | trimmed (P8-10): XLA rows for bf16, int8 per channel, int4 per channel, int4 g128 asym (best-of); kernel rows for int4 g128 asym, int4 g32 sym and int4 per channel from the one parameterized kernel; rotation timed once per K (3840, 4096, 8192, 15360) and added; batch 1 and 8; sum over layers vs the measured P3-4 step; optional (P8-8): tokamax `gmm_v2` int4 g32 at gate/up and down if the call works within 0.2 h | ms per shape with spread; predicted vs measured step | 3 | 0.5 | done (results.md P3-5 / P3-7; additivity fails, Part 4 gate result in brief; cause parked in notes.md; kernel g32 at down missing, VMEM) |
| P3-6 | correctness: kernel = XLA path | how it was measured | repo | T3 | unit tests (CPU interpret; TPU vs float reference at all shapes); end to end on the 64 chat prompts: logits KL kernel vs XLA dequantize path, greedy-token agreement. Pass (fixed now, P8-5): KL under 5% of the recipe's KL (0.046) and token agreement at least the XLA path's run-to-run agreement; else keep zs in f32 | max rel. error, KL, token agreement | 1 | 0.3 | done (results.md P3-6, passed) |
| P3-7 | timing method: per-op floor and noise | how it was measured | repo | T3 | `noop` control, per-step activations (P32 v2), run-to-run spread over 3 processes | ms | 3 | 0.2 | done (results.md P3-5 / P3-7, `p3_7_summary.py`; noop floor and 3-process spread reported) |

Dropped or parked: P3-3 merged into P3-4 (P8-12); P3-1's XLA + rotation row dropped (P8-13); P3-8
NVFP4-like parked (P8-14, notes.md).

Order: P3-7 and P3-2 (a)-(b) first (microbenchmarks, minutes each), P3-0 on the streamed harness
while the resident harness is written (they share the host: run one 12B process at a time), then
P3-1, the rest of P3-2, P3-4 on the final kernel, P3-5 and P3-6 last.

### Part 3 compute

| item | h |
|---|---:|
| P3-0 per-channel quality (one server load, RTN KL, GPTQ + Hadamard build and KL) | 0.9 |
| P3-1 harness and baselines (two 12B quantize-and-save passes, about 15 min each; reloads after) | 1.5 |
| P3-2 kernel steps (stop rule caps it at 3 h) | 2.5 |
| P3-4 | 1.2 |
| P3-5, P3-6, P3-7 | 1.0 |
| subtotal | 7.1 |
| follow-ups (about 25%) | 1.8 |
| total | about 8.9 h of runtime wall time |

The runtime burns about 3.4 units per hour whether busy or not, so the cap is in runtime hours:
8.9 h is about 30 units. Proposed cap: **30 units**, against about 40 at 13:55 UTC minus the
planning idle until Gate A is answered (about 3.4 units per hour; about 37 left if the answer
comes by about 14:45 UTC). Drafting (Phases 3-4) needs no TPU; if the runtime must stay up through
drafting, that is about 3.4 units per hour on top and not in the cap (question at Gate A). The
first cuts if the margin shrinks: P8-8 gmm_v2, P3-0's RTN row, batch 8 rows of P3-5.
