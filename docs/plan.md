# Experiment plan (series)

Revised after owner feedback (see brief). Plan round 1 gaps that still apply are kept in the
ledger (sliding-window KV cache, top-k reference cache, layer-streamed reference check, McNemar).
Task suite revised (brief, Eval suite): KL primary, MMLU-Pro, MATH-500, RULER-style long context;
GSM8K dropped. Shared machinery (T0) is built once.

## Local first (no TPU; WSL CPU, one light process, MemAvailable checked, RSS < 2 GB)

| id | what | serves | where | status |
|---|---|---|---|---|
| L1 | qwix fixes with minimal repros on a fork branch: GPTQ on bf16 weights, AWQ into NNX, GPTQ on synthetic qtypes | Part 2 baselines, struggle | repo + upstream log | open |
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
| P2-* | baselines (RTN/GPTQ/AWQ int4, QAT g32, all at 4.5 bpw), component sensitivity, targeted fix vs keep-k and Hadamard at equal bytes, Block-AP and/or LoRA recovery with KL-to-teacher, memory dry run | Part 2 | body | T2 | about 16 | later (Part 2 refresh) |
| P3-* | agent vs greedy vs ILP vs random, 3 seeds, equal proxy evals, counted agent tokens, held-out rescoring | Part 3 | body | T3 | about 12 | later (Part 3 refresh) |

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
| Part 2 | 17 | 22 | about 110 |
| Part 3 | 12 | 16 | about 80 |
| series | 43 | 56 | about 280 |

The unit price is not shown by the API; 5 units/h for a v5e-1 is an assumption. Gate A asks for
the Part 1 cap now; Parts 2 and 3 get their own cap at a short Gate A refresh with Part 1's data.
