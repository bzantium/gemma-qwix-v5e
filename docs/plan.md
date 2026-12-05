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
| T0b | Bootstrap, P0/P1/P3, 12B loader (per-layer read + quantize), bf16 OOM as data, layer-streamed reference cache, time of one streamed pass | all parts | repo | T0 | 2.5 | pending TPU |
| P1-E1 | H2: matched grid on 12B, RTN + shared clip search: int8 (reference); int4 / NF4 / E2M1 at 4.25 bpw (tile 64); mxint4 vs mxfp4 (4.25); int4 tile 16 vs nvfp4 (4.5); hadamard + int4; KL with bootstrap CI over windows, KL vs bpw | Part 1 core | body | T1 | 4.0 (about 10 streamed passes) | pending TPU |
| P1-E2 | H3: per-layer-type (q, kv, o, gate, up, down) x 4 element formats at 4.25 bpw; rule picked on 16 windows, scored on 48, mean bpw <= uniform; paired bootstrap | Part 1 core | body | T1 | 4.0 | pending TPU |
| P1-E3 | Task suite: MMLU-Pro 2,500 (log-prob) on bf16 (streamed), int8, and the best 4-bit rows (streamed if not resident); MATH-500 and long context (8k/16k/32k x 100) on resident rows (int8, int4 if packed); HBM; tokens/s to the repo | Part 1 results | body (memory, tasks) / repo (speed) | T1 | 3.0 | pending TPU |
| P2-* | baselines (RTN/GPTQ/AWQ int4, QAT g32, all at 4.5 bpw), component sensitivity, targeted fix vs keep-k and Hadamard at equal bytes, Block-AP and/or LoRA recovery with KL-to-teacher, memory dry run | Part 2 | body | T2 | about 16 | later (Part 2 refresh) |
| P3-* | agent vs greedy vs ILP vs random, 3 seeds, equal proxy evals, counted agent tokens, held-out rescoring | Part 3 | body | T3 | about 12 | later (Part 3 refresh) |

If P7/P3 show int4 is not packed in v5e HBM: 4-bit saves no memory over int8 on v5e through qwix;
Part 1 says so and reports 4-bit quality as what a packed path would buy (P2-14).

## Compute

| scope | estimate h | cap with ~30% | units at assumed 5/h |
|---|---:|---:|---:|
| Part 1 (T0a, T0b, P1-E1..E3) | 13.8 | 18 | about 90 |
| Part 2 | 17 | 22 | about 110 |
| Part 3 | 12 | 16 | about 80 |
| series | 43 | 56 | about 280 |

The unit price is not shown by the API; 5 units/h for a v5e-1 is an assumption. Gate A asks for
the Part 1 cap now; Parts 2 and 3 get their own cap at a short Gate A refresh with Part 1's data.
