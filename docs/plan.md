# Experiment plan

Models: Gemma 4 12B-it (target), E4B-it and E2B-it (bf16 references that fit). Text only. Quality
eval, fixed for every row: (a) NLL and token-level KL to the bf16 reference on 64 WikiText-2 test
windows of 512 tokens (for 12B, the bf16 reference runs layer by layer on host-offloaded weights
or on CPU logits cached once; decided after P3), (b) one task score with generation: GSM8K test,
first 250 questions, greedy, chat template, thinking off, exact match. Speed: decode tokens/s at
batch 1 and 8 with a 1k prompt and 256 new tokens (Tunix sampler), prefill ms for 1k tokens.

| id | question (hypothesis) | serves | where | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---|---:|---:|---|
| E0 | Loading 12B on a 47 GB host and 15.75 GiB chip: bf16 OOM, then quantize while loading | "bf16 doesn't fit" + "int8 in one rule" | body | T1 | 12B bf16 to TPU (expect OOM), then per-layer load+quantize (qwix `quantize_params` on subtrees) | peak host RAM, peak HBM, load time | 1 | 1.0 | open |
| E1 | H1, H2: memory of 12B under bf16 / int8_w / int4_w / int4_w g128 | "int8" and "int4: what HBM holds" | body | T1 | same loader; `memory_stats` after load and after a 4k-token batch-1 prefill | HBM in use, peak, free for KV | 1 (deterministic) | 0.5 | open |
| E2 | H3, H4: quality of 12B int8_w / int4_w / int4_w g128 vs E4B bf16 vs E2B bf16 | "12B vs E4B" decision table | body | T2 | eval (a) + (b) above | NLL, KL, GSM8K EM (+ Wilson CI) | 1 (greedy) | 3.0 | open |
| E3 | H5: decode and prefill speed for the same rows | decision table, "int8" | body | T3 | Tunix sampler, batch 1 and 8 | tokens/s, prefill ms | 3 run tags | 1.5 | open |
| E4 | H3: which layers break at int4: per layer (48) and per kind (q/kv/o/gate/up/down) | core "where int4 breaks" | body | T2 | quantize all to int8, one group to int4 at a time; KL on 16 windows; then keep top-k in int8, rest int4 | KL per group; KL and GSM8K of the keep-k model | 1 | 1.5 | open |
| R1 | Skeptic's baseline: Google's own QAT checkpoint (12B `-qat-q4_0-unquantized`) under the same qwix int4 | one sentence in "where int4 breaks" | repo | T2 | same int4 rule on the QAT weights | NLL, KL to bf16, GSM8K | 1 | 0.7 | open |
| R2 | w8a8 (int8 MXU path) speed and quality for 12B | one sentence in "int8" | repo | T3 | `act_qtype=int8` | tokens/s, prefill ms, NLL | 3 | 0.5 | open |
| R3 | Pipeline checks: qwix int8 on E2B matches bf16 top-1 above 95% on the windows; timing noise floor | how it was measured | repo | T1 | E2B, P1 numbers re-run in the pipeline | top-1 agreement, run-to-run spread | 3 | 0.3 | open |

Total estimate: 9.0 h of v5e-1, plus 30% follow-ups = about 12 h. Assumed 5 compute units/h
(price not shown by the API): about 60 units.
