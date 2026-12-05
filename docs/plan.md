# Experiment plan

Revised after plan review round 1 (ledger P1-1 to P1-13).

Models: Gemma 4 12B-it (target), 12B-it-qat-q4_0-unquantized (Google's int4-trained weights, the
reader's realistic alternative), E4B-it (largest that fits in bf16). E2B only as a pipeline check.
Text only. Harness settings for every row: sliding-window KV cache on for local layers
(`use_sliding_window_kv_cache=True`; Tunix default is off), logits for the last position only in
generation, analytic KV bytes logged next to `memory_stats`.

Quality eval, fixed for every row:
- (a) NLL and token-level KL to the bf16 reference of the same model on 64 WikiText-2 test windows of
  512 tokens. 12B bf16 can't sit in HBM: its reference comes from a layer-streamed forward (all
  windows through one bf16 layer at a time, loaded from host RAM), cached as top-128 log-probs plus
  logsumexp per token (full logits would be 17 GB+). Validated on E4B (R4).
- (b) GSM8K test, all 1,319 questions, greedy, chat template, thinking off, exact match; rows
  compared pairwise with McNemar on the same questions. No 12B bf16 row (it can't generate on the
  chip): H3 for 12B is decided on (a) only.

Speed: decode tokens/s at batch 1 (body, 3 run tags) with a 1k prompt and 256 new tokens (Tunix
sampler); batch 8 and 1k prefill ms with 1 tag (repo).

| id | question (hypothesis) | serves | where | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---|---:|---:|---|
| E0 | Loading 12B on a 47 GB host and 15.75 GiB chip: bf16 OOM, then quantize while loading | "bf16 doesn't fit", "int8 in one rule" | body | T1 | 12B bf16 to TPU (expect OOM, kept as data); custom loader: per-layer safetensors read -> qwix `quantize_params` on the subtree -> device | peak host RAM, peak HBM, load time | 1 | 1.5 | open |
| E1 | H1, H2: memory per row (12B int8_w, int4_w, int4_w g128, QAT int4 g32; E4B bf16, int8_w) | "int8", "int4: what HBM holds", decision table | body | T1 | loader above; `memory_stats` after load; max context at batch 1 and max batch at 1k prompt (analytic, one run checks each) | HBM in use, free for KV, max context, max batch | 1 (deterministic) | 0.7 | open |
| E2 | H3, H4: quality of 12B int8_w / int4_w / keep-k (from E4) / QAT int4 g32 vs E4B bf16 / int8_w | decision table | body | T2 | eval (a) all rows; eval (b) on 12B int8_w, 12B keep-k, 12B QAT int4, E4B bf16, E4B int8_w | NLL, KL, GSM8K EM + Wilson CI, McNemar p | 1 (greedy) | 3.5 | open |
| E3 | H5: decode speed; int8 faster than bf16 at batch 1 | decision table, "int8" | body | T3 | E4B bf16 vs int8_w (same model); 12B rows vs the 819 GB/s roofline (bytes read per token) | tokens/s; batch 8 and prefill ms in the repo | 3 tags (batch 1), 1 tag (rest) | 1.0 | open |
| E4 | H3: which layers break at int4: per layer (48) and per kind (q/kv/o/gate/up/down) | core "where int4 breaks" | body | T2 | all linears int8; one group at a time rounded to 16 levels inside the int8 container (no recompile; checked once vs true int4); pick top-k groups to keep in int8 on 16 windows, score on the other 48; control: uniform int4 g128 at equal bytes | KL per group; KL, NLL of keep-k vs g128 at equal bytes | 1 | 3.0 | open |
| R3 | Pipeline checks: E2B int8 top-1 agreement with bf16; timing noise floor | how it was measured | repo | T1 | E2B, P1 re-run in the pipeline | top-1 agreement, run-to-run spread | 3 | 0.3 | open |
| R4 | Layer-streamed bf16 reference equals the normal forward | how it was measured | repo | T2 | E4B, both paths on 8 windows | top-1 agreement (expect 100%), max abs logit diff | 1 | 0.3 | open |

Total estimate: 10.3 h of v5e-1, plus 30% follow-ups = about 13.5 h. At an assumed 5 compute
units/h (the API shows no price), about 68 units.

Parked: w8a8 (int8 MXU path, P1-11), batch-8 serving study, 26B-A4B MoE, an agent loop for mixed
precision (notes.md).
