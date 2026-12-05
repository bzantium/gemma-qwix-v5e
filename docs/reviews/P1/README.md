# Plan review, round 1 (2026-12-05)

Run as three lens subagents (method, promise, scope; the Workflow tool was not available). Skeptic
step: the session checked the two code claims itself (Tunix `use_sliding_window_kv_cache=False`
default at config.py:199 and full-length local caches at attention.py:1033; the safetensors loader
builds the whole model on the mesh, params_safetensors.py:995). The other findings are judgment
calls on the plan and were weighed in the ledger, not refuted. Full lens outputs below.

## method
1. high: H3 can't be decided (no 12B bf16 GSM8K row; 250 questions give about +-5 points CI vs a
   1-point threshold). Decide 12B on NLL/KL; GSM8K full 1,319 with paired McNemar on rows that fit.
2. high: Tunix defaults (full-length local KV cache, full-sequence logits) can OOM H1/E3 for
   harness reasons, not qwix. Sliding-window cache on, last-position logits, analytic KV bytes.
   H5 "same model" needs a model that fits in bf16: test on E4B.
3. medium: QAT q4_0 checkpoint was trained for blocks of 32; run it with tile_size=32.
4. medium: caching full reference logits is 17 GB+; cache top-k log-probs + logsumexp or stream;
   E0 needs a custom quantize-while-loading loader, budget it.
5. medium: E4 with 54 configs recompiles each; 3-4.5 h. Simulate int4 in the int8 container;
   add keep-k vs uniform g128 at equal bytes.

## promise
1. high: Google's 12B QAT checkpoint is what a reader would download; give it a full row.
2. medium: no quantized E4B row (E4B int8 10.3 GiB).
3. medium: budget counts weights only; report max context at batch 1 and max batch at 1k prompt.
4. medium: GSM8K sample too small; McNemar, full test set or say unresolved.
5. medium: validate the layer-streamed reference on E4B; pick layers on 16 windows, score on 48.

## scope
1. high: drop E2B from E2/E3 (keep as pipeline check R3).
2. medium: g128 only memory + KL unless close to keep-k.
3. medium: R1 QAT down to KL/NLL or park. (Conflicts with promise 1; decided in the ledger.)
4. medium: R2 w8a8 off-promise; park or 1 tag at the end.
5. low: batch 8 and prefill as 1-tag repo rows; batch-1 decode with 3 tags in the body.
