# Upstream issues found (to file later with the owner; fork PR + review first)

| project | what | evidence | status |
|---|---|---|---|
| google/qwix 0.1.10 | `contrib.gptq.quantize_params` fails on bf16 float weights: `Losses1[:, i] = ...` writes fp32 into a bf16 ref (`gptq_core.py:164`) | `results/probe/p6_cpu_gptq_awq.log`, `p6c_tiny_gptq_awq.log` | not filed |
| google/qwix 0.1.10 | `contrib.awq` params cannot be loaded into an NNX model built with `AwqInferenceProvider` (`Cannot set key 'awq_scale' on immutable node of type WithAux`); qwix AWQ tests are Linen only | `results/probe/p6_cpu_gptq_awq.log` | not filed; may be our usage, check first |
| google/qwix 0.1.10 | GPTQ does not support synthetic qtypes (nf4, mx*): `TODO(dangyi): support synthetic qtype`, `zeros_like(W, dtype=how.qtype)` (`gptq_core.py:123`) | source | known TODO |
| google/qwix | int4 QArray reports 1 byte per element (`nbytes`); HBM packing on TPU unverified | issue #328, `results/probe/p1b_cpu_sanity.json` | open upstream; P3/P7 will measure |
