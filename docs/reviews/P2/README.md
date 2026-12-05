# Plan review, round 2 (2026-12-05), series plan

Three lens subagents (method, promise, scope), read-only. Skeptic step: the session checked the
code claims itself (`gptq_core.py:123` "TODO support synthetic qtype" with `zeros_like(W,
dtype=how.qtype)`; qwix numerics ship `mxfp4`, `mxint4`, `nvfp4`, `nf4`; P7's HLO checks grep the
whole module). Decisions in the ledger (P2-*).

method: unequal bits in H2 (int4 g128 4.125, MXFP4 4.25, NVFP4 4.5, NF4 ~4.0), use a matched grid
with qwix qtypes + hadamard row; P7 cannot tell native from widened (whole-module grep) and M=8
timing is dispatch-bound; non-native 12B rows need a streamed pass each, GSM8K only on resident
rows, estimates too low; GPTQ fails on synthetic qtypes (nf4/mx*); H3 needs held-out windows,
paired bootstrap, bit cap.
promise: same equal-bits gap + same MSE clip search for every format + bootstrap CI; Part 3 needs
an ILP/knapsack baseline, seeds, counted agent tokens, held-out rescoring; Part 2 needs keep-k and
Hadamard controls at equal bytes, a prediction before running, rows at QAT's g32/4.5 bpw; recovery
training should distil (KL to teacher) and needs a memory dry run; no int8 row and no branch for
unpacked int4.
scope: move GPTQ/AWQ/QAT baselines and the qwix fixes to Part 2; four formats (drop codebook, E2M1
covered by MX/NV); one training method in Part 2 (decide at its refresh); park the agent harness;
tokens/s to the repo.
