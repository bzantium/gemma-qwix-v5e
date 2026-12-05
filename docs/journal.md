# Journal

## Round 0: intake and probes, 2026-12-05

- **Ran:** P2 (abstract footprint, local CPU). TPU probes P0/P1 waiting for a v5e-1.
- **Compute:** 0 h TPU.
- **Decisions:** target 12B (22 GiB bf16 text-only, 12 GiB int8) over 26B-A4B (experts need their
  own rules; tile 128 fails on 2112) and 31B (16.3 GiB even packed int4). Tunix main as the model
  (NNX, qwix-interceptable einsum/Linear). qwix 0.1.10 from PyPI.
- **Next:** get a v5e-1, run P0 install and P1 (E2B quant), P3 (int4 HBM check).

## Round 1: plan review, 2026-12-05

- **Ran:** P2 (local CPU, full), P1b (local CPU sanity). 16 `create_runtime` attempts for a v5e-1
  (ids jaxq-v5e-a1..a9, b1..b7), all FAILED_PRECONDITION; no runtime exists, none deleted.
- **Compute:** 0 h TPU.
- **Review:** plan round 1, three lenses, 13 gaps kept (4 high / 8 medium / 1 low), 0 refuted;
  see ledger P1-*.
- **Decisions:** Google's 12B QAT checkpoint becomes a body row (beats the scope lens's "park it":
  it is what a reader would download). E2B leaves the body. H3 for 12B on NLL/KL only; GSM8K full
  set with McNemar. Sliding-window KV cache and last-position logits in the harness. E4 uses fake
  int4 in the int8 container plus an equal-bytes g128 control. w8a8 parked.
- **Next:** Gate A. After approval (and compute units): bootstrap the runtime, run P0, P1, P3,
  then E0.
