# Journal

## Round 0: intake and probes, 2026-12-05

- **Ran:** P2 (abstract footprint, local CPU). TPU probes P0/P1 waiting for a v5e-1.
- **Compute:** 0 h TPU.
- **Decisions:** target 12B (22 GiB bf16 text-only, 12 GiB int8) over 26B-A4B (experts need their
  own rules; tile 128 fails on 2112) and 31B (16.3 GiB even packed int4). Tunix main as the model
  (NNX, qwix-interceptable einsum/Linear). qwix 0.1.10 from PyPI.
- **Next:** get a v5e-1, run P0 install and P1 (E2B quant), P3 (int4 HBM check).
