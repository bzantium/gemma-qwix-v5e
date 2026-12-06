# Known issues

What still breaks, and the workaround if there is one. Link upstream issues and PRs.

## Part 3 (decode kernel)

- Pallas on TPU (jax 0.11.2, Mosaic) supports only single or double buffering for a BlockSpec
  (`pl.Buffered(3)` is refused), so three-deep weight buffering could not be tried.
- `w4mm` with block 128 needs `(tk / 2) % 128 == 0` for the magic layout (tk 1920 gave wrong
  results before the assert); the int4 g32 kernel at the down projection overflows VMEM at
  tn 3840 (use 1280, as `pick_tiles` does).
- Per-shape decode microbenchmarks (scan or unrolled) do not add up to the whole model's step for
  the kernel (results.md P3-5 / P3-7); use whole-model timings to compare formats. Cause not found.
- The kernel = XLA end-to-end check (P3-6) runs the full-sequence path (row chunks under
  `lax.map`); the batch-padded decode branch is checked against XLA only on CPU.
- `tests/test_decode_tiny.py` skips when Tunix is not installed; use the command in the README.
- Upstream notes: [docs/upstream.md](upstream.md).
