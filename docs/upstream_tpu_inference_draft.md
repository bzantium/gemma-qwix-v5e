# Draft issue for vllm-project/tpu-inference (NOT POSTED)

Status: POSTED 2026-12-07 as https://github.com/vllm-project/tpu-inference/issues/4090 (links point to the public gist, not the private repo).
Fallback claim checked against tpu-inference main f2527ef73dea6f26e170d7e86372e1a2947c3131
(2026-12-06). gmm_v2 rows: Part 3 P3-8 (gemma-qwix-v5e branch part3 e9706a5, `docs/results.md` P3-8, raw `results/raw/v5e-p3-8-2026-12-06/`), PR #4056 head 35cfa6f, tokamax 0.0.18.dev20261116.

---

**Title:** [Feature]: Fused Pallas W4A16 kernel for group sizes >= the MXU width on v5e (int4 g128 decode)

### Where W4A16 g128 goes on v5e today

On v5e (`mxu_column_size` 128) `WNA16LinearMethod` uses gmm_v2 only for groups narrower than the MXU, so the common group 128, and channelwise, take the XLA reference path, which dequantizes the whole int4 weight to the activation dtype and then runs a float `dot_general` (main @ f2527ef):

- `tpu_inference/layers/jax/quantization/wna16.py:73-82`: `_uses_kernel` returns `group_size < _mxu_column_size()`; `:107` sets `use_kernel`; `:200-203` gives the 3D scale only on the kernel path.
- `tpu_inference/layers/common/linear.py:349-350`: a 3D/4D scale selects gmm_v2, a 2D scale `xla_quantized_matmul`; `:78-87` there materializes `w_q * scale` in `x.dtype` before the dot.

#4056 proposes lifting that guard and sending these groups to gmm_v2's dequantize-after-matmul branch.

### What we measured

Gemma 4 12B text decode on one TPU v5e-1, jax 0.11.2, tokamax 0.0.18.dev20261116 (the pin in #4056), every linear layer in the listed format, bf16 tied embedding/head, 256-token prompt then 128 greedy tokens, median of 3 runs (spread under 0.04%):

| linear layers | batch 1 ms/token | vs int8 | batch 8 ms/token | vs int8 |
|---|---:|---:|---:|---:|
| int8 per channel (XLA) | 20.65 | 1.00 | 24.58 | 1.00 |
| int4 g128 asym, XLA dequantize then matmul (best variant per shape) | 35.54 | 0.58 | 35.21 | 0.70 |
| int4 g128 sym, tokamax gmm_v2 as #4056 routes it (bf16 scale `[G, 1, N]`, dequantize after matmul) | 17.70 | 1.17 | 21.32 | 1.15 |
| int4 g128 asym, fused Pallas kernel | 12.34 | 1.67 | 16.77 | 1.47 |

(The XLA row is from an earlier run of the same harness, 20.66 / 24.60 ms for int8 there.) gmm_v2 reads slightly fewer bytes than the kernel (no zero point) and still takes 1.43x the time per token at batch 1 and 1.27x at batch 8. At batch 1 the kernel streams weights at about the int8 model's rate (about 626 GB/s, 76% of the 819 GB/s peak), so it gets close to the full bytes ratio. On all seven linear shapes every path matches an f32 reference of the same codes within 0.3% relative L2, and the kernel's full-sequence forward matches the XLA path (KL 0.002 over 64 chat windows).

### The kernel

Two things made the difference on v5e:

1. **Unpack without converts.** Codes are stored 8 per int32. `((w >> 4j) & 0x000F000F) | 0x43004300`, bitcast to bf16, gives two bf16 values `128 + q` per 32-bit lane (bf16 `0x4300` is 128 and q lands in the low mantissa bits): three integer ops per two weights and no int-to-float convert. The constant 128 folds into the zero-point term.
2. **Scales per grid step, large K tiles.** For g128 the kernel scales each 128-row block's partial sum after the MXU, `y = sum_b s_b * (x_b @ q_b) - (sum x_b) * (s_b * z_b)`, and each grid step receives the whole `(tk / 128, tn)` scale slab for its K tile, so a K tile can span many groups (whole K for these shapes) instead of one group per step.

It also covers per channel and g32 (dequantized in VMEM before the dot), symmetric and asymmetric codes. It needs its own weight layout, so the int4 weights would be repacked once at load.

### Proposal

We would like to contribute it. Questions before writing a PR:

- Would you take a W4A16 Pallas kernel for groups at least as wide as the MXU, next to or after #4056? We are glad to rerun the comparison on your shapes and in your harness first.
- If yes, what shape do you prefer: a kernel under `tpu_inference/kernels/` selected from `WNA16LinearMethod`, or a change in tokamax gmm_v2 instead?
- Is a kernel-specific layout repacked in `process_weights_after_loading` acceptable?

Kernel (standalone, MIT, with a CPU interpret-mode test): https://gist.github.com/bzantium/9ae6501cfa1fb2e48d49ef7b8c3f9c6f
A write-up with the full benchmark harness follows.
