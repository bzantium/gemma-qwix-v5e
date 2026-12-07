# Description

On v5e (MXU 128 wide), W4A16 compressed-tensors checkpoints with `group_size >= 128` have no kernel path today. `_uses_kernel` sends them to the XLA dequantize-then-matmul fallback, and `__init__` rejects them on any layer with a sharded input dim. That includes every row-parallel `o_proj` / `down_proj`, even at TP=1. So a g128 checkpoint such as `RedHatAI/Qwen3-4B-quantized.w4a16` fails to load on v5e:

```
NotImplementedError: model.layers.0.self_attn.o_proj: wNa16 with group_size 128 is not supported on a layer whose input dim is sharded; groups narrower than the MXU (128) are.
```

This PR adds `tpu_inference/kernels/wna16_matmul`, a Pallas kernel for symmetric int4 weights with group size a multiple of 128 or per-channel scales. `WNA16LinearMethod` selects it behind `ENABLE_WNA16_MATMUL_KERNEL=1` (off by default) for groups at least as wide as the MXU. Narrower groups keep gmm_v2.

How the kernel works:
- **Convert-free unpack.** Eight codes per int32 word. `((w >> 4j) & 0x000F000F) | 0x43004300` bitcast to bf16 gives `128 + (c + 8)` in each half. The constant is removed through the row sums of `x`.
- **Group scales after the MXU.** `y += s_g * (x_g @ q_g - 136 * sum(x_g))`.
- **Scale slab per grid step.** The scale is laid out `(K / tk, tk / group, N)`, and each step receives the `(tk / group, tn)` slab of its K tile. A K tile can therefore span many groups, often all of K.

`process_weights_after_loading` repacks the weight once on the host. The kernel runs per device inside a `shard_map` (psum over the input axis unless `defer_all_reduce`). Tiles are picked for the local shard, so packing tiles never cross a shard boundary and the packed weight shards like the unpacked one.

Interaction with #4056: that PR routes wide groups to gmm_v2's dequantize-after-matmul branch. Selection here does not depend on `_uses_kernel`. With the flag on, groups `>= mxu_column_size` take this kernel whether or not #4056 has landed. With the flag off, behaviour is unchanged. The two touch neighbouring lines in `WNA16LinearMethod.__init__`, so whichever lands second needs a small rebase. The numbers below compare against #4056's gmm_v2 path.

FIXES: #4090 (symmetric int4, which is what `WNA16LinearMethod` accepts; asymmetric checkpoints are still rejected upstream of this change)

# Tests

All on one TPU v5e-1, jax 0.11.2, vllm-tpu 0.34.0, with this patch applied to its `tpu_inference`. `wna16.py` and `linear.py` are identical between v0.34.0 and main.

**Unit tests**
- `tests/kernels/wna16_matmul_kernel_test.py`: 26 tests, all passing in CPU interpret mode. They cover g128, g256 and per-channel, M in {0, 1, 3, 40, 300}, multi-tile K and N, and tile selection. The 19 that existed at the time of the TPU run passed on v5e.
- `tests/layers/jax/quantization/test_wna16.py`: 27 passed on TPU. New: fused-kernel forward vs dequant for JaxLinear (g128 / g256 / channel) and JaxMergedColumnParallelLinear, plus selection and off-by-default tests.

**Microbenchmark** (`x @ W`, int4 g128, bf16 activations, mean of 32 back-to-back calls in one dispatch):

| shape (K x N) | M | this PR (us) | gmm_v2, #4056 (us) | XLA fallback (us) |
|---|---|---|---|---|
| 2560 x 4096 (q) | 1 | 16.5 | 20.4 | 65.9 |
| 4096 x 2560 (o) | 1 | 16.4 | 20.6 | 64.5 |
| 2560 x 19456 (gate_up) | 1 | 45.8 | 68.0 | 632.1 |
| 9728 x 2560 (down) | 1 | 27.5 | 38.5 | 168.1 |
| 2560 x 19456 (gate_up) | 128 | 79.5 | 134.6 | 144.8 |
| 3840 x 15360 | 1 | 51.9 | 80.9 | 764.5 |
| 15360 x 3840 | 1 | 53.1 | 78.7 | 766.6 |

- Relative error vs an f32 reference: 1.7e-3 for this PR and gmm_v2, and 1.7e-3 to 2.3e-3 for XLA.
- The kernel is 1.0x to 1.7x faster than gmm_v2 on these shapes. It is roughly equal on the small 2560 x 1024 kv projection, and at M = 512 on kv.
- The default tile picker is within 10% of the best tile tried for every shape.

**End to end**: `RedHatAI/Qwen3-4B-quantized.w4a16` (symmetric int4, g128), greedy, `max_model_len=1024`:

| path | load | decode tok/s, bs 1 | decode tok/s, bs 8 |
|---|---|---|---|
| main | fails (error above) | | |
| #4056 (gmm_v2) | ok | 165 | 1222 |
| this PR, `ENABLE_WNA16_MATMUL_KERNEL=1` | ok | 220 | 1586 |

On 8 prompts x 64 greedy tokens, 7 outputs are token-identical to the #4056 run. The eighth matches for 43 tokens, then diverges. The largest per-token logprob difference over the matching tokens is 0.14.

# Checklist

- [x] I have performed a self-review of my code.
- [x] I have necessary comments in my code, particularly in hard-to-understand areas.
- [x] I have made or will make corresponding changes to any relevant documentation.

AI assistance: this PR was written with Claude (Claude Code). I reviewed every changed line and ran the tests and measurements above myself. The commit carries a `Co-authored-by` trailer as the vLLM contributing guide asks.
