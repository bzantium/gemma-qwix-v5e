# Description

On v5e (MXU 128 wide), W4A16 compressed-tensors checkpoints with `group_size >= 128` have no kernel path today. `_uses_kernel` sends them to the XLA dequantize-then-matmul fallback, and `__init__` rejects them on any layer with a sharded input dim. That includes every row-parallel `o_proj` / `down_proj`, even at TP=1. So a g128 checkpoint such as `RedHatAI/Qwen3-4B-quantized.w4a16` fails to load on v5e:

```
NotImplementedError: model.layers.0.self_attn.o_proj: wNa16 with group_size 128 is not supported on a layer whose input dim is sharded; groups narrower than the MXU (128) are.
```

This PR adds `tpu_inference/kernels/wna16_matmul`, a Pallas kernel for symmetric int4 weights with group size a multiple of 128 or per-channel scales. `WNA16LinearMethod` selects it behind `ENABLE_WNA16_MATMUL_KERNEL=1` (off by default).

Scope and hardware:
- **Selection is by MXU width.** The kernel is used for groups at least as wide as the MXU (`group_size >= mxu_column_size`, channelwise included). Narrower groups keep gmm_v2.
- **Measured on v5e only.** All numbers below come from v5e, where the MXU is 128 wide, so g128 qualifies.
- **v6e and later are untested.** There the MXU is 256 wide, so the kernel applies only to groups of 256 or more, and I have not run it on those chips.

How the kernel works:
- **Convert-free unpack.** Eight codes per int32 word. `((w >> 4j) & 0x000F000F) | 0x43004300` bitcast to bf16 gives `128 + (c + 8)` in each half. The constant is removed through the row sums of `x`.
- **Group scales after the MXU.** `y += s_g * (x_g @ q_g - 136 * sum(x_g))`.
- **Scale slab per grid step.** The scale is laid out `(K / tk, tk / group, N)`, and each step receives the `(tk / group, tn)` slab of its K tile. A K tile can therefore span many groups, often all of K.

`process_weights_after_loading` repacks the weight once on the host. The kernel runs per device inside a `shard_map` (psum over the input axis unless `defer_all_reduce`). Tiles are picked for the local shard, so packing tiles never cross a shard boundary and the packed weight shards like the unpacked one.

Interaction with #4056: that PR routes wide groups to gmm_v2's dequantize-after-matmul branch. Selection here does not depend on `_uses_kernel`. With the flag on, groups `>= mxu_column_size` take this kernel whether or not #4056 has landed. With the flag off, behaviour is unchanged. The two touch neighbouring lines in `WNA16LinearMethod.__init__`, so whichever lands second needs a small rebase. The numbers below compare against #4056's gmm_v2 path.

FIXES: #4090 (symmetric int4, which is what `WNA16LinearMethod` accepts; asymmetric checkpoints are still rejected upstream of this change)

# Tests

TPU results are from one TPU v5e-1, jax 0.11.2, vllm-tpu 0.34.0, with this patch applied to its `tpu_inference`. `wna16.py` and `linear.py` are identical between v0.34.0 and main.

**Unit tests**
- `tests/kernels/wna16_matmul_kernel_test.py`: 26 tests. They cover g128, g256 and per-channel, M in {0, 1, 3, 40, 300}, multi-tile K and N, and tile selection. All 26 pass on v5e and in CPU interpret mode.
- `tests/layers/jax/quantization/test_wna16_sharded.py` (new): row- and column-parallel at g128 and per-channel, plus a merged column-parallel projection, on a 2 x 2 (data, model) mesh of simulated CPU devices. Each is compared with `x @ dequant(W)`, and the test also checks that the tiles divide the local shard. All 5 pass on CPU.
- `tests/layers/jax/quantization/test_wna16.py`: 27 passed on TPU. New: fused-kernel forward vs dequant for JaxLinear (g128 / g256 / channel) and JaxMergedColumnParallelLinear, plus selection and off-by-default tests.

**Microbenchmark**: `x @ W` with int4 g128 weights and bf16 activations. Each time is the mean of 32 back-to-back calls in one dispatch, using the kernel's default tiles.

| shape (K x N) | M | this PR (us) | gmm_v2, #4056 (us) | XLA fallback (us) |
|---|---|---|---|---|
| 2560 x 4096 (q) | 1 | 15.8 | 20.9 | 65.9 |
| 4096 x 2560 (o) | 1 | 18.8 | 20.5 | 64.5 |
| 2560 x 19456 (gate_up) | 1 | 45.1 | 67.9 | 632.1 |
| 9728 x 2560 (down) | 1 | 26.6 | 37.7 | 168.1 |
| 2560 x 19456 (gate_up) | 128 | 78.6 | 134.6 | 144.8 |
| 3840 x 15360 | 1 | 52.3 | 78.7 | 764.5 |
| 15360 x 3840 | 1 | 53.6 | 78.8 | 766.6 |

- **Error:** relative error against an f32 reference is 1.7e-3 for both this PR and gmm_v2. XLA is 1.7e-3 to 2.3e-3.
- **Speed vs gmm_v2:** 1.0x to 1.7x faster across these shapes at M in {1, 8, 128}. The two are level only on the small 2560 x 1024 kv projection.
- **Tiles:** for every shape, the default tile is within 10% of the best tile tried.
- **Re-run:** these figures come from a re-run with the final code, including the 48 MiB `vmem_limit_bytes`. They agree with the first run to within noise.
- **XLA column:** taken from the first run only, since that path did not change.

**End to end**: `RedHatAI/Qwen3-4B-quantized.w4a16` (symmetric int4, g128), greedy, `max_model_len=1024`:

| path | load | decode tok/s, bs 1 | decode tok/s, bs 8 |
|---|---|---|---|
| main | fails (error above) | | |
| #4056 (gmm_v2) | ok | 165 | 1222 |
| this PR, `ENABLE_WNA16_MATMUL_KERNEL=1` | ok | 220 (re-run: 219) | 1586 (re-run: 1584) |

On 8 prompts x 64 greedy tokens, 7 outputs are token-identical to the #4056 run. The eighth matches for 43 tokens, then diverges. The largest per-token logprob difference over the matching tokens is 0.14. A re-run of this PR's path with the final code reproduced all 8 of its own outputs token for token.

# Checklist

- [x] I have performed a self-review of my code.
- [x] I have necessary comments in my code, particularly in hard-to-understand areas.
- [x] I have made or will make corresponding changes to any relevant documentation.

AI assistance: this PR was written with Claude (Claude Code). I reviewed every changed line and ran the tests and measurements above myself. The commit carries a `Co-authored-by` trailer as the vLLM contributing guide asks.
