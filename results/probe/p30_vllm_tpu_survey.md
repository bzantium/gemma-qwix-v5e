# P30: vLLM TPU backend survey (4-bit weights, Gemma 4, v5e-1)

Zero-compute survey: source and docs only, no TPU run. Read on 2026-12-06.

Pinned sources (short names used below):
- TI = vllm-project/tpu-inference main @ 2a7490cb1678e7acaf080f5cdf91da7ba332a73a (2026-12-05); latest tag v0.34.0 = 6c818712
- VL = vllm-project/vllm tag v0.34.0 @ 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
- TK = openxla/tokamax main @ a552728ef3c1e92cedebaaa53f6c921c45ec9bc6 (TI pins tokamax==0.0.18.dev20261116, requirements.txt:29, so this is close to but not exactly the pinned build)
- QX = google/qwix tag 0.1.2 @ 6f1695f7f8de9a762be62c9d887dbdcabaa99194 (pinned in TI requirements.txt:17); JX = jax tag jax-v0.11.2 @ 32544801 (TI pins jax==0.11.2, requirements.txt:8)
- HF google/gemma-4-12B-it @ 43c9d014b231474fa7212dbb48a762566c2b255d (config.json)

Labels: [src] = read in source, [doc] = repo docs or support matrix claim, [issue] = GitHub issue text, [unk] = not determined.

## Summary table

| Format | v5e-1 usable? | Kernel | Group / scale | Source ref |
|---|---|---|---|---|
| compressed-tensors W4A16 int4 (pack-quantized, symmetric), JAX path | Yes in code, group < 128 only goes to kernel | tokamax `gmm_v2` Pallas, int4 tile dequant in VMEM then MXU | group or channel; scale fp32 `[in/g,1,out]`; no zero point, no actorder=group | TI layers/jax/quantization/wna16.py:14-31,60-81; TK gmm_v2.py:479-485,918-941 |
| same, group >= 128 (incl. 128 and channelwise) on v5e | Yes, slow path | XLA `xla_quantized_matmul`: dequant to bf16 then `dot_general` | 2D scale `[in/g,out]` | TI wna16.py:73-81,107-117; layers/common/linear.py:76-90 |
| compressed-tensors W4A16, vLLM (torchax) path | No (raises) | none | none | TI layers/vllm/quantization/compressed_tensors/compressed_tensors.py:149; PR #3487 open |
| AWQ int4 (`awq` -> `auto_awq`), vLLM path only | Yes [doc: "v5, v6"] | XLA: `(q - zp) * s` then `jnp.einsum` | group (config), asymmetric zp | TI layers/vllm/quantization/awq.py:128-150,188-211; docs/includes/quantization.md:34-39 |
| GPTQ | No | none | none | TI platforms/tpu_platform.py:198-201 (not listed) |
| MXFP4 (`gpt_oss_mxfp4`) | MoE only, [doc] v7 | MoE requant then gmm_v2 | block 32 | TI layers/vllm/quantization/mxfp4.py:155-185; quantization.md:13-18 |
| NVFP4 (`modelopt_fp4`) W4A16 | [unk] on v5e, [doc] v7 | sharded_quantized_matmul (gmm_v2 or XLA), dequant on the fly | block 16, fp8 block scale x fp32 global fused to fp32 | TI layers/vllm/quantization/nvfp4.py:20-28,180-206 |
| FP8 W8A8 / W8A16 | Not native on v5e; issue #1262 open | gmm_v2 or XLA | per-tensor / block | TI support_matrices/release/hardware_acceleration_and_dtype_support_matrix.csv:2-4 |
| INT8 W8A8 (compressed-tensors) | Yes [doc "v5, v6"], vLLM path only | XLA int8 dot or gmm_v2 | channel | quantization.md:40-46; TI vllm/.../compressed_tensors.py:143 |
| qwix PTQ rules (`additional_config.quantization.qwix`) | JAX path; int4 rule [unk] on v5e | qwix interception, XLA (dequant then fp dot when act is bf16) | per-rule `tile_size` | TI models/jax/utils/qwix/qwix_utils.py:79-94,283-287; QX qwix/_src/core/dot_general.py:385-405 |
| Mixed per-layer (Q5) | Partial: CT config_groups + ignore; no int8+int4 mix on one path | per layer as above | per group | TI layers/jax/quantization/compressed_tensors.py:116-198 |
| Pallas int4 / LUT / block scale on v5e (Q6) | (a) yes, (c) yes, (b) no prior kernel found | gmm_v2, blockwise_kernel | n/a | TK gmm_v2.py:1534-1536; TI kernels/quantized_matmul/blockwise_kernel.py:130-152 |

## 1. 4-bit weight formats and kernels

- [src] Two separate quantization registries, both closed dicts that raise `NotImplementedError` otherwise. vLLM (torchax) path: unquantized, compressed-tensors, auto_awq, fp8, mxfp4, modelopt_fp4, deepseek_v4_fp8 (TI layers/vllm/quantization/__init__.py:40-52). JAX (flax_nnx) path: unquantized, fp8, mxfp4, compressed-tensors only (TI layers/jax/quantization/__init__.py:35-45). Platform whitelist: tpu_platform.py:198-201.
- [src] JAX path int4: `WNA16LinearMethod` serves symmetric int4 pack-quantized checkpoints (group or channel). Weights are unpacked on host to `int4 [in,out]`, so HBM holds 0.5 B/weight (wna16.py:14-24). Merged in PR #3653 (merge commit 1bd2d5a4, 2026-09-27). Rejected: non pack-quantized format, actorder=group, batched einsum, asymmetric, MoE (compressed_tensors.py:177-198, 126-136; wna16.py:89-93).
- [src] Kernel choice for v5e: `gmm_v2` dequantizes the int4 tile in VMEM before the matmul only when `group_size < mxu_column_size`. Otherwise it uses the XLA reference path (wna16.py:66-81; TK gmm_v2.py:479-489). wna16.py:61-63 states the MXU is 128 columns before v6e and 256 on v6e and later, so on v5e the common group 128 and channelwise take the XLA path. Group 32 (the official gemma-4-12B-it-qat-w4a16-ct uses group_size 32, HF config) takes the kernel. Issue #3540 comment: someone reports gmm_v2's after-matmul branch measured on v5e-1 (mxu_column_size=128) for groups 128 to 512 at about 0.16% rel L2 error. Not merged at TI SHA.
- [src] Dispatch: a 3D/4D scale means gmm_v2, a 2D or 1D scale means `xla_quantized_matmul` (TI layers/common/linear.py:349-366, 375-403). gmm_v2 is imported from tokamax (linear.py:22), not defined in TI.
- [src] XLA path with a 2D scale materializes `w_q * scale` in the activation dtype, then runs a float `dot_general` (linear.py:76-90). Whether XLA fuses the dequant into the dot on v5e is [unk] without a profile.
- [src] TI's own Pallas `quantized_matmul_kernel` (kernels/quantized_matmul/kernel.py:119-150) is per-channel only and raises on zero point or block_size. The blockwise variant is blockwise_kernel.py:25-48. Its tuned table has v6 int8 and v7 fp8/fp4 entries only, none for v5 (tuned_block_sizes.py). Its linear-layer callers route to gmm_v2, not this kernel.
- [src] AWQ: vLLM path only. Unpacks u32 to u4 (awq.py:128-150), then at apply time `weight = (qweight - qzeros) * scales; einsum` (awq.py:188-211). This is plain XLA dequant then matmul with no Pallas kernel. vLLM's `auto_awq` maps `quant_method: awq` checkpoints (VL vllm/model_executor/layers/quantization/auto_awq.py:265-275).
- [doc] Matrices: AWQ INT4 W4A16 and INT8 W8A8 "Recommended TPU Generations v5, v6"; fp4/fp8 v7 (docs/includes/quantization.md:12-55). The note says the table "only tests checkpoint loading compatibility" (line 57-58), and every cell is Untested. Native dtypes: v5 = int8, int4, bf16; no fp8 or fp4 (hardware_acceleration_and_dtype_support_matrix.csv:2-4).
- [doc/issue] Support matrices exist only for v6e and v7x (support_matrices/{release,nightly}/{v6e,v7x}). README.md:69-71 lists v5e as "Recommended". Issue #3543 (open) documents that 0 of 442 CI queue references target v5e.

## 2. Gemma 4 (gemma-4-12B-it) on TPU

- [src] TI has a native JAX Gemma 4: `Gemma4ForCausalLM`, `Gemma4ForConditionalGeneration`, MTP and classification (models/common/model_loader.py:80-110). It implements per-layer sliding vs full attention (models/jax/gemma4.py:257-258), k_eq_v on global layers (288-292, "TODO: Add QKV fusion logic for k == v case" at 340), and q_norm/k_norm/v_norm (357-385). Head dim is padded to a multiple of 128 (utils.py:325-331), so 512 stays 512.
- [src] Key gap: the 12B checkpoint's architecture is `Gemma4UnifiedForConditionalGeneration` (HF config.json). That name is not in TI's registry (no match in TI). Upstream vLLM has it (VL model_executor/models/gemma4_unified.py:225), with the text stack delegated to `Gemma4ForCausalLM` (gemma4_unified.py:299-303). On TI, unregistered architectures fall back to the vLLM/torchax path (model_loader.py:766-772). On that path compressed-tensors W4A16 raises (vllm compressed_tensors.py:149). So at TI SHA the official `gemma-4-12B-it-qat-w4a16-ct` is expected to fail. bf16 12B (about 24 GB of weights) does not fit 16 GiB. A text-only load via `hf_overrides` architectures=Gemma4ForCausalLM on the JAX path is [unk]: weight prefixes differ (`model.language_model.`).
- [src] 12B text config: 48 layers (40 sliding / 8 full), hidden 3840, 16 q heads, 8 kv heads (sliding, head 256), 1 global kv head (head 512, k_eq_v), window 1024, vocab 262144, no MoE.
- [src] Attention kernel RPA v3 has v5/v6 default tiling (kernels/ragged_paged_attention/v3/kernel.py:1528-1553). The v5e tuned table only covers head dims 128 and 256 (tuned_block_sizes.py:3054 onward, 0 entries for head-512). Global layers fall back to defaults with a warning (tuned_block_sizes.py:4368-4371).
- [doc] Gemma 4 model rows (E2B, E4B, 26B-A4B, 31B) are in v6e/v7x matrices only. No 12B and no v5e row (support_matrices/release/v6e/default/model_support_matrix.csv:8-11).
- [issue] Relevant open issues: #3360 (256K-vocab model cannot boot on v5e-1 with default memory config, structured_decode precompile); #3126 (kv_cache_dtype=fp8 silently bf16 on v5e); #3907 (MTP drafter inherits W4A16 config); #3225 (E2B QAT k_norm load); #2453 (26B-A4B on v5e); #2332 (low gsm8k, thinking-mode related per comment); #3454 (Gemma4 MM on vLLM path crashes on images).

## 3. Plug-in point for a custom fused 4-bit Pallas matmul

- [src] No registration API on TI. Both method maps are local dicts inside `get_tpu_quantization_config` (see section 1), and `supported_quantization` is a class list (tpu_platform.py:198-201). vLLM's `register_quantization_config` (VL vllm/model_executor/layers/quantization/__init__.py:62-) adds to vLLM's table, but TI still rejects unknown names. A new method name therefore needs a TI patch or a monkeypatch of those functions.
- [src] Least invasive hook: keep the compressed-tensors W4A16 config and replace the matmul. On the JAX path `WNA16LinearMethod.apply_jax` calls `sharded_quantized_matmul(x, int4 w [in,out], scale, ...)` (wna16.py:220-233). Inside, gmm_v2 or XLA runs in a `shard_map` (linear.py:375-420). Patching `apply_jax` (or the module-level `sharded_quantized_matmul`) from a `vllm.general_plugins` entry point (VL vllm/plugins/__init__.py:18,77; loaded in every process) is a workable hook. This is inferred from source and untested.
- Blockers: (1) Gemma4Unified is not on the JAX path (section 2), so the model must load as Gemma4ForCausalLM or be registered. (2) The weight layout is fixed by the loader: host-unpacked `jnp.int4 [in,out]`, plus fp32 scale `[in/g,(1,)out]` (wna16.py:176-218). A custom packed layout needs its own `process_weights_after_loading`. (3) The runner precompiles padded token buckets, so the kernel must handle every bucket shape. (4) The XLA fallback forbids input-sharded layers (wna16.py:109-117); this does not matter at TP=1. (5) There is no v5e CI to catch regressions (#3543). (6) Zero points (AWQ) are unsupported by gmm_v2 (no zp argument in TK gmm_v2.py).

## 4. Decode tokens/s expectations on v5e (8-12B)

- [doc] Nothing in TI docs or matrices gives v5e throughput; v5e has no benchmark queue (#3543).
- [doc] Nearest published figures, none of them vLLM 8-12B on v5e-1: Hex-LLM (not vLLM), Gemma 7B on 8x v5e, "6ms per output token for the lowest TPS, 6250 output tokens per second at the highest TPS" (cloud.google.com Hex-LLM blog, 2024-07-27). Google's vLLM tuning guide (2025-08-26) has no v5e numbers. A third-party write-up reports vLLM Gemma 2B on one v5e at 19,511 tok/s peak aggregate (dev.to, measurement study). [unk] for 12B single-stream decode on v5e-1.

## 5. Mixed per-layer weight formats

- [src] compressed-tensors `config_groups` (targets) plus `ignore` are honored per layer on both paths. JAX path: ignored or unmatched -> unquantized; fp8 W8A8 (tensor or block) or int4 W4A16 per match; anything else raises (layers/jax/quantization/compressed_tensors.py:141-198). vLLM path: fp8, int8 W8A8, W4A8-fp8, NVFP4 schemes per layer, no W4A16 (vllm compressed_tensors.py:60-149).
- [src] Consequence: an int8 + int4 + bf16 mix has no single path today. The JAX path lacks int8, and the vLLM path lacks int4 W4A16 (AWQ is one global config with `modules_to_not_convert`, awq.py:80-93). int4 + bf16, or fp8 + int4 + bf16, works on the JAX path.
- [src] qwix rules are a list of per-module regex rules, each with its own `weight_qtype`/`tile_size` (qwix_utils.py:79-94, 283-287), so mixed int8/int4 is expressible there. It quantizes a bf16-loaded model at load time. Peak HBM for 12B on 16 GiB is [unk]. Shipped configs: fp8/int8 only (models/jax/utils/qwix/configs/).

## 6. Pallas on v5e: int4 load, 16-entry LUT, per-block scales

- (a) [src] Yes. gmm_v2 bitcasts int32 carriers to int4 inside the kernel (TK gmm_v2.py:457-462, 1534-1536). It converts the int4 tile with `astype(lhs dtype)` in VMEM (gmm_v2.py:926,937). Its test packs uint4 into int32 (gmm_v2_test.py:2730-2770). JAX's reference Pallas matmul accepts int4/uint4 inputs (JX jax/experimental/pallas/ops/tpu/matmul.py:64-65). Explicit shift/mask unpacking of uint8 inside a Pallas TPU kernel: no example found. TI unpacks u4/e2m1 outside kernels (layers/common/quantization/__init__.py:55,74,100). On-chip v5e confirmation: [unk].
- (b) [unk] No existing Pallas TPU kernel found that does a 16-entry gather or select chain. E2M1 is handled as the native `float4_e2m1fn` dtype with a manual cast list (TK gmm_v2.py:1896-1906), and its listed combos pair it with fp8 lhs, which v5e lacks. qwix NF4 dequant is a plain JAX gather outside Pallas (QX qwix/_src/core/numerics.py:127-167), and qwix forces dequant-first for nf4 (dot_general.py:405-408).
- (c) [src] Yes. gmm_v2 multiplies per-block scales into the rhs tile before the MXU when block < MXU width (gmm_v2.py:918-941), and after the matmul otherwise (gmm_v2.py:1005,1049,1109). TI blockwise_kernel loops `steps_k = in_block_size // block_size` and applies `w_scales_ref[i]` per block (blockwise_kernel.py:130-152).
