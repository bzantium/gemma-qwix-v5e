# Results (Part 1)

All numbers the post and the README quote, with the file each comes from. Tables in `results/p1/`
are written by `python scripts/analyze_p1.py results/raw/v5e-p1-2026-12-05 results/p1` from the raw
per-config JSON (per-window arrays included); the text here is written by hand. The order of
events, dead ends and incidents are in [journal.md](journal.md) (Rounds 4 to 10).

## Setup

- Hardware: one Colab TPU v5e-1 (15.75 GiB HBM, 47 GB host RAM), runtime `gqv5e-c3`, 2026-12-05.
- Software: jax 0.11.2, qwix 0.1.10, Tunix main 29989b5 (Gemma 4 model code), `google/gemma-4-12B-it`.
- Forward: bf16 weights on the host, streamed to the chip one layer at a time and fake-quantized
  on the way in (`q/serve.py`, `q/serve_core.py`); activations bf16 (weight-only, W4A16).
- Quantizer (`q/grid.py`): round to nearest, per block along the input dimension; per block the
  lowest squared error over clip factors 1.0 to 0.7 (E8M0: round up, or one or two powers of two
  down). E4M3 scales are two-level (a per-tensor fp32 factor maps the largest block scale to 448;
  the fp32 factor is not counted in the bits). Effective bits = 4 + (scale bits + zero bits) / block.
- KL: 64 chat windows (UltraChat-200k test_sft, MIT, seed 20261205, Gemma 4 chat template with the
  empty thought block restored, 512 tokens, assistant-reply targets only). KL(bf16 || quantized)
  over the bf16 top-128 tokens (top-128 mass 0.999). Windows 0-15 pick the frontier, 16-63 score;
  95% intervals from 2,000 bootstrap resamples of the score windows.
- Reference (`results/p1/p1_ref.json`): chat NLL 1.550 nats per assistant token. int8 per channel:
  KL 0.0031.
- MMLU-Pro: fixed subject-stratified 2,500-item subset (`data/mmlu_pro_2500.json`), zero-shot,
  thinking off, letter log-prob after "The answer is (". bf16 57.88%, int8 57.64%.

## E0. What v5e runs (T0a, `results/raw/v5e-t0a-2026-12-05/`)

| mode | measured |
|---|---|
| int4 / uint4 / float4_e2m1fn in HBM | 0.50 B per element (packed); fp8 1.0 |
| s8 x s8 matmul | 350 TOPS |
| s4 x s4 matmul | 350 TOPS (int8 rate) |
| fp8 x fp8 matmul | 171 to 185 TFLOP/s (bf16 rate, 178) |

## E1. Block x scale x element (`results/p1/p1_configs.tsv`, `p1_slices.tsv`)

KL on score windows (lower is better).

| element | block | bits (bf16 / 8-bit scale) | bf16 scale | E4M3 | E8M0 |
|---|---:|---|---:|---:|---:|
| int4 | 128 | 4.125 / 4.0625 | 0.261 | 0.259 | 0.344 |
| int4 | 64 | 4.25 / 4.125 | 0.200 | 0.199 | 0.286 |
| int4 | 32 | 4.5 / 4.25 | 0.157 | 0.165 | 0.229 |
| int4 | 16 | 5 / 4.5 | 0.115 | 0.122 | 0.188 |
| E2M1 | 128 | 4.125 / 4.0625 | 0.132 | 0.132 | 0.188 |
| E2M1 | 64 | 4.25 / 4.125 | 0.123 | 0.121 | 0.169 |
| E2M1 | 32 | 4.5 / 4.25 | 0.098 | 0.100 | 0.160 |
| E2M1 | 16 | 5 / 4.5 | 0.081 | 0.085 | 0.142 |
| NF4 | 128 | 4.125 / 4.0625 | 0.119 | 0.124 | 0.162 |
| NF4 | 64 | 4.25 / 4.125 | 0.098 | 0.105 | 0.144 |
| NF4 | 32 | 4.5 / 4.25 | 0.084 | 0.084 | 0.131 |
| NF4 | 16 | 5 / 4.5 | 0.067 | 0.071 | 0.115 |

- Same block, E4M3 vs E8M0: E4M3 lower in all 12 (paired CIs exclude 0; block 128 rows at the end of
  `p1_slices.tsv`). E8M0 costs 30 to 66% more KL than E4M3; E4M3 is within 7% of bf16.
- Matched bits (`p1_slices.tsv`, 4.125 / 4.25 / 4.5): half block + E4M3 beats double block + bf16 in
  9 of 9; half block + E8M0 loses to it in 9 of 9.
- Elements: NF4 < E2M1 < int4 for bf16, E4M3 and E8M0 scales (all paired CIs exclude 0). int4f
  (16 even levels, -7 to 8) with E4M3: 0.227 / 0.182 / 0.153 / 0.129 at blocks 128 / 64 / 32 / 16.
- Named rows: MXFP4 (E2M1, 32, E8M0 with the OCP exponent rule) 0.165; the searched E8M0 0.160.
  int4 asymmetric with a 4-bit zero point (bf16 scale): g128 0.181, g64 0.137, g32 0.107.
- Frontier (picked on windows 0-15, real formats only): NF4 + E4M3 at blocks 128 / 64 / 32 / 16,
  then NF4 / 16 / bf16 at 5 bits; bootstrap front share 0.99 to 1.0.

## E2. Scale mantissa bits (`results/p1/p1_mantissa.tsv`)

u1 to u3: 1 to 3 mantissa bits, free exponent, the E8M0 candidates plus k-bit rounding (u0 reproduces
E8M0). Share of the E8M0 to E4M3 KL gap closed:

| element | 1 bit | 2 bits | 3 bits |
|---|---:|---:|---:|
| int4 (blocks 16/32/64) | 0.69 to 0.73 | 0.93 to 1.03 | 0.98 to 1.15 |
| E2M1 | 0.33 to 0.38 | 0.79 to 0.95 | 0.92 to 1.03 |
| NF4 | 0.37 to 0.51 | 0.69 to 0.81 | 0.96 to 1.03 |

The earlier m<k> rows (no round-up candidate) are in `p1_configs.tsv` only; see journal Round 10.

## E3. MMLU-Pro (`results/p1/p1_configs.tsv`, `p1_mmlu_pairs.tsv`)

13 rows: bf16 57.88, int8 57.64, NVFP4-like 56.68, NF4/16/bf16 56.04, NF4/16/E4M3 55.64,
NF4/64/bf16 55.52, NF4/32/E4M3 55.40, E2M1/32/E4M3 54.68, NF4/64/E4M3 54.64, E2M1/128/E4M3 54.04,
NF4/128/E4M3 53.92, MXFP4 52.84, int4 g128 asym 51.92.

| comparison (same 2,500 items) | diff (pt) | 95% interval |
|---|---:|---|
| MXFP4 -> E2M1/32/E4M3 (scale at 4.25 bits) | +1.84 | 0.29 to 3.39 |
| E2M1/32/E4M3 -> NVFP4-like (block 32 -> 16) | +2.00 | 0.77 to 3.23 |
| MXFP4 -> NVFP4-like | +3.84 | 2.24 to 5.44 |
| E2M1 -> NF4, blocks 16 / 32 / 128 (E4M3) | -1.04 / +0.72 / -0.12 | none resolved |

Rank agreement (`p1_rank.tsv`): Spearman chat KL vs MMLU-Pro error over 11 4-bit rows 0.92 (joint
bootstrap 0.70 to 0.96); chat KL vs WikiText KL over 68 4-bit configs 0.92.

## E4. Scale cost in XLA (`results/raw/v5e-p10-2026-12-05/p10/p10.json`, v4)

M = 8 tokens, 8 distinct 8192 x 8192 weights in a scan, median of 3 runs x 20 calls, ms per weight.

| variant | ms |
|---|---:|
| bf16 | 0.209 |
| int4, per-channel scale | 0.085 |
| int4 block 32, dequantize then dot (bf16 / pow2 multiply / pow2 bit trick) | 0.492 / 0.489 / 0.534 |
| int4 block 32, per-block dot then scale (bf16 scale / pow2 1 byte / pow2 2 bytes) | 0.121 / 0.119 / 0.120 |
| int4 block 128, per-block dot then scale (same three) | 0.161 / 0.159 / 0.160 |

Runs in separate processes differ by up to 3% (v3: 0.211 / 0.083 / 0.125). Block 16 not timed.

## E5. Per-type sensitivity (`results/p1/p1_sensitivity.tsv`)

int4 g64 bf16 on one linear type, the rest bf16: down_proj 0.047, kv_einsum 0.038, attn_vec 0.031,
gate 0.023, up 0.022, k_einsum (global k=v, 0.14% of linear params) 0.013, q 0.012. Input to Part 2.

## Failed and dead-end runs

- WikiText as the KL text: bf16 NLL 6.7 (HF transformers matched within 0.025 nats), int8 KL 0.32:
  off-distribution for the -it model. Kept as a column in `p1_configs.tsv` only.
- Chat text without the empty thought block (`results/raw/v5e-t0b-2026-12-05/kl_chat_nothought/`):
  NLL 3.40, int8 KL 0.081. Not used.
- `failed_*.json` in the raw folder: the first server run ran out of HBM on the reference pass
  (all MMLU activations on device); fixed by chunked streaming and rerun.
- Slow FP4 and NF4 quantizer: the first version looked up each weight's nearest level in a small
  table (a gather): about 2 min per config for E2M1 and over 5 for NF4, against 18 s for int4.
  Rewritten as a sum of comparisons at the midpoints between levels (identical output on the CPU
  check), at int4 speed (journal Round 7). A fact about the simulation code, not about hardware
  that stores NF4 natively.
- MMLU-Pro reference pass out of HBM: the 2,500 questions are about 700,000 tokens; keeping all
  their activations on the chip per layer passed 15.75 GiB. Streaming the questions in chunks fixed
  it at one extra pass over the weights per chunk (the `failed_*.json` files above).
- `q/exp_kl.py` (superseded): per-type rows confounded gate and up; never used for claims.
