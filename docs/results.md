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
  Loading the checkpoint into host RAM takes 10 to 13 min per process (disk and loader bound), so
  one long-lived server loads it once and takes configurations from a queue. Fake quantization
  (quantize, then dequantize in place) makes the quality numbers hold for any hardware storing the
  same format; v5e has no native E2M1 or NF4 type.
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
| int4, per-channel scale | 0.084 |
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

# Results (Part 2)

Same setup as Part 1 (KL on the 64 chat windows, pick 0-15, score 16-63, 2,000 window
resamples; MMLU-Pro on the same 2,500 items), runtime `gqv5e-p2a3`, 2026-12-06. Two fixed formats:
int4 g128 asym (4.156 bits) and MXFP4 (E2M1, block 32, OCP E8M0 scale, 4.25 bits). Calibration for
GPTQ, AWQ and the H6 statistics: C4 `en` validation, 128 windows x 2,048 tokens, disjoint from both
eval sets apart from one token (one 13-gram shared with one KL window, none with MMLU-Pro;
`results/raw/v5e-p2-1-2026-12-06/overlap_check.json`). Quantization math runs at
`Precision.HIGHEST` (journal Round 21: the TPU default runs f32 matmuls as bf16 passes; the
low-precision rows are kept in `results/raw/v5e-p2-4-lowprec-2026-12-06/` and used nowhere; two
files there are not low-precision rows: the MXFP4 Hadamard q/kv/k file is a full-precision run
identical to the used row, and the int4 GPTQ + Hadamard file is the NaN run of journal Round 22).

Raw folders:

| run | folder | what |
|---|---|---|
| P2-0 | `results/raw/v5e-p2-0-2026-12-06/` | memory and timing dry run on layers 4-5 (Round 16) |
| P2-1, P2-2 | `results/raw/v5e-p2-1-2026-12-06/` | RTN rows, bf16-restore rows, H6 statistics (`h5/`), run-2 GPTQ/AWQ (superseded) |
| P2-1 QAT | `results/raw/v5e-p2-1-qat-2026-12-06/` | Google's QAT checkpoint: MMLU-Pro (`mmlu/`) and KL against the base reference (`kl/`, `rule___.json` = weights as stored) |
| P2-4 | `results/raw/v5e-p2-4-2026-12-06/` | full-precision GPTQ/AWQ, every H7 arm, stacked rows, H8 rows; overrides P2-1 for the same config |
| P2-7 | `results/raw/v5e-p2-7-2026-12-06/` | PyTorch reference check on Gemma 3 270M (CPU) |

Tables (`results/p2/`):

    python scripts/analyze_p2_1.py results/raw/v5e-p2-4-2026-12-06 results/p2
    python scripts/analyze_p2_1_qat.py results/raw/v5e-p2-1-qat-2026-12-06 results/raw/v5e-p2-4-2026-12-06 results/p2
    python scripts/analyze_p2_2.py results/raw/v5e-p2-1-2026-12-06 results/p2 results/raw/v5e-p2-4-2026-12-06
    python scripts/analyze_p2_4.py results/p2 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06
    python scripts/analyze_p2_8.py results/p2 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06

## P2-1. Baselines (`p2_1_rows.tsv`, `p2_1_mmlu_pairs.tsv`, `p2_1_qat.tsv`)

| format | method | bits | KL score [95%] | MMLU-Pro |
|---|---|---:|---:|---:|
| int4 g128 asym | RTN | 4.156 | 0.181 [0.165, 0.200] | 51.92 |
| int4 g128 asym | GPTQ | 4.156 | 0.087 [0.076, 0.097] | 55.16 |
| int4 g128 asym | AWQ | 4.156 | 0.098 [0.086, 0.113] | 56.72 |
| MXFP4 | RTN | 4.25 | 0.165 [0.148, 0.186] | 52.84 |
| MXFP4 | GPTQ | 4.25 | 0.101 [0.090, 0.114] | 54.60 |
| MXFP4 | AWQ | 4.25 | 0.126 [0.113, 0.142] | 54.24 |
| QAT checkpoint as stored | | 16 | 0.027 [0.023, 0.031] | 57.04 |
| QAT re-quantized, int4 g128 asym RTN | | 4.156 | 0.074 [0.066, 0.082] | 55.08 |
| QAT re-quantized, int4 g32 sym RTN | | 4.5 | 0.039 [0.034, 0.044] | 56.00 |
| bf16 | | 16 | 0 | 57.88 |

- MMLU-Pro paired differences against RTN: int4 GPTQ +3.2 [1.7, 4.8], AWQ +4.8 [3.2, 6.4];
  MXFP4 GPTQ +1.8 [0.3, 3.2], AWQ +1.4 [-0.3, 3.1].
- QAT KL rows are scored against the base model's bf16 reference (`kl/ref.npz` copied from P2-1),
  so they include the QAT model's own drift from the base (0.027 as stored). QAT MMLU-Pro is from
  `mmlu/` (the `serve.log` there names the QAT checkpoint itself "ref"; journal Round 16).
  Paired against the H8 start row (int4 GPTQ + Hadamard, 0.046): QAT g128 +0.028 [0.024, 0.032],
  QAT g32 (4.5 bits) -0.007 [-0.010, -0.003]; against GPTQ: QAT g128 -0.013 [-0.019, -0.008].
- The `nll` column of `p2_1_rows.tsv` is the mean over all 64 windows (Part 1's `p1_configs.tsv`
  uses the score windows). Intervals in different tables for the same row differ in the third
  digit: each script draws its own shared resample.
- GPTQ and AWQ are checked against PyTorch references in P2-7.

## P2-2. Where and why (`p2_2_restore.tsv`, `p2_2_cause.tsv`, `p2_2_types.tsv`)

Input statistic (`p2_2_act.tsv`, from the H6 statistics of 288 int4 tensors): the largest input
channel's mean magnitude over the median channel's is 44 in the median tensor, and 884 to 3,473 in
the top four (3,473, 1,602, 884, 884).

H5 (restore the top tensors by local error per parameter to bf16):

| format | byte share | KL gap recovered | recovery / share | random control, 3 seeds |
|---|---:|---:|---:|---:|
| int4 g128 asym | 2.3% | 14.2% | 6.2x | 0.15x to 1.1x |
| int4 g128 asym | 5.2% | 17.3% | 3.3x | |
| MXFP4 | 2.3% | 7.1% | 3.1x | 0.3x to 1.5x |
| MXFP4 | 5.0% | 13.3% | 2.6x | |

Verdict (H5: at least 3x the byte share and outside the random control): int4 true at both shares;
MXFP4 true at 2% (3.1x), false at 5% (2.6x).

Whole types, end to end (int4 / MXFP4, KL gap recovered, recovery / byte share):

| restored to bf16 | byte share | int4 | MXFP4 |
|---|---:|---:|---:|
| all kv (k=v global included) | 5.9% | 37% (6.2x) | 25% (4.3x) |
| all o | 8.1% | 22% (2.7x) | 20% (2.4x) |
| all q | 8.1% | 4.7% (0.6x) | 7.9% (1.0x) |
| all down | 26% | 27% (1.0x) | 21% (0.8x) |

Local error (only that tensor quantized, bf16 inputs) ranks the types differently: q carries 36% of
the int4 local error from 8% of parameters (4.5x), kv 29% from 5.8% (5.0x), down 0.7x, gate, up
and o about 0.3x. End to end, q recovers no more than its byte share and o 2.7x: local error
overweights q and underweights o. The selection by local error still beats random (above), but the
per-type map the post shows comes from the end-to-end rows. The Spearman check of local error
against single-layer KL (P2-2b) was not run; the type rows answer it.

H6 (share of local error removed at equal parameters, all 288 tensors; it explains local error,
and the targeted rows in P2-4 test the same cause end to end):

| format | (a) top 1% input channels | (b) top-max blocks | (c) exact block scale | (a) wins |
|---|---:|---:|---:|---:|
| int4 g128 asym | 56% | 11% | | 287 of 288 |
| MXFP4 | 53% | 15% | 41% | 175 of 288 ((c) 113) |

## P2-4. Fixes at equal bytes, H7 (`p2_4_arms.tsv`, `p2_4_verdict.tsv`, `p2_4_story.tsv`)

Each family picks its knob on windows 0-15 (journal Round 19). Score-window KL, bits per weight:

| arm | int4 g128 asym | MXFP4 |
|---|---:|---:|
| RTN | 0.181 (4.156) | 0.165 (4.25) |
| targeted: input rows of the top 0.5/1/2% channels exact | 0.077 / 0.069 / 0.063 (4.22 / 4.27 / 4.39) | 0.110 / 0.105 / 0.099 (4.31 / 4.37 / 4.49) |
| Hadamard, all inputs (RTN) | 0.171 | 0.270 |
| Hadamard, q/kv/k inputs (RTN) | 0.192 | 0.226 |
| AWQ | 0.098 | 0.126 |
| GPTQ | 0.087 | 0.101 |
| keep-k at the targeted pick's bits (interpolated) | 0.158 | 0.155 |
| GPTQ + targeted 1% | 0.055 (4.27) | 0.083 (4.37) |
| GPTQ + Hadamard | 0.046 (4.156) | 0.074 (4.25) |

- Under RTN the windows 0-15 pick takes the largest f (2%, 4.39 / 4.49 bits), since KL falls as
  rows are added. Read at the smallest f (0.5%, +0.06 bits): int4 targeted beats GPTQ (-0.009
  [-0.014, -0.005]), AWQ (-0.021) and Hadamard; MXFP4 targeted beats AWQ (-0.016 [-0.022, -0.011])
  and Hadamard but loses to GPTQ (+0.009 [+0.002, +0.015]); at 1% and 2% MXFP4 against GPTQ is not
  resolved. The keep-k front interpolated at the pick's bits is behind by 0.095 / 0.056 KL (no
  interval: interpolated). Half-gap rule
  (reference rows int4 g16 E4M3 0.1217, NVFP4-like 0.0854): int4 closes 1.99 of the gap, MXFP4 0.83.
- Stacked: GPTQ + Hadamard beats GPTQ + targeted 1% at fewer bits in both formats: int4 by 0.009
  [0.006, 0.013], MXFP4 by 0.009 [0.005, 0.012]. Under RTN, Hadamard makes MXFP4 worse (0.270 vs
  0.165); with GPTQ it is the best MXFP4 row and below the NVFP4-like reference (0.074 vs 0.0854).
- MMLU-Pro (paired against RTN): int4 targeted 1% +4.0 [2.7, 5.3], GPTQ + targeted 1% +3.6
  [2.1, 5.1]; MXFP4 targeted 1% +1.1 [-0.1, 2.2], GPTQ + Hadamard +1.9 [0.3, 3.5] (54.76), GPTQ +
  targeted 1% +2.7 [1.3, 4.2] (55.56; run 2026-12-06 14:08 to 14:52 UTC, `serve_fill.log`, `fill_queue.txt`;
  vs GPTQ + Hadamard +0.80, vs AWQ +1.32, vs GPTQ +0.96 [-0.25, 2.17], none resolved). GPTQ + targeted
  0.5% was not run (1%, the middle size, was the planned stack). Against
  GPTQ none of these resolve (MXFP4 GPTQ + Hadamard +0.2 [-1.3, 1.6]).
- Story rule (journal Round 23, fixed before the run): best targeted MXFP4 row on windows 0-15 is
  GPTQ + targeted 1% (pick 0.0735); d = KL(GPTQ + Hadamard) - KL(best targeted) = -0.0087
  [-0.0122, -0.0053], entirely below 0: story **A** (prediction was D). The int4 rows give the same
  sign (-0.0093 [-0.0134, -0.0062]).
- Extra paired checks (review D7; `scripts/analyze_p2_extra.py`, `p2_4_extra.tsv`; 48-window /
  2,500-item bootstrap, seed 0):
  int4 RTN + Hadamard vs RTN, KL -0.010 [-0.019, -0.002] (rotation alone helps int4 slightly end
  to end while its summed local error rises, see P2-4b);
  MXFP4 GPTQ + Hadamard vs Part 1 NVFP4-like RTN (E2M1/16/E4M3), KL -0.011 [-0.016, -0.007] but
  MMLU-Pro -1.92 [-3.36, -0.52] (crosses runtimes and reference files);
  int4 AWQ vs QAT re-quantized to int4 g128, MMLU-Pro +1.64 [0.20, 3.08].

## P2-4b. Where rotation helps GPTQ (`p2_h6rot.tsv`, `p2_h6rot_types.tsv`, review P5-1)

`h6rot:` line (`q/h6rot.py`, raw `results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl`): bf16 model,
layers 1, 5, ..., 45 (72 tensors per format, 4 of the 8 global layers), GPTQ fitted on the C4
calibration Hessian (bf16 prefix), local error tr(D^T H D) on the KL pick windows 0-15.

| | int4 g128 asym | MXFP4 |
|---|---:|---:|
| summed relative local error: RTN | 0.985 | 0.817 |
| RTN + Hadamard (build blocks 256/1024) | 1.264 | 1.862 |
| RTN + 32-wide Hadamard | 1.386 | 1.890 |
| GPTQ | 0.363 | 0.355 |
| GPTQ + Hadamard | 0.147 | 0.214 |
| tensors where GPTQ + Hadamard < GPTQ | 72 of 72 | 71 of 72 |
| Spearman, act_max_over_median vs log(GPTQ / GPTQ + Hadamard) | 0.71 | 0.67 |
| Spearman, act_max_over_median vs log(RTN / RTN + Hadamard) | 0.03 | -0.42 |

- Rule (journal Round 26, fixed before the run): the causal sentence stays if the GPTQ gain has
  Spearman >= 0.3 in both formats and the summed GPTQ + Hadamard error is below GPTQ's. **Holds.**
- Rotation alone raises the summed rounding error in both formats, most on q and the global k
  (MXFP4 k 0.21 -> 0.86), and its RTN gain does not track the outliers; a 32-wide rotation does no
  better, so MXFP4's loss under RTN is not from mixing across its scale blocks. With GPTQ, the
  rotation's gain is largest where the input channels are most uneven (down_proj, median
  max/median 106: int4 0.108 -> 0.029). Read: rotating spreads the outlier channels over the block,
  and GPTQ, whose compensation runs through the same Hessian, can then use the other channels to
  absorb the error; on its own the rotation only changes which weights get rounded.
- Local error, not end-to-end KL; the end-to-end rows in P2-4 agree in sign (RTN + Hadamard worse
  or flat, GPTQ + Hadamard best).

## P2-5. Block-AP on top of GPTQ + Hadamard (H8; `p2_5.tsv`, `p2_5_layers.tsv`, `p2_5_nll.tsv`)

`python scripts/analyze_p2_5.py results/raw/v5e-p2-4-2026-12-06 results/p2`. Int4 g128 asym, layer by
layer from the GPTQ + Hadamard weights and scales (W and block scales trained through the
straight-through quantizer, Adam, one window per step, C4 calibration windows, 1/8 held out,
patience 2, keep the start if held-out loss never improves). Two runs: the planned rates (W 2e-5,
S 1e-4; files in `bap_lr2e-5_1e-4/`) and the single owner-approved rerun at W 2e-6, S 1e-6 (journal
Round 34; files in `kl/`, `mmlu/`, log `serve_run5_bap2.log`).

| row | eff bits | KL (16-63) [95%] | MMLU-Pro | layers trained |
|---|---|---|---|---|
| GPTQ + Hadamard | 4.156 | 0.0457 [0.0400, 0.0521] | 56.40 | |
| + Block-AP, W 2e-5 / S 1e-4 | 4.156 | 0.1542 [0.1370, 0.1769] | 54.60 | 29 of 48 |
| + Block-AP, W 2e-6 / S 1e-6 | 4.156 | 0.0723 [0.0636, 0.0831] | 56.04 | 48 of 48 |

- Paired against GPTQ + Hadamard: planned rates KL +0.108 [+0.096, +0.126], MMLU-Pro -1.80
  [-3.24, -0.48]; lower rates KL +0.027 [+0.021, +0.033], MMLU-Pro -0.36 [-1.56, +0.84] (not
  resolved). **Block-AP makes the KL worse at both rates.**
- Planned rates: layers 0-19 kept the start except layer 14 (held-out loss rises at every check);
  layers 20-46 cut it by 2-32%. Lower rates: every layer kept a trained copy (held-out ratio 0.81 to
  0.99, median 0.97), and the KL still rose. So the learning rate decided which layers trained, but
  lowering the layer loss on the calibration windows did not lower the KL to bf16 at either rate.
- NLL of the eval text on the score windows (`p2_5_nll.tsv`, paired with the bf16 reference):
  GPTQ + Hadamard -0.011 [-0.024, +0.001]; lower-rate Block-AP **-0.072 [-0.085, -0.059]**, below
  bf16, with top-1 agreement with bf16 down from 0.929 to 0.911. The tuned model moves away from
  bf16's distribution while assigning the text higher probability; why is not measured here.
- Not a write-back bug: `tests/test_blockap_consistency.py` (zero learning rates store the start
  codes and scales exactly; the served layer gives the trained student's loss).
- `bapdiag` (layers 0-2, `results/raw/v5e-p2-4-2026-12-06/bapdiag/bapdiag.jsonl`), held-out ratio of the
  kept copy per layer: W 2e-5 / S 1e-4 1.000, 1.000, 1.000; 2e-5 / 1e-5 1.000, 1.000, 0.995;
  2e-6 / 1e-5 1.000, 1.000, 0.994; 2e-6 / 1e-6 0.984, 0.988, 0.971 (the rerun's rates). The two
  accumulation settings ran out of TPU memory.

## Failed and dead-end runs (Part 2)

- `results/raw/v5e-p2-1-2026-12-06/serve_run1.log`: the run-1 server was OOM-killed in the first
  12B GPTQ build (fixed by host-side factorizations and a packed 4-bit store; queue header notes it).
- `results/raw/v5e-p2-4-lowprec-2026-12-06/`: rows built with the TPU's default f32 matmul precision
  (bf16 passes), including the NaN GPTQ + Hadamard run; used nowhere (P2-4).
- `results/raw/v5e-p2-4-2026-12-06/kl/int4_t64_had.json`: a Part 1 rerun at full-precision rotation
  (4.25 bits), a check for journal Round 21; not in any table.
- `results/raw/v5e-p2-4-2026-12-06/bap_lr2e-5_1e-4/`: the first Block-AP run at the planned rates
  (P2-5); kept, reported in P2-5, not in the post.
- bapdiag accumulation settings: OOM on the TPU (gradient copy in MultiSteps), which ended that
  server; the diagnostic ran without accumulation (P2-5).

## P2-7. GPTQ and AWQ against PyTorch references (`results/raw/v5e-p2-7-2026-12-06/l2.json`)

Gemma 3 270M (`unsloth/gemma-3-270m-it`, sha 23cf460f), 64 C4 windows x 512 tokens, layers 0, 8,
17, all 7 linear types, int4 g128 asym, clip search off. GPTQ: output error equal to a port of the
reference GPTQ with our quantizer rule to 3-4 significant digits on all 21 tensors, 99.91-100% of
codes identical. AWQ: the searched ratio equals the llm-awq port in 11 of 12 groups.

## P2-8. What MMLU-Pro can resolve (`p2_8_power.tsv`)

Over every pair of saved prediction sets (91 pairs), the gap resolvable at 95% is 1.14 to 1.75
points (median 1.5). Differences between 4-bit fixes under 1.5 points are reported as not resolved.

# Results (Part 3)

TPU v5e-1 (15.75 GiB HBM, 819 GB/s), runtime `gqv5e-p2a3`, jax 0.11.2, 2026-12-06, Gemma 4 12B
(`google/gemma-4-12B-it`, text only). Speed runs use RTN codes (no clip search) of the real
weights: code values do not change speed (brief, Gate A). The only GPTQ build is P3-0's.

Raw folders:

| run | folder | what |
|---|---|---|
| P3-0 | `results/raw/v5e-p3-0-2026-12-06/` | KL of int4 per channel, RTN and GPTQ + Hadamard (Part 2 harness, windows and reference copied from P2-1) |
| P3-1 | `results/raw/v5e-p3-1-2026-12-06/` | full-model resident decode, every format (`p3_1.jsonl`; `p3_1_try1.jsonl` = the run ended by two harness bugs, journal Round 42) |
| P3-4, P3-6 | `results/raw/v5e-p3-4-6-2026-12-06/` | paired rotation runs, kernel at batch 8 with 8k context, kernel vs XLA end to end |
| P3-2 | `results/probe/p3_2/p3_2.jsonl` | kernel steps on the scan harness, one `step` label per row |
| P3-5, P3-7 | `results/probe/p3_5/p3_5.jsonl` | final per-shape table, 3 processes (`p3_5_run.sh`) |
| P3-7 | `results/probe/p3_7/p3_7.jsonl` | scan vs unrolled harness |

Tables (`results/p3/`, `results/probe/`):

    python scripts/analyze_p3_0.py results/p3 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06 results/raw/v5e-p3-0-2026-12-06
    python scripts/analyze_p3_1.py results/p3 results/raw/v5e-p3-1-2026-12-06/p3_1.jsonl results/raw/v5e-p3-4-6-2026-12-06/p3_4_6.jsonl
    python results/probe/p3_2_summary.py results/probe/p3_2/p3_2.jsonl
    python results/probe/p3_5_summary.py results/probe/p3_5/p3_5.jsonl
    python results/probe/p3_7_summary.py results/probe/p3_7/p3_7.jsonl

## Probes before the runs: bytes model and first cut (P33, P32 v2)

- P33 (`results/probe/p33_bytes_model.{py,json}`): bytes a batch-1 decode step reads (linear
  weights 10.90 B params plus the tied bf16 embedding / head, 1.01 B params): int8 per channel
  12.03 GiB, int4 g128 asym (bf16 scale, 4-bit zero point) 7.15 GiB, of which the head is 26%.
  Ratio 1.68: the ideal int4 g128 speedup over int8 at equal bandwidth with the head in bf16.
  As the kernel stores it (bf16 scale, int8 zero point, `prepare2(..., z8=True)`), int4 g128 is
  10.90 B x (0.5 + 3/128) B = 5.31 GiB of linear weights (P3-1's `linear_GiB` for k128: 5.314) plus
  the 1.875 GiB head = 7.19 GiB; ratio 12.03 / 7.19 = 1.67. HBM after load gives 12.04 / 7.21 = 1.67.
- P32 v2 (`results/probe/p32/p32_v2.jsonl`, `python results/probe/p32_summary.py
  results/probe/p32/p32_v2.jsonl`; scan harness, sums over the 48 layers at batch 1): bf16 37.6
  ms, int8 per channel 23.2, int4 per channel 19.4, XLA int4 g128 asym best of {unpadded, padded
  to 8} x {dequantize, per-block dot} 42.2 (unpadded only: 116.6), first-cut kernel (f32 converts)
  about 29.2 (P32 v2 has no first-cut row for k_global; the other shapes sum to
  29.0, and k_global at int8's time gives 29.2; `p32_summary.py` prints null for it). Microbenchmark sums; see P3-7 for why they do not predict the model.

## P3-1. The whole model (`p3_1_decode.tsv`, `p3_1_maxbatch.tsv`)

Resident decode, Tunix's Gemma 4 with `use_sliding_window_kv_cache=True` (window 1024), every
linear layer in one format, the tied bf16 embedding / head unchanged (2 GB). 256-token random
prompt filled through the decode step, 128 greedy tokens, median of 3 runs after a warm-up
(spread under 0.2%), cache 512. HBM = `bytes_in_use` after load. The raw `linear_GiB` field counts XLA int4 arrays at 1 byte per code (their
itemsize); only the kernel rows give packed bytes. Batch 1 is padded to 8 rows
only on the XLA g128 path (best of padded and unpadded per shape) and in the kernel; int8 and int4
per channel through XLA run unpadded at batch 1. The XLA g128 path per shape (`XLA_BEST` in `q/decode.py`: dequantize or
per-block dot, padded or not) was picked on P32 v2's per-matmul benchmark at batch 1 and reused at
batch 8; the whole model ran only that mix.

| format | b1 ms/token | b8 ms/token | vs int8 (b1 / b8) | HBM GiB |
|---|---|---|---|---|
| int8 per channel (XLA) | 20.66 | 24.60 | 1.00 / 1.00 | 12.04 |
| int4 per channel (XLA) | 21.19 | 16.47 | 0.97 / 1.49 | 6.97 |
| int4 g128 asym (XLA, best path per shape) | 35.54 | 35.21 | 0.58 / 0.70 | 7.29 |
| int4 g128 asym, kernel | 12.31 | 16.75 | 1.68 / 1.47 | 7.21 |
| int4 g128 asym + online rotation, kernel | 12.45 | 16.69 | 1.66 / 1.47 | 7.22 |
| int4 per channel, kernel | 12.12 | 16.53 | 1.70 / 1.49 | 6.98 |
| int4 g32 sym, kernel | 16.70 | 20.86 | 1.24 / 1.18 | 7.92 |

XLA int4 per channel at batch 1 is unpadded, and XLA's matrix-vector path for int4 is the slow
one: the same weights take 16.47 ms per step at batch 8, so a padded batch 1 would be at most about
16.5 ms (at least about 1.25x int8; not timed). At batch 8 XLA int4 per channel already matches the
kernel (16.47 vs 16.53 / 16.75 ms): there the kernel's gain is running g128 blocks, Part 2's quality,
at per-channel speed, not speed over plain int4.

8k context (cache 8192; largest batch by doubling then bisecting until allocation fails): int8
fits batch 8 (fails at 9), 31.02 ms per token, 258 tokens/s; the g128 kernel fits 16 (fails at 18;
17 not tried, the bisection stops at a step of 2), 32.42 ms, 494 tokens/s; at batch 8 the kernel
takes 22.73 ms (352 tokens/s), 1.36x int8. Method differs from the table: the max-batch rows are one
16-token run after a warm-up (`fits()` in `p3_1_decode.py`), the kernel batch 8 row is P3-4's median
of 3 x 128 tokens, so the 1.36x mixes the two. About 270 of the 8192 global positions are filled;
the decode step attends densely over the whole masked cache (no flash attention), so the step cost
is the full-cache cost.

H12 check (KV bytes per sequence from the cache shapes): 40 sliding layers x 1024 x 8 KV heads x 256
x (K, V) x 2 B = 335.5 MB, plus 8 global layers x 8192 x 1 KV head x 512 (`global_key_size`) x
(K, V) x 2 B = 134.2 MB, so 0.4375 GiB per sequence (P3-4's batch 8 peak minus load gives 0.443).
Free HBM / KV predicts int8 (15.75 - 12.04) / 0.4375 = 8.5, so 8: matches. The kernel predicts
(15.75 - 7.21) / 0.4375 = 19.5, so 19, against 16 measured (fails at 18): H12's "within one
sequence" fails for the kernel by 2 to 3 sequences. The 4.8 GiB saving and twice int8's batch hold.

Batch 8 vs batch 1: both models take about 4 ms more per step (int8 +3.94, kernel +4.44 ms). The
cache at 512 positions holds 40 x 512 x 8 x 256 x 2 x 2 B + 8 x 512 x 1 x 512 x 2 x 2 B = 176 MB
per sequence, 1.41 GB for 8, about 2.2 ms at 626 GB/s if the dense masked attention reads it
whole; the rest of the extra time is not separated. So the batch 8 ratio (1.47x) sits below the
bytes ratio.

Effective rate: int8 12.93 GB in 20.66 ms and the kernel 7.74 GB in 12.31 ms both come to about
626 GB/s (76 to 77% of 819). The bytes are HBM in use after load (the tied bf16 embedding / head
included); only the KV cache reads are left out.

## P3-0. Does g128 earn its speed cost? (`p3_0.tsv`)

Score windows 16-63, window bootstrap 95%, paired difference to the recipe:

| row | bits | KL | 95% | minus recipe [95%] |
|---|---|---|---|---|
| RTN g128 (Part 2) | 4.156 | 0.181 | [0.165, 0.200] | +0.135 [+0.123, +0.149] |
| GPTQ + Hadamard g128 (the recipe) | 4.156 | 0.0457 | [0.0400, 0.0521] | |
| RTN per channel | 4.0 | 0.360 | [0.324, 0.405] | +0.314 [+0.283, +0.355] |
| GPTQ + Hadamard per channel | 4.0 | 0.0641 | [0.0565, 0.0730] | +0.0184 [+0.0148, +0.0224] |

Rule fixed in the plan: per channel inside the recipe's interval would change the promise. It is
above it; g128 stays. Per channel through the kernel is 1.5% faster than g128 at batch 1 (12.12 vs
12.31 ms), for 40% more KL.

## P3-2. Kernel steps (`results/probe/p3_2/`, scan harness)

One change per step, each kept if it was faster; per-token sums over the 48 layers at batch 1
(scan harness, see P3-7 for why these sums understate the kernel):

| step | change | sum ms (b1) | int8 / kernel |
|---|---|---|---|
| v0 (P32 v2) | f32 converts, 1024/2048 tiles | about 29.2 | 0.80 |
| s1 (a) | magic-number unpack: bf16 bits 0x4300 + q = 128 + q, 128 folded into the zero term | 24.4 | 0.96 |
| s2 (b) | scales stored per grid step, whole-K tiles | 21.0 | 1.12 |
| s5 (c) | zero point as int8, s * (z + 128) in the kernel | 3 to 5% on some shapes, under the 8% process spread | |
| (d) | three-deep weight buffering | not supported by this Mosaic (only 1 or 2 buffers) | |

Stop rule (2) ended the steps (two in a row under the spread). Tried and dropped: transposed dot
(slower on every shape).

## P3-4. Rotation cost (`p3_4_rotation.tsv`)

Three paired rebuilds, kernel g128 with and without Part 2's online block Hadamard on the four
rotated inputs per layer: +1.10% at batch 1 (12.33 to 12.47 ms), -0.35% at batch 8. Under the 5%
bar, so no fused prologue.

## P3-6. Kernel = XLA path (`p3_6.tsv`)

Same RTN codes, full-sequence log-probs on the 64 chat windows (24,954 valid tokens), KL over the
XLA run's top 64 tokens plus a tail bucket: XLA vs its own rebuild (a second jitted graph) KL
0.00179, greedy agreement 98.71%; XLA vs kernel KL 0.00207, agreement 98.77%. Pass rule (fixed in
the plan): KL under 5% of the recipe's 0.046 and agreement at least the rebuild's. Passed.

Scope: this checks the full-sequence forward, where `w4mm` runs row chunks of 32 under `lax.map`;
the timed decode step runs the batch padded to 8 rows, the same Pallas body on a different
wrapper branch. That branch is checked against XLA only on CPU in interpret mode
(`test_kernel_per_matmul`, 3 rows padded to 8, relative error under 1%), not on the chip. The P3-1 greedy tokens disagree between kernel
and XLA from the first token (random-token prompts, near-flat logits); they are not an agreement
test. Post wording: "the full-sequence forward matches the XLA path".

## P3-5 / P3-7. Per-shape table and the harness (`results/probe/p3_5/`, `p3_7/`)

Seven shapes x {bf16, int8 pc, int4 pc, XLA g128 best-of, kernel g128 / per channel / g32,
rotation, noop} x batch {1, 8}, 3 processes, median and spread (`p3_5_summary.txt`; kernel g32 at
down missing: VMEM overflow at tn 3840). The per-token sums do not predict the whole model:

| harness | int8 sum | kernel sum | ratio | full model ratio |
|---|---|---|---|---|
| scan (stacked weights) | 23.1 | 21.0 | 1.10 | 1.68 |
| unrolled (separate arrays) | 31.5 | 20.9 | 1.51 | 1.68 |

Batch 1; `p3_7_summary.txt` has batch 8 too (scan 1.13, unrolled 1.35, full model 1.47).

Both harnesses carry a per-op floor of 0.02 to 0.04 ms (`noop`) that the model's fused step does
not pay; subtracting it does not fix the ranking either. Part 4 gate (2), additivity within 15%,
fails (brief). Speed claims in the post come from the whole model only.

## P3-8. tokamax gmm_v2 against the kernel, whole model (`results/raw/v5e-p3-8-2026-12-06/`)

Repo only, not in the post (owner, 2026-12-07). gmm_v2 is the path tpu-inference PR #4056 (head
35cfa6f, opened 2026-11-28) routes v5e int4 group-128 W4A16 to: `sharded_quantized_matmul` ->
tokamax `gmm_v2` (tokamax 0.0.18.dev20261116, the PR's pin; wheel sha256 00bf31bf...) with a
`[G, 1, N]` scale, `maybe_quantize_lhs=False` and its `_safe_calculate_tiling`; group 128 equals
v5e's MXU width, so the scale is applied after each block's matmul. Called directly on one chip
(`q/decode.py` `_gmm`, no shard_map). Same harness and protocol as P3-1 (`p3_1_decode.py`: batch 1
and 8, 256-token prompt, 128 greedy tokens, cache 512, median of 3 after a warm-up), jax 0.11.2 for
every row, one process, runtime gqv5e-p38a (2026-12-06).

| kind | what | batch 1, ms/token | batch 8, ms/token | HBM after load, GiB | linear weights, GiB |
|---|---|---:|---:|---:|---:|
| int8pc | int8 per channel, XLA | 20.65 | 24.58 | 12.04 | 10.16 |
| k128 | our w4mm kernel, int4 g128 asym (8-bit zero point) | 12.34 | 16.77 | 7.21 | 5.31 |
| gmm | gmm_v2 as tpu-inference serves it: int4 g128 symmetric, bf16 scale | 17.70 | 21.32 | 7.13 | 5.23 |
| gmmz | gmm_v2 on k128's exact asym codes + zero-point term in XLA | 18.09 | 21.65 | 7.30 | 5.39 |

Run-to-run spread under 0.04% in every row. int8pc and k128 reproduce P3-1 (20.66 / 24.60 and
12.31 / 16.75). Against int8: k128 1.67x / 1.47x, gmm 1.17x / 1.15x, gmmz 1.14x / 1.14x. gmm_v2
takes 1.43x the kernel's time per token at batch 1 (1.27x at batch 8) while reading slightly fewer
bytes (no zero point).

- Layout: gmm_v2 takes int4 `[K, N]` and a scale `[1, G, 1, N]`; symmetric only (tpu-inference
  passes `zero_point=None` and rejects asymmetric checkpoints). For gmmz the codes become `q - 8`
  (int4) and the zero point moves into one bf16 matrix `s * (z - 8)` `[G, N]`, applied as
  `blocksum(x) @ that` after the kernel: one-time conversion at load, and per step 2 bytes per block
  instead of k128's 1 plus one small XLA matmul (gmmz minus gmm: +0.39 ms at batch 1).
- Correctness (`p3_8_check.jsonl`, random weights, the 7 linear shapes, batch 1 and 8): relative L2
  error against the f32 reference of the same codes at most 0.0017 (k128), 0.0017 (gmm, against its
  symmetric codes), 0.0026 (gmmz; bf16 output rounded before the zero-point subtraction), 0.0090
  (g128x); gmmz vs g128x at most 0.0093.
- Units: runtime up 20:57 to 21:37 UTC for P3-8 (bootstrap and 12B download included), about 3.3
  units at an assumed 5 units/h; then handed to another agent's probe, which deletes it.
