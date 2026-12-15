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

## Round 2: owner feedback and plan review 2, 2026-12-05

- **Owner (via coordinator):** no Colab compute now, stop allocating; go beyond trying qwix;
  GPTQ/AWQ/RTN/QAT are baselines; three angles as a series; v5e support first; light training.
- **Ran (local CPU):** P4 Gemma 3 270M qwix PTQ; P5 API surface; P6 GPTQ/AWQ (both fail);
  P6b stopped (5 GB RSS, coordinator); P6c tiny layout (peak about 1.6 GB); P7 CPU smoke.
  Research: v5e support table (documented vs inferred), novelty check for the three angles.
- **Compute:** 0 h TPU.
- **Review:** plan round 2, three lenses, 14 gaps kept (P2-1..P2-14: 7 high, 6 medium, 1 low), 0
  refuted. Matched-bits grid, P7 per-dot parsing, baselines moved to Part 2, four formats, Part 3
  ILP baseline and seeds, Part 2 controls and distillation, int8 reference and unpacked-int4 branch.
- **Decisions:** series of 3 (formats -> Gemma failure + fix with light training -> agent search),
  Part 1 cap now, Parts 2/3 at refreshes. Local runs keep RSS under 2 GB; 270M checks need a
  bigger host.
- **Next:** Gate A (revised). Locally meanwhile: L6 (P7 fixes), L3 (format grid on small
  tensors), L4 (streamed pipeline on a tiny layout), L1 repros.

## Round 3: Part 1 experiments start, 2026-12-05

- **Gate A approved** (brief.md). Repo pushed private: github.com/bzantium/gemma-qwix-v5e.
- **Runtime:** gqv5e-c3 (TPU v5e-1, us-west4), granted 13:15 UTC after timeouts / "service
  unavailable" on c1, c2 (no runtime created for those). Host: 47 GB RAM, 24 vCPU, 226 GB disk,
  system Python 3.13 with jax 0.11.2 / libtpu 0.0.50.
- **Safeguards (colab-runtime skill), applied from creation:**
  1. Keep-alive: `get_runtime` at least every 5 min (also refreshes the proxy token into
     `.cache/colab.env`), a short `execute_code` (time, `free -g`, log tail) at least every 10 min
     in our own session with a fresh executionId; a local background timer (sleep 240) re-invokes
     the session so this continues between turns. Never stop or delete the runtime.
  2. Long jobs: `nohup setsid ... > /content/q/runs/<name>.log &` on the runtime, progress to that
     log, polled; no blocking cell over 10 min.
  3. Results off the runtime: `scripts/colab_pull.sh 90` mirrors `/content/q/runs` into
     `.cache/runs_mirror/gqv5e-c3/` every 90 s; after each experiment the raw files are copied into
     `results/raw/<run tag>/` and committed.
  4. Resumable: each experiment writes one JSON per row (config) under its run tag and skips rows
     whose file exists.
  5. Rebuild in one step: `scripts/bootstrap_runtime.sh` (venv, qwix, Tunix pin, host monitor,
     optional 12B download).
  6. Lifetime: Colab Pro sessions last at most about 12 h ("depending on availability and usage");
     earlier v5e-1 runtimes were lost unexplained at about 5.5 h. Long jobs are cut into rows of
     at most about 30 min, and no long warm-up starts within 1 h of 12 h runtime age.
- **Units:** the API shows no balance (`get_subscription` gives only the tier); estimated at 5
  units/h of runtime life from 13:15 UTC.

## Round 4: T0a done, T0b smoke, metric fix (2026-12-05, runtime gqv5e-c3)

- T0a (P3 + P7) finished in about 3 min of TPU time; raw files in `results/raw/v5e-t0a-2026-12-05/`.
  Measured: int4/uint4/float4_e2m1fn take 0.50 B/elem in HBM (packed), fp8 1.0 B/elem; s8xs8 350 TOPS
  and s4xs4 350 TOPS (no extra int4 speed), fp8xfp8 171 to 185 TFLOPs (bf16 rate), bf16 178 TFLOPs.
  Decode shape (M=8, 8 distinct 8192x8192 weights): bf16 1.67 ms, int8 0.95, int4 0.65, fp8 1.07.
- 12B download: 23 GB in about 4 min. Host load of the 12B through the Tunix safetensors loader: 634 s,
  bound by the runtime disk (about 45 MB/s on first read; the page cache holds the whole model after).
  So every experiment process loads once and takes configs from a queue file (`q.exp_kl --queue`).
- Smoke (`kl_smoke`, 4 WikiText windows): streamed bf16 forward NLL 6.57 / 7.49 nats on windows 0/1.
  This looked broken, so P8 ran HF transformers (torch CPU, bf16) on the same tokens: 6.594 / 7.515.
  The Tunix streamed forward matches HF within 0.025 nats: the pipeline is right, the instruction-tuned
  model is just far off-distribution on raw WikiText (int8 KL 0.17 there, int4 2.7).
- Decision: primary KL text is now chat-formatted (UltraChat-200k test_sft, MIT, seed 20261205), 64
  conversations of 512 tokens in the Gemma 4 template, scored only on assistant-reply targets (mean 395
  per window, min 134). WikiText stays a secondary column. Windows 0-15 pick, 16-63 score as planned.
- Host-RAM guard (`scripts/hostguard.sh`) now runs on the runtime and kills only `q.exp_*` jobs below
  3 GiB available.
- Compute so far: runtime up since 13:15 UTC, about 0.6 h by 13:50 (about 3 units at 5/h).

## Round 5: chat-text KL grid (no thought block), model check, framing change (2026-12-05)

- `kl_chat` (UltraChat windows without the empty thought block, raw files in
  `results/raw/v5e-t0b-2026-12-05/kl_chat_nothought/`): ref NLL 3.40 on assistant targets; noise
  floor 0 (bf16 through the same path, `rule:{}`); int8_pc KL 0.081, int8 on down_proj alone 0.055;
  4-bit 0.69 (nf4 g64) to 1.28 (int4 g64); mxfp4 lowered NLL below the reference (3.335 < 3.40). KL
  this large for int8 per channel says the text is still off-distribution, so these rows are not
  used for claims. `int4_t64@up_proj` = 0: Tunix stores gate and up as one `gate_proj` tensor, so
  "gate_proj" means both and there is no separate up_proj type.
- P9 (HF transformers, torch CPU): greedy chat reply "The capital of France is Paris." So the
  checkpoint and forward are fine. Found the likely cause: with thinking off, every model turn the
  model generates starts with an empty thought block (`<|channel>thought\n<channel|>`), which the
  chat template drops from history turns. `q/chat_windows.py` now puts it back; `runs/p1` reruns.
- Owner framing change (ledger O-2): Part 1 pays off in "If I could add one 4-bit format to an
  accelerator". Added P1-E4 (block x scale x element sweep, 36 configs, effective bits counted)
  and `q/grid.py` (checked against qwix on the 5 overlapping formats: relative MSE matches to 3
  digits). Trimmed P1-E2 to 2 h and P1-E3 to 1.5 h (MATH-500 and long context move to Part 2).
- `q/serve.py`: one process per runtime, all tasks (kl, wiki, mmlu) in one streamed pass, queue
  lines "config | tasks", effective bits recorded per config.
- Compute: runtime up since 13:15 UTC; at 14:20 about 1.1 h (about 5.5 units).

## Round 6: serve harness fixes (2026-12-05)

- First `runs/p1` server: HBM out of memory on the bf16 reference. All 22 MMLU groups (694,528
  padded tokens, about 5.3 GB bf16) stayed on device, doubled while each layer rebuilt the list,
  next to the 2 GB embedding table. Fix: groups stream in chunks of at most 196,608 tokens,
  activations are updated in place, and MMLU is reduced to letter logits right after each chunk.
  Each extra chunk costs one more weight stream (about 10 s).
- The per-config logic moved to `q/serve_core.py`, which the server reloads when the file changes,
  so evaluation fixes no longer cost a 9 to 11 minute host load. Lines without a reference yet
  are skipped with a message.
- Found while reading the counts: the old `q.exp_kl` cached its jitted transforms by (parent key,
  shape). gate_proj and up_proj share both, so in its per-type rows "gate_proj" also quantized
  up_proj and "up_proj" quantized nothing. Those rows (journal Round 5) were never used for claims.
  `serve_core` keys by linear type. Linear parameters by type (all 48 layers): gate, up, down
  2.83 B each, q 0.88 B, o 0.88 B, kv 0.63 B, k (global k=v layers) 0.016 B.

## Round 7: frozen KL text, first anchors, sweep running (2026-12-05)

- bf16-only acceptance of the thought-block chat text (P1-E6, plan check finding 4): ref NLL on
  assistant targets 1.55 (was 3.40 without the block), top-128 mass 0.999. Frozen from here.
  int8 per channel KL 0.0031 (WikiText 0.317 on the same weights: the off-distribution text
  inflates KL about 100x, so WikiText stays a secondary column only).
- MMLU-Pro scope (owner question via coordinator): the fixed 2,500-item stratified subset
  (`data/mmlu_pro_2500.json`, seed 20261205, proportional per category), zero-shot log-prob of the
  answer letter, never all 12,032. In the sweep every config is scored on KL/NLL (and WikiText);
  MMLU-Pro runs only on the anchors (bf16, int8, named formats) and the frontier configs picked on
  KL windows 0-15. MMLU adds about 90 s per config (about 105 to 150 s with it, about 18 s
  without for int4), so skipping it on the roughly 40 other sweep configs saves about 1 h of TPU.
  Planned MMLU rows: 5 done (bf16, int8, MXFP4, NVFP4-like, int4 g128 asym) plus about 4 to 6
  frontier configs.
- Anchors so far: MMLU-Pro bf16 57.9%, int8 57.6%, MXFP4 (OCP) 52.8% (KL 0.159), NVFP4-like 56.7%
  (KL 0.084), int4 g128 asym 51.9% (KL 0.174).
- Slow quantizer: nearest-codebook lookups (E2M1, NF4) gathered from a small table at every weight;
  on TPU this made E2M1 configs about 2 min and NF4 longer than 5 min, against 18 s for int4. Now a
  sum of compares at the midpoints (identical output on the CPU check), picked up by the server's
  hot reload at the next config.

## Round 8: sweep results, scale-mantissa sweep, scale cost on v5e (2026-12-05)

- P1-E4 (43 configs + 27 scale-mantissa configs, KL on frozen chat text, 48 score windows, raw in
  `results/raw/v5e-p1-2026-12-05/`, tables in `results/p1/`):
  - H4(b): E4M3 block scales beat E8M0 at the same block in all 9 element x block slices (paired
    bootstrap CIs exclude 0). E2M1 block 32: 0.100 vs 0.160.
  - H4(a) as written is half right: halving the block and paying with an E4M3 scale beats a bf16
    scale on twice the block in all 9 matched-bits slices; halving with an E8M0 scale loses to it
    in all 9. The block-size gain needs scale precision.
  - Scale mantissa (m1, m2 = 1, 2 mantissa bits with a free exponent; E8M0 = 0, E4M3 ~ 3): monotone
    in every slice; one bit recovers about 30 to 60% of the E8M0-to-E4M3 gap, two bits about 70 to
    85%; m3 matches E4M3 (implementation check).
  - Elements: NF4 < E2M1 < int4 (symmetric) in KL everywhere; the frontier is NF4 with E4M3 scales
    (0.124 at 4.06 bits to 0.071 at 4.5). Asymmetric int4 helps int4 a lot (g128: 0.181 vs 0.261).
    MXFP4 with OCP rounding 0.165, with the fair E8M0 search 0.160 (rounding rule matters little).
    Hadamard + int4 g64: 0.171 vs 0.200.
  - MMLU-Pro (11 rows): bf16 57.9, int8 57.6, NVFP4-like 56.7, NF4/16/bf16 56.0, NF4/16/e4m3 55.6,
    NF4/64/bf16 55.5, NF4/32/e4m3 55.4, NF4/128/e4m3 53.9, MXFP4 52.8, int4 g128 asym 51.9. The
    4-bit rows sit within about 2 points of each other (not resolved by 2,500 items, as planned);
    letter-KL follows the KL order more closely.
  - Per-type sensitivity (int4 g64 on one type): down 0.047, kv 0.038, o 0.031, gate 0.023, up
    0.022, k (global k=v, 0.13% of linear params) 0.013, q 0.012. For Part 2: k_einsum costs as
    much as all of q at 1/56 of the parameters.
- P1-E5 (XLA level, M=8 decode, 8192x8192 int4, `results/raw/v5e-p10-2026-12-05/`): bf16 0.214
  ms/weight; per-channel int4 0.084; per-block dequant before the dot 0.49 (XLA writes the bf16
  weight: slower than bf16); scales applied after a per-block batched dot 0.127 (block 32) and
  0.162 (block 128). Power-of-two vs bf16 scales: no measurable difference at this level.
- Incidents: NF4 quantizer gather slowness (Round 7) cost one restart (about 11 min); server RSS
  grew to 40 GB over about 50 configs (watch for the next run).
- Compute: runtime up since 13:15 UTC; at 16:10 about 2.9 h (about 14.5 units of the ~90 cap).

## Round 9: Phase 2 review round 1 and follow-up runs (2026-12-05)

Independent results review (12 findings). Follow-ups run on gqv5e-c3 (server restart 16:08, queue
`runs/p1/queue.txt`, 16 lines, about 9 min of TPU after the 11 min load), then P1-E5 rerun:

- F1 (mantissa fractions misstated): ran m0 at blocks 16/32/64. m0 is worse than E8M0 everywhere
  because round-to-nearest with clip factors <= 1 never gets the round-up candidate, so E8M0 (fair
  search) is the 0-bit baseline. Share of the E8M0 -> E4M3 KL gap closed (`results/p1/p1_mantissa.tsv`):
  1 mantissa bit int4 0.69-0.77, E2M1 0.24-0.44, NF4 0.28-0.63; 2 bits int4 0.93-1.02, E2M1
  0.77-0.86, NF4 0.62-0.69. m3 within 0.006 of E4M3, so the uncounted per-tensor fp32 factor does
  not drive the E4M3 result (F10). The Round 8 "30-60% / 70-85%" line is wrong; superseded.
- F2/F3 (scale cost): P1-E5 v3 with 3 runs x 20 calls (`results/raw/v5e-p10-2026-12-05/p10/`):
  bf16 0.211, int4 per-channel 0.083, block 32 scaled after the batched dot 0.125 (bf16 scale) /
  0.120 (power of two), block 128 0.162 / 0.158 ms per 8192x8192 weight; run spread <= 0.004 ms.
  Block-32 scales give back about a third of int4's saving over bf16 (0.042 of 0.128 ms), and block
  128 more than block 32, so the cost is how XLA compiles the per-block reduction, not scale bytes.
  Power-of-two scales are 3-4% faster here, though the pow2 path still multiplies in f32: XLA does
  not exploit the shift. int4 per-channel runs at about 406 GB/s, half of the 819 GB/s HBM peak.
- F4: OCP vs searched E8M0 exponent: small on E2M1 (+0.005, CI excludes 0), large on int4 (+0.080).
- F5/F8 (MMLU): two more rows (e2m1/32/e4m3 54.7%, e2m1/128/e4m3 54.0%); 13 MMLU rows in all.
  Paired (`results/p1/p1_mmlu_pairs.tsv`): MXFP4 -> NVFP4-like +3.84 pt (2.24 to 5.44) splits into
  scale format at 4.25 bits +1.84 (0.29 to 3.39) and block 32 -> 16 +2.00 (0.77 to 3.23). NF4 vs E2M1
  is not resolved on MMLU at any block (-1.04 to +0.72): the NF4 lead is a KL result.
- F6: wording, the extra bits pay off with E4M3 scales (E8M0 still improves with smaller blocks).
- F7 (16th level control): int4f (uniform levels -7..8, NF4's layout) with E4M3: 0.227 / 0.182 /
  0.153 / 0.129 at blocks 128/64/32/16 vs symmetric int4 0.259 / 0.199 / 0.165 / 0.122; NF4
  0.124 / 0.105 / 0.084 / 0.071. The 16th level helps int4 at large blocks but explains little of
  NF4's lead: the level shape matters.
- F9: the front is now drawn over real formats only (m<k> and int4f excluded).
- F11: WikiText windows do start with BOS (`q/wiki_windows.py`), and the HF parity run matched
  (6.594 vs 6.570, Round 4): off-distribution text for the -it model, not a bug. Column kept in the
  repo only.
- F12: k vs q sensitivity statistically equal; parameter share 0.144%.
- P1-E6 (`results/p1/p1_rank.tsv`): Spearman chat KL vs WikiText KL 0.915 (68 4-bit configs), vs
  MMLU letter-KL 0.955 and vs MMLU error 0.918 (11 4-bit rows). Chat KL is a sound ranking metric.
- Compute: runtime up since 13:15 UTC; at 16:40 about 3.4 h (about 17 units). TPU idle, runtime kept.

## Round 10: Phase 2 review round 2 and last follow-ups (2026-12-05)

Second independent review (7 findings; no missing experiment that changes a headline). Fixes:

- F1 (high): the m<k> scales lacked the round-up candidate, so their fractions compared a weaker
  search with E8M0. New u<k> scales (`q/grid.py`): m<k> candidates plus rounding up on the k-bit
  grid; u0 reproduces E8M0 (block 32: 0.2286 / 0.1606 / 0.1308 vs 0.2286 / 0.1604 / 0.1308). 30
  configs (`results/p1/p1_mantissa.tsv`, share of the E8M0 -> E4M3 gap): 1 bit int4 0.69-0.73,
  E2M1 0.33-0.38, NF4 0.37-0.51; 2 bits int4 0.93-1.03, E2M1 0.79-0.95, NF4 0.69-0.81; 3 bits
  0.92-1.15 (matches E4M3). Element dependence holds under the fair search. Supersedes Round 9's
  fractions. Figure `docs/figures/p1_mantissa.png` (block 16).
- F2: Spearman chat KL vs MMLU error over 11 4-bit rows 0.92, joint bootstrap (windows and items)
  95% interval 0.70 to 0.96 (`p1_rank.tsv`). Post says "coarse ranking".
- F3: P1-E5 v4 with a 2-byte exponent control (`results/raw/v5e-p10-2026-12-05/p10/`): block 32
  after-dot bf16 scale 0.121, power of two 1 byte 0.119, 2 bytes 0.120; block 128 0.161 / 0.159 /
  0.160 ms. All within 2%: no measurable power-of-two advantage in XLA. v4 is the run quoted (bf16
  0.209, per-channel int4 0.085, dequantize-then-dot 0.492); runs across processes differ by up to
  3% (v3 0.211 / 0.083 / 0.125).
- F4: element ranking stated for bf16, E4M3 and E8M0 scales (24 paired CIs exclude 0); int4f
  closes 14-24% at blocks 32-128, none at 16.
- F5: block-128 same-block E4M3 vs E8M0 added to `p1_slices.tsv` (all three exclude 0).
- F6: the MMLU scale comparison is labelled "MXFP4 rule vs E4M3".
- F7: block 16 decode cost not measured; the closing section says the block-16 case rests on
  quality only.
- Phase 2 closed (2 rounds). Compute: runtime up since 13:15 UTC; at 17:05 about 3.85 h (about 19
  units). TPU idle, runtime kept alive.

## Round 11: Phase 3 draft and Gate B prep (2026-12-05)

- Draft: blog repo branch `post/gemma4-4bit-formats` (local commits only, not pushed),
  `_posts/2026-12-12-gemma4-4bit-formats.md`, figures `p1_frontier`, `p1_mantissa`, cover
  candidates in `docs/figures/cover/` (A rulers on blueprint chosen as the draft cover; B levels on
  indigo, C strip on ink kept).
- Revision: claim checker (13 findings, all fixed or softened: lever wording, WikiText event order,
  MMLU row count, conditions on the 2.5x, partial-sum path, OCP rule label, fp32 factor note) and
  three fresh readers on the post text with images (no local Jekyll on WSL; rendered preview pending).
  Reader 3 reads straight through after the frontier caption fix.
- Repo: README and docs/results.md written for Part 1.
- Compute: runtime up since 13:15 UTC; at 17:15 about 4.0 h (about 20 units of the ~90 cap). TPU
  idle since 17:00; runtime kept alive.

## Round 12: runtime released (2026-12-05)

- Owner approved stopping the runtime. Before release, results were checked against the local mirror:
  kl 123, mmlu 25, wiki 71 files, identical to `results/raw/v5e-p1-2026-12-05/`; p10 v1-v4 in
  `results/raw/v5e-p10-2026-12-05/`. When I went to delete gqv5e-c3, `list_runtimes` was already
  empty: Colab had reclaimed it after keep-alive stopped (last token expired 18:13 UTC). Nothing
  else to delete.
- Units, Part 1: runtime life 13:15 to at most about 18:15 UTC, so 4.0 to 5.0 h, about 20 to 25
  units of the ~90 cap (estimated at 5 units/h; the API shows no balance). Active TPU work ended
  17:00.

## Round 13: AI cover plates (2026-12-06)

Owner asked for an AI-image version of cover C (two kitchen scales). Model gemini-nano-banana-2.1
(a Gemini image model), key from GEMINI_API_KEY in the environment, 2K 16:9, budget USD 0.50.
Prices as read from the Gemini API pricing page on 2026-12-05 (input 1.50, text/thinking 7.50, image 30 USD per 1M tokens).

| call | variant | image tok | text+thinking tok | USD |
|---|---|---:|---:|---:|
| 1 | kraft paper | 1680 | 1550 | 0.0623 |
| 2 | walnut bench | 1680 | 660 | 0.0556 |
| 3 | terracotta linen | 1680 | 1202 | 0.0597 |
| total | | | | **0.1776** |

Per-call records: docs/figures/cover/ai/ledger.jsonl. The plates have blank dials and a generic
tile; analysis/cover_ai_composite.py draws the meaning on top (dials: doublings only vs eight per
doubling, same needle value 2.8; both tiles the same 8 x 4 pattern) as a multiplicative ink layer.
Dial and tile positions were measured by hand on each plate.

## Round 14: Part 2 Gate A refresh (2026-12-06)

- Owner approved Part 2 scope 1 (trace where and why int4 g128 and MXFP4 break, cause-targeted
  fix vs keep-k and Hadamard at equal bytes, QAT/RTN/GPTQ/AWQ baselines) and compute A (one
  training method, MATH-500 dropped, cap 70 units of about 75 remaining).
- brief.md gets a Part 2 section (promise, structure, H5-H8, equal bytes, training, cap); plan.md
  P2-0..P2-7 replace the old P2-* row; ledger P2-8, P2-12, P2-13 closed by the refresh.
- Plan review P4 (method, promise, scope): 14 findings, all confirmed and acted on (ledger
  P4-1..P4-14). Biggest changes: H5 measured in bytes with a random control (per byte, Part 1's E5
  points at attention, not down_proj); H6 interventional; H7 on KL with AWQ as a contender and an
  equal knob budget; H8 on int4 g128 against QAT re-quantized to g128; P2-3 merged; cost section
  to the repo. Estimate about 11.3 h (57 units), cap 70.
- Next: Gate A refresh message to the coordinator; then L1 (qwix GPTQ bf16 and AWQ NNX fixes,
  local) and P2-0 on a runtime once confirmed.
- Owner (2026-12-06): Part 2 adds P2-6 (a) decode-time cost of the fixes
  on v5e and (b) one HBM-resident run of the final model (HBM, tokens/s, profiler trace), within
  the 70-unit cap (estimate now about 12.3 h, 62 units). No upstream PR: fork PR and review only.

## Round 15: Part 2 starts (2026-12-06)

- Part 2 Gate A approved as written (brief). Owner quotes in brief, plan and journal replaced by
  neutral paraphrases; the same scrub runs over the history at the go-public rewrite.
- Next: L1 (qwix GPTQ on bf16 weights, AWQ into an NNX model; local, fork branch, light memory),
  then P2-0 and the first runtime session.
- L1 decision: qwix's GPTQ/AWQ work on whole models (calibration hooks; AWQ loads only into Linen)
  and GPTQ has no synthetic qtypes, while this harness streams one layer at a time and needs MXFP4.
  Both algorithms are per layer, so they are written in `q/gptq_awq.py` on the q/grid.py formats
  (same per-block scale rule as RTN; E4M3's per-tensor factor from the whole tensor). Checks
  (`tests/test_gptq_awq.py`, CPU, 9 pass, peak RSS about 0.8 GB): identity Hessian reproduces RTN
  exactly for int4, int4a, MXFP4 and NVFP4-like; GPTQ beats RTN on output error with correlated,
  outlier-heavy inputs; matches qwix gptq_core (int4, group 32, float32) within 15% of its output
  error; AWQ is never worse than RTN on its own calibration set. This also removes the
  synthetic-qtype gap (ledger P2-4): GPTQ on MXFP4 becomes possible.
- qwix bf16 GPTQ bug reproduced on upstream main (904b4e9): `Invalid dtype for swap` (bf16 ref,
  float32 value). Fork bzantium/qwix branch fix-gptq-bf16: run in float32, cast the scale back, a
  test. Fork PR and review next; no upstream PR without the owner.
- Local memory rule tightened: an unbounded run of qwix's full gptq_core test file reached about
  5 GB RSS on the WSL host (killed by hand). From here every local Python run goes through
  `scripts/capped.sh` (systemd user scope, MemoryMax 2G, no swap; refuses to start under 2500 MB
  MemAvailable; checked: a 3 GB allocation is killed with 137). Broad test suites run on the Colab
  host. Fork PR review (bzantium/qwix#1) addressed: scale rounded to the weight dtype before the
  error compensation, upcast only, the bf16 test checks output loss (bf16 269.5, f32 271.6, RTN
  363.0); QEP's float32 scale noted as pre-existing.
- Series becomes 4 parts (owner, relayed by the coordinator): a new Part 3, a Pallas fused 4-bit
  dequant-matmul kernel for decode on v5e (int4 g128 and NVFP4-like storage; side rows W8A8/W4A8
  prefill and speculative decoding with the 12B assistant draft), approved in principle, with its
  own Gate A after Part 2 wraps; agent search moves to Part 4. Recorded in brief.md and plan.md.
  The QAT-to-NVFP4 transfer check is parked in notes.md.
- Colab balance at the start of Part 2 compute (owner, relayed by the coordinator, 2026-12-06):
  84.17 units available (our estimate was about 75). Part 2 cap stays 70 units; Part 3's cap is set
  at its own Gate A from what remains. Part 2 accounting starts from 84.17.
- Arc review decisions (owner-approved, relayed by the coordinator), recorded in brief.md (Series
  arc) and plan.md: through-line "on a chip without FP4, the scale decides both quality and cost";
  no forward references beyond the next part or part counts in published text; P2-6 moves to
  Part 3 as its baseline (P3-0); P2-2b and stacked GPTQ repo-only; Part 3 targets int4 g128,
  NVFP4-like and the Part 2 fix paths and closes with a vLLM TPU section (survey now, zero units);
  Part 4 minimizes measured decode latency under a KL budget. Prefill W8A8/W4A8 and speculative
  decoding parked in notes.md.

## Round 16: first Part 2 session, P2-0 (2026-12-06, runtime gqv5e-p2a3)

- **Runtime:** gqv5e-p2a3 (TPU v5e-1, us-west4), requested from 00:29 UTC (timeouts and "service
  unavailable" on p2a1 and p2a2, nothing created), granted 00:51 UTC. Driven with the keepalive
  rules from creation (get_runtime within 5 min, execute_code within 10 min, a 4.5 min local timer),
  results mirrored every 90 s. Bootstrap done 00:57 (venv, 12B in the HF cache).
- **qwix fork:** the full `tests/contrib/gptq_core_test.py` passes on the host CPU at branch
  fix-gptq-bf16 (5 passed, 538 s, about 5.4 GB RSS: too big for the local cap, hence here).
- **P2-0** (`q/p2_0.py`, raw in `results/raw/v5e-p2-0-2026-12-06/`), slice = layers 4 (sliding)
  and 5 (first global), 16 KL pick windows (8,090 tokens), int4 g128 asym and MXFP4:
  - Host load of the 12B 542 s. Hessian capture 0.008 to 0.010 s per 1k tokens per layer.
  - GPTQ first run: out of HBM, 55.5 GB of temporaries. A compile-only probe
    (`scripts/mem_gptq.py`) put it in the inverse-Hessian step: XLA's Cholesky and triangular
    solve on TPU need about 16 K x K float32 temporaries (1.08 GB at K = 4096, 54.8 GB at
    K = 15360, down_proj). Fix: that step runs on the host CPU for K > 4096 (XLA CPU calls LAPACK;
    11.3 s for down_proj, 2.2 s for the global attn_vec at K = 8192), computed once per tensor and
    reused across formats. The GPTQ sweep itself stays on the TPU: 0.01 to 0.27 s per tensor.
    Peak HBM 12.3 GB.
  - The GPTQ / RTN error ratios here (0.005 to 0.09, H-weighted) are in-sample with fewer tokens
    than input channels (rank-deficient H) and say nothing about quality; P2-1 uses 128 x 2048 C4
    tokens and scores held-out KL.
  - Block-AP (all slice linears trained in float32 through an STE fake quantizer, Adam): 466 M
    trainable, peak 11.5 GB of 15.75, 0.168 s per step at 4 x 512 tokens, 0.224 s at 8 x 512.
  - LoRA r16 on the RTN slice: first run stalled (29.6 s per step, 18 GB host RSS): the jitted step
    closed over the frozen weights, which XLA embedded as about 0.9 GB of constants. Passed as an
    argument: 2.7 M trainable, peak 2.0 GB, 0.054 s per step at 4 x 512, 0.101 s at 8 x 512.
  - The queue printed rc=0 for failed steps (`$(date)` reset `$?`); fixed.
- **Training method for P2-5: Block-AP.** It fits a 2-layer block with 4 GB to spare, and its
  result is a plain int4 g128 model with no adapters, which keeps Part 2's premise (format fixed).
  LoRA stays the fallback (2 GB, 3x faster per step). The 12-step losses (Block-AP 79.9 -> 35.3,
  LoRA 79.9 -> 56.5) use different learning rates and are not a quality comparison.
- **Re-derived P2-1:** per layer, GPTQ for both formats is about 15 s on 262k calibration tokens
  (capture about 2.6 s, inverse Hessians about 14 s on the host, sweeps under 1 s), so both GPTQ
  models take about 12 min plus streaming; the P2-1 estimate of 1.5 h holds.
- QAT checkpoint: MMLU-Pro only (KL needs the base model's reference, run later in the P2-1 pass)
  on the Part 1 server, raw, re-quantized to int4 g128 asym, and int4 g32 (repo row): started 01:35.
- **QAT column (MMLU-Pro, 2,500 items)**, `google/gemma-4-12B-it-qat-q4_0-unquantized` on the Part 1
  server (`results/raw/v5e-p2-1-qat-2026-12-06/`): QAT weights as stored (bf16) 57.04; re-quantized
  to int4 g128 asym (RTN, the Part 1 rule) 55.08; int4 g32 symmetric (repo row) 56.00. Against the
  base model: bf16 57.88, base RTN int4 g128 asym 51.92 (Part 1). In this run "ref" is the QAT
  checkpoint itself, so its letter_kl and agree_with_ref are relative to QAT bf16, not the base;
  paired tests against the base use the saved predictions. KL for QAT needs the base reference
  and runs in a later pass. First try failed on startup: the QAT repo ships `chat_template.jinja`
  separately and the download filter skipped it (fixed).
- P2-1 server started 01:56 by `scripts/chain_p2_1.sh` (queue `scripts/p2_1_queue.txt`).
- **Stale KL windows caught at 02:13.** The P2-1 ref row gave NLL 3.399, the Round 5 value for the
  windows *without* the empty thought block, not the frozen Part 1 value (1.55). Cause: the local
  mirror skipped re-downloading `kl_windows/windows.npy` after it was regenerated on the remote,
  because the new file had the same size (same shape), so the upload tar carried the old windows.
  Regenerated on the runtime with `q.chat_windows` (64 x 512, first window shows the thought block),
  confirmed all 64 windows differ from the uploaded copy. Fixes: the server reloads the KL windows
  in place when `OUT/kl_windows/RELOAD` exists (old KL outputs move to `kl_stale/`, the KL reference
  is recomputed), the RTN rows and the RTN-store row are requeued KL-only, and the mirror now
  refetches when the remote file is newer. MMLU-Pro rows are unaffected (ref 57.88, RTN int4 g128
  51.92 and MXFP4 52.84, matching Part 1). The KL numbers in `kl_stale/` are not used.
- Window reload worked (02:16): ref NLL 1.5496, top-128 mass 0.999, matching Part 1. The store
  path reproduced the on-the-fly RTN row exactly (KL 1.15584 both, on the stale windows). Gate for
  recording GPTQ/AWQ: the requeued RTN int4 g128 row must reproduce Part 1's all-window kl_mean
  0.17352 (`results.md` 0.181 is the score-window mean, pick windows 0-15 excluded).
- **Run 1 server OOM-killed (about 02:30)** in the GPTQ int4 g128 build after layer 40: the 24 GB
  host model, the in-RAM store (int8 codes, about 1 byte per weight) and the GPTQ host temporaries
  (inverse Hessians, stats) passed 47 GB; no traceback (SIGKILL). The RTN store had fit (6 GB left).
  Fix: `ptq.build(store_dir=...)` writes the codes to `.npy` and memory-maps them back (page cache,
  reclaimable); the server removes `OUT/store_tmp` after each ptq line. Tiny test: disk store equals
  the RAM store exactly. Run 2 started 02:33 with the same queue, the RTN gate rows first; run-1
  outputs moved to `p2_1/run1/` (only the reloaded ref KL there is on the right windows).
  Cost of the loss: about 25 min of runtime (host load plus 11 min of GPTQ).
- **RTN gate passed (run 2, 02:50):** int4 g128 asym KL 0.17352, NLL 1.65693, MMLU-Pro 51.92,
  identical to Part 1 to the last printed digit. GPTQ/AWQ rows from this run can be recorded.
- **GPTQ int4 g128 asym (run 2, 03:13):** KL 0.0816 (RTN 0.1735, so 0.47x), NLL 1.528 (below
  the bf16 ref's 1.550; noted, to check: C4-calibrated GPTQ lowering NLL on assistant tokens),
  MMLU-Pro 55.04 (RTN 51.92, QAT re-quantized to the same format 55.08), letter KL 0.515,
  agreement with ref 0.769. Build 774 s.
- Host memory in run 2: server RssAnon 36 GB at the start of the second GPTQ build (base model
  about 24 GB), about 6 GB more than during the first. Added gc + malloc_trim at reload and after
  each line, with a log of RssAnon and live CPU arrays, to find what is held.
- **GPTQ NLL below bf16: overlap ruled out, gain is broad.** (coordinator check, 03:20)
  - Sources are disjoint by construction: calibration is C4 `en/c4-validation.00000-of-00008`
    (128 x 2048, seed 0), KL windows are UltraChat `test_sft` (64 x 512), MMLU-Pro is its test set.
  - Hashed 13-gram overlap (`q/overlap_check.py`, `p2_1/overlap_check.json`): token 13-grams,
    calibration vs KL windows: 1 hit in 1 window out of about 32k n-grams; lowercased word
    13-grams: 0 hits against the KL windows, 0 of 2,500 MMLU-Pro items (question plus options).
  - Per-window NLL delta, GPTQ minus bf16: mean -0.021, median -0.020, 45 of 64 windows below
    the reference; the 5 most negative windows carry 33% of the negative total, and without them
    the mean is still -0.012. RTN: +0.107, 2 of 64 below.
  - Reading: NLL here scores text the model did not write (UltraChat replies come from another
    model), so a perturbation can lower it while moving the model away from bf16; KL to the bf16
    model is the fidelity metric and stays the headline (0.0816, half of RTN). Untested
    hypothesis for the direction: GPTQ calibrated on web text nudges predictions toward generic
    continuations that fit third-party chat text slightly better. Not a claim for the post.
- **GPTQ MXFP4 (run 2, 03:32):** KL 0.0963 (RTN 0.1589, so 0.61x), NLL 1.504, MMLU-Pro 54.88
  (RTN 52.84), letter KL 0.503, agreement 0.775. Build 779 s. So GPTQ narrows the gap: int4 g128
  goes from worse than MXFP4 under RTN (0.174 vs 0.159) to better under GPTQ (0.082 vs 0.096).
  Its eval stream took 613 s against 187 s for the int4 row: the memory-mapped codes were read
  back from disk under page-cache pressure (timing only, not a quality issue).
- malloc_trim at reload brought the server's RssAnon from about 36 GB to 29.3 GB, live CPU
  arrays 0: the growth was freed-but-unreturned heap, not a leak.
- 03:37 the app stopped this agent (not the owner); runtime and server kept running, keepalive and
  mirror re-armed at 03:38.
- **AWQ int4 g128 (run 2, 03:47):** KL 0.0932 (GPTQ 0.0816, RTN 0.1735), NLL 1.610, MMLU-Pro
  55.60 (GPTQ 55.04; difference within noise until the paired test), letter KL 0.521, agreement
  0.773. Build 287 s. RssAnon after the line 29.2 GB, flat. Eval stream 526 s (disk-backed codes;
  P2-5/H7 store lines should pack codes to 4 bits in RAM instead, about 6 GB).

## Round 17: P2-1, RTN vs GPTQ vs AWQ (2026-12-06)

Raw: `results/raw/v5e-p2-1-2026-12-06/` (run 2; KL windows sha256 recorded, equal on the runtime).
Tables: `results/p2/p2_1_rows.tsv`, `results/p2/p2_1_mmlu_pairs.tsv` (`scripts/analyze_p2_1.py`).
Calibration C4 128 x 2048, sequential (quantized-prefix inputs), clip search on, same formats as
Part 1.

| format | method | KL all | KL score [95%] | MMLU-Pro |
|---|---|---:|---:|---:|
| int4 g128 asym | RTN | 0.174 | 0.181 [0.165, 0.200] | 51.92 |
| int4 g128 asym | GPTQ | 0.082 | 0.085 [0.075, 0.095] | 55.04 |
| int4 g128 asym | AWQ | 0.093 | 0.097 [0.085, 0.112] | 55.60 |
| MXFP4 | RTN | 0.159 | 0.165 [0.148, 0.186] | 52.84 |
| MXFP4 | GPTQ | 0.096 | 0.099 [0.088, 0.111] | 54.88 |
| MXFP4 | AWQ | 0.134 | 0.139 [0.124, 0.158] | 56.04 |
| bf16 | | | | 57.88 |

- Both methods resolve on MMLU-Pro against RTN (paired, 95%): int4 GPTQ +3.1 [1.5, 4.7], AWQ
  +3.7 [2.1, 5.3]; MXFP4 GPTQ +2.0 [0.6, 3.5], AWQ +3.2 [1.5, 4.9]. GPTQ vs AWQ is not resolved
  in either format (+0.6 and +1.2, intervals cross 0). GPTQ still sits about 3 points below bf16
  (int4 2.8 [1.5, 4.2], MXFP4 3.0 [1.6, 4.4]).
- On KL, GPTQ halves int4's RTN error (0.47x) and cuts MXFP4's by 0.61x; AWQ helps int4 (0.54x)
  much more than MXFP4 (0.84x). So the format ranking flips: under RTN MXFP4 is ahead (0.159 vs
  0.174), under GPTQ int4 g128 is ahead (0.082 vs 0.096, intervals touch), but MMLU-Pro does not
  separate the two formats under either method (-0.2 and +0.4 points).
- KL and MMLU-Pro disagree on AWQ + MXFP4 (KL only 0.84x of RTN, MMLU-Pro the highest 4-bit
  row): MMLU-Pro is a letter-choice task, KL scores whole next-token distributions on chat text;
  letter KL (0.500) is in line with the other GPTQ/AWQ rows. Read as: AWQ preserves the
  answer-letter decision but not the full distribution in MXFP4. KL stays primary.
- Units at 04:05: runtime up since 00:51, about 3.2 h, about 16 units at 5 units/h.

## Round 18: P2-2, H5 localization and H6 cause (2026-12-06)

Tables: `results/p2/p2_2_restore.tsv`, `p2_2_cause.tsv`, `p2_2_types.tsv` (`scripts/analyze_p2_2.py`).
KL on score windows 16-63; recovery = share of the RTN KL removed; byte share = share of linear
parameters restored to bf16.

- **H5 (restore the top tensors by local error per parameter; true if recovery >= 3x the byte
  share and outside the random control):**
  - int4 g128: 2.3% restored recovers 14.2% (6.2x), 5.2% recovers 17.3% (3.3x). Random at
    matched share, 3 seeds: 0.15x to 1.1x. **True at both shares.**
  - MXFP4: 2.3% recovers 7.1% (3.1x), 5.0% recovers 13.3% (2.6x); random 0.3x to 1.5x. **True at
    2% (barely), false at 5%.** Overall: localized for int4, weakly for MXFP4.
  - Whole-type rows beat the error-ranked selection at the same bytes: all kv (k=v global
    included, 5.9%) recovers 37% for int4 (6.3x) and 25% for MXFP4 (4.3x); all o (attn_vec, 8.1%)
    22% / 20% (2.7x / 2.4x); all down (26%) 27% / 21% (1.0x / 0.8x). The H5 prediction on types
    holds (attention projections carry the loss per byte, down_proj does not), but ranking single
    tensors by local error picks worse than "all kv": local error per parameter overweights a few
    tensors (layer 0 kv/q/down/gate, global layers 5/41/47 q and k) and underweights o, whose
    local error share is small (0.3x its parameter share) while restoring it recovers 2.7x.
  - Local error share per type, int4 (MXFP4 alike): q 36% of error from 8% of parameters (4.5x),
    kv 29% from 5.8% (5.0x), global k 3.5x, down 0.7x, gate/up/o about 0.3x. q has no whole-type
    restore row; add one to H7's keep arms.
- **H6 (cause, equal parameters):** share of local error removed, all 288 tensors per format:
  - int4 g128: (a) top 1% input channels kept 56%, (b) same count in the top-max blocks 11%;
    (a) wins on 287 of 288 tensors.
  - MXFP4: (a) 53%, (c) exact block scale 41%, (b) 15%; (a) wins on 175, (c) on 113, (b) on 0.
  - Same picture on the top 10 and top 5% tensors. **Prediction confirmed: activation outliers
    for int4 g128; activation outliers then scale rounding for MXFP4; weight outliers last.**
    The top tensors' inputs have max/median channel magnitude up to 884 to 3,473 (median over all
    tensors 44).
  - Not run: the Spearman check of local error vs single-layer KL (repo item; the type rows above
    already show local error misranks o).

## Round 19: P2-4 (H7) design and prediction, written before the runs (2026-12-06, about 04:13 UTC)

- **Cause from H6:** activation outliers (input channels with large mean |x|) on nearly every
  tensor, both formats; scale rounding second for MXFP4.
- **Targeted fix, and how it differs from AWQ:** keep the weight rows of the top f input channels
  (by calibration mean |x|, per tensor) exactly in bf16, and compute the grid's block scales without
  them (`ptq:rtn+orow<f>`). AWQ instead rescales all channels by act^alpha and keeps every weight
  on the grid. The targeted fix costs bytes: f x (16 - 4.16) bits per weight (about +0.12 bits at
  f = 1%); row indices not counted. On the chip it is a dense 4-bit matmul plus a thin bf16 one.
  Flagged set = all tensors (H6: the cause wins on 287 of 288 int4 tensors, 175 + 113 of 288 for
  MXFP4).
- **Arms, both formats, same knob budget (3 settings at most), picked on windows 0-15, scored on
  16-63:**
  - targeted: f in {0.5%, 1%, 2%};
  - Hadamard: block Hadamard on the input axis (largest power of two dividing K, at most 1024:
    256 for K = 3840, 1024 otherwise), W_eff = H Q(H^T W); exact simulation because activations
    stay bf16; knob: all tensors vs the flagged attention inputs (q, kv, global k);
  - AWQ: the P2-1 rows (alpha grid of 20 inside);
  - keep-k curve: whole tensors in bf16 by local error (P2-2 top 2% / 5% rows) and whole types
    (P2-2 kv, o, down rows plus a new all-q row), interpolated at the targeted arm's bits.
- **Stacked rows, int4 only:** Hadamard + GPTQ (Hessian rotated, R^T H R) and targeted + GPTQ at
  the f picked on windows 0-15 (kept rows exact inside GPTQ, so they absorb earlier rows'
  compensation).
- **Reference gap (H7 also needs at least half of it closed):** score-window KL of the family
  reference rows from Part 1: NVFP4-like 0.0854 for MXFP4 (RTN 0.1654), int4 g16 E4M3 0.1217 for
  int4 g128 asym (RTN 0.1808).
- **Prediction (journaled first):** for int4 g128, targeted (f = 1%) first, Hadamard (all) close
  behind, then AWQ, then keep-k; for MXFP4, Hadamard first (rotation also evens out the
  block maxima that E8M0 rounds badly), targeted second, AWQ third, keep-k last. So I expect H7 as
  stated (targeted beats every generic arm) to hold for int4 and fail for MXFP4. Half-gap rule: I
  expect the int4 targeted row to close it (gap 0.059) and the MXFP4 targeted row not to (gap
  0.080).
- Cost: about 12 lines of 3 to 4 min and one GPTQ line of about 15 min; about 1 h, 5 units.
- 04:43 six H7 lines (int4 orow 2%, all five MXFP4 ptq arms) failed at layer 0 with a TPU program
  OOM (14.3 GB reserved for the 4-bit decode): the unpack interleaved nibbles through a trailing
  axis of 2, which the TPU pads to 128 lanes. Fixed (halves packing, select instead of a gather)
  and requeued. 04:59 `ptq:gptq+had` int4 came out NaN (KL and NLL); the same arm with and
  without the 4-bit store is finite on the tiny model, so the cause is specific to the 12B run;
  under investigation, the row is not used.
- **05:05 precision fix.** The NaN came from the rotated Hessian: on the TPU an f32 matmul runs
  in bf16 passes by default, and the rotated 15360 x 15360 Hessian lost positive definiteness.
  The same default touched every f32 matmul in the builds: capture Hessians (x^T x), GPTQ updates,
  AWQ losses, rotations. The bf16 model forward is unaffected (bf16 inputs). `ptq.build` now runs
  under `jax.default_matmul_precision("highest")`. Rows built before (P2-1 GPTQ and AWQ, both
  formats; the RTN + Hadamard rows) are rerun; RTN rows and RTN + bf16-row rows use no f32
  matmul that matters (only mean |x|), so they stand. Old raw files stay in
  `results/raw/v5e-p2-1-2026-12-06/`; the reruns go to a new raw dir.
- **Part 1 audit for the precision default (coordinator ask, 05:15):** every number in the Part 1
  post comes from elementwise code (grid fake quant, clip search by MSE, E8M0/E4M3/mantissa
  scale rounding, `q/grid.py`) and from bf16 matmuls (model forward, logits computed in bf16 and
  cast to f32 as Gemma does, then log-softmax/logsumexp as reductions). No f32 matmul, no Hessian.
  The one exception is the repo-only row `int4_t64_had` (`q/formats.py` rotates with an f32
  matmul): all-window KL 0.1658 in Part 1, rerun queued with full precision; not in the post.
- Held until the corrected GPTQ rows are in: any comparison of the bf16-row arm with GPTQ.
- 05:40 precision scope narrowed: the global "highest" also slowed the calibration forward
  (about 4 s -> 12-17 s per layer) and made its numerics differ from evaluation. Now only the
  quantization math runs at full precision (capture x^T x with an explicit HIGHEST matmul;
  inverse Hessians, GPTQ, AWQ, rotations inside a `default_matmul_precision("highest")` block);
  the forward stays at the default as in evaluation. Lines built 05:05-05:40 (MXFP4 had@flagged,
  orow 0.005) had a full-precision forward too; their quantization math is the same.
- Hadamard check on synthetic weights: the rotation is correct (heavy-tailed weights: weight MSE
  drops 3.6x for int4 g128, 1.7x for MXFP4), and with outlier *inputs* it changes the output error
  by under 6%: a weight-only rotation does not touch the activation-outlier cause H6 found.
- Part 1 `int4_t64_had` with a full-precision rotation (06:01): all-window KL 0.1652 vs 0.1658
  at the default precision; NLL 1.6102 vs 1.6062. Negligible; the repo row stands (note added
  to its provenance at the Part 1 repo refresh).
- 06:02 the 05:07 reruns were all skipped: `run_line` skips a config whose result file exists.
  Old files moved to `p2_1/lowprec/` (copied to `results/raw/v5e-p2-4-lowprec-2026-12-06/`),
  queued again at 06:05, plus MXFP4 Hadamard-flagged.
- **06:20 run-2 server OOM-killed** in the MXFP4 + Hadamard rerun build (layer 40+): host RSS had
  crept from 29 GB to 34 GB across lines (compiled programs of FORMATS rows and keep lines), plus
  the 4-bit store (0.5 B per weight) and f32 block scales (0.125 B per weight at block 32).
  Run 3 started 06:24: block scales stored as bf16 (exact for bf16, E8M0 and E4M3 scales; checked
  per tensor, falls back to f32), `jax.clear_caches()` between lines, `MALLOC_ARENA_MAX=2`. Queue
  `scripts/p2_1_queue.txt` (run-2 queue kept as `p2_1_queue_run2.txt`): the full-precision GPTQ and
  AWQ reruns first, then MXFP4 Hadamard, GPTQ + Hadamard, the stacked targeted fix + GPTQ at f = 1%,
  and MMLU-Pro on the f = 1% targeted rows. Existing result files are skipped, the ref comes from
  disk. Cost of the loss: host reload (about 12 min) and one MXFP4 build.

## Round 20: P2-5 (H8) design and stop rule, written before the run (2026-12-06, about 08:20 UTC)

- **Start row:** the best int4 g128 asym PTQ row at equal bits (4.156), picked on windows 0-15:
  GPTQ (pick-window KL 0.0730; AWQ 0.0843; RTN 0.1516), from the full-precision rerun. The
  bf16-row arms add bits (4.215 to 4.394) and are not candidates for an equal-bytes start.
- **Method:** Block-AP (`q/blockap.py`, option `+bap` of the `q/ptq.py` build, line
  `ptq:gptq+bap:g:int4a/128/bf16`). Per layer, after GPTQ: the layer's linears W (start: GPTQ
  weights) and block scales S (start: GPTQ scales) train through a straight-through int4 asym
  quantizer; each (block, column) keeps the fixed 16-level window that holds its GPTQ codes and 0,
  so the result is a plain int4 g128 asym model at 4.156 bits in the same store. Student input: the
  stream through the already-trained layers; target: the bf16 layer on the bf16 stream
  (OmniQuant/EfficientQAT style). Loss: output MSE over all tokens. Adam, lr 2e-5 (W) and 1e-4 (S),
  batch one 2,048-token window. Data: the C4 calibration windows (128 x 2048, disjoint from both
  eval sets, overlap check of Round 17).
- **Stop rule (per layer, the deviation from the plan's model-level rule):** the plan said "halt
  when KL on windows 0-15 is flat for N steps"; a model-level KL check costs a full streamed pass
  (about 2 min) and the training is block by block, so the rule moves to the block: the last
  eighth of the calibration windows (16 of 128) is held out; held-out loss before training and
  every half epoch (56 steps); stop after 2 checks in a row without a 0.5% relative improvement,
  at most 4 epochs (448 steps); keep the best check (the GPTQ start if none beats it). The
  windows 0-15 then decide at model level: the trained row replaces GPTQ as the H8 row only if its
  pick-window KL is lower; scored on 16-63.
- **H8 target:** the gap between this start row and Google's QAT checkpoint re-quantized to int4
  g128 asym (KL row queued after P2-4, against the base reference). If the QAT row is not better
  than GPTQ on the score windows, H8 is restated against the bf16 gap (brief). MMLU-Pro must not
  drop (paired difference, false if the trained row loses more than a quarter of the gap closed).
- **Prediction:** the held-out block loss drops 10 to 30% on most layers, model KL drops by a
  quarter to a half (0.087 -> 0.05 to 0.065 on 16-63); MMLU-Pro within noise of GPTQ.
- **Cost:** GPTQ about 20 s per layer plus training about 20 to 40 s per layer: about 50 min with
  the host load; about 5 units. One run, no learning-rate sweep (the knob budget is spent on the
  start-row pick).

## Round 21: run-3 results and the 08:28 server loss (2026-12-06)

- **Full-precision GPTQ/AWQ reruns** (all-window KL / MMLU-Pro; run-2 low-precision values in
  brackets): GPTQ int4 g128 0.0832 / 55.16 (0.0816 / 55.04); GPTQ MXFP4 0.0989 / 54.60
  (0.0963 / 54.88); AWQ int4 g128 0.0947 / 56.72 (0.0932 / 55.60); AWQ MXFP4 0.1217 / 54.24
  (0.1340 / 56.04). The bf16-pass default moved GPTQ by under 0.003 KL; AWQ MXFP4 moved most.
  These rows replace the run-2 rows in every table.
- MXFP4 Hadamard at full precision: all tensors 0.2605 (low precision 0.261), q/kv/k only 0.2170;
  both worse than MXFP4 RTN (0.1589).
- **08:28 the run-3 server was OOM-killed, my error:** I started the P2-7 PyTorch job on the
  runtime host (about 6 GB RSS: the 270M in float32 plus the whole C4 shard in memory) while the
  server was at the peak of the GPTQ + Hadamard build (host available memory 4 GB). Lost: about
  8 min of that build. The QAT KL chain started on the server's exit as designed; the P2-1 server
  restarts after it (`chain_p2_1.sh`, log `serve.log`, the run-3 log kept as `serve_run3.log`);
  finished lines are skipped. Rule from now on: no side job on the runtime host while a 12B
  server is up; P2-7 runs after the queue.

## Round 22: GPTQ + Hadamard, and the H8 start row (2026-12-06, about 09:20 UTC, before the new runs)

- **QAT checkpoint KL** (against the base reference, `results/raw/.../p2_1_qatkl`): QAT weights as
  stored 0.0264 all windows (score 0.0266); re-quantized to int4 g128 asym (RTN) 0.0712 (score
  0.0737); int4 g32 (4.5 bits) 0.0382 (score 0.0390). The QAT g128 row beats GPTQ (score 0.0866),
  so H8 keeps its stated form (gap to the QAT g128 row).
- **GPTQ + Hadamard, int4 g128 (stacked row, 4.156 bits):** all-window KL 0.0438, pick 0.0381,
  score 0.0457, NLL 1.5347. Half of GPTQ's KL (score 0.0866), below every bf16-row arm (best
  0.0634 at 4.39 bits) and below the QAT g128 row (0.0737). The rotation alone does nothing under
  RTN (0.165 vs 0.174) but helps GPTQ a lot: rotated, the Hessian spreads the outlier channels'
  weight over a whole 1024 (or 256) block, so the per-column error GPTQ compensates is no longer
  concentrated where H6 found the cause. This is QuaRot/QuIP-style incoherence, not a fix aimed at
  the cause. Its decode cost (an online rotation of the activations, or folding into the previous
  layer where the structure allows) belongs to Part 3's P3-0.
- **H8 start row changes before any Block-AP run:** Round 20 picked GPTQ as the best equal-bits
  PTQ row on windows 0-15 because GPTQ + Hadamard was not in yet. By the same rule the start row
  is now GPTQ + Hadamard (pick 0.0381 vs 0.0730). `q/blockap.py` now trains in the rotated space
  (the student applies the same block Hadamard as the store). Queue: the GPTQ Block-AP line stays
  (the Round 20 design, now a secondary row), then MMLU-Pro on GPTQ + Hadamard and the
  `ptq:gptq+had+bap` line (KL and MMLU-Pro). The H8 gap is measured from the GPTQ + Hadamard
  start row to the QAT g128 row; since the start row already beats QAT g128 (score 0.0457 vs
  0.0737), the brief's branch applies: H8 is restated against the bf16 gap (close at least half of
  the start row's score KL), and the post says QAT did not transfer to group-128 scales as well as
  a rotation plus GPTQ did. Prediction: Block-AP closes a quarter of it at most (0.046 -> 0.035 to
  0.040), less than on the GPTQ row, because the rotated start leaves less structured error.
- **H7 at the stacked level is pending** the targeted + GPTQ row (f = 1%). If it does not beat
  GPTQ + Hadamard, the H7 headline ("knowing the cause beats a generic fix") holds only under RTN
  and fails once GPTQ is in the stack; that is an owner question (a headline claim), raised with
  the coordinator when the row lands.
- Rule amendment (coordinator check, 09:18): next to a 12B server, only tiny CPU-only tests under
  1 GB RSS, and only through `scripts/guarded_test.sh` (kills the side job when host MemAvailable
  drops under 6 GB). The +had Block-AP tests ran that way (RSS 0.5 GB, 10 passed).
- **Targeted + GPTQ (f = 1%), 09:33:** all-window KL 0.0532, pick 0.0477, score 0.0550, 4.274
  bits, MMLU-Pro 55.52. Against GPTQ + Hadamard (score 0.0457 at 4.156 bits): +0.0093, paired
  window-bootstrap 95% interval [0.0062, 0.0134]. The generic rotation wins in the stack, at fewer
  bits. H7 holds under RTN and fails once GPTQ is stacked; raised with the coordinator as an owner
  question (options: keep the question and change the answer, recommended; narrow H7 to RTN;
  change the promise). The draft follows the recommended option until the owner decides.

## Round 23: MXFP4 decision rule for the Part 2 story, written before the run (2026-12-06, about 09:45 UTC)

- **Owner decision (relayed by the coordinator):** the story is picked by the MXFP4 rows. Queue
  `ptq:gptq+had:g:e2m1/32/e8m0ocp | kl,mmlu` (approved, about 20 min, 2 units); I add
  `ptq:gptq+orow0.01:g:e2m1/32/e8m0ocp | kl` (the stacked targeted row at the same f as int4,
  about 25 min, 2 units, within the cap) so the MXFP4 comparison mirrors the int4 one.
- **Rule, fixed now:** the MXFP4 targeted candidates are RTN + bf16 rows at f = 0.5%, 1%, 2% and
  GPTQ + bf16 rows at f = 1%. The best one is the lowest KL on windows 0-15. Score-window
  (16-63) difference d = KL(GPTQ + Hadamard) - KL(best targeted), paired window bootstrap
  (2,000 resamples, the shared resample of `scripts/analyze_p2_4.py`), 95% interval.
  - interval entirely below 0 (rotation + GPTQ better): story **A**, "the diagnosis explains why
    rotation works": rotation + GPTQ is the best equal-bits recipe in both formats.
  - otherwise (targeted better, or not resolved): story **D**, "same cause, opposite cure by
    format": int4 g128's best is rotation + GPTQ, MXFP4's best is the targeted fix, and the
    diagnosis picks the cure. The mechanism is stated only as far as the data shows (H6 for
    MXFP4: activation outliers plus E8M0 scale rounding; 32-element blocks with power-of-two
    scales; the RTN Hadamard rows already lose to MXFP4 RTN), with a check added if needed.
  - Bits are reported next to every row (rotation 4.25, targeted 4.31 to 4.49 bits); the rule
    does not trade bits, as for int4.
- Prediction: D. The MXFP4 Hadamard rows under RTN are worse than RTN (0.2605, 0.2170 vs
  0.1589), which says rotation hurts the E8M0 grid itself, and GPTQ may not undo that.
- **Part 3 direction (owner, for the later redesign):** broaden from rotation's decode cost to
  "int4 on v5e: real decode speed and memory, and how much the Part 2 best recipe gives back",
  with the rotation cost as one section. Recorded here; brief and plan change at the Part 3 refresh.
- **Series plan, owner decisions (relayed 2026-12-06, about 09:50 UTC; plan.md changes at the Part 3
  refresh):** vLLM is out of Parts 3 and 4 entirely (no serving paragraph). Part 4 keeps its
  design (agent vs greedy vs ILP vs random under a KL budget) with a gate at the end of Part 3: a
  clear per-precision decode-latency spread on v5e keeps measured latency as the objective; a
  small spread switches the objective to memory (fit the 12B in v5e-1's 16 GB HBM, maximize
  context length or batch under the KL budget), same comparison structure. No action until Part 2
  is done.
- **Run 4 ended early (09:49):** the server reads the queue into a list and stops at STOP, so the
  lines I inserted before STOP while it ran (MXFP4 story lines, GPTQ + Hadamard MMLU, the +had
  Block-AP line) were never read; run 3 had no STOP when lines were added, so it did not show.
  Fixed: `q/serve.py` takes one line at a time and re-reads the file. The GPTQ Block-AP line failed
  at its first training step with a TPU program OOM (2.8 GB needed, 2.0 GB free): the bf16 input
  stream and the teacher outputs (2 GB each) sat in HBM next to the student stream. Fixed: both
  live on the host as numpy and one 2,048-token window goes to the device per step; the best
  parameters are copied to the host. Run 5 queue: MXFP4 story lines, GPTQ + Hadamard MMLU, the
  +had Block-AP line (H8 primary), then the GPTQ Block-AP line (secondary). P2-7 runs while no
  12B server is up.

## Round 24: P2-7 (L2) PyTorch reference check (2026-12-06, 09:54 UTC, runtime host CPU, no 12B server up)

- `q/p2_7.py` on `unsloth/gemma-3-270m-it` (sha 23cf460f, an ungated copy of Google's 270M; the
  google repo needs a token), 64 C4 windows x 512 tokens, layers 0, 8, 17, all 7 linear types (21
  tensors), int4 g128 asym, clip search off on our side (the references have none). Raw:
  `results/raw/v5e-p2-7-2026-12-06/l2.json` (the 500 MB `l2_ref.npz` with W, H and the reference
  outputs stays on the runtime).
- **GPTQ:** our output error tr(E H E^T) / tr(W H W^T) equals the reference port with our
  quantizer rule (block min..max, bf16 scale) to 3 to 4 significant digits on all 21 tensors;
  99.91% to 100% of codes identical. Against the reference as published (range includes 0, fp32
  scale) the error differs by about 1% either way. GPTQ is 4 to 6 times below RTN on every tensor.
- **AWQ:** the ratio picked by our search equals the llm-awq port in 11 of 12 groups (17/o_proj:
  0.30 vs 0.35 with our quantizer rule, 0.30 with the published rule); loss curves agree within
  2% for most groups, up to 7.7% (8/down_proj), where both curves are flat near the minimum. Our
  loss is the per-linear output error; llm-awq scores the module output, a stated difference.
- Verdict: the qwix-based GPTQ is a faithful GPTQ; AWQ's search matches up to rounding noise.

## Round 25: MXFP4 story rule verdict, story A (2026-12-06, about 11:05 UTC)

- **GPTQ + Hadamard, MXFP4 (4.25 bits):** all-window KL 0.0717, pick 0.0645, score 0.0741, NLL
  1.5154, MMLU-Pro 54.76 (against GPTQ +0.2 [-1.3, 1.6], not resolved; against RTN +1.9 [0.3, 3.5]).
- **GPTQ + targeted 1%, MXFP4 (4.367 bits):** all-window 0.0805, pick 0.0735, score 0.0828.
- **Rule (Round 23) applied:** the best targeted MXFP4 row on windows 0-15 is GPTQ + targeted 1%
  (pick 0.0735; RTN + targeted 0.5/1/2%: 0.0900/0.0875/0.0833). d = KL(GPTQ + Hadamard) -
  KL(best targeted) on windows 16-63 = -0.0087, paired 95% interval [-0.0122, -0.0053], entirely
  below 0: **story A**, "the diagnosis explains why rotation works". My prediction (D) was wrong.
  Table: `results/p2/p2_4_story.tsv` (block added to `scripts/analyze_p2_4.py`).
- Read: under RTN the rotation hurts MXFP4 (0.270 vs 0.165), so the E8M0 grid alone does not take
  rotated weights well; with GPTQ the rotation is the best MXFP4 row and passes the NVFP4-like
  reference (0.074 vs 0.0854). In both formats the order is the same: RTN alone, the targeted fix
  wins (H7 under RTN holds); stacked with GPTQ, rotation wins at fewer bits. The mechanism the post
  may state: H6 says the loss is in a few activation-outlier input channels; GPTQ compensates
  rounding error through the Hessian, which is dominated by those channels; rotating spreads them
  over the block, so the compensation has room to work. That is an inference from H6 plus the
  stacked rows, not a measured mechanism; the post says so.
- Raw copied: `results/raw/v5e-p2-4-2026-12-06/` (kl, mmlu, run-3/4 logs, queue) and the QAT KL
  rows into `results/raw/v5e-p2-1-qat-2026-12-06/kl/`. `docs/results.md` gets its Part 2 section.
- Next: review round P5 (stage experiments) now, without waiting for the Block-AP lines.

## Round 26: review P5 (stage experiments) and what it changed (2026-12-06, about 11:25 UTC)

- Ran right after the story-A verdict, as subagents (no Workflow tool): lenses method, repro, scope;
  skeptics on the high and medium findings. 11 gaps, none refuted: 1 high, 5 medium, 5 low (after
  the skeptics: idx 0 high -> medium, idx 2 medium -> low). Saved in `docs/reviews/E5/`; ledger
  P5-1..P5-11.
- **P5-1 (high, experiment, body):** story A's causal sentence is untested. Would the post change?
  Yes: with support it says the rotation works because it spreads the outlier channels GPTQ has to
  compensate; without, it says rotation + GPTQ is the empirical winner and the causal reading is
  untested. Two levels deep (surprise: rotation wins once stacked; cause: where its gain comes
  from), so allowed. New queue line `h6rot:` (`q/h6rot.py`, tiny CPU test passed on the host
  through `scripts/guarded_test.sh`): bf16 model, GPTQ fitted on the C4 calibration Hessian
  (bf16 prefix, not the build's quantized prefix), local error on the KL pick windows 0-15, layers
  1, 5, ..., 45 (4 of the 8 global layers), both formats, five variants (RTN, RTN + build
  Hadamard, RTN + 32-wide Hadamard, GPTQ, GPTQ + Hadamard). Decision rule, fixed now: the causal
  sentence stays only if the per-tensor gain log(err_gptq / err_gptq_had) has Spearman >= 0.3
  with act_max_over_median in both formats and the summed GPTQ + Hadamard local error is below
  GPTQ's; otherwise the post states the empirical result only. The 32-wide RTN row says whether
  MXFP4's RTN loss under rotation comes from mixing across its scale blocks (a repo line).
  Queued before the H8 Block-AP line; about 20 min, about 2 units.
- **P5-6 (scope):** the secondary GPTQ Block-AP line left the queue (runtime and repo); it runs only
  if the +had+bap row fails its windows 0-15 pick.
- Fixed now: q whole-type row and H5 verdict in results.md (P5-3), the post's map from end-to-end
  type rows (P5-2), Fix section restructured in brief and plan (P5-4), `scripts/analyze_p2_1_qat.py`
  (P5-5), H7 read at the smallest f with bits (P5-7), P2-2b closed and MXFP4 Block-AP parked
  (P5-8), wording fixes (P5-9..P5-11).
- Units: runtime up since 00:51, about 10.6 h, about 53 units; queue left (GPTQ + Hadamard MMLU,
  h6rot, +had+bap) about 1.5 h, about 61 units projected against the 70 cap.
- P6: only if P5 leaves an open high or medium body gap after the h6rot line; P5-1 is the only
  open one and closes on its result either way, so no P6 is planned.

## Round 27 (step: draft-review-1, setup): phase gates adopted for Part 2 (2026-12-06, about 11:40 UTC)

- Coordinator relay (owner): adopt the skills repo's phase gates (main b876a86). `docs/phase.md`
  created with `phase_check.py init ... --cycle "Part 2"`. Ticked with evidence: plan-review
  (`docs/reviews/P4/`), gate-a (brief.md "Gate A (Part 2) approved: 2026-12-06"), exp-review-1
  (today's experiments review, folder moved `docs/reviews/P5/` -> `docs/reviews/E5/`, ledger ids
  P5-* kept, alias noted in the ledger header). exp-review-2 skipped: the only open body gap
  (P5-1) closes on the h6rot line either way by the Round 26 rule.
- From here: `phase_check.py check` before each step, the step named in journal headings, draft
  reviews in `docs/reviews/D<n>/`, fresh readers in `docs/reviews/F<n>/`; post-branch is written
  into phase.md before the blog branch is created.

## Round 28 (step: draft-review-1): h6rot verdict, P5-1 closed (2026-12-06, about 11:50 UTC)

- `h6rot:` line done in 9.5 min (567 s); GPTQ + Hadamard int4 MMLU-Pro 56.40 before it (paired
  numbers in the next table refresh).
- Round 26 rule: Spearman of act_max_over_median against the GPTQ gain from rotation 0.71 (int4)
  and 0.67 (MXFP4), summed GPTQ + Hadamard local error below GPTQ's (and lower on 72 of 72 and 71
  of 72 tensors). **Holds: the causal sentence stays**, as an inference from local errors (results.md
  P2-4b). Rotation alone raises the summed rounding error (int4 0.99 -> 1.26, MXFP4 0.82 -> 1.86,
  relative) and its gain does not track the outliers (0.03, -0.42); a 32-wide rotation does no
  better, so MXFP4's RTN loss is not from crossing its scale blocks.
- No open high or medium body gap remains; exp-review-2 stays skipped. Next: Phase 3 draft
  (blog-post skill), after `phase_check.py check ... draft-review-1`. The H8 Block-AP line runs
  meanwhile; its section is drafted when it lands.

## Round 29 (step: draft-review-1, H8 check): the flat Block-AP run is not a no-op (2026-12-06, about 11:55 UTC)

- post-branch: written into docs/phase.md before `git checkout -b post/gemma4-4bit-outliers-rotation`
  (same command, before the checkout) and committed in a62ba06.
- The +had+bap run kept its start on layers 0, 8, 16 (held-out ratio exactly 1.000). Coordinator
  check, on the tiny model (`tests/test_blockap_diag.py`, CPU, guarded): gradients reach W and S
  in the rotated basis (max |grad| > 0 on every tensor; rotation blocks 128/256 applied inside the
  differentiated student), 20 steps on one window move W and S and cut that window's loss
  (20.5 -> 13.8 GPTQ, 24.2 -> 15.1 GPTQ + Hadamard). Not a no-op: in the real stop rule the held-out
  loss rises at every check (tiny: 23.8 -> 30.6 -> 36.7) and so does the training loss, so the
  start is kept and the ratio prints as exactly 1.000.
- Tiny sweep (128 windows): at the planned rates (W 2e-5, S 1e-4) held-out loss jumps 32.0 -> 48.9
  after half an epoch; S at 1e-5 or gradient accumulation of 8 windows keep it near flat. Read:
  the scale learning rate is too high for one-window Adam steps (an Adam step moves each scale by
  about the learning rate, a large fraction of a scale this small). The tiny model is random, so it
  cannot show what generalizes.
- Decision (a fix of a setup that makes the loss worse, journaled as a deviation from Round 20's
  "no learning-rate sweep"): `bapdiag:3@gptq+had+bap` trains layers 0-2 of the real model under
  six settings (W/S rates 2e-5/1e-4, 2e-5/1e-5, 2e-6/1e-5, 2e-6/1e-6, and accumulation 8 at
  2e-5/1e-4 and 2e-6/1e-5), held-out loss on the calibration holdout only (no eval windows). If one
  setting improves held-out loss on the first layers, the rotated line reruns with it (the current
  result moves aside); if none does, rotated Block-AP is a genuine zero at this budget and the GPTQ
  fallback line runs by the Round 26 rule. About 15 min, about 1.5 units.
- `q/blockap.py` now logs the held-out and training curves per layer; `ACCUM` option
  (optax.MultiSteps); `q/ptq.py` `ptq_max_layers`; `bapdiag:` line in `q/serve_core.py`; tests
  `test_blockap_diag.py`, `test_bapdiag_tiny.py` pass on the host CPU.

## Round 30 (step: draft-review-1, H8 and cover): rotated Block-AP trains on the deep layers; photoreal cover round (2026-12-06, about 12:10 UTC)

- The +had+bap build finished (1945 s). Held-out ratio per sampled layer: 1.000 on layers 0, 8, 16
  (their reconstruction loss is tiny: 6.3 on layer 16), then 0.948 (layer 24), 0.840 (32), 0.871
  (40), 0.973 (47). So rotated Block-AP is not a genuine zero: the GPTQ + Block-AP fallback line
  stays out (Round 26 rule, coordinator: run it only if rotated Block-AP is a genuine zero).
- Round 29's rerun rule is revised before bapdiag lands: bapdiag only covers layers 0-2, where the
  loss is near zero, so a setting that helps there says nothing about layers 24-40, where the
  planned setting already helps. bapdiag stays as a diagnostic of the flat early layers; the
  rotated line is not rerun. The result is the KL/MMLU pairing against GPTQ + Hadamard.
- Cover: the owner rejected the three flat candidates and asked for new physical metaphors with
  photoreal plates. Three Gemini plates (console, ice tray, zen garden), USD 0.180 in all
  (`docs/figures/cover/ai/ledger-p2.jsonl`: 0.0599, 0.0589, 0.0607). Drawn in code
  (`analysis/cover_ai_p2_composite.py`): the console's LED meters (two lit to the top, fourteen at
  the same low level) and the ice tray's even water fill in all 32 cells; the garden plate is used
  as generated (two cones, one level raked bed, checked by eye). Each with and without the message
  line (`sheet6.png`, `sheet6-msg.png`); the owner decides whether covers carry one.
- Title candidates now name GPTQ (rotation alone made both formats worse); recorded in the brief.

## Round 31 (step: draft-review-1, H8): rotated Block-AP improves its local loss and makes the model worse (2026-12-06, about 12:20 UTC)

- `ptq:gptq+had+bap:g:int4a/128/bf16`: KL 0.1489 (GPTQ + Hadamard 0.0438, so 3.4x worse), MMLU-Pro
  54.6 (GPTQ + Hadamard 56.4). Raw files copied to `results/raw/v5e-p2-4-2026-12-06/{kl,mmlu}/`.
- Per layer (stats in the KL file's `bap` list): 29 of 48 layers kept a trained copy; layers 0-19
  kept the start (their held-out loss rises at every check), layers 20-46 cut the held-out loss
  by 2-32% (layer 46: 0.678). The trained layers are exactly the ones whose block-output MSE is in
  the hundreds (127 to 738, against 1 to 60 earlier): the loss is the summed squared error of the
  residual-stream output, so large-norm layers (and likely a few huge residual dimensions, not
  measured) dominate it.
- Not a write-back bug: `tests/test_blockap_consistency.py` (tiny model, CPU, guarded on the
  runtime host; 3 passed) shows (1) with both learning rates at 0 the +bap build stores exactly the
  GPTQ + Hadamard codes and scales, (2) after training, the stored and served layer gives the same
  loss as the student Block-AP optimized, with and without the rotation.
- Read: the layer objective (summed MSE of the block output on C4 calibration windows) is not the
  model's objective; improving it on the large-norm layers moves the chat KL the wrong way. The
  stop rule only sees the local loss. This is the H8 result as specified: Block-AP on top of
  GPTQ + Hadamard hurts at this budget. The Round 26 GPTQ + Block-AP fallback is not run (the
  rotated line is not a zero; it is a loss, and the same objective would drive it).
- Open question for the coordinator (compute): one rerun with a normalized objective (per-token
  MSE divided by the teacher's per-token squared norm) is the obvious fix, about 35 min and about
  3 units, past the budget line. Not queued without a go.

## Round 32 (step: draft-review-1, H8): bapdiag says the scale learning rate, not only the objective (2026-12-06, about 12:30 UTC)

- bapdiag on layers 0-2 (`results/raw/v5e-p2-4-2026-12-06/bapdiag/bapdiag.jsonl`), held-out ratio
  of the kept copy per layer: W 2e-5 / S 1e-4 (the run's setting) 1.000, 1.000, 1.000; 2e-5 / 1e-5
  1.000, 1.000, 0.995; 2e-6 / 1e-5 1.000, 1.000, 0.994; **2e-6 / 1e-6 0.984, 0.988, 0.971**, with
  training loss falling too. The two accumulation settings ran out of TPU memory (optax.MultiSteps
  keeps a second copy of the gradients; RESOURCE_EXHAUSTED loading `jit_step`), which ended the
  server; the runtime is idle and kept alive.
- So Round 31's "the objective misleads" is not the only reading: at the run's rates the early
  layers cannot train at all, and the scale rate is what decides it. The D6 facts reviewer raised
  the same alternative from the tiny sweep. The Round 29 rule (fixed before bapdiag ran: if one
  setting improves held-out loss on the first layers, the rotated line reruns with it) points to a
  rerun at W 2e-6 / S 1e-6; Round 30 had set that rule aside on the argument that layers 0-2 say
  nothing about layers 20-46, which still holds, so the rerun decides between the two readings
  rather than being sure to help.
- Cost: server restart (host load about 12 min) plus the build (about 35 min) and eval (4 min),
  about 50 min, about 4 units, past the budget line. Asked the coordinator; not started.

## Round 33 (step: draft-review-1, done): review D6 and fixes (2026-12-06, about 12:40 UTC)

- D6 (facts, blind reader, craft, scope; skeptics on high/medium): 10 high/medium gaps, all
  confirmed; ledger D6-1..13; `docs/reviews/D6/README.md`. Fixed in the draft: title verb ("Helps"),
  the picked MXFP4 rotation row (0.226), AWQ rows and MMLU-Pro caveats, QAT caveats (drift 0.027,
  0.039 at its own grid, MMLU unresolved), NVFP4-like comparison named as RTN, Block-AP stated as
  one setting with the bapdiag evidence, shorter GPTQ engineering and NaN story. Repo: README Part 2
  reproduce (every analysis command run), p2_2_act.tsv, bapdiag table, P2-8 over 78 pairs,
  `analysis/plots_p2.py` committed (it had never been added).
- draft-review-1 ticked. Waiting on the coordinator: the Block-AP rerun (about 4 units) and the
  cover pick / message line.

## Round 34 (H8 rerun; cover pick): owner decisions (2026-12-06, about 12:40 UTC)

- Owner (relayed): cover B (the console's meter bridge twice, two meters pinned above, all sixteen
  even below), without the message line; rerun rotated Block-AP once at W 2e-6 / S 1e-6, approved
  past the budget line, whatever the outcome, no further sweeps; do not stop the runtime after.
- Started 12:39 UTC: `q/blockap.py` defaults now W 2e-6 / S 1e-6; the first run's files moved to
  `runs/p2_1/bap_lr2e-5_1e-4/` on the runtime and `results/raw/v5e-p2-4-2026-12-06/bap_lr2e-5_1e-4/`
  here; queue `bap2_queue.txt` = the one `ptq:gptq+had+bap:g:int4a/128/bf16 | kl,mmlu` line, log
  `serve_bap2.log`. Same pick/score windows; `analyze_p2_5.py` pairs both runs with GPTQ + Hadamard.

## Round 35 (H8 rerun result) (2026-12-06, about 13:40 UTC)

- Rerun at W 2e-6 / S 1e-6 (build 12:52-13:30, eval 4 min): all 48 layers kept a trained copy
  (held-out ratio 0.81-0.99, median 0.97). KL 0.0723 against GPTQ + Hadamard 0.0457: +0.027
  [+0.021, +0.033], still worse; MMLU-Pro 56.04, -0.36 [-1.56, +0.84], not resolved.
- So the learning rate explained why the first run's early layers kept their start, but not the
  harm: with every layer training and every held-out loss down, the KL to bf16 still rose. The
  objective reading (layer-output MSE on C4 is not the model's fidelity) now stands with the
  learning rate ruled out as the only cause.
- New observation: the rerun's NLL of the eval text on the score windows is 0.072 [0.059, 0.085]
  below bf16's (1.507 vs 1.578), with top-1 agreement down 0.929 -> 0.911. Measured, not
  explained; reported as an observation. `p2_5_nll.tsv`.
- Single rerun as approved; no further Block-AP lines. Runtime kept up (owner has not answered on
  stopping it); server finished its queue ("done").

## Round 36 (draft-review-2, D7): owner cut and ending (2026-12-06, about 14:00 UTC)

Owner (relayed): remove Block-AP and every training reference from the post, keep it in the repo
(H8 to `repo`, "owner cut, off the main line"), and end by leading into Part 3. Done: section,
TL;DR bullet, lesson and EfficientQAT reference removed; README lists Block-AP under what else was
tried. D7 round a (reader, facts) and round b (cut draft) acted on (docs/reviews/D7/). The facts
lens found rotation alone helps int4 RTN slightly (0.010 KL, resolved), so the title dropped "Only
With GPTQ" for "Most With GPTQ" (coordinator check). The ending cites Part 1's decode matmul timing
and asks what a kernel wins back and what the online rotation costs. Next: preview, cover-loop.

## Round 37: runtime handoff to Part 3; title pick (2026-12-06, 13:45 UTC)

- Owner (relayed): runtime gqv5e-p2a3 now belongs to Part 3. Handoff at **13:45 UTC**: Part 2's
  keepalive monitor and mirror loop stopped; nothing more runs on it from Part 2. The Part 3 agent
  holds the keepalive from here.
- Part 2 units, final: runtime life 00:51 to 13:45 UTC, 12.9 h at 5 units/h = **about 64.5
  units** against the 70 cap (the API shows no balance; estimate from runtime life as before).
  Image API for the cover: USD 0.18, separate (ledger-p2.jsonl).
- Owner title pick: "A Few Loud Channels: Why Rotation Alone Isn't Enough for 4-bit Gemma 4".

## Round 38: cover-loop (F2-F4) and repo-review R1 (2026-12-06, about 14:20 UTC)

- Rendered-page fresh readers F2, F3, F4 (loop of 3): all three remembered the promise; none read
  straight through (side checks in the GPTQ and rotation sections). Fixes in docs/reviews/F2-F4.
  Left for Gate B: k/v localization not tied to the fix; TPU angle in the motive; caveat density;
  cover vs the new title (one of three readers said it reads "rotation fixes it").
- Repo review R1 (docs/reviews/R1/): stale Part 2 TSVs regenerated (no post number changed), Part 2
  Reproduce fixed, D7 pairs scripted, README links Part 2, licenses and references, tests.
- History scrub (scheduled, tell the coordinator first): also remove the home path in 70eac7d
  (results/probe/p6_cpu_gptq_awq.log, p6c_tiny_gptq_awq.log) and the private project name in 966ba1d
  (docs/brief.md, docs/journal.md, analysis/cover_ai.py).

## Announcement drafts (Part 2, not posted; the owner approves and posts)

LinkedIn:

```
The standard fix for outliers in 4-bit models made one of my two formats worse.

I quantized Gemma 4 12B into two 4-bit formats that hardware already ships, int4 with groups of 128 and MXFP4, on a single TPU chip, and traced where the quality goes.

It goes into a few input channels whose activations are far larger than the rest; rounding error on the weights that meet them dominates everything. The textbook answer is a Hadamard rotation that spreads those channels out. On its own it barely helped one format and hurt the other.

The same rotation became the best fix in both formats once GPTQ was underneath. Why that pairing works, and what to do if you can't run GPTQ, is in the post.

The full story, the per-tensor evidence and the code to rerun it:
📝 https://bzantium.github.io/posts/gemma4-4bit-outliers-rotation/
💻 https://github.com/bzantium/gemma-qwix-v5e

#Quantization #JAX #TPU #Gemma
```

X (214 characters with the link at 23):

```
The standard outlier fix for 4-bit LLMs, a Hadamard rotation, barely helped Gemma 4 in int4 and hurt it in MXFP4.

Then GPTQ went underneath, and the same rotation won in both formats.

Why: https://bzantium.github.io/posts/gemma4-4bit-outliers-rotation/
```

## Gate B report, 2026-12-06

- Post: PR https://github.com/bzantium/bzantium.github.io/pull/84 (stacked on Part 1's #83; not
  merged). Title (owner pick): "A Few Loud Channels: Why Rotation Alone Isn't Enough for 4-bit
  Gemma 4". Date 2026-12-19 15:00 KST. PR checks pass; the review's two front-matter notes fixed.
- Repo: private, pushed; R1 fixed (docs/reviews/R1/). History scrub pending (scheduled; R1-4 adds
  two commits to it). Going public waits for the owner.
- Compute: about 64.5 of 70 units; runtime handed to Part 3 at 13:45 UTC. Image API USD 0.18.
- Reviews: D6, D7 (two rounds), F2-F4 rendered-page readers, R1.
- Left for the owner: (1) cover B vs the new title (one of three readers read the even row as
  "rotation fixes it"); (2) k/v localization stays an open question in the text; (3) caveat
  density in the GPTQ and rotation sections; (4) the site-wide author box names the employer
  (layout, not this post); (5) announcement drafts above; (6) going public and the scrub date.

## Round 39: MXFP4 GPTQ + targeted 1% MMLU-Pro (owner: fill the "not run" cell) (2026-12-06)

- Owner (relayed): fill the MXFP4 "GPTQ + exact rows, top 1%" MMLU-Pro cell; cut "GPTQ with 0.5%
  was not run" from the post (now only in results.md P2-4).
- No stored artifact on the runtime, so rebuilt: one q.serve on gqv5e-p2a3 (borrowed from Part 3),
  queue `ptq:gptq+orow0.01:g:e2m1/32/e8m0ocp | mmlu` (KL already existed), 14:08 to 14:52 UTC
  (host load 847 s with a cold cache, GPTQ about 31 s per layer, MMLU-Pro 107 s). Result 55.56
  (eff bits 4.367): vs RTN +2.72 [1.25, 4.19]; vs GPTQ + Hadamard +0.80, AWQ +1.32, GPTQ +0.96, none
  resolved. Raw: results/raw/v5e-p2-4-2026-12-06/mmlu/ptq_gptq+orow0.01_g_e2m1_32_e8m0ocp.*,
  serve_fill.log, fill_queue.txt. TSVs regenerated (freshness test passes); P2-8 now 91 pairs, range
  unchanged.
- Units: 44 min at the real burn rate (about 3.4 units/h) = about 2.5 units, while the runtime had to
  stay up anyway. Part 2 total: about 64.5 (earlier estimate at 5 units/h) + 2.5 = about 67 against
  the 70 cap. Off the runtime at 14:53 UTC; Part 3 confirmed keepalive from 14:52 UTC (session
  p3ka); Part 2's ticks stopped.
- Post: cell filled (55.56); TL;DR parenthetical now notes GPTQ plus the targeted fix scores slightly
  higher on MXFP4; the MMLU-Pro paragraph adds that its 0.8-point lead over the rotation is not
  resolved. No headline or recommendation changes (it rests on KL).

## Round 40: series revision, Parts 1 and 2 (2026-12-07)

Owner approved the coordinator's revision plan ("진행"): fewer numbers, more story, no new runs.
Part 1 revised in a worktree (~/project/bzantium.github.io-p1, PR #83), merged into Part 2 (PR #84).
Three rendered-page readers per post, notes in docs/reviews/F5/. README: int4 GPTQ MMLU-Pro typo
fixed (55.16) and headline wording matched to the post. Part 3's agent merged Part 2 up (04404df)
and was told of the later heads.

## Series dates on 3-day spacing (2026-12-07, main)

Owner asked for 3-day spacing. Part 1 stays 2026-12-12; Part 2 moves from 2026-12-19 to
2026-12-15 (blog PR #84, post file and img/posts/20261215/ renamed to match); Part 3 moves from
2026-12-26 to 2026-12-18 (PR #85, img/posts/20261218/). URLs are slug-based and unchanged. Older
entries above keep the dates as they were at the time.

## Part 2 cover round 2 (2026-12-07)

- Owner: improve Part 2's cover the way Part 3's was redone; no complaint given, so three new
  directions, the current cover (round 1 B, meter bridge) kept as the baseline. Message: a few loud
  ones carry most of the trouble. No text or numbers; no series metaphor reused (scales, meters, loom).
- Plates (analysis/cover_ai_p2r2.py, ledger docs/figures/cover/ai/ledger-p2-r2.jsonl): pond, ropes,
  paper; USD 0.1811 of the 0.50 cap. Meaning drawn in code (analysis/cover_p2r2.py): pond ripples
  as a height field that displaces the plate's reflection; ink dots and blots multiplied into the
  paper; wells all code (row lines with occlusion, shaded balls).
- Fresh readers, one per cover, three rounds. Baseline D: reads "a few outliers" at once, but the
  even lower row reads as "fixed", i.e. rotation works, against the title. Ropes (round 1): read as
  a decorative balustrade, frays found late, gone at link size; dropped for ink
  (cover-p2r2-ropes-dropped.png). Pond: "a few big disturbances swamp many small" every round, low
  confidence; small rings look stamped; at 160 px only "two swirls"; round 2's merged trains read as
  an infinity sign and "rotation taking over", so round 3 separated them again. Ink: round 2 blots
  read "outliers swamp an orderly grid"; a reader suggested channels as whole columns, so round 3
  bleeds every dot in two columns; round 3 reader read the columns as input channels unprompted, real
  ink, survives at 160 px. Wells: "a few heavy ones bend the space, the many barely matter" every
  round (about 65%), reads as gravity first; at 160 px two orange blobs.
- Sheet docs/figures/cover/sheet-p2r2.png (A pond, B ink, C wells, D current); preview
  bzantium.github.io-p3/preview-p2/ (untracked). Post cover unchanged until the owner picks.
- Owner picked B, the ink cover ("B로 진행해줘"). Refined only the ink (no new plate, image cost stays
  USD 0.1811): blot size drifts down each column with one larger and one thinner blot, each sags a
  little and dries darker at its edge, ink wicks out along paper fibres; no gap near the foot (a
  reader had read the first refinement as "!!"). Checked at 400x225 and 160x90. Final reader: "two
  columns of dots bled into vertical stripes, a few loud channels among many ordinary ones", nothing
  unnatural, stripes clear at 160 px. Set as the post cover (img/posts/20261215/cover.png, thumb
  regenerated, alt "... AI-generated photo; ink drawn in code.").
# Part 3

## Round 37: Phase 0-1 (step: plan-review, setup), 2026-12-06, about 13:45-14:05 UTC

- **Setup:** Part 3 runs in a git worktree (`~/project/gemma-qwix-v5e-p3`, branch `part3`) while
  Part 2 finishes on main. `phase_check.py init . research-post --cycle "Part 3" --new-cycle` moved
  the Part 2 gates to `docs/phase-part-2.md` on this branch only (main's `docs/phase.md` is
  untouched); the new `docs/phase.md` has cycle "Part 3".
- **Owner decisions relayed (2026-12-06):** no vLLM in Part 3; optimization journey with the fused
  Pallas kernel as the main lever and the rotation's cost as one section; NVFP4-like lookup only if
  cheap; a Part 4 gate (brief.md, series arc); Part 2's final title "A Few Loud Channels: Why
  Rotation Alone Isn't Enough for 4-bit Gemma 4".
- **Runtime:** gqv5e-p2a3 handed to Part 3 at about 13:46 UTC (owner: "runtime to Part 3");
  keepalive taken over (get_runtime about every 5 min, execute_code in session `p3ka`). Up since
  00:49 UTC. Balance about 40 units at about 13:55 UTC (owner, Colab UI); rate about 3.4 units per
  runtime hour (brief.md).
- **Ran (probes):** P31 on CPU (kernel correct in interpret mode), P32 on the runtime (about 5 min
  of TPU across three tries: try 1 failed on block-shape rules, try 2 on unaligned scale rows; both
  kept as `p32_try*.jsonl` where pulled), P33 bytes model. Results in brief.md "Part 3 probe
  results".
- **Compute:** Part 3 runtime time since handoff about 0.3 h, about 1 unit (wall time at 3.4/h).
- **Decisions:** speed runs use RTN codes of the real 12B (speed does not depend on code values),
  rotation applied online as in Part 2; correctness = kernel vs XLA path on the same weights.
  P3-v (vLLM) dropped. NVFP4-like is optional, repo only.
- **Next:** plan review P8 (stage plan), then Gate A to the coordinator.

## Round 38: plan review P8 (step: plan-review), 2026-12-06, about 14:05-14:15 UTC

- **Review:** three lenses (method, promise, scope) as subagents (no Workflow tool), skeptic checks
  in-session; 14 findings confirmed (high 4, medium 6, low 4), none refuted. `docs/reviews/P8/`,
  ledger P8-1..P8-14.
- **Ran:** P32 v2 (about 4 min of TPU) to test the two method highs: with per-step activations and
  padded XLA rows, XLA's int4 g128 is 1.8x slower than int8 at batch 1 (v1 said 5x: an unpadded
  M = 1 artifact), the first-cut kernel 1.26x slower than int8 and 1.45x faster than XLA's g128;
  the rotation still times at the per-op floor. Brief and feasibility restated.
- **Decisions:** P3-0 added (int4 per channel KL, RTN and GPTQ + Hadamard), with a stop-and-ask
  rule if per-channel matches the recipe; int4 per channel XLA joins the whole-model rows; kernel
  parameterized (block, sym/asym); H12 made testable (ring KV cache, measured free HBM and KV per
  sequence); kernel stores the zero point at 4 bits as a journey step; stop rule for the kernel
  journey; P3-3 merged into P3-4 (fused prologue only if the separate rotation op costs over 5%);
  P5 grid trimmed; NVFP4-like parked; gmm_v2 optional.
- **Coordinator (14:08):** Part 2 uses the runtime for one MMLU-Pro build/eval; Part 3 keeps only
  keepalive ticks until told it is done.
- **Compute:** Part 3 TPU work so far about 0.3 h of probes; runtime wall time since handoff about
  0.5 h, about 1.7 units at 3.4/h.
- **Next:** Gate A to the coordinator; then (after approval and the runtime back) P3-7, P3-2 (a)-(b).

## Round 39: Gate A approved (step: gate-a), 2026-12-06, about 15:00 UTC

- **Owner (relayed):** "proceed as recommended": cap 30 units; release gqv5e-p2a3 after Phase 2's
  runs (that point only; ask before any later Part 3 runtime); RTN codes + online rotation for speed,
  P3-0's per-channel GPTQ + Hadamard the only GPTQ build. Title open until Gate B. gate-a ticked.
- **Runtime:** Part 2 finishing one MXFP4 MMLU-Pro run (ETA 15:05-15:10 UTC) and sending keepalive;
  Part 3 does zero-unit prep until it says the runtime is free.
- **Next:** P3-0 code (per-channel block option in grid / GPTQ), kernel parameterization, then
  P3-7 and P3-2 on the runtime.

## Round 40: zero-unit prep after Gate A (2026-12-06, ~14:10-14:45 UTC)

- Per-channel block option (block 0) in q/grid.py, q/gptq_awq.py (GPTQ with a static per-channel
  scale fixed before the sweep), q/ptq.py packing; tests pass. P3-0 queue: scripts/p3_0_queue.txt
  (RTN and GPTQ + Hadamard per channel, KL only; Part 2's kl/ref.npz reused).
- Generalized kernel `w4mm` (q/w4kernel.py): block 128 / 32 / per channel, sym or asym, unpack via
  f32 converts or the magic-number bitcast (bf16 0x4300|q = 128 + q, 128 folded into the zero
  term). CPU interpret check results/probe/p34_kernel2_cpu.json: rel. error 0.0017 to 0.0023 in all 24 cases.
- Resident decode harness q/decode.py (QW weights routed through Tunix Einsum / nnx.Linear, bf16,
  int8/int4 per channel, XLA g128 best-of, kernel paths, online rotation, greedy fori_loop decode
  with Tunix's KV cache); tests/test_decode_tiny.py 17 pass (ring and full cache).
- scripts/analyze_p3_0.py (reproduces the recipe row 0.04572 [0.04000, 0.05214]; stop rule coded);
  results/probe/p3_2_kernel.py (P3-2 step bench, step label per row).
- Runtime: Part 2's MMLU-Pro server still up at 14:43 runtime clock; no Part 3 TPU work, 0 units.

## Round 41: Phase 2 starts, P3-2 kernel steps (2026-12-06, 14:52 UTC on)

- 14:52 UTC: Part 2 off the runtime (its agent confirmed, ticks stopped); Part 3 keepalive in
  session p3ka. Token refreshed in .cache/colab.env (not printed).
- P3-2 steps on the P32 v2 harness (results/probe/p3_2_kernel.py, runs/p3_2/p3_2.jsonl), per-token
  sum over the 48 layers at batch 1 (raw scan times; int8 per channel 23.4 ms, int4 per channel
  XLA 19.7, bf16 37.7, XLA g128 best-of 42.2 and kernel v0 about 29.2 from P32 v2):
  - s1 (a) unpack: magic-number bitcast (bf16 0x4300 | q) instead of f32 converts: 24.4 ms.
  - s2 (b) tiles: scales stored per grid step so any tk works; whole-K tiles win: 21.0 ms
    (1.11x int8 per channel; batch 8: 20.3 ms, 1.15x).
  - s3/s4 diagnostics: the dot is the wall, not HBM (notes.md); transposed dot slower.
  - s5 (c) int8 zero point with s * (z + 128) formed in the kernel (true Part 2 storage): about
    3 to 5% on some shapes, under the 8% process-to-process spread of one config;
    (d) three-deep buffering unsupported by this Mosaic. Stop rule (2) met: two steps in a row
    under the spread. Final config: magic unpack, per-shape tiles, int8 zero point.
- Final per-shape table (P3-5 kernel and XLA rows, P3-7 spread) running as 3 separate processes
  (runs/p3_5). Units since 14:52: about 1.2 (rate 3.4/h).
- Final per-shape table (runs/p3_5, 3 processes; results/probe/p3_5/p3_5_summary.txt), per-token
  sums at batch 1: bf16 37.5, int8 per channel 23.4, int4 per channel XLA 19.8, XLA g128 best-of
  42.2, kernel g128 21.3 (1.10x int8, 1.98x XLA g128), kernel per channel 20.8; batch 8: int8 23.3,
  int4 per channel XLA 16.8, kernel g128 21.0. Rotation on the 4 rotated inputs per layer (minus
  floor) 0.7 ms at batch 1. Spread across processes mostly under 10% per row (noop and tiny shapes
  up to 30 to 55%, which is why sums and not single small rows carry the story). Kernel g32 for
  down: VMEM overflow at tn 3840 (fixed in decode tiles; row missing in this table).
- P3-1 first process (15:22): int8 per channel full model at batch 1: 20.6 ms per token (48.5
  tokens/s), HBM 12.04 GiB after load. Two bugs ended the rest: one-shot prefill at batch 8 made
  XLA materialize dequantized weights (17.9 GB temporaries; prefill now runs through the decode
  step), and `nnx.merge` reused the host state's variables, so the first build's QW leaked into the
  next (`copy=True` now, test added). Rerun after P3-0.
- 15:39 UTC: P3-0 server started (runs/p3_0, Part 2's KL windows and reference copied; one 12B
  process). Units since 14:52: about 2.7.

## Round 42: P3-0 result (2026-12-06, 16:15 UTC)

- P3-0 (results/p3/p3_0.tsv; raw results/raw/v5e-p3-0-2026-12-06), score windows 16-63, window
  bootstrap 95%: RTN per channel 0.360 [0.324, 0.405]; GPTQ + Hadamard per channel 0.0641
  [0.0565, 0.0730], +0.0184 [+0.0148, +0.0224] over the recipe (GPTQ + Hadamard g128, 0.0457
  [0.0400, 0.0521]). Above the recipe's interval: g128 earns its cost, the stop-and-ask rule does
  not fire, the kernel story stands. GPTQ build 1144 s, host load 720 s.
- What it means for the result table: per channel through XLA decodes at 19.8 ms per token-sum
  (1.18x int8) for 40% more KL than the recipe; the g128 kernel gives 21.3 (1.10x) at the recipe's
  quality. Full-model numbers (P3-1 rerun, started 16:15) decide the final row.
- Units since 14:52: about 4.8 (rate 3.4/h).

## Round 43: P3-1 full model (2026-12-06, 16:15 to 16:58 UTC)

Resident decode, Gemma 4 12B text, ring KV cache, 256-token prompt, 128 greedy tokens, median of 3
runs (spread under 0.1%), RTN codes (results/raw/v5e-p3-1-2026-12-06/p3_1.jsonl):

| format | batch 1 ms/token | batch 8 ms/token | vs int8 (b1 / b8) | HBM after load |
|---|---|---|---|---|
| int8 per channel (XLA) | 20.66 | 24.60 | 1.00 / 1.00 | 12.04 GiB |
| int4 per channel (XLA) | 21.19 | 16.47 | 0.97 / 1.49 | 6.97 |
| int4 g128 asym (XLA, best path per shape) | 35.54 | 35.21 | 0.58 / 0.70 | 7.29 |
| int4 g128 asym, kernel | 12.31 | 16.75 | 1.68 / 1.47 | 7.21 |
| same + online rotation | 12.45 | 16.69 | 1.66 / 1.47 | 7.22 |
| int4 per channel, kernel | 12.12 | 16.53 | 1.70 / 1.49 | 6.98 |
| int4 g32 sym, kernel | 16.70 | 20.86 | 1.24 / 1.18 | 7.92 |

- H9 holds: Part 2's format through XLA decodes at 0.58x int8. The kernel reaches the bytes ideal
  (P33: 1.68x); int8 and the kernel both run at about 626 GB/s effective (77% of 819).
- Largest batch at 8k context: int8 8 (fails at 9), 258 tokens/s; kernel g128 16 (fails at 18),
  494 tokens/s.
- Rotation costs 1.1% at batch 1, nothing measurable at batch 8: under the 5% bar, so no fused
  prologue (P3-4 paired runs confirm next).
- The per-shape scan sums (P3-5 table) predicted only 1.10x for the kernel and 1.18x for XLA int4
  per channel: the scan harness is not additive for the kernel. Checking with an unrolled harness
  (results/probe/p3_7_unrolled.py) before the Part 4 gate reads anything from the per-shape table;
  the "dot is the wall" note in notes.md is on hold until then.
- linear_GiB in these rows counts 4-bit arrays at 1 byte (fixed in q/decode.py); HBM after load is
  the figure to use. hbm_peak is process-lifetime, not per format.
- Units since 14:52: about 7.1. P3-4/P3-6 process started 16:58.

## Round 44: P3-4 paired, P3-7 harness check, P3-6 first try (2026-12-06, 16:58 to 17:31 UTC)

- P3-4 rotation, 3 paired rebuilds (results/raw/v5e-p3-4-6-2026-12-06/p3_4_6_run1.jsonl): kernel
  g128 12.33 / 12.33 / 12.34 ms at batch 1 without rotation, 12.47 / 12.47 / 12.47 with: +1.1%;
  batch 8 16.76 to 16.71 (-0.3%). Under the 5% bar: no fused prologue. H11 holds.
- P3-7 harness check (results/probe/p3_7/p3_7.jsonl): scan vs unrolled (separate weight arrays),
  per-token sums. Scan: int8 23.1, kernel 21.0 (1.10x); unrolled: int8 31.5, kernel 20.9 (1.51x);
  minus each harness's noop floor: scan 17.4 vs 15.3, unrolled 22.2 vs 11.6. Neither harness adds
  up to the measured step (int8 20.66, kernel 12.31 ms per token with attention and the 2 GB tied
  head included). Part 4 gate result: the per-shape table is not additive within 15% for the
  kernel; per-shape microbenchmarks of small decode matmuls on v5e misrank formats. The journey
  chart in the post should use full-model steps where it can; the scan rows stay in the repo as
  "how it was measured" with this caveat. notes.md's "dot is the wall" is retracted (microbench
  artifact; in the model the kernel reads HBM at int8's rate).
- P3-6 first try: XLA path against itself after a rebuild (different jitted graph for the second
  pass): mean token KL 0.0018, greedy agreement 98.7% over 24954 tokens: the run-to-run reference.
  The kernel's full-window forward (about 1024 rows) overflowed VMEM; w4mm now splits inputs over
  128 rows into chunks (CPU test). Rerun started 17:31 with the kernel at batch 8 and 8k context
  added (int8's largest 8k batch, for an equal-batch comparison).
- Units since 14:52: about 9.1.
- 17:31 rerun: P3-6 kernel forward overflowed VMEM again at down's tiles with 128-row chunks; the
  8k batch-8 kernel row ran out of HBM because the P3-6 reference model's device state was still
  referenced (`run_topk` returned it). Fixed: 32-row chunks in a `lax.map` loop, no state returned,
  8k row first. 17:53 a first restart ran on stale files (proxy token expired 17:51, uploads failed
  silently); killed, token refreshed, files checked on the runtime, restarted 17:53:26.

## Round 45: Phase 2 runs done (2026-12-06, 18:12 UTC)

- P3-6 passes (results/p3/p3_6.tsv): kernel vs XLA dequantize path, same RTN codes, 64 chat
  windows, 24954 tokens: mean token KL 0.00207 (bar 0.0023 = 5% of the recipe's 0.046), greedy
  agreement 98.77% (bar: XLA vs its own rebuild, 98.71%). zs stays as int8 z with s * (z + 128) in
  f32 in the kernel.
- P3-4 equal batch at 8k context: kernel g128 batch 8 22.73 ms per token (352 tokens/s) vs int8
  31.02 (258): 1.36x. Largest 8k batch: int8 8, kernel 16 (494 tokens/s).
- Not run: qwix's own int4 path as a library row in P3-1 (needs qwix PTQ of the 12B on the host and
  its intercepted einsum in the decode loop; several host loads of debugging). The XLA best-of row
  stands for "the XLA path". Flagged for the experiments review. Kernel g32 for down missing from
  the per-shape table (VMEM at tn 3840).
- All Part 3 runtime files downloaded and checked (results/raw/v5e-p3-*, results/probe/p3_*).
- Compute: Part 3 on the runtime 14:52 to 18:13 UTC, about 3.35 h, about 11.4 units (rate 3.4/h)
  of the 30-unit cap. Runtime gqv5e-p2a3 not deleted by this agent: release handed back to the
  coordinator for the owner to confirm (memory rule: delete only on the user's word); keepalive
  ticks stop when this agent's turn ends, so the runtime may idle out; nothing on it is needed.
- 18:20 UTC: the coordinator deleted gqv5e-p2a3 on the owner's direct approval ("추천대로
  진행해줘" to "실험이 끝나면 런타임을 꺼도 될까요?"). Final Part 3 compute: about 11.4 of the
  30-unit cap. Any new runtime needs the owner's OK through the coordinator.
- Part 4 gate result recorded in brief.md (fails on additivity; Part 4 re-scoped at its gate; the
  owner decides what it becomes). Post speed claims use full-model numbers only.

## Round 46: exp-review-1, round E9 (2026-12-07)

- Three lenses (method, repro, scope) as independent subagents, skeptics on the high and medium
  gaps by kind: 14 findings, 13 kept, 1 refuted (docs/reviews/E9/, ledger E9-1..E9-13).
- The two high gaps: XLA int4 per channel at batch 1 was timed unpadded (E9-1), and the journey's
  step numbers are all scan-harness sums while only the final kernel ran in the whole model
  (E9-2, E9-3). Skeptics judged every experiment gap closable by an honest text fix; done: the
  row is marked unpadded with a bound (padded batch 1 at most about 16.5 ms, from the batch 8 time),
  the batch 8 framing says the kernel buys g128 quality at per-channel speed, the journey uses
  full-model endpoints and names step gains as microbenchmark sums, P3-6 is narrowed to the
  full-sequence forward, the 8k rows carry their method.
- H12 checked on CPU from the cache shapes: KV 0.4375 GiB per sequence (raw peak 0.443). int8's
  largest 8k batch matches the prediction (8); the kernel's does not (19 predicted, 16 measured,
  17 untried). The "twice int8's batch" claim holds; "within one sequence" fails for the kernel.
- No new run requested. Optional reruns, if the owner wants them at Gate B: full-model v0 / s1,
  padded int4 per channel at batch 1, decode-path agreement, retimed 8k rows (about 1.9 h TPU,
  about 6.5 units; 11.4 of 30 used). qwix's own int4 path as a library row stays not run (Round
  45); the XLA best-of row stands for "the XLA path".
- Repo fixes: results.md (P3-1 notes, H12, P3-6 scope, 1.12, 626 GB/s bytes), plan.md (all P3 rows
  closed), notes.md (two Parked threads), `results/probe/p3_7_summary.py`, p3_1_decode.py docstring.
- Next: Phase 3 draft with the blog-post skill, following the brief's structure note.

## Round 47: Phase 3 draft (2026-12-07)

- Coordinator: draft on a new blog branch stacked on Part 2's post branch, dated 2026-12-26 15:00
  KST; owner preferences: one straight-through story, no "not run" asides, fewer side comparisons,
  crowned rows say what they are best at, code-drawn cover sketches first (3 on a contact sheet).
- Blog worktree ~/project/bzantium.github.io-p3, branch post/gemma4-int4-decode-kernel from
  origin/post/gemma4-4bit-outliers-rotation (e5b2c14); draft `_posts/2026-12-26-gemma4-int4-decode-kernel.md`
  (about 2,600 prose words), commit c4253f7. Local preview http://100.64.0.2:4002 (own Jekyll on
  port 4002; the server on 4000 is not this agent's).
- Story as in the brief's E9 note: XLA baseline 0.58x int8 -> kernel design -> two changes (magic
  unpack, scales per grid step) on the per-matmul benchmark -> dead ends and the misleading
  benchmark ("MXU wall") -> the whole model at 1.68x (= bytes ratio) -> rotation 1.1% -> memory
  (8k batch 16 vs 8) -> were the blocks worth it (per channel KL 0.064 vs 0.046) -> lessons.
  No qwix row, no padded-int4pc aside, no g32 row in the body.
- Figures: analysis/plots_p3.py (p3_decode, p3_unpack); cover sketches analysis/cover_p3.py
  (A conveyor on mint, B bf16 bits on indigo, C HBM/VMEM/MXU layers on night; contact sheet
  docs/figures/cover/sheet.png); A is cover.png for now (recommendation), owner picks at Gate B.
  Previous two covers are warm brown photoreal, so all three use cool surfaces.
- Code block (magic unpack) run on CPU with jax 0.11.2; output as quoted.
- results.md gained a probes section (P33 bytes model, P32 v2 first-cut sums) so the post's 29 /
  42 / 23 ms and 12.03 / 7.15 GiB trace to results.md.
- Draft review D10 (facts, reader blind, craft, scope) launched.

## Round 48: draft review D10 and fixes (2026-12-07)

- D10 (facts, reader blind, craft, scope; skeptics by kind): 20 findings, 1 refuted (README, the
  section was already in the working tree), rest fixed (docs/reviews/D10/, ledger D10-1..17).
- Main catch: the timed kernel stores an 8-bit zero point (z8=True). The post now gives the format
  as bf16 scale + 8-bit zero point, 7.19 GiB, bytes ratio 1.67 against the measured 1.68x; the
  8-bit zero point is described as kept. results.md P33 gained the int8-z byte count.
- Other fixes: per-channel numbers tie the XLA cost to the blocks (16.47 vs 35.21 at batch 8; 21.19
  at batch 1), "fastest per shape on the benchmark" for the XLA path, harness side thread cut to one
  sentence, headings renamed, bare "best" gone, cover A redrawn (separate unpack station vs unpack
  inside compute).
- Closed (no post sentence would change, D10-10): the optional reruns listed in Round 46 (full-model
  v0 / s1, padded int4 per channel at batch 1, decode-path agreement, retimed 8k rows). Not offered
  at Gate B.
- README: Part 3 Reproduce section and What's here rows.

## Round 49: D11, F11, R12, blog PR and code review (2026-12-07)

- D11 (second draft review), F11 (three fresh readers on the rendered page), R12 (repo review):
  details in docs/reviews/D11, F11, R12 and ledger rows D11-*, F11-*, R12-*.
- Blog PR #85 (draft, stacked on #84): https://github.com/bzantium/bzantium.github.io/pull/85.
  Build and Preview workflows green; local preview on port 4002.
- /code-review medium on #85 (CR13-1..6): two nits fixed in text; future date refuted (hourly
  publish cron); link 404s and the repo anchor resolve by merge order (#83, #84, #85; part3 into
  main before publishing).
- No runtime. Part 3 compute stays at about 11.4 of 30 units.

## Gate B 2026-12-07

- Report sent to the coordinator. It covers: PR #85 and the preview, covers A/B/C (A recommended), three title candidates, rounds E9 to CR13, about 11.4 of 30 units, and the announce drafts.
- Open items: merge order (#83, #84, #85; part3 into main first), the R12-2 history rewrite, the rebase onto main after Part 2, and Part 4's fate (owner).
- Waiting on the owner's choices for title and cover, and any edits.

## Round 50: owner revision, series ends at Part 3 (2026-12-07)

- Owner approved the coordinator's plan ("진행"): no Part 4 (brief.md; Part 4 parked in notes.md).
- Post revised, no new runs. Body before/after (front matter, code, figures and further reading
  excluded): words 2524 -> 2485, numbers 295 -> 260, Part 2 references 12 (15 with subtitle and alt
  text) -> 4 (intro twice, rotation, closing), Part 1 references 1 -> 2, TL;DR bullets 5 -> 3.
  Recipe named by what it is; table row "kernel + online rotation"; closing paragraph ties the three
  posts through the scale, backward only.
- Fresh reader F12 on the rendered page: reads straight through; three fixes (F12-1..3).

## Round 51: P3-8, gmm_v2 vs the kernel (2026-12-07, repo only)

- Owner-approved ("진행") whole-model comparison against tokamax gmm_v2 as tpu-inference PR #4056
  routes v5e int4 g128 W4A16. Kinds gmm (as served, symmetric) and gmmz (our asym codes plus the
  zero-point term) in q/decode.py; per-shape check p3_8_gmm_check.py; run script results/probe/p3_8/.
- Runtime gqv5e-p38a (v5e-1, us-west4), created about 20:57 UTC, shared per the coordinator: P3-8 ran
  first (20:57 to 21:37), then handed to the qwix precision probe agent, which deletes it. About 3.3
  units (assumed 5/h). Part 3 total about 14.7 of 30.
- Batch 1 / 8 ms per token: int8pc 20.65 / 24.58, k128 12.34 / 16.77, gmm 17.70 / 21.32, gmmz
  18.09 / 21.65. Host RAM fell to 1-2 GiB available by the fourth kind (p3_1_decode holds each
  model copy until gc); finished, results pulled before the last row as a precaution.
- Runtime gqv5e-p38a deleted at 21:56 UTC by the qwix probe agent after its probe (list_runtimes empty).

## Round 52: cover round 2, code-drawn and photoreal (2026-12-07)

- Owner: A/B/C lack detail; new round in the style of Google's TPU illustrations, no text at all; then
  photoreal versions too, everything on one sheet. References and borrowed devices in
  docs/figures/cover/refs-p3.md.
- Code-drawn (analysis/cover_p3_v2.py): D isometric package with HBM stacks, a compact lane that
  unpacks at the array edge and a lane unpacked at the stack and jammed; E close-up of the lit array
  with small tiles on the rail unpacking at each row; F two identical chips, unpacked-early lane and
  dark array vs compact lane and lit array.
- Photoreal (analysis/cover_ai_p3.py plates, analysis/cover_ai_p3_composite.py): one per concept,
  D' (no second lane: the plate has one channel), E', F'. Three Gemini calls, USD 0.1777.
- Fresh readers, one per cover, two rounds (blue/gold identity fixed between them). Every reader saw
  a chip fed by memory and the lit vs dark compute; F and F' read as "same hardware, one fed and
  busy, one idle" and survive at thumbnail size; no reader decoded "unpacked only at the last step"
  without a caption (several guessed "different data sizes, maybe quantized"). No text on any cover.
- Sheet: docs/figures/cover/sheet2-p3.png (D, D', E, E', F, F' plus link cards). Post cover unchanged.

### Cover rounds 3 to 5 (2026-12-07)

- Owner picked F' and asked only for nicer tiles: analysis/cover_ai_p3_fprime.py redraws them on the
  same plate (no new call) as glass, light and ceramic slabs with contact shadows and occlusion
  (sheet3-p3.png); three fresh-reader rounds, V3 ceramic read as the most natural every time. Owner:
  the left jam still looks unnatural; left-only options queue, wedge and sparse on V3
  (sheet4-p3.png, USD 0); reader: sparse most natural, queue clearest. Owner asked for code-drawn
  versions too: analysis/cover_p3_g.py, G-L1..L3 (USD 0); reader: sparse most natural, queue clearest,
  wedge weakest.
- Owner rejected the chip-package direction as a whole and asked for three new designs. Message:
  carry it compact all the way, unpack it only at the moment of use. analysis/cover_p3r3.py:
  R1 loom (photoreal plate from analysis/cover_ai_p3r3.py, thread light and woven pattern drawn in
  code), R2 flat-pack (code-drawn isometric corridors: flat boxes become a chair only in the room,
  pre-assembled chairs fill the other corridor), R3 bloom (code-drawn minimal: seeds pass a narrow
  neck and bloom past it, full circles queue at the other neck). Two Gemini calls for loom plates,
  USD 0.1187 (ledger docs/figures/cover/ai/ledger-p3-r3.jsonl; the second plate unused). Preview:
  bzantium.github.io-p3/preview-p3/ (untracked). Post cover unchanged until the owner picks.
- Owner picked R1 loom. Only the thread was refined for link-card size (wider core, two-ply twist,
  stronger inner glow; checked at 400x225 and 160x90). Final: docs/figures/cover/cover3-loom.png,
  set as the post cover (img/posts/20261226/cover.jpg) with the alt text disclosing "AI-generated
  photo; thread and pattern drawn in code". Title (owner): "Slower Than int8: Making 4-bit Gemma 4
  Pay Off on TPU v5e". Round-3 image cost stays USD 0.1187.

## Round 53: series dates on 3-day spacing (2026-12-07)

Owner asked for 3-day spacing: Part 1 2026-12-12 (unchanged), Part 2 2026-12-15 (was 12-19),
Part 3 2026-12-18 (was 12-26). Blog: Part 2's branch renamed its post file and image folder to
2026-12-15 / img/posts/20261215/; Part 2 merged into Part 3's branch, then Part 3's post file and
folder renamed to 2026-12-18 / img/posts/20261218/ (the cover is now img/posts/20261218/cover.jpg).
URLs are slug-based and unchanged. Brief records the dates. Older entries keep the dates of the time.
