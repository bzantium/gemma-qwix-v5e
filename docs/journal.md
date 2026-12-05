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
