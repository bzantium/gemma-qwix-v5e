# Review ledger

| id | stage | kind | sev | where | claim | verified | action | status |
|---|---|---|---|---|---|---|---|---|
| P1-1 | plan | experiment | high | body | Google's 12B QAT int4 checkpoint is the reader's realistic alternative and only had a repo row | yes (judgment) | full row in E2/E3 as E2q, qwix int4 tile 32 (its q4_0 block size); scope P1-8 declined for this reason | done (plan E2q) |
| P1-2 | plan | experiment | high | body | H3 task-score half undecidable: no 12B bf16 generation, 250 questions too few for 1 point | yes | 12B judged on NLL/KL vs layer-streamed bf16; GSM8K full 1,319 on headline rows, paired McNemar; brief H3 restated | done (brief H3, plan E2) |
| P1-3 | plan | code | high | repo | Tunix defaults (full-length local KV cache, full-sequence logits) would make H1/E3 OOM for harness reasons | yes (config.py:199, attention.py:1033) | sliding-window cache on, last-position logits, analytic KV bytes logged next to memory_stats | open (code) |
| P1-4 | plan | experiment | medium | body | H5 "same model" has no bf16 12B to compare; test on E4B bf16 vs int8, 12B vs bandwidth roofline | yes | E3 rows E4B bf16/int8; 12B int8 tokens/s vs 819 GB/s roofline | done (plan E3) |
| P1-5 | plan | experiment | medium | body | no quantized E4B row; budget counts weights only | yes | add E4B int8; max context at batch 1 and max batch at 1k prompt per row (E1, analytic + one check) | done (plan E1, E2) |
| P1-6 | plan | code | medium | repo | full reference logits do not fit (17 GB+); E0 needs a custom loader | yes (params_safetensors.py:995) | cache top-128 log-probs + logsumexp; per-layer load+quantize loader; E0 to 1.5 h | open (code) |
| P1-7 | plan | experiment | medium | body | E4 recompiles per config (3-4.5 h) and lacks an equal-bytes control | yes | fake int4 inside int8 container (checked once vs true int4); keep-k vs uniform g128 at equal bytes; E4 to 3 h | done (plan E4) |
| P1-8 | plan | scope | medium | repo | R1 QAT to KL only or park | yes | declined: P1-1 makes it a body row | dropped (P1-1) |
| P1-9 | plan | scope | high | body | E2B rows in E2/E3 change no sentence | yes | E2B only in R3 pipeline check | done (plan) |
| P1-10 | plan | scope | medium | repo | int4 g128 full eval is a side comparison | yes | g128 memory + KL; GSM8K only as the equal-bytes control in E4 | done (plan) |
| P1-11 | plan | scope | medium | repo | R2 w8a8 off the weight-only promise | yes | parked (notes.md); 1 tag only if time is left in the cap | done (parked) |
| P1-12 | plan | scope | low | repo | batch 8 and prefill need 1 tag | unverified | batch-1 decode 3 tags (body); batch 8 + prefill 1 tag (repo) | done (plan E3) |
| P1-13 | plan | experiment | medium | repo | layer-streamed reference unchecked; layers picked and scored on the same windows | yes | R4: streamed vs normal forward on E4B (top-1 100%, max abs diff); pick on 16 windows, score on the other 48 | done (plan R4, E4) |
