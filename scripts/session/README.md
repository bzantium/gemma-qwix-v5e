# scripts/session/

Session glue kept as a record of how the Part 2 runs were driven on the Colab runtime; not needed
to reproduce anything (the README's commands are). Paths inside are the runtime's (`/content/q/...`).

- `chain_p2_1.sh`, `chain_qat_kl.sh`: wait for one server to exit, then start the next (one 12B on the host at a time).
- `p2_0_queue.sh`, `p2_0_queue_lora.sh`: the P2-0 memory dry runs (journal Round 16).
- `mem_gptq.py`: GPTQ memory probe for the largest Hessian (P2-0).
- `qwix_tests.sh`: runs the upstream Qwix tests on the runtime (upstream log).
