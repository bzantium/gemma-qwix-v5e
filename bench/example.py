"""Example workload: replace with the real one. Runs on CPU with numpy so the pipeline can be
tried end to end before any accelerator is attached.

    BENCH_OUT=results/raw/demo python bench/example.py
"""
import numpy as np

from harness import first_call, save, timeit

for n in (256, 512, 1024):
    a = np.random.default_rng(0).standard_normal((n, n), dtype=np.float32)
    step = lambda: a @ a  # noqa: E731
    sync = lambda: None  # noqa: E731  (numpy is synchronous; on a device, wait for the result)
    run = {"size": n, "dtype": "float32"}
    save(f"matmul_{n}", {"first_ms": first_call(step, sync), **timeit(step, sync)}, run)
