"""Timing and provenance for every benchmark in bench/. Framework-free: pass a ``sync`` that waits
for the device (``jax.block_until_ready`` on the output, ``torch.<device>.synchronize``, or a no-op
on CPU).

    from harness import timeit, first_call, save

    t_first = first_call(step, sync)                 # includes tracing and compilation
    t = timeit(step, sync)                           # warm latency: median, min, max over repeats
    save("e1_chain_small", {"first_ms": t_first, **t}, run={"size": "small"})

Every result file carries ``_meta``: git SHA, time, platform, Python, package versions and the env
vars that change behavior (never host names, local paths or anything that looks like a secret). ``analysis/summary.py`` turns those into ``results/env.tsv``.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import statistics
import subprocess
import time

OUT = os.environ.get("BENCH_OUT", "results/raw/local")
# Env vars recorded with every result: anything with these prefixes, plus the names in BENCH_ENV.
ENV_PREFIXES = tuple(p for p in os.environ.get("BENCH_ENV_PREFIXES", "XLA_,LIBTPU_,JAX_,TORCH_,CUDA_,NCCL_").split(",") if p)
ENV_NAMES = {"RUN_TAG", "MODE", "SEED", *filter(None, os.environ.get("BENCH_ENV", "").split(","))}
# Never recorded: values that are local paths or could hold credentials. The results go public.
SKIP = ("_HOME", "_DIR", "_PATH", "CACHE", "TOKEN", "SECRET", "KEY", "PASSWORD", "CREDENTIAL")
_PATH = re.compile(r"(?<![\w.])(?:~|/)[^\s,;:=\"']+")  # absolute or home paths inside a value


def _redact(value: str) -> str:
    """Replace paths inside an env value (XLA_FLAGS=--xla_dump_to=/home/...) with <path>."""
    return _PATH.sub("<path>", value)
PACKAGES = [p for p in os.environ.get("BENCH_PACKAGES", "jax,jaxlib,libtpu,torch,numpy").split(",") if p]


def _stats(ms: list[float]) -> dict:
    return {"ms": statistics.median(ms), "ms_min": min(ms), "ms_max": max(ms), "n": len(ms)}


def timeit(fn, sync, warmup: int = 3, iters: int = 20) -> dict:
    """Latency of one call: sync after every call. Discards ``warmup`` calls (compilation)."""
    for _ in range(warmup):
        fn()
        sync()
    ms = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        sync()
        ms.append((time.perf_counter() - t) * 1e3)
    return _stats(ms)


def timeit_pipelined(fn, sync, k: int = 20, reps: int = 5, warmup: int = 3, keep=None) -> dict:
    """Throughput: ``k`` calls back to back, one sync at the end, ms per call (median over reps).
    ``keep()`` returns something to hold until the sync, for runtimes that skip work whose result
    is dropped."""
    for _ in range(warmup):
        fn()
    sync()
    ms = []
    for _ in range(reps):
        held = []
        t = time.perf_counter()
        for _ in range(k):
            fn()
            if keep is not None:
                held.append(keep())
        sync()
        ms.append((time.perf_counter() - t) * 1e3 / k)
        del held
    return {**_stats(ms), "k": k}


def first_call(fn, sync) -> float:
    """Wall time of the first call in ms (tracing and compilation included). Run it in a fresh
    process, before any other call of the same shapes."""
    t = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - t) * 1e3


def _git_sha() -> str:
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()  # fmt: skip
        return (sha + ("-dirty" if dirty else "")) or "unknown"
    except Exception:
        return "unknown"


def meta(extra: dict | None = None) -> dict:
    """Provenance stored next to every result."""
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    env = {k: _redact(v) for k, v in sorted(os.environ.items())
           if (k.startswith(ENV_PREFIXES) or k in ENV_NAMES) and not any(s in k for s in SKIP)}
    # The platform, not the host name: host names and paths are private and the results go public.
    m = {"git_sha": _git_sha(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         "platform": f"{platform.system()}-{platform.machine()}", "python": platform.python_version(),
         "versions": versions, "env": env}  # fmt: skip
    m.update(extra or {})
    return m


def save(name: str, data: dict, run: dict | None = None) -> str:
    """Write ``OUT/<name>.json`` with the data, the run's settings (``run``) and ``_meta``."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump({**data, "_run": run or {}, "_meta": meta()}, f, indent=1)
    print("saved", path)
    return path


def failed(name: str, error: BaseException | str, run: dict | None = None) -> str:
    """Record a run that failed, so dead ends stay in the results with their reason."""
    return save(name, {"failed": True, "error": str(error)[:2000]}, run)
