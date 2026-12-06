"""q/h6rot.py on a tiny random Gemma 4 (CPU)."""
import json, os, sys
import pytest
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from q import h6rot
from test_h5_tiny import full_ctx


def test_h6rot_rows(tmp_path):
    c, _ = full_ctx(tmp_path)
    fmts = ["g:int4a/128/bf16", "g:e2m1/32/e8m0ocp"]
    path = h6rot.stats(c, fmts, [0, 2], log=lambda m: None)
    rows = [json.loads(l) for l in open(path)]
    assert len(rows) == 2 * 6 * 2
    for r in rows:
        for k in ("rtn", "rtn_had", "rtn_had32", "gptq", "gptq_had"):
            assert r[k] > 0, (k, r)
    # resume: nothing is written twice
    h6rot.stats(c, fmts, [0, 2], log=lambda m: None)
    assert len(open(path).read().splitlines()) == len(rows)
