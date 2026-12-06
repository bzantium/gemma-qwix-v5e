"""P2-0 script end to end on a random 6-layer Gemma 4 on CPU (prep, gptq, train blockap/lora)."""
import json, os, subprocess, sys
import pytest
pytest.importorskip("tunix")
ROOT = os.path.join(os.path.dirname(__file__), "..")


def run(*a, d):
    r = subprocess.run([sys.executable, "-m", "q.p2_0", *a, "--dir", d, "--tiny", "--n", "8", "--batch", "4"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]


def test_p2_0_tiny(tmp_path):
    d = str(tmp_path)
    run("prep", d=d)
    run("gptq", "--formats", "g:int4a/128/bf16,g:e2m1/32/e8m0ocp", d=d)
    run("train", "--method", "blockap", "--steps", "4", d=d)
    run("train", "--method", "lora", "--rank", "4", "--steps", "4", d=d)
    recs = [r for r in (json.loads(l) for l in open(os.path.join(d, "p2_0.jsonl"))) if not r.get("partial")]
    assert [r["mode"] for r in recs] == ["prep", "gptq", "train", "train"]
    g = recs[1]["gptq"]
    assert g and all(v["err_gptq_over_rtn"] < 1.0 for v in g.values()), g
    for r in recs[2:]:
        assert r["loss_last"] <= r["loss_first"] * 1.5 and r["trainable"] > 0
