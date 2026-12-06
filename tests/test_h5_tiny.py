"""q/h5.py and keep: lines on a tiny random Gemma 4 (CPU)."""
import json, os, sys, types
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from tunix.sft import utils as su
from q import h5, serve_core
from test_ptq_tiny import ctx


def full_ctx(tmp):
    c = ctx()
    w = np.asarray(jax.random.randint(jax.random.key(7), (16, 24), 1, 512), np.int32)
    c["inputs"] = {"kl": {"groups": [(w, w != 0)]}}
    c["tok"] = types.SimpleNamespace(pad_token_id=0)
    c["args"] = types.SimpleNamespace(out=str(tmp))
    c["jtr"] = {}
    return c, w


def test_stats_select_keep(tmp_path):
    c, w = full_ctx(tmp_path)
    fmts = ["g:int4a/128/bf16", "g:e2m1/32/e8m0ocp"]
    path = h5.stats(c, fmts, log=lambda m: None)
    rows = [json.loads(l) for l in open(path)]
    assert len(rows) == 6 * 6 * 2 and all(r["err"] > 0 for r in rows)
    assert all(r["err_a"] <= r["err"] * 1.0001 and r["err_b"] <= r["err"] * 1.0001 for r in rows)
    assert all("err_c" in r for r in rows if "e8m0" in r["format"])
    keep, share = h5.select(rows, fmts[0], "top", 0.05)
    assert share >= 0.05 and keep
    keep_r, share_r = h5.select(rows, fmts[0], "rand", share, seed=1)
    assert share_r >= share * 0.99
    # keep everything -> bf16; keep nothing -> plain RTN
    vd = jnp.ones(w.shape, bool)
    g = dict(tokens=jnp.asarray(w), positions=su.build_positions_from_mask(vd), attn=su.make_causal_attn_mask(vd))
    spec = {t: fmts[0] for t in serve_core.ALL}
    ref = serve_core.stream_chunk(c, [g], {}, True)[0]
    c["keep"] = {f"{r['layer']}/{r['type']}" for r in rows}
    allkeep = serve_core.stream_chunk(c, [g], spec, True)[0]
    np.testing.assert_array_equal(np.asarray(allkeep), np.asarray(ref))
    c["keep"] = ()
    q = serve_core.stream_chunk(c, [g], spec, True)[0]
    assert float(jnp.mean((q - ref) ** 2)) > 0
