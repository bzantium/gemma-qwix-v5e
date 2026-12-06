"""Block-AP diagnostics on the tiny model (review of the flat 12B run, journal Round 29): params move,
gradients reach W and S in the rotated basis, and the kept best is not the start copy."""
import os, sys
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from q import blockap, ptq
from test_ptq_tiny import ctx


@pytest.mark.parametrize("base", ["gptq", "gptq+had"])
def test_blockap_moves(base):
    c = ctx(); fmt = "g:int4a/128/bf16"
    seen = {}
    orig = blockap.train_layer

    def spy(c_, i, gdef, st_dev, new, xs_q, ys_fp, b, log=print, hs=None):
        if i == 0:
            hs2 = {k: h for k, h in (hs or {}).items() if h}
            opt, step, ev = blockap._fns(c_, i, gdef, st_dev, b, hs2)
            params = {k: (o.astype(jnp.float32), S.astype(jnp.float32)) for k, (o, S, _) in new.items()}
            fixed = {k: blockap.levels_window(o, S, b) for k, (o, S, _) in new.items()}
            T = xs_q[0].shape[1]; valid = jnp.ones((1, T), bool); su = c_["su"]
            pos, am = su.build_positions_from_mask(valid), su.make_causal_attn_mask(valid)
            x, y = xs_q[0][0:1], ys_fp[0][0:1]
            loss = lambda p: blockap._fns(c_, i, gdef, st_dev, b, hs2)[2](p, fixed, st_dev, x, y, pos, am)
            g = jax.grad(lambda p: jnp.mean(jnp.stack([jnp.asarray(0.0)])) + ev(p, fixed, st_dev, x, y, pos, am))(params)
            seen["gW"] = min(float(jnp.abs(gw).max()) for gw, _ in g.values())
            seen["gS"] = min(float(jnp.abs(gs).max()) for _, gs in g.values())
            seen["rot"] = sorted(hs2.values())
            ost = opt.init(params); p = params
            for _ in range(20):
                p, ost, l = step(p, ost, fixed, st_dev, x, y, pos, am)
            seen["dW"] = min(float(jnp.abs(p[k][0] - params[k][0]).max()) for k in params)
            seen["dS"] = min(float(jnp.abs(p[k][1] - params[k][1]).max()) for k in params)
            seen["l0"], seen["l20"] = float(loss(params)), float(loss(p))
        out, st = orig(c_, i, gdef, st_dev, new, xs_q, ys_fp, b, log=log, hs=hs)
        if i == 0:
            seen["kept_differs"] = any(not np.array_equal(np.asarray(out[k][0]), np.asarray(new[k][0])) for k in new)
            seen["stats"] = st
        return out, st

    blockap.train_layer = spy
    try:
        ptq.build(c, base + "+bap", fmt, chunk=4, log=lambda m: None)
    finally:
        blockap.train_layer = orig
    print(base, seen)
    assert seen["gW"] > 0 and seen["gS"] > 0
    assert seen["dW"] > 0 and seen["dS"] > 0
    assert seen["l20"] < seen["l0"]
    if base == "gptq+had":
        assert seen["rot"]
    if seen["stats"]["rel"] < 1.0:
        assert seen["kept_differs"]
