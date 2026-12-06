"""Block-AP write-back on the tiny model (journal Round 31: the rotated line trained but made the 12B
worse end to end). (1) With both learning rates at 0 the +bap build stores exactly the PTQ codes and
scales. (2) After training, the layer the build stores and evaluates gives the same loss as the
student Block-AP optimized (the finalized params), so what was trained is what is served."""
import os, sys
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from q import blockap, ptq
from q.serve_core import layer_fn
from test_ptq_tiny import ctx

FMT = "g:int4a/128/bf16"


def test_lr0_is_ptq(monkeypatch):
    c = ctx()
    base, b = ptq.build(c, "gptq+had", FMT, chunk=4, log=lambda m: None)
    monkeypatch.setattr(blockap, "LR_W", 0.0); monkeypatch.setattr(blockap, "LR_S", 0.0)
    bap, _ = ptq.build(ctx(), "gptq+had+bap", FMT, chunk=4, log=lambda m: None)
    for la, lb in zip(base, bap):
        for k in la:
            assert np.array_equal(np.asarray(la[k][0]), np.asarray(lb[k][0])), k
            assert np.array_equal(np.asarray(la[k][1]), np.asarray(lb[k][1])), k


@pytest.mark.parametrize("base", ["gptq", "gptq+had"])
def test_served_equals_student(base, monkeypatch):
    monkeypatch.setattr(blockap, "LR_W", 2e-4); monkeypatch.setattr(blockap, "LR_S", 1e-5)
    monkeypatch.setattr(blockap, "PATIENCE", 99)   # keep training so the kept copy is not the start
    c = ctx(); seen = {}
    orig = blockap.train_layer

    def spy(c_, i, gdef, st_dev, new, xs_q, ys_fp, b, log=print, hs=None):
        out, st = orig(c_, i, gdef, st_dev, new, xs_q, ys_fp, b, log=log, hs=hs)
        if i == 0:
            hs2 = {k: h for k, h in (hs or {}).items() if h}
            _, _, ev = blockap._fns(c_, i, gdef, st_dev, b, hs2)
            T = xs_q[0].shape[1]; valid = jnp.ones((1, T), bool); su = c_["su"]
            pos, am = su.build_positions_from_mask(valid), su.make_causal_attn_mask(valid)
            fixed = {k: blockap.levels_window(new[k][0], new[k][1], b) for k in new}
            pf = {k: (jnp.asarray(q, jnp.float32), jnp.asarray(S, jnp.float32)) for k, (q, S, _) in out.items()}
            x, y = xs_q[-1][-1:], ys_fp[-1][-1:]
            seen.update(gdef=gdef, st=st_dev, x=x, y=y, pos=pos, am=am, b=b, stats=st,
                        student=float(ev(pf, fixed, st_dev, x, y, pos, am)),
                        moved=any(not np.array_equal(np.asarray(out[k][0]), np.asarray(new[k][0])) for k in new))
        return out, st

    monkeypatch.setattr(blockap, "train_layer", spy)
    store, b = ptq.build(c, base + "+bap", FMT, chunk=4, log=lambda m: None)
    st_q = ptq.apply_layer(seen["st"], store[0], b)
    yq = layer_fn(c, 0, seen["gdef"], st_q)(st_q, seen["x"], seen["pos"], seen["am"])
    served = float(jnp.mean(jnp.sum((yq.astype(jnp.float32) - seen["y"].astype(jnp.float32)) ** 2, -1)))
    print(base, seen["moved"], seen["student"], served, seen["stats"]["held"])
    assert seen["moved"]
    assert abs(served - seen["student"]) <= 0.02 * seen["student"] + 1e-4
