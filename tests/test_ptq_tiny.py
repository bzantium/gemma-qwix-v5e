"""q/ptq.py on a tiny random Gemma 4 (CPU): the RTN store decodes to the Part 1 fake-quant weights,
GPTQ beats RTN in-sample on the final hidden state, AWQ runs."""
import dataclasses, os, sys
import jax, jax.numpy as jnp, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("tunix")
from flax import nnx
from tunix.models.gemma4 import model as ml
from tunix.sft import utils as su
from q import ptq
from q.calib import type_of
from q.grid import fake_quant_grid
from q.stream import CONTRACT_AXIS


def ctx():
    cfg = dataclasses.replace(ml.ModelConfig.gemma4_12b(), num_layers=6, num_embed=512, embed_dim=128,
                              hidden_dim=256, num_heads=4, num_kv_heads=2, head_dim=64, sliding_window_size=8,
                              global_key_size=128, vision_encoder=None, audio_encoder=None,
                              dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_flash_attention=False)
    m = ml.Gemma4(cfg, rngs=nnx.Rngs(params=0), text_only=True)
    k = jax.random.key(2)
    for l in m.layers:
        for mm in (l.mlp.gate_proj, l.mlp.up_proj, l.mlp.down_proj):
            k, sub = jax.random.split(k)
            mm.kernel.value = (0.05 * jax.random.normal(sub, mm.kernel.value.shape)).astype(jnp.bfloat16)
    emb_def, emb_state = nnx.split(m.embedder)
    c = dict(model=m, tpu=jax.devices()[0], su=su, fns={}, emb_dev=emb_state,
             embed=jax.jit(lambda s, t: nnx.merge(emb_def, s).encode(t)),
             layer_defs=[nnx.split(l) for l in m.layers],
             calib=np.asarray(jax.random.randint(jax.random.key(5), (8, 32), 0, 512), np.int32))
    return c


def forward(c, store=None, spec_fmt=None):
    cal = jnp.asarray(c["calib"]); valid = jnp.ones(cal.shape, bool)
    pos, am = su.build_positions_from_mask(valid), su.make_causal_attn_mask(valid)
    x = c["embed"](c["emb_dev"], cal)
    from q.serve_core import layer_fn
    for i, (gdef, st) in enumerate(c["layer_defs"]):
        if store is not None:
            st = ptq.apply_layer(st, store[0][i], store[1])
        elif spec_fmt is not None:
            st = jax.tree_util.tree_map_with_path(
                lambda p, w: fake_quant_grid(w, spec_fmt, CONTRACT_AXIS[type_of(ptq.path_str(p))]).astype(w.dtype)
                if type_of(ptq.path_str(p)) else w, st)
        x = layer_fn(c, i, gdef, st)(st, x, pos, am)
    return x.astype(jnp.float32)


def test_rtn_store_is_part1_rtn():
    c = ctx(); fmt = "g:int4a/128/bf16"
    store = ptq.build(c, "rtn", fmt, chunk=4, log=lambda m: None)
    a, b = forward(c, store=store), forward(c, spec_fmt=fmt)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_disk_store_matches_ram_store(tmp_path):
    c = ctx(); fmt = "g:e2m1/32/e8m0ocp"
    ram = ptq.build(c, "gptq", fmt, chunk=4, log=lambda m: None)
    disk = ptq.build(c, "gptq", fmt, chunk=4, log=lambda m: None, store_dir=str(tmp_path))
    assert any(isinstance(v[0], np.memmap) for v in disk[0][0].values())
    np.testing.assert_array_equal(np.asarray(forward(c, store=ram)), np.asarray(forward(c, store=disk)))
    p4 = ptq.build(c, "gptq", fmt, chunk=4, log=lambda m: None, store_dir="pack4")
    assert any(isinstance(v[0], ptq.Packed4) for v in p4[0][0].values())
    np.testing.assert_array_equal(np.asarray(forward(c, store=ram)), np.asarray(forward(c, store=p4)))


@pytest.mark.parametrize("fmt", ["g:int4a/128/bf16", "g:e2m1/32/e8m0ocp", "g:int4a/0/bf16"])
def test_gptq_and_awq_stores(fmt):
    c = ctx()
    ref = forward(c)
    e = {}
    for method in ("rtn", "gptq", "awq"):
        store = ptq.build(c, method, fmt, chunk=4, log=lambda m: None)
        e[method] = float(jnp.mean((forward(c, store=store) - ref) ** 2))
    print(fmt, e)
    assert e["gptq"] < e["rtn"], e
    assert np.isfinite(e["awq"])


def test_parse_method():
    o = ptq.parse_method("gptq+had@q_einsum,kv_einsum+orow0.01")
    assert o["base"] == "gptq" and o["had"] == frozenset({"q_einsum", "kv_einsum"}) and o["orow"] == (0.01, "all")


@pytest.mark.parametrize("method", ["rtn+orow0.02", "gptq+orow0.02", "rtn+had", "gptq+had", "rtn+had@q_einsum"])
def test_h7_arms_run(method):
    c = ctx(); fmt = "g:int4a/128/bf16"
    ref = forward(c)
    store = ptq.build(c, method, fmt, chunk=4, log=lambda m: None)
    kept = c["ptq_extra"]["kept_rows"]
    e = float(jnp.mean((forward(c, store=store) - ref) ** 2))
    base = float(jnp.mean((forward(c, store=ptq.build(c, "rtn", fmt, chunk=4, log=lambda m: None)) - ref) ** 2))
    print(method, e, base)
    assert np.isfinite(e)
    if "orow" in method:
        assert kept > 0
        assert e < base * 1.05


@pytest.mark.parametrize("method", ["rtn", "rtn+orow0.02"])
def test_pack4_int4_asym(method):
    c = ctx(); fmt = "g:int4a/128/bf16"
    ram = ptq.build(c, method, fmt, chunk=4, log=lambda m: None)
    p4 = ptq.build(c, method, fmt, chunk=4, log=lambda m: None, store_dir="pack4")
    kinds = {type(v[0]).__name__ for lay in p4[0] for v in lay.values()}
    assert kinds <= {"Packed4", "Packed4Blk"}, kinds
    np.testing.assert_array_equal(np.asarray(forward(c, store=ram)), np.asarray(forward(c, store=p4)))


@pytest.mark.parametrize("base", ["gptq", "gptq+had"])
def test_blockap_on_gptq(base):
    """+bap keeps every tensor on a 16-level int4 asym window per (block, column), never raises the
    held-out loss of a layer (the best check is kept), beats its start, and a no-step run
    reproduces the PTQ store."""
    from q import blockap
    c = ctx(); fmt = "g:int4a/128/bf16"
    g = ptq.build(c, base, fmt, chunk=4, log=lambda m: None)
    s = ptq.build(c, base + "+bap", fmt, chunk=4, log=lambda m: None)
    st = c["bap_stats"]
    assert len(st) == len(c["layer_defs"]) and all(r["rel"] <= 1.0 for r in st)
    assert any(r["rel"] < 1.0 for r in st)
    for lay in s[0]:
        for k, (code, S, cs, t, shape, ex) in lay.items():
            lev = np.asarray(code, np.float32) / 2          # half codes: integer levels
            K, N = lev.shape; lb = lev.reshape(K // s[1], s[1], N)
            assert (lb.max(1) - np.minimum(lb.min(1), 0) <= 15).all() and (lb.min(1) >= -15).all()
            assert (ex or {}).get("h") == ((g[0][0][k][5] or {}).get("h") if lay is s[0][0] else (ex or {}).get("h"))
    e = lambda st_: float(jnp.mean((forward(c, store=st_) - forward(c)) ** 2))
    assert e(s) < e(g)
    old = blockap.MAX_EPOCHS
    try:
        blockap.MAX_EPOCHS = 0
        z = ptq.build(c, base + "+bap", fmt, chunk=4, log=lambda m: None)
    finally:
        blockap.MAX_EPOCHS = old
    np.testing.assert_array_equal(np.asarray(forward(c, store=g)), np.asarray(forward(c, store=z)))
