"""P3: does an int4 array take half the HBM of int8 on a TPU v5e? (qwix issue #328 measured nbytes.)

Allocates one 8192 x 8192 array per dtype on the device and reads bytes_in_use before and after.
Then the same through qwix.quantize (a QArray with int4 qvalue).
"""
import json, sys
import jax, jax.numpy as jnp
import qwix
dev = jax.devices()[0]
used = lambda: dev.memory_stats()["bytes_in_use"]
N = 8192
res = dict(jax=jax.__version__, qwix=qwix.__version__, device=str(dev), n_elems=N * N, rows={})
for dt in ["bfloat16", "int8", "int4"]:
    b0 = used()
    x = jax.device_put(jnp.ones((N, N), dtype=dt), dev); x.block_until_ready()
    res["rows"][dt] = dict(hbm_bytes_per_elem=(used() - b0) / (N * N), nbytes_per_elem=x.nbytes / (N * N))
    del x
w = jax.random.normal(jax.random.key(0), (N, N), jnp.bfloat16)
for qt in ["int8", "int4"]:
    b0 = used()
    qa = qwix.quantize(w, qt, channelwise_axes=[1]); jax.block_until_ready(qa.qvalue)
    res["rows"][f"qwix_{qt}"] = dict(hbm_bytes_per_elem=(used() - b0) / (N * N),
                                     qvalue_dtype=str(qa.qvalue.dtype), scale_shape=list(qa.scale.shape))
    del qa
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "p3_int4_hbm.json", "w"), indent=1)
