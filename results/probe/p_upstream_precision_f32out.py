# Run on the runtime last: is the NaN from the bf16 Hessian dtype rather than matmul precision?
# Same gemma_rot bf16 activations; qwix's compute_hessian (bf16 output) vs the same X @ X.T with
# preferred_element_type=float32, both at the default precision, through qwix's Cholesky stage.
import json, time, jax, jax.numpy as jnp
import p_upstream_precision as P
out = {}
for d in (2048, 4096):
    x = P.make_x("gemma_rot", d, 2 * d, jax.random.key(7 + d)).astype(jnp.bfloat16)
    H_bf16 = P.hessian_default(x)                      # what qwix returns today: bf16
    H_f32acc = jax.jit(lambda x: jnp.dot(x, x.T, preferred_element_type=jnp.float32))(x)  # f32 output, default precision
    out[d] = dict(H_dtype_today=str(H_bf16.dtype),
                  chol_today_finite=P.finite(P.chol_default(H_bf16, 0.01)),
                  chol_f32_output_finite=P.finite(P.chol_default(H_f32acc, 0.01)))
    print(d, out[d], flush=True)
json.dump(out, open("/content/qwixprec/p_upstream_precision_f32out.json", "w"))
