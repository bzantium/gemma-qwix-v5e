set -ex
# Run from the repo root on the runtime (as run: the repo was copied to /content/q/p3).
cd "$(dirname "$0")/../../.."
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 q_kv
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 q_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 gate_up
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:4096:1280:s3:z8,0:magic:4096:1280:z8,32:magic:4096:1280:s3:z8 o
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:4096:1280:s3:z8,0:magic:4096:1280:z8,32:magic:4096:1280:s3:z8 o_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:3840:s3:z8,0:magic:3840:3840:z8,32:magic:3840:3840:s3:z8 down
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep1 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:512:s3:z8,0:magic:3840:512:z8,32:magic:3840:512:s3:z8 k_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 q_kv
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 q_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 gate_up
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:4096:1280:s3:z8,0:magic:4096:1280:z8,32:magic:4096:1280:s3:z8 o
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:4096:1280:s3:z8,0:magic:4096:1280:z8,32:magic:4096:1280:s3:z8 o_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:3840:s3:z8,0:magic:3840:3840:z8,32:magic:3840:3840:s3:z8 down
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep2 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:512:s3:z8,0:magic:3840:512:z8,32:magic:3840:512:s3:z8 k_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 q_kv
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 q_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:1024:s3:z8,0:magic:3840:1024:z8,32:magic:3840:1024:s3:z8 gate_up
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:4096:1280:s3:z8,0:magic:4096:1280:z8,32:magic:4096:1280:s3:z8 o
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:4096:1280:s3:z8,0:magic:4096:1280:z8,32:magic:4096:1280:s3:z8 o_global
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:3840:s3:z8,0:magic:3840:3840:z8,32:magic:3840:3840:s3:z8 down
/content/q/venv/bin/python results/probe/p3_2_kernel.py runs/p3_5 final-rep3 noop,bf16,int8pc,int4pc,g128x,had,128:magic:3840:512:s3:z8,0:magic:3840:512:z8,32:magic:3840:512:s3:z8 k_global
