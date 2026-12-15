# Part 3 announcement drafts (for Gate B; the owner posts)

## LinkedIn

```
Half the bytes, and it ran slower.

I loaded a 4-bit Gemma 4 12B onto one Colab TPU v5e, expecting it to beat 8-bit easily: it reads about half as much memory per token. Through the compiler it decoded more slowly than the 8-bit model.

The 4 bits were not the problem. The small scale factors stored with every block of weights were: the compiler unpacked and rescaled the weights before the matrix unit ever saw them.

So I wrote the kernel myself in Pallas, unpacking inside the multiply. Along the way a benchmark told me I had hit a hardware wall. I hadn't. Timing the whole model showed the kernel was already running as fast as the memory allows.

The full path, the trick that turns a 4-bit code into a float without converting it, and the code to rerun it:
📝 https://bzantium.github.io/posts/gemma4-int4-decode-kernel/
💻 https://github.com/bzantium/gemma-qwix-v5e

#TPU #JAX #Pallas #Quantization #Gemma
```

## X

```
4-bit Gemma 4 on a TPU v5e reads half the bytes of 8-bit, and still decoded slower.

The scales stored with each block were the cost. A Pallas kernel that unpacks inside the multiply fixed it: https://bzantium.github.io/posts/gemma4-int4-decode-kernel/
```
