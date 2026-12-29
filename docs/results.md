# Measured results

All runs on a **Tesla T4** (Google Colab, 40 SMs, 15 GB), 8 identical prompts, greedy decoding, 64 output tokens
per request unless noted. Speeds are tokens per second for all requests together.

## 1. Qwen2.5-0.5B-Instruct: four ways to serve it

| Run | Notebook | Tokens/s | GPU busy | Kernel launches per token | Main limit (cuWise) |
|---|---|---|---|---|---|
| Hugging Face on CPU (20 tokens) | 01 | 11.6 | n/a | n/a | CPU math: 91% of the time in matrix multiplies |
| Hugging Face on GPU | 01 | 172.5 | 28% | 1,074 | CPU launch overhead |
| vLLM, `enforce_eager=True` | 02 | 134.6 | 17% | 555 | CPU launch overhead |
| vLLM, CUDA graphs | 02 | 1,263.4 | 94% | 16 (+1 graph launch per step) | The GPU (fully used) |

- vLLM with CUDA graphs is **9.4× faster than vLLM eager**. About 90% of the time saved is GPU idle time removed;
  the rest is faster GPU work (torch.compile fused the small elementwise kernels).
- vLLM eager is slower than Hugging Face here: at 8 identical requests, vLLM's scheduler adds CPU work per step
  and its batching advantages don't apply.

### Kernel close-ups (Nsight Compute, Hugging Face run)

| Kernel | Grid × block | Duration* | Memory | Math | Occupancy | Main limit |
|---|---|---|---|---|---|---|
| `lm_head` GEMM (`turing_fp16_s1688gemm_fp16_128x64…`) | 1,187 × 128 | 1.44 ms | 87% of peak DRAM | 51% | 25% | Memory bandwidth, at the hardware limit |
| Small per-layer GEMM (`cutlass … wmma_tensorop_f16 …`) | 304 × 32 | 63 µs | 67% | 23% | 9% | Memory, few warps |
| Attention (`fmha_cutlassF_f16_aligned_64x64_rf_sm75`) | 112 × 128 | 31 µs | 26% | 31% | 34% | Too few threads to hide memory latency (0.93 waves) |

\* Nsight Compute locks the clock (about 585 MHz on the T4): trust the percentages, take real timings from Nsight Systems.
The memory-bound `lm_head` took 1.44 ms in both tools, because it waits on DRAM, not on the SM clock.

## 2. Qwen2.5-7B-Instruct-AWQ (4-bit): three rounds of profile → fix → measure

| Step | Change | Tokens/s | GPU busy | Main limit (cuWise) |
|---|---|---|---|---|
| Start | vLLM, `enforce_eager=True` (notebook 03) | 109.1 | 35% | CPU launch overhead (644 launches per token) |
| 1 | CUDA graphs (notebook 03) | 301.0 | 99% | The GPU: Marlin 4-bit GEMM is 63% of GPU time |
| 2 | Batch 8 → 64 (notebook 05) | 793.9 | n/a | Compute (step time doubles from 64 to 128) |

**Total: 109 → 794 tokens/s, about 7.3×, on the same GPU and model.** CUDA graphs gave 2.8× here vs 9.4× for the
0.5B model, because the bigger model already kept the GPU 35% busy in eager mode.

- **The `lm_head` is not quantized:** AWQ leaves the output layer in fp16 (152,064 × 3,584, about 1 GB). It takes
  18% of GPU time, about 4.6 ms per token.

### Marlin kernel close-up (Nsight Compute, notebook 04)

| Metric | Value |
|---|---|
| Grid × block | 40 × 256 (one block per SM, 1 wave) |
| Duration (locked clock) | 82.9 µs |
| Memory / math busy | 44% (139.7 GB/s) / 29% |
| Occupancy | 25%, limited by shared memory (65.5 KB per block); 106 registers per thread |
| Main limit | Waiting on memory, too few threads to hide it |

At batch 8, 4-bit weights mean reading a quarter of the bytes, but Marlin reaches only 44% of DRAM bandwidth on the T4
(vs 87% for the fp16 `lm_head`), so the gain from 4-bit is roughly 2×, not 4×. Marlin is designed mainly for Ampere
and newer GPUs, so this is not its best case.

### Batch-size sweep (CUDA graphs, notebook 05)

| Batch | Tokens/s | Time per step |
|---|---|---|
| 8 | 292.6 | 27.3 ms |
| 16 | 452.1 | 35.4 ms |
| 32 | 635.1 | 50.4 ms |
| 64 | 793.9 | 80.6 ms |
| 128 | 826.8 | 154.8 ms |

- **8 → 32:** 4× the requests for 1.8× the step time: the GPU had been waiting on memory, so the extra requests
  were almost free, as cuWise predicted.
- **64 → 128:** step time nearly doubles: the GPU is now compute-bound.
- **Trade-off:** throughput rises, but each user waits longer per token (27 ms at batch 8, 81 ms at batch 64).

## 3. What testing taught cuWise

Testing on the second model (7B AWQ) and on own kernels exposed gaps in cuWise's rules, all fixed:

1. vLLM's Marlin 4-bit kernels were not recognised (treated as "your own code").
2. Two Marlin variants share a name, so Nsight Compute's filter matches both; the launch-skip now counts every match, as Nsight Compute does.
3. A `<` in the kernel filter broke the shell command; filters are now quoted.
4. cuWise suggested a 4-bit model for a model that already was 4-bit; it now detects quantized kernels.
5. Nsight Compute commands for launch-bound runs were premature; they now appear only once the GPU is busy.
6. "Too little work" was the wrong explanation for Marlin; latency-bound kernels now name the occupancy limit.
7. A small local LLM mixed up two runs in one summary; each run is now summarized separately, with a number check.

## 4. Own CUDA kernels (notebook 06)

Tesla T4, each kernel run once. Timings from the program (CUDA events), verdicts from cuWise.

| Kernel | Time | Speedup | cuWise: main limit → what to do |
|---|---|---|---|
| `vec_add_one_block` (1 block × 32 threads, 16M floats) | 247.3 ms | | Too few blocks (39 of 40 SMs idle) → one thread per element |
| `vec_add` (65,536 blocks × 256) | 0.85 ms | **292×** | At the memory limit (90% of peak DRAM) → smaller data types or fusion |
| `transpose_naive` (4096²) | 1.35 ms | | Uncoalesced writes (Nsight Compute: up to 78% speedup) → stage through a shared tile |
| `transpose_tiled` (32×33 shared tile) | 0.69 ms | **2.0×** | Memory, DRAM 61%; already uses shared memory → more elements per thread, `float4` loads |
| `matmul_naive` (1024², FP32) | 3.52 ms | | On-chip loads and math: SM 63%, DRAM 7% (cache reuse), no shared memory → shared-memory tiling |
| `matmul_tiled` (16×16 tiles) | 2.18 ms | **1.6×** | On-chip loads and math: SM 74%, DRAM 11%, already tiled → register tiling, then FP16 Tensor Cores (no TF32 on T4) |

compute-sanitizer on `buggy.cu`:
- **memcheck:** out-of-bounds read in `vec_add_no_bounds`, line 8 (`c[i] = a[i] + b[i];`), 1,024 threads for 1,000 elements → add `if (i < n)`.
- **racecheck:** race in `reduce_missing_sync`, line 18 (`s[tid] += s[tid + stride]`), 2,304 + 2,288 hazards → `__syncthreads()` inside the loop.

The first version of the kernel rules was tuned on library kernels and got four of six wrong (for example "use a 4-bit
AWQ model" for `vec_add`, "use shared-memory tiling" for a kernel that already did). The own-kernel rules now check the
grid size, whether the kernel already uses shared memory, and which memory level is busy (DRAM vs on-chip).

## 5. Not yet measured

- Other GPUs (A10G, L4, A100), TensorRT-LLM.
