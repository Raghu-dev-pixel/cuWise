# Study notes

## The tools: what each one tells you

| Tool | Scope | Overhead | Answers |
|---|---|---|---|
| PyTorch profiler | Framework ops (`aten::mm`, …) and their kernels | Medium | Which PyTorch ops take the time; CPU vs GPU time |
| Nsight Systems (`nsys`) | Whole program timeline | Low | Is the GPU busy or waiting? Which kernels take the time? Launches, copies, syncs |
| Nsight Compute (`ncu`) | One kernel, in depth | High (replays the kernel many times) | Why this kernel is slow: memory, math, occupancy, access pattern |
| compute-sanitizer | Correctness | High | Out-of-bounds accesses, races, uninitialized memory, barrier misuse |

Order: **correctness first** (compute-sanitizer) → **whole program** (Nsight Systems) → **slowest kernels** (Nsight Compute).

Commands worth knowing by shape (look up flags when needed):

```
nsys profile -o run python app.py                # timeline of the whole program
nsys stats run.nsys-rep                          # summary tables (also creates run.sqlite)
ncu -k <kernel> --launch-count 1 python app.py   # one kernel in depth
compute-sanitizer --tool memcheck ./app          # memory errors
```

Practical lessons from these runs:
- Mark the part you care about with an **NVTX range**, so start-up and warm-up are left out.
- With CUDA graphs, use `nsys profile --cuda-graph-trace=node`, or the kernels inside the graphs are hidden.
- A kernel name doesn't say what a kernel does: the same GEMM kernel ran both prompt layers and `lm_head`.
  Grid size and duration tell them apart.
- Nsight Compute locks the clock: trust its percentages, take timings from Nsight Systems.
- Nsight Compute inside vLLM needs GPU memory headroom (`gpu_memory_utilization=0.6`) and full output paths.

## The story (about one minute)

1. **Problem:** the profilers capture everything, but "why is my inference slow?" means reading several reports and
   cross-checking them.
2. **cuWise:** upload Nsight Systems / Nsight Compute / compute-sanitizer output, get the bottleneck, the evidence
   and what to change, in plain English. Code computes every number; a small local LLM only rewrites the verdicts.
3. **Proof (Qwen2.5-7B-AWQ, T4):** eager 109 tokens/s, launch-bound → CUDA graphs 301 (2.8×) → cuWise picks Marlin,
   Nsight Compute shows it latency-bound (one block per SM, 25% occupancy) → batch 64: 794 tokens/s. **7.3× in total**,
   each step diagnosed first and then measured.
4. **Credibility:** testing on a second model found seven gaps in cuWise, all fixed; the trade-offs are stated
   (latency vs throughput; 4-bit gave about 2×, not 4×).
5. **Fit:** vLLM Optima tunes serving settings; cuWise explains the GPU underneath; the merged vLLM PR fixes vLLM
   itself. Next step: close the loop, with vLLM Optima applying cuWise's suggested settings automatically.

## Optimization strategies: match the fix to the bottleneck

| Strategy | When the profile says it's worth it | Cost |
|---|---|---|
| CUDA graphs / torch.compile | GPU mostly idle, many launches per token | Start-up time (compile, graph capture), fixed shapes |
| Bigger batch / `max_num_seqs` | GPU busy, GEMMs memory- or latency-bound | Higher latency per user |
| Weight-only INT4 (AWQ, GPTQ) | Memory-bound decode at small batch | Accuracy; gains limited by kernel efficiency (Marlin on T4: ~2×) |
| W8A8 INT8 / FP8 | Compute-bound GEMMs (large batch, long prompts) | Accuracy; FP8 needs Ada/Hopper (not T4) |
| FP8 KV cache | Attention large at long context, or KV cache limits the batch | Accuracy; hardware support |
| FlashAttention / FlashInfer | Attention large and memory-bound | FA2 needs compute capability 8.0+ (not T4) |
| Prefix caching | Many requests share a prompt prefix | Memory for cached blocks |
| Chunked prefill | Long prompts stall decode, latency spikes | Slightly more scheduling work |
| Speculative decoding | Latency matters at small batch, GPU underused | Competes with batching at large batch |
| Tensor parallelism | Model doesn't fit, or one GPU's bandwidth is the limit | Communication (watch NCCL time) |

Principles:
1. **Find the bottleneck first.** Quantizing weights wouldn't have helped the launch-bound eager run.
2. **Every fix has a cost.** Accuracy, latency vs throughput, start-up time.
3. **Measure after every change.** Profile → name the bottleneck → apply the matching fix → measure → repeat.

## Words to explain clearly

- **Launch-bound:** the GPU finishes each small kernel faster than the CPU can launch the next one, so it sits idle.
- **Memory-bound / compute-bound:** the kernel waits on DRAM / on math units.
- **Latency-bound:** neither is busy; too few active warps to hide the wait for memory.
- **Occupancy:** active warps per SM as a share of the maximum; limited by registers, shared memory or block size.
- **Waves:** how many times the grid fills all SMs; below 1 means some SMs get no work.
- **Coalescing:** neighbouring threads accessing neighbouring addresses, so each memory transaction is fully used.
- **CUDA graph:** a recorded sequence of kernels replayed with one launch; needs fixed shapes (vLLM captures one per batch size).
