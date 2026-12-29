---
title: cuWise
emoji: 🔍
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Plain-English analysis of GPU profiling logs
---

# cuWise

**cuWise turns bulky GPU profiling output into a short, plain-English answer: where the time goes, why, and what to fix.**

NVIDIA's profilers record everything, which is what makes them powerful, and also what makes them slow to read.
Answering "why is this slow?" usually means reading several reports and cross-checking them. cuWise encodes
those expert steps as rules, and a small local LLM rewrites the result in simple words.

## How to use it

1. **Profile your deployment with Nsight Systems** on a GPU machine (Colab works):
   `nsys profile -o run <your command>` then `nsys stats run.nsys-rep` (this creates `run.sqlite`).
   Upload `run.sqlite` (or a `.zip` of your logs folder).
2. **cuWise shows, on the page:** what it detected (PyTorch / Hugging Face, vLLM, TensorRT or custom CUDA), the main
   limit, what is happening, what to do (for example *serve with vLLM*, or *remove `enforce_eager=True`*),
   where the GPU time goes and the slowest kernels.
3. **It writes the Nsight Compute commands for the slowest kernels**, with the kernel filter and `--launch-skip`
   worked out from your trace. Run them and upload the `.csv` files.
4. **cuWise explains each kernel:** whether it is limited by memory, math or too little work, and what can be
   improved (library kernels get workload advice; your own kernels get code advice).

Upload several Nsight Systems runs of the same workload to get a side-by-side comparison.

Tips: wrap the part you care about in an NVTX range named `generate` so start-up is left out; with CUDA graphs,
profile with `nsys profile --cuda-graph-trace=node` so the kernels inside the graphs are recorded.

## What it checks

| Source | Checks |
|---|---|
| Nsight Systems | framework and GPU, GPU busy vs idle, GPU tasks per token, CUDA graphs (and hidden graph kernels), CPU-GPU copies, slowest kernels, ready-made Nsight Compute commands |
| Nsight Compute | limited by memory, math or too little work, distance from the hardware limit, thread slots in use, incomplete profiles, Nsight Compute's own advice |
| PyTorch profiler | CPU-only vs GPU runs, GPU busy vs idle |
| Several runs | speed side by side, and whether a speedup came from removed idle time or faster kernels |

## Design

- **The code computes every number.** The LLM only sees the verified findings and is told not to invent or
  recompute numbers, so it cannot hallucinate measurements.
- **Everything runs on the CPU.** The LLM runs with llama.cpp (a 4-bit GGUF model, default Qwen2.5-3B-Instruct).
  No API key, no GPU, and logs never leave the machine running cuWise.
- Use another model by setting `CUWISE_MODEL_REPO` and `CUWISE_MODEL_FILE`.

## Run locally

```bash
pip install -r requirements.txt
python app.py        # opens on http://127.0.0.1:7860
```
