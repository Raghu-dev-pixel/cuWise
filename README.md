# cuWise

**cuWise turns GPU profiling output into a short, plain-English answer: where the time goes, why, and what to change.**

NVIDIA's profilers record everything, which is what makes them powerful, and also what makes them slow to read.
Answering "why is my inference slow?" usually means reading several reports and cross-checking them. cuWise
encodes those expert steps as rules. A small local LLM rewrites the verdicts in simple words.

![cuWise analysing two vLLM runs of Qwen2.5-7B-AWQ: eager vs CUDA graphs](docs/images/app_overview.png)

## What it does

Upload any mix of these (or a `.zip` of a logs folder):

| Input | cuWise shows |
|---|---|
| **Nsight Systems** trace (`.sqlite`) | Framework (PyTorch / Hugging Face, vLLM, TensorRT, custom CUDA) and GPU, GPU busy vs idle, launches per token, CUDA graphs, the slowest kernels, the main limit and what to do, and **ready-to-run Nsight Compute commands** for the kernels that matter |
| **Nsight Compute** export (`.csv`) | Per kernel: limited by memory, math, latency or too little work; occupancy and its limit; access-pattern problems; library kernels get workload advice, your own kernels get code advice |
| **compute-sanitizer** output (`.txt`) + your `.cu` source | Out-of-bounds accesses and races, with the exact source line and the fix (shown first: correctness before speed) |
| **PyTorch profiler** table (`.txt`) | CPU vs GPU time |
| Several runs | Side-by-side speed, and whether a speedup came from removed idle time or faster kernels |

Design:
- **The code computes every number.** The local LLM only sees verified findings, one run at a time, and its text is
  dropped if it contains a number that wasn't measured.
- **Everything runs on the CPU.** The LLM runs with llama.cpp (Qwen2.5-3B-Instruct, 4-bit GGUF). No API key, no GPU,
  and logs stay on the machine running cuWise.
- **Every suggestion states its trade-off,** for example a bigger batch raises throughput but each user waits longer.

## Results

On Qwen2.5-7B-Instruct-AWQ on a T4, cuWise's suggestions, applied one at a time:

| Step | Tokens/s | What cuWise found |
|---|---|---|
| vLLM eager | 109 | GPU idle 65%, 644 launches per token → use CUDA graphs |
| CUDA graphs | 301 (2.8×) | GPU 99% busy; the 4-bit Marlin GEMM is latency-bound (one block per SM, 25% occupancy) → bigger batch |
| Batch 64 | 794 (**7.3× in total**) | Batch 128 adds only 4% (827) while each step takes 2× longer: stop here |

<img src="docs/images/results_chart.png" alt="Tokens per second after each cuWise suggestion: 109, 301, 794" width="720">

On own CUDA kernels, cuWise names the bottleneck and the code change: 1 block on 40 SMs (fix: 292×), uncoalesced
transpose writes (shared tile: 2.0×), matrix multiply without shared memory (tiling: 1.6×, then register tiling), and
compute-sanitizer's out-of-bounds read and race, each with the exact source line.

Full numbers, including Qwen2.5-0.5B on CPU, Hugging Face and vLLM: [`docs/results.md`](docs/results.md).

## What the kernel close-ups look like

<table>
<tr>
<td width="50%"><b>vLLM's 4-bit Marlin GEMM</b> (library kernel → workload advice)<br><img src="docs/images/kernel_marlin.png" alt="Marlin kernel: waiting on memory, one block per SM"></td>
<td width="50%"><b>Own tiled matrix multiply</b> (own kernel → code advice)<br><img src="docs/images/kernel_matmul_tiled.png" alt="matmul_tiled: on-chip bound, next step register tiling"></td>
</tr>
<tr>
<td width="50%"><b>One block on a 40-SM GPU</b><br><img src="docs/images/kernel_too_few_blocks.png" alt="vec_add_one_block: too few blocks"></td>
<td width="50%"><b>compute-sanitizer: bugs first, with the source line</b><br><img src="docs/images/correctness.png" alt="Race condition at line 18 and out-of-bounds read at line 8"></td>
</tr>
</table>

## Repository layout

```
app/            the cuWise web app (Gradio): app.py, cuwise_core.py (analysis), cuwise_view.py (page)
notebooks/      Colab notebooks that produced the logs, numbered in order
  01_cpu_vs_gpu_huggingface          Qwen2.5-0.5B: CPU vs GPU with Hugging Face, Nsight Compute on 3 kernels
  02_vllm_qwen0.5b_eager_vs_graphs   vLLM eager vs CUDA graphs
  03_vllm_qwen7b_awq_eager_vs_graphs Qwen2.5-7B-AWQ, eager vs CUDA graphs
  04_ncu_marlin_kernel               Nsight Compute on vLLM's 4-bit Marlin kernel
  05_batch_size_sweep                batch 8 → 128, checking cuWise's advice
  06_own_cuda_kernels                own CUDA kernels (slow/fast pairs) + compute-sanitizer
kernels/        kernels.cu (3 slow/fast pairs), buggy.cu (2 bugs for compute-sanitizer)
example_logs/   small logs to try cuWise with
docs/           results.md (all measurements), study_notes.md, images/ (screenshots for this README)
traces/         full traces (not in git, see traces/README.md)
```

## Run it

```bash
cd app
pip install -r requirements.txt      # Python 3.10+
python app.py                        # opens on http://127.0.0.1:7860
```

The first summary downloads the local model (about 2 GB). Use another GGUF model with the environment variables
`CUWISE_MODEL_REPO` and `CUWISE_MODEL_FILE`. The `app/` folder can be uploaded as is to a Hugging Face Space
(Gradio SDK, free CPU hardware).

To profile your own program: `nsys profile -o run <your command>`, then `nsys stats run.nsys-rep` and upload
`run.sqlite`. cuWise then suggests the Nsight Compute commands for the slowest kernels.

## Limits

- Tested on a Tesla T4 with Qwen2.5-0.5B and Qwen2.5-7B-AWQ (Hugging Face and vLLM) and with own CUDA kernels
  (vector add, transpose, matrix multiply, plus compute-sanitizer). Other GPUs and TensorRT-LLM are not tested yet.
- The advice comes from rules: it covers the common bottlenecks well, but can miss an unusual one. Unknown kernel
  names can be misclassified until they are added to the rules.
- Nsight Compute inside vLLM needs GPU memory headroom (`gpu_memory_utilization=0.6`); vLLM's Triton attention
  kernel could not be profiled reliably.

## License

MIT, see [LICENSE](LICENSE).
