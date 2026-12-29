# Example logs

Small text and CSV files from the runs in `notebooks/`, so cuWise can be tried without the large traces.

| Folder | What to upload to cuWise | What it shows |
|---|---|---|
| `hf_qwen0.5b/` | `cpu_profile.txt` | CPU-only run: 91% of the time is matrix math |
| `hf_qwen0.5b/` | `ncu_*.csv` | Three kernel close-ups: lm_head at the memory limit (87% of peak), a small GEMM with 9% occupancy, attention with too few threads |
| `own_kernels/` | everything in the folder | compute-sanitizer bugs with source lines, six own-kernel close-ups with code advice |
| `vllm_qwen7b_awq/` | `ncu_marlin_graphs.csv` | vLLM's 4-bit Marlin kernel: latency-bound, one block per SM, 25% occupancy |

The `*_run.txt` and `setup.txt` files carry the measured speed and the GPU. The Nsight Systems traces
(`.sqlite`) for the run-level analysis are in `traces/`.
