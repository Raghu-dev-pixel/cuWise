# Full profiling traces (not in git)

These zips hold the complete logs, including the large Nsight Systems traces (`.sqlite`, `.nsys-rep`)
and Nsight Compute reports (`.ncu-rep`). They are excluded by `.gitignore` because they are 20–60 MB each.
To share them, attach them to a GitHub release.

| File | Notebook | Contents |
|---|---|---|
| `logs_hf.zip` | 01 | CPU and Hugging Face GPU runs of Qwen2.5-0.5B, plus Nsight Compute on three kernels |
| `logs_vllm.zip` | 02 | vLLM eager and CUDA-graphs runs of Qwen2.5-0.5B |
| `logs_awq7b.zip` | 03 | vLLM eager and CUDA-graphs runs of Qwen2.5-7B-Instruct-AWQ |

Upload any of these zips to cuWise to see the full analysis.
