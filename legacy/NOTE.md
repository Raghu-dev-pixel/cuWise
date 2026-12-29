# cuWise v1 (July 2025)

The first version of cuWise, kept for reference. It is not maintained.

`cuWise.py` passed the first 4,000 characters of a profiling log to a local LLM
(DeepSeek Coder 6.7B through llama.cpp) and saved the model's suggestions. The model
did all the analysis, so its advice depended on what it guessed from raw text.

v2 (the top of this repository) works the other way round: the code reads the
Nsight Systems, Nsight Compute, PyTorch profiler and compute-sanitizer files, measures
the bottleneck and picks the advice by rules; the LLM only rewrites the result in
plain English, and its numbers are checked against the measured ones.
