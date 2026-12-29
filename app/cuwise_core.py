"""cuWise core: read GPU profiling output and decide what it means.

Inputs (any mix, one deployment or several):
  * Nsight Systems trace      .sqlite  (made by `nsys stats run.nsys-rep` or `nsys export --type sqlite`)
  * Nsight Compute export     .csv     (`ncu --import k.ncu-rep --csv --page details > k.csv`)
  * PyTorch profiler table    .txt     (prof.key_averages().table(...))
  * optional *_run.txt files with a "N tokens in S s = X tokens/s" line

Every number is computed here. The app only draws the results; the LLM only rewords them.
"""
import csv, html, os, re, sqlite3
from statistics import median

# --------------------------------------------------------------------------- small helpers

def kernel_kind(name):
    n = name.lower()
    if re.search(r"attention|fmha|flash|paged", n):                return "attention"
    if re.search(r"gemm|wmma|tensorop|cutlass.*kernel|matmul|marlin|machete|awq|gptq|exllama|gemv|dequant", n):
        return "matrix multiply"
    if re.search(r"sort|topk|top_k|sample|multinomial|argmax", n): return "sampling"
    if re.search(r"rms_?norm|layer_?norm|reduce", n):              return "normalization"
    if re.search(r"copy|cat|memcpy|gather|index", n):              return "data copy"
    if re.search(r"triton_", n):                                   return "fused kernel"
    if re.search(r"elementwise|vectorized|silu|mul|add", n):       return "elementwise"
    return "custom kernel"

def short(name, n=64):
    name = re.sub(r"^void\s+", "", name).strip()
    return name if len(name) <= n else name[: n - 1] + "…"

LIBRARY = re.compile(r"turing_|volta_|ampere_|hopper_|sm\d{2}_|cutlass|cublas|at::|at_cuda|triton_|vllm|fmha|"
                     r"unified_attention|cub::|flash|gumbel|reduce_segments|nccl|marlin|machete|awq|gptq|exllama", re.I)

QUANTIZED = re.compile(r"marlin|machete|awq|gptq|exllama|w4a16|w8a8|fp8|int8_gemm|dequant", re.I)

TRADEOFF = ("Trade-off: a bigger batch raises total throughput (tokens per second for all users together), but each "
            "step takes longer, so each user waits longer for every token. Good for many users or batch jobs; for one "
            "interactive user, keep the batch small.")

def is_library(name):
    """cuBLAS, CUTLASS, PyTorch, Triton (torch.compile), vLLM, NCCL kernels: not code the user edits."""
    return bool(LIBRARY.search(name))

def quant_for(gpu, cc=None):
    if cc:                                         # compute capability decides which formats run fast
        if cc < 8.0:
            return "a 4-bit AWQ or GPTQ model"
        if cc < 8.9:
            return "an INT8 or 4-bit AWQ model"
        return "an FP8 or 4-bit AWQ model"
    g = (gpu or "").upper()
    if any(x in g for x in ("T4", "V100", "P100")):
        return "a 4-bit AWQ or GPTQ model"
    if any(x in g for x in ("A100", "A10", "A30", "A40", "RTX 30")):
        return "an INT8 or 4-bit AWQ model"
    return "an FP8 or 4-bit AWQ model"

def _num(v):
    try:
        return float(str(v).replace(",", ""))
    except (ValueError, TypeError):
        return None

def _q(c, sql, args=()):
    try:
        return c.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        return []

# --------------------------------------------------------------------------- Nsight Systems

FRAMEWORKS = {"vllm": "vLLM", "pytorch": "PyTorch / Hugging Face", "tensorrt": "TensorRT", "custom": "custom CUDA code"}

def detect_framework(all_names, api_names):
    n = " ".join(all_names).lower()
    if "unified_attention" in n or "vllm" in n or "paged_attention" in n:
        return "vllm"
    if "trt_" in n or "tensorrt" in n or "myelin" in n:
        return "tensorrt"
    if "at::native" in n or "pytorch" in n or "at_cuda_detail" in n:
        return "pytorch"
    return "custom"

def read_nsys(path, region="generate"):
    c = sqlite3.connect(path)
    try:
        return _read_nsys(c, path, region)
    finally:
        c.close()                                   # Windows keeps open files locked

def _read_nsys(c, path, region):
    gpu = (_q(c, "select name, smCount, memoryBandwidth from TARGET_INFO_GPU") or [(None, None, None)])[0]
    rng = _q(c, """select n.start, n.end from NVTX_EVENTS n left join StringIds s on s.id = n.textId
                   where coalesce(n.text, s.value) = ? and n.end is not null order by n.start""", (region,))
    all_k = _q(c, """select s.value, k.start, k.end, k.gridX*k.gridY*k.gridZ, k.blockX*k.blockY*k.blockZ, k.graphNodeId
                     from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName order by k.start""")
    if not all_k:
        return None
    if rng:
        start, end = rng[-1]
        scope = f"the NVTX range “{region}”"
    else:
        start, end = all_k[0][1], max(k[2] for k in all_k)
        scope = "the whole program (no NVTX range named “generate”, so start-up is included)"
    ks = [k for k in all_k if k[1] >= start and k[2] <= end]
    busy, cs, ce = 0, None, None                  # union of kernel intervals
    for _, a, b, *_ in ks:
        if ce is None or a > ce:
            if ce is not None:
                busy += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    if ce is not None:
        busy += ce - cs
    groups = {}
    for name, a, b, grid, block, _ in ks:          # same name can do different jobs: group by name + grid
        g = groups.setdefault((name, grid), dict(name=name, grid=grid, block=block, count=0, total_ns=0))
        g["count"] += 1
        g["total_ns"] += b - a
    kernel_ns = sum(g["total_ns"] for g in groups.values()) or 1
    top = sorted(groups.values(), key=lambda g: -g["total_ns"])[:6]
    for g in top:
        g.update(share=100 * g["total_ns"] / kernel_ns, avg_us=g["total_ns"] / g["count"] / 1000,
                 kind=kernel_kind(g["name"]), library=is_library(g["name"]))
    api = dict(_q(c, """select s.value, count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id = r.nameId
                        where r.start >= ? and r.end <= ? group by s.value""", (start, end)))
    memcpy_ns = sum(b - a for a, b in _q(c, "select start, end from CUPTI_ACTIVITY_KIND_MEMCPY where start >= ? and end <= ?",
                                         (start, end)))
    d = dict(path=path, gpu=gpu[0], sms=gpu[1], bandwidth_gbs=(gpu[2] or 0) / 1e9, scope=scope, has_region=bool(rng),
             wall_ms=(end - start) / 1e6, busy_ms=busy / 1e6, n_kernels=len(ks),
             graph_kernels=sum(1 for k in ks if k[5] is not None),
             launches=sum(v for k, v in api.items() if "Launch" in k and "Graph" not in k),
             graph_launches=sum(v for k, v in api.items() if "GraphLaunch" in k),
             syncs=sum(v for k, v in api.items() if "Synchronize" in k),
             memcpy_ms=memcpy_ns / 1e6, top=top,
             framework=detect_framework({k[0] for k in all_k}, api))
    d["ncu_commands"] = ncu_commands(all_k, ks, top, start, re.sub(r"\W+", "_", os.path.splitext(os.path.basename(path))[0]))
    return d

def _unique_token(name, all_names):
    """A plain word from the kernel name that matches only this kernel, for `ncu -k regex:<word>`."""
    tokens = sorted(set(re.findall(r"[A-Za-z0-9_]{8,}", name)), key=len, reverse=True)
    for t in tokens:
        if sum(1 for n in all_names if t in n) == 1:
            return t
    base = re.sub(r"^void\s+", "", name).split("(")[0]
    return re.escape(base).replace("\\:", ":").replace("\\<", "<")

def ncu_commands(all_k, region_k, top, start, run="run"):
    """Ready-to-run Nsight Compute commands for the heaviest kernels, with the right launch-skip."""
    names = {k[0] for k in all_k}
    out, seen = [], set()
    for g in top:
        if g["name"] in seen or g["avg_us"] < 5:      # tiny kernels: launch overhead, not kernel speed
            continue
        seen.add(g["name"])
        token = _unique_token(g["name"], names)
        pattern = re.compile(token)
        matching = [k for k in all_k if pattern.search(k[0])]          # same set of launches ncu's -k regex sees
        idx = [i for i, k in enumerate(matching) if k[1] >= start and k[0] == g["name"] and k[3] == g["grid"]]
        if not idx:
            continue
        skip = idx[len(idx) // 2]                     # a launch from the middle of the measured range
        label = re.sub(r"[^A-Za-z0-9]+", "_", f"{run}_{g['kind']}_{len(out) + 1}").lower()
        out.append(dict(label=label, kernel=short(g["name"]), kind=g["kind"], share=g["share"], grid=g["grid"],
                        command=(f"ncu --target-processes all --kernel-name-base demangled \\\n"
                                 f"    -k \"regex:{token}\" \\\n"
                                 f"    --launch-skip {skip} --launch-count 1 \\\n"
                                 f"    --section SpeedOfLight --section Occupancy --section LaunchStats --section MemoryWorkloadAnalysis \\\n"
                                 f"    -o {label} <your command>\n"
                                 f"ncu --import {label}.ncu-rep --csv --page details > {label}.csv")))
        if len(out) == 3:
            break
    return out

def esc_name(name):
    return re.sub(r"[<>&]", "", re.sub(r"\(.*", "", re.sub(r"^void\s+", "", name)))[:60]

def verdict_nsys(d, tokens=None):
    """Main limit, what is happening, and a prioritised list of what to do."""
    busy = 100 * d["busy_ms"] / d["wall_ms"] if d["wall_ms"] else 0
    fw, todo = d["framework"], []
    if d["graph_launches"] and d["graph_kernels"] == 0:
        return dict(limit="Unknown", status="warning", busy=None,
                    what="CUDA graphs were used, but the GPU work inside them was not recorded, so the GPU time cannot be judged.",
                    todo=["Profile again with <code>nsys profile --cuda-graph-trace=node …</code>"])
    tasks = (f"about {d['launches']/tokens:.0f} GPU tasks for every generated token" if tokens
             else f"{d['launches']:,} GPU tasks")
    avg_kernel_us = 1000 * d["busy_ms"] / d["n_kernels"] if d["n_kernels"] else 0
    launch_bound = d["n_kernels"] >= 200 and avg_kernel_us < 200      # many short kernels: launches are the cost
    if busy < 50 and not launch_bound:
        limit, status = "Time outside the kernels", "warning"
        what = (f"The GPU is idle {100-busy:.0f}% of the measured time, but it ran only {d['n_kernels']} kernels, so this is "
                f"not launch overhead. The time goes to work between kernels: memory copies, CPU code, allocation or start-up.")
        if d["memcpy_ms"] > 0.1 * d["wall_ms"]:
            todo.append(f"Copies between CPU and GPU take {100*d['memcpy_ms']/d['wall_ms']:.0f}% of the time. Keep data on the GPU "
                        "between kernels, use pinned host memory and cudaMemcpyAsync, and overlap copies with kernels in streams.")
    elif busy < 50:
        limit, status = "The CPU (launch overhead)", "critical"
        what = (f"The GPU is idle {100-busy:.0f}% of the time. The CPU sends {tasks}, one at a time, and the GPU "
                f"finishes each one faster than the CPU can send the next.")
        if fw == "pytorch":
            todo.append("<b>Serve the model with vLLM.</b> It records each generation step once as a CUDA graph and replays it "
                        "with a single launch, and adds continuous batching and a paged KV cache for many users. "
                        "For LLM serving this is usually several times faster.")
            todo.append("Staying in PyTorch / Hugging Face: use a static KV cache and "
                        "<code>torch.compile(model, mode=\"reduce-overhead\")</code>, which also uses CUDA graphs.")
        elif fw == "vllm":
            todo.append("<b>Remove <code>enforce_eager=True</code>.</b> vLLM then records each step as a CUDA graph and sends "
                        "it to the GPU in one go.")
        else:
            todo.append("<b>Record the repeated work as a CUDA graph</b> (stream capture, then <code>cudaGraphLaunch</code>), "
                        "or merge small kernels into fewer, larger ones.")
        if tokens and d["syncs"] / tokens > 2:
            todo.append(f"The CPU also waits for the GPU about {d['syncs']/tokens:.0f} times per token "
                        "(synchronize calls). Remove the ones that are not needed.")
    elif busy < 85 and not launch_bound:
        limit, status = "Mostly the GPU", "warning"
        what = (f"The GPU is busy {busy:.0f}% of the time. It ran only {d['n_kernels']} kernels, so the gaps are set-up, "
                f"copies or CPU work between kernels, not launch overhead. The kernels themselves take most of the time.")
    elif busy < 85:
        limit, status = "Partly the CPU, partly the GPU", "warning"
        what = f"The GPU is busy {busy:.0f}% of the time; there are still gaps where it waits for the CPU."
        todo.append("Close the remaining gaps first (CUDA graphs, fewer synchronizations), then speed up the slowest kernels.")
    else:
        limit, status = "The GPU (fully used)", "good"
        top = d["top"][0] if d["top"] else None
        what = (f"The GPU is busy {busy:.0f}% of the time, so the CPU is not the problem. "
                + (f"Of the GPU's working time, the biggest single kernel is a {top['kind']}, which takes {top['share']:.0f}% of it."
                   if top else ""))
        quantized = any(QUANTIZED.search(g["name"]) for g in d["top"])
        if top and top["kind"] == "matrix multiply" and fw in ("vllm", "pytorch", "tensorrt"):
            if quantized:
                todo.append("Matrix multiplies in LLM inference mostly read the model's weights, and this model's weights are "
                            "already 4-bit. To go faster, handle more requests at once (the weights are read once per step "
                            "for the whole batch), or use a faster GPU. " + TRADEOFF)
            else:
                todo.append(f"Matrix multiplies in LLM inference mostly read the model's weights. To go faster, handle more "
                            f"requests at once (the weights are read once per step for the whole batch), or use {quant_for(d['gpu'])}. "
                            + TRADEOFF)
        if quantized and tokens:
            head = next((g for g in d["top"] if g["kind"] == "matrix multiply" and not QUANTIZED.search(g["name"])
                         and g["count"] <= 2 * tokens and g["share"] >= 10), None)
            if head:
                todo.append(f"The model is quantized, but one full-precision matrix multiply runs about once per token and "
                            f"takes {head['share']:.0f}% of GPU time. This is likely the output layer (lm_head), which AWQ and "
                            f"GPTQ usually leave unquantized. It is part of the model, so the main lever is again a bigger batch.")
        if fw == "pytorch":
            todo.append("For serving many users, vLLM adds continuous batching and a paged KV cache on top of this.")
    if fw == "custom" and d.get("sms"):
        for g in d["top"][:4]:
            if not g["library"] and g["grid"] < d["sms"] and g["share"] >= 5:
                todo.insert(0, f"<b>{esc_name(g['name'])}</b> runs with only {g['grid']} block{'s' if g['grid'] != 1 else ''} of {g['block']} threads, on a GPU "
                               f"with {d['sms']} SMs, and takes {g['share']:.0f}% of GPU time: most of the GPU sits idle while it "
                               f"runs. Launch more blocks (for example one thread per element), so every SM gets work.")
    if d["memcpy_ms"] > 0.2 * d["wall_ms"] and not any("Copies between" in t for t in todo):
        todo.append(f"Copies between CPU and GPU take {100*d['memcpy_ms']/d['wall_ms']:.0f}% of the time. Keep data on the GPU, "
                    "or use pinned memory and asynchronous copies.")
    if d["ncu_commands"]:
        if busy < 50:
            todo.append("<i>Later, after fixing the above:</i> once the GPU no longer waits, the kernels themselves set the "
                        "speed. Profile the run again and upload it here; cuWise will then suggest Nsight Compute commands "
                        "for the slowest kernels.")
            d["ncu_commands"] = []                       # kernel deep-dives only matter once the GPU is busy
        else:
            todo.append("Find out <i>why</i> the slowest kernels are slow: run Nsight Compute on them (commands below) "
                        "and upload the .csv files here.")
    if not d["has_region"]:
        how = ("<code>nvtxRangePushA(\"generate\")</code> … <code>nvtxRangePop()</code> from <code>&lt;nvtx3/nvToolsExt.h&gt;</code>"
               if fw == "custom" else "<code>torch.cuda.nvtx.range_push(\"generate\")</code> … <code>range_pop()</code>")
        todo.append(f"Tip: wrap the part you care about in an NVTX range named “generate” ({how}) so start-up is left out.")
    return dict(limit=limit, status=status, what=what, todo=todo, busy=busy)

# --------------------------------------------------------------------------- Nsight Compute

def read_ncu(path):
    kernels = {}
    with open(path, errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        k = kernels.setdefault(r.get("ID", "0"), dict(name=r.get("Kernel Name", "?"), cc=_num(r.get("CC")),
                                                      metrics={}, units={}, rules=[]))
        if r.get("Metric Name") and r["Metric Name"] not in k["metrics"]:   # first value wins (% before GB/s)
            k["metrics"][r["Metric Name"]] = r.get("Metric Value", "")
            k["units"][r["Metric Name"]] = r.get("Metric Unit", "")
        if r.get("Rule Name") and r.get("Rule Description"):
            k["rules"].append(dict(rule=r["Rule Name"], text=r["Rule Description"].strip(), speedup=_num(r.get("Estimated Speedup"))))
    return [dict(path=path, **k) for k in kernels.values()]

def _own_kernel_verdict(base, k, g, note, access, mem, sm, dram, occ, waves, sms):
    """Rules for kernels the user wrote: they get code advice, based on what the kernel already does."""
    grid, block = g("Grid Size"), g("Block Size")
    shared = (g("Static Shared Memory Per Block") or 0) + (g("Dynamic Shared Memory Per Block") or 0)
    uses_shared = shared > 0
    coalesce = [a for a in access if "not coalesced" in a]
    others = [a for a in access if "not coalesced" not in a]
    if grid and sms and grid < sms:
        return dict(base, note=note, limit="Too few blocks", status="critical", access=[],
                    what=(f"It launches only {grid:.0f} block{'s' if grid != 1 else ''} of {block:.0f} threads on a GPU with {sms:.0f} SMs, so "
                          f"{sms - grid:.0f} SMs get no work at all and the busy ones can't hide memory latency. "
                          f"Memory is {mem:.0f}% busy, math {sm:.0f}%."),
                    todo=["Launch enough blocks to fill the GPU: typically one thread per element, "
                          "<code>&lt;&lt;&lt;(n + 255) / 256, 256&gt;&gt;&gt;</code>, or at least several blocks per SM "
                          "for a grid-stride loop."])
    if coalesce:
        return dict(base, note=note, limit="Uncoalesced memory access", status="critical", access=[],
                    what=(f"Nsight Compute reports uncoalesced global memory accesses: neighbouring threads touch addresses "
                          f"far apart, so most bytes in each memory transaction are wasted. DRAM is {dram:.0f}% busy, "
                          f"math {sm:.0f}%."),
                    todo=coalesce + others)
    if dram is not None and dram >= 80:
        return dict(base, note=note, limit="Memory speed (at the hardware limit)", status="good", access=[],
                    what=f"It already moves data at {dram:.0f}% of the GPU's maximum memory speed: for this amount of data, "
                         f"it is close to optimal.",
                    todo=["To go faster, move fewer bytes: use smaller data types (FP16/BF16 instead of FP32) where "
                          "accuracy allows, or fuse it with the kernel before or after it so the data is read only once."] + others)
    if sm >= 60 and mem >= 60 and dram is not None and dram < 30:
        todo = (["Stage tiles of the inputs in shared memory so each value loaded from memory is reused by many threads "
                 "(shared-memory tiling)."] if not uses_shared else
                ["Let each thread compute several outputs (register tiling, for example a 4×4 or 8×8 block per thread), "
                 "so each value loaded from shared memory feeds several multiply-adds.",
                 "Then use Tensor Cores: FP16 inputs with FP32 accumulation (WMMA or CUTLASS). On a T4 there is no TF32."])
        return dict(base, note=note, limit="On-chip loads and math (L1 / shared memory)", status="critical", access=[],
                    what=(f"The SM is {sm:.0f}% busy but DRAM only {dram:.0f}%: the data is reused from the caches, so the "
                          f"time goes to issuing on-chip loads and the math itself."
                          + (" The kernel already uses shared memory." if uses_shared else " The kernel doesn't use shared memory yet.")),
                    todo=todo + others)
    if mem >= 60 and mem > sm:
        todo = (["It already uses shared memory. To get closer to peak bandwidth, give each thread several elements "
                 "and use wider loads (for example <code>float4</code>), so more bytes are in flight per thread."]
                if uses_shared else
                ["Reuse data: load it once into shared memory (tiling) instead of reading it repeatedly from global memory.",
                 "Make neighbouring threads access neighbouring addresses (coalesced access)."])
        return dict(base, note=note, limit="Memory", status="critical", access=[],
                    what=f"It mostly waits for data from memory: memory {mem:.0f}% busy (DRAM {dram:.0f}%), math {sm:.0f}%.",
                    todo=todo + others)
    return None

def _verdict_ncu(k, gpu=None):
    m = k["metrics"]
    g = lambda key: _num(m.get(key))
    mem, sm, dram = g("Memory Throughput"), g("Compute (SM) Throughput"), g("DRAM Throughput")
    occ, occ_t, waves, sms = g("Achieved Occupancy"), g("Theoretical Occupancy"), g("Waves Per SM"), g("# SMs")
    lib = is_library(k["name"])
    base = dict(memory=mem, compute=sm, occupancy=occ, library=lib, kind=kernel_kind(k["name"]),
                duration=f"{m.get('Duration', '?')} {k['units'].get('Duration', '')}".strip(),
                grid=m.get("Grid Size", "?"), block=m.get("Block Size", "?"),
                advice=[r for r in sorted(k["rules"], key=lambda r: -(r["speedup"] or 0)) if r["speedup"]][:2])
    if g("Grid Size") is None or g("Duration") is None or mem is None or sm is None:
        return dict(base, limit="Unknown (incomplete profile)", status="warning",
                    what="Some measurements are missing; the profiled program probably stopped before Nsight Compute finished.",
                    todo=["Run Nsight Compute again and check that its progress reaches 100%."])
    clock = g("SM Frequency")
    note = (f"Measured at a locked {clock:.0f} MHz clock (Nsight Compute's default): trust the percentages, "
            "take real timings from Nsight Systems.") if clock and clock < 900 else ""
    access = []
    if not lib:
        texts = " ".join(r["text"].lower() for r in k["rules"])
        if re.search(r"uncoalesced|access pattern|bytes per sector|of the \d+ bytes transmitted per sector", texts):
            access.append("<b>Memory accesses are not coalesced:</b> neighbouring threads touch addresses far apart, so each "
                          "memory transaction carries mostly unused bytes. Make neighbouring threads access neighbouring "
                          "addresses, or stage the data through shared memory (for example, transpose via a shared tile).")
        if re.search(r"bank conflict", texts):
            access.append("<b>Shared-memory bank conflicts:</b> several threads of a warp hit the same memory bank and are "
                          "served one after another. Pad the shared array (for example <code>[32][33]</code> instead of "
                          "<code>[32][32]</code>) or change the access order.")
    base["access"] = access
    if not lib:
        v = _own_kernel_verdict(base, k, g, note, access, mem, sm, dram, occ, waves, sms)
        if v:
            return v
    if dram is not None and dram >= 80:
        return dict(base, note=note, limit="Memory speed (at the hardware limit)", status="good",
                    what=f"It already reads memory at {dram:.0f}% of the GPU's maximum speed. It cannot get faster on its own.",
                    todo=[f"Read fewer bytes: use {quant_for(gpu, k.get('cc'))}, or fuse this step with its neighbours."])
    slots = f", and only {occ:.0f}% of the GPU's thread slots are in use" if occ is not None and occ < 25 else ""
    if mem >= 60 and mem > sm:
        return dict(base, note=note, limit="Memory", status="critical",
                    what=f"It mostly waits for data from memory (memory {mem:.0f}% busy, math {sm:.0f}%){slots}.",
                    todo=["This is a library kernel, so you can't edit it. Give it more work per call: handle more requests at "
                          "once (a bigger batch), so each memory read is used for more results. " + TRADEOFF] if lib else
                         ["Load data once into shared memory and reuse it (tiling).",
                          "Make neighbouring threads read neighbouring addresses (coalesced access)."]
                         + (["Use fewer registers or shared memory per block so more threads fit on each SM."] if slots else []))
    if sm >= 60:
        return dict(base, note=note, limit="Math", status="critical",
                    what=f"Its math units are {sm:.0f}% busy; memory is {mem:.0f}% busy.",
                    todo=["Use lower precision (FP16, BF16 or INT8) so it runs on the faster Tensor Cores."] if lib else
                         ["Use Tensor Core instructions (FP16/BF16/INT8 MMA).", "Remove repeated calculations."])
    fill = (f" It fills only about {waves*100:.0f}% of the GPU's {sms:.0f} SMs." if waves is not None and waves < 1 else "")
    limiter = next((re.search(r"limited by ([^.]+)", r["text"]) for r in k["rules"] if r["rule"] == "TheoreticalOccupancy"), None)
    if occ is not None and occ <= 35:
        grid, why = g("Grid Size"), (f", because of {limiter.group(1).replace('the required amount of ', '')}" if limiter else "")
        per_sm = f" The grid has {grid:.0f} blocks for {sms:.0f} SMs, so about one block runs on each SM." if grid and sms and 0.8 <= grid / sms <= 1.2 else ""
        return dict(base, note=note, limit="Waiting on memory (too few threads to hide it)", status="critical",
                    what=(f"Memory is {mem:.0f}% busy and math {sm:.0f}%: the kernel spends most of its time waiting for data. "
                          f"Only {occ:.0f}% of the GPU's thread slots are in use{why}, and with so few threads each SM has "
                          f"nothing else to do while it waits.{per_sm}{fill}"),
                    todo=["This is a library kernel, so you can't change its design. Handle more requests at once (a bigger "
                          "batch): each block then does more work per weight it loads, which uses the waiting time better. " + TRADEOFF] if lib else
                         ["Use less shared memory or fewer registers per block so more blocks fit on each SM.",
                          "Launch more, smaller blocks so every SM has several to switch between.",
                          "Start loading the next data while computing on the current data (double buffering)."])
    return dict(base, note=note, limit="Too little work", status="critical",
                what=f"Neither memory ({mem:.0f}%) nor math ({sm:.0f}%) is busy: there is not enough work to keep the GPU busy.{fill}",
                todo=["Handle more requests at once (a bigger batch) so each call has more work. " + TRADEOFF] if lib else
                     ["Launch more blocks, or split the work into smaller pieces so every SM gets some."])

def verdict_ncu(k, gpu=None):
    v = _verdict_ncu(k, gpu)
    if v.get("access"):
        v["todo"] = v["access"] + [t for t in v["todo"]]
    return v

# --------------------------------------------------------------------------- compute-sanitizer

SAN_FIX = {
    "out of bounds": ("Reads or writes outside an array",
                      "Add a bounds check such as <code>if (i &lt; n)</code> before the access. This usually happens when "
                      "the grid has more threads than elements (n is not a multiple of the block size)."),
    "misaligned": ("Misaligned memory access", "Make sure pointers and offsets are aligned to the size being read (4, 8 or 16 bytes)."),
    "race": ("Race condition in shared memory",
             "Threads read shared memory that other threads of the block may not have written yet. Add "
             "<code>__syncthreads()</code> between the step that writes the shared array and the step that reads it "
             "(in a loop: inside the loop, after each step)."),
    "uninitialized": ("Reads memory that was never written", "Initialize the buffer (cudaMemset or a first kernel) before reading it."),
    "barrier": ("__syncthreads() not reached by all threads",
                "A __syncthreads() inside an if-branch that only some threads take can hang or break. Move it outside the branch."),
    "leak": ("Memory not freed", "Call cudaFree for every cudaMalloc."),
}

def read_sanitizer(path):
    with open(path, errors="replace") as fh:
        text = fh.read()
    tool = "racecheck" if "RACECHECK" in text.upper() or "Race reported" in text else (
           "synccheck" if "barrier" in text.lower() and "synccheck" in text.lower() else (
           "initcheck" if "Uninitialized" in text else "memcheck"))
    issues = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        l = line.lower()
        kind = None
        if re.search(r"invalid __(global|shared|local)__", l):
            kind = "misaligned" if "misaligned" in l else "out of bounds"
        elif "race reported" in l or "hazard" in l and "between" in l:
            kind = "race"
        elif "uninitialized" in l:
            kind = "uninitialized"
        elif "barrier" in l and ("divergent" in l or "error" in l):
            kind = "barrier"
        elif "leaked" in l:
            kind = "leak"
        if not kind:
            continue
        ctx = " ".join(lines[i:i + 4])
        kern = re.search(r"(?:at|in)\s+(?:0x[0-9a-f]+\s+in\s+)?([A-Za-z_]\w*)\(", ctx)
        loc = re.search(r"([\w./-]+\.(?:cu|cuh|cpp|h)):(\d+)", ctx)
        key = (kind, kern.group(1) if kern else "?", loc.group(2) if loc else "?")
        it = issues.setdefault(key, dict(kind=kind, kernel=key[1], file=loc.group(1) if loc else None,
                                         line=int(loc.group(2)) if loc else None, count=0, example=line.strip("= ").strip()))
        it["count"] += 1
    summary = re.search(r"ERROR SUMMARY:\s*(\d+)|RACECHECK SUMMARY:\s*([^\n]+)", text)
    return dict(path=path, tool=tool, issues=list(issues.values()), summary=summary.group(0) if summary else "")

def verdict_sanitizer(d, sources):
    out = []
    for it in d["issues"]:
        title, fix = SAN_FIX[it["kind"]]
        src = None
        if it["file"] and it["line"]:
            for name, lines in sources.items():
                if os.path.basename(it["file"]) == name and 0 < it["line"] <= len(lines):
                    src = lines[it["line"] - 1].rstrip()
        where = (f"line {it['line']} of {os.path.basename(it['file'])}" if it["line"] and it["file"] else "an unknown line")
        out.append(dict(title=title, kernel=it["kernel"], where=where, source=src, count=it["count"], fix=fix,
                        example=it["example"]))
    return out

# --------------------------------------------------------------------------- PyTorch profiler table

UNITS = {"us": 1e-3, "ms": 1.0, "s": 1000.0}

def _ms(text):
    m = re.fullmatch(r"([\d.]+)(us|ms|s)", text.strip())
    return float(m.group(1)) * UNITS[m.group(2)] if m else 0.0

def read_torch(path):
    rows, cpu, cuda = {}, 0.0, 0.0
    with open(path, errors="replace") as fh:
        lines = fh.readlines()
    for line in lines:
        if line.startswith("Self CPU time total:"):
            cpu = _ms(line.split(":")[1])
        elif line.startswith("Self CUDA time total:"):
            cuda = _ms(line.split(":")[1])
        cols = re.split(r"\s{2,}", line.strip())
        if cols and cols[-1].isdigit() and len(cols) in (7, 11):
            rows[cols[0]] = dict(cpu_total=_ms(cols[4]), cpu_avg=_ms(cols[5]), calls=int(cols[-1]),
                                 cuda_avg=_ms(cols[9]) if len(cols) == 11 else 0.0)
    return dict(path=path, rows=rows, cpu_ms=cpu, cuda_ms=cuda)

def verdict_torch(d):
    rows, cpu, cuda = d["rows"], d["cpu_ms"], d["cuda_ms"]
    if not cpu:
        return None
    if not cuda:
        mm = sum(rows[n]["cpu_total"] for n in ("aten::mm", "aten::addmm", "aten::bmm") if n in rows)
        return dict(limit="The CPU's math speed", status="critical", busy=None,
                    what=f"{100*mm/cpu:.0f}% of the time is matrix math running on the CPU. CPUs are slow at this.",
                    todo=["Run the model on a GPU, then profile it with Nsight Systems and upload the .sqlite file here."])
    busy = 100 * cuda / cpu
    if busy < 50:
        return dict(limit="The CPU (launch overhead)", status="critical", busy=busy,
                    what=f"The GPU is busy only about {busy:.0f}% of the time; it waits while the CPU launches small tasks one by one.",
                    todo=["<b>Serve the model with vLLM</b>, which replays each step as a CUDA graph.",
                          "Or use <code>torch.compile(model, mode=\"reduce-overhead\")</code>.",
                          "For a precise picture, profile with Nsight Systems and upload the .sqlite file."])
    return dict(limit="The GPU", status="good", busy=busy, what=f"The GPU is busy about {busy:.0f}% of the time.",
                todo=["Profile the slowest kernels with Nsight Compute and upload the .csv files here."])

# --------------------------------------------------------------------------- files

def detect(path):
    name = os.path.basename(path)
    if name.endswith(".sqlite"):
        return "nsys"
    if name.endswith((".nsys-rep", ".ncu-rep")):
        return name.rsplit(".", 1)[1]
    try:
        with open(path, errors="replace") as fh:
            head = fh.read(4000)
    except OSError:
        return None
    if name.endswith((".cu", ".cuh")):
        return "source"
    if "COMPUTE-SANITIZER" in head or "========= " in head and ("Invalid" in head or "Race" in head or "ERROR SUMMARY" in head):
        return "sanitizer"
    if name.endswith(".csv") and "Metric Name" in head and "Kernel Name" in head:
        return "ncu"
    if "==ERROR==" in head:
        return "ncu-error"
    if "==PROF==" in head:
        return "helper"                              # console log of a successful Nsight Compute run
    if "Self CPU time total" in head or ("Self CPU %" in head and "# of Calls" in head):
        return "torch"
    if name.endswith("_run.txt") or name == "setup.txt":
        return "helper"
    return None

def run_name(path):
    return re.sub(r"_(profile|run)$", "", os.path.splitext(os.path.basename(path))[0])

def analyze_files(paths, tokens=None):
    kinds = {p: detect(p) for p in paths}
    speed, prompts = {}, None
    for p, k in kinds.items():
        if k != "helper":
            continue
        with open(p, errors="replace") as fh:
            txt = fh.read()
        m = re.search(r"prompts:\s*(\d+)", txt)
        if m:
            prompts = int(m.group(1))
        m = re.search(r"(\d+) tokens in ([\d.]+) s = ([\d.]+) tokens/s", txt)
        if m:
            speed[run_name(p)] = dict(total=int(m.group(1)), tps=float(m.group(3)))

    def tok(name):
        if tokens:
            return tokens
        if name in speed and prompts:
            return speed[name]["total"] // prompts
        return None

    runs, kernels, cpu_runs, notes, gpu, bugs = [], [], [], [], None, []
    sources = {}
    for p, k in kinds.items():
        if k == "source":
            with open(p, errors="replace") as fh:
                sources[os.path.basename(p)] = fh.readlines()
    for p in sorted(paths):
        k, name = kinds[p], run_name(p)
        if k == "nsys":
            d = read_nsys(p)
            if not d:
                notes.append(f"{os.path.basename(p)}: no GPU kernels in this trace.")
                continue
            gpu = gpu or d["gpu"]
            d.update(name=name, tokens=tok(name), speed=speed.get(name, {}).get("tps"))
            d["verdict"] = verdict_nsys(d, d["tokens"])
            runs.append(d)
        elif k == "ncu":
            kernels += [dict(kk, name_file=name) for kk in read_ncu(p)]
        elif k == "torch":
            d = read_torch(p)
            v = verdict_torch(d)
            if v:
                cpu_runs.append(dict(d, name=name, verdict=v, speed=speed.get(name, {}).get("tps")))
        elif k == "sanitizer":
            d = read_sanitizer(p)
            bugs.append(dict(d, name=name, verdicts=verdict_sanitizer(d, sources)))
        elif k == "ncu-error":
            with open(p, errors="replace") as fh:
                msg = next((l.strip() for l in fh if "==ERROR==" in l), "an Nsight Compute message")
            notes.append(f"{os.path.basename(p)}: this is not Nsight Compute data, it contains an error: <code>{msg[:160]}</code>. "
                         "The profiling run did not create a report. Check the output of the ncu command: the "
                         "<code>==PROF==</code> lines should show the kernel being profiled up to 100%.")
        elif k == "nsys-rep" and not any(run_name(q) == name and kinds[q] == "nsys" for q in paths):
            notes.append(f"{os.path.basename(p)}: cuWise reads the .sqlite version. Run "
                         f"<code>nsys export --type sqlite {os.path.basename(p)}</code> and upload the .sqlite file.")
        elif k == "ncu-rep" and not any(run_name(q) == name and kinds[q] == "ncu" for q in paths):
            notes.append(f"{os.path.basename(p)}: export it first with <code>ncu --import {os.path.basename(p)} --csv "
                         f"--page details &gt; {name}.csv</code> and upload the .csv file.")
    for k in kernels:
        k["verdict"] = verdict_ncu(k, gpu)
    profiled = {re.sub(r"^void\s+", "", k["name"]).split("(")[0].split("<")[0] for k in kernels}
    for r in runs:                                  # no commands for kernels already profiled in this upload
        r["ncu_commands"] = [x for x in r["ncu_commands"]
                             if re.sub(r"^void\s+", "", x["kernel"]).split("(")[0].split("<")[0].rstrip("…") not in profiled]
        if not r["ncu_commands"] and kernels:
            r["verdict"]["todo"] = [("The slowest kernels are already profiled: see the kernel close-ups below for why each one "
                                     "is slow and what to change.") if "commands below" in t else t for t in r["verdict"]["todo"]]
    return dict(runs=runs, kernels=kernels, cpu_runs=cpu_runs, notes=notes, gpu=gpu, bugs=bugs)

def summary_items(result, limit=4):
    """One self-contained item per run (or per kernel if no runs): label, facts for the LLM, plain fallback."""
    strip = lambda t: html.unescape(re.sub(r"<[^>]+>", "", t))
    items = []
    for b in result.get("bugs", []):
        for x in b["verdicts"][:2]:
            items.append(dict(label=f"bug in {x['kernel']}", bug=True, facts=f"{x['title']} at {x['where']}. Fix: {strip(x['fix'])}",
                              fallback=f"{x['title']} at {x['where']}. {strip(x['fix'])}"))
    for r in result["runs"]:
        v = r["verdict"]
        items.append(dict(label=r["name"].replace("_", " "),
                          facts=f"Main limit: {v['limit']}. {v['what']} First thing to do: {strip(v['todo'][0]) if v['todo'] else ''}",
                          fallback=f"Main limit: {v['limit']}. {v['what']}"))
    for r in result["cpu_runs"]:
        v = r["verdict"]
        items.append(dict(label=r["name"].replace("_", " "),
                          facts=f"Main limit: {v['limit']}. {v['what']} First thing to do: {strip(v['todo'][0])}",
                          fallback=f"Main limit: {v['limit']}. {v['what']}"))
    if not items:
        for k in result["kernels"]:
            v = k["verdict"]
            items.append(dict(label=f"{v['kind']} kernel ({k['name_file']})",
                              facts=f"Main limit: {v['limit']}. {v['what']} First thing to do: {strip(v['todo'][0])}",
                              fallback=f"Main limit: {v['limit']}. {v['what']}"))
    return items[:limit]

def numbers_ok(text, facts):
    """True if every number in the LLM's text also appears in the facts it was given."""
    allowed = set(re.findall(r"\d+(?:[.,]\d+)?", facts))
    return all(n in allowed for n in re.findall(r"\d+(?:[.,]\d+)?", text))
