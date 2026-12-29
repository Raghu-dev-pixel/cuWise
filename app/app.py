"""cuWise web app: upload GPU profiling logs, see the bottlenecks and what to do, right on the page.

Runs entirely on the CPU. The analysis is pure code (instant). The optional summary in simple
words comes from a small local LLM run with llama.cpp; set CUWISE_MODEL_REPO / CUWISE_MODEL_FILE
to use a different GGUF model.
"""
import os, tempfile, zipfile
import gradio as gr
import cuwise_core as core
import cuwise_view as view

MODEL_REPO = os.environ.get("CUWISE_MODEL_REPO", "Qwen/Qwen2.5-3B-Instruct-GGUF")
MODEL_FILE = os.environ.get("CUWISE_MODEL_FILE", "qwen2.5-3b-instruct-q4_k_m.gguf")
MAX_UNZIPPED = 500 * 1024 * 1024
KEEP = (".sqlite", ".csv", ".txt", ".nsys-rep", ".ncu-rep", ".cu", ".cuh")
_llm = None

def load_llm():
    global _llm
    if _llm is None:
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama
        _llm = Llama(model_path=hf_hub_download(MODEL_REPO, MODEL_FILE), n_ctx=4096,
                     n_threads=os.cpu_count() or 2, verbose=False)
    return _llm

def explain(facts, bug=False):
    """Rewrite ONE item's findings in 2 sentences. The model never sees other items, so it cannot mix them up."""
    task = ("what the bug is and how to fix it" if bug else "what limits its speed and what to do first")
    prompt = (f"Rewrite these findings in at most 2 short, simple sentences for an engineer: {task}. Use only these facts. "
              "Do not add numbers that are not in the facts.\n\nFindings: " + facts)
    out = load_llm().create_chat_completion(
        messages=[{"role": "system", "content": "You are cuWise, a clear and careful GPU performance assistant."},
                  {"role": "user", "content": prompt}], max_tokens=120, temperature=0.1)
    return out["choices"][0]["message"]["content"].strip()

def summarize(result):
    lines = []
    for it in core.summary_items(result):
        try:
            text = explain(it["facts"], it.get("bug", False))
            if not core.numbers_ok(text, it["facts"]):     # the model added a number we never measured
                text = it["fallback"]
        except Exception:
            text = it["fallback"]
        lines.append(f"- **{it['label']}:** {text}")
    return "**In short**\n" + "\n".join(lines)

def collect(files, workdir):
    """Uploaded files, with zips unpacked safely (flattened, size-limited)."""
    paths = []
    for f in files or []:
        src = f if isinstance(f, str) else f.name
        if src.lower().endswith(".zip"):
            with zipfile.ZipFile(src) as z:
                if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
                    raise gr.Error("This zip expands to more than 500 MB. Upload only the .sqlite, .csv and .txt files.")
                for i in z.infolist():
                    name = os.path.basename(i.filename)
                    if i.is_dir() or name.startswith(".") or not name.endswith(KEEP):
                        continue
                    dest = os.path.join(workdir, name)
                    with z.open(i) as s, open(dest, "wb") as d:
                        d.write(s.read())
                    paths.append(dest)
        elif src.endswith(KEEP):
            paths.append(src)
    return paths

def analyze(files, tokens, use_llm):
    if not files:
        raise gr.Error("Upload an Nsight Systems .sqlite, Nsight Compute .csv files, or a .zip of your logs folder.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        result = core.analyze_files(collect(files, tmp), int(tokens) if tokens else None)
    page, cmds = view.render(result), view.commands_text(result)
    code = gr.update(value=cmds, visible=bool(cmds))
    found = result["runs"] or result["kernels"] or result["cpu_runs"] or result.get("bugs")
    if not use_llm or not found:
        yield page, gr.update(value="", visible=False), code
        return
    yield page, gr.update(value="*Writing a short summary with the local model (on the CPU, this can take a minute)…*",
                          visible=True), code
    try:
        load_llm()
    except Exception as e:                                         # the analysis stays complete without the LLM
        yield page, gr.update(value=f"*The short summary is not available ({type(e).__name__}); everything below is complete without it.*",
                              visible=True), code
        return
    yield page, gr.update(value=summarize(result), visible=True), code

with gr.Blocks(title="cuWise") as demo:
    gr.Markdown("# cuWise\nUpload your GPU profiling logs. cuWise shows **where the time goes, which kernels are slow, and what to do**.")
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            files = gr.File(label="Logs: .zip, Nsight Systems .sqlite, Nsight Compute .csv, compute-sanitizer / PyTorch profiler .txt, your .cu source",
                            file_count="multiple", file_types=[".zip", ".sqlite", ".csv", ".txt", ".cu"])
            go = gr.Button("Analyze", variant="primary")
            with gr.Accordion("Options", open=False):
                tokens = gr.Number(label="Tokens generated per request", precision=0,
                                   info="Optional. Lets cuWise report GPU tasks per token.")
                use_llm = gr.Checkbox(value=True, label="Add a short summary in simple words (local LLM on the CPU)")
            gr.Markdown("**How to get the files**  \n"
                        "1. `nsys profile -o run <your command>` then `nsys stats run.nsys-rep` → upload **run.sqlite**  \n"
                        "2. cuWise suggests Nsight Compute commands for the slowest kernels → upload their **.csv** files  \n"
                        "Your files are analyzed on this machine and not stored.")
        with gr.Column(scale=3):
            summary = gr.Markdown(visible=False)
            page = gr.HTML()
            cmds = gr.Code(label="Next step: profile the slowest kernels with Nsight Compute", language="shell",
                           visible=False, interactive=False)
    go.click(analyze, [files, tokens, use_llm], [page, summary, cmds])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
