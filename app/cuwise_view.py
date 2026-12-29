"""cuWise view: draw analysis results as HTML cards, bars and lists (shown directly on the page)."""
import html
from cuwise_core import FRAMEWORKS, short

CSS = """
<style>
.cw { --surface:#ffffff; --card:#f7f7f8; --line:#e4e4e7; --text:#191919; --muted:#666666; --series:#257de0; --idle:#d4d4d8;
      --good:#0aac23; --warning:#fbb315; --critical:#dc3c3d; --code:#f1f1f3;
      color:var(--text); font-family:inherit; line-height:1.45; }
.dark .cw { --surface:#191919; --card:#222225; --line:#34343a; --text:#efefef; --muted:#9c9c9c; --series:#338ced;
            --idle:#4a4a50; --code:#2b2b30; }
.cw h2 { font-size:1.25rem; margin:0 0 4px; } .cw h3 { font-size:1rem; margin:18px 0 8px; }
.cw .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin:0 0 18px; }
.cw .sub { color:var(--muted); font-size:.9rem; margin-bottom:14px; }
.cw .tiles { display:flex; gap:12px; flex-wrap:wrap; margin:6px 0 14px; }
.cw .tile { background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:120px; }
.cw .tile .l { color:var(--muted); font-size:.8rem; } .cw .tile .v { font-size:1.5rem; font-weight:600; }
.cw .seg { display:flex; gap:2px; height:14px; border-radius:4px; overflow:hidden; margin:6px 0 4px; }
.cw .seg div { height:100%; }
.cw .legend { display:flex; gap:16px; font-size:.82rem; color:var(--muted); }
.cw .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
.cw .limit { display:flex; align-items:center; gap:10px; border-left:4px solid var(--c); background:var(--surface);
             border-radius:8px; padding:10px 14px; margin:12px 0; }
.cw .limit .tag { font-size:.78rem; color:var(--muted); } .cw .limit .name { font-weight:600; }
.cw .icon { width:22px; height:22px; border-radius:50%; background:var(--c); color:#fff; display:flex; align-items:center;
            justify-content:center; font-weight:700; font-size:.8rem; flex:none; }
.cw ol { margin:4px 0 0 0; padding-left:20px; } .cw li { margin:6px 0; }
.cw code { background:var(--code); padding:1px 5px; border-radius:4px; font-size:.85em; }
.cw .bars { display:grid; grid-template-columns:minmax(160px, 38%) 1fr; gap:8px 12px; align-items:center; }
.cw .bl { font-size:.85rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.cw .bl small { color:var(--muted); display:block; font-size:.75rem; }
.cw .track { display:flex; align-items:center; gap:8px; }
.cw .bar { height:14px; background:var(--series); border-radius:0 4px 4px 0; min-width:2px; }
.cw .bv { font-size:.8rem; color:var(--muted); white-space:nowrap; }
.cw .meters .bar { background:var(--series); }
.cw .note { color:var(--muted); font-size:.82rem; margin-top:10px; }
.cw details { margin-top:10px; } .cw summary { cursor:pointer; color:var(--muted); font-size:.85rem; }
.cw .pill { display:inline-block; font-size:.75rem; border:1px solid var(--line); border-radius:999px; padding:1px 9px;
            margin-left:6px; color:var(--muted); vertical-align:2px; }
</style>
"""

STATUS = {"critical": ("critical", "!"), "warning": ("warning", "?"), "good": ("good", "✓")}

def esc(s):
    return html.escape(str(s))

def tile(label, value):
    return f'<div class="tile"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div></div>'

def limit_box(v):
    color, icon = STATUS.get(v["status"], STATUS["warning"])
    return (f'<div class="limit" style="--c:var(--{color})"><div class="icon" aria-hidden="true">{icon}</div>'
            f'<div><div class="tag">Main limit</div><div class="name">{esc(v["limit"])}</div></div></div>')

def todo_list(items):
    return "<ol>" + "".join(f"<li>{i}</li>" for i in items) + "</ol>"   # items are trusted HTML built in cuwise_core

def bar_rows(rows, max_value=100):
    """rows: (label, sublabel, value, value_text, tooltip). Single series, one hue."""
    out = ['<div class="bars">']
    for label, sub, value, text, tip in rows:
        w = max(0.0, min(100.0, 100 * (value or 0) / max_value))
        out.append(f'<div class="bl" title="{esc(tip)}">{esc(label)}<small>{esc(sub)}</small></div>'
                   f'<div class="track" title="{esc(tip)}"><div class="bar" style="width:{w:.1f}%"></div>'
                   f'<span class="bv">{esc(text)}</span></div>')
    return "".join(out) + "</div>"

def run_card(r):
    v = r["verdict"]
    title = r["name"].replace("_", " ")
    sub = f'{esc(FRAMEWORKS[r["framework"]])} · {esc(r["gpu"] or "GPU")} · measured over {esc(r["scope"])}'
    tiles = []
    if r.get("speed"):
        tiles.append(tile("Speed", f'{r["speed"]:g} tokens/s'))
    if v.get("busy") is not None:
        tiles.append(tile("GPU busy", f'{v["busy"]:.0f}%'))
    tiles.append(tile("Measured time", f'{r["wall_ms"]:,.0f} ms'))
    tiles.append(tile("GPU tasks per token", f'{r["launches"]/r["tokens"]:,.0f}') if r.get("tokens")
                 else tile("Kernels run", f'{r["n_kernels"]:,}'))
    if r["graph_launches"]:
        tiles.append(tile("CUDA graph launches", f'{r["graph_launches"]:,}'))
    busy_html = ""
    if v.get("busy") is not None:
        b = v["busy"]
        busy_html = (f'<h3>Where the time goes</h3><div class="seg" role="img" aria-label="GPU busy {b:.0f}%, idle {100-b:.0f}%">'
                     f'<div style="width:{b:.1f}%;background:var(--series)" title="GPU busy {b:.0f}%"></div>'
                     f'<div style="width:{100-b:.1f}%;background:var(--idle)" title="GPU idle {100-b:.0f}%"></div></div>'
                     f'<div class="legend"><span><span class="sw" style="background:var(--series)"></span>GPU working {b:.0f}%</span>'
                     f'<span><span class="sw" style="background:var(--idle)"></span>GPU idle, waiting {100-b:.0f}%</span></div>')
    kernels = ""
    if r["top"] and v.get("busy") is not None:
        rows = [(g["kind"].capitalize(), short(g["name"], 48), g["share"], f'{g["share"]:.0f}% · {g["count"]:,}× · {g["avg_us"]:.0f} µs',
                 f'{g["name"]}\ngrid {g["grid"]} block{"" if str(g["grid"]) == "1" else "s"} × {g["block"]} threads') for g in r["top"][:5]]
        kernels = ('<h3>Slowest kernels <span class="pill">share of GPU time · launches · time per launch</span></h3>'
                   + bar_rows(rows, max(g["share"] for g in r["top"][:5])))
    return (f'<div class="card"><h2>{esc(title)}</h2><div class="sub">{sub}</div><div class="tiles">{"".join(tiles)}</div>'
            f'{limit_box(v)}<p><b>What\'s happening:</b> {esc(v["what"])}</p><h3>What to do</h3>{todo_list(v["todo"])}'
            f'{busy_html}{kernels}</div>')

def kernel_card(k):
    v = k["verdict"]
    meters = []
    for label, val in (("Memory busy", v["memory"]), ("Math busy", v["compute"]), ("Thread slots in use", v["occupancy"])):
        if val is not None:
            meters.append((label, "", val, f"{val:.0f}%", f"{label}: {val:.0f}% of the GPU's maximum"))
    advice = ""
    if v.get("advice"):
        advice = ("<details><summary>Nsight Compute's own advice</summary>"
                  + "".join(f'<p>{esc(a["text"])} <span class="pill">up to {a["speedup"]:.0f}% faster</span></p>' for a in v["advice"])
                  + "</details>")
    lib = "library kernel (cuBLAS / CUTLASS / PyTorch / vLLM)" if v["library"] else "your own kernel"
    return (f'<div class="card"><h2>{esc(v["kind"].capitalize())}{"" if v["kind"].endswith("kernel") else " kernel"} <span class="pill">{esc(k["name_file"])}</span></h2>'
            f'<div class="sub" title="{esc(k["name"])}">{esc(short(k["name"], 90))} · {esc(lib)}<br>'
            f'{esc(v["duration"])} per launch · grid {esc(v["grid"])} block{"" if str(v["grid"]).strip() == "1" else "s"} × {esc(v["block"])} threads</div>'
            f'{limit_box(v)}<p><b>What\'s happening:</b> {esc(v["what"])}</p><h3>What to do</h3>{todo_list(v["todo"])}'
            + (f'<h3>How busy each part of the GPU is</h3><div class="meters">{bar_rows(meters)}</div>' if meters else "")
            + (f'<div class="note">{esc(v["note"])}</div>' if v.get("note") else "") + advice + "</div>")

def cpu_card(r):
    v = r["verdict"]
    tiles = (tile("Speed", f'{r["speed"]:g} tokens/s') if r.get("speed") else "") + tile("CPU time", f'{r["cpu_ms"]/1000:.1f} s')
    return (f'<div class="card"><h2>{esc(r["name"].replace("_", " "))}</h2><div class="sub">PyTorch profiler table</div>'
            f'<div class="tiles">{tiles}</div>{limit_box(v)}<p><b>What\'s happening:</b> {esc(v["what"])}</p>'
            f'<h3>What to do</h3>{todo_list(v["todo"])}</div>')

def bug_card(b):
    rows = []
    for x in b["verdicts"]:
        src = (f'<pre style="background:var(--code);padding:8px 10px;border-radius:6px;margin:6px 0;white-space:pre-wrap">'
               f'{esc(x["where"])}:  {esc(x["source"].strip())}</pre>') if x["source"] else ""
        rows.append(f'<div class="limit" style="--c:var(--critical)"><div class="icon" aria-hidden="true">!</div><div>'
                    f'<div class="tag">{esc(x["kernel"])} · {esc(x["where"])} · reported {x["count"]}×</div>'
                    f'<div class="name">{esc(x["title"])}</div></div></div>{src}<p><b>What to do:</b> {x["fix"]}</p>')
    body = "".join(rows) if rows else '<p>No errors found.</p>'
    status = f'<span class="pill">{esc(b["summary"])}</span>' if b["summary"] else ""
    return (f'<div class="card"><h2>Correctness check: compute-sanitizer {esc(b["tool"])} {status}</h2>'
            f'<div class="sub">{esc(b["name"])} · fix these before optimizing: a fast kernel that is wrong is not useful.</div>{body}</div>')

def compare_card(runs):
    with_speed = [r for r in runs if r.get("speed")]
    if len(runs) < 2:
        return ""
    if len(with_speed) == len(runs):
        top = max(r["speed"] for r in runs)
        rows = [(r["name"].replace("_", " "), FRAMEWORKS[r["framework"]], r["speed"], f'{r["speed"]:g} tokens/s',
                 f'{r["name"]}: {r["speed"]:g} tokens/s') for r in runs]
        chart = bar_rows(rows, top)
    else:
        top = max(r["wall_ms"] for r in runs)
        rows = [(r["name"].replace("_", " "), FRAMEWORKS[r["framework"]], r["wall_ms"], f'{r["wall_ms"]:,.0f} ms',
                 f'{r["name"]}: {r["wall_ms"]:,.0f} ms') for r in runs]
        chart = bar_rows(rows, top)
    slow, fast = max(runs, key=lambda r: r["wall_ms"]), min(runs, key=lambda r: r["wall_ms"])
    saved = slow["wall_ms"] - fast["wall_ms"]
    idle = (slow["wall_ms"] - slow["busy_ms"]) - (fast["wall_ms"] - fast["busy_ms"])
    why = ("mostly because the GPU stopped waiting for the CPU" if idle > saved / 2 else "mostly because the kernels got faster")
    head = (f'{esc(fast["name"].replace("_", " "))} is {slow["wall_ms"]/fast["wall_ms"]:.1f}× faster than '
            f'{esc(slow["name"].replace("_", " "))}, {why}.')
    label = "Speed" if len(with_speed) == len(runs) else "Measured time (shorter is better)"
    return (f'<div class="card"><h2>Comparison</h2><div class="sub">Only meaningful if the runs did the same work.</div>'
            f'<p><b>{head}</b></p><h3>{label}</h3>{chart}</div>')

def render(result):
    parts = [CSS, '<div class="cw">']
    if not (result["runs"] or result["kernels"] or result["cpu_runs"] or result.get("bugs")):
        parts.append('<div class="card"><h2>Nothing to analyze yet</h2><p>Upload an Nsight Systems trace (.sqlite), Nsight Compute '
                     'exports (.csv), a PyTorch profiler table (.txt), or a .zip of a logs folder.</p></div>')
    parts += [bug_card(b) for b in result.get("bugs", [])]
    parts.append(compare_card(result["runs"]))
    parts += [run_card(r) for r in result["runs"]]
    parts += [cpu_card(r) for r in result["cpu_runs"]]
    if result["kernels"]:
        parts.append('<h2 style="margin:8px 0 12px">Kernel close-ups (Nsight Compute)</h2>')
        parts += [kernel_card(k) for k in result["kernels"]]
    if result["notes"]:
        parts.append('<div class="card"><h2>Files not analyzed</h2><ul>' + "".join(f"<li>{n}</li>" for n in result["notes"]) + "</ul></div>")
    parts.append("</div>")
    return "".join(parts)

def commands_text(result):
    """All suggested Nsight Compute commands, for a copyable code box."""
    blocks = []
    for r in result["runs"]:
        for c in r["ncu_commands"]:
            blocks.append(f"# {r['name']}: {c['kind']} ({c['share']:.0f}% of GPU time), grid {c['grid']}\n"
                          f"# {c['kernel']}\n{c['command']}")
    if blocks:
        blocks.insert(0, "# Replace <your command> with the same command you profiled with nsys (e.g. python app.py).\n"
                         "# The --launch-skip values assume the program runs the same way as in that trace.")
    return "\n\n".join(blocks)
