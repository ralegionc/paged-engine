"""One decode step on a timeline: host launches and GPU kernels, eager vs CUDA graphs.

    python bench/plot_timeline.py results/nsys_eager.sqlite results/nsys_graphs.sqlite --labels eager graphs

Reads Nsight Systems SQLite exports (nsys export --type sqlite) or torch.profiler Chrome
traces (.json). Each input must hold steps marked "step <i>" (bench/nsys_steps.py); a
"<name>.steps.json" next to it says which steps were pure decode.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAUNCH_APIS = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch",
               "cuGraphLaunch", "cudaMemcpyAsync", "cudaMemsetAsync")


def _strings(con):
    return dict(con.execute("SELECT id, value FROM StringIds"))


def read_sqlite(path):
    con = sqlite3.connect(path)
    names = _strings(con)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kernels = [(s, e, names.get(n, "?")) for s, e, n in con.execute(
        "SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
    for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if t in tables:
            kernels += [(s, e, t.split("_")[-1].lower()) for s, e in con.execute(f"SELECT start, end FROM {t}")]
    api = [(s, e, names.get(n, "?")) for s, e, n in con.execute(
        "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME")]
    cols = [r[1] for r in con.execute("PRAGMA table_info(NVTX_EVENTS)")]
    text = "COALESCE(text, (SELECT value FROM StringIds WHERE id = textId))" if "textId" in cols else "text"
    steps = [(s, e, t) for s, e, t in con.execute(f"SELECT start, end, {text} FROM NVTX_EVENTS WHERE end IS NOT NULL")
             if t and t.startswith("step ")]
    return kernels, api, steps


def read_kineto(path):
    ev = json.loads(Path(path).read_text())["traceEvents"]
    us = lambda e: (int(e["ts"] * 1000), int((e["ts"] + e.get("dur", 0)) * 1000))  # noqa: E731
    kernels = [(*us(e), e["name"]) for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    api = [(*us(e), e["name"]) for e in ev if e.get("cat") == "cuda_runtime"]
    steps = [(*us(e), e["name"]) for e in ev if e.get("cat") == "user_annotation" and e["name"].startswith("step ")]
    return kernels, api, steps


def load(path):
    return read_sqlite(path) if str(path).endswith((".sqlite", ".db")) else read_kineto(path)


def busy_ns(intervals):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0)


def pick_step(path, steps, kind="decode"):
    side = Path(str(path).rsplit(".", 1)[0] + ".steps.json")
    kinds = {}
    if side.exists():
        kinds = {f"step {s['step']}": s for s in json.loads(side.read_text())["steps"]}
    steps = sorted(steps)
    for s, e, name in steps[2:]:  # skip the first steps of the window
        if not kinds or kinds.get(name, {}).get("kind") == kind:
            return s, e, name, kinds.get(name, {})
    s, e, name = steps[-1]
    return s, e, name, kinds.get(name, {})


def step_stats(kernels, api, s, e):
    ks = [(max(a, s), min(b, e), n) for a, b, n in kernels if b > s and a < e]
    launches = [x for x in api if s <= x[0] < e and x[2].split("_v")[0] in LAUNCH_APIS]
    return ks, launches, {"step_ms": (e - s) / 1e6, "gpu_busy_ms": busy_ns([(a, b) for a, b, _ in ks]) / 1e6,
                          "gpu_ops": len(ks), "host_launch_calls": len(launches)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--out", default="results/fig_timeline.png")
    ap.add_argument("--kind", default="decode")
    args = ap.parse_args()
    labels = args.labels or [Path(t).stem for t in args.traces]
    rows, summary = [], {}
    for path, label in zip(args.traces, labels):
        kernels, api, steps = load(path)
        s, e, name, info = pick_step(path, steps, args.kind)
        ks, launches, st = step_stats(kernels, api, s, e)
        st.update(step=name, **{k: info[k] for k in ("kind", "num_seqs", "graph") if k in info})
        summary[label] = st
        rows.append((label, s, ks, launches, st))
        print(label, st)
    xmax = max(r[4]["step_ms"] for r in rows)
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 1.55 * len(rows) + 0.6), sharex=True, squeeze=False)
    for ax, (label, s0, ks, launches, st) in zip(axes[:, 0], rows):
        for a, b, _ in launches:
            ax.broken_barh([((a - s0) / 1e6, max((b - a) / 1e6, xmax / 2500))], (1.15, 0.7), color="#a6a6a6")
        ax.broken_barh([((a - s0) / 1e6, max((b - a) / 1e6, xmax / 2500)) for a, b, _ in ks], (0.15, 0.7), color="#257de0")
        ax.set_yticks([0.5, 1.5], ["GPU kernels", "host launches"])
        ax.set_ylim(0, 2)
        ax.set_title(f"{label}: {st['step_ms']:.1f} ms step, GPU busy {st['gpu_busy_ms']:.1f} ms "
                     f"({100 * st['gpu_busy_ms'] / st['step_ms']:.0f}%), {st['gpu_ops']} GPU ops, "
                     f"{st['host_launch_calls']} launch calls", loc="left", fontsize=9.5)
        ax.grid(axis="y", visible=False)
    axes[-1, 0].set_xlim(0, xmax * 1.01)
    axes[-1, 0].set_xlabel("ms from the start of one pure-decode step")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
