"""Figures for the README from results/*.json. Writes results/figures/*.png."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated default categorical palette (slots 1-2) and neutral inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {"ours": "paged-engine", "hf": "HF static batching", "vllm": "vLLM", "vllm-eager": "vLLM (no CUDA graphs)"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK, "legend.frameon": False,
})
OUT = Path("results/figures")


def load(pattern: str) -> list[dict]:
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(pattern))]


def throughput() -> None:
    rows = load("results/throughput_*.json")
    if not rows:
        return
    order = ["hf", "ours", "vllm-eager", "vllm"]
    rows.sort(key=lambda r: order.index(r["engine"]) if r["engine"] in order else 99)
    names = [LABELS.get(r["engine"], r["engine"]) for r in rows]
    vals = [r["output_tokens_per_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(rows) + 1.2))
    bars = ax.barh(names, vals, color=[ORANGE if r["engine"] == "ours" else BLUE for r in rows], height=0.6)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for b, v in zip(bars, vals):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {v:,.0f}", va="center", color=INK)
    ax.set_xlabel("output tokens / s")
    r0 = rows[0]
    ax.set_title(f"Offline throughput: {r0['num_requests']} ShareGPT requests, {r0['model'].split('/')[-1]}, "
                 f"{r0['env'].get('gpu', 'CPU')}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "throughput.png", dpi=160)
    plt.close(fig)


def serving() -> None:
    rows = load("results/serving_*.json")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for engine, color in (("ours", ORANGE), ("vllm", BLUE)):
        pts = sorted((r for r in rows if r["engine"] == engine), key=lambda r: r["rate"])
        if not pts:
            continue
        rates = [r["rate"] for r in pts]
        for ax, key in zip(axes, ("ttft_s", "tpot_s")):
            ys = [1000 * r[key]["p50"] for r in pts]
            ax.plot(rates, ys, color=color, lw=2, marker="o", ms=5, label=LABELS[engine])
            ax.annotate(LABELS[engine], (rates[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9)
    for ax, title in zip(axes, ("Time to first token, median (ms)", "Time per output token, median (ms)")):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("arrival rate (requests / s)")
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "serving.png", dpi=160)
    plt.close(fig)


def step_trace() -> None:
    rows = [r for r in load("results/throughput_ours.json") if r.get("step_trace")]
    if not rows:
        return
    trace = rows[0]["step_trace"][:300]
    xs = range(len(trace))
    decode = [s["decode_tokens"] for s in trace]
    prefill = [s["prefill_tokens"] for s in trace]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(xs, decode, width=1.0, color=BLUE, label="decode tokens", linewidth=0)
    ax.bar(xs, prefill, bottom=decode, width=1.0, color=ORANGE, label="prefill tokens", linewidth=0)
    ax.set_xlabel("engine step")
    ax.set_ylabel("tokens in step")
    ax.set_title("First 300 steps: prefill chunks ride along with running decodes", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=2)
    fig.tight_layout()
    fig.savefig(OUT / "step_trace.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    throughput()
    serving()
    step_trace()
    print(f"figures in {OUT}")
