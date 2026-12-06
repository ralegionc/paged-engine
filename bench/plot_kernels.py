"""Figures for results/kernels_<gpu>.json.

    python bench/plot_kernels.py results/kernels_T4.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"torch": "#a6a6a6", "torch-memeff": "#4d4d4d", "triton": "#257de0", "cuda": "#f47230"}
LABELS = {"torch": "gather + SDPA (before)", "torch-memeff": "gather + mem-efficient SDPA",
          "triton": "Triton fused", "cuda": "CUDA fused"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 150,
})


def _base(variant):
    return variant.removesuffix("-nosplit")


def style(variant):
    return dict(color=COLORS[_base(variant)], lw=2, ls="--" if variant.endswith("nosplit") else "-",
                marker="s" if variant == "torch-memeff" else "o", ms=4)


def label(variant):
    return LABELS[_base(variant)] + (", no split-K" if variant.endswith("nosplit") else "")


def main(path):
    res = json.loads(Path(path).read_text())
    rows = [r for r in res["rows"] if "gbps" in r]
    out = Path(path).parent
    copy = res["copy_gbps"]
    gpu = res["gpu"]

    # 1. Effective bandwidth vs batch, one panel per context length (Qwen2.5-0.5B shapes, ragged lengths).
    main_rows = [r for r in rows if r["sweep"] == "main"]
    ctxs = sorted({r["ctx"] for r in main_rows})
    fig, axes = plt.subplots(1, len(ctxs), figsize=(3.2 * len(ctxs), 3.4), sharey=True)
    for ax, ctx in zip(np.atleast_1d(axes), ctxs):
        for var in ["torch", "torch-memeff", "triton-nosplit", "cuda-nosplit", "triton", "cuda"]:
            pts = sorted((r["batch"], r["gbps"]) for r in main_rows
                         if r["model"] == "qwen0.5b" and r["pattern"] == "ragged" and r["ctx"] == ctx and r["variant"] == var)
            if pts:
                ax.plot(*zip(*pts), label=label(var), **style(var))
        ax.axhline(copy, color=TEXT, lw=1, ls=":")
        ax.set_xscale("log", base=4)
        ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
        ax.minorticks_off()
        ax.set_title(f"context up to {ctx:,}")
        ax.set_xlabel("sequences in batch")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_ylabel("effective bandwidth (GB/s)")
    ax0.text(1, copy * 1.02, f"copy ceiling {copy:.0f} GB/s", color=TEXT, fontsize=8, va="bottom")
    ax0.set_ylim(0, copy * 1.15)
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Paged decode attention on {gpu}, Qwen2.5-0.5B heads, ragged lengths", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_kernel_bandwidth.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Speedup of the CUDA kernel over the gather path, batch x context, per model and pattern.
    models = sorted({r["model"] for r in main_rows}, key=["qwen0.5b", "llama1b", "qwen1.5b"].index)
    patterns = ["uniform", "ragged"]
    fig, axes = plt.subplots(len(patterns), len(models), figsize=(3.6 * len(models), 2.9 * len(patterns)), squeeze=False)
    batches = sorted({r["batch"] for r in main_rows})
    vmax = 1.0
    grids = {}
    for m in models:
        for p in patterns:
            g = np.full((len(batches), len(ctxs)), np.nan)
            for i, b in enumerate(batches):
                for j, c in enumerate(ctxs):
                    t = {r["variant"]: r["seconds"] for r in main_rows if (r["model"], r["pattern"], r["batch"], r["ctx"]) == (m, p, b, c)}
                    if "torch" in t and "cuda" in t:
                        g[i, j] = t["torch"] / t["cuda"]
            grids[m, p] = g
            vmax = max(vmax, np.nanmax(g) if np.isfinite(g).any() else 1)
    for col, m in enumerate(models):
        for row, p in enumerate(patterns):
            ax = axes[row, col]
            g = grids[m, p]
            ax.imshow(np.log2(g), cmap="Blues", vmin=0, vmax=np.log2(vmax), aspect="auto")
            for i in range(len(batches)):
                for j in range(len(ctxs)):
                    if np.isfinite(g[i, j]):
                        dark = np.log2(g[i, j]) > 0.6 * np.log2(vmax)
                        ax.text(j, i, f"{g[i, j]:.1f}x", ha="center", va="center", fontsize=8.5, color="white" if dark else TEXT)
            ax.set_xticks(range(len(ctxs)), [f"{c:,}" for c in ctxs])
            ax.set_yticks(range(len(batches)), batches)
            ax.grid(False)
            ax.set_title(f"{m}, {p} lengths")
            if row == len(patterns) - 1:
                ax.set_xlabel("max context")
            if col == 0:
                ax.set_ylabel("batch")
    fig.suptitle("CUDA kernel speed-up over gather + SDPA (blank: does not fit)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_kernel_speedup.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Block size.
    bs_rows = [r for r in rows if r["sweep"] == "block_size"]
    cases = sorted({(r["batch"], r["ctx"]) for r in bs_rows})
    if bs_rows:
        fig, axes = plt.subplots(1, len(cases), figsize=(3.6 * len(cases), 3.3), sharey=True, squeeze=False)
        for ax, (b, c) in zip(axes[0], cases):
            for var in ["torch", "torch-memeff", "triton", "cuda"]:
                pts = sorted((r["block_size"], r["gbps"]) for r in bs_rows if (r["batch"], r["ctx"], r["variant"]) == (b, c, var))
                if pts:
                    ax.plot(*zip(*pts), label=label(var), **style(var))
            ax.axhline(copy, color=TEXT, lw=1, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_title(f"batch {b}, context up to {c:,}")
            ax.set_xlabel("KV block size (tokens)")
        axes[0, 0].set_ylabel("effective bandwidth (GB/s)")
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_kernel_block_size.png", bbox_inches="tight")
        plt.close(fig)

    # 4. Where the gather path's time goes.
    profs = res.get("torch_profile", [])
    if profs:
        fig, axes = plt.subplots(len(profs), 1, figsize=(8, 1.6 + 0.35 * 6 * len(profs)), squeeze=False)
        for ax, p in zip(axes[:, 0], profs):
            ks = p["kernels"][:6]
            names = [f"{short_name(k['name'])} [{i + 1}]" for i, k in enumerate(ks)][::-1]
            ax.barh(names, [k["share"] * 100 for k in ks][::-1], color=COLORS["torch"], height=0.6)
            for y, k in enumerate(ks[::-1]):
                ax.text(k["share"] * 100 + 1, y, f"{k['share']*100:.0f}%  ({k['us']:.0f} us)", va="center", fontsize=8, color=TEXT)
            c = p["case"]
            ax.set_title(f"gather + SDPA, batch {c['batch']}, {c['pattern']} context up to {c['ctx']:,}: {p['total_us']:.0f} us per call")
            ax.set_xlim(0, 115)
            ax.set_xlabel("share of GPU time (%)")
            ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(out / "fig_torch_path_profile.png", bbox_inches="tight")
        plt.close(fig)
    print("figures written to", out)


EXT_COLORS = {"cuda": "#f47230", "cuda-tc": "#b34700", "triton": "#257de0", "vllm-triton": "#2e9e5b", "vllm-v1": "#8a5cc9",
              "vllm-v2": "#c25a9e", "flashinfer": "#1fa6a6", "flashinfer-tc": "#127373"}
EXT_LABELS = {"cuda": "this repo, CUDA", "cuda-tc": "this repo, CUDA tensor cores", "triton": "this repo, Triton", "vllm-triton": "vLLM 0.34 Triton (its T4 path)",
              "vllm-v1": "vLLM 0.10 CUDA paged_attention_v1", "vllm-v2": "vLLM 0.10 CUDA paged_attention_v2",
              "flashinfer": "FlashInfer decode", "flashinfer-tc": "FlashInfer decode, tensor cores"}


def plot_external(paths, out, copy):
    rows = []
    for path in paths:
        rows += [r for r in json.loads(Path(path).read_text())["rows"] if "gbps" in r]
    if not rows:
        return
    best = {}
    for r in rows:  # ours appears in every file: keep the fastest measurement of each case
        key = (r["model"], r["pattern"], r["batch"], r["ctx"], r["variant"])
        if key not in best or r["gbps"] > best[key]["gbps"]:
            best[key] = r
    rows = list(best.values())
    ctxs = sorted({r["ctx"] for r in rows})
    variants = [v for v in EXT_COLORS if any(r["variant"] == v for r in rows)]
    fig, axes = plt.subplots(1, len(ctxs), figsize=(3.2 * len(ctxs), 3.4), sharey=True, squeeze=False)
    for ax, ctx in zip(axes[0], ctxs):
        for v in variants:
            pts = sorted((r["batch"], r["gbps"]) for r in rows
                         if r["model"] == "qwen0.5b" and r["pattern"] == "ragged" and r["ctx"] == ctx and r["variant"] == v)
            if pts:
                ax.plot(*zip(*pts), color=EXT_COLORS[v], lw=2, marker="o", ms=4, label=EXT_LABELS[v],
                        ls="--" if v.startswith(("vllm", "flash")) else "-")
        ax.axhline(copy, color=TEXT, lw=1, ls=":")
        ax.set_xscale("log", base=4)
        ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
        ax.minorticks_off()
        ax.set_title(f"context up to {ctx:,}")
        ax.set_xlabel("sequences in batch")
    axes[0, 0].set_ylabel("effective bandwidth (GB/s)")
    axes[0, 0].set_ylim(0, copy * 1.15)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Against production paged-decode kernels, same cases, same timer (T4, Qwen2.5-0.5B heads, ragged)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_external.png", bbox_inches="tight")
    plt.close(fig)


def plot_split_rule(path, out):
    import math
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pagedengine.kernels import default_num_splits, wave_num_splits

    res = json.loads(Path(path).read_text())
    cases = {}
    for r in res["rows"]:
        if "seconds" in r:
            cases.setdefault((r["model"], r["pattern"], r["batch"], r["ctx"], r["kv_heads"], r["max_len"]), {})[r["num_splits"]] = r["seconds"]
    sms = res.get("sms", 40)
    occ = {m: next(iter(v.values())) for m, v in res["blocks_per_sm"].items()}

    def at(times, s):
        return times[s] if s in times else times[min(times, key=lambda x: (abs(x - s), x))]

    rules = {
        "never split": lambda k: 1,
        "first rule (4 programs per SM)": lambda k: default_num_splits(k[2], k[4], k[5], sms),
        "occupancy-aware rule (fitted)": lambda k: wave_num_splits(k[2], k[4], k[5], sms, occ[k[0]]),
    }
    colors = ["#a6a6a6", "#4d4d4d", "#f47230"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (name, rule), c in zip(rules.items(), colors):
        xs = sorted(at(t, rule(k)) / min(t.values()) for k, t in cases.items())
        gm = math.exp(sum(math.log(x) for x in xs) / len(xs))
        ax.step(xs, [(i + 1) / len(xs) for i in range(len(xs))], where="post", color=c, lw=2,
                label=f"{name}: geo-mean {gm:.2f}x, worst {xs[-1]:.2f}x")
    ax.set_xscale("log")
    ax.set_xlim(1, 4)
    ax.set_xticks([1, 1.1, 1.25, 1.5, 2, 3, 4], ["1", "1.1", "1.25", "1.5", "2", "3", "4"])
    ax.set_xlabel("time at the rule's split count / time at the best split count")
    ax.set_ylabel("share of cases")
    ax.set_title(f"Choosing split-K: {len(cases)} cases, 3 head layouts", loc="left")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_split_rule.png", bbox_inches="tight")
    plt.close(fig)


STEP_CATS = [("linear", "linear layers", "#257de0"), ("lm_head", "LM head", "#7fb0ea"),
             ("attn_decode", "decode attention", "#f47230"), ("attn_prefill", "prefill attention", "#f6a26b"),
             ("norm", "RMSNorm", "#2e9e5b"), ("rope", "RoPE", "#7cc49a"), ("activation", "SiLU x up", "#8a5cc9"),
             ("kv_write", "KV write", "#c25a9e"), ("other", "other kernels", "#4d4d4d")]


def plot_step_profiles(paths, out):
    profs = [json.loads(Path(p).read_text()) for p in paths if Path(p).exists()]
    if not profs:
        return
    fig, ax = plt.subplots(figsize=(8.4, 1.6 + 0.75 * len(profs)))
    names = []
    for y, pr in enumerate(profs):
        kern = dict(pr["kernel_ms_per_step_by_range"])
        spans = pr.get("gpu_span_ms_per_step_by_range", {})
        # Kernels launched from C++ extensions and Triton are not attributed to their Python range by the
        # profiler; for the attention ranges (one big kernel each) the GPU span is the better number.
        for r in ("attn_decode", "attn_prefill"):
            if kern.get(r, 0) < 0.5 and spans.get(r, 0) > kern.get(r, 0):  # range got no kernels attributed
                kern["other"] = max(0.0, kern.get("other", 0) - (spans[r] - kern.get(r, 0)))
                kern[r] = spans[r]
        x = 0.0
        for key, label, color in STEP_CATS:
            w = kern.get(key, 0.0)
            ax.barh(y, w, left=x, color=color, height=0.6, label=label if y == 0 else None, edgecolor="white", lw=1)
            x += w
        idle = pr["wall_ms_per_step"] - x
        ax.barh(y, idle, left=x, color="white", hatch="///", edgecolor="#a6a6a6", height=0.6,
                label="GPU idle (Python + launch)" if y == 0 else None)
        ax.text(pr["wall_ms_per_step"] + 0.5, y, f"{pr['wall_ms_per_step']:.1f} ms, {pr['kernels_per_step']:.0f} kernels",
                va="center", fontsize=8.5, color=TEXT)
        tag = "decode: CUDA"
        if pr.get("fused_ops"):
            tag += ", fused norm + RoPE"
        if pr.get("prefill_backend") == "triton":
            tag += ", Triton prefill"
        names.append(tag)
    ax.set_yticks(range(len(profs)), names)
    ax.invert_yaxis()
    ax.set_xlabel("milliseconds per engine step (unprofiled wall time; GPU kernel time by kind)")
    ax.set_xlim(0, max(p["wall_ms_per_step"] for p in profs) * 1.35)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("One serving step of Qwen2.5-0.5B on a T4 (about 128 decodes + 100 prefill tokens)", loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_step_profile.png", bbox_inches="tight")
    plt.close(fig)


def plot_throughput(paths, out, fname="fig_throughput.png", title="500 ShareGPT requests, Qwen2.5-0.5B fp16, one T4"):
    rs = [json.loads(Path(p).read_text()) for p in paths if Path(p).exists()]
    if not rs:
        return
    rs.sort(key=lambda r: r["output_tokens_per_s"])
    nice = {"ours": "gather + SDPA", "ours-triton": "Triton decode", "ours-cuda": "CUDA decode",
            "ours-cuda-fused": "CUDA decode + fused ops", "ours-cuda-fused-int8": "CUDA decode + fused ops + int8 KV",
            "ours-cuda-graphs": "CUDA decode + CUDA graphs", "ours-cuda-fused-graphs": "CUDA decode + fused ops + CUDA graphs",
            "vllm": "vLLM 0.34 (CUDA graphs)", "vllm-eager": "vLLM 0.34, eager",
            "ours-cuda-fused-int8tok": "fused ops + int8 KV, per-token K", "ours-cuda-fused-int8-graphs": "fused ops + int8 KV + graphs",
            "ours-cuda-fused-graphs-mixed": "fused ops + graphs + mixed graphs",
            "ours-cuda-fused-tc-graphs": "fused ops + graphs + tensor cores",
            "ours-cuda-fused-tc-graphs-mixed": "fused ops + graphs + mixed graphs + tensor cores"}
    fig, ax = plt.subplots(figsize=(7.6, 0.6 + 0.42 * len(rs)))
    for y, r in enumerate(rs):
        c = "#2e9e5b" if r["engine"].startswith("vllm") else ("#f47230" if "cuda" in r["engine"] else
                                                             "#257de0" if "triton" in r["engine"] else "#a6a6a6")
        ax.barh(y, r["output_tokens_per_s"], color=c, height=0.6)
        ax.text(r["output_tokens_per_s"] * 1.01, y, f"{r['output_tokens_per_s']:,.0f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(rs)), [nice.get(r["engine"], r["engine"]) for r in rs])
    ax.set_xlabel("output tokens per second")
    ax.set_title(title, loc="left")
    ax.set_xlim(0, max(r["output_tokens_per_s"] for r in rs) * 1.15)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def short_name(name):
    """Readable label from a CUDA kernel's mangled-ish name. Order matters: copy kernels are also elementwise."""
    for key, nice in [("gather", "gather K/V blocks"), ("direct_copy", "copy / cast to fp32"), ("gemv", "fp32 matrix-vector (gemv)"),
                      ("AUnaryFunctor", "elementwise float op (scale)"), ("elementwise", "elementwise (mask / where)"),
                      ("softmax", "softmax"), ("reduce", "reduction")]:
        if key in name:
            return nice
    return name.split("(")[0].split("<")[0][-48:]


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/kernels_T4.json")
    main(src)
    d = src.parent
    copy = json.loads(src.read_text())["copy_gbps"]
    plot_external(sorted(d.glob("external_T4*.json")), d, copy)
    if (d / "splits_T4.json").exists():
        plot_split_rule(d / "splits_T4.json", d)
    if d.name == "round3":  # one Kaggle session: every engine shares the card's power cap and clocks
        plot_step_profiles([d / f"step_profile_{t}.json" for t in ("cuda_fused", "cuda_fused_tc_graphs_mixed")], d)
        plot_throughput(sorted(d.glob("throughput_*.json")), d, "fig_throughput.png",
                        "Round three, one session: 500 ShareGPT requests, Qwen2.5-0.5B fp16, one T4")
        print("extra figures written")
        sys.exit()
    plot_step_profiles([d / f"step_profile_{t}.json" for t in ("cuda", "cuda_fused", "cuda_tprefill_fused")], d)
    plot_throughput([f for f in sorted(d.glob("throughput_*.json")) if "graphs-session" not in f.name], d)
    # The CUDA-graphs run was a separate Kaggle session; its numbers get their own figure so sessions are not mixed.
    plot_throughput(sorted(d.glob("throughput_graphs-session_*.json")), d, "fig_throughput_graphs.png",
                    "Same session: 500 ShareGPT requests, Qwen2.5-0.5B fp16, one T4")
    print("extra figures written")
