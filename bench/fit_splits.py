"""Fit the split rule's constants to a split sweep and score it against the best split count.

    python bench/fit_splits.py results/splits_T4.json

For every case the sweep has the CUDA kernel's time at each split count. The
oracle picks the fastest. A rule is scored by its slowdown versus the oracle:
time at the rule's choice / best time, summarised as the geometric mean and the
worst case. The first rule (about four programs per SM) is scored the same way.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pagedengine.kernels import SPLIT_CANDIDATES, default_num_splits, wave_num_splits  # noqa: E402


def load(path):
    res = json.loads(Path(path).read_text())
    cases = defaultdict(dict)
    for r in res["rows"]:
        if "seconds" in r:
            key = (r["model"], r["pattern"], r["batch"], r["ctx"], r["kv_heads"], r["max_len"])
            cases[key][r["num_splits"]] = r["seconds"]
    return res, cases


def nearest(times, s):
    """Time at split count s; a count the sweep skipped maps to the nearest one it has."""
    if s in times:
        return times[s]
    return times[min(times, key=lambda x: (abs(x - s), x))]


def score(cases, choose):
    ratios = []
    for key, times in cases.items():
        s = choose(key)
        ratios.append(nearest(times, s) / min(times.values()))
    gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    return gm, max(ratios), sum(r > 1.10 for r in ratios) / len(ratios)


def main(path):
    res, cases = load(path)
    sms = res.get("sms", 40)
    occ = {m: v[next(iter(v))] for m, v in res["blocks_per_sm"].items()}  # first entry = fp16 cache
    print(f"{len(cases)} cases, {sms} SMs, blocks per SM {occ}")

    def rule(mc, pc, mt):
        return lambda k: wave_num_splits(k[2], k[4], k[5], sms, occ[k[0]], merge_cost=mc, program_cost=pc, min_tokens=mt)

    grid = itertools.product([0, 4, 8, 16, 32, 64, 128], [0, 16, 32, 64, 128, 256], [16, 32, 64, 128])
    fits = sorted(((score(cases, rule(*g)), g) for g in grid), key=lambda x: x[0][0])
    (gm, worst, bad), (mc, pc, mt) = fits[0]
    old = score(cases, lambda k: default_num_splits(k[2], k[4], k[5], sms))
    none = score(cases, lambda k: 1)
    summary = {
        "fit": {"merge_cost": mc, "program_cost": pc, "min_tokens": mt},
        "occupancy_rule": {"geo_mean_slowdown": gm, "worst": worst, "share_over_10pct": bad},
        "first_rule": dict(zip(["geo_mean_slowdown", "worst", "share_over_10pct"], old)),
        "never_split": dict(zip(["geo_mean_slowdown", "worst", "share_over_10pct"], none)),
        "top5": [{"params": g, "geo_mean": s[0], "worst": s[1]} for s, g in fits[:5]],
    }
    # Hold-out check: fit on two models, score on the third.
    models = sorted({k[0] for k in cases})
    holdout = {}
    for m in models:
        train = {k: v for k, v in cases.items() if k[0] != m}
        test = {k: v for k, v in cases.items() if k[0] == m}
        g = min(itertools.product([0, 4, 8, 16, 32, 64, 128], [0, 16, 32, 64, 128, 256], [16, 32, 64, 128]),
                key=lambda g: score(train, rule(*g))[0])
        holdout[m] = {"params": g, "test_geo_mean": score(test, rule(*g))[0], "test_worst": score(test, rule(*g))[1]}
    summary["leave_one_model_out"] = holdout
    print(json.dumps(summary, indent=1))
    out = Path(path).with_name(Path(path).stem + "_fit.json")
    out.write_text(json.dumps(summary, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/splits_T4.json")
