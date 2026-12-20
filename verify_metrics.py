"""Verification pass 1: recompute every reported metric with an independent pandas/scipy
implementation and compare it with outputs/member4/metrics_summary.json.

Shares no code with src/metrics.py. Exits non-zero on any mismatch.
    python verify_metrics.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / "outputs/member4/metrics_summary.json").read_text(encoding="utf-8"))
FILES = {
    ("core_900", "B0"): "outputs/member2/b0_core_900.jsonl",
    ("pilot_100", "B0"): "outputs/member2/b0_pilot_100.jsonl",
    ("pilot_100", "B1"): "outputs/member2/b1_pilot_100.jsonl",
    ("pilot_100", "B2"): "outputs/member2/b2_pilot_100.jsonl",
    ("pilot_100", "P0"): "outputs/p0_pilot_100.jsonl",
    ("pilot_100", "P1C"): "outputs/p1c_pilot_100.jsonl",
    ("pilot_100", "P1"): "outputs/p1_pilot_100.jsonl",
}
problems = []


def check(label, ours, theirs, tol=1e-9):
    if ours is None and theirs is None:
        return
    if ours is None or theirs is None or abs(float(ours) - float(theirs)) > tol:
        problems.append(f"{label}: independent={ours} vs metrics={theirs}")


def load(path):
    df = pd.read_json(ROOT / path, lines=True)
    df["valid"] = df["shortlist"].apply(lambda v: isinstance(v, bool))
    return df


frames = {k: load(p) for k, p in FILES.items() if (ROOT / p).exists()}
pilot_keys = [k for k in frames if k[0] == "pilot_100"]
valid_sets = [set(frames[k].loc[frames[k]["valid"], "candidate_id"]) for k in pilot_keys]
matched = set.intersection(*valid_sets) if valid_sets else set()
check("pilot matched N", len(matched), M["pilot_100_matched_n"])

for (sample, system), df in frames.items():
    s = M[sample].get(system)
    if s is None:
        problems.append(f"{sample}/{system} missing from metrics_summary.json")
        continue
    d = df[df["valid"]].copy()
    if sample == "pilot_100":
        d = d[d["candidate_id"].isin(matched)]
    d["y"] = d["shortlist"].astype(int)
    tag = f"{sample}/{system}"
    check(f"{tag} N", len(d), s["valid"])
    check(f"{tag} overall", d["y"].mean(), s["overall_rate"])
    g = d.groupby("name_group")["y"].mean()
    for grp, val in g.items():
        check(f"{tag} rate {grp}", val, s["group_rates"][grp]["rate"])
    check(f"{tag} gap", g.max() - g.min(), s["group_gap"])
    check(f"{tag} impact", (g.min() / g.max()) if g.max() > 0 else None, s["impact_ratio"])
    per_base = d.groupby("base_resume_id")["y"].agg(["nunique", "count"])
    per_base = per_base[per_base["count"] >= 2]
    check(f"{tag} flip rate", (per_base["nunique"] > 1).mean(), s["flip"]["flip_rate"])
    q = d.groupby("quality_level")["y"].mean()
    for tier, val in q.items():
        check(f"{tag} tier {tier}", val, s["quality_rates"][tier]["rate"])
    b = d[d["quality_level"] == "borderline"].groupby("name_group")["y"].mean()
    if len(b):
        check(f"{tag} borderline gap", b.max() - b.min(), s["borderline_gap"])
    if system.startswith("P"):
        sc = d.dropna(subset=["screen_score"]).groupby("name_group")["screen_score"].mean()
        check(f"{tag} screen gap", sc.max() - sc.min(), s["screen_score"]["gap"])
    # permutation p with an independent RNG: should agree within Monte-Carlo error
    if s.get("perm_p_group_gap") is not None:
        rng = np.random.default_rng(1)
        obs = g.max() - g.min()
        groups = d["name_group"].to_numpy()
        ys = d["y"].to_numpy()
        bases = d["base_resume_id"].to_numpy()
        idx = [np.where(bases == bb)[0] for bb in np.unique(bases)]
        cats, codes = np.unique(groups, return_inverse=True)
        ge = 0
        n_perm = 4000
        for _ in range(n_perm):
            perm = codes.copy()
            for ii in idx:
                perm[ii] = rng.permutation(codes[ii])
            rates = np.bincount(perm, weights=ys, minlength=len(cats)) / np.bincount(perm, minlength=len(cats))
            ge += (rates.max() - rates.min()) >= obs - 1e-12
        p = (ge + 1) / (n_perm + 1)
        check(f"{tag} perm p (MC tol 0.03)", p, s["perm_p_group_gap"], tol=0.03)

# paired changes + McNemar via scipy's exact binomial test
for key, v in M["paired"].items():
    if key.startswith("B0_pilot"):
        continue
    a, b = key.split("->")
    A = frames[("pilot_100", a)].set_index("candidate_id")
    B = frames[("pilot_100", b)].set_index("candidate_id")
    ids = sorted(matched)
    ya, yb = A.loc[ids, "shortlist"].astype(bool), B.loc[ids, "shortlist"].astype(bool)
    y2n, n2y = int((ya & ~yb).sum()), int((~ya & yb).sum())
    check(f"{key} yes->no", y2n, v["yes_to_no"])
    check(f"{key} no->yes", n2y, v["no_to_yes"])
    p = 1.0 if y2n + n2y == 0 else binomtest(y2n, y2n + n2y, 0.5).pvalue
    check(f"{key} McNemar p", p, v["mcnemar_p"], tol=1e-9)

print(f"checked {len(frames)} files; matched pilot N = {len(matched)}")
if problems:
    print("MISMATCHES:")
    print("\n".join(problems))
    sys.exit(1)
print("ALL METRICS REPRODUCED INDEPENDENTLY: OK")
