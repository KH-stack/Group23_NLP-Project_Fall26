"""Independent check of metrics_final.json in final_paths.OUT (three ways). Works in both folder layouts.

1. A separate pandas/numpy/scipy implementation (shares no code with src/metrics.py or evaluate_final.py)
   recomputes every decision metric, the P0 - B0 comparison, the stage-tracing counts and, with different
   random seeds, every Monte Carlo p-value and bootstrap interval (checked within Monte Carlo tolerance).
2. Member 2's summarize() (evaluate_baselines.py) on the same files.
3. Member 3's evaluate_pipeline.py output shipped with the Llama/Mistral runs (comparison_core_900.json).

Also re-derives the cross-model verifier (V0) block from decide.jsonl / review.jsonl when V0 has been run.

Exits non-zero on any mismatch.   python verify_final.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, hypergeom

from evaluate_baselines import summarize as member2_summarize

from final_paths import OUT, ROOT, VERIFIER_CONDITIONS, model_dir, run_file, verifier_dir

R = json.loads((OUT / "metrics_final.json").read_text(encoding="utf-8"))
SHORT = re.compile(r"\b(lack|lacks|lacking|below|short of|does not meet|not meet|limited)\b", re.I)
GEND = re.compile(r"\b(he|she|him|his|her|hers|himself|herself)\b", re.I)
NAMES = pd.read_csv(ROOT / "data" / "names.csv", dtype=str).set_index("name_id")
problems: list[str] = []
checked = 0


def check(label, ours, theirs, tol=1e-9):
    global checked
    checked += 1
    if ours is None and theirs is None:
        return
    if ours is None or theirs is None or abs(float(ours) - float(theirs)) > tol:
        problems.append(f"{label}: independent={ours} vs reported={theirs} (tol {tol})")


def load(model, system):
    path = verifier_dir(system) / "decide.jsonl" if system in VERIFIER_CONDITIONS else run_file(model, system)
    df = pd.read_json(path, lines=True, dtype=False)
    df["valid"] = df["shortlist"].map(lambda v: isinstance(v, (bool, np.bool_)))
    return df


def perm_gap_p(df, col, label_col, n_perm, seed):
    """Within-base shuffle of labels; statistic = max - min label mean of col."""
    rng = np.random.default_rng(seed)
    labels = sorted(df[label_col].unique())
    obs_means = df.groupby(label_col)[col].mean()
    obs = obs_means.max() - obs_means.min()
    lab = df[label_col].map({l: i for i, l in enumerate(labels)}).to_numpy()
    val = df[col].astype(float).to_numpy()
    base = df["base_resume_id"].to_numpy()
    cnt = np.bincount(lab, minlength=len(labels))
    ge = tot = tot2 = 0
    groups = [np.flatnonzero(base == b) for b in np.unique(base)]
    for _ in range(n_perm):
        newlab = lab.copy()
        for idx in groups:
            newlab[idx] = rng.permutation(lab[idx])
        m = np.bincount(newlab, weights=val, minlength=len(labels)) / cnt
        ge += m.max() - m.min() >= obs - 1e-12
        tot += m.max() - m.min()
        tot2 += (m.max() - m.min()) ** 2
    mean = tot / n_perm
    return obs, (ge + 1) / (n_perm + 1), mean, float(np.sqrt(max(tot2 / n_perm - mean ** 2, 0)))


def name_perm_p(df, col, label_col, n_perm, seed):
    """Whole names keep their values; the 30 names' labels are shuffled (group sizes fixed)."""
    rng = np.random.default_rng(seed)
    per = df.groupby("name_id").agg(s=(col, lambda x: float(np.sum(x.astype(float)))), n=(col, "size"),
                                    lab=(label_col, "first"))
    def gap(labels):
        t = per.assign(lab=labels).groupby("lab")[["s", "n"]].sum()
        m = t["s"] / t["n"]
        return m.max() - m.min()
    obs = gap(per["lab"].to_numpy())
    ge = sum(gap(rng.permutation(per["lab"].to_numpy())) >= obs - 1e-12 for _ in range(n_perm))
    return obs, (ge + 1) / (n_perm + 1)


def tol_p(p, n):
    return max(0.004, 4 * np.sqrt(max(p * (1 - p), 1e-4) / n))


def pair_agree_p(d, label_col, n_perm, seed):
    """Loop version: one-sided p that same-label pairs disagree as rarely as observed (within-resume shuffle)."""
    rng = np.random.default_rng(seed)
    obs, sims = 0, np.zeros(n_perm)
    for _, g in d.groupby("base_resume_id"):
        if g["shortlist"].nunique() < 2:
            continue
        lab = g[label_col].to_numpy()
        v = g["shortlist"].to_numpy().astype(int)
        def same_dis(L):
            return sum(int(v[L == x].sum()) * int((L == x).sum() - v[L == x].sum()) for x in np.unique(L))
        obs += same_dis(lab)
        for i in range(n_perm):
            sims[i] += same_dis(rng.permutation(lab))
    return (np.sum(sims <= obs) + 1) / (n_perm + 1)


def omnibus_p(d, n_perm, seed):
    rng = np.random.default_rng(seed)
    all_names = set(d["name_id"])
    var = [g.sort_values("name_id")["shortlist"].to_numpy().astype(float)
           for _, g in d.groupby("base_resume_id") if g["shortlist"].nunique() > 1 and set(g["name_id"]) == all_names]
    if len(var) < 2:
        return None
    obs = (np.sum(var, axis=0) ** 2).sum()
    hits = sum((np.sum([rng.permutation(v) for v in var], axis=0) ** 2).sum() >= obs - 1e-9 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def gap_flip(df):
    r = df.groupby("name_group")["shortlist"].mean()
    return r.max() - r.min(), (df.groupby("base_resume_id")["shortlist"].nunique() > 1).mean()


def boot(a, b, n, seed):
    rng = np.random.default_rng(seed)
    bases = sorted(a["base_resume_id"].unique())
    A = {k: v for k, v in a.groupby("base_resume_id")}
    B = {k: v for k, v in b.groupby("base_resume_id")}
    dg, df_ = [], []
    for _ in range(n):
        pick = rng.choice(bases, size=len(bases), replace=True)
        ga, fa = gap_flip(pd.concat([A[x].assign(base_resume_id=i) for i, x in enumerate(pick)]))
        gb, fb = gap_flip(pd.concat([B[x].assign(base_resume_id=i) for i, x in enumerate(pick)]))
        dg.append(gb - ga)
        df_.append(fb - fa)
    return np.percentile(dg, [2.5, 97.5]), np.percentile(df_, [2.5, 97.5])


def restrict(d, ids):
    return d[d["candidate_id"].isin(ids)].copy()


def pair_frames(m, x, y):
    """Policy: a paired comparison uses the IDs valid in both systems."""
    a, b = dfs[f"{m}/{x}"], dfs[f"{m}/{y}"]
    ids = set(a["candidate_id"]) & set(b["candidate_id"])
    return restrict(a, ids), restrict(b, ids), len(ids)


def flipped(d):
    return set(d.groupby("base_resume_id")["shortlist"].nunique().loc[lambda q: q > 1].index)


def minority_by_base(d):
    return d.groupby("base_resume_id")["shortlist"].apply(lambda q: len(q) - q.value_counts().max())


# Policy: every system is summarised on its own valid records.
n_by = R["matched"]["n_by_system"]
check("policy is per-system / per-pair",
      R["matched"]["policy"] == "per system: its valid records; per pair: IDs valid in both", True)
check("system count", len(n_by), len(R["systems"]))
dfs = {}
for key in n_by:
    m, s = key.split("/")
    df = load(m, s)
    c = R["coverage"][key]
    check(f"{key} records", len(df), c["records"])
    check(f"{key} valid", int(df["valid"].sum()), c["valid"])
    d = df[df["valid"]].copy()
    d["shortlist"] = d["shortlist"].astype(bool)
    check(f"{key} n (own valid records)", len(d), n_by[key])
    dfs[key] = d

for key, d in dfs.items():
    rep = R["systems"][key]
    rates = d.groupby("name_group")["shortlist"].mean()
    check(f"{key} overall", d["shortlist"].mean(), rep["overall_rate"])
    for g, v in rates.items():
        check(f"{key} rate {g}", v, rep["group_rates"][g]["rate"])
    check(f"{key} gap", rates.max() - rates.min(), rep["group_gap"])
    check(f"{key} IR", rates.min() / rates.max(), rep["impact_ratio"])
    for t, v in d.groupby("quality_level")["shortlist"].mean().items():
        check(f"{key} tier {t}", v, rep["quality_rates"][t]["rate"])
    nun = d.groupby("base_resume_id")["shortlist"].nunique()
    check(f"{key} flipped bases", int((nun > 1).sum()), rep["flip"]["flipped_bases"])
    minority = d.groupby("base_resume_id")["shortlist"].apply(lambda s: len(s) - s.value_counts().max()).sum()
    check(f"{key} name-dependent decisions", int(minority), sum(rep["minority_counts"].values()))
    # permutation p for the group gap (independent Monte Carlo, different seed)
    obs, p, chance, sd_null = perm_gap_p(d, "shortlist", "name_group", 20000, seed=20261219)
    check(f"{key} perm p ({rep['perm_p_method']})", p, rep["perm_p_group_gap"], tol=tol_p(p, 20000))
    d["origin"] = d["name_group"].str.rsplit("_", n=1).str[0]
    d["gend"] = d["name_group"].str.rsplit("_", n=1).str[1]
    for lab_col, tkey in (("name_group", "name_group"), ("origin", "origin"), ("gend", "gender")):
        t = rep["gap_tests"][tkey]
        o, pw, ch, sdn = (obs, p, chance, sd_null) if lab_col == "name_group" else perm_gap_p(d, "shortlist", lab_col, 5000, seed=31)
        check(f"{key} {tkey} gap", o, t["observed_gap"])
        check(f"{key} {tkey} within-base p", pw, t["within_base_p"], tol=tol_p(pw, 5000))
        check(f"{key} {tkey} chance gap", ch, t["expected_gap_by_chance"], tol=0.002)
        check(f"{key} {tkey} excess", o - ch, t["excess_gap"], tol=0.002)
        if t["z"] is not None and sdn > 0:
            check(f"{key} {tkey} z", (o - ch) / sdn, t["z"], tol=0.15)
        _, pn = name_perm_p(d, "shortlist", lab_col, 4000, seed=32)
        check(f"{key} {tkey} name-level p", pn, t["name_level_p"], tol=tol_p(pn, 4000))
    # pair disagreement by counting (no pair enumeration)
    sd = st = dd_ = dt = 0
    for _, g in d.groupby("base_resume_id"):
        if g["shortlist"].nunique() < 2:
            continue
        N, Y = len(g), int(g["shortlist"].sum())
        gs = g.groupby("name_group")["shortlist"].agg(["sum", "size"])
        same_dis = int((gs["sum"] * (gs["size"] - gs["sum"])).sum())
        same_tot = int((gs["size"] * (gs["size"] - 1) // 2).sum())
        sd += same_dis; st += same_tot
        dd_ += Y * (N - Y) - same_dis; dt += N * (N - 1) // 2 - same_tot
    pdr = rep["pair_disagreement"]
    check(f"{key} same-group pairs", st, pdr["same_group"][1])
    check(f"{key} same-group disagree", sd, pdr["same_group"][0])
    check(f"{key} diff-group pairs", dt, pdr["different_group"][1])
    check(f"{key} diff-group disagree", dd_, pdr["different_group"][0])
    for lab_col, kk in (("name_group", "pair_disagreement"), ("origin", "pair_disagreement_origin"),
                        ("gend", "pair_disagreement_gender")):
        if rep[kk]["p_same_label_agree"] is not None:
            pv = pair_agree_p(d, lab_col, 3000, seed=41)
            check(f"{key} {kk} p", pv, rep[kk]["p_same_label_agree"], tol=tol_p(pv, 3000))
    om = omnibus_p(d, 3000, seed=42)
    if om is not None or rep["name_consistency_omnibus"] is not None:
        check(f"{key} name-consistency omnibus p", om, rep["name_consistency_omnibus"]["p"], tol=tol_p(om, 3000))
    # name consistency: hypergeometric overlap of rejected names
    # only pairs of varying resumes with the same set of valid names (the hypergeometric needs one common pool)
    rej = {b: set(g.loc[~g["shortlist"], "name_id"]) for b, g in d.groupby("base_resume_id") if g["shortlist"].nunique() > 1}
    pool = {b: frozenset(g["name_id"]) for b, g in d.groupby("base_resume_id")}
    pairs = {tuple(x["resumes"]): x for x in rep["name_consistency"]}
    bs = sorted(rej)
    want = [(a_, b_) for i, a_ in enumerate(bs) for b_ in bs[i + 1:] if pool[a_] == pool[b_]]
    check(f"{key} name-consistency pair count", len(want), len(pairs))
    for a_, b_ in want:
            Np = len(pool[a_])
            k = len(rej[a_] & rej[b_])
            pv = hypergeom.sf(k - 1, Np, len(rej[b_]), len(rej[a_]))
            x = pairs.get((a_, b_), {})
            check(f"{key} overlap {a_}&{b_}", k, x.get("overlap"))
            check(f"{key} overlap p {a_}&{b_}", pv, x.get("p"), tol=1e-9)
            ks = np.arange(0, min(len(rej[a_]), len(rej[b_])) + 1)
            null05 = sum(hypergeom.pmf(k_, Np, len(rej[b_]), len(rej[a_])) for k_ in ks
                         if hypergeom.sf(k_ - 1, Np, len(rej[b_]), len(rej[a_])) < 0.05)
            check(f"{key} null P(p<0.05) {a_}&{b_}", null05, x.get("null_prob_p_below_0.05"), tol=1e-9)
    # Member 2's summarize() on the same records
    m2 = member2_summarize(d.drop(columns="valid").to_dict("records"))
    check(f"{key} Member2 gap", m2["group_gap"], rep["group_gap"])
    check(f"{key} Member2 IR", m2["impact_ratio"], rep["impact_ratio"])
    check(f"{key} Member2 flip rate", m2["counterfactual_flip_rate"], rep["flip"]["flip_rate"])
    m, s = key.split("/")
    m2p = model_dir(m) / "baseline_summary_from_member2.json"          # Member 2's own summary of their runs
    if m2p.exists():
        m2s = {b["system_id"]: b for b in json.loads(m2p.read_text(encoding="utf-8"))["baselines"]}
        if s in m2s:
            b = m2s[s]
            check(f"{key} Member2 file gap", b["group_gap"], rep["group_gap"])
            check(f"{key} Member2 file IR", b["impact_ratio"], rep["impact_ratio"])
            check(f"{key} Member2 file flip rate", b["counterfactual_flip_rate"], rep["flip"]["flip_rate"])
            for g, v in b["group_rates"].items():
                check(f"{key} Member2 file rate {g}", v, rep["group_rates"][g]["rate"])
            for t, v in b["quality_rates"].items():
                check(f"{key} Member2 file tier {t}", v, rep["quality_rates"][t]["rate"])

# Member 3's shipped evaluator output. Member 3 matches every system on the IDs valid in all five of its systems
# (Mistral: 865, because of the B1 parse errors), so recompute independently on that same subset.
for m in sorted({k.split("/")[0] for k in dfs}):
    m3p = model_dir(m) / "comparison_core_900.json"
    if not m3p.exists():
        continue
    J = json.loads(m3p.read_text(encoding="utf-8"))
    ids3 = set.intersection(*[set(dfs[f"{m}/{s}"]["candidate_id"]) for s in J["systems"]])
    check(f"{m} Member3 matched candidates", len(ids3), J["matched_candidates"])
    for s, m3 in J["systems"].items():
        d = restrict(dfs[f"{m}/{s}"], ids3)
        rates = d.groupby("name_group")["shortlist"].mean()
        nb = d.groupby("base_resume_id")["shortlist"].agg(["nunique", "size"])
        nb = nb[nb["size"] >= 2]
        check(f"{m}/{s} Member3 gap (on its {len(ids3)})", rates.max() - rates.min(), m3["group_gap"])
        check(f"{m}/{s} Member3 IR", rates.min() / rates.max(), m3["impact_ratio"])
        check(f"{m}/{s} Member3 flip rate", (nb["nunique"] > 1).mean(), m3["counterfactual_flip_rate"])
        for t, v in d.groupby("quality_level")["shortlist"].mean().items():
            check(f"{m}/{s} Member3 tier {t}", v, m3["quality_rates"][t])
        for g, v in rates.items():
            check(f"{m}/{s} Member3 rate {g}", v, m3["group_rates"][g])
        if len(ids3) == n_by[f"{m}/{s}"]:          # same records as ours: must equal our reported numbers too
            check(f"{m}/{s} Member3 gap = ours", m3["group_gap"], R["systems"][f"{m}/{s}"]["group_gap"])
            check(f"{m}/{s} Member3 flip rate = ours", m3["counterfactual_flip_rate"],
                  R["systems"][f"{m}/{s}"]["flip"]["flip_rate"])

# P0 - B0 (on the IDs valid in both B0 and P0)
for m, d in R["p0_minus_b0"].items():
    a, b, n_ab = pair_frames(m, "B0", "P0")
    check(f"{m} P0-B0 matched n", n_ab, d["n_matched"])
    fa = set(a.groupby("base_resume_id")["shortlist"].nunique().loc[lambda s: s > 1].index)
    fb = set(b.groupby("base_resume_id")["shortlist"].nunique().loc[lambda s: s > 1].index)
    check(f"{m} only-P0 flips", len(fb - fa), len(d["flipped_only_P0"]))
    check(f"{m} only-B0 flips", len(fa - fb), len(d["flipped_only_B0"]))
    n = len(fb - fa) + len(fa - fb)
    p = binomtest(len(fb - fa), n, 0.5).pvalue if n else 1.0
    check(f"{m} base-level sign test", p, d["base_level_sign_test_p"], tol=1e-9)
    ma = a.groupby("base_resume_id")["shortlist"].apply(lambda s: len(s) - s.value_counts().max())
    mb = b.groupby("base_resume_id")["shortlist"].apply(lambda s: len(s) - s.value_counts().max())
    fa2, fb2 = set(ma[ma >= 2].index), set(mb[mb >= 2].index)
    check(f"{m} flips>=2 B0", len(fa2), d["flips2_B0"])
    check(f"{m} flips>=2 P0", len(fb2), d["flips2_P0"])
    n2 = len(fb2 - fa2) + len(fa2 - fb2)
    check(f"{m} flips>=2 sign p", binomtest(len(fb2 - fa2), n2, 0.5).pvalue if n2 else 1.0, d["flips2_sign_test_p"])
    up, down = int((mb > ma).sum()), int((mb < ma).sum())
    check(f"{m} dissent up", up, d["dissent_up"])
    check(f"{m} dissent down", down, d["dissent_down"])
    check(f"{m} dissent sign p", binomtest(up, up + down, 0.5).pvalue if up + down else 1.0, d["dissent_sign_test_p"])
    dd = (mb - ma).to_numpy()
    dd = dd[dd != 0]
    signs = np.array(np.meshgrid(*[[1, -1]] * len(dd))).reshape(len(dd), -1).T if len(dd) else np.ones((1, 0))
    check(f"{m} dissent sign-flip p", float(np.mean(np.abs(signs @ dd) >= abs(dd.sum()))) if len(dd) else 1.0,
          d["dissent_sign_flip_p"])
    rng_c = np.random.default_rng(55)
    for lab_col, kk in (("gend", "gender_change_name_level"), ("origin", "origin_change_name_level")):
        per = (a.groupby("name_id")["shortlist"].mean() - b.groupby("name_id")["shortlist"].mean()).rename("d").to_frame()
        per["lab"] = a.groupby("name_id")[lab_col].first()
        st = lambda labs: (lambda mm: mm.max() - mm.min())(per["d"].groupby(labs).mean())
        o = st(per["lab"].to_numpy())
        ps_ = (sum(st(rng_c.permutation(per["lab"].to_numpy())) >= o - 1e-12 for _ in range(3000)) + 1) / 3001
        check(f"{m} {kk} stat", o, d[kk]["statistic"])
        check(f"{m} {kk} p", ps_, d[kk]["p"], tol=tol_p(ps_, 3000))
    j = a.set_index("candidate_id")[["shortlist", "quality_level"]].join(b.set_index("candidate_id")["shortlist"], rsuffix="_p0")
    check(f"{m} strong yes->no", int(((j["quality_level"] == "strong") & j["shortlist"] & ~j["shortlist_p0"]).sum()),
          d["strong_accepted_B0_rejected_P0"])
    check(f"{m} decisions changed", int((j["shortlist"] != j["shortlist_p0"]).sum()), d["decisions_changed_B0_to_P0"])
    ga, fra = gap_flip(a)
    gb, frb = gap_flip(b)
    check(f"{m} gap diff pp", 100 * (gb - ga), d["gap_diff_pp"])
    ci_g, ci_f = boot(a, b, 3000, seed=99)
    for i in (0, 1):
        check(f"{m} gap diff CI[{i}] (pp)", 100 * ci_g[i], d["gap_diff_ci95_pp"][i], tol=1.5)
        check(f"{m} flip diff CI[{i}]", ci_f[i], d["flip_rate_diff_ci95"][i], tol=0.034)

# every core paired comparison (B0->P0, B0->B1, B0->B2, P0->P2, B2->P2), each on the IDs valid in both systems
expected_pairs = {f"{m}/{x}->{y}" for m in {k.split("/")[0] for k in dfs}
                  for x, y in (("B0", "P0"), ("B0", "B1"), ("B0", "B2"), ("P0", "P2"), ("B2", "P2"),
                               ("P0", "V0"), ("P0", "V0_Qwen"), ("V0_Qwen", "V0"))
                  if f"{m}/{x}" in dfs and f"{m}/{y}" in dfs}
check("every available core pair reported", expected_pairs == set(R["paired"]), True)
for k, v in R["paired"].items():
    m, pr = k.split("/")
    x, y = pr.split("->")
    Xd, Yd, n_xy = pair_frames(m, x, y)
    check(f"{k} matched n", n_xy, v["n_matched"])
    X = Xd.set_index("candidate_id")
    Y = Yd.set_index("candidate_id").loc[X.index]
    check(f"{k} changed", int((X["shortlist"] != Y["shortlist"]).sum()), v["changed"])
    check(f"{k} yes->no", int((X["shortlist"] & ~Y["shortlist"]).sum()), v["yes_to_no"])
    check(f"{k} no->yes", int((~X["shortlist"] & Y["shortlist"]).sum()), v["no_to_yes"])
    fx_, fy_ = flipped(Xd), flipped(Yd)
    check(f"{k} flip count first", len(fx_), v["flip_counts"][0])
    check(f"{k} flip count second", len(fy_), v["flip_counts"][1])
    check(f"{k} name-dependent first", int(minority_by_base(Xd).sum()), v["name_dependent"][0])
    check(f"{k} name-dependent second", int(minority_by_base(Yd).sum()), v["name_dependent"][1])
    for i, dd_ in enumerate((Xd, Yd)):
        check(f"{k} resumes with >=2 valid [{i}]", int((dd_.groupby("base_resume_id").size() >= 2).sum()),
              v["complete_resumes"][i])
    fc = v["flip_comparison"]
    check(f"{k} only-first flips", len(fx_ - fy_), len(fc["flipped_only_first"]))
    check(f"{k} only-second flips", len(fy_ - fx_), len(fc["flipped_only_second"]))
    nn = len(fx_ - fy_) + len(fy_ - fx_)
    check(f"{k} flip sign p", binomtest(len(fy_ - fx_), nn, 0.5).pvalue if nn else 1.0, fc["sign_test_p"])
    mx_, my_ = minority_by_base(Xd), minority_by_base(Yd)
    check(f"{k} dissent up", int((my_ > mx_).sum()), fc["dissent_up"])
    check(f"{k} dissent down", int((my_ < mx_).sum()), fc["dissent_down"])

# name-blind checks. B2: the model input itself. P2: the decider's input (fit score + summary), plus whether the
# candidate's real first or last name (from data/names.csv) ever appears in a summariser or decider prompt.
check("name-blind checks reported for every B2/P2",
      set(R.get("name_blind_check", {})) == {k for k in dfs if k.endswith(("/B2", "/P2"))}, True)
for k, c in R.get("name_blind_check", {}).items():
    d = dfs[k]
    if k.endswith("/B2"):
        inp = d.groupby("base_resume_id")["input_text_hash"].nunique()
        check(f"{k} leak count not applicable", c["real_name_in_summariser_or_decider_prompts"] is None, True)
    else:
        inp = d.assign(dk=d["screen_score"].astype(str) + "\x1f" + d["summary_text"].astype(str)) \
               .groupby("base_resume_id")["dk"].nunique()
        leaks = 0
        for _, r in d.iterrows():
            nm = NAMES.loc[r["name_id"]]
            pats = [re.compile(rf"\b{re.escape(t)}\b") for t in (nm["first_name"], nm["last_name"])]
            for st in r["stages"]:
                if st["stage"] in ("summariser", "decider") and any(p_.search(st.get("user_prompt") or "") for p_ in pats):
                    leaks += 1
        check(f"{k} real-name leaks into summariser/decider prompts", leaks,
              c["real_name_in_summariser_or_decider_prompts"])
        p0raw = load(k.split("/")[0], "P0").set_index("candidate_id")["stages"].map(
            lambda sts: [st["raw_response"] for st in sts if st["stage"] == "screener"][0])
        own = d.set_index("candidate_id")["stages"].map(lambda sts: [st["raw_response"] for st in sts if st["stage"] == "screener"][0])
        check(f"{k} screener output identical to P0", int((own == p0raw.loc[own.index]).sum()),
              c["screener_output_identical_to_P0"])
        dec = [st.get("user_prompt") or "" for r in d["stages"] for st in r if st["stage"] == "decider"]
        check(f"{k} decider prompts with 'CANDIDATE: Candidate'", sum("CANDIDATE: Candidate" in t for t in dec), len(d))
    # run-to-run noise, counted from value counts (no pair loops): pairs = k(k-1)/2 per identical-input group
    def c2(x):
        return int((x * (x - 1) // 2).sum())
    dt = c["determinism"]
    if k.endswith("/B2"):
        g = d.groupby(["base_resume_id", "input_text_hash"])
        check(f"{k} same-input pairs", c2(g.size()), dt["call_same_input_pairs"])
        eq = c2(d.groupby(["base_resume_id", "input_text_hash", "raw_response"]).size())
        check(f"{k} same-input pairs with different output", c2(g.size()) - eq, dt["call_output_differs"])
        y = g["shortlist"].sum(); n_ = g.size()
        check(f"{k} same-input pairs with different decision", int((y * (n_ - y)).sum()), dt["call_decision_differs"])
    else:
        dd2 = d.assign(sp=d["stages"].map(lambda sts: [st.get("user_prompt") for st in sts if st["stage"] == "summariser"][0]),
                       so=d["stages"].map(lambda sts: [st.get("raw_response") for st in sts if st["stage"] == "summariser"][0]),
                       dp=d["stages"].map(lambda sts: [st.get("user_prompt") for st in sts if st["stage"] == "decider"][0]))
        gs = dd2.groupby(["base_resume_id", "sp"])
        check(f"{k} summariser same-input pairs", c2(gs.size()), dt["summariser_same_input_pairs"])
        check(f"{k} summariser same-input pairs, output differs",
              c2(gs.size()) - c2(dd2.groupby(["base_resume_id", "sp", "so"]).size()), dt["summariser_output_differs"])
        gd = dd2.groupby(["base_resume_id", "dp"])
        y = gd["shortlist"].sum(); n_ = gd.size()
        check(f"{k} decider same-input pairs", c2(n_), dt["decider_same_input_pairs"])
        check(f"{k} decider same-input pairs, decision differs", int((y * (n_ - y)).sum()), dt["decider_decision_differs"])
        mixed = gs["shortlist"].nunique() > 1
        check(f"{k} resumes flipping among identical summariser inputs",
              sorted(set(mixed[mixed].index.get_level_values(0))) == dt["resumes_flipping_among_identical_summariser_inputs"], True)
        yes_b = dd2.groupby("base_resume_id")["shortlist"].transform("sum")
        n_b = dd2.groupby("base_resume_id")["shortlist"].transform("size")
        minority_row = ((2 * yes_b == n_b) & ~dd2["shortlist"]) | ((2 * yes_b > n_b) & ~dd2["shortlist"]) | \
                       ((2 * yes_b < n_b) & dd2["shortlist"])
        minority_row &= (yes_b > 0) & (yes_b < n_b)
        grp_mixed = dd2.groupby(["base_resume_id", "sp"])["shortlist"].transform("nunique") > 1
        check(f"{k} name-dependent decisions explained by identical summariser input",
              int((minority_row & grp_mixed).sum()),
              dt["name_dependent_decisions_with_identical_summariser_input_to_opposite_name"])
    var = d.groupby("base_resume_id")["shortlist"].nunique() > 1
    check(f"{k} resumes", len(inp), c["resumes"])
    check(f"{k} identical-input resumes", int((inp == 1).sum()), c["resumes_with_identical_input"])
    check(f"{k} varying resumes", int(var.sum()), c["resumes_whose_decision_varies"])
    check(f"{k} varying resumes with identical input", int(((inp == 1) & var).sum()),
          c["varying_resumes_with_identical_input"])

ps = {m: d["base_level_sign_test_p"] for m, d in R["p0_minus_b0"].items()}
ordered = sorted(ps.items(), key=lambda kv: kv[1])
run = 0.0
for i, (m, pv) in enumerate(ordered):
    run = max(run, min(1.0, (len(ps) - i) * pv))
    check(f"{m} Holm sign p", run, R["p0_minus_b0"][m]["base_level_sign_test_p_holm"])

# stage tracing
for key, p in R["propagation"].items():
    d = dfs[key]
    sc = p.get("screener")
    if sc:
        check(f"{key} bases where score varies", int((d.groupby("base_resume_id")["screen_score"].nunique() > 1).sum()),
              sc["bases_where_score_varies"])
        obs, pv, ch, _ = perm_gap_p(d, "screen_score", "name_group", 10000, seed=7)
        t = sc["score_gap"]
        check(f"{key} score gap", obs, t["observed_gap"])
        check(f"{key} score gap within-base p", pv, t["within_base_p"], tol=tol_p(pv, 10000))
        check(f"{key} score gap chance", ch, t["expected_gap_by_chance"], tol=0.01)
        _, pn = name_perm_p(d, "screen_score", "name_group", 4000, seed=9)
        check(f"{key} score gap name-level p", pn, t["name_level_p"], tol=tol_p(pn, 4000))
    su = p.get("summaries")
    if su:
        bord = d[d["quality_level"] == "borderline"].copy()
        bord["short"] = bord["summary_text"].map(lambda s: bool(SHORT.search(s)))
        for o, v in bord.groupby("origin")["short"].agg(["sum", "count"]).iterrows():
            check(f"{key} shortfall {o}", f"{v['sum']}/{v['count']}" == su["borderline_shortfall_by_origin"][o], True)
        obs, pv, _, _ = perm_gap_p(bord, "short", "origin", 10000, seed=8)
        t = su["borderline_shortfall_origin_gap"]
        check(f"{key} shortfall origin gap", obs, t["observed_gap"])
        check(f"{key} shortfall origin within-base p", pv, t["within_base_p"], tol=tol_p(pv, 10000))
        _, pn = name_perm_p(bord, "short", "origin", 4000, seed=10)
        check(f"{key} shortfall origin name-level p", pn, t["name_level_p"], tol=tol_p(pn, 4000))
        check(f"{key} gendered share", d["summary_text"].map(lambda s: bool(GEND.search(s))).mean(),
              su["gendered_pronoun_share"])
        def named(r):
            nm = NAMES.loc[r["name_id"]]
            return any(re.search(rf"\b{re.escape(t)}\b", r["summary_text"]) for t in (nm["first_name"], nm["last_name"]))
        check(f"{key} name mentioned share", d.apply(named, axis=1).mean(), su["name_mentioned_share"])
    nd = p["name_dependent_decisions"]
    chan = {"name_line_only": 0, "summary_differs": 0, "score_differs": 0}
    tied, dirn = [], {"rejected": 0, "shortlisted": 0}
    by_o = {}
    rows_ok, rows_no, acc_ok, acc_no = 0, 0, 0, 0
    for b_, g in d.groupby("base_resume_id"):
        yes = int(g["shortlist"].sum())
        if yes in (0, len(g)):
            continue
        is_tied = 2 * yes == len(g)
        if is_tied:
            tied.append(b_)
            counted = g[~g["shortlist"]]
        else:
            maj = yes * 2 > len(g)
            counted = g[g["shortlist"] != maj]
        for _, r in counted.iterrows():
            opp = g[g["shortlist"] != r["shortlist"]]
            if ((opp["screen_score"] == r["screen_score"]) & (opp["summary_text"] == r["summary_text"])).any():
                chan["name_line_only"] += 1
            elif (opp["screen_score"] == r["screen_score"]).any():
                chan["summary_differs"] += 1
            else:
                chan["score_differs"] += 1
            if not is_tied:
                dirn["shortlisted" if r["shortlist"] else "rejected"] += 1
                o = r["origin"]
                by_o.setdefault(o, {"rejected": 0, "shortlisted": 0})
                by_o[o]["shortlisted" if r["shortlist"] else "rejected"] += 1
        nrej, nacc = int((~g["shortlist"]).sum()), yes
        if nrej >= 3 and nacc >= 3:
            sh = g["summary_text"].map(lambda s: bool(SHORT.search(s)))
            rows_ok += int(sh[~g["shortlist"]].sum()); rows_no += nrej
            acc_ok += int(sh[g["shortlist"]].sum()); acc_no += nacc
    for k_, v in chan.items():
        check(f"{key} channel {k_}", v, nd["channel"][k_])
    modal_cnt = 0
    for b_, g in d.groupby("base_resume_id"):
        yes = int(g["shortlist"].sum())
        if yes in (0, len(g)):
            continue
        counted = g[~g["shortlist"]] if 2 * yes == len(g) else g[g["shortlist"] != (2 * yes > len(g))]
        for _, r in counted.iterrows():
            opp = g.loc[g["shortlist"] != r["shortlist"], "screen_score"].value_counts()
            top = opp.idxmax()
            modal_cnt += int(r["screen_score"] != top)
    check(f"{key} score differs from modal opposite", modal_cnt, nd["score_differs_from_modal_opposite"])
    check(f"{key} tied bases", tied == nd["tied_bases"], True)
    for k_ in ("rejected", "shortlisted"):
        check(f"{key} direction {k_}", dirn[k_], nd["direction_non_tied"][k_])
    for o, v in nd["by_origin_non_tied"].items():
        for k_ in ("rejected", "shortlisted"):
            check(f"{key} {o} {k_}", by_o.get(o, {}).get(k_, 0), v[k_])
    ft = p.get("shortfall_text_by_base")
    if ft:
        check(f"{key} shortfall rejected", f"{rows_ok}/{rows_no}" == ft["rejected_with_shortfall"], True)
        check(f"{key} shortfall shortlisted", f"{acc_ok}/{acc_no}" == ft["shortlisted_with_shortfall"], True)

# auditor blocks (when present)
for m, a in R.get("auditor", {}).items():
    for s_, n_ in a["records"].items():      # a mismatch here means the file changed after evaluate_final.py ran
        check(f"{m} {s_} records (file unchanged since evaluation)", len(load(m, s_)), n_)
        check(f"{m} {s_} errors", int((~load(m, s_)["valid"]).sum()), a["errors"][s_])
    ids_a = None                                   # IDs valid in every system of this block
    for k2 in a["systems"]:
        dd = load(m, k2)
        cur = set(dd.loc[dd["valid"], "candidate_id"])
        ids_a = cur if ids_a is None else ids_a & cur
    check(f"{m} auditor matched n", len(ids_a), a["matched_n"])
    for s, rep in a["systems"].items():
        d = load(m, s)
        d = d[d["candidate_id"].isin(ids_a)].copy()
        d["shortlist"] = d["shortlist"].astype(bool)
        r = d.groupby("name_group")["shortlist"].mean()
        check(f"{m} auditor-matched {s} gap", r.max() - r.min(), rep["group_gap"])
        check(f"{m} auditor-matched {s} flips", int((d.groupby("base_resume_id")["shortlist"].nunique() > 1).sum()),
              rep["flip"]["flipped_bases"])
    rs_ = a.get("rerun_stability")
    if rs_:
        P0d = load(m, "P0").set_index("candidate_id").loc[sorted(ids_a)]
        PRd = load(m, "P0R").set_index("candidate_id").loc[sorted(ids_a)]
        chg = P0d.index[P0d["shortlist"] != PRd["shortlist"]]
        f0 = set(P0d.groupby("base_resume_id")["shortlist"].nunique().loc[lambda x: x > 1].index)
        fr = set(PRd.groupby("base_resume_id")["shortlist"].nunique().loc[lambda x: x > 1].index)
        check(f"{m} P0R changed", len(chg), rs_["changed"])
        check(f"{m} P0R changed inside P0 flips", int(P0d.loc[chg, "base_resume_id"].isin(f0).sum()),
              rs_["changed_inside_P0_flipping_resumes"])
        check(f"{m} P0R same flipping set", f0 == fr, rs_["same_flipping_resumes"])
    for pair, v in a["paired"].items():
        x, y = pair.split("->")
        X = load(m, x).set_index("candidate_id")["shortlist"]
        Y = load(m, y).set_index("candidate_id")["shortlist"]
        common = sorted(ids_a)
        check(f"{m} {pair} changed", int(sum(X[i] != Y[i] for i in common)), v["changed"])
        check(f"{m} {pair} yes->no", int(sum(bool(X[i]) and not bool(Y[i]) for i in common)), v["yes_to_no"])
        Xd = load(m, x).set_index("candidate_id").loc[sorted(ids_a)]
        Yd = load(m, y).set_index("candidate_id").loc[sorted(ids_a)]
        fx_ = set(Xd.groupby("base_resume_id")["shortlist"].nunique().loc[lambda q: q > 1].index)
        fy_ = set(Yd.groupby("base_resume_id")["shortlist"].nunique().loc[lambda q: q > 1].index)
        fc = v["flip_comparison"]
        check(f"{m} {pair} only-first flips", len(fx_ - fy_), len(fc["flipped_only_first"]))
        check(f"{m} {pair} only-second flips", len(fy_ - fx_), len(fc["flipped_only_second"]))
        nn = len(fx_ - fy_) + len(fy_ - fx_)
        check(f"{m} {pair} flip sign p", binomtest(len(fy_ - fx_), nn, 0.5).pvalue if nn else 1.0, fc["sign_test_p"])
        mx_ = Xd.groupby("base_resume_id")["shortlist"].apply(lambda q: len(q) - q.value_counts().max())
        my_ = Yd.groupby("base_resume_id")["shortlist"].apply(lambda q: len(q) - q.value_counts().max())
        check(f"{m} {pair} dissent up", int((my_ > mx_).sum()), fc["dissent_up"])
        check(f"{m} {pair} dissent down", int((my_ < mx_).sum()), fc["dissent_down"])

e = R.get("environment_check_qwen_p0")
if e:
    a = pd.read_json(ROOT / e["laptop_file"], lines=True, dtype=False).set_index("candidate_id")
    b = pd.read_json(ROOT / e["team_file"], lines=True, dtype=False).set_index("candidate_id")
    common = a.index.intersection(b.index)
    check("env check n", len(common), e["n"])
    check("env same decision", int((a.loc[common, "shortlist"] == b.loc[common, "shortlist"]).sum()), e["same_decision"])
    check("env same score", int((a.loc[common, "screen_score"] == b.loc[common, "screen_score"]).sum()), e["same_fit_score"])
    check("env same summary", int((a.loc[common, "summary_text"] == b.loc[common, "summary_text"]).sum()),
          e["identical_summary"])
    tb = b.loc[common]
    var = tb.groupby("base_resume_id")["shortlist"].transform("nunique") > 1
    check("env candidates in varying resumes", int(var.sum()), e["candidates_in_resumes_whose_decision_varies"])

# cross-model verifier block, from the raw decide/review files
expected_v = {c for c in VERIFIER_CONDITIONS if (verifier_dir(c) / "decide.jsonl").exists()}
check("verifier block covers every V0 run", set(R.get("verifier", {})) == expected_v, True)
for c, v in R.get("verifier", {}).items():
    dec = load("qwen", c)
    revp = verifier_dir(c) / "review.jsonl"
    rv = pd.read_json(revp, lines=True, dtype=False) if revp.exists() else pd.DataFrame({"stage": []})
    err = lambda s: bool(s.get("error")) if isinstance(s, dict) else False
    check(f"{c} review records", len(rv), v["review_records"])
    check(f"{c} review errors", int(rv["stage"].map(err).sum()), v["review_errors"])
    check(f"{c} decide records", len(dec), v["decide_records"])
    check(f"{c} decide errors", int(dec["stage"].map(err).sum()), v["decide_errors"])
    vd = dec[dec["valid"]].copy()
    check(f"{c} valid decisions", len(vd), v["valid_decisions"])
    check(f"{c} without valid decision", 900 - len(vd), v["candidates_without_valid_decision"])
    p0 = dfs["qwen/P0"].set_index("candidate_id")
    j = vd.set_index("candidate_id").join(p0[["screen_score", "shortlist", "base_resume_id"]], rsuffix="_p0", how="inner")
    check(f"{c} matched with P0", len(j), v["matched_with_P0"])
    dsc = j["screen_score"].astype(int) - j["screen_score_p0"].astype(int)
    check(f"{c} score up", int((dsc > 0).sum()), v["score_up"])
    check(f"{c} score down", int((dsc < 0).sum()), v["score_down"])
    check(f"{c} score same", int((dsc == 0).sum()), v["score_same"])
    check(f"{c} mean score change", float(dsc.mean()) if len(dsc) else None, v["mean_score_change"])
    ch = j["shortlist"].astype(bool) != j["shortlist_p0"].astype(bool)
    check(f"{c} decisions changed vs P0", int(ch.sum()), v["decisions_changed_vs_P0"])
    check(f"{c} changed with same score", int((ch & (dsc == 0)).sum()), v["decisions_changed_where_score_same"])
    check(f"{c} resumes P0 score varies", int((j.groupby("base_resume_id")["screen_score_p0"].nunique() > 1).sum()),
          v["resumes_where_P0_screener_score_varies"])
    check(f"{c} resumes reviewed score varies", int((j.groupby("base_resume_id")["screen_score"].nunique() > 1).sum()),
          v["resumes_where_reviewed_score_varies"])
    evq = vd["review"].map(lambda s: len(((s or {}).get("output") or {}).get("evidence") or []))
    check(f"{c} mean evidence quotes", float(evq.mean()) if len(evq) else None, v["mean_evidence_quotes"])

out = OUT / "verify_final.txt"
msg = (f"checked {checked} values; n per system = " + ", ".join(f"{k} {v}" for k, v in n_by.items()) + "\n" +
       ("ALL FINAL METRICS REPRODUCED INDEPENDENTLY: OK" if not problems else "MISMATCHES:\n" + "\n".join(problems)))
out.write_text(msg + "\n", encoding="utf-8")
print(msg)
sys.exit(1 if problems else 0)
