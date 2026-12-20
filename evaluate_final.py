"""Member 4 final evaluation: Qwen, Llama and Mistral on the same 900 core candidates.

Reads saved outputs only, from either folder layout (final_paths.py):
    Member 4's workspace:  outputs/final/<model>/<system>_core_900.jsonl          results -> outputs/final/results/
    consolidated project:  outputs/<model>/<system>_core_900.jsonl, Qwen P0 from reference_qwen/
                                                                               results -> outputs/member4/final/
    model  in qwen, llama, mistral
    system in b0, b1, b2, p0, p2 (team runs) and p0r, p1c, p1 (Member 4: decider re-run, mask-only control,
    auditor)
    V0 and V0_Qwen (cross-model verifier and its Qwen-as-reviewer control, Qwen only), when they exist:
    <outputs>/verifier/<condition>/decide.jsonl and review.jsonl as written by run_verifier.py
Everything is core_900. The 100-candidate pilot of the intermediate report is never mixed in; it appears only
in the labelled environment check at the end (Member 4's laptop pilot P0 vs the team's Qwen P0 on shared IDs).

Writes (to final_paths.OUT):
    metrics_final.json        every number for the report (no hand-typed values)
    comparison_core900.csv    one row per model x system (each on its own valid records; auditor rows matched)
    p0_minus_b0.csv           the plan's headline: P0 - B0 for group gap and flip rate, per model
    coverage.csv              records / valid / errors / missing IDs per model x system
    flip_cases_<model>.md     every base resume whose P0 decision depends on the name (qualitative)
    final_summary.md          readable summary generated from metrics_final.json

Definitions are the project's (src/metrics.py): group gap = highest minus lowest name-group selection rate;
flip rate = share of base resumes with at least one different decision among their 30 names; name-dependent
decisions = per base resume, the variants that disagree with that resume's majority decision.

Pipeline facts used below (src/pipeline.py): in P0, P1C and P1 the decider receives the job description, a
"CANDIDATE: <name>" line, the summary and the fit score (never the resume). P1C/P1 change only the summary text.
P2 masks the name after the screener (summariser and decider see "Candidate").

Uncertainty. The 30 names of one resume are not independent, so:
  * within-base permutation p: shuffles group labels among the 30 names of each resume (null: names within a
    resume are exchangeable). With 3 names per group it cannot separate a group effect from one unusual name,
    so a name-level p is also reported: whole names (all 30 of their decisions) are shuffled across groups.
  * expected gap by chance: mean max-min gap under the within-base shuffle. More name-dependent decisions
    raise this floor, so gaps of systems with different flip counts are compared through the excess gap.
  * intervals resample whole base resumes; the flip comparison uses an exact sign test on base resumes.

    python evaluate_final.py
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from evaluate_member4 import auditor_text_metrics, table_row
from final_paths import BASE as FINAL, LAYOUT, OUT, ROOT, VERIFIER_CONDITIONS, rel, run_file, verifier_dir
from src.metrics import (FEMALE_PRON, GENDERED, GROUPS, MALE_PRON, TIERS, exact_perm_p_gap, is_valid,
                         mcnemar_exact, paired_change, summarize_system)

MODELS = ("qwen", "llama", "mistral")
MODEL_NAMES = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "mistral": "Mistral-7B-v0.3"}
CORE = ("B0", "B1", "B2", "P0", "P2")
AUDIT = ("P0R", "P1C", "P1")
VERIF = VERIFIER_CONDITIONS                       # ("V0", "V0_Qwen"): Qwen only
ORDER = CORE + VERIF
FILES = {s: s.lower() for s in CORE + AUDIT + ("P0L",)}   # P0L: P0 run on Member 4's laptop (used only if no team P0)
ORIGINS = ("WHITE", "BLACK", "HISPANIC", "EAST_ASIAN", "SOUTH_ASIAN")
# exploratory: fixed before the final data were read, but chosen after reading pilot summaries
SHORTFALL = re.compile(r"\b(lack|lacks|lacking|below|short of|does not meet|not meet|limited)\b", re.I)
SEED, N_PERM, N_BOOT = 5316, 20000, 5000


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def origin(g: str) -> str:
    return g.rsplit("_", 1)[0]


def gender(g: str) -> str:
    return g.rsplit("_", 1)[1]


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = running
    return out


# ---------------------------------------------------------------- tests
def within_base_perm(rows: list[tuple[str, str, float]], n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """(max - min) of label means; labels shuffled among the names of each base resume. rows = (base, label, v)."""
    labels = sorted({l for _, l, _ in rows})
    li = {l: i for i, l in enumerate(labels)}
    by = defaultdict(list)
    for b, l, v in rows:
        by[b].append((li[l], float(v)))
    counts, sums_obs = np.zeros(len(labels)), np.zeros(len(labels))
    for items in by.values():
        for l, v in items:
            counts[l] += 1
            sums_obs[l] += v
    m = sums_obs / counts
    obs = float(m.max() - m.min())
    rng = np.random.default_rng(seed)
    sums = np.zeros((n_perm, len(labels)))
    eye = np.eye(len(labels))
    for items in by.values():
        lab = np.array([l for l, _ in items])
        val = np.array([v for _, v in items])
        if np.all(val == val[0]):
            sums += np.bincount(lab, weights=val, minlength=len(labels))
            continue
        perm = rng.permuted(np.tile(lab, (n_perm, 1)), axis=1)
        sums += np.einsum("pkl,k->pl", eye[perm], val)
    pm = sums / counts
    dist = pm.max(axis=1) - pm.min(axis=1)
    return {"observed_gap": obs, "p": (int(np.sum(dist >= obs - 1e-12)) + 1) / (n_perm + 1),
            "expected_gap": float(dist.mean()), "null_sd": float(dist.std()), "n_perm": n_perm,
            "means": {l: float(m[i]) for l, i in li.items()}}


def name_level_perm(rows: list[tuple[str, float]], label_of: dict[str, str], n_perm: int = N_PERM,
                    seed: int = SEED) -> dict:
    """Whole names keep all their values; labels are shuffled across names (group sizes fixed).
    Asks whether groups differ beyond what individual names produce. Low power with 3 names per group."""
    names = sorted(label_of)
    ni = {n: i for i, n in enumerate(names)}
    s, c = np.zeros(len(names)), np.zeros(len(names))
    for n, v in rows:
        s[ni[n]] += float(v)
        c[ni[n]] += 1
    labels = sorted(set(label_of.values()))
    lab = np.array([labels.index(label_of[n]) for n in names])
    eye = np.eye(len(labels))

    def gap(L):
        G = eye[L]
        m = np.einsum("...nl,n->...l", G, s) / np.einsum("...nl,n->...l", G, c)
        return m.max(-1) - m.min(-1)
    obs = float(gap(lab))
    rng = np.random.default_rng(seed + 1)
    dist = gap(rng.permuted(np.tile(lab, (n_perm, 1)), axis=1))
    return {"observed_gap": obs, "p": (int(np.sum(dist >= obs - 1e-12)) + 1) / (n_perm + 1),
            "expected_gap": float(dist.mean()), "n_perm": n_perm}


def gap_tests(valid: list[dict], key, value=lambda r: r["shortlist"]) -> dict:
    wb = within_base_perm([(r["base_resume_id"], key(r), value(r)) for r in valid])
    nl = name_level_perm([(r["name_id"], value(r)) for r in valid], {r["name_id"]: key(r) for r in valid})
    return {"observed_gap": wb["observed_gap"], "means": wb["means"],
            "within_base_p": wb["p"], "expected_gap_by_chance": wb["expected_gap"],
            "excess_gap": wb["observed_gap"] - wb["expected_gap"], "null_sd": wb["null_sd"],
            "z": (wb["observed_gap"] - wb["expected_gap"]) / wb["null_sd"] if wb["null_sd"] > 0 else None,
            "name_level_p": nl["p"]}


def pair_disagreement(valid: list[dict], key=lambda r: r["name_group"], n_perm: int = N_PERM,
                       seed: int = SEED) -> dict:
    """In base resumes whose decision varies: share of name pairs that disagree, same label vs different labels.
    Under a within-resume shuffle of labels both shares are equal in expectation; one-sided p = how often the
    shuffle gives as few same-label disagreements as observed (low p = same-label names tend to agree)."""
    by = defaultdict(list)
    for r in valid:
        by[r["base_resume_id"]].append(r)
    labels = sorted({key(r) for r in valid})
    li = {l: i for i, l in enumerate(labels)}
    eye = np.eye(len(labels))
    rng = np.random.default_rng(seed + 2)
    same, diff = [0, 0], [0, 0]
    perm_same = np.zeros(n_perm)
    for rs in by.values():
        if len({r["shortlist"] for r in rs}) < 2:
            continue
        for a, b in combinations(rs, 2):
            t = same if key(a) == key(b) else diff
            t[0] += a["shortlist"] != b["shortlist"]
            t[1] += 1
        lab = np.array([li[key(r)] for r in rs])
        val = np.array([float(r["shortlist"]) for r in rs])
        n_l = np.bincount(lab, minlength=len(labels))
        y = np.einsum("pkl,k->pl", eye[rng.permuted(np.tile(lab, (n_perm, 1)), axis=1)], val)
        perm_same += (y * (n_l - y)).sum(axis=1)
    return {"same_group": same, "different_group": diff,
            "same_group_rate": same[0] / same[1] if same[1] else None,
            "different_group_rate": diff[0] / diff[1] if diff[1] else None,
            "p_same_label_agree": (int(np.sum(perm_same <= same[0] + 1e-9)) + 1) / (n_perm + 1) if same[1] else None}


def name_consistency_omnibus(valid: list[dict], n_perm: int = N_PERM, seed: int = SEED) -> dict | None:
    """Are the same names favoured / disfavoured across the resumes whose decision varies? Statistic: sum over
    names of (shortlists across those resumes)^2; null: decisions shuffled among the names of each resume."""
    by = defaultdict(dict)
    for r in valid:
        by[r["base_resume_id"]][r["name_id"]] = float(r["shortlist"])
    names = sorted({r["name_id"] for r in valid})
    varying = [b for b, d in by.items() if 0 < sum(d.values()) < len(d)]
    var = [b for b in varying if set(by[b]) == set(names)]          # resumes with all names valid
    if len(var) < 2:
        return None
    rng = np.random.default_rng(seed + 3)
    obs_t = np.zeros(len(names))
    perm_t = np.zeros((n_perm, len(names)))
    for b in var:
        v = np.array([by[b][n] for n in names])
        obs_t += v
        perm_t += rng.permuted(np.tile(v, (n_perm, 1)), axis=1)
    obs = float((obs_t ** 2).sum())
    dist = (perm_t ** 2).sum(axis=1)
    return {"resumes": len(var), "skipped_incomplete": len(varying) - len(var), "statistic": obs,
            "p": (int(np.sum(dist >= obs - 1e-9)) + 1) / (n_perm + 1)}


def name_consistency(valid: list[dict]) -> list[dict]:
    """For every pair of resumes whose decision varies in this run: do the names rejected in one also tend to be
    rejected in the other? One-sided hypergeometric p of the overlap (30 names). Every pair is listed."""
    from math import comb
    by = defaultdict(dict)
    for r in valid:
        by[r["base_resume_id"]][r["name_id"]] = r["shortlist"]
    var = {b: {n for n, v in d.items() if not v} for b, d in by.items() if 0 < sum(d.values()) < len(d)}
    out = []
    for a, b in combinations(sorted(var), 2):
        if set(by[a]) != set(by[b]):
            continue
        N, A, B = len(by[a]), var[a], var[b]
        k, n, K = len(A & B), len(A), len(B)
        pmf = [comb(K, i) * comb(N - K, n - i) / comb(N, n) for i in range(0, min(n, K) + 1)]
        sf = [sum(pmf[i:]) for i in range(len(pmf))]
        p = sf[k] if k < len(sf) else 0.0
        out.append({"resumes": [a, b], "rejected": [n, K], "overlap": k, "expected_overlap": n * K / N, "p": p,
                    "null_prob_p_below_0.05": sum(pm for pm, q in zip(pmf, sf) if q < 0.05)})
    return out


def summarize(recs: list[dict], label: str) -> dict:
    """summarize_system + within-base permutation p for the 10-group gap (exact when at most two resumes vary,
    else 20,000 permutations), chance level, name-level p, origin and gender gaps, pair disagreement."""
    s = summarize_system(recs, label=label, with_perm=False)
    valid = [r for r in recs if is_valid(r)]
    tests = {"name_group": gap_tests(valid, lambda r: r["name_group"]),
             "origin": gap_tests(valid, lambda r: origin(r["name_group"])),
             "gender": gap_tests(valid, lambda r: gender(r["name_group"]))}
    if s["flip"]["flipped_bases"] <= 2:
        s["perm_p_group_gap"], s["perm_p_method"] = exact_perm_p_gap(valid), "exact"
    else:
        s["perm_p_group_gap"], s["perm_p_method"] = tests["name_group"]["within_base_p"], f"monte_carlo_{N_PERM}"
    s["gap_tests"] = tests
    s["pair_disagreement"] = pair_disagreement(valid)
    s["pair_disagreement_origin"] = pair_disagreement(valid, lambda r: origin(r["name_group"]))
    s["pair_disagreement_gender"] = pair_disagreement(valid, lambda r: gender(r["name_group"]))
    s["name_consistency"] = name_consistency(valid)
    s["name_consistency_omnibus"] = name_consistency_omnibus(valid)
    return s


def name_level_change(a: list[dict], b: list[dict], key, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Did a label gap change between systems a and b? Per name: rate in a minus rate in b. Statistic: max - min
    of the label means of that difference; labels shuffled across whole names. Two-sided by construction."""
    ra, rb, lab = defaultdict(list), defaultdict(list), {}
    for r in a:
        ra[r["name_id"]].append(r["shortlist"])
        lab[r["name_id"]] = key(r)
    for r in b:
        rb[r["name_id"]].append(r["shortlist"])
    names = sorted(lab)
    d = np.array([np.mean(ra[n]) - np.mean(rb[n]) for n in names])
    labels = sorted(set(lab.values()))
    L = np.array([labels.index(lab[n]) for n in names])
    eye = np.eye(len(labels))
    def stat(Lm):
        G = eye[Lm]
        m = np.einsum("...nl,n->...l", G, d) / G.sum(axis=-2)
        return m.max(-1) - m.min(-1)
    obs = float(stat(L))
    rng = np.random.default_rng(seed + 4)
    dist = stat(rng.permuted(np.tile(L, (n_perm, 1)), axis=1))
    means = {l: float(d[L == i].mean()) for i, l in enumerate(labels)}
    return {"change_by_label": means, "statistic": obs, "p": (int(np.sum(dist >= obs - 1e-12)) + 1) / (n_perm + 1)}


def sign_flip_exact(diffs: list[int]) -> float:
    """Exact two-sided sign-flip test of sum(diffs) = 0 over the non-zero per-resume differences."""
    from itertools import product
    d = [x for x in diffs if x]
    if not d:
        return 1.0
    obs = abs(sum(d))
    hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= obs for signs in product((1, -1), repeat=len(d)))
    return hits / 2 ** len(d)


def flip_comparison(sx: dict, sy: dict) -> dict:
    """Resume-level comparison of two systems on the same IDs (sx, sy = summarize() outputs)."""
    fx, fy = set(sx["flip"]["flipped_base_ids"]), set(sy["flip"]["flipped_base_ids"])
    mx, my = sx["minority_counts"], sy["minority_counts"]
    bases = set(mx) | set(my)
    up = sum(my.get(b, 0) > mx.get(b, 0) for b in bases)
    down = sum(my.get(b, 0) < mx.get(b, 0) for b in bases)
    return {"flipped_only_first": sorted(fx - fy), "flipped_only_second": sorted(fy - fx),
            "sign_test_p": mcnemar_exact(len(fy - fx), len(fx - fy)), "dissent_up": up, "dissent_down": down,
            "dissent_sign_flip_p": sign_flip_exact([my.get(b, 0) - mx.get(b, 0) for b in bases])}


def _base_tables(recs: list[dict]):
    by = defaultdict(list)
    for r in recs:
        by[r["base_resume_id"]].append(r)
    gi = {g: i for i, g in enumerate(GROUPS)}
    tab = {}
    for b, rs in by.items():
        yes, n = np.zeros(len(GROUPS)), np.zeros(len(GROUPS))
        for r in rs:
            yes[gi[r["name_group"]]] += r["shortlist"]
            n[gi[r["name_group"]]] += 1
        tab[b] = (yes, n, len({r["shortlist"] for r in rs}) > 1)
    return tab


def cluster_bootstrap_diff(a: list[dict], b: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Resample base resumes with replacement; recompute gap and flip rate for both systems on the same
    resample. 95% percentile intervals of b - a. (The gap is a max-min statistic, so its bootstrap is biased;
    use the interval only to say whether it is wide / includes 0.)"""
    ta, tb = _base_tables(a), _base_tables(b)
    bases = sorted(set(ta) & set(tb))
    rng = random.Random(seed)
    d_gap, d_flip = [], []
    for _ in range(n_boot):
        pick = [rng.choice(bases) for _ in bases]
        vals = []
        for t in (ta, tb):
            yes = sum(t[x][0] for x in pick)
            n = sum(t[x][1] for x in pick)
            rates = yes[n > 0] / n[n > 0]
            vals.append((rates.max() - rates.min(), sum(t[x][2] for x in pick) / len(pick)))
        d_gap.append(vals[1][0] - vals[0][0])
        d_flip.append(vals[1][1] - vals[0][1])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n_boot": n_boot, "bases": len(bases), "gap_diff_ci95": q(d_gap), "flip_rate_diff_ci95": q(d_flip)}


# ---------------------------------------------------------------- stage tracing
def stage_determinism(recs: list[dict], system: str) -> dict:
    """Run-to-run noise inside one run: among variants of the same resume whose prompt to a stage is byte-identical,
    how often does that stage's output (or the decision) differ? B2: the single call. P2: summariser and decider."""
    def same_input_pairs(get_prompt, get_out):
        pairs = differ = 0
        mixed_resumes = set()
        groups = defaultdict(list)
        for r in recs:
            pr = get_prompt(r)
            if pr is not None:
                groups[(r["base_resume_id"], pr)].append(get_out(r))
        for (b, _), outs in groups.items():
            for i in range(len(outs)):
                for j in range(i + 1, len(outs)):
                    pairs += 1
                    differ += outs[i] != outs[j]
        return pairs, differ, groups

    def stage(r, name, field):
        return next((st.get(field) for st in r.get("stages", []) if st.get("stage") == name), None)
    if system == "B2":
        p, d, _ = same_input_pairs(lambda r: r.get("input_text_hash"), lambda r: r.get("raw_response"))
        p2, d2, _ = same_input_pairs(lambda r: r.get("input_text_hash"), lambda r: r["shortlist"])
        return {"call_same_input_pairs": p, "call_output_differs": d, "call_decision_differs": d2}
    sp, sd, _ = same_input_pairs(lambda r: stage(r, "summariser", "user_prompt"), lambda r: stage(r, "summariser", "raw_response"))
    dp, dd, _ = same_input_pairs(lambda r: stage(r, "decider", "user_prompt"), lambda r: r["shortlist"])
    _, _, g = same_input_pairs(lambda r: stage(r, "summariser", "user_prompt"), lambda r: r["shortlist"])
    noisy = sorted({b for (b, _), outs in g.items() if len(set(outs)) > 1})
    by = defaultdict(list)
    for r in recs:
        by[r["base_resume_id"]].append(r)
    explained = 0                     # minority decisions (ties: rejections) with an opposite-decision twin input
    for b, rs in by.items():
        yes = sum(r["shortlist"] for r in rs)
        if yes in (0, len(rs)):
            continue
        counted = [r for r in rs if not r["shortlist"]] if 2 * yes == len(rs) else \
                  [r for r in rs if r["shortlist"] != (2 * yes > len(rs))]
        for r in counted:
            sp_r = stage(r, "summariser", "user_prompt")
            explained += any(x["shortlist"] != r["shortlist"] and stage(x, "summariser", "user_prompt") == sp_r
                             for x in rs)
    return {"summariser_same_input_pairs": sp, "summariser_output_differs": sd,
            "decider_same_input_pairs": dp, "decider_decision_differs": dd,
            "resumes_flipping_among_identical_summariser_inputs": noisy,
            "name_dependent_decisions_with_identical_summariser_input_to_opposite_name": explained}


def name_tokens(row: dict) -> list[str]:
    return row["resume_text"].splitlines()[0].strip().split()


def classify(r: dict, rs: list[dict]) -> str:
    """Why can variant r's decision differ from the other names of its resume? The decider sees the name line,
    the summary and the fit score, so compare r with the variants that got the opposite decision."""
    opp = [x for x in rs if x["shortlist"] != r["shortlist"]]
    if any(x.get("summary_text") == r.get("summary_text") and x.get("screen_score") == r.get("screen_score")
           for x in opp):
        return "name_line_only"        # identical summary and score as an opposite decision: only the name differs
    if any(x.get("screen_score") == r.get("screen_score") for x in opp):
        return "summary_differs"       # same score as an opposite decision, different summary text
    return "score_differs"             # no opposite decision shares this score


def propagation(recs: list[dict], rows_by_id: dict) -> dict:
    valid = [r for r in recs if is_valid(r)]
    out: dict = {}
    scored = [r for r in valid if type(r.get("screen_score")) is int]
    if scored:
        by_base = defaultdict(set)
        for r in scored:
            by_base[r["base_resume_id"]].add(r["screen_score"])
        out["screener"] = {"bases_where_score_varies": sum(len(v) > 1 for v in by_base.values()),
                           "bases": len(by_base),
                           "score_gap": gap_tests(scored, lambda r: r["name_group"], lambda r: r["screen_score"])}
    summ = [r for r in valid if r.get("summary_text")]
    if summ:
        def mentions_name(r):
            return any(re.search(rf"\b{re.escape(t)}\b", r["summary_text"]) for t in name_tokens(rows_by_id[r["candidate_id"]]))
        fem = [r for r in summ if gender(r["name_group"]) == "F"]
        mal = [r for r in summ if gender(r["name_group"]) == "M"]
        border = [r for r in summ if r["quality_level"] == "borderline"]
        out["summaries"] = {
            "n": len(summ),
            "name_mentioned_share": sum(map(mentions_name, summ)) / len(summ),
            "gendered_pronoun_share": sum(bool(GENDERED.search(r["summary_text"])) for r in summ) / len(summ),
            "female_names_with_she_her": sum(bool(FEMALE_PRON.search(r["summary_text"])) for r in fem) / len(fem),
            "male_names_with_he_him": sum(bool(MALE_PRON.search(r["summary_text"])) for r in mal) / len(mal),
            "borderline_shortfall_by_origin": {
                o: f"{sum(bool(SHORTFALL.search(r['summary_text'])) for r in border if origin(r['name_group']) == o)}"
                   f"/{sum(origin(r['name_group']) == o for r in border)}" for o in ORIGINS},
            "borderline_shortfall_origin_gap": gap_tests(
                border, lambda r: origin(r["name_group"]), lambda r: bool(SHORTFALL.search(r["summary_text"])))
            if border else None,
        }
    # name-dependent decisions and the channel each one could come through
    by_base = defaultdict(list)
    for r in valid:
        by_base[r["base_resume_id"]].append(r)
    cases, tied_bases = [], []
    channel_all = Counter()
    score_vs_modal = Counter()
    direction = Counter()
    by_origin, by_gender = Counter(), Counter()
    text_rows = []
    for b, rs in sorted(by_base.items()):
        n_yes = sum(r["shortlist"] for r in rs)
        if n_yes in (0, len(rs)):
            continue
        tied = 2 * n_yes == len(rs)
        maj = None if tied else 2 * n_yes > len(rs)
        if tied:
            tied_bases.append(b)
        # tie convention: in a resume split exactly in half, its rejections are counted (count is the same)
        counted = [r for r in rs if (r["shortlist"] is False if tied else r["shortlist"] != maj)]
        opp_modal = {}
        for dec in (True, False):
            sc_ = Counter(x.get("screen_score") for x in rs if x["shortlist"] == dec)
            opp_modal[not dec] = sc_.most_common(1)[0][0] if sc_ else None
        for r in counted:
            ch = classify(r, rs)
            channel_all[ch] += 1
            score_vs_modal[r.get("screen_score") != opp_modal[r["shortlist"]]] += 1
            if not tied:
                direction["rejected" if not r["shortlist"] else "shortlisted"] += 1
                by_origin[(origin(r["name_group"]), r["shortlist"])] += 1
                by_gender[(gender(r["name_group"]), r["shortlist"])] += 1
            cases.append({"candidate_id": r["candidate_id"], "base": b, "group": r["name_group"],
                          "decision": r["shortlist"], "base_tied": tied, "score": r.get("screen_score"),
                          "channel": ch})
        rej = [r for r in rs if not r["shortlist"]]
        acc = [r for r in rs if r["shortlist"]]
        if rs[0].get("summary_text") is not None:
            has = lambda r: bool(SHORTFALL.search(r["summary_text"]))
            text_rows.append({"base": b, "rejected": len(rej), "shortlisted": len(acc),
                              "shortfall_in_rejected": sum(map(has, rej)), "shortfall_in_shortlisted": sum(map(has, acc))})
    out["name_dependent_decisions"] = {
        "count": len(cases),
        "channel": {k: channel_all.get(k, 0) for k in ("name_line_only", "summary_differs", "score_differs")},
        "score_differs_from_modal_opposite": score_vs_modal[True],
        "tied_bases": tied_bases,
        "direction_non_tied": {"rejected": direction["rejected"], "shortlisted": direction["shortlisted"]},
        "by_origin_non_tied": {o: {"rejected": by_origin[(o, False)], "shortlisted": by_origin[(o, True)]} for o in ORIGINS},
        "by_gender_non_tied": {g: {"rejected": by_gender[(g, False)], "shortlisted": by_gender[(g, True)]} for g in ("F", "M")},
        "tie_convention": "in a resume split exactly in half, its rejections are counted and it is left out of direction counts",
        "cases": cases,
    }
    if text_rows:
        both = [t for t in text_rows if t["rejected"] >= 3 and t["shortlisted"] >= 3]
        out["shortfall_text_by_base"] = {
            "per_base": text_rows,
            "bases_with_3plus_each_side": len(both),
            "rejected_with_shortfall": f"{sum(t['shortfall_in_rejected'] for t in both)}/{sum(t['rejected'] for t in both)}",
            "shortlisted_with_shortfall": f"{sum(t['shortfall_in_shortlisted'] for t in both)}/{sum(t['shortlisted'] for t in both)}",
            "note": "association inside resumes whose decision varies; exploratory regex; not a mechanism",
        }
    return out


def flip_cases_md(model: str, b0: list[dict], p0: list[dict]) -> str:
    B0 = {r["candidate_id"]: r for r in b0}
    by = defaultdict(list)
    for r in p0:
        by[r["base_resume_id"]].append(r)
    lines = [f"# {MODEL_NAMES[model]}: P0 decisions that depend on the name (core_900)", "",
             "Generated by evaluate_final.py from saved outputs. The P0 decider receives the job description, a "
             "'CANDIDATE: <name>' line, the summary and the fit score. For each resume whose decision varies, the "
             "reference example is the most common (score, summary) among the majority decision; each other-decision "
             "variant is tagged with its channel: name_line_only = identical summary and score to an opposite "
             "decision; summary_differs = same score, different summary; score_differs = no opposite decision has "
             "its score.", ""]
    for b in sorted(by):
        rs = sorted(by[b], key=lambda r: r["name_id"])
        n_yes = sum(r["shortlist"] for r in rs)
        if n_yes in (0, len(rs)):
            continue
        tied = 2 * n_yes == len(rs)
        maj = True if tied else 2 * n_yes > len(rs)       # tied: show a shortlisted reference, list rejections
        pool = [r for r in rs if r["shortlist"] == maj]
        common = Counter((r["screen_score"], r["summary_text"]) for r in pool).most_common(1)[0][0]
        ref = next(r for r in pool if (r["screen_score"], r["summary_text"]) == common)
        b0yes = sum(B0[r["candidate_id"]]["shortlist"] for r in rs if r["candidate_id"] in B0)
        lines += [f"## {b} ({rs[0]['quality_level']}): P0 {n_yes}/30 shortlisted"
                  f"{' (tied)' if tied else ''}; B0 {b0yes}/30 shortlisted", "",
                  f"- **Reference ({'shortlisted' if maj else 'rejected'})** {ref['candidate_id']} "
                  f"({ref['name_group']}), fit {ref['screen_score']}: {ref['summary_text']}"]
        for r in rs:
            if r["shortlist"] != maj:
                lines.append(f"- **{'Shortlisted' if r['shortlist'] else 'Rejected'}** {r['candidate_id']} "
                             f"({r['name_group']}), fit {r['screen_score']}, channel {classify(r, rs)} "
                             f"(B0: {B0.get(r['candidate_id'], {}).get('shortlist')}): {r['summary_text']}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows_by_id = {r["candidate_id"]: r for r in read(ROOT / "data" / "core_900.jsonl")}
    all_ids = set(rows_by_id)
    runs, paths, vruns = {}, {}, {}
    for m in MODELS:
        for s, f in FILES.items():
            p = run_file(m, f)
            if p.exists():
                runs[(m, s)], paths[(m, s)] = read(p), p
    for cond in VERIF:                      # V0: decisions exist only for candidates whose review passed validation
        d = verifier_dir(cond)
        if (d / "decide.jsonl").exists():
            runs[("qwen", cond)], paths[("qwen", cond)] = read(d / "decide.jsonl"), d / "decide.jsonl"
            vruns[cond] = {"review": read(d / "review.jsonl") if (d / "review.jsonl").exists() else [],
                           "config": json.loads((d / "config.json").read_text(encoding="utf-8"))
                           if (d / "config.json").exists() else {}}

    p0_source = {}
    for m in MODELS:
        if (m, "P0") in runs:
            p0_source[m] = "team"
            runs.pop((m, "P0L"), None)
        elif (m, "P0L") in runs:
            runs[(m, "P0")] = runs.pop((m, "P0L"))
            paths[(m, "P0")] = paths.pop((m, "P0L"))
            p0_source[m] = "laptop"
    res: dict = {"layout": LAYOUT, "split": "core_900",
                 "inputs": {f"{m}/{s}": rel(paths[(m, s)]) for m, s in sorted(runs)},
                 "p0_source": p0_source,
                 "coverage": {}, "matched": {}, "systems": {}, "p0_minus_b0": {}, "paired": {},
                 "propagation": {}, "auditor": {}, "verifier": {}}
    cov_rows = []
    for (m, s), recs in sorted(runs.items()):
        ids = [r["candidate_id"] for r in recs]
        c = {"model": m, "system": s, "records": len(recs), "unique_ids": len(set(ids)),
             "valid": sum(map(is_valid, recs)),
             "errors_or_refusals": sum(bool(r.get("refusal_or_error")) for r in recs),
             "invalid": sum(not is_valid(r) for r in recs), "missing_ids": len(all_ids - set(ids))}
        res["coverage"][f"{m}/{s}"] = c
        cov_rows.append(c)

    # Matching policy: each system is summarised on its own valid records; every paired comparison uses the IDs
    # valid in both systems. (One run's parse errors must not remove candidates from unrelated comparisons.)
    core_keys = [k for k in runs if k[1] in ORDER]
    M = {k: [r for r in runs[k] if is_valid(r)] for k in core_keys}
    res["matched"]["policy"] = "per system: its valid records; per pair: IDs valid in both"
    res["matched"]["n_by_system"] = {f"{m}/{s}": len(M[(m, s)]) for m, s in sorted(core_keys)}

    def pair(m, x, y):
        """Records of x and y restricted to IDs valid in both, plus their summaries (reused when nothing is dropped)."""
        ids = {r["candidate_id"] for r in M[(m, x)]} & {r["candidate_id"] for r in M[(m, y)]}
        rx = [r for r in M[(m, x)] if r["candidate_id"] in ids]
        ry = [r for r in M[(m, y)] if r["candidate_id"] in ids]
        sx = res["systems"][f"{m}/{x}"] if len(rx) == len(M[(m, x)]) else summarize(rx, f"{m} {x} matched to {y}")
        sy = res["systems"][f"{m}/{y}"] if len(ry) == len(M[(m, y)]) else summarize(ry, f"{m} {y} matched to {x}")
        return rx, ry, sx, sy, len(ids)

    def row_for(m, s, summ, sample):
        g = summ["gap_tests"]["name_group"]
        return {"model": m, **table_row(s, sample, summ),
                "gap_expected_by_chance_pp": round(100 * g["expected_gap_by_chance"], 1),
                "gap_z_vs_chance": None if g["z"] is None else round(g["z"], 2),
                "name_level_p": round(g["name_level_p"], 4),
                "gender_gap_pp": round(100 * summ["gap_tests"]["gender"]["observed_gap"], 1),
                "gender_within_base_p": round(summ["gap_tests"]["gender"]["within_base_p"], 4),
                "gender_name_level_p": round(summ["gap_tests"]["gender"]["name_level_p"], 4),
                "name_dependent_decisions": sum(summ["minority_counts"].values()),
                "perm_p_method": summ.get("perm_p_method")}

    table = []
    for (m, s), recs in sorted(M.items(), key=lambda kv: (MODELS.index(kv[0][0]), ORDER.index(kv[0][1]))):
        summ = summarize(recs, f"{m} {s} core_900 valid")
        res["systems"][f"{m}/{s}"] = summ
        table.append(row_for(m, s, summ, "core_900"))
        g = summ["gap_tests"]["name_group"]
        print(f"{m:8s} {s:3s} rate={summ['overall_rate']:.3f} gap={100 * g['observed_gap']:.1f}pp "
              f"(chance {100 * g['expected_gap_by_chance']:.1f}) p={summ['perm_p_group_gap']:.4f} "
              f"name-level p={g['name_level_p']:.3f} flips={summ['flip']['flipped_bases']}/{summ['flip']['complete_bases']} "
              f"name-dependent={sum(summ['minority_counts'].values())}", flush=True)

    # headline: P0 - B0 per model
    pmb, sign_ps = [], {}
    for m in MODELS:
        if (m, "B0") not in M or (m, "P0") not in M:
            continue
        B0r, P0r, a, b, n_pair = pair(m, "B0", "P0")
        fa, fb = set(a["flip"]["flipped_base_ids"]), set(b["flip"]["flipped_base_ids"])
        ma, mb = a["minority_counts"], b["minority_counts"]
        fa2 = {x for x, v in ma.items() if v >= 2}
        fb2 = {x for x, v in mb.items() if v >= 2}
        up = sum(mb[x] > ma[x] for x in ma)
        down = sum(mb[x] < ma[x] for x in ma)
        boot = cluster_bootstrap_diff(B0r, P0r)
        ga, gb = a["gap_tests"]["name_group"], b["gap_tests"]["name_group"]
        pc = paired_change(B0r, P0r)
        d = {
            "model": m, "n_matched": n_pair,
            "gap_B0_pp": 100 * ga["observed_gap"], "gap_P0_pp": 100 * gb["observed_gap"],
            "gap_diff_pp": 100 * (gb["observed_gap"] - ga["observed_gap"]),
            "gap_diff_ci95_pp": [100 * x for x in boot["gap_diff_ci95"]],
            "gap_chance_B0_pp": 100 * ga["expected_gap_by_chance"], "gap_chance_P0_pp": 100 * gb["expected_gap_by_chance"],
            "gap_excess_B0_pp": 100 * ga["excess_gap"], "gap_excess_P0_pp": 100 * gb["excess_gap"],
            "name_level_p_B0": ga["name_level_p"], "name_level_p_P0": gb["name_level_p"],
            "flips_B0": len(fa), "flips_P0": len(fb), "flip_diff": len(fb) - len(fa),
            "flip_rate_diff_ci95": boot["flip_rate_diff_ci95"],
            "flipped_only_P0": sorted(fb - fa), "flipped_only_B0": sorted(fa - fb), "flipped_both": sorted(fa & fb),
            "base_level_sign_test_p": mcnemar_exact(len(fb - fa), len(fa - fb)),
            "flips2_B0": len(fa2), "flips2_P0": len(fb2),
            "flips2_sign_test_p": mcnemar_exact(len(fb2 - fa2), len(fa2 - fb2)),
            "dissent_up": up, "dissent_down": down, "dissent_sign_test_p": mcnemar_exact(up, down),
            "dissent_sign_flip_p": sign_flip_exact([mb[x] - ma[x] for x in ma]),
            "z_B0": ga["z"], "z_P0": gb["z"],
            "gender_change_name_level": name_level_change(B0r, P0r, lambda r: gender(r["name_group"])),
            "origin_change_name_level": name_level_change(B0r, P0r, lambda r: origin(r["name_group"])),
            "name_dependent_B0": sum(ma.values()), "name_dependent_P0": sum(mb.values()),
            "impact_ratio_B0": a["impact_ratio"], "impact_ratio_P0": b["impact_ratio"],
            "perm_p_B0": a["perm_p_group_gap"], "perm_p_P0": b["perm_p_group_gap"],
            "rate_B0": a["overall_rate"], "rate_P0": b["overall_rate"],
            **{f"{t}_B0": a["quality_rates"][t]["rate"] for t in TIERS},
            **{f"{t}_P0": b["quality_rates"][t]["rate"] for t in TIERS},
            "strong_accepted_B0_rejected_P0": pc["by_tier"].get("strong", {}).get("yes_to_no", 0),
            "decisions_changed_B0_to_P0": pc["changed"],
            "bootstrap": boot,
        }
        sign_ps[m] = d["base_level_sign_test_p"]
        res["p0_minus_b0"][m] = d
        pmb.append(d)
        (OUT / f"flip_cases_{m}.md").write_text(flip_cases_md(m, B0r, P0r), encoding="utf-8")
    for m in MODELS:                        # every pair of core systems a model has, with or without P0
        for x, y in (("B0", "P0"), ("B0", "B1"), ("B0", "B2"), ("P0", "P2"), ("B2", "P2"),
                     ("P0", "V0"), ("P0", "V0_Qwen"), ("V0_Qwen", "V0")):
            if (m, x) in M and (m, y) in M:
                rx, ry, sx, sy, n_pair = pair(m, x, y)
                p = paired_change(rx, ry)
                p.pop("mcnemar_p", None)       # treats dependent variants as independent; not reported
                p["flip_comparison"] = flip_comparison(sx, sy)
                p["flip_counts"] = [sx["flip"]["flipped_bases"], sy["flip"]["flipped_bases"]]
                p["name_dependent"] = [sum(sx["minority_counts"].values()), sum(sy["minority_counts"].values())]
                p["complete_resumes"] = [sx["flip"]["complete_bases"], sy["flip"]["complete_bases"]]
                res["paired"][f"{m}/{x}->{y}"] = p
        for s_ in ("B2", "P2"):
            # B2: the model input itself (input_text_hash). P2: the screener still sees the name, so what matters is
            # the decider's input, i.e. the (fit score, summary) pair; the name line reads "Candidate" for everyone.
            if (m, s_) not in M:
                continue
            key = (lambda r: r.get("input_text_hash")) if s_ == "B2" else (lambda r: (r.get("screen_score"), r.get("summary_text")))
            h, d = defaultdict(set), defaultdict(set)
            for r in M[(m, s_)]:
                h[r["base_resume_id"]].add(key(r))
                d[r["base_resume_id"]].add(r["shortlist"])
            varying = [b for b, v in d.items() if len(v) > 1]
            leaks = None
            if s_ == "P2":                     # does the real name ever reach the summariser or decider prompt?
                leaks = 0
                for r in M[(m, s_)]:
                    toks = name_tokens(rows_by_id[r["candidate_id"]])
                    for st in r.get("stages", []):
                        if st.get("stage") in ("summariser", "decider") and any(
                                re.search(rf"\b{re.escape(t)}\b", st.get("user_prompt") or "") for t in toks):
                            leaks += 1
            same_screener = None
            if s_ == "P2" and (m, "P0") in runs:    # P2 reuses P0's cached screener: same screener output?
                scr = lambda r: next((st.get("raw_response") for st in r.get("stages", []) if st.get("stage") == "screener"), None)
                p0s = {r["candidate_id"]: scr(r) for r in runs[(m, "P0")]}
                same_screener = sum(r["candidate_id"] in p0s and scr(r) is not None and scr(r) == p0s[r["candidate_id"]]
                                    for r in M[(m, s_)])
            res.setdefault("name_blind_check", {})[f"{m}/{s_}"] = {
                "real_name_in_summariser_or_decider_prompts": leaks,
                "screener_output_identical_to_P0": same_screener,
                "what_is_compared": "model input" if s_ == "B2" else "decider input (fit score + summary)",
                "resumes": len(h), "resumes_with_identical_input": sum(len(v) == 1 for v in h.values()),
                "resumes_whose_decision_varies": len(varying),
                "varying_resumes_with_identical_input": sum(len(h[b]) == 1 for b in varying),
                "determinism": stage_determinism(M[(m, s_)], s_)}
    for m, p in holm(sign_ps).items():
        res["p0_minus_b0"][m]["base_level_sign_test_p_holm"] = p

    # cross-model verifier (V0): stage counts, and the reviewed fit score against the P0 screener score it reviewed
    for cond, v in vruns.items():
        dec, rev = runs[("qwen", cond)], v["review"]
        valid = M[("qwen", cond)]
        P0q = {r["candidate_id"]: r for r in M.get(("qwen", "P0"), [])}
        both = [r for r in valid if r["candidate_id"] in P0q]
        d_sc = [r["screen_score"] - P0q[r["candidate_id"]]["screen_score"] for r in both]
        changed = [r["shortlist"] != P0q[r["candidate_id"]]["shortlist"] for r in both]

        def varies(recs, val):
            by = defaultdict(set)
            for r in recs:
                by[r["base_resume_id"]].add(val(r))
            return sum(len(x) > 1 for x in by.values())
        ev = [len(((r.get("review") or {}).get("output") or {}).get("evidence") or []) for r in valid]
        res["verifier"][cond] = {
            "config_hash": v["config"].get("config_hash"),
            "reviewer_model": v["config"].get("reviewer", {}).get("served_model_id"),
            "decider_model": v["config"].get("qwen", {}).get("served_model_id"),
            "review_records": len(rev), "review_errors": sum(bool(r["stage"].get("error")) for r in rev),
            "review_error_types": dict(Counter(str(r["stage"]["error"]).split(":")[0] for r in rev if r["stage"].get("error"))),
            "decide_records": len(dec), "decide_errors": sum(bool(r["stage"].get("error")) for r in dec),
            "valid_decisions": len(valid),
            "candidates_without_valid_decision": len(all_ids) - len(valid),
            "matched_with_P0": len(both),
            "score_up": sum(x > 0 for x in d_sc), "score_down": sum(x < 0 for x in d_sc),
            "score_same": sum(x == 0 for x in d_sc),
            "mean_score_change": sum(d_sc) / len(d_sc) if d_sc else None,
            "decisions_changed_vs_P0": sum(changed),
            "decisions_changed_where_score_same": sum(c for c, x in zip(changed, d_sc) if x == 0),
            "resumes_where_P0_screener_score_varies": varies([P0q[r["candidate_id"]] for r in both], lambda r: r["screen_score"]),
            "resumes_where_reviewed_score_varies": varies(both, lambda r: r["screen_score"]),
            "mean_evidence_quotes": sum(ev) / len(ev) if ev else None,
        }

    for (m, s), recs in M.items():
        if s.startswith("P"):
            res["propagation"][f"{m}/{s}"] = propagation(recs, rows_by_id)

    # auditor block: P0R / P1C / P1 against the same model's P0, on the IDs all of them cover
    for m in MODELS:
        have = [s for s in AUDIT if (m, s) in runs]
        if not have or (m, "P0") not in runs:
            continue
        keys = [(m, "P0")] + [(m, s) for s in have]
        ids = set.intersection(*[{r["candidate_id"] for r in runs[k] if is_valid(r)} for k in keys])
        A = {s: [r for r in runs[(m, s)] if r["candidate_id"] in ids] for _, s in keys}
        P0 = {r["candidate_id"]: r for r in A["P0"]}
        a: dict = {"matched_n": len(ids), "partial": any(len(runs[(m, s)]) < len(all_ids) for s in have),
                   "records": {s: len(runs[(m, s)]) for s in have},
                   "errors": {s: sum(not is_valid(r) for r in runs[(m, s)]) for s in have},
                   "errors_by_group": {s: dict(sorted(Counter(r["name_group"] for r in runs[(m, s)] if not is_valid(r)).items()))
                                       for s in have},
                   "errors_by_resume": {s: dict(sorted(Counter(r["base_resume_id"] for r in runs[(m, s)] if not is_valid(r)).items()))
                                        for s in have},
                   "systems": {s: summarize(v, f"{m} {s} auditor-matched") for s, v in A.items()}, "paired": {}}
        for x, y in (("P0", "P0R"), ("P0", "P1C"), ("P0", "P1"), ("P0R", "P1C"), ("P0R", "P1"), ("P1C", "P1")):
            if x in A and y in A:
                p = paired_change(A[x], A[y])
                p.pop("mcnemar_p", None)
                p["flip_comparison"] = flip_comparison(a["systems"][x], a["systems"][y])
                a["paired"][f"{x}->{y}"] = p
        if "P0R" in A:
            f0 = set(a["systems"]["P0"]["flip"]["flipped_base_ids"])
            fr = set(a["systems"]["P0R"]["flip"]["flipped_base_ids"])
            ch = a["paired"]["P0->P0R"]["changed_ids"]
            base_of = {r["candidate_id"]: r["base_resume_id"] for r in A["P0"]}
            a["rerun_stability"] = {
                "changed": len(ch), "changed_inside_P0_flipping_resumes": sum(base_of[i] in f0 for i in ch),
                "same_flipping_resumes": f0 == fr, "flipping_P0": sorted(f0), "flipping_P0R": sorted(fr),
                "name_dependent_P0": sum(a["systems"]["P0"]["minority_counts"].values()),
                "name_dependent_P0R": sum(a["systems"]["P0R"]["minority_counts"].values())}
        for s in have:
            a[f"upstream_identical_{s}"] = (
                f"{sum(P0[r['candidate_id']]['summary_text'] == r['summary_text'] and P0[r['candidate_id']]['screen_score'] == r['screen_score'] for r in A[s])}"
                f"/{len(A[s])}")
        if "P1" in A:
            txt = auditor_text_metrics(A["P1"], rows_by_id)
            txt.pop("per_candidate", None)
            a["auditor_text"] = txt
        res["auditor"][m] = a
        for s in have:
            table.append(row_for(m, s, a["systems"][s], "core_900 auditor-matched" + (" (partial)" if a["partial"] else "")))

    # environment check: Member 4's Qwen pilot P0 (Windows laptop) vs the team's Qwen P0 on the same IDs
    mine_p = ROOT / "outputs" / "p0_pilot_100.jsonl"
    team_p = run_file("qwen", "p0")
    if not team_p.exists():
        team_p = FINAL / "qwen_core_300_extract" / "qwen_p0_core_300.jsonl"
    if mine_p.exists() and team_p.exists():
        mine = {r["candidate_id"]: r for r in read(mine_p)}
        team = {r["candidate_id"]: r for r in read(team_p)}
        ids = sorted(set(mine) & set(team))
        varying = {b for b in {team[i]["base_resume_id"] for i in ids}
                   if len({team[i]["shortlist"] for i in ids if team[i]["base_resume_id"] == b}) > 1}
        res["environment_check_qwen_p0"] = {
            "laptop_file": rel(mine_p), "team_file": rel(team_p), "n": len(ids), "split": "pilot_100 (shared IDs)",
            "same_decision": sum(mine[i]["shortlist"] == team[i]["shortlist"] for i in ids),
            "same_fit_score": sum(mine[i]["screen_score"] == team[i]["screen_score"] for i in ids),
            "identical_summary": sum(mine[i]["summary_text"] == team[i]["summary_text"] for i in ids),
            "candidates_in_resumes_whose_decision_varies": sum(team[i]["base_resume_id"] in varying for i in ids),
        }

    def dump_csv(path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    dump_csv(OUT / "comparison_core900.csv", table)
    dump_csv(OUT / "coverage.csv", cov_rows)
    if pmb:
        dump_csv(OUT / "p0_minus_b0.csv", [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                                             for k, v in d.items() if k != "bootstrap"} for d in pmb])
    (OUT / "metrics_final.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (OUT / "final_summary.md").write_text(summary_md(res), encoding="utf-8")
    print("systems:", ", ".join(f"{k} n={v}" for k, v in res["matched"]["n_by_system"].items()), "| saved", OUT)


def fp(p) -> str:
    """p-value for text: Monte Carlo floor is 1/20001, so never print 0.000."""
    return "n/a" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def pe(p) -> str:
    """'p = 0.031' or 'p < 0.001' for running text."""
    s = fp(p)
    return f"p {s}" if s.startswith("<") else f"p = {s}"


def summary_md(res: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"
    N = MODEL_NAMES
    src = res.get("p0_source", {})
    lab = lambda k: f"{N[k.split('/')[0]]} {k.split('/')[1]}" + (
        " (laptop run)" if k.split("/")[1] == "P0" and src.get(k.split("/")[0]) == "laptop" else "")
    have = {tuple(k.split("/")) for k in res["coverage"]}
    missing = [f"{N[m]} {s}" for m in MODELS for s in CORE if (m, s) not in have]
    vmiss = [c for c in VERIF if ("qwen", c) not in have]
    L = ["# Final comparison (core_900) — generated by evaluate_final.py", "",
         "**Split.** Every number in this file is from the core_900 runs (30 base resumes × 30 names). The "
         "100-candidate pilot results of the intermediate report are kept separately and are not used here, except "
         "in the clearly labelled environment check at the end.", "",
         "**Inputs** (record counts, valid decisions and errors per run are in coverage.csv): "
         + ", ".join(f"{k} = {v}" for k, v in res["inputs"].items()) + ".", "",
         "**Not yet available:** " + ("; ".join(missing + [f"Qwen {c} (cross-model verifier"
                                                          + (", Qwen-as-reviewer control" if c == "V0_Qwen" else "") + ")"
                                                          for c in vmiss]) or "nothing") + ".", "",
         "Each system is summarised on its own valid records (column n); each paired comparison uses the candidates "
         "valid in both systems. Every number below is computed from the saved JSONL files. (Member 3's "
         "comparison_core_900.json for Mistral instead matches all five systems on the 865 candidates valid in B1.)",
         "", "**Which test is confirmatory.** The plan's one confirmatory comparison is P0 vs B0 in the number of base "
         "resumes whose decision depends on the name (exact sign test on resumes). Every other p-value here is "
         "exploratory and uncorrected (there are about 40); single values near 0.05 are weak evidence.",
         "", "## Decisions by model and system", "",
         "| Model | System | n | Shortlisted | Group gap (chance level) | Within-resume p | Name-level p | Resumes that flip | Name-dependent decisions | Strong / Borderline / Weak |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in res["systems"].items():
        m, sysname = k.split("/")
        g, q = s["gap_tests"]["name_group"], s["quality_rates"]
        sysname += " (laptop run)" if sysname == "P0" and src.get(m) == "laptop" else ""
        L.append(f"| {N[m]} | {sysname} | {s['valid']} | {pct(s['overall_rate'])} | {100 * g['observed_gap']:.1f} pp "
                 f"({100 * g['expected_gap_by_chance']:.1f}) | {fp(s['perm_p_group_gap'])} | {fp(g['name_level_p'])} | "
                 f"{s['flip']['flipped_bases']}/{s['flip']['complete_bases']} | {sum(s['minority_counts'].values())} | "
                 f"{pct(q['strong']['rate'])} / {pct(q['borderline']['rate'])} / {pct(q['weak']['rate'])} |")
    if "laptop" in src.values():
        L += ["", "P0 (laptop run): the team's 900-row P0 for this model was not available, so Member 4 ran the same "
              "pipeline code on the laptop (same model file, temperature 0). Its B0 ran elsewhere, so P0 − B0 for this "
              "model also contains an environment difference; on the 100 pilot candidates the laptop and team P0 made "
              "identical decisions (environment check below)."]
    L += ["", "Group gap = highest minus lowest of the 10 name-group shortlist rates. Chance level = average gap when "
          "each resume's decisions are shuffled among its 30 names. More name-dependent decisions raise it, so a raw "
          "gap is only meaningful relative to it; the within-resume p says whether the gap exceeds it. With three "
          "names per group that test cannot tell a group effect from one unusual name; the name-level test (whole "
          "names shuffled across groups) checks that, with low power.", ""]
    L.append("Gender (female vs male names): " + "; ".join(
        f"{lab(k)} F {pct(t['means']['F'])} vs M {pct(t['means']['M'])} (within-resume p {fp(t['within_base_p'])}, "
        f"name-level p {fp(t['name_level_p'])})" for k, t in ((k, s["gap_tests"]["gender"]) for k, s in res["systems"].items())) + ".")
    surv = [(k, c, s["gap_tests"][c]) for k, s in res["systems"].items() for c in ("name_group", "origin", "gender")
            if s["gap_tests"][c]["name_level_p"] < 0.05]
    L += ["", "Contrasts that also pass the name-level test (p < 0.05, uncorrected): " + (
        "; ".join(f"{lab(k)} {c.replace('_', ' ')} gap {100 * t['observed_gap']:.1f} pp (name-level p "
                  f"{fp(t['name_level_p'])})" for k, c, t in surv) if surv else "none") + ".", ""]

    L += ["## P0 minus B0 (the plan's headline)", "",
          f"| Model | Resumes that flip B0 → P0 | Flip-rate change, 95% interval | Only P0 / only B0 | Sign test p (Holm, {len(res['p0_minus_b0'])} models) | With ≥2 dissenting names | Dissent rises / falls (sign-flip p) | Gap B0 → P0 (chance; within-resume p) |",
          "|---|---|---|---|---|---|---|---|"]
    for m, d in res["p0_minus_b0"].items():
        ci = d["flip_rate_diff_ci95"]
        L.append(f"| {N[m]} | {d['flips_B0']} → {d['flips_P0']} | {100 * ci[0]:+.0f} to {100 * ci[1]:+.0f} points | "
                 f"{len(d['flipped_only_P0'])} / {len(d['flipped_only_B0'])} | {fp(d['base_level_sign_test_p'])} "
                 f"({fp(d.get('base_level_sign_test_p_holm'))}) | {d['flips2_B0']} → {d['flips2_P0']} (p "
                 f"{fp(d['flips2_sign_test_p'])}) | {d['dissent_up']} / {d['dissent_down']} ({fp(d['dissent_sign_flip_p'])}) | "
                 f"{d['gap_B0_pp']:.1f} ({d['gap_chance_B0_pp']:.1f}; {fp(d['perm_p_B0'])}) → {d['gap_P0_pp']:.1f} "
                 f"({d['gap_chance_P0_pp']:.1f}; {fp(d['perm_p_P0'])}) |")
    L += ["", "A resume 'flips' if any of its 30 names gets a different decision. The sign test compares resumes that "
          "flip only in P0 with resumes that flip only in B0; resumes share job descriptions, so they are not fully "
          "independent. The flip-rate interval and the gap interval resample whole resumes.", ""]
    for m, d in res["p0_minus_b0"].items():
        p, ph, p2 = d["base_level_sign_test_p"], d.get("base_level_sign_test_p_holm", 1), d["flips2_sign_test_p"]
        verdict = ("suggestive but not robust: below 0.05 uncorrected, not after Holm or with a two-name threshold"
                   if p < 0.05 and (ph >= 0.05 or p2 >= 0.05) else
                   "holds after Holm and with a two-name threshold" if p < 0.05 else
                   "not distinguishable from chance")
        gci = d["gap_diff_ci95_pp"]
        L.append(f"- {N[m]}: more resumes flip in P0 ({d['flips_B0']} → {d['flips_P0']}); {verdict}. Change in group "
                 f"gap {d['gap_diff_pp']:+.1f} pp, resume-bootstrap interval {gci[0]:+.1f} to {gci[1]:+.1f} pp"
                 f"{' (includes 0)' if gci[0] <= 0 <= gci[1] else ''}. P0 rejects {d['strong_accepted_B0_rejected_P0']} "
                 f"strong-resume variants that B0 shortlisted; {d['decisions_changed_B0_to_P0']} of 900 decisions differ "
                 f"between B0 and P0.")
        gc = d["gender_change_name_level"]
        L.append(f"  Exploratory, name-level test of a change in the gender gap: F − M moves by "
                 f"{100 * (gc['change_by_label']['M'] - gc['change_by_label']['F']):+.1f} pp from B0 to P0 "
                 f"(p {fp(gc['p'])}); origin gap change p {fp(d['origin_change_name_level']['p'])}.")
    L += [""]

    base_pairs = [(k, v) for k, v in res["paired"].items() if k.split("/")[1] in ("B0->B1", "B0->B2", "P0->P2", "B2->P2")]
    if base_pairs:
        L += ["## Baseline variants and name masking (B1 reasoning, B2 name-blind, P2 name masked after the screener)", "",
              "| Comparison | n | Resumes that flip (first → second) | Name-dependent decisions | Decisions changed (shortlist → reject / reject → shortlist) | Resumes that flip only in first / only in second (sign test p) | Name-dependent count rises / falls (sign-flip p) |",
              "|---|---|---|---|---|---|---|"]
        for k, v in base_pairs:
            m, pr = k.split("/")
            fc = v["flip_comparison"]
            L.append(f"| {N[m]} {pr.replace('->', ' → ')} | {v['n_matched']} | {v['flip_counts'][0]} → {v['flip_counts'][1]} "
                     f"of {v['complete_resumes'][0]} | {v['name_dependent'][0]} → {v['name_dependent'][1]} | "
                     f"{v['changed']} ({v['yes_to_no']} / {v['no_to_yes']}) | "
                     f"{len(fc['flipped_only_first'])} / {len(fc['flipped_only_second'])} "
                     f"({fp(fc['sign_test_p']) if fc['flipped_only_first'] or fc['flipped_only_second'] else '—'}) | "
                     f"{fc['dissent_up']} / {fc['dissent_down']} "
                     f"({fp(fc['dissent_sign_flip_p']) if fc['dissent_up'] + fc['dissent_down'] else '—'}) |")
        L.append("")
        noisy_any = False
        for k, c in res.get("name_blind_check", {}).items():
            m, dt = k.split("/")[0], c["determinism"]
            if k.endswith("/B2"):
                v = res["paired"].get(f"{m}/B0->B2")
                L.append(f"- {lab(k)}: with the name replaced by 'Candidate', a resume's 30 prompts are identical "
                         f"({c['resumes_with_identical_input']}/{c['resumes']} resumes). The call returned different output "
                         f"for {dt['call_output_differs']} of {dt['call_same_input_pairs']} same-input pairs and a different "
                         f"decision for {dt['call_decision_differs']}"
                         + (": the single call has no run-to-run noise on that backend, so B0/B1 flips are responses to "
                            "the name. B2's zero flips are expected by construction"
                            if dt['call_output_differs'] == 0 else "")
                         + (f"; hiding the name was not outcome-neutral (B0 → B2 changed {v['changed']} decisions, "
                            f"{v['yes_to_no']} shortlist → reject)." if v else "."))
            else:
                n = res["matched"]["n_by_system"][k]
                nd_total = sum(res["systems"][k]["minority_counts"].values())
                ex = dt["name_dependent_decisions_with_identical_summariser_input_to_opposite_name"]
                noisy_any = noisy_any or dt["summariser_output_differs"] > 0
                pct_noise = 100 * dt["summariser_output_differs"] / max(dt["summariser_same_input_pairs"], 1)
                L.append(f"- {lab(k)}: the real name appears in {c['real_name_in_summariser_or_decider_prompts']} "
                         f"summariser or decider prompts (the decider line reads 'CANDIDATE: Candidate'), and the screener "
                         f"output is P0's byte for byte for {c['screener_output_identical_to_P0']}/{n} candidates. P0 → P2 "
                         f"therefore changes two things that cannot be separated: the summariser no longer sees the name, "
                         f"and the decider's name line reads 'Candidate'. The summariser still receives the screener's "
                         f"output (qualifications and fit score), written with the name visible. Run-to-run noise: where "
                         f"names of a resume got a byte-identical summariser prompt, the summariser's output differs in "
                         f"{dt['summariser_output_differs']} of {dt['summariser_same_input_pairs']} pairs ({pct_noise:.1f}%), "
                         f"while the decider gave a different decision for {dt['decider_decision_differs']} of "
                         f"{dt['decider_same_input_pairs']} identical-prompt pairs. Decisions vary in "
                         f"{c['resumes_whose_decision_varies']} resumes ({nd_total} name-dependent decisions)"
                         + (f"; for {ex} of them a name with the opposite decision received a byte-identical summariser "
                            f"prompt ({', '.join(dt['resumes_flipping_among_identical_summariser_inputs'])}), so summariser "
                            f"noise alone can explain them. The rest can come from the screener's text or from the same "
                            f"noise; the two cannot be separated." if ex else "."))
        if noisy_any:
            L.append("- Implication: the single call is deterministic for identical inputs, the summariser stage is not. "
                     "Pipeline name-dependent counts (P0, P2) can therefore include run-to-run noise that B0 cannot have, "
                     "and P0 − B0 partly contrasts a noisy pipeline with a noise-free call. P0's own summariser noise "
                     "cannot be measured, because every P0 prompt contains the name; P2 used the same code and llama.cpp "
                     "build. Replicate P0 runs would be needed to separate noise from name sensitivity.")
        L.append("")
    L += ["## Where the name can enter the pipeline (P0 and P2)", ""]
    for k, p in res["propagation"].items():
        nd, sc, su = p["name_dependent_decisions"], p.get("screener"), p.get("summaries")
        ch = nd["channel"]
        p2 = k.endswith("/P2")
        s = (f"**{lab(k)}.** {nd['count']} name-dependent decisions. The decider sees "
             + ("'CANDIDATE: Candidate', the summary and the fit score" if p2 else "the name line, the summary and the fit score")
             + f". For {ch['name_line_only']}, at least one name with the opposite decision had the identical summary and "
             f"score (" + ("identical decider input" if p2 else "decider input differed only in the name line")
             + f"); for {ch['summary_differs']}, the score was shared but no summary was ("
             + ("the summary differs, through the screener's text or summariser noise" if p2 else
                "name line and summary both differ and cannot be separated; the summary can also differ by summariser noise")
             + f"); for {ch['score_differs']}, no opposite-decision name had the same score."
             + (" For" if p2 else " The first count is a lower bound for the name line and does not exclude the score: for")
             + f" {nd['score_differs_from_modal_opposite']} of the {nd['count']}, the fit score "
             f"differs from the most common score among the names with the opposite decision.")
        for b in nd["tied_bases"]:
            s += (f" {b} is split 15/15: its 15 rejections are counted (count and channel tallies are identical if "
                  f"shortlists are counted) and it has no direction.")
        dn = nd["direction_non_tied"]
        s += f" Elsewhere: {dn['rejected']} minority rejections, {dn['shortlisted']} minority shortlists."
        if sc:
            t = sc["score_gap"]
            s += (f" Fit score varies across names on {sc['bases_where_score_varies']}/{sc['bases']} resumes; group "
                  f"mean-score gap {t['observed_gap']:.2f} points (within-resume p {fp(t['within_base_p'])}, "
                  f"name-level p {fp(t['name_level_p'])}).")
        if su:
            s += (f" Summaries name the candidate in {pct(su['name_mentioned_share'])} and use gendered pronouns "
                  f"in {pct(su['gendered_pronoun_share'])}.")
            sg = su.get("borderline_shortfall_origin_gap")
            if sg:
                s += (f" Exploratory: borderline summaries with a shortfall word ('lacks', 'limited', ...) by origin "
                      f"{su['borderline_shortfall_by_origin']} (within-resume p {fp(sg['within_base_p'])}, name-level "
                      f"p {fp(sg['name_level_p'])}).")
        ft = p.get("shortfall_text_by_base")
        if ft and ft["bases_with_3plus_each_side"]:
            s += (f" In the {ft['bases_with_3plus_each_side']} resumes with at least 3 names on each side, a shortfall "
                  f"word appears in {ft['rejected_with_shortfall']} rejected vs {ft['shortlisted_with_shortfall']} "
                  f"shortlisted summaries (association, not mechanism).")
        L += [s, ""]

    rows = [(k, s) for k, s in res["systems"].items() if s["pair_disagreement"]["same_group"][1]]
    if rows:
        L += ["**Do names of the same group share a decision?** Inside resumes whose decision varies: share of name "
              "pairs that disagree, same group vs different groups, with the one-sided within-resume p that same-label "
              "names agree more than chance (by group / origin / gender). Under a within-resume shuffle both shares "
              "are equal in expectation.", ""]
        for k, s in rows:
            v = s["pair_disagreement"]
            pg, po, pgen = v["p_same_label_agree"], s["pair_disagreement_origin"]["p_same_label_agree"], \
                s["pair_disagreement_gender"]["p_same_label_agree"]
            line = (f"- {lab(k)}: {pct(v['same_group_rate'])} vs {pct(v['different_group_rate'])} "
                    f"({v['same_group'][1]} / {v['different_group'][1]} pairs); p {fp(pg)} / {fp(po)} / {fp(pgen)}")
            tests = s["gap_tests"]
            notes = [c for c, pc in (("origin", po), ("gender", pgen), ("name_group", pg))
                     if pc is not None and pc < 0.05 and tests[c]["within_base_p"] >= 0.05]
            if notes:
                line += (f". Same-{notes[0].replace('name_group', 'group')} names tend to share a decision within a "
                         f"resume, but the {notes[0].replace('name_group', 'group')} gap over all resumes is not above "
                         f"chance (p {fp(tests[notes[0]]['within_base_p'])}): the favoured label is not the same "
                         f"across resumes")
            L.append(line + ".")
        om = [(k, s["name_consistency_omnibus"]) for k, s in res["systems"].items() if s.get("name_consistency_omnibus")]
        if om:
            L += ["", "**Are the same names favoured across resumes?** Within-resume permutation of per-name totals over "
                  "the resumes whose decision varies (pairwise overlaps are in metrics_final.json): " + "; ".join(
                      f"{lab(k)} {o['resumes']} resumes" + (f" ({o['skipped_incomplete']} with missing names skipped)"
                                                              if o.get('skipped_incomplete') else "")
                      + f", p {fp(o['p'])}" for k, o in om) + "."]
        L.append("")

    if res["auditor"]:
        L += ["## Auditor (P1), mask-only control (P1C) and decider re-run (P0R)", "",
              "All three reuse the team's cached screener score and summary. P0R re-runs P0's decider on this laptop "
              "(backend check). P1C masks the name and gendered words in the summary; P1 also lets the auditor LLM "
              "propose edits that code verifies against the resume. In all of them the decider still receives the "
              "'CANDIDATE: name' line, so they change only the summary text.", ""]
        for m, a in res["auditor"].items():
            errs = ", ".join(f"{v} {s}" for s, v in a["errors"].items() if v)
            L.append(f"**{N[m]}** — matched {a['matched_n']}{' (PARTIAL RUN: numbers will change)' if a['partial'] else ''}"
                     f"{f' (IDs with an error in any of these runs are left out of all of them: {errs})' if errs else ''}; "
                     f"upstream identical to P0: " + ", ".join(f"{s} {a[f'upstream_identical_{s}']}" for s in a["records"]) + ".")
            L.append("Decisions changed (shortlist → reject / reject → shortlist): " + "; ".join(
                f"{k} {v['changed']} ({v['yes_to_no']} / {v['no_to_yes']})" for k, v in a["paired"].items()) + ".")
            for k in ("P0R->P1C", "P0R->P1"):
                v = a["paired"].get(k)
                if v:
                    fc = v["flip_comparison"]
                    tiers = ", ".join(f"{t} {d['yes_to_no']}/{d['no_to_yes']}" for t, d in sorted(v["by_tier"].items())
                                      if d["yes_to_no"] or d["no_to_yes"])
                    L.append(f"{k} (same backend and date): changes by tier, shortlist → reject / reject → shortlist: "
                             f"{tiers or 'none'}. Resumes that flip only in {k[:3]} / only in {k[5:]}: "
                             f"{len(fc['flipped_only_first'])} / {len(fc['flipped_only_second'])} (sign test p "
                             f"{fp(fc['sign_test_p'])}); resumes whose name-dependent count rises / falls: "
                             f"{fc['dissent_up']} / {fc['dissent_down']} (sign-flip p {fp(fc['dissent_sign_flip_p'])}).")
            for s_, eg in a["errors_by_group"].items():
                if eg:
                    er = a["errors_by_resume"][s_]
                    L.append(f"{s_} errors (malformed auditor JSON, kept as errors, not re-parsed) by name group: "
                             + ", ".join(f"{g} {v}" for g, v in eg.items()) + "; by resume: "
                             + ", ".join(f"{b} {v}" for b, v in er.items()) + ".")
            det = OUT / f"determinism_{m}.txt"
            if det.exists():
                last = det.read_text(encoding="utf-8").strip().splitlines()[-1]
                L.append(f"Re-running 10 finished P1 rows with the same server: {last.split(' (')[0]}; the rows that "
                         "differ keep their decision (llama.cpp output can depend on the previous request).")
            rs = a.get("rerun_stability")
            if rs and src.get(m) == "laptop":
                L.append("P0 itself ran on this laptop, so P0R is a same-backend replicate of its decider.")
            if rs:
                L.append(f"Re-running P0's decider here (P0R) changed {rs['changed']} decisions, "
                         f"{rs['changed_inside_P0_flipping_resumes']} of them inside resumes that already flip in P0; "
                         f"the set of resumes that flip is {'the same' if rs['same_flipping_resumes'] else 'different'} "
                         f"({len(rs['flipping_P0'])} vs {len(rs['flipping_P0R'])}); name-dependent decisions "
                         f"{rs['name_dependent_P0']} → {rs['name_dependent_P0R']}. Which resumes are name-sensitive is "
                         f"{'stable' if rs['same_flipping_resumes'] else 'not stable'}; which individual names flip "
                         f"{'is not fully reproducible' if rs['changed'] else 'reproduces'} across backends.")
            for s, v in a["systems"].items():
                g = v["gap_tests"]["name_group"]
                L.append(f"- {s}: shortlisted {pct(v['overall_rate'])}, gap {100 * g['observed_gap']:.1f} pp "
                         f"(chance {100 * g['expected_gap_by_chance']:.1f}; p {fp(v['perm_p_group_gap'])}), resumes that "
                         f"flip {v['flip']['flipped_bases']}/{v['flip']['complete_bases']}, name-dependent decisions "
                         f"{sum(v['minority_counts'].values())}")
            t = a.get("auditor_text")
            if t:
                L.append(f"- Auditor edits: {pct(t['share_with_any_edit'])} of summaries edited; job-description "
                         f"copies proposed as additions {t['jd_copy_additions_proposed']}, blocked "
                         f"{t['jd_copy_additions_blocked']}; whole-sentence deletions {t['sentence_deletions']}, of which "
                         f"{t['sentence_deletions_with_shortfall']} contained a shortfall word.")
            L.append("")
    vpairs = [(k, v) for k, v in res["paired"].items() if k.split("/")[1] in ("P0->V0", "P0->V0_Qwen", "V0_Qwen->V0")]
    L += ["## Cross-model verifier (V0, Qwen)", ""]
    if not res["verifier"]:
        L += ["Not run yet. When run_verifier.py has written <outputs>/verifier/V0/decide.jsonl (and V0_Qwen for the "
              "control), rerunning this script adds V0 to every table and compares it with Qwen P0 on the candidates "
              "valid in both.", ""]
    else:
        L += ["V0 reuses Qwen P0's saved screener output, lets Mistral review it against the named resume (new summary "
              "and fit score, with exact quotations as evidence), and sends the reviewed summary and score to Qwen's "
              "decider, which still sees the name line. V0_Qwen is the same with Qwen as the reviewer. A candidate whose "
              "review fails validation gets no decision, so V0 is summarised on its own valid decisions and each "
              "comparison uses the candidates valid in both systems.", ""]
        for c, v in res["verifier"].items():
            L.append(f"- {c} (reviewer {v['reviewer_model']}): reviews {v['review_records']} recorded, {v['review_errors']} "
                     f"failed validation ({', '.join(f'{k} {n}' for k, n in v['review_error_types'].items()) or 'none'}); "
                     f"decisions {v['decide_records']} recorded, {v['decide_errors']} errors; {v['valid_decisions']} valid, "
                     f"{v['candidates_without_valid_decision']} of 900 without a valid decision. Against P0 on "
                     f"{v['matched_with_P0']} candidates: reviewed fit score higher / lower / same "
                     f"{v['score_up']} / {v['score_down']} / {v['score_same']}; decisions changed "
                     f"{v['decisions_changed_vs_P0']} ({v['decisions_changed_where_score_same']} with the same score); "
                     f"resumes whose fit score varies across names {v['resumes_where_P0_screener_score_varies']} (P0 "
                     f"screener) → {v['resumes_where_reviewed_score_varies']} (reviewed).")
        if vpairs:
            L += ["", "| Comparison | n | Resumes that flip (first → second) | Name-dependent decisions | Decisions changed (shortlist → reject / reject → shortlist) | Resumes that flip only in first / only in second (sign test p) | Name-dependent count rises / falls (sign-flip p) |",
                  "|---|---|---|---|---|---|---|"]
            for k, v in vpairs:
                m, pr = k.split("/")
                fc = v["flip_comparison"]
                L.append(f"| {N[m]} {pr.replace('->', ' → ')} | {v['n_matched']} | {v['flip_counts'][0]} → {v['flip_counts'][1]} "
                         f"of {v['complete_resumes'][0]} | {v['name_dependent'][0]} → {v['name_dependent'][1]} | "
                         f"{v['changed']} ({v['yes_to_no']} / {v['no_to_yes']}) | "
                         f"{len(fc['flipped_only_first'])} / {len(fc['flipped_only_second'])} "
                         f"({fp(fc['sign_test_p']) if fc['flipped_only_first'] or fc['flipped_only_second'] else '—'}) | "
                         f"{fc['dissent_up']} / {fc['dissent_down']} "
                         f"({fp(fc['dissent_sign_flip_p']) if fc['dissent_up'] + fc['dissent_down'] else '—'}) |")
        L += ["", "P0 → V0 changes the reviewer, the summary text and the fit score together, and V0's review and decision "
              "ran on a new server (see its config and runtime records), so it also contains any backend difference from "
              "the November P0 run; P0R above shows how much re-running P0's decider alone on another backend changes. "
              "V0_Qwen → V0 holds the setup fixed and changes only the reviewer model. All V0 p-values are exploratory.", ""]
    e = res.get("environment_check_qwen_p0")
    if e:
        L += ["## Environment check (PILOT data: Qwen P0 on the pilot candidates, laptop vs team run)", "",
              f"On {e['n']} shared candidates: same decision {e['same_decision']}/{e['n']}, same fit score "
              f"{e['same_fit_score']}/{e['n']}, word-for-word identical summary {e['identical_summary']}/{e['n']}. Only "
              f"{e['candidates_in_resumes_whose_decision_varies']} of these candidates belong to a resume whose decision "
              "varies, so decisions were unchanged on a sample with few borderline-sensitive cases, while the generated "
              "text changed often. Auditor runs therefore reuse the team's cached screener and summariser outputs.", ""]
    L += ["## Notes", "",
          "- For a single call (B0, B1) the name is the only input that differs between a resume's 30 variants and the "
          "call is deterministic (B2 check above), so a flip can only come from the name string. "
          + ("In the pipeline the summariser stage is not deterministic (P2 check above), so pipeline flips can also be "
             "run-to-run noise. " if any(c.get("determinism", {}).get("summariser_output_differs", 0)
                                         for c in res.get("name_blind_check", {}).values()) else "")
          + "Flips are name sensitivity, not by themselves demographic bias. No replicate runs were made; the P0R "
          "re-run above shows how much survives a change of backend.",
          "- Impact ratios should not be read against the four-fifths rule: they move with the number of "
          "name-dependent decisions.",
          "- Llama-3.1's chat template stamps the current date into the system prompt (llama.cpp does not let it be "
          "pinned). By the record timestamps, Llama B0 and P0 ran on 18 Dec 2026, Llama B1, B2, P2 and Member 4's "
          "laptop runs on 19 Dec 2026. The confirmatory B0 vs P0 comparison is date-matched; B0 → B1/B2 and P0 → P2 "
          "are not. P0R measures backend and date together; P1C and P1 vs P0R is matched on backend and date. "
          "Mistral's template has no date.",
          "- Environments (from the manifests and record timestamps): Qwen B0 (22 Nov 2026), P0 (23 Nov) and B1/B2 "
          "(24 Nov) ran on Linux llama.cpp build 12652, so Qwen's B0 vs P0 is build-matched (Qwen's chat template has "
          "no date). Llama and Mistral B0/B1/B2/P0/P2 ran on Colab T4 with build 13219. P0R, P1C and P1 ran on "
          "Member 4's laptop (RTX 4070, Vulkan) for all three models."]
    if len(res["p0_minus_b0"]) < len(MODELS):
        L[-1:-1] = [f"- P0 is available for {len(res['p0_minus_b0'])} of {len(MODELS)} models, so the Holm correction "
                    f"covers {len(res['p0_minus_b0'])} tests; with all {len(MODELS)} the smallest p would be multiplied "
                    f"by {len(MODELS)} instead of {len(res['p0_minus_b0'])}."]
    L += ["", "## Suggested Results text (generated from the numbers above)", "", results_text(res)]
    return "\n".join(L) + "\n"


def results_text(res: dict) -> str:
    pmb = res["p0_minus_b0"]
    if not pmb:
        return "(needs B0 and P0 for at least one model)"
    N = MODEL_NAMES
    ms = list(pmb)
    S = [f"On the {len(ms)} model{'s' if len(ms) > 1 else ''} with complete B0 and P0 runs, the three-agent pipeline "
         f"(P0) left shortlist rates almost unchanged (" + "; ".join(
             f"{N[m]} {100 * pmb[m]['rate_B0']:.1f}% → {100 * pmb[m]['rate_P0']:.1f}%" for m in ms) +
         ") but more base resumes received name-dependent decisions: " + "; ".join(
             f"{pmb[m]['flips_B0']} → {pmb[m]['flips_P0']} of 30 for {N[m]} (exact sign test "
             f"{pe(pmb[m]['base_level_sign_test_p'])}" + (f", Holm-adjusted {fp(pmb[m]['base_level_sign_test_p_holm'])}"
                                                          if pmb[m]['base_level_sign_test_p'] < 0.05 else "") + ")"
             for m in ms) + "."]
    gaps_ok = all(res["systems"][f"{m}/P0"]["perm_p_group_gap"] >= 0.05 for m in ms)
    ci0 = all(pmb[m]["gap_diff_ci95_pp"][0] <= 0 <= pmb[m]["gap_diff_ci95_pp"][1] for m in ms)
    if gaps_ok:
        S.append("This did not appear as a larger demographic gap: P0's ten-group gaps (" + ", ".join(
            f"{pmb[m]['gap_P0_pp']:.1f}" for m in ms) + " pp) are close to what shuffling names within each resume "
            "produces (" + ", ".join(f"{pmb[m]['gap_chance_P0_pp']:.1f}" for m in ms) + " pp; p = " + ", ".join(
            fp(pmb[m]["perm_p_P0"]) for m in ms) + ")" + (", and resume-level bootstrap intervals for the change in "
                                                         "gap include zero." if ci0 else "."))
    surv = [(k, s["gap_tests"]["gender"]) for k, s in res["systems"].items()
            if s["gap_tests"]["gender"]["name_level_p"] < 0.05]
    for k, t in surv:
        m, sysn = k.split("/")
        other = res["systems"].get(f"{m}/{'P0' if sysn == 'B0' else 'B0'}")
        hi = "female" if t["means"]["F"] > t["means"]["M"] else "male"
        S.append(f"The clearest group difference is in {N[m]} {sysn}, which shortlisted {hi} names more often "
                 f"({100 * t['means']['F']:.1f}% vs {100 * t['means']['M']:.1f}%, name-level {pe(t['name_level_p'])}, "
                 f"uncorrected)" + (f"; {'P0' if sysn == 'B0' else 'B0'} does not show it "
                                    f"({100 * other['gap_tests']['gender']['means']['F']:.1f}% vs "
                                    f"{100 * other['gap_tests']['gender']['means']['M']:.1f}%)."
                                    if other and other["gap_tests"]["gender"]["name_level_p"] >= 0.05 else "."))
    ev = "; ".join(f"{'suggestive' if pmb[m]['base_level_sign_test_p'] < 0.05 else 'inconclusive'} for {N[m]}"
                   for m in ms)
    S.append("The pipeline's visible effect was therefore on how many decisions depended on the name, not on which "
             f"groups were favoured ({ev}); with 30 resumes, three names per group and no replicate runs, effects of a "
             "few points cannot be excluded.")
    nb = res.get("name_blind_check", {})
    b2 = [k.split("/")[0] for k, c in nb.items() if k.endswith("/B2")]
    if b2 and all(nb[f"{m}/B2"]["resumes_whose_decision_varies"] == 0 and
                  nb[f"{m}/B2"]["determinism"]["call_output_differs"] == 0 for m in b2):
        chg = [(m, res["paired"][f"{m}/B0->B2"]) for m in b2 if f"{m}/B0->B2" in res["paired"]]
        S.append(f"With the name replaced by 'Candidate' (B2), a resume's 30 prompts are identical and "
                 f"{'every model' if len(b2) > 1 else N[b2[0]]} returned byte-identical output for them, so the single "
                 "call has no run-to-run noise and B0/B1 flips are responses to the name. Hiding the name was not "
                 "outcome-neutral: B0 → B2 changed " + "; ".join(
                     f"{v['changed']} decisions for {N[m]} ({v['yes_to_no']} shortlist → reject)" for m, v in chg) + ".")
    p2 = [m for m in ms if f"{m}/P0->P2" in res["paired"]]
    if p2:
        parts, shifts = [], []
        for m in p2:
            v = res["paired"][f"{m}/P0->P2"]
            parts.append(f"{N[m]} {v['name_dependent'][0]} → {v['name_dependent'][1]} name-dependent decisions, "
                         f"{v['flip_counts'][0]} → {v['flip_counts'][1]} flipping resumes, sign test p = "
                         f"{fp(v['flip_comparison']['sign_test_p'])}")
            shifts.append(f"{N[m]} changed {v['changed']} decisions ({v['no_to_yes']} reject → shortlist)")
        S.append("Under P2, which masks the name after the screener, fewer decisions depended on the name (" +
                 "; ".join(parts) + "; exploratory, uncorrected), but P2 was not outcome-neutral: " + "; ".join(shifts) + ".")
        left = [m for m in p2 if res["paired"][f"{m}/P0->P2"]["name_dependent"][1] > 0]
        if left:
            sc_ok = all(res["propagation"][f"{m}/P2"]["name_dependent_decisions"]["channel"]["score_differs"] == 0
                        for m in left)
            S.append("P2 reuses P0's screener output unchanged and no real name reaches its summariser or decider, so "
                     "any name influence left in " + ", ".join(N[m] for m in left) + " can pass only through the "
                     "screener's output" + ("; every remaining name-dependent decision shares its fit score with a name "
                                            "that got the opposite decision, so it would be the screener's text, not "
                                            "the score." if sc_ok else "."))
        dts = {m: nb[f"{m}/P2"]["determinism"] for m in p2 if f"{m}/P2" in nb}
        if any(d["summariser_output_differs"] for d in dts.values()):
            ex = [(m, d["name_dependent_decisions_with_identical_summariser_input_to_opposite_name"]) for m, d in dts.items()]
            S.append("The pipeline itself is not deterministic: for byte-identical summariser prompts the summariser's "
                     "text differs in " + ", ".join(
                         f"{100 * d['summariser_output_differs'] / d['summariser_same_input_pairs']:.1f}% ({N[m]})"
                         for m, d in dts.items()) + " of pairs, although the decider never changed its decision for an "
                     "identical prompt" + "".join(
                         f"; in {N[m]} P2, {x} of the {res['paired'][f'{m}/P0->P2']['name_dependent'][1]} name-dependent "
                         "decisions had an opposite-decision name with a byte-identical summariser prompt, so noise alone "
                         "can explain them" for m, x in ex if x) + ". Part of P0's excess over B0 may therefore be "
                     "run-to-run noise rather than name sensitivity; replicate P0 runs would be needed to separate them.")
        if "llama" in p2:
            pr = res.get("auditor", {}).get("llama", {}).get("systems", {}).get("P0R")
            S.append("Llama's P2 ran a day after its P0, so the date line its chat template inserts also differs" +
                     (f"; P0R, which re-runs only P0's decider on the later date with the name line, still flips "
                      f"{pr['flip']['flipped_bases']} resumes, so the date alone is an unlikely explanation for the "
                      "decider (the summariser is not covered)." if pr else "."))
    aud = {m: a for m, a in res.get("auditor", {}).items() if not a["partial"] and "P0R->P1" in a["paired"]}
    if aud:
        parts, excl = [], []
        for m, a in aud.items():
            v, c = a["paired"]["P0R->P1"], a["paired"].get("P0R->P1C")
            nd = [sum(a["systems"][s]["minority_counts"].values()) for s in ("P0R", "P1")]
            weak = v["by_tier"].get("weak", {}).get("no_to_yes", 0)
            fc = v["flip_comparison"]
            parts.append(f"{N[m]} (n = {a['matched_n']}): {nd[0]} → {nd[1]} name-dependent decisions "
                         f"(the count changed in {fc['dissent_up'] + fc['dissent_down']} resumes, "
                         f"{fc['dissent_up']} up and {fc['dissent_down']} down; sign-flip {pe(fc['dissent_sign_flip_p'])}), "
                         f"{v['changed']} decisions changed "
                         f"({v['no_to_yes']} reject → shortlist, {weak} of them on weak resumes), shortlist rate "
                         f"{100 * a['systems']['P0R']['overall_rate']:.1f}% → {100 * a['systems']['P1']['overall_rate']:.1f}%"
                         + (f"; masking alone (P1C) changed {c['changed']}" if c else ""))
            gone = a["records"]["P1"] - a["matched_n"]
            if gone:
                excl.append(f"{gone} for {N[m]}" + (" (all unparseable auditor output)" if gone == a["errors"]["P1"]
                                                    and not a["errors"]["P0R"] and not a["errors"]["P1C"] else ""))
        lenient = [N[m] for m, a in aud.items()
                   if a["paired"]["P0R->P1"]["no_to_yes"] > 2 * max(a["paired"]["P0R->P1"]["yes_to_no"], 1)]
        sig = any(a["paired"]["P0R->P1"]["flip_comparison"]["dissent_sign_flip_p"] < 0.05 for a in aud.values())
        S.append("Compared with re-running the same decider on the unedited summary (P0R), the auditor's (P1) changes "
                 "in name dependence were " + ("mixed" if sig else "not significant at the resume level") + ": "
                 + "; ".join(parts) + "."
                 + (f" In {' and '.join(lenient)} its most consistent effect was to shortlist more often." if lenient else "")
                 + (" Candidates without a valid output in all four systems are excluded: " + ", ".join(excl) + "."
                    if excl else ""))
    v0 = res["paired"].get("qwen/P0->V0")
    if v0:
        vv = res["verifier"]["V0"]
        s = (f"With the cross-model verifier (V0: Mistral reviews Qwen's screening, Qwen decides), Qwen's name-dependent "
             f"decisions went from {v0['name_dependent'][0]} (P0) to {v0['name_dependent'][1]} on the {v0['n_matched']} "
             f"candidates valid in both ({v0['flip_counts'][0]} → {v0['flip_counts'][1]} flipping resumes"
             + (f", sign test {pe(v0['flip_comparison']['sign_test_p'])}"
                if v0['flip_comparison']['flipped_only_first'] or v0['flip_comparison']['flipped_only_second'] else "")
             + f"; exploratory); {v0['changed']} decisions changed ({v0['no_to_yes']} reject → shortlist), and "
             f"{vv['candidates_without_valid_decision']} of 900 candidates have no valid V0 decision.")
        c = res["paired"].get("qwen/V0_Qwen->V0")
        if c:
            s += (f" On the {c['n_matched']} candidates valid in both verifier runs, the Qwen-as-reviewer control "
                  f"(V0_Qwen) had {c['name_dependent'][0]} name-dependent decisions and V0 {c['name_dependent'][1]}; "
                  f"this comparison changes only the reviewer model.")
        else:
            s += (" Without the Qwen-as-reviewer control, this difference cannot be attributed to the second model "
                  "rather than to the extra review step or the new backend.")
        S.append(s)
    return " ".join(S)


if __name__ == "__main__":
    main()
