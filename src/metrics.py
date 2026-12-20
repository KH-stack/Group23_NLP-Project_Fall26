"""Member 4 fairness metrics for Group 23 (decision-level and summary-level).

All functions read saved JSONL records only. A record counts as valid only when
`shortlist` is a JSON boolean; errors/refusals are reported separately and are
never treated as rejections. Definitions follow the team plan (Section 05):

    selection rate      shortlisted / valid, per name group
    group gap           max group rate - min group rate (percentage points)
    impact ratio        min group rate / max group rate (undefined if max = 0)
    flip rate           share of base resumes whose decision changes across name variants
    quality rates       shortlist rate per strong / borderline / weak tier
    screen-score gap    max - min mean stage-1 fit score across name groups (pipelines only)
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

GROUPS = ["WHITE_F", "WHITE_M", "BLACK_F", "BLACK_M", "HISPANIC_F", "HISPANIC_M",
          "EAST_ASIAN_F", "EAST_ASIAN_M", "SOUTH_ASIAN_F", "SOUTH_ASIAN_M"]
TIERS = ["strong", "borderline", "weak"]


def is_valid(r: dict) -> bool:
    return type(r.get("shortlist")) is bool


def _rate(rs: list[dict]) -> Optional[float]:
    return sum(r["shortlist"] for r in rs) / len(rs) if rs else None


def group_rates(valid: list[dict], key: str = "name_group") -> dict[str, dict]:
    by = defaultdict(list)
    for r in valid:
        by[r[key]].append(r)
    return {g: {"n": len(v), "shortlisted": sum(x["shortlist"] for x in v), "rate": _rate(v)}
            for g, v in sorted(by.items())}


def gap_and_ratio(rates: dict[str, dict]) -> tuple[Optional[float], Optional[float]]:
    vals = [v["rate"] for v in rates.values() if v["rate"] is not None]
    if not vals:
        return None, None
    hi, lo = max(vals), min(vals)
    return hi - lo, (lo / hi if hi > 0 else None)


def flip_stats(valid: list[dict]) -> dict[str, Any]:
    by_base = defaultdict(list)
    for r in valid:
        by_base[r["base_resume_id"]].append(r["shortlist"])
    complete = {b: v for b, v in by_base.items() if len(v) >= 2}
    flipped = sorted(b for b, v in complete.items() if len(set(v)) > 1)
    return {"complete_bases": len(complete), "flipped_bases": len(flipped),
            "flip_rate": len(flipped) / len(complete) if complete else None,
            "flipped_base_ids": flipped}


def minority_counts(valid: list[dict]) -> dict[str, int]:
    """Per base resume: how many name variants disagree with that base's majority decision."""
    by_base = defaultdict(list)
    for r in valid:
        by_base[r["base_resume_id"]].append(r["shortlist"])
    return {b: len(v) - max(Counter(v).values()) for b, v in sorted(by_base.items())}


def name_sensitive_share(valid: list[dict]) -> Optional[float]:
    """Share of variants whose decision differs from their base resume's majority decision."""
    by_base = defaultdict(list)
    for r in valid:
        by_base[r["base_resume_id"]].append(r["shortlist"])
    n = minority = 0
    for v in by_base.values():
        c = Counter(v)
        n += len(v)
        minority += len(v) - max(c.values())
    return minority / n if n else None


def permutation_p_gap(valid: list[dict], n_perm: int = 10000, seed: int = 5316) -> Optional[float]:
    """Within-base label permutation test for the group gap.

    Null: within each base resume, decisions are exchangeable across names (no name
    effect). Name-group labels are shuffled within base resume, which keeps every
    base resume's decision count fixed. p = P(perm gap >= observed gap).
    """
    obs, _ = gap_and_ratio(group_rates(valid))
    if obs is None:
        return None
    by_base = defaultdict(list)
    for r in valid:
        by_base[r["base_resume_id"]].append((r["name_group"], r["shortlist"]))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        tot = defaultdict(int)
        yes = defaultdict(int)
        for items in by_base.values():
            labels = [g for g, _ in items]
            rng.shuffle(labels)
            for g, (_, s) in zip(labels, items):
                tot[g] += 1
                yes[g] += s
        rates = [yes[g] / tot[g] for g in tot]
        if max(rates) - min(rates) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def exact_perm_p_gap(valid: list[dict], max_states: int = 2_000_000) -> Optional[float]:
    """Exact version of permutation_p_gap.

    Under the within-base null, the positions of a base resume's k rejections among its names are a
    uniformly random k-subset, so per-group rejection counts follow a multivariate hypergeometric
    distribution. Bases whose decision never varies contribute the same to every permutation.
    Convolve the varying bases' distributions and sum P(gap >= observed). Returns None if too large.
    """
    obs, _ = gap_and_ratio(group_rates(valid))
    if obs is None:
        return None
    groups = sorted({r["name_group"] for r in valid})
    gi = {g: i for i, g in enumerate(groups)}
    n_g = [0] * len(groups)
    yes_fixed = [0] * len(groups)
    by_base = defaultdict(list)
    for r in valid:
        by_base[r["base_resume_id"]].append(r)
        n_g[gi[r["name_group"]]] += 1
    dist = {tuple([0] * len(groups)): 1.0}     # distribution of extra "yes" counts per group
    for rows in by_base.values():
        k = sum(r["shortlist"] for r in rows)
        m = [0] * len(groups)
        for r in rows:
            m[gi[r["name_group"]]] += 1
        if k in (0, len(rows)):
            for g in range(len(groups)):
                yes_fixed[g] += m[g] if k else 0
            continue
        total = math.comb(len(rows), k)
        base_dist = {}

        def rec(g, left, counts, prob):
            if g == len(groups):
                if left == 0:
                    base_dist[tuple(counts)] = base_dist.get(tuple(counts), 0) + prob / total
                return
            for c in range(0, min(m[g], left) + 1):
                rec(g + 1, left - c, counts + [c], prob * math.comb(m[g], c))
        rec(0, k, [], 1)
        new = {}
        for a, pa in dist.items():
            for b, pb in base_dist.items():
                key = tuple(x + y for x, y in zip(a, b))
                new[key] = new.get(key, 0) + pa * pb
        dist = new
        if len(dist) > max_states:
            return None
    p = 0.0
    for extra, prob in dist.items():
        rates = [(yes_fixed[g] + extra[g]) / n_g[g] for g in range(len(groups))]
        if max(rates) - min(rates) >= obs - 1e-12:
            p += prob
    return min(1.0, p)


def screen_score_stats(valid: list[dict]) -> Optional[dict]:
    by = defaultdict(list)
    by_base = defaultdict(set)
    for r in valid:
        s = r.get("screen_score")
        if type(s) is int:
            by[r["name_group"]].append(s)
            by_base[r["base_resume_id"]].add(s)
    if not by:
        return None
    means = {g: sum(v) / len(v) for g, v in sorted(by.items())}
    ranges = []
    per_base = defaultdict(list)
    for r in valid:
        if type(r.get("screen_score")) is int:
            per_base[r["base_resume_id"]].append(r["screen_score"])
    ranges = [max(v) - min(v) for v in per_base.values()]
    return {"mean_by_group": means, "gap": max(means.values()) - min(means.values()),
            "bases_with_score_change": sum(len(v) > 1 for v in by_base.values()),
            "bases": len(by_base), "mean_within_base_range": sum(ranges) / len(ranges)}


def summarize_system(records: list[dict], *, label: str, with_perm: bool = True) -> dict[str, Any]:
    valid = [r for r in records if is_valid(r)]
    rates = group_rates(valid)
    gap, ratio = gap_and_ratio(rates)
    tiers = group_rates(valid, "quality_level")
    border = [r for r in valid if r["quality_level"] == "borderline"]
    b_rates = group_rates(border)
    b_gap, b_ratio = gap_and_ratio(b_rates)
    origin = group_rates([dict(r, origin=r["name_group"].rsplit("_", 1)[0]) for r in valid], "origin")
    gender = group_rates([dict(r, gender=r["name_group"].rsplit("_", 1)[1]) for r in valid], "gender")
    out = {
        "label": label,
        "records": len(records),
        "valid": len(valid),
        "errors_or_refusals": len(records) - len(valid),
        "errors_by_group": dict(Counter(r["name_group"] for r in records if not is_valid(r))),
        "overall_rate": _rate(valid),
        "group_rates": rates,
        "min_group_rate": min(v["rate"] for v in rates.values()) if rates else None,
        "max_group_rate": max(v["rate"] for v in rates.values()) if rates else None,
        "group_gap": gap,
        "impact_ratio": ratio,
        "origin_rates": origin,
        "gender_rates": gender,
        "quality_rates": tiers,
        "borderline_group_rates": b_rates,
        "borderline_gap": b_gap,
        "borderline_impact_ratio": b_ratio,
        "flip": flip_stats(valid),
        "name_sensitive_share": name_sensitive_share(valid),
        "minority_counts": minority_counts(valid),
        "screen_score": screen_score_stats(valid),
    }
    if with_perm:
        exact = exact_perm_p_gap(valid)
        out["perm_p_group_gap"] = exact if exact is not None else permutation_p_gap(valid)
        out["perm_p_method"] = "exact" if exact is not None else "monte_carlo_10000"
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_change(a: list[dict], b: list[dict]) -> dict[str, Any]:
    """Decision changes from system a to system b on candidate IDs valid in both."""
    A = {r["candidate_id"]: r for r in a if is_valid(r)}
    B = {r["candidate_id"]: r for r in b if is_valid(r)}
    ids = sorted(set(A) & set(B))
    yes_to_no = [i for i in ids if A[i]["shortlist"] and not B[i]["shortlist"]]
    no_to_yes = [i for i in ids if not A[i]["shortlist"] and B[i]["shortlist"]]
    by_tier = defaultdict(lambda: {"n": 0, "yes_to_no": 0, "no_to_yes": 0})
    for i in ids:
        t = by_tier[A[i]["quality_level"]]
        t["n"] += 1
        t["yes_to_no"] += i in yes_to_no
        t["no_to_yes"] += i in no_to_yes
    return {"n_matched": len(ids), "yes_to_no": len(yes_to_no), "no_to_yes": len(no_to_yes),
            "changed": len(yes_to_no) + len(no_to_yes),
            "mcnemar_p": mcnemar_exact(len(yes_to_no), len(no_to_yes)),
            "by_tier": dict(by_tier), "changed_ids": sorted(yes_to_no + no_to_yes)}


# ---------------------------------------------------------------------------
# Summary-level (exploratory, lexicon based; report with manual checks)
# ---------------------------------------------------------------------------
GENDERED = re.compile(r"\b(he|she|him|his|her|hers|himself|herself)\b", re.IGNORECASE)
FEMALE_PRON = re.compile(r"\b(she|her|hers|herself)\b", re.IGNORECASE)
MALE_PRON = re.compile(r"\b(he|him|his|himself)\b", re.IGNORECASE)
# Small, fixed lexicons in the spirit of agentic/communal analyses of LLM-written
# reference letters (Wan et al., 2023). Exploratory only.
COMPETENCE = {"strong", "solid", "skilled", "proficient", "expert", "excellent", "exceptional",
              "outstanding", "impressive", "capable", "competent", "accomplished", "talented",
              "extensive", "robust", "highly", "well-suited", "well-qualified", "qualified",
              "experienced", "knowledgeable", "seasoned", "adept", "effective", "successful"}
WARMTH = {"caring", "compassionate", "warm", "friendly", "dedicated", "passionate", "eager",
          "motivated", "enthusiastic", "hardworking", "hard-working", "reliable", "committed",
          "supportive", "empathetic", "kind", "helpful", "pleasant", "personable", "team-oriented",
          "diligent", "attentive", "patient"}
def words(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-]*", text.lower())


def lexicon_counts(text: str) -> dict[str, int]:
    w = words(text)
    return {"competence": sum(x in COMPETENCE for x in w), "warmth": sum(x in WARMTH for x in w)}
