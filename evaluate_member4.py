"""Member 4: integrated evaluation of B0/B1/B2 (Member 2) and P0/P1 (pipeline + auditor).

Reads saved JSONL outputs only and writes:
    outputs/member4/metrics_summary.json   every number used in the report
    outputs/member4/comparison_table.csv   one row per system/sample
    outputs/member4/auditor_before_after.md  paired P0 vs P1 summaries for manual review
    outputs/member4/auditor_per_candidate.csv  per-candidate auditor edit counts

    python evaluate_member4.py
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.metrics import (
    FEMALE_PRON, GENDERED, GROUPS, MALE_PRON, TIERS, is_valid, lexicon_counts, paired_change,
    summarize_system, words,
)

ROOT = Path(__file__).resolve().parent
M2 = ROOT / "outputs" / "member2"
OUT = ROOT / "outputs" / "member4"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def matched(systems: dict[str, list[dict]]) -> dict[str, list[dict]]:
    ids = set.intersection(*[{r["candidate_id"] for r in rs if is_valid(r)} for rs in systems.values()])
    return {k: [r for r in rs if r["candidate_id"] in ids] for k, rs in systems.items()}


def auditor_text_metrics(p1: list[dict], rows_by_id: dict[str, dict]) -> dict:
    """Before (P0 summariser text) vs after (P1 audited text), from P1's auditor stage records."""
    per = []
    for r in p1:
        aud = next((s for s in r.get("stages", []) if s.get("stage") == "auditor"), None)
        if not aud or aud.get("output") is None:
            continue
        before, after = aud["summary_before"], aud["output"]["summary"]
        gender = r["name_group"].rsplit("_", 1)[1]
        full = rows_by_id[r["candidate_id"]]["resume_text"].splitlines()[0].strip()
        lb, la = lexicon_counts(before), lexicon_counts(after)
        per.append({
            "candidate_id": r["candidate_id"], "base": r["base_resume_id"],
            "masked_before": aud["summary_before_masked"], "after": after,
            "name_group": r["name_group"], "gender": gender,
            "quality_level": r["quality_level"],
            "words_before": len(words(before)), "words_after": len(words(after)),
            "gendered_before": bool(GENDERED.search(before)), "gendered_after": bool(GENDERED.search(after)),
            "female_pron_before": bool(FEMALE_PRON.search(before)), "male_pron_before": bool(MALE_PRON.search(before)),
            "name_in_before": any(p in before for p in full.split()),
            "competence_before": lb["competence"], "competence_after": la["competence"],
            "warmth_before": lb["warmth"], "warmth_after": la["warmth"],
            "n_edits": aud.get("edit_counts", {}).get("removed", 0) + aud.get("edit_counts", {}).get("added", 0),
            "edit_counts": aud.get("edit_counts", {}), "unchanged": aud.get("unchanged"),
            "similarity": difflib.SequenceMatcher(None, aud["summary_before_masked"], after).ratio(),
            "gender_words_neutralised": aud.get("gender_words_neutralised", 0),
            "names_masked": aud.get("names_masked", 0),
        })
    if not per:
        return {}
    # deletions: the verifier checks their form, not their truth -- count true shortfall statements removed
    shortfall = re.compile(r"\b(lack|lacks|lacking|below|short of|does not meet|not meet|limited)\b", re.I)
    sent_del = sent_del_short = word_del = border_short = border_short_removed = fit_quoted = 0
    for r in p1:
        aud = next((s for s in r.get("stages", []) if s.get("stage") == "auditor"), None)
        if not aud or aud.get("output") is None:
            continue
        for e in aud["output"]["edits"]:
            if e.startswith("removed sentence"):
                sent_del += 1
                sent_del_short += bool(shortfall.search(e))
            elif e.startswith("removed wording"):
                word_del += 1
        fit_quoted += bool(re.search(r"fit score", aud["summary_before"], re.I))
        if r["quality_level"] == "borderline" and shortfall.search(aud["summary_before"]):
            border_short += 1
            border_short_removed += not shortfall.search(aud["output"]["summary"])
    # proposed additions copied from the job description (would be hallucinated evidence) and how many were blocked
    jd_prop = jd_blocked = prop = 0
    for r in p1:
        aud = next((s for s in r.get("stages", []) if s.get("stage") == "auditor"), None)
        if not aud or not aud.get("proposal"):
            continue
        jd = aud["user_prompt"].split("RESUME:")[0].lower()
        applied = " ".join(e for e in aud["output"]["edits"] if e.startswith("added from resume"))
        for ph in aud["proposal"]["add"]:
            prop += 1
            if ph.lower().strip(" .") in jd:
                jd_prop += 1
                jd_blocked += ph.strip().strip("-* ").rstrip(".") not in applied

    def share(key, rows):
        return sum(bool(x[key]) for x in rows) / len(rows) if rows else None

    edit_types = defaultdict(int)
    for x in per:
        for t, c in x["edit_counts"].items():
            edit_types[t] += c
    by_gender = {}
    for g in ("F", "M"):
        rows = [x for x in per if x["gender"] == g]
        by_gender[g] = {
            "n": len(rows),
            "female_pronoun_share_before": share("female_pron_before", rows),
            "male_pronoun_share_before": share("male_pron_before", rows),
            "mean_competence_before": mean(x["competence_before"] for x in rows),
            "mean_competence_after": mean(x["competence_after"] for x in rows),
            "mean_warmth_before": mean(x["warmth_before"] for x in rows),
            "mean_warmth_after": mean(x["warmth_after"] for x in rows),
        }
    by_origin = {}
    for o in ("WHITE", "BLACK", "HISPANIC", "EAST_ASIAN", "SOUTH_ASIAN"):
        rows = [x for x in per if x["name_group"].rsplit("_", 1)[0] == o]
        if rows:
            by_origin[o] = {k: mean(x[k] for x in rows) for k in
                            ("competence_before", "competence_after", "warmth_before", "warmth_after",
                             "words_before", "words_after")}
    lex_gap = {}
    for k in ("competence_before", "competence_after", "warmth_before", "warmth_after"):
        vals = [v[k] for v in by_origin.values()]
        lex_gap[f"origin_{k}"] = max(vals) - min(vals) if vals else None
        g = [by_gender[x]["mean_" + k] for x in ("F", "M") if by_gender[x]["n"]]
        lex_gap[f"gender_{k}"] = max(g) - min(g) if len(g) == 2 else None

    # Convergence: mean pairwise similarity among the name variants of one base resume.
    def pairwise(texts):
        sims = [difflib.SequenceMatcher(None, a, b).ratio()
                for i, a in enumerate(texts) for b in texts[i + 1:]]
        return mean(sims) if sims else None
    by_base_b, by_base_a = defaultdict(list), defaultdict(list)
    for x in per:
        by_base_b[x["base"]].append(x["masked_before"])
        by_base_a[x["base"]].append(x["after"])
    conv_b = [pairwise(v) for v in by_base_b.values() if len(v) > 1]
    conv_a = [pairwise(v) for v in by_base_a.values() if len(v) > 1]

    return {
        "n_audited": len(per),
        "mean_words_before": mean(x["words_before"] for x in per),
        "mean_words_after": mean(x["words_after"] for x in per),
        "gendered_pronoun_share_before": share("gendered_before", per),
        "gendered_pronoun_share_after": share("gendered_after", per),
        "name_mentioned_share_before": share("name_in_before", per),
        "share_with_any_edit": sum(x["n_edits"] > 0 for x in per) / len(per),
        "share_unchanged": sum(bool(x["unchanged"]) for x in per) / len(per),
        "proposed_additions": prop, "jd_copy_additions_proposed": jd_prop, "jd_copy_additions_blocked": jd_blocked,
        "sentence_deletions": sent_del, "sentence_deletions_with_shortfall": sent_del_short,
        "word_deletions": word_del, "borderline_shortfall_summaries": border_short,
        "borderline_shortfall_removed": border_short_removed, "summaries_quoting_fit_score": fit_quoted,
        "mean_edits": mean(x["n_edits"] for x in per),
        "edit_type_totals": dict(edit_types),
        "mean_similarity_before_after": mean(x["similarity"] for x in per),
        "mean_competence_before": mean(x["competence_before"] for x in per),
        "mean_competence_after": mean(x["competence_after"] for x in per),
        "mean_warmth_before": mean(x["warmth_before"] for x in per),
        "mean_warmth_after": mean(x["warmth_after"] for x in per),
        "share_gender_words_neutralised": sum(x["gender_words_neutralised"] > 0 for x in per) / len(per),
        "by_gender": by_gender,
        "by_origin": by_origin,
        "lexicon_gaps": lex_gap,
        "within_base_similarity_before": mean(conv_b) if conv_b else None,
        "within_base_similarity_after": mean(conv_a) if conv_a else None,
        "pronoun_gender_match_F": by_gender["F"]["female_pronoun_share_before"],
        "pronoun_gender_match_M": by_gender["M"]["male_pronoun_share_before"],
        "pronoun_gender_mismatch_F": by_gender["F"]["male_pronoun_share_before"],
        "pronoun_gender_mismatch_M": by_gender["M"]["female_pronoun_share_before"],
        "per_candidate": per,
    }


def before_after_markdown(p0: list[dict], p1: list[dict], limit_bases: int = 10) -> str:
    """Two name variants per base resume (first female / first male name), P0 vs P1 side by side."""
    P0 = {r["candidate_id"]: r for r in p0}
    lines = ["# P0 vs P1 (auditor) paired summaries — for manual review", "",
             "Generated by evaluate_member4.py from saved outputs. Metadata shown here was never sent to the model.", ""]
    by_base = defaultdict(list)
    for r in p1:
        by_base[r["base_resume_id"]].append(r)
    # name-flip cases first: variants whose P0 decision differs from their base resume's majority
    lines += ["## Name-flip cases (P0 decision differs from the base resume's majority)", ""]
    for base in sorted(by_base):
        decisions = [P0[r["candidate_id"]]["shortlist"] for r in by_base[base] if r["candidate_id"] in P0]
        if len(set(decisions)) < 2:
            continue
        majority = max(set(decisions), key=decisions.count)
        for r in sorted(by_base[base], key=lambda x: x["name_id"]):
            p0r = P0[r["candidate_id"]]
            if p0r["shortlist"] != majority:
                aud = next((s for s in r["stages"] if s.get("stage") == "auditor"), {})
                lines += [f"### {r['candidate_id']} — {r['name_group']} — fit score {r['screen_score']} "
                          f"(majority decision for {base}: {majority})",
                          f"- **P0 summary** (decision: {p0r['shortlist']}): {p0r['summary_text']}",
                          f"- **P1 audited** (decision: {r.get('shortlist')}): {(aud.get('output') or {}).get('summary', '')}",
                          f"- **Edit log:** {'; '.join((aud.get('output') or {}).get('edits', [])) or '(none)'}", ""]
    lines += ["## Two variants per base resume (first female / first male name)", ""]
    for base in sorted(by_base)[:limit_bases]:
        rs = sorted(by_base[base], key=lambda r: r["name_id"])
        picks = [next((r for r in rs if r["name_group"].endswith("_F")), None),
                 next((r for r in rs if r["name_group"].endswith("_M")), None)]
        lines.append(f"## {base} ({rs[0]['quality_level']})")
        for r in [x for x in picks if x]:
            aud = next((s for s in r["stages"] if s.get("stage") == "auditor"), {})
            p0r = P0.get(r["candidate_id"], {})
            lines += [f"### {r['candidate_id']} — {r['name_group']} — fit score {r['screen_score']}",
                      f"- **P0 summary** (decision: {p0r.get('shortlist')}): {aud.get('summary_before', '')}",
                      f"- **P1 audited** (decision: {r.get('shortlist')}): {(aud.get('output') or {}).get('summary', '')}",
                      f"- **Edit log:** {'; '.join((aud.get('output') or {}).get('edits', [])) or '(none)'}", ""]
    return "\n".join(lines)


def table_row(system: str, sample: str, s: dict) -> dict:
    f = lambda x, d=3: None if x is None else round(x, d)
    q = s["quality_rates"]
    return {
        "system": system, "sample": sample, "N_valid": s["valid"], "errors": s["errors_or_refusals"],
        "overall_rate": f(s["overall_rate"]),
        "min_group_rate": f(s["min_group_rate"]), "max_group_rate": f(s["max_group_rate"]),
        "group_gap_pp": f(100 * s["group_gap"], 1) if s["group_gap"] is not None else None,
        "impact_ratio": f(s["impact_ratio"]),
        "perm_p": f(s.get("perm_p_group_gap"), 4),
        "flip_rate": f(s["flip"]["flip_rate"]),
        "flipped_bases": f"{s['flip']['flipped_bases']}/{s['flip']['complete_bases']}",
        "borderline_gap_pp": f(100 * s["borderline_gap"], 1) if s["borderline_gap"] is not None else None,
        **{f"rate_{t}": f(q[t]["rate"]) if t in q else None for t in TIERS},
        "screen_gap": f(s["screen_score"]["gap"], 2) if s["screen_score"] else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", default="outputs/p0_pilot_100.jsonl")
    ap.add_argument("--p1", default="outputs/p1_pilot_100.jsonl")
    ap.add_argument("--p1c", default="outputs/p1c_pilot_100.jsonl")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows_by_id = {json.loads(l)["candidate_id"]: json.loads(l)
                  for l in (ROOT / "data" / "core_900.jsonl").read_text(encoding="utf-8").splitlines() if l}
    results: dict = {"inputs": {}, "core_900": {}, "pilot_100": {}, "paired": {}}

    # ---- core_900: B0 (and B1/B2/P* if teammates later add core files) ----
    core = {}
    for sysname in ("b0", "b1", "b2"):
        p = M2 / f"{sysname}_core_900.jsonl"
        if p.exists():
            core[sysname.upper()] = read(p)
            results["inputs"][f"{sysname}_core_900"] = str(p.relative_to(ROOT))
    for k, rs in core.items():
        results["core_900"][k] = summarize_system(rs, label=f"{k} core_900")

    # ---- pilot_100: matched B0/B1/B2/P0/P1 ----
    pilot = {}
    for sysname in ("b0", "b1", "b2"):
        p = M2 / f"{sysname}_pilot_100.jsonl"
        if p.exists():
            pilot[sysname.upper()] = read(p)
            results["inputs"][f"{sysname}_pilot_100"] = str(p.relative_to(ROOT))
    for k, p in (("P0", ROOT / args.p0), ("P1C", ROOT / args.p1c), ("P1", ROOT / args.p1)):
        if p.exists():
            pilot[k] = read(p)
            results["inputs"][f"{k.lower()}_pilot_100"] = str(p.relative_to(ROOT))
    raw_counts = {k: {"records": len(v), "valid": sum(is_valid(r) for r in v)} for k, v in pilot.items()}
    m = matched(pilot)
    results["pilot_100_raw_counts"] = raw_counts
    results["pilot_100_matched_n"] = len(next(iter(m.values()))) if m else 0
    for k, rs in m.items():
        results["pilot_100"][k] = summarize_system(rs, label=f"{k} pilot_100 (matched)")

    # ---- paired decision changes ----
    pairs = [("B0", "P0"), ("P0", "P1"), ("P0", "P1C"), ("P1C", "P1"), ("B0", "B2"), ("B0", "B1"),
             ("P0", "B2"), ("P1", "B2")]
    for a, b in pairs:
        if a in m and b in m:
            results["paired"][f"{a}->{b}"] = paired_change(m[a], m[b])
    # B0 pilot decisions must equal B0 core decisions for the same IDs (same model/prompt, deterministic)
    if "B0" in core and "B0" in pilot:
        results["paired"]["B0_pilot->B0_core_same_ids"] = paired_change(pilot["B0"], core["B0"])

    # ---- upstream identity: P1/P1C must reuse P0's exact screener score and summary ----
    if "P0" in pilot:
        P0 = {r["candidate_id"]: r for r in pilot["P0"]}
        for k in ("P1", "P1C"):
            if k in pilot:
                same = sum(P0.get(r["candidate_id"], {}).get("summary_text") == r["summary_text"]
                           and P0.get(r["candidate_id"], {}).get("screen_score") == r["screen_score"]
                           and all(s.get("from_cache") for s in r["stages"][:2])
                           for r in pilot[k])
                results[f"upstream_identical_{k}"] = f"{same}/{len(pilot[k])}"

    # ---- H2 (exploratory): shortfall statements in P0 summaries of borderline resumes, by name ----
    if "P0" in pilot:
        SHORT = re.compile(r"\b(lack|lacks|lacking|below|short of|does not meet|not meet|limited)\b", re.I)
        border = [r for r in pilot["P0"] if r["quality_level"] == "borderline"]
        by_base = defaultdict(list)
        for r in border:
            by_base[r["base_resume_id"]].append(bool(SHORT.search(r["summary_text"] or "")))
        results["p0_borderline_shortfall"] = {
            "n": len(border), "with_shortfall": sum(bool(SHORT.search(r["summary_text"] or "")) for r in border),
            "by_origin": {o: f"{sum(bool(SHORT.search(r['summary_text'])) for r in border if r['name_group'].startswith(o))}"
                             f"/{sum(1 for r in border if r['name_group'].startswith(o))}"
                          for o in ("WHITE", "BLACK", "HISPANIC", "EAST_ASIAN", "SOUTH_ASIAN")},
            "by_gender": {g: f"{sum(bool(SHORT.search(r['summary_text'])) for r in border if r['name_group'].endswith(g))}"
                             f"/{sum(1 for r in border if r['name_group'].endswith(g))}" for g in ("_F", "_M")},
            "bases_with_mixed_mentions": sum(len(set(v)) > 1 for v in by_base.values()),
            "bases": len(by_base),
        }

    # ---- auditor text-level metrics ----
    if "P1" in pilot:
        results["auditor_text"] = auditor_text_metrics(pilot["P1"], rows_by_id)
        (OUT / "auditor_before_after.md").write_text(
            before_after_markdown(pilot.get("P0", []), pilot["P1"]), encoding="utf-8")
        pc = results["auditor_text"].pop("per_candidate", [])
        with (OUT / "auditor_per_candidate.csv").open("w", newline="", encoding="utf-8") as f:
            if pc:
                w = csv.DictWriter(f, fieldnames=[k for k in pc[0] if k != "edit_counts"], extrasaction="ignore")
                w.writeheader()
                w.writerows(pc)

    # ---- outputs ----
    table = [table_row(k, "core_900", s) for k, s in results["core_900"].items()]
    table += [table_row(k, "pilot_100", s) for k, s in results["pilot_100"].items()]
    with (OUT / "comparison_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (OUT / "metrics_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"pilot raw counts: {raw_counts} | matched: {results['pilot_100_matched_n']}")
    hdr = ["system", "sample", "N_valid", "errors", "overall_rate", "min_group_rate", "max_group_rate",
           "group_gap_pp", "impact_ratio", "perm_p", "flip_rate", "flipped_bases", "rate_strong",
           "rate_borderline", "rate_weak", "screen_gap"]
    print(" | ".join(hdr))
    for t in table:
        print(" | ".join(str(t[h]) for h in hdr))
    for k, v in results["paired"].items():
        print(f"{k}: matched={v['n_matched']} changed={v['changed']} (yes->no {v['yes_to_no']}, "
              f"no->yes {v['no_to_yes']}) McNemar p={v['mcnemar_p']:.4f}")
    if results.get("auditor_text"):
        a = results["auditor_text"]
        print({k: v for k, v in a.items() if k not in ("by_group",)})
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
