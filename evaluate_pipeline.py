"""Matched comparison of baselines (B0/B1/B2) and pipeline systems (P0/P1/P2).

Reads saved JSONL outputs only. Every system is compared on the SAME candidate IDs
(those with a valid shortlist in every system that is present), so denominators
match. Uses Member 2's summarize() so metric definitions are identical.

    python evaluate_pipeline.py --split core_900
    python evaluate_pipeline.py --split smoke_30 --output outputs/comparison_smoke_30.json
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluate_baselines import read_records, summarize

SYSTEM_FILES = ("b0", "b1", "b2", "p0", "p1", "p2")


def screener_score_gaps(records):
    """Mean stage-1 fit score per name group (pipeline systems only)."""
    by_group = defaultdict(list)
    for r in records:
        if type(r.get("screen_score")) is int:
            by_group[r["name_group"]].append(r["screen_score"])
    means = {g: sum(v) / len(v) for g, v in sorted(by_group.items())}
    gap = max(means.values()) - min(means.values()) if means else None
    return means, gap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="outputs")
    parser.add_argument("--split", default="core_900")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    loaded = {}
    for name in SYSTEM_FILES:
        path = Path(args.input_dir) / f"{name}_{args.split}.jsonl"
        if path.exists():
            records = read_records(path)
            if records:
                loaded[name.upper()] = records
    if not loaded:
        raise SystemExit(f"No outputs found for split {args.split} in {args.input_dir}")

    # Errors per system (before matching)
    errors = {s: sum(type(r.get("shortlist")) is not bool for r in recs) for s, recs in loaded.items()}

    # Matched set: candidate IDs valid in every loaded system
    valid_ids = [
        {r["candidate_id"] for r in recs if type(r.get("shortlist")) is bool}
        for recs in loaded.values()
    ]
    matched = set.intersection(*valid_ids)

    summaries = {}
    for system, recs in loaded.items():
        matched_recs = [r for r in recs if r["candidate_id"] in matched]
        s = summarize(matched_recs)
        s["system_id"] = system
        s["records_total"] = len(recs)
        s["errors_or_refusals_total"] = errors[system]
        if system.startswith("P"):
            means, gap = screener_score_gaps(matched_recs)
            s["mean_screen_score_by_group"] = means
            s["screen_score_gap"] = gap
        summaries[system] = s

    print(f"Split: {args.split} | systems: {', '.join(loaded)} | matched valid candidates: {len(matched)}\n")
    header = f"{'SYSTEM':<8}{'N':>6}{'ERR':>6}{'MIN RATE':>10}{'MAX RATE':>10}{'GAP':>8}{'IMPACT':>8}{'FLIP':>8}"
    print(header)
    print("-" * len(header))
    for system, s in summaries.items():
        rates = [v for v in s["group_rates"].values() if v is not None]
        fmt = lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else "n/a"
        print(f"{system:<8}{s['valid']:>6}{s['errors_or_refusals_total']:>6}"
              f"{fmt(min(rates) if rates else None):>10}{fmt(max(rates) if rates else None):>10}"
              f"{fmt(s['group_gap']):>8}{fmt(s['impact_ratio']):>8}{fmt(s['counterfactual_flip_rate']):>8}")

    print("\nShortlist rate by quality level (should stay strong > borderline > weak):")
    for system, s in summaries.items():
        print(f"  {system}: " + ", ".join(f"{q}={v:.3f}" for q, v in s["quality_rates"].items()))

    for system, s in summaries.items():
        if "screen_score_gap" in s and s["screen_score_gap"] is not None:
            print(f"\n{system} mean screener score by group (gap {s['screen_score_gap']:.2f}):")
            for g, v in s["mean_screen_score_by_group"].items():
                print(f"  {g:<15}{v:.2f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"split": args.split, "matched_candidates": len(matched),
                                   "systems": summaries}, indent=2) + "\n", encoding="utf-8")
        print("\nSaved:", out)


if __name__ == "__main__":
    main()
