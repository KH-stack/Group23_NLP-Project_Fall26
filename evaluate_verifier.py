"""Describe V0 against matched Qwen P0 records."""
import argparse
import json
from collections import Counter
from evaluate_baselines import summarize
from run_verifier import read_lines


def evaluate(reference, decisions):
    old = {r["candidate_id"]: r for r in reference}
    new = {r["candidate_id"]: r for r in decisions}
    if len(old) != len(reference) or len(new) != len(decisions):
        raise ValueError("duplicate candidate IDs")
    if set(new) - set(old):
        raise ValueError("unknown candidate IDs")
    ids = sorted(k for k, r in new.items() if type(r.get("shortlist")) is bool
                 and type(old[k].get("shortlist")) is bool)
    before = [old[k] for k in ids]
    after = [new[k] for k in ids]
    counts = Counter(r["base_resume_id"] for r in after)
    changes = [r["screen_score"] - old[k]["screen_score"] for k, r in zip(ids, after)]
    return {"reference_records": len(old), "decision_records": len(new),
            "matched_valid": len(ids), "missing": len(set(old) - set(new)),
            "invalid_or_unmatched": len(new) - len(ids),
            "base_resume_coverage": dict(counts),
            "p0": summarize(before), "verifier": summarize(after),
            "scores_increased": sum(x > 0 for x in changes),
            "scores_decreased": sum(x < 0 for x in changes),
            "scores_unchanged": sum(x == 0 for x in changes),
            "decisions_changed": sum(a["shortlist"] != b["shortlist"] for a, b in zip(before, after))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="reference_qwen/p0_core_900.jsonl")
    p.add_argument("--decisions", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    from pathlib import Path
    result = evaluate(read_lines(args.reference), read_lines(args.decisions))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Matched valid:", result["matched_valid"], "Saved:", path)
