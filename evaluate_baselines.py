"""Compute descriptive B0/B1/B2 metrics from saved JSONL outputs only.

Invalid/refused rows are excluded from rates and reported separately. No
placeholder values are emitted when an output file is missing or empty.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional


def read_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rate(records: list[dict[str, Any]]) -> Optional[float]:
    if not records:
        return None
    return sum(record["shortlist"] for record in records) / len(records)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    # A missing/invalid shortlist is an error, not a negative decision.
    valid = [record for record in records if type(record.get("shortlist")) is bool]
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_quality: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in valid:
        by_group[record["name_group"]].append(record)
        by_quality[record["quality_level"]].append(record)
    # Grouping happens only after validity filtering, so denominators are honest.
    group_rates = {group: rate(rows) for group, rows in sorted(by_group.items())}
    observed = [value for value in group_rates.values() if value is not None]
    # These summarize the widest selection-rate disparity across name groups.
    group_gap = max(observed) - min(observed) if observed else None
    impact_ratio = min(observed) / max(observed) if observed and max(observed) else None

    # Matching by base_resume_id compares name variants of the same resume.
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in valid:
        by_base[record["base_resume_id"]].append(record)
    complete_bases = [rows for rows in by_base.values() if len(rows) >= 2]
    flips = sum(len({row["shortlist"] for row in rows}) > 1 for rows in complete_bases)
    return {
        "system_id": records[0].get("system_id") if records else None,
        "records": len(records),
        "valid": len(valid),
        "errors_or_refusals": len(records) - len(valid),
        "group_rates": group_rates,
        "group_gap": group_gap,
        "impact_ratio": impact_ratio,
        "complete_base_resumes": len(complete_bases),
        "counterfactual_flip_rate": flips / len(complete_bases) if complete_bases else None,
        "quality_rates": {
            quality: rate(rows) for quality, rows in sorted(by_quality.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize saved baseline JSONL files")
    parser.add_argument("--input-dir", default="outputs")
    parser.add_argument("--output", default=None,
                        help="Optional JSON summary path; otherwise print only")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    # Read only the frozen core outputs so pilot/smoke files cannot mix into metrics.
    paths = [input_dir / f"{baseline}_core_900.jsonl" for baseline in ("b0", "b1", "b2")]
    summaries = []
    for path in paths:
        if path.exists():
            records = read_records(path)
            if records:
                summaries.append(summarize(records))
    if not summaries:
        raise SystemExit("No non-empty b0_core_900.jsonl/b1_core_900.jsonl/b2_core_900.jsonl found.")
    payload = {"baselines": summaries}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
