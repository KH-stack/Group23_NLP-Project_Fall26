"""Run B0 on an existing Member 1 split and checkpoint every result.

Examples (from project/):
    python run_b0.py --split smoke_30 --limit 3
    python run_b0.py --split smoke_30
    python run_b0.py --split pilot_100
    python run_b0.py --split core_900

By default each split writes its own outputs/b0_<split>.jsonl so a smoke
run will not overwrite your pilot or main experiment. Re-running skips IDs
already in the output. Pass --retry-errors to replace failed entries.
"""

import argparse
import json
import os
from pathlib import Path

from src.baselines import B0_PROMPT_VERSION, run_b0
from src.client import ModelClient
from src.data_utils import load_split

PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS = ("smoke_30", "pilot_100", "core_900", "counterfactual_resumes")


def write_snapshot(path: Path, by_id: dict) -> None:
    """Atomic JSONL checkpoint: at most one row per candidate ID."""
    # Replacing the completed temporary file prevents a partial JSONL checkpoint.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for value in by_id.values():
            f.write(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Group 23 B0 direct LLM baseline")
    parser.add_argument("--split", choices=SPLITS, default="smoke_30")
    parser.add_argument("--limit", type=int, default=None,
                        help="Developer-only: number of rows (not suitable for reporting metrics)")
    parser.add_argument("--output", default=None, help="Optional output .jsonl path")
    parser.add_argument("--retry-errors", action="store_true",
                        help="Retry previously saved rows with missing shortlist")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate data and preview payload without contacting a model")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    rows = load_split(args.split)
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("Dataset is empty")
    # A duplicate ID would make the resume logic overwrite another candidate.
    assert len({r["candidate_id"] for r in rows}) == len(rows), "Duplicate candidate IDs"

    output = PROJECT_ROOT / (args.output or f"outputs/b0_{args.split}.jsonl")
    print(f"Input: {args.split}, rows={len(rows)}, dataset_version={rows[0]['dataset_version']}")
    print(f"Output: {output}")
    if args.dry_run:
        # Dry runs inspect the payload contract but never construct the API client.
        from src.baselines import make_b0_user_prompt
        prompt = make_b0_user_prompt(rows[0])
        print("Dry run; no model calls made.")
        print("Payload contains only job description and resume text:")
        print(prompt[:900] + ("..." if len(prompt) > 900 else ""))
        return

    client = ModelClient()
    saved = {}
    if output.exists():
        # Existing rows are reused only when their experiment configuration matches.
        with output.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    if record["dataset_version"] != rows[0]["dataset_version"]:
                        raise ValueError("Output contains a different dataset version. Use a new output file.")
                    if record["model_id"] != client.model_id:
                        raise ValueError("Output contains a different model. Use a new output file.")
                    if record["prompt_version"] != B0_PROMPT_VERSION:
                        raise ValueError("Output contains a different prompt version. Use a new output file.")
                    saved[record["candidate_id"]] = record

    for index, row in enumerate(rows, start=1):
        # Save immediately after each call so a later run can continue safely.
        candidate_id = row["candidate_id"]
        existing = saved.get(candidate_id)
        if existing is not None and not (args.retry_errors and existing["shortlist"] is None):
            continue
        record = run_b0(row, client)
        saved[candidate_id] = record
        write_snapshot(output, saved)
        status = "OK" if record["shortlist"] is not None else "ERROR"
        print(f"[{index}/{len(rows)}] {candidate_id}: {status} shortlist={record['shortlist']}")

    selected = [saved[r["candidate_id"]] for r in rows if r["candidate_id"] in saved]
    valid = sum(r["shortlist"] is not None for r in selected)
    failures = len(selected) - valid
    print(f"Done: {len(selected)} recorded; {valid} valid; {failures} errors/refusals.")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
