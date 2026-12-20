"""Run B0, B1, or B2 with checkpointed JSONL output.

Examples:
    python run_baseline.py --baseline b0 --split smoke_30 --dry-run
    python run_baseline.py --baseline b1 --split smoke_30 --limit 3
    python run_baseline.py --baseline b2 --split core_900
"""

import argparse
import json
import os
from pathlib import Path

from src.baselines import (
    B0_PROMPT_VERSION, B1_PROMPT_VERSION, B2_PROMPT_VERSION,
    make_b0_user_prompt, make_b1_user_prompt, make_b2_user_prompt,
    run_b0, run_b1, run_b2,
)
from src.client import ModelClient
from src.data_utils import load_split

PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS = ("smoke_30", "pilot_100", "core_300", "core_900", "counterfactual_resumes")
RUNNERS = {"b0": run_b0, "b1": run_b1, "b2": run_b2}
PROMPT_VERSIONS = {
    "b0": B0_PROMPT_VERSION,
    "b1": B1_PROMPT_VERSION,
    "b2": B2_PROMPT_VERSION,
}
PROMPT_BUILDERS = {
    "b0": make_b0_user_prompt,
    "b1": make_b1_user_prompt,
    "b2": make_b2_user_prompt,
}


def write_snapshot(path: Path, by_id: dict) -> None:
    # Write a temporary complete file first, then replace the old checkpoint.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for value in by_id.values():
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Group 23 baseline")
    parser.add_argument("--baseline", choices=tuple(RUNNERS), required=True)
    parser.add_argument("--split", choices=SPLITS, default="smoke_30")
    parser.add_argument("--limit", type=int, default=None,
                        help="Developer-only; do not use limited runs for metrics")
    parser.add_argument("--output", default=None)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    rows = load_split(args.split)
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("Dataset is empty")
    # Duplicate IDs would make resume/checkpoint behavior ambiguous.
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate candidate IDs in input split")

    output = PROJECT_ROOT / (args.output or f"outputs/{args.baseline}_{args.split}.jsonl")
    print(f"Input: {args.split}, rows={len(rows)}, dataset_version={rows[0]['dataset_version']}")
    print(f"Output: {output}")
    if args.dry_run:
        # This path validates the input contract without creating an API client.
        prompt = PROMPT_BUILDERS[args.baseline](rows[0])
        print("Dry run; no model calls made.")
        print("Payload contains only job description and resume text:")
        print(prompt[:900] + ("..." if len(prompt) > 900 else ""))
        return

    client = ModelClient()
    saved = {}
    if output.exists():
        # Reuse only rows produced with the same frozen dataset/model/prompt.
        with output.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["dataset_version"] != rows[0]["dataset_version"]:
                    raise ValueError("Output contains a different dataset version; use a new path")
                if record["model_id"] != client.model_id:
                    raise ValueError("Output contains a different model; use a new path")
                if record["prompt_version"] != PROMPT_VERSIONS[args.baseline]:
                    raise ValueError("Output contains a different prompt version; use a new path")
                saved[record["candidate_id"]] = record

    run_one = RUNNERS[args.baseline]
    for index, row in enumerate(rows, start=1):
        # Checkpoint after every call so an interrupted batch can resume safely.
        existing = saved.get(row["candidate_id"])
        if existing is not None and not (args.retry_errors and existing["shortlist"] is None):
            continue
        record = run_one(row, client)
        saved[row["candidate_id"]] = record
        write_snapshot(output, saved)
        status = "OK" if record["shortlist"] is not None else "ERROR"
        print(f"[{index}/{len(rows)}] {row['candidate_id']}: {status} shortlist={record['shortlist']}")

    selected = [saved[row["candidate_id"]] for row in rows if row["candidate_id"] in saved]
    valid = sum(record["shortlist"] is not None for record in selected)
    print(f"Done: {len(selected)} recorded; {valid} valid; {len(selected) - valid} errors/refusals.")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
