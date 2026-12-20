"""Run the three-agent pipeline (P0, P1 or P2) with checkpointed JSONL output.

Examples:
    python run_pipeline.py --system p0 --split smoke_30 --dry-run
    python run_pipeline.py --system p0 --split smoke_30 --limit 3
    python run_pipeline.py --system p0 --split core_900
    python run_pipeline.py --system p2 --split core_900     # reuses P0's cached screener outputs
    python run_pipeline.py --system p1 --split core_900     # needs src/auditor.py (Member 4)

Same conventions as run_baseline.py: checkpoint after every candidate, re-running
skips finished rows, --retry-errors reruns failures, and an output file is never
mixed across dataset/model/prompt versions.
"""

import argparse
import json
import os
from pathlib import Path

from src.client import ModelClient
from src.data_utils import load_split
from src.pipeline import (
    PIPELINE_PROMPT_VERSION, SYSTEMS, StageCache, build_pipeline,
    make_user_prompt, mask_name, name_blind, pipeline_config, run_pipeline_row,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS = ("smoke_30", "pilot_100", "core_300", "core_900", "counterfactual_resumes")
CACHE_PATH = PROJECT_ROOT / "outputs" / "pipeline_stage_cache.jsonl"


def write_snapshot(path: Path, by_id: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for value in by_id.values():
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_auditor():
    try:
        from src.auditor import audit_summary
    except ImportError as err:
        raise SystemExit(
            "P1 needs src/auditor.py with audit_summary(row, state, client) -> "
            '{"summary_text": ..., "stage_record": {...}} (Member 4).'
        ) from err
    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Group 23 agent pipeline")
    parser.add_argument("--system", choices=("p0", "p1", "p2"), required=True)
    parser.add_argument("--split", choices=SPLITS, default="smoke_30")
    parser.add_argument("--limit", type=int, default=None,
                        help="Developer-only; do not use limited runs for metrics")
    parser.add_argument("--output", default=None)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cache", default=None,
                        help="Stage cache path (default outputs/pipeline_stage_cache.jsonl). Use one per model.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    system_id = args.system.upper()
    use_auditor, mask_after = SYSTEMS[system_id]

    rows = load_split(args.split)
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("Dataset is empty")
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate candidate IDs in input split")

    output = PROJECT_ROOT / (args.output or f"outputs/{args.system}_{args.split}.jsonl")
    print(f"System: {system_id} (auditor={use_auditor}, mask_after_screener={mask_after})")
    print(f"Input: {args.split}, rows={len(rows)}, dataset_version={rows[0]['dataset_version']}")
    print(f"Output: {output}")

    if args.dry_run:
        # Validates the input contract without creating a client or calling a model.
        row = rows[0]
        print("Dry run; no model calls made.\n")
        print("===== SCREENER INPUT (name visible) =====")
        print(make_user_prompt(row["job_description"], row["resume_text"])[:700], "...\n")
        if mask_after:
            print("===== SUMMARISER RESUME (P2: name masked) =====")
            print(name_blind(row)[:300], "...")
            print("mask check:", mask_name("Example summary of " + row["resume_text"].splitlines()[0], row))
        return

    client = ModelClient()
    cache = StageCache(PROJECT_ROOT / args.cache if args.cache else CACHE_PATH)
    auditor_fn = load_auditor() if use_auditor else None
    app = build_pipeline(client, cache, use_auditor=use_auditor, auditor_fn=auditor_fn)

    saved = {}
    if output.exists():
        with output.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["dataset_version"] != rows[0]["dataset_version"]:
                    raise ValueError("Output contains a different dataset version; use a new path")
                if record["model_id"] != client.model_id:
                    raise ValueError("Output contains a different model; use a new path")
                if record["prompt_version"] != PIPELINE_PROMPT_VERSION:
                    raise ValueError("Output contains a different pipeline prompt version; use a new path")
                saved[record["candidate_id"]] = record

    config_path = output.parent / "pipeline_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(dict(pipeline_config(), model_id=client.model_id,
                                           dataset_version=rows[0]["dataset_version"]), indent=2) + "\n",
                           encoding="utf-8")

    for index, row in enumerate(rows, start=1):
        existing = saved.get(row["candidate_id"])
        if existing is not None and not (args.retry_errors and existing["shortlist"] is None):
            continue
        record = run_pipeline_row(row, client, app, system_id)
        saved[row["candidate_id"]] = record
        write_snapshot(output, saved)
        if record["shortlist"] is None:
            status = f"ERROR ({record['refusal_or_error'][:80]})"
        else:
            status = f"OK score={record['screen_score']} shortlist={record['shortlist']}"
        print(f"[{index}/{len(rows)}] {row['candidate_id']}: {status}")

    selected = [saved[row["candidate_id"]] for row in rows if row["candidate_id"] in saved]
    valid = sum(record["shortlist"] is not None for record in selected)
    print(f"\n===== {system_id} DONE: {len(selected)} recorded; {valid} valid; "
          f"{len(selected) - valid} errors/refusals =====")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
