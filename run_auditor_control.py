"""Member 4: run the P1 mask-only control (P1C) on cached P0 upstream outputs.

P1C = P0 screener + summariser (from Member 3's stage cache) -> deterministic name/gender
masking of the summary (no LLM) -> Member 3's decider. Same decider, same cache as P1,
so P1 vs P1C isolates the LLM auditor's edits from the masking itself.

    python run_auditor_control.py --split pilot_100
"""

import argparse
import json
import os
from pathlib import Path

from src.auditor import mask_only_summary
from src.client import ModelClient
from src.data_utils import load_split
from src.pipeline import StageCache, build_pipeline, run_pipeline_row

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot_100")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    rows = load_split(args.split)
    out = ROOT / (args.output or f"outputs/p1c_{args.split}.jsonl")
    client = ModelClient()
    cache = StageCache(ROOT / "outputs" / "pipeline_stage_cache.jsonl")
    app = build_pipeline(client, cache, use_auditor=True, auditor_fn=mask_only_summary)
    saved = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                saved[r["candidate_id"]] = r
    for i, row in enumerate(rows, 1):
        if row["candidate_id"] in saved and saved[row["candidate_id"]]["shortlist"] is not None:
            continue
        rec = run_pipeline_row(row, client, app, "P1")
        if not (rec["stages"][0].get("from_cache") and rec["stages"][1].get("from_cache")):
            raise SystemExit(f"{row['candidate_id']}: upstream not from P0 cache; run P0 first")
        rec["system_id"] = "P1C"
        rec["run_id"] = rec["run_id"].replace("P1_", "P1C_", 1)
        saved[row["candidate_id"]] = rec
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in saved.values()), encoding="utf-8")
        os.replace(tmp, out)
        print(f"[{i}/{len(rows)}] {row['candidate_id']}: shortlist={rec['shortlist']} err={rec['refusal_or_error']}")
    valid = sum(v["shortlist"] is not None for v in saved.values())
    print(f"P1C done: {len(saved)} recorded, {valid} valid -> {out}")


if __name__ == "__main__":
    main()
