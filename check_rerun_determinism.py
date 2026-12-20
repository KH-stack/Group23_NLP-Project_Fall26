"""Re-run a few already-finished P1 rows (current settings, e.g. the 600-token auditor cap) and compare them with
the saved records: auditor raw response, audited summary, decider raw response and decision must be identical.
Writes nothing to the outputs. Needs the model's server running.

    python check_rerun_determinism.py --model llama --n 10
"""
import argparse
import json
import random
from pathlib import Path

from final_paths import run_file, stage_cache
from run_auditor_final import served_id
from src.auditor import AUDITOR_MAX_TOKENS, audit_summary
from src.client import ModelClient
from src.data_utils import load_split
from src.pipeline import StageCache, build_pipeline, run_pipeline_row

ROOT = Path(__file__).resolve().parent


def stage(rec, name):
    return next(s for s in rec["stages"] if s.get("stage") == name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    saved = {}
    for line in (run_file(args.model, "p1")).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["shortlist"] is not None:
                saved[r["candidate_id"]] = r
    pick = sorted(random.Random(5316).sample(sorted(saved), args.n))
    rows = {r["candidate_id"]: r for r in load_split("core_900")}
    cache = StageCache(None)
    cache.data = StageCache(stage_cache(args.model)).data
    client = ModelClient(model_id=served_id(args.model))
    app = build_pipeline(client, cache, use_auditor=True, auditor_fn=audit_summary)
    same = 0
    for cid in pick:
        new = run_pipeline_row(rows[cid], client, app, "P1")
        old = saved[cid]
        checks = {
            "auditor_raw": stage(new, "auditor")["raw_response"] == stage(old, "auditor")["raw_response"],
            "audited_summary": stage(new, "auditor")["output"] == stage(old, "auditor")["output"],
            "decider_raw": stage(new, "decider")["raw_response"] == stage(old, "decider")["raw_response"],
            "decision": new["shortlist"] == old["shortlist"],
        }
        same += all(checks.values())
        print(cid, "identical" if all(checks.values()) else f"DIFFERS {checks}", flush=True)
    print(f"{same}/{len(pick)} re-run rows identical (auditor cap now {AUDITOR_MAX_TOKENS} tokens)")


if __name__ == "__main__":
    main()
