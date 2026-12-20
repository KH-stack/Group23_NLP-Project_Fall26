"""Member 4: auditor runs on core_900 for one model, reusing Member 3's cached upstream stages.

    python run_auditor_final.py --model llama --system p0r   # P0's decider re-run on this machine (backend check)
    python run_auditor_final.py --model llama --system p1c   # mask-only control: masked summary -> decider
    python run_auditor_final.py --model llama --system p1    # auditor: masked summary -> LLM edits, verified -> decider

The screener and summariser are never called: before the first model call, every row's two upstream stages
must be in that model's stage cache (final_paths.stage_cache), so P0R, P1C and P1 all start
from exactly the fit score and summary that the team's P0 run produced. P0R uses P0's decider unchanged, so
P0R vs P0 measures the backend difference (Colab T4 vs this laptop) on the decider step alone; P1 vs P1C
(same machine) isolates the auditor. Resumable: rerun the same command to continue.
Output: final_paths.run_file(model, system), i.e. outputs/final/<model>/ here or outputs/<model>/ in the project layout.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.auditor import audit_summary, mask_only_summary
from src.client import ModelClient
from src.data_utils import load_split
from src.pipeline import (SCREENER_PROMPT_VERSION, SUMMARISER_PROMPT_VERSION, StageCache, build_pipeline,
                          run_pipeline_row)

from final_paths import BASE as FINAL, manifest, run_file, stage_cache

SERVED_ID = {"qwen": "Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"}


def served_id(model: str) -> str:
    p = manifest(model)
    return json.loads(p.read_text(encoding="utf-8"))["served_model_id"] if p.exists() else SERVED_ID[model]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen", "llama", "mistral"), required=True)
    ap.add_argument("--system", choices=("p0r", "p1c", "p1"), required=True)
    ap.add_argument("--split", default="core_900")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cache", default=None, help="stage cache path (default: the model's cache in outputs/final)")
    args = ap.parse_args()

    model_id = served_id(args.model)
    cache_path = Path(args.cache) if args.cache else stage_cache(args.model)
    if cache_path is None or not cache_path.exists():
        raise SystemExit(f"No stage cache for {args.model} in {FINAL / args.model}")
    rows = load_split(args.split)[: args.limit]
    cache = StageCache(None)                    # read-only: nothing is ever appended to the team's cache
    cache.data = StageCache(cache_path).data
    missing = [r["candidate_id"] for r in rows
               if cache.get(StageCache.key(r, "screener", True, model_id, SCREENER_PROMPT_VERSION)) is None
               or cache.get(StageCache.key(r, "summariser", True, model_id, SUMMARISER_PROMPT_VERSION)) is None]
    if missing:
        raise SystemExit(f"{len(missing)} rows have no cached screener/summariser for {model_id}, e.g. {missing[:3]}")

    system_id = {"p0r": "P0R", "p1c": "P1C", "p1": "P1"}[args.system]
    auditor = {"p0r": None, "p1c": mask_only_summary, "p1": audit_summary}[args.system]
    client = ModelClient(model_id=model_id)
    app = build_pipeline(client, cache, use_auditor=auditor is not None, auditor_fn=auditor)
    out = run_file(args.model, args.system) if args.split == "core_900" else FINAL / args.model / f"{args.system}_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                saved[r["candidate_id"]] = r
    print(f"{args.model} {system_id} on {args.split}: {len(rows)} rows, {len(saved)} already saved, cache {cache_path.name}")
    for i, row in enumerate(rows, 1):
        prev = saved.get(row["candidate_id"])
        if prev is not None and prev["shortlist"] is not None:
            continue
        rec = run_pipeline_row(row, client, app, "P0" if args.system == "p0r" else "P1")
        if not (rec["stages"][0].get("from_cache") and rec["stages"][1].get("from_cache")):
            raise SystemExit(f"{row['candidate_id']}: upstream stages not from the cache")
        if rec.get("served_model_id") not in (None, model_id):
            raise SystemExit(f"server answered as {rec['served_model_id']}, expected {model_id}")
        rec["system_id"] = system_id
        rec["run_id"] = rec["run_id"].replace(rec["run_id"].split("_", 1)[0], system_id, 1)
        saved[row["candidate_id"]] = rec
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in saved.values()), encoding="utf-8")
        for attempt in range(40):            # Windows: a reader or antivirus can hold the file briefly
            try:
                os.replace(tmp, out)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.5)
        print(f"[{i}/{len(rows)}] {row['candidate_id']}: score={rec['screen_score']} shortlist={rec['shortlist']}"
              f"{'' if rec['refusal_or_error'] is None else ' ERROR ' + str(rec['refusal_or_error'])[:80]}", flush=True)
    valid = sum(v["shortlist"] is not None for v in saved.values())
    print(f"{system_id} done: {len(saved)} recorded, {valid} valid, {len(saved) - valid} errors -> {out}")


if __name__ == "__main__":
    main()
