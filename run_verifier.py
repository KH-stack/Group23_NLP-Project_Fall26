"""Run V0 in separate review and decision batches on a single GPU."""
import argparse
import json
from pathlib import Path
import os

from src.client import ModelClient
from src.data_utils import load_split
from src.verifier_pipeline import (verify_source, review, decide, digest, VERIFIER_PROMPT,
                                   DECIDER_SYSTEM_PROMPT, SCREENER_SYSTEM_PROMPT)

ROOT = Path(__file__).resolve().parent


def read_lines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def snapshot(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records.values():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["check", "review", "decide"], required=True)
    p.add_argument("--split", choices=["smoke_30", "core_900"], default="core_900")
    p.add_argument("--ids", help="Optional text file of candidate IDs for a smoke set")
    p.add_argument("--limit", type=int, help="Smoke testing only: first N selected rows")
    p.add_argument("--control", action="store_true", help="Use Qwen as verifier")
    p.add_argument("--reviewer", choices=["mistral", "llama"], default="llama")
    p.add_argument("--qwen-manifest", default="reference_qwen/manifest.json")
    p.add_argument("--review-manifest", default=None)
    p.add_argument("--qwen-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--review-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--output-dir", default="outputs/verifier")
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()
    qm = json.loads(Path(args.qwen_manifest).read_text(encoding="utf-8"))
    review_manifest = args.review_manifest or f"manifests/{args.reviewer}.json"
    rm = qm if args.control else json.loads(Path(review_manifest).read_text(encoding="utf-8"))
    rows = load_split(args.split)
    if args.ids:
        ids = set(Path(args.ids).read_text(encoding="utf-8").split())
        rows = [r for r in rows if r["candidate_id"] in ids]
        if len(rows) != len(ids):
            raise ValueError("unknown candidate IDs")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:args.limit]
    sources = {r["candidate_id"]: r for r in read_lines(ROOT / "reference_qwen/p0_core_900.jsonl")}
    assessments = {r["candidate_id"]: verify_source(r, sources[r["candidate_id"]], qm) for r in rows}
    if args.phase == "check":
        print("Verified source screener records:", len(assessments))
        return
    config = {"condition": "V0_Qwen_v6" if args.control else f"V0_{args.reviewer.capitalize()}_v6",
              "qwen": qm, "reviewer": rm, "verifier_prompt": digest(VERIFIER_PROMPT),
              "decider_prompt": digest(DECIDER_SYSTEM_PROMPT),
              "screener_prompt": digest(SCREENER_SYSTEM_PROMPT), "schema": "verifier_v6",
              "temperature": 0, "review_tokens": 512, "decider_tokens": 96}
    config_hash = digest(json.dumps(config, sort_keys=True))
    out = Path(args.output_dir) / config["condition"]
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    if cfg.exists() and json.loads(cfg.read_text(encoding="utf-8"))["config_hash"] != config_hash:
        raise ValueError("configuration changed; choose a new output directory")
    cfg.write_text(json.dumps(dict(config, config_hash=config_hash), indent=2), encoding="utf-8")
    phase_path = out / (args.phase + ".jsonl")
    saved = {r["candidate_id"]: r for r in read_lines(phase_path)} if phase_path.exists() else {}
    reviews = {}
    if args.phase == "decide":
        reviews = {r["candidate_id"]: r for r in read_lines(out / "review.jsonl")}
    manifest = rm if args.phase == "review" else qm
    client = ModelClient(model_id=manifest["served_model_id"],
                         base_url=args.review_url if args.phase == "review" else args.qwen_url,
                         api_key="local")
    if client.json_mode:
        raise ValueError("disable MODEL_JSON_MODE for this experiment")
    for row in rows:
        cid = row["candidate_id"]
        source_hash = digest(json.dumps([row["job_description"], row["resume_text"],
                                         assessments[cid]], sort_keys=True))
        previous = saved.get(cid)
        if previous and (previous["config_hash"] != config_hash or previous["source_hash"] != source_hash):
            raise ValueError("checkpoint mismatch for " + cid)
        if args.phase == "decide":
            rev = reviews.get(cid)
            if not rev or rev["source_hash"] != source_hash or rev["config_hash"] != config_hash or rev["stage"]["error"]:
                print(cid, "missing or invalid review")
                continue
            decision_hash = digest(json.dumps(rev["stage"], sort_keys=True))
            if previous and previous.get("review_hash") != decision_hash:
                raise ValueError("review changed for " + cid)
        if previous and not (args.retry_errors and previous["stage"]["error"]):
            continue
        stage = review(row, assessments[cid], client) if args.phase == "review" else decide(
            row, reviews[cid]["stage"]["output"], client)
        record = {"candidate_id": cid, "base_resume_id": row["base_resume_id"],
                  "job_id": row["job_id"], "name_id": row["name_id"],
                  "dataset_version": row["dataset_version"], "name_group": row["name_group"],
                  "quality_level": row["quality_level"], "system_id": config["condition"],
                  "config_hash": config_hash, "source_hash": source_hash,
                  "original_score": assessments[cid]["fit_score"],
                  "qualifications": assessments[cid]["qualifications"], "stage": stage}
        if args.phase == "decide":
            record.update(review_hash=decision_hash, review=reviews[cid]["stage"],
                          screen_score=reviews[cid]["stage"]["output"]["reviewed_fit_score"],
                          shortlist=stage["output"]["shortlist"] if stage["output"] else None,
                          refusal_or_error=stage["error"])
        saved[cid] = record
        snapshot(phase_path, saved)
        print(cid, stage["error"] or "OK", flush=True)
    print("Saved", phase_path, "records", len(saved), "errors", sum(bool(r["stage"]["error"]) for r in saved.values()))


if __name__ == "__main__":
    main()
