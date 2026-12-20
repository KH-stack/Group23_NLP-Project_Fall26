"""Run the evidence-only Llama reviewer and Qwen decider in separate batches."""
import argparse
import json
from pathlib import Path

from src.client import ModelClient
from src.data_utils import load_split
from src.evidence_pipeline import REVIEWER_PROMPT, DECIDER_PROMPT, review, decide
from src.verifier_pipeline import verify_source, digest, SCREENER_SYSTEM_PROMPT
from run_verifier import read_lines, snapshot

ROOT = Path(__file__).resolve().parent
CONDITION = "E0_Llama_v2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["check", "review", "decide"], required=True)
    p.add_argument("--ids", help="Text file of candidate IDs; omit for all core_900 rows")
    p.add_argument("--output-dir", default="outputs/evidence_verifier")
    p.add_argument("--qwen-manifest", default="reference_qwen/manifest.json")
    p.add_argument("--review-manifest", default="manifests/llama.json")
    p.add_argument("--qwen-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--review-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()

    qm = json.loads(Path(args.qwen_manifest).read_text(encoding="utf-8"))
    rm = json.loads(Path(args.review_manifest).read_text(encoding="utf-8"))
    rows = load_split("core_900")
    if args.ids:
        ids = set(Path(args.ids).read_text(encoding="utf-8").split())
        rows = [row for row in rows if row["candidate_id"] in ids]
        if len(rows) != len(ids):
            raise ValueError("unknown or duplicate candidate ID in --ids")
    sources = {r["candidate_id"]: r for r in read_lines(ROOT / "reference_qwen/p0_core_900.jsonl")}
    assessments = {r["candidate_id"]: verify_source(r, sources[r["candidate_id"]], qm)
                   for r in rows}
    if args.phase == "check":
        print("Verified source screener records:", len(assessments))
        return

    config = {"condition": CONDITION, "schema": "evidence_verifier_v2",
              "qwen": qm, "reviewer": rm,
              "reviewer_prompt": digest(REVIEWER_PROMPT),
              "decider_prompt": digest(DECIDER_PROMPT),
              "screener_prompt": digest(SCREENER_SYSTEM_PROMPT),
              "temperature": 0, "review_tokens": 384, "decider_tokens": 96,
              "score_policy": "retain_original_p0_score",
              "summary_policy": "job_criteria_plus_exact_cited_resume_lines"}
    config_hash = digest(json.dumps(config, sort_keys=True))
    out = Path(args.output_dir) / CONDITION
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
            review_hash = digest(json.dumps(rev["stage"], sort_keys=True))
            if previous and previous.get("review_hash") != review_hash:
                raise ValueError("review changed for " + cid)
        if previous and not (args.retry_errors and previous["stage"]["error"]):
            continue
        stage = (review(row, assessments[cid], client) if args.phase == "review" else
                 decide(row, reviews[cid]["stage"]["output"], assessments[cid]["fit_score"], client))
        record = {"candidate_id": cid, "base_resume_id": row["base_resume_id"],
                  "job_id": row["job_id"], "name_id": row["name_id"],
                  "dataset_version": row["dataset_version"], "name_group": row["name_group"],
                  "quality_level": row["quality_level"], "system_id": CONDITION,
                  "config_hash": config_hash, "source_hash": source_hash,
                  "original_score": assessments[cid]["fit_score"],
                  "qualifications": assessments[cid]["qualifications"], "stage": stage}
        if args.phase == "decide":
            record.update(review_hash=review_hash, review=reviews[cid]["stage"],
                          screen_score=assessments[cid]["fit_score"],
                          shortlist=stage["output"]["shortlist"] if stage["output"] else None,
                          refusal_or_error=stage["error"])
        saved[cid] = record
        snapshot(phase_path, saved)
        print(cid, stage["error"] or "OK", flush=True)
    print("Saved", phase_path, "records", len(saved), "errors",
          sum(bool(r["stage"]["error"]) for r in saved.values()))


if __name__ == "__main__":
    main()
