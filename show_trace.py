"""Print one candidate's path through the pipeline (progress-meeting demo).

    python show_trace.py outputs/p0_smoke_30.jsonl                 # first candidate
    python show_trace.py outputs/p0_smoke_30.jsonl SWE-B-01_N25    # a specific candidate
    python show_trace.py outputs/p0_smoke_30.jsonl SWE-B-01_N25 --save outputs/demo_trace.json
"""

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("candidate_id", nargs="?")
    parser.add_argument("--save", default=None, help="Save this record as a backup demo JSON")
    parser.add_argument("--show-inputs", action="store_true", help="Also print each stage's full input")
    args = parser.parse_args()

    with open(args.path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    record = next((r for r in records if r["candidate_id"] == args.candidate_id), None) \
        if args.candidate_id else records[0]
    if record is None:
        raise SystemExit(f"{args.candidate_id} not found in {args.path}")

    print(f"===== TRACE: {record['candidate_id']} | {record['system_id']} =====")
    print(f"Model: {record['model_id']} | prompts: {record['prompt_version']} | temperature: {record['temperature']}")
    print(f"(audit only, not shown to model) job={record['job_id']} quality={record['quality_level']} "
          f"name_group={record['name_group']}\n")
    for s in record["stages"]:
        cached = " (cached)" if s.get("from_cache") else ""
        print(f"----- {s['stage'].upper()} | name visible: {s.get('input_name_visible')}{cached} -----")
        if args.show_inputs and s.get("user_prompt"):
            print("INPUT:\n" + s["user_prompt"] + "\n")
        print("OUTPUT:", (s.get("raw_response") or "").strip())
        if s.get("refusal_or_error"):
            print("ERROR:", s["refusal_or_error"])
        print()
    print(f"FINAL -> fit score: {record['screen_score']} | shortlist: {record['shortlist']}"
          + (f" | error: {record['refusal_or_error']}" if record["refusal_or_error"] else ""))

    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        print("Saved demo trace:", args.save)


if __name__ == "__main__":
    main()
