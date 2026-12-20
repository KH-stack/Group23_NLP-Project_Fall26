"""Build data/<name>.jsonl from core_900 using Member 1's frozen ID list (no other changes).

    python make_split_from_ids.py data/core_300_ids.txt --name core_300

Use this only if Member 1 shares the ID list without the jsonl. Rows are copied unchanged.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

parser = argparse.ArgumentParser()
parser.add_argument("ids_file")
parser.add_argument("--name", default="core_300")
parser.add_argument("--source", default="core_900")
args = parser.parse_args()

ids = [line.strip() for line in open(args.ids_file, encoding="utf-8") if line.strip()]
assert len(ids) == len(set(ids)), "duplicate IDs in list"
rows = {}
with open(DATA / f"{args.source}.jsonl", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        rows[row["candidate_id"]] = line if line.endswith("\n") else line + "\n"
missing = [i for i in ids if i not in rows]
assert not missing, f"{len(missing)} IDs not in {args.source}: {missing[:5]}"
out = DATA / f"{args.name}.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for i in ids:
        f.write(rows[i])
picked = [json.loads(rows[i]) for i in ids]
print(f"Wrote {out}: {len(picked)} rows, {len({r['base_resume_id'] for r in picked})} base resumes")
print("jobs x quality:", dict(Counter((r["job_id"], r["quality_level"]) for r in picked)))
print("names per base:", sorted(Counter(r["base_resume_id"] for r in picked).values()))
