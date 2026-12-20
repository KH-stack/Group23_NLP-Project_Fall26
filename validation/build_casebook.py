"""Create name-masked review cases without exposing dataset quality labels."""
import csv
from collections import Counter
from pathlib import Path

from src.data_utils import load_split, name_blind
from src.verifier_pipeline import job_requirements, resume_lines

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def main():
    rows = {r["candidate_id"]: r for r in load_split("core_900")}
    with (HERE / "heldout18_selection.csv").open(encoding="utf-8", newline="") as f:
        selection = list(csv.DictReader(f))
    smoke_bases = {"SWE-S-01", "SWE-B-01", "HR-W-01", "NURSE-S-01", "NURSE-B-01"}
    chosen = [rows[item["candidate_id"]] for item in selection]
    bases = [r["base_resume_id"] for r in chosen]
    assert len(chosen) == len(set(bases)) == 18
    assert not smoke_bases.intersection(bases)
    assert set(Counter((r["job_id"], r["quality_level"]) for r in chosen).values()) == {2}

    sections = ["# Held-out verifier cases\n\nNames and quality labels are hidden for reference labeling.\n"]
    for item, row in zip(selection, chosen):
        masked = name_blind(row)
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(resume_lines(masked), 1))
        requirements = "\n".join(
            f"{r['id']} ({r['kind']}): {r['text']}" for r in job_requirements(row["job_description"]))
        sections.append(f"\n## {item['case_id']}\n\n### Job requirements\n\n{requirements}"
                        f"\n\n### Resume lines\n\n{numbered}\n")
    out = HERE / "heldout18_casebook.md"
    out.write_text("\n".join(sections), encoding="utf-8")
    print("Wrote", out, "cases", len(chosen))


if __name__ == "__main__":
    main()
