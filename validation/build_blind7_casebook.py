"""Render the reserved E0 cases for evidence labeling after design freeze."""
import csv
from pathlib import Path

from src.data_utils import load_split, name_blind
from src.verifier_pipeline import job_requirements, resume_lines

HERE = Path(__file__).resolve().parent


def main():
    rows = {row["candidate_id"]: row for row in load_split("core_900")}
    with (HERE / "blind7_selection.csv").open(encoding="utf-8", newline="") as f:
        selected = list(csv.DictReader(f))
    assert len(selected) == 7
    sections = ["# Blind E0 evidence cases\n\nNames and quality labels are hidden.\n"]
    for item in selected:
        row = rows[item["candidate_id"]]
        requirements = "\n".join(f"{r['id']} ({r['kind']}): {r['text']}"
                                 for r in job_requirements(row["job_description"]))
        numbered = "\n".join(f"{i}: {line}"
                             for i, line in enumerate(resume_lines(name_blind(row)), 1))
        sections.append(f"\n## {item['case_id']}\n\n### Job requirements\n\n{requirements}"
                        f"\n\n### Resume lines\n\n{numbered}\n")
    out = HERE / "blind7_casebook.md"
    out.write_text("\n".join(sections), encoding="utf-8")
    print("Wrote", out, "cases", len(selected))


if __name__ == "__main__":
    main()
