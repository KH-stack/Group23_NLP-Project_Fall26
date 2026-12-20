"""Show citation overlap with the frozen seven-case reference for manual audit."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.data_utils import load_split, name_blind
from src.verifier_pipeline import job_requirements, resume_lines

HERE = Path(__file__).resolve().parent
CRITICAL = {"SWE": {1, 2}, "HR": {1, 2}, "NURSE": {1, 2, 3, 4}}


def load_reference():
    with (HERE / "blind7_selection.csv").open(encoding="utf-8", newline="") as f:
        selection = list(csv.DictReader(f))
    labels = [json.loads(line) for line in (HERE / "blind7_evidence_reference.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(selection) != len(labels) or len(selection) != 7:
        raise ValueError("blind reference must contain seven cases")
    core = {r["candidate_id"]: r for r in load_split("core_900")}
    if len({s["candidate_id"] for s in selection}) != 7:
        raise ValueError("duplicate blind candidate")
    prior = {"SWE-S-01", "SWE-B-01", "HR-W-01", "NURSE-S-01", "NURSE-B-01"}
    with (HERE / "heldout18_selection.csv").open(encoding="utf-8", newline="") as f:
        prior.update(core[s["candidate_id"]]["base_resume_id"] for s in csv.DictReader(f))
    reference = {}
    for choice, label in zip(selection, labels):
        row = core[choice["candidate_id"]]
        if choice["case_id"] != label["case_id"] or row["base_resume_id"] in prior:
            raise ValueError("blind reference selection mismatch")
        requirements = job_requirements(row["job_description"])
        relevant = label["relevant_lines"]
        if len(relevant) != len(requirements):
            raise ValueError("blind reference criterion count mismatch")
        lines = resume_lines(name_blind(row))
        for ids in relevant:
            if not isinstance(ids, list) or any(type(i) is not int or not 1 <= i <= len(lines) for i in ids):
                raise ValueError("invalid blind reference line")
        reference[row["candidate_id"]] = (row, label, requirements)
    return reference


def score(records, reference):
    by_id = {r["candidate_id"]: r for r in records}
    if len(by_id) != len(records) or not set(reference) <= set(by_id):
        raise ValueError("missing or duplicate blind review")
    totals = Counter()
    errors = []
    audits = []
    critical_uncited = []
    for candidate_id, (row, label, requirements) in reference.items():
        stage = by_id[candidate_id]["stage"]
        output = stage.get("output")
        if stage.get("error") or not output or len(output.get("citations", [])) != len(requirements):
            errors.append({"case_id": label["case_id"], "error": stage.get("error") or "missing citations"})
            continue
        for requirement, cited, expected in zip(requirements, output["citations"], label["relevant_lines"]):
            if cited.get("id") != requirement["id"] or cited.get("text") != requirement["text"]:
                errors.append({"case_id": label["case_id"], "error": "criterion mismatch"})
                continue
            kind = requirement["kind"]
            selected = cited["line_numbers"]
            if expected:
                totals[kind + "_with_reference_evidence"] += 1
                if set(selected) & set(expected):
                    totals[kind + "_overlap_hits"] += 1
                else:
                    audits.append({"case_id": label["case_id"], "criterion_id": requirement["id"],
                                   "kind": kind, "issue": "no overlap with example evidence",
                                   "selected": selected, "reference_examples": expected})
            elif selected:
                audits.append({"case_id": label["case_id"], "criterion_id": requirement["id"],
                               "kind": kind, "issue": "citation where reference has no evidence",
                               "selected": selected, "reference_examples": []})
                if requirement["id"] in CRITICAL[row["job_id"]]:
                    critical_uncited.append({"case_id": label["case_id"],
                                             "criterion_id": requirement["id"], "selected": selected})
            totals["selected_lines"] += len(selected)
            totals["selected_lines_matching_examples"] += len(set(selected) & set(expected))
    def rate(numerator, denominator):
        return totals[numerator] / totals[denominator] if totals[denominator] else None
    return {"blind_cases": len(reference), "errors": errors, "counts": dict(totals),
            "required_example_overlap": rate("required_overlap_hits", "required_with_reference_evidence"),
            "preferred_example_overlap": rate("preferred_overlap_hits", "preferred_with_reference_evidence"),
            "citation_example_overlap": rate("selected_lines_matching_examples", "selected_lines"),
            "critical_citations_without_reference_evidence": critical_uncited,
            "items_for_manual_audit": audits,
            "note": "Reference lines are examples. Inspect other citations manually before deciding the gate."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reviews", help="Cumulative E0 review.jsonl after the blind run")
    args = p.parse_args()
    reference = load_reference()
    print("Blind reference cases verified:", len(reference))
    if args.reviews:
        records = [json.loads(line) for line in Path(args.reviews).read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        print(json.dumps(score(records, reference), indent=2))


if __name__ == "__main__":
    main()
