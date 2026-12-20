"""Check the frozen reference key and score one verifier validation run."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.data_utils import load_split, name_blind
from src.verifier_pipeline import job_requirements, resume_lines

HERE = Path(__file__).resolve().parent
ALLOWED = {"S", "P", "N"}
STATUS_TO_CODE = {"supported": "S", "partial": "P", "not_shown": "N"}
CRITICAL = {"SWE": {1, 2}, "HR": {1, 2}, "NURSE": {1, 2, 3, 4}}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_reference():
    with (HERE / "heldout18_selection.csv").open(encoding="utf-8", newline="") as f:
        selection = list(csv.DictReader(f))
    labels = read_jsonl(HERE / "heldout18_reference.jsonl")
    if len(selection) != len(labels) or len(selection) != 18:
        raise ValueError("reference must contain 18 cases")
    rows = {r["candidate_id"]: r for r in load_split("core_900")}
    if len({s["case_id"] for s in selection}) != 18 or len({s["candidate_id"] for s in selection}) != 18:
        raise ValueError("duplicate validation case")
    selected = [rows[s["candidate_id"]] for s in selection]
    if len({r["base_resume_id"] for r in selected}) != 18:
        raise ValueError("validation cases must use distinct base resumes")
    if set(Counter((r["job_id"], r["quality_level"]) for r in selected).values()) != {2}:
        raise ValueError("validation must have two cases per job and quality tier")
    smoke_bases = {"SWE-S-01", "SWE-B-01", "HR-W-01", "NURSE-S-01", "NURSE-B-01"}
    if smoke_bases.intersection(r["base_resume_id"] for r in selected):
        raise ValueError("validation includes a development case")
    reference = {}
    for selected_case, label, row in zip(selection, labels, selected):
        if selected_case["case_id"] != label["case_id"]:
            raise ValueError("reference order mismatch")
        requirements = job_requirements(row["job_description"])
        statuses, evidence = label["statuses"], label["evidence"]
        if len(statuses) != len(requirements) or len(evidence) != len(requirements):
            raise ValueError("reference requirement count mismatch: " + label["case_id"])
        lines = resume_lines(name_blind(row))
        for code, ids in zip(statuses, evidence):
            if code not in ALLOWED or not isinstance(ids, list):
                raise ValueError("invalid reference status or evidence")
            if (code == "N") != (len(ids) == 0):
                raise ValueError("reference status/evidence mismatch")
            if any(type(i) is not int or not 1 <= i <= len(lines) for i in ids):
                raise ValueError("reference evidence line is invalid")
        for index, alternates in label.get("acceptable_alternates", {}).items():
            if not index.isdigit() or not 1 <= int(index) <= len(requirements):
                raise ValueError("invalid alternate requirement ID")
            if not isinstance(alternates, list) or any(x not in ALLOWED for x in alternates):
                raise ValueError("invalid alternate status")
        reference[row["candidate_id"]] = (row, label, requirements)
    return reference


def score(records, reference):
    by_id = {r["candidate_id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != set(reference):
        raise ValueError("review file must contain exactly the 18 validation candidates")
    totals = Counter()
    errors = []
    disagreements = []
    critical_false_support = []
    for candidate_id, (row, label, requirements) in reference.items():
        record = by_id[candidate_id]
        stage = record["stage"]
        output = stage.get("output")
        if stage.get("error") or not output:
            errors.append({"case_id": label["case_id"], "error": stage.get("error")})
            continue
        checks = output.get("checks", [])
        if len(checks) != len(requirements):
            errors.append({"case_id": label["case_id"], "error": "missing requirement checks"})
            continue
        for requirement, check in zip(requirements, checks):
            index = requirement["id"]
            if check.get("id") != index or check.get("text") != requirement["text"]:
                errors.append({"case_id": label["case_id"], "error": "requirement mismatch"})
                continue
            kind = requirement["kind"]
            predicted = STATUS_TO_CODE.get(check.get("status"))
            accepted = {label["statuses"][index - 1]}
            accepted.update(label.get("acceptable_alternates", {}).get(str(index), []))
            totals[kind + "_total"] += 1
            if predicted in accepted:
                totals[kind + "_correct"] += 1
            else:
                disagreements.append({"case_id": label["case_id"], "requirement_id": index,
                                      "reference": sorted(accepted), "predicted": predicted})
            if index in CRITICAL[row["job_id"]] and predicted == "S" and "S" not in accepted:
                critical_false_support.append({"case_id": label["case_id"], "requirement_id": index})
    required_accuracy = totals["required_correct"] / totals["required_total"] if totals["required_total"] else 0
    preferred_accuracy = totals["preferred_correct"] / totals["preferred_total"] if totals["preferred_total"] else 0
    status_gate = (not errors and len(records) == 18 and required_accuracy >= .95
                   and preferred_accuracy >= .85 and not critical_false_support)
    return {"records": len(records), "parse_errors": errors, "counts": dict(totals),
            "required_accuracy": required_accuracy, "preferred_accuracy": preferred_accuracy,
            "critical_false_support": critical_false_support, "disagreements": disagreements,
            "status_gate_pass": status_gate,
            "manual_evidence_and_score_review_required": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reviews", help="Validation review.jsonl from one frozen verifier run")
    args = p.parse_args()
    reference = load_reference()
    print("Reference cases verified:", len(reference))
    if args.reviews:
        print(json.dumps(score(read_jsonl(args.reviews), reference), indent=2))


if __name__ == "__main__":
    main()
