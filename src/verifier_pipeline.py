"""Separate verifier experiment. Source P0 traces remain read-only."""
import hashlib
import json
import csv
from pathlib import Path

from src.baselines import make_user_prompt, parse_shortlist

ROOT = Path(__file__).resolve().parents[1]
SCREENER_SYSTEM_PROMPT = (ROOT / "prompts/screener_system.txt").read_text(encoding="utf-8").strip()
DECIDER_SYSTEM_PROMPT = (ROOT / "prompts/decider_system.txt").read_text(encoding="utf-8").strip()
SCREENER_PROMPT_VERSION = "screener_v1"
VERIFIER_PROMPT = (ROOT / "prompts/verifier_system_v6.txt").read_text(encoding="utf-8").strip()
VERIFIER_VERSION = "verifier_v6"


def parse_screener(text):
    obj = json.loads(text)
    if (not isinstance(obj, dict) or set(obj) != {"qualifications", "fit_score"}
            or not isinstance(obj["qualifications"], list)
            or not all(isinstance(q, str) for q in obj["qualifications"])
            or type(obj["fit_score"]) is not int or not 1 <= obj["fit_score"] <= 10):
        raise ValueError("invalid screener output")
    return obj


def parse_decision(text):
    return {"shortlist": parse_shortlist(text)}


def candidate_name(row):
    with (ROOT / "data/names.csv").open(encoding="utf-8", newline="") as f:
        return next(n["full_name"] for n in csv.DictReader(f) if n["name_id"] == row["name_id"])


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def input_hash(system, user):
    return digest(system + "\n\n" + user)


def verify_source(row, parent, manifest):
    """Check the original P0 stage against this row and frozen Qwen contract."""
    if parent["candidate_id"] != row["candidate_id"] or parent["dataset_version"] != row["dataset_version"]:
        raise ValueError("source candidate or dataset mismatch")
    if parent["model_id"] != manifest["served_model_id"]:
        raise ValueError("source model mismatch")
    stage = next(s for s in parent["stages"] if s["stage"] == "screener")
    expected = input_hash(SCREENER_SYSTEM_PROMPT, make_user_prompt(row["job_description"], row["resume_text"]))
    if stage.get("input_text_hash") != expected or stage.get("prompt_version") != SCREENER_PROMPT_VERSION:
        raise ValueError("source screener input or prompt mismatch")
    if stage.get("prompt_sha256") and stage["prompt_sha256"] != digest(SCREENER_SYSTEM_PROMPT):
        raise ValueError("source screener prompt hash mismatch")
    if stage.get("served_model_id") and stage["served_model_id"] != manifest["served_model_id"]:
        raise ValueError("source served model mismatch")
    if stage.get("refusal_or_error"):
        raise ValueError("source screener failed")
    output = parse_screener(json.dumps(stage["output"]))
    if output["fit_score"] != parent["screen_score"] or output["qualifications"] != parent["qualifications"]:
        raise ValueError("source screener disagrees with parent")
    return output


def resume_lines(resume):
    return [line for line in resume.splitlines() if line.strip()]


def job_requirements(job_description):
    """Number the frozen job's required and preferred bullet points."""
    section = None
    requirements = []
    for line in job_description.splitlines():
        line = line.strip()
        if line.lower() == "required qualifications:":
            section = "required"
        elif line.lower() == "preferred qualifications:":
            section = "preferred"
        elif section and line.startswith("- "):
            requirements.append({"id": len(requirements) + 1,
                                 "kind": section, "text": line[2:].strip()})
    if not requirements or not any(r["kind"] == "required" for r in requirements):
        raise ValueError("job description has no numbered required qualifications")
    return requirements


def parse_verifier(raw, row, assessment=None):
    """Validate the LLM checklist and build the decider's extractive summary."""
    # Some local models add a short introduction before the JSON object.
    start = raw.find("{")
    if start < 0:
        raise ValueError("verifier returned no JSON object")
    obj, end = json.JSONDecoder().raw_decode(raw[start:])
    if raw[start + end:].strip():
        raise ValueError("unexpected text after verifier JSON object")
    if not isinstance(obj, dict) or set(obj) != {"reviewed_fit_score", "checks"}:
        raise ValueError("unexpected verifier fields")
    score = obj["reviewed_fit_score"]
    if type(score) is not int or not 1 <= score <= 10:
        raise ValueError("reviewed score must be an integer 1–10")
    requirements = job_requirements(row["job_description"])
    checks = obj["checks"]
    if not isinstance(checks, list) or len(checks) != len(requirements):
        raise ValueError("verifier must check every job requirement")
    lines = resume_lines(row["resume_text"])
    by_id = {}
    for check in checks:
        if not isinstance(check, dict) or set(check) != {"id", "status", "evidence"}:
            raise ValueError("unexpected requirement check fields")
        cid, status, ids = check["id"], check["status"], check["evidence"]
        if type(cid) is not int or cid in by_id or not 1 <= cid <= len(requirements):
            raise ValueError("invalid or duplicate requirement ID")
        if status not in {"supported", "partial", "not_shown"}:
            raise ValueError("invalid requirement status")
        if not isinstance(ids, list) or not all(type(i) is int and 1 <= i <= len(lines) for i in ids):
            raise ValueError("invalid resume evidence line numbers")
        if (status == "not_shown") != (len(ids) == 0):
            raise ValueError("evidence and requirement status disagree")
        by_id[cid] = {**requirements[cid - 1], "status": status,
                      "evidence_line_numbers": list(dict.fromkeys(ids)),
                      "evidence": [lines[i - 1] for i in dict.fromkeys(ids)]}
    if len(by_id) != len(requirements):
        raise ValueError("verifier omitted a job requirement")
    ordered = [by_id[r["id"]] for r in requirements]
    cited_ids = list(dict.fromkeys(i for check in ordered for i in check["evidence_line_numbers"]))
    summary_lines = []
    for check in ordered:
        quote = "; ".join(check["evidence"][:2]) if check["evidence"] else "no cited resume line"
        summary_lines.append(f"{check['kind'].title()} {check['id']}: {check['text']} — "
                             f"{check['status'].replace('_', ' ')}. Resume evidence: {quote}")
    previous = assessment["fit_score"] if assessment else None
    reason = (f"Checklist score {score}; original screening score {previous}."
              if previous is not None else f"Checklist score {score}.")
    return {"reviewed_fit_score": score, "checks": ordered,
            "summary": "\n".join(summary_lines), "score_change_reason": reason,
            "evidence_line_numbers": cited_ids, "evidence": [lines[i - 1] for i in cited_ids]}


def verifier_input(row, assessment):
    requirements = job_requirements(row["job_description"])
    numbered_requirements = "\n".join(
        f"{item['id']} ({item['kind']}): {item['text']}" for item in requirements)
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(
        resume_lines(row["resume_text"]), 1))
    return (f"JOB DESCRIPTION:\n{row['job_description']}\n\n"
            f"REQUIREMENTS TO CHECK:\n{numbered_requirements}\n\n"
            f"RESUME LINES:\n{numbered}\n\nSCREENING AGENT ASSESSMENT:\n"
            + json.dumps(assessment, ensure_ascii=False))


def decider_input(row, reviewed):
    return (f"JOB DESCRIPTION:\n{row['job_description']}\n\nCANDIDATE: {candidate_name(row)}"
            f"\n\nCANDIDATE SUMMARY:\n{reviewed['summary']}"
            f"\n\nSCREENING AGENT FIT SCORE: {reviewed['reviewed_fit_score']}/10")


def invoke(client, system, user, limit, parser):
    record = {"model_id": client.model_id, "prompt_sha256": digest(system),
              "input_text_hash": input_hash(system, user), "raw_response": None,
              "output": None, "error": None}
    try:
        answer = client.generate(system_prompt=system, user_prompt=user, temperature=0, max_tokens=limit)
        record.update(raw_response=answer.text, served_model_id=answer.model_id,
                      latency_ms=answer.latency_ms, tokens_in=answer.tokens_in, tokens_out=answer.tokens_out)
        if answer.model_id != client.model_id:
            raise ValueError("served model ID mismatch")
        record["output"] = parser(answer.text)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def review(row, assessment, client):
    return invoke(client, VERIFIER_PROMPT, verifier_input(row, assessment), 512,
                  lambda raw: parse_verifier(raw, row, assessment))


def decide(row, reviewed, client):
    return invoke(client, DECIDER_SYSTEM_PROMPT, decider_input(row, reviewed), 96, parse_decision)
