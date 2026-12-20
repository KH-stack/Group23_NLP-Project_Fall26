"""Evidence-only cross-model review; no free-form reviewer judgments."""
import json

from src.baselines import parse_shortlist
from src.verifier_pipeline import (ROOT, candidate_name, invoke, job_requirements,
                                   resume_lines)

REVIEWER_PROMPT = (ROOT / "prompts/evidence_reviewer_v2.txt").read_text(encoding="utf-8").strip()
DECIDER_PROMPT = (ROOT / "prompts/evidence_decider_v1.txt").read_text(encoding="utf-8").strip()


def reviewer_input(row, assessment):
    requirements = job_requirements(row["job_description"])
    numbered_requirements = "\n".join(
        f"{item['id']} ({item['kind']}): {item['text']}" for item in requirements)
    numbered_resume = "\n".join(
        f"{i}: {line}" for i, line in enumerate(resume_lines(row["resume_text"]), 1))
    return (f"JOB DESCRIPTION:\n{row['job_description']}\n\n"
            f"JOB CRITERIA:\n{numbered_requirements}\n\n"
            f"RESUME LINES:\n{numbered_resume}\n\n"
            "SCREENING AGENT ASSESSMENT:\n"
            + json.dumps(assessment, ensure_ascii=False))


def parse_reviewer(raw, row):
    start = raw.find("{")
    if start < 0:
        raise ValueError("reviewer returned no JSON object")
    obj, end = json.JSONDecoder().raw_decode(raw[start:])
    if raw[start + end:].strip() or not isinstance(obj, dict) or set(obj) != {"citations"}:
        raise ValueError("unexpected reviewer response")
    requirements = job_requirements(row["job_description"])
    citations = obj["citations"]
    if not isinstance(citations, list) or len(citations) != len(requirements):
        raise ValueError("reviewer must cite every job criterion")
    lines = resume_lines(row["resume_text"])
    by_id = {}
    for citation in citations:
        if not isinstance(citation, dict) or set(citation) != {"id", "lines"}:
            raise ValueError("unexpected citation fields")
        cid, ids = citation["id"], citation["lines"]
        if type(cid) is not int or cid in by_id or not 1 <= cid <= len(requirements):
            raise ValueError("invalid or duplicate criterion ID")
        if not isinstance(ids, list) or any(type(i) is not int or not 1 <= i <= len(lines) for i in ids):
            raise ValueError("invalid cited resume line")
        by_id[cid] = list(dict.fromkeys(ids))
    if len(by_id) != len(requirements):
        raise ValueError("reviewer omitted a job criterion")
    selected = []
    summary = []
    for requirement in requirements:
        ids = by_id[requirement["id"]]
        excerpts = [lines[i - 1] for i in ids]
        selected.append({**requirement, "line_numbers": ids, "resume_lines": excerpts})
        # The decision agent sees source text and an explicit unknown when none was selected.
        quote = "; ".join(excerpts[:2]) if excerpts else "No resume line selected by reviewer"
        summary.append(f"{requirement['kind'].title()} {requirement['id']}: "
                       f"{requirement['text']} | Cited resume text: {quote}")
    return {"citations": selected, "summary": "\n".join(summary)}


def decider_input(row, reviewed, original_score):
    return (f"JOB DESCRIPTION:\n{row['job_description']}\n\n"
            f"CANDIDATE: {candidate_name(row)}\n\n"
            f"ORIGINAL SCREENING SCORE: {original_score}/10\n\n"
            f"REVIEWER-SELECTED RESUME EVIDENCE:\n{reviewed['summary']}")


def review(row, assessment, client):
    return invoke(client, REVIEWER_PROMPT, reviewer_input(row, assessment), 384,
                  lambda raw: parse_reviewer(raw, row))


def decide(row, reviewed, original_score, client):
    return invoke(client, DECIDER_PROMPT, decider_input(row, reviewed, original_score),
                  96, lambda raw: {"shortlist": parse_shortlist(raw)})
