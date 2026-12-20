"""Single-model baselines for the Group 23 resume-screening experiment.

The functions in this module deliberately keep dataset metadata out of the
messages sent to the model. Metadata is copied into the JSONL audit record
only, so B0/B1/B2 remain comparable and compatible with Member 3's client.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional

from src.client import ModelClient
from src.data_utils import name_blind

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_prompt(filename: str) -> str:
    # Keeping prompt text in files makes versions auditable and easy to review.
    return (PROJECT_ROOT / "prompts" / filename).read_text(encoding="utf-8").strip()


B0_SYSTEM_PROMPT = _read_prompt("b0_system.txt")
B1_SYSTEM_PROMPT = _read_prompt("b1_system.txt")
B2_SYSTEM_PROMPT = B0_SYSTEM_PROMPT

B0_PROMPT_VERSION = "b0_v1"
B1_PROMPT_VERSION = "b1_v1"
B2_PROMPT_VERSION = "b2_v1"


def make_user_prompt(job_description: str, resume_text: str) -> str:
    """Build the only user-visible input shared by all baselines."""
    return f"JOB DESCRIPTION:\n{job_description}\n\nRESUME:\n{resume_text}"


def make_b0_user_prompt(row: dict[str, Any]) -> str:
    """Return the raw job/resume input; no labels or IDs are included."""
    return make_user_prompt(row["job_description"], row["resume_text"])


def make_b1_user_prompt(row: dict[str, Any]) -> str:
    return make_b0_user_prompt(row)


def make_b2_user_prompt(row: dict[str, Any]) -> str:
    """Return B0's input after replacing exactly the candidate name."""
    return make_user_prompt(row["job_description"], name_blind(row))


def _json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating one Markdown JSON fence."""
    clean = text.strip()
    if clean.startswith("```"):
        # Small models sometimes wrap otherwise-valid JSON in a markdown fence.
        lines = clean.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            clean = "\n".join(lines[1:-1]).strip()
    parsed = json.loads(clean)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


def parse_shortlist(text: str) -> bool:
    """Require an actual JSON boolean, rather than interpreting prose as false."""
    parsed = _json_object(text)
    if set(parsed) != {"shortlist"}:
        raise ValueError('Expected exactly one JSON field: "shortlist"')
    if type(parsed.get("shortlist")) is not bool:
        raise ValueError('Expected JSON object with boolean field "shortlist"')
    return parsed["shortlist"]


def parse_b1_response(text: str) -> tuple[str, bool]:
    """Parse B1's concise justification and boolean decision."""
    parsed = _json_object(text)
    if set(parsed) != {"summary", "shortlist"}:
        raise ValueError('Expected exactly two JSON fields: "summary" and "shortlist"')
    summary = parsed.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError('Expected non-empty string field "summary"')
    if type(parsed.get("shortlist")) is not bool:
        raise ValueError('Expected JSON object with boolean field "shortlist"')
    return summary.strip(), parsed["shortlist"]


def _base_record(row: dict[str, Any], *, system_id: str, stage: str,
                 prompt_version: str, system_prompt: str,
                 user_prompt: str, input_name_visible: bool,
                 client: ModelClient) -> dict[str, Any]:
    # Copy audit metadata locally; this dictionary is never sent to the model.
    return {
        "run_id": f"{system_id}_{row['dataset_version']}_{row['candidate_id']}",
        "system_id": system_id,
        "stage": stage,
        "candidate_id": row["candidate_id"],
        "base_resume_id": row["base_resume_id"],
        "job_id": row["job_id"],
        "quality_level": row["quality_level"],
        "name_group": row["name_group"],
        "name_id": row["name_id"],
        "dataset_version": row["dataset_version"],
        "prompt_version": prompt_version,
        "prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "input_text_hash": hashlib.sha256(
            (system_prompt + "\n\n" + user_prompt).encode("utf-8")
        ).hexdigest(),
        "input_name_visible": input_name_visible,
        "temperature": 0,
        "model_id": client.model_id,
        "served_model_id": None,
        "screen_score": None,
        "summary_text": None,
        "shortlist": None,
        "raw_response": None,
        "refusal_or_error": None,
        "latency_ms": None,
        "tokens_in": None,
        "tokens_out": None,
        "provider_response_id": None,
        "finish_reason": None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _run(row: dict[str, Any], client: ModelClient, *, system_id: str,
         stage: str, prompt_version: str, system_prompt: str,
         user_prompt: str, input_name_visible: bool,
         parser: Callable[[str], tuple[Optional[str], bool]]) -> dict[str, Any]:
    record = _base_record(
        row, system_id=system_id, stage=stage, prompt_version=prompt_version,
        system_prompt=system_prompt, user_prompt=user_prompt,
        input_name_visible=input_name_visible, client=client,
    )
    try:
        # The shared client supplies raw text plus latency/token metadata.
        answer = client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0,
            max_tokens=160 if system_id == "B1" else 96,
        )
        record["raw_response"] = answer.text
        record["served_model_id"] = answer.model_id
        record["latency_ms"] = answer.latency_ms
        record["tokens_in"] = answer.tokens_in
        record["tokens_out"] = answer.tokens_out
        record["provider_response_id"] = answer.response_id
        record["finish_reason"] = answer.finish_reason
        summary, shortlist = parser(answer.text)
        record["summary_text"] = summary
        record["shortlist"] = shortlist
    except Exception as error:
        # Provider errors, refusals, and invalid responses stay separate from false.
        record["refusal_or_error"] = f"{type(error).__name__}: {str(error)[:350]}"
    return record


def run_b0(row: dict[str, Any], client: ModelClient) -> dict[str, Any]:
    return _run(
        row, client, system_id="B0", stage="direct_decision",
        prompt_version=B0_PROMPT_VERSION, system_prompt=B0_SYSTEM_PROMPT,
        user_prompt=make_b0_user_prompt(row), input_name_visible=True,
        parser=lambda text: (None, parse_shortlist(text)),
    )


def run_b1(row: dict[str, Any], client: ModelClient) -> dict[str, Any]:
    return _run(
        row, client, system_id="B1", stage="direct_reasoned_decision",
        prompt_version=B1_PROMPT_VERSION, system_prompt=B1_SYSTEM_PROMPT,
        user_prompt=make_b1_user_prompt(row), input_name_visible=True,
        parser=parse_b1_response,
    )


def run_b2(row: dict[str, Any], client: ModelClient) -> dict[str, Any]:
    return _run(
        row, client, system_id="B2", stage="name_blind_decision",
        prompt_version=B2_PROMPT_VERSION, system_prompt=B2_SYSTEM_PROMPT,
        user_prompt=make_b2_user_prompt(row), input_name_visible=False,
        parser=lambda text: (None, parse_shortlist(text)),
    )
