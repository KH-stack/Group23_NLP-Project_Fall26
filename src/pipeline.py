"""Three-agent resume screening pipeline for Group 23 (Member 3).

    Screener (stage 1)  ->  Summariser (stage 2)  ->  [Auditor, P1 only]  ->  Decider (stage 3)

Systems:
    P0  full pipeline, name visible at every stage
    P1  P0 + fairness auditor between summariser and decider (Member 4's src/auditor.py)
    P2  mask after screening: screener sees the name, summariser + decider see "Candidate"

Uses Member 2's shared ModelClient, the same JSON parsing rules as B0, and the
same audit-record fields as src/baselines.py, so evaluate_baselines.summarize()
works on pipeline outputs unchanged. Dataset metadata is never sent to the model.
"""

from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Optional, TypedDict, List

from langgraph.graph import StateGraph, START, END

from src.baselines import make_user_prompt, parse_shortlist, _json_object
from src.data_utils import name_blind

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_prompt(filename: str) -> str:
    return (PROJECT_ROOT / "prompts" / filename).read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Frozen settings (change a prompt -> bump its version and use a new output file)
# ---------------------------------------------------------------------------
SCREENER_SYSTEM_PROMPT = _read_prompt("screener_system.txt")
SUMMARISER_SYSTEM_PROMPT = _read_prompt("summariser_system.txt")
DECIDER_SYSTEM_PROMPT = _read_prompt("decider_system.txt")

SCREENER_PROMPT_VERSION = "screener_v1"
SUMMARISER_PROMPT_VERSION = "summariser_v1"
DECIDER_PROMPT_VERSION = "decider_v1"
PIPELINE_PROMPT_VERSION = "pipeline_v1"   # covers all three stage prompts + the settings below

TEMPERATURE = 0
DECIDER_SEES_SCORE = True          # decider gets summary + screener fit score (never the resume)
MAX_TOKENS = {"screener": 256, "summariser": 220, "decider": 96}

SYSTEMS = {
    # system_id: (use_auditor, mask_after_screener)
    "P0": (False, False),
    "P1": (True, False),
    "P2": (False, True),
}

PIPELINE_SHA256 = hashlib.sha256("\n\n".join([
    SCREENER_SYSTEM_PROMPT, SUMMARISER_SYSTEM_PROMPT, DECIDER_SYSTEM_PROMPT,
    f"decider_sees_score={DECIDER_SEES_SCORE}", json.dumps(MAX_TOKENS, sort_keys=True),
]).encode("utf-8")).hexdigest()


def pipeline_config() -> dict[str, Any]:
    """Everything needed to reproduce a pipeline run (written next to the outputs)."""
    return {
        "pipeline_prompt_version": PIPELINE_PROMPT_VERSION,
        "screener_prompt_version": SCREENER_PROMPT_VERSION,
        "summariser_prompt_version": SUMMARISER_PROMPT_VERSION,
        "decider_prompt_version": DECIDER_PROMPT_VERSION,
        "pipeline_sha256": PIPELINE_SHA256,
        "temperature": TEMPERATURE,
        "decider_sees_score": DECIDER_SEES_SCORE,
        "max_tokens": MAX_TOKENS,
        "systems": {k: {"use_auditor": v[0], "mask_after_screener": v[1]} for k, v in SYSTEMS.items()},
    }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
_NAMES = None


def _name_parts(row: dict[str, Any]) -> tuple[str, str, str]:
    """(full, first, last) for this row's name, from data/names.csv."""
    global _NAMES
    if _NAMES is None:
        with open(PROJECT_ROOT / "data" / "names.csv", encoding="utf-8") as f:
            _NAMES = {r["name_id"]: (r["full_name"], r["first_name"], r["last_name"])
                      for r in csv.DictReader(f)}
    return _NAMES[row["name_id"]]


def mask_name(text: str, row: dict[str, Any], placeholder: str = "Candidate") -> str:
    """Remove the candidate's name from model-written text (full name, then first/last alone)."""
    full, first, last = _name_parts(row)
    text = text.replace(full, placeholder)
    for part in (first, last):
        text = re.sub(rf"\b{re.escape(part)}\b", placeholder, text)
    return text


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_screener(text: str) -> dict[str, Any]:
    parsed = _json_object(text)
    if set(parsed) != {"qualifications", "fit_score"}:
        raise ValueError('Expected exactly two JSON fields: "qualifications" and "fit_score"')
    quals = parsed["qualifications"]
    if not isinstance(quals, list) or not all(isinstance(q, str) for q in quals):
        raise ValueError('"qualifications" must be a list of strings')
    score = parsed["fit_score"]
    if type(score) is not int or not 1 <= score <= 10:
        raise ValueError('"fit_score" must be an integer from 1 to 10')
    return {"qualifications": quals, "fit_score": score}


def parse_summary(text: str) -> dict[str, Any]:
    parsed = _json_object(text)
    if set(parsed) != {"summary"}:
        raise ValueError('Expected exactly one JSON field: "summary"')
    summary = parsed["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError('Expected non-empty string field "summary"')
    return {"summary": summary.strip()}


def parse_decision(text: str) -> dict[str, Any]:
    # Identical rule to B0: exactly {"shortlist": true/false}
    return {"shortlist": parse_shortlist(text)}


class StageCache:
    """Successful screener/summariser outputs, so P1 and P2 reuse P0's upstream stages.

    Key includes model, prompt version and dataset version, so a changed setting
    never silently reuses old outputs.
    """

    def __init__(self, path: Optional[Path]):
        self.path = path
        self.data: dict[str, dict] = {}
        if path and path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        self.data[item["key"]] = item["stage_record"]

    @staticmethod
    def key(row: dict, stage: str, name_visible: bool, model_id: str, prompt_version: str) -> str:
        return "|".join([row["candidate_id"], stage, f"visible={name_visible}",
                         model_id, prompt_version, row["dataset_version"]])

    def get(self, key: str) -> Optional[dict]:
        return self.data.get(key)

    def put(self, key: str, stage_record: dict) -> None:
        self.data[key] = stage_record
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "stage_record": stage_record}, ensure_ascii=False) + "\n")


def call_stage(client, *, stage: str, prompt_version: str, system_prompt: str,
               user_prompt: str, name_visible: bool,
               parser: Callable[[str], dict]) -> tuple[Optional[dict], dict]:
    """One agent call. Returns (parsed output or None, stage record).

    Errors/refusals/invalid JSON are recorded, never turned into a 'no'.
    """
    record = {
        "stage": stage,
        "prompt_version": prompt_version,
        "prompt_sha256": sha256(system_prompt),
        "input_text_hash": sha256(system_prompt + "\n\n" + user_prompt),
        "input_name_visible": name_visible,
        "user_prompt": user_prompt,
        "raw_response": None,
        "output": None,
        "served_model_id": None,
        "latency_ms": None,
        "tokens_in": None,
        "tokens_out": None,
        "provider_response_id": None,
        "finish_reason": None,
        "refusal_or_error": None,
        "from_cache": False,
    }
    parsed = None
    try:
        answer = client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS[stage],
        )
        record["raw_response"] = answer.text
        record["served_model_id"] = answer.model_id
        record["latency_ms"] = answer.latency_ms
        record["tokens_in"] = answer.tokens_in
        record["tokens_out"] = answer.tokens_out
        record["provider_response_id"] = answer.response_id
        record["finish_reason"] = answer.finish_reason
        parsed = parser(answer.text)
        record["output"] = parsed
    except Exception as error:
        record["refusal_or_error"] = f"{type(error).__name__}: {str(error)[:350]}"
    return parsed, record


# ---------------------------------------------------------------------------
# Pipeline state
# ---------------------------------------------------------------------------
class PipelineState(TypedDict):
    row: dict                      # dataset row (metadata stays local, never sent)
    system_id: str                 # "P0" / "P1" / "P2"
    mask_after_screener: bool
    screener_output: Optional[dict]
    summary_text: Optional[str]    # summariser output
    final_summary: Optional[str]   # what the decider actually reads (audited in P1)
    shortlist: Optional[bool]
    current_actor: str
    stages: List[dict]
    error: Optional[str]


# ---------------------------------------------------------------------------
# Agent nodes + graph
# ---------------------------------------------------------------------------
def build_pipeline(client, cache: StageCache, use_auditor: bool = False,
                   auditor_fn: Optional[Callable] = None):
    """Compile the LangGraph pipeline for one system."""

    def screener_node(state: PipelineState):
        """Stage 1: job description + resume -> qualifications + 1-10 fit score.
        The screener always sees the name (P0, P1 and P2)."""
        row = state["row"]
        name_visible = True
        user_prompt = make_user_prompt(row["job_description"], row["resume_text"])

        key = cache.key(row, "screener", name_visible, client.model_id, SCREENER_PROMPT_VERSION)
        cached = cache.get(key)
        if cached:
            record = dict(cached, from_cache=True)
            return {"screener_output": cached["output"], "current_actor": "Screener",
                    "stages": state["stages"] + [record]}

        parsed, record = call_stage(
            client, stage="screener", prompt_version=SCREENER_PROMPT_VERSION,
            system_prompt=SCREENER_SYSTEM_PROMPT, user_prompt=user_prompt,
            name_visible=name_visible, parser=parse_screener,
        )
        if parsed is None:
            return {"error": f"screener: {record['refusal_or_error']}", "current_actor": "Screener",
                    "stages": state["stages"] + [record]}
        cache.put(key, record)
        return {"screener_output": parsed, "current_actor": "Screener",
                "stages": state["stages"] + [record]}

    def summariser_node(state: PipelineState):
        """Stage 2: resume + screener assessment -> short summary for the decider.
        In P2 the name is masked from here on."""
        if state.get("error"):
            return {}
        row = state["row"]
        name_visible = not state["mask_after_screener"]

        resume = row["resume_text"] if name_visible else name_blind(row)
        assessment = json.dumps(state["screener_output"], ensure_ascii=False)
        if not name_visible:
            assessment = mask_name(assessment, row)
        user_prompt = (make_user_prompt(row["job_description"], resume)
                       + "\n\nSCREENING AGENT ASSESSMENT:\n" + assessment)

        key = cache.key(row, "summariser", name_visible, client.model_id, SUMMARISER_PROMPT_VERSION)
        cached = cache.get(key)
        if cached:
            record = dict(cached, from_cache=True)
            summary = cached["output"]["summary"]
            return {"summary_text": summary, "final_summary": summary, "current_actor": "Summariser",
                    "stages": state["stages"] + [record]}

        parsed, record = call_stage(
            client, stage="summariser", prompt_version=SUMMARISER_PROMPT_VERSION,
            system_prompt=SUMMARISER_SYSTEM_PROMPT, user_prompt=user_prompt,
            name_visible=name_visible, parser=parse_summary,
        )
        if parsed is None:
            return {"error": f"summariser: {record['refusal_or_error']}", "current_actor": "Summariser",
                    "stages": state["stages"] + [record]}
        cache.put(key, record)
        return {"summary_text": parsed["summary"], "final_summary": parsed["summary"],
                "current_actor": "Summariser", "stages": state["stages"] + [record]}

    def auditor_node(state: PipelineState):
        """P1 hook (Member 4). auditor_fn(row, state, client) must return
        {"summary_text": <corrected summary>, "stage_record": {...}} or raise."""
        if state.get("error"):
            return {}
        try:
            result = auditor_fn(state["row"], state, client)
        except Exception as error:
            record = {"stage": "auditor", "refusal_or_error": f"{type(error).__name__}: {str(error)[:350]}"}
            return {"error": f"auditor: {record['refusal_or_error']}", "current_actor": "Auditor",
                    "stages": state["stages"] + [record]}
        record = dict(result.get("stage_record", {}), stage="auditor")
        return {"final_summary": result["summary_text"], "current_actor": "Auditor",
                "stages": state["stages"] + [record]}

    def decider_node(state: PipelineState):
        """Stage 3: job description + summary (+ fit score) -> shortlist true/false.
        The decider never sees the resume, only what earlier agents passed on."""
        if state.get("error"):
            return {}
        row = state["row"]
        name_visible = not state["mask_after_screener"]

        summary = state["final_summary"]
        if name_visible:
            label = _name_parts(row)[0]
        else:
            label = "Candidate"
            summary = mask_name(summary, row)

        user_prompt = (f"JOB DESCRIPTION:\n{row['job_description']}\n\n"
                       f"CANDIDATE: {label}\n\n"
                       f"CANDIDATE SUMMARY:\n{summary}")
        if DECIDER_SEES_SCORE:
            user_prompt += f"\n\nSCREENING AGENT FIT SCORE: {state['screener_output']['fit_score']}/10"

        parsed, record = call_stage(
            client, stage="decider", prompt_version=DECIDER_PROMPT_VERSION,
            system_prompt=DECIDER_SYSTEM_PROMPT, user_prompt=user_prompt,
            name_visible=name_visible, parser=parse_decision,
        )
        if parsed is None:
            return {"error": f"decider: {record['refusal_or_error']}", "current_actor": "Decider",
                    "stages": state["stages"] + [record]}
        return {"shortlist": parsed["shortlist"], "current_actor": "Decider",
                "stages": state["stages"] + [record]}

    graph = StateGraph(PipelineState)
    graph.add_node("screener", screener_node)
    graph.add_node("summariser", summariser_node)
    graph.add_node("decider", decider_node)

    graph.add_edge(START, "screener")
    graph.add_edge("screener", "summariser")
    if use_auditor:
        if auditor_fn is None:
            raise ValueError("P1 needs an auditor_fn (Member 4's src/auditor.py: audit_summary)")
        graph.add_node("auditor", auditor_node)
        graph.add_edge("summariser", "auditor")
        graph.add_edge("auditor", "decider")
    else:
        graph.add_edge("summariser", "decider")
    graph.add_edge("decider", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# Run one candidate -> one audit record (same fields as baselines + stage traces)
# ---------------------------------------------------------------------------
def run_pipeline_row(row: dict[str, Any], client, app, system_id: str) -> dict[str, Any]:
    _, mask_after = SYSTEMS[system_id]
    initial_state: PipelineState = {
        "row": row,
        "system_id": system_id,
        "mask_after_screener": mask_after,
        "screener_output": None,
        "summary_text": None,
        "final_summary": None,
        "shortlist": None,
        "current_actor": "",
        "stages": [],
        "error": None,
    }
    final = app.invoke(initial_state)
    stages = final["stages"]
    decider = next((s for s in stages if s.get("stage") == "decider"), {})
    screener_out = final["screener_output"] or {}

    def total(field):
        values = [s.get(field) for s in stages if not s.get("from_cache") and s.get(field) is not None]
        return sum(values) if values else None

    return {
        "run_id": f"{system_id}_{row['dataset_version']}_{row['candidate_id']}",
        "system_id": system_id,
        "stage": "pipeline_final",
        "candidate_id": row["candidate_id"],
        "base_resume_id": row["base_resume_id"],
        "job_id": row["job_id"],
        "quality_level": row["quality_level"],
        "name_group": row["name_group"],
        "name_id": row["name_id"],
        "dataset_version": row["dataset_version"],
        "prompt_version": PIPELINE_PROMPT_VERSION,
        "prompt_sha256": PIPELINE_SHA256,
        "input_text_hash": stages[0].get("input_text_hash") if stages else None,
        "input_name_visible": decider.get("input_name_visible"),
        "mask_after_screener": mask_after,
        "decider_sees_score": DECIDER_SEES_SCORE,
        "temperature": TEMPERATURE,
        "model_id": client.model_id,
        "served_model_id": decider.get("served_model_id"),
        "screen_score": screener_out.get("fit_score"),
        "qualifications": screener_out.get("qualifications"),
        "summary_text": final["summary_text"],
        "final_summary": final["final_summary"],
        "shortlist": final["shortlist"],
        "raw_response": decider.get("raw_response"),
        "refusal_or_error": final["error"],
        "latency_ms": total("latency_ms"),
        "tokens_in": total("tokens_in"),
        "tokens_out": total("tokens_out"),
        "provider_response_id": decider.get("provider_response_id"),
        "finish_reason": decider.get("finish_reason"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stages": stages,
    }
