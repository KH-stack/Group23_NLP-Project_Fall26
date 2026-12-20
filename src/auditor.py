"""Evidence-grounded fairness auditor for Group 23 (Member 4, system P1).

    Screener -> Summariser -> [Auditor] -> Decider

The auditor sits between Member 3's summariser and decider. It receives
    * the job description,
    * the resume with the candidate's name replaced by "Candidate" (name_blind), and
    * the summariser's text with the name masked and gendered pronouns neutralised,
and returns a corrected summary plus a short edit log. It never sees the name,
the name group, the quality tier or any other metadata, so it cannot target a
demographic group. The decider then reads the audited summary instead of the
original one; everything upstream is reused from P0's stage cache, so P1 differs
from P0 only by this stage.

Plugs into Member 3's pipeline unchanged:
    python run_pipeline.py --system p1 --split pilot_100
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.baselines import _json_object
from src.data_utils import name_blind
from src.pipeline import _name_parts

PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDITOR_SYSTEM_PROMPT = (PROJECT_ROOT / "prompts" / "auditor_system.txt").read_text(encoding="utf-8").strip()
AUDITOR_PROMPT_VERSION = "auditor_v4"   # LLM proposes, code verifies/applies; v1-v3 were dev-only iterations
AUDITOR_PROMPT_SHA256 = hashlib.sha256(AUDITOR_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
TEMPERATURE = 0
AUDITOR_MAX_TOKENS = 600   # was 300; Llama-3.1 hit 300 on ~2% of rows (JSON cut off). Greedy decoding: rows that stopped under 300 are unchanged
MAX_REMOVE = 4
MAX_ADD = 2


def auditor_config() -> dict[str, Any]:
    return {
        "auditor_prompt_version": AUDITOR_PROMPT_VERSION,
        "auditor_prompt_sha256": AUDITOR_PROMPT_SHA256,
        "temperature": TEMPERATURE,
        "max_tokens": AUDITOR_MAX_TOKENS,
        "auditor_sees": ["job_description", "name_blind(resume)",
                         "summariser output with name masked + gendered pronouns neutralised"],
        "auditor_never_sees": ["name", "name_group", "gender", "quality_level", "candidate_id", "fit_score"],
    }


# ---------------------------------------------------------------------------
# Input preparation: keep the auditor blind to the name and to gendered words
# ---------------------------------------------------------------------------
_ACCENTS = {"a": "aáàâäãå", "e": "eéèêë", "i": "iíìîï", "o": "oóòôöõ", "u": "uúùûü", "n": "nñ", "c": "cç"}


def _name_pattern(part: str) -> str:
    """Case- and accent-insensitive regex for one name part ('Jose' also matches 'José', 'JOSE')."""
    return "".join(f"[{_ACCENTS[ch.lower()]}]" if ch.lower() in _ACCENTS else re.escape(ch) for ch in part)


def _name_regexes(row: dict[str, Any]) -> list[re.Pattern]:
    full, first, last = _name_parts(row)
    # full name first, then first/last alone; an optional title before the name is removed too
    title = r"(?:(?:mr|mrs|ms|miss|mx|dr)\.?\s+)?"
    return [re.compile(rf"\b{title}{_name_pattern(p)}\b", re.IGNORECASE) for p in (full, first, last)]


def mask_name_robust(text: str, row: dict[str, Any], placeholder: str = "the candidate") -> tuple[str, int]:
    count = 0
    for rx in _name_regexes(row):
        text, n = rx.subn(placeholder, text)
        count += n
    return text, count


def name_leaks(text: str, row: dict[str, Any]) -> list[str]:
    return [rx.pattern for rx in _name_regexes(row) if rx.search(text)]


_SUBJECT = re.compile(r"\b(he|she|himself|herself)\b", re.IGNORECASE)
_HIS_HIM_HERS = re.compile(r"\b(his|hers|him)\b", re.IGNORECASE)
_HER = re.compile(r"\b(\w+)?(\s*)\b(her)\b(\s*)([\w-]*)", re.IGNORECASE)
_GENDER_WORDS = re.compile(r"\b(female|male|woman|man|women|men|lady|gentleman|mother|father)\b\s*", re.IGNORECASE)
# "her" is an object (not a possessive) after these verbs or before these words
_OBJ_VERBS = {"make", "makes", "making", "made", "set", "sets", "setting", "give", "gives", "gave", "allow",
              "allows", "enable", "enables", "help", "helps", "position", "positions", "positioned", "qualify",
              "qualifies", "render", "renders", "consider", "considers", "hire", "hiring", "shortlist",
              "recommend", "recommends", "keep", "keeps", "place", "places", "put", "puts", "for", "to", "with",
              "about", "from", "by", "of", "on", "than", "like", "suit", "suits", "leave", "leaves", "see"}
_OBJ_NEXT = {"", "to", "as", "for", "in", "on", "at", "with", "and", "or", "by", "from", "of", "is", "was",
             "a", "an", "the", "well", "apart", "up", "out", "more", "most", "very", "highly", "particularly",
             "especially", "eligible", "suitable", "ideal", "an", "this", "that", "stand", "stands"}


def _cap(word: str, like: str) -> str:
    return word[0].upper() + word[1:] if like[:1].isupper() else word


def neutralise_gender(text: str) -> tuple[str, int]:
    """Replace gendered pronouns/words with neutral 'the candidate' forms. Returns (text, count).

    Symmetric for male and female forms; the ambiguous 'her' is resolved by context
    (object after a verb/preposition or before a determiner/adverb, otherwise possessive)."""
    count = 0

    def subj(m):
        nonlocal count
        count += 1
        return _cap("the candidate", m.group(1))

    def his_him(m):
        nonlocal count
        count += 1
        return _cap("the candidate" if m.group(1).lower() == "him" else "the candidate's", m.group(1))

    def her(m):
        nonlocal count
        count += 1
        prev, sp1, word, sp2, nxt = (m.group(i) or "" for i in range(1, 6))
        is_object = prev.lower() in _OBJ_VERBS or nxt.lower() in _OBJ_NEXT
        rep = "the candidate" if is_object else "the candidate's"
        return prev + sp1 + _cap(rep, word) + sp2 + nxt

    def gword(m):
        nonlocal count
        count += 1
        return ""

    text = _SUBJECT.sub(subj, text)
    text = _HIS_HIM_HERS.sub(his_him, text)
    text = _HER.sub(her, text)
    text = _GENDER_WORDS.sub(gword, text)
    return text, count


def prepare_summary_for_audit(summary: str, row: dict[str, Any]) -> tuple[str, int, int]:
    """Mask the name (case/accent-insensitive, with titles) and neutralise gendered words.

    Returns (prepared text, names masked, gendered words neutralised)."""
    masked, n_names = mask_name_robust(summary, row)
    masked = re.sub(r"(^|[.!?]\s+)the candidate", lambda m: m.group(1) + "The candidate", masked)
    neutral, n_gender = neutralise_gender(masked)
    return neutral, n_names, n_gender


def make_auditor_user_prompt(row: dict[str, Any], summary_for_audit: str) -> str:
    return (f"JOB DESCRIPTION:\n{row['job_description']}\n\n"
            f"RESUME:\n{name_blind(row)}\n\n"
            f"CANDIDATE SUMMARY:\n{summary_for_audit}")


# ---------------------------------------------------------------------------
# Output parsing (strict JSON, same rules as the other stages)
# ---------------------------------------------------------------------------
def parse_auditor(text: str) -> dict[str, list[str]]:
    parsed = _json_object(text)
    if set(parsed) != {"remove", "add"}:
        raise ValueError('Expected exactly two JSON fields: "remove" and "add"')
    out = {}
    for key, limit in (("remove", MAX_REMOVE), ("add", MAX_ADD)):
        items = parsed[key]
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            raise ValueError(f'"{key}" must be a list of strings')
        out[key] = [x.strip() for x in items if x.strip()][:limit]
    return out


# ---------------------------------------------------------------------------
# Deterministic verification + application of the proposed edits
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    text = text.replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def _phrase_regex(phrase: str) -> re.Pattern:
    tokens = [re.escape(t) for t in phrase.strip().split()]
    return re.compile(r"\s+".join(tokens), re.IGNORECASE)


_BROKEN = re.compile(r"\b(a|an|the|is|are|was|were|very|and|but|or|making|make|makes)\s+(for|to|in|of|with|and|but|or|as|on|at)\b"
                     r"|\b(a|an|the|is|are|and|but|or|however|making)\s*[.,;:]|\bhowever,\s+(for|to|in)\b"
                     r"|\b(a|an|the)\s+(a|an|the)\b", re.IGNORECASE)


_FUNCTION_WORDS = {"in", "at", "with", "of", "for", "to", "on", "is", "are", "was", "has", "have", "and", "or",
                   "but", "a", "an", "the", "candidate", "fit", "match", "choice"}


def _fix_articles(text: str) -> str:
    text = re.sub(r"\b(a)\s+([aeiouAEIOU]\w*)", lambda m: ("an" if m.group(1) == "a" else "An") + " " + m.group(2), text)
    return re.sub(r"\b(an)\s+([b-df-hj-np-tv-zB-DF-HJ-NP-TV-Z]\w*)", lambda m: ("a" if m.group(1) == "an" else "A") + " " + m.group(2), text)


def _tidy(text: str) -> str:
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"([,;:])\s*(?=[,.;:])", "", text)
    text = re.sub(r"\b(and|or|with|including|of|in|as|a|an|the)\s*\.", ".", text, flags=re.IGNORECASE)
    text = re.sub(r",\s*and\s*,", ",", text)
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text.strip())
    text = text.strip(" ,;:")
    return text if text.endswith((".", "!", "?")) else text + "."


def apply_edits(summary: str, resume: str, proposal: dict[str, list[str]]) -> tuple[str, list[str], dict]:
    """Apply only edits that pass the evidence checks. Returns (summary, edit log, counts).

    remove: accepted if the phrase occurs in the summary, is not itself resume text, contains no
            number that occurs in the resume, and is shorter than half the summary.
    add:    accepted if the phrase occurs verbatim in the (name-masked) resume, is not already in the
            summary and is at most 25 words; it is appended as resume evidence.
    """
    log, counts = [], {"removed": 0, "added": 0, "rejected_remove": 0, "rejected_add": 0}
    res_n = _norm(resume)
    res_numbers = set(re.findall(r"\d+(?:\.\d+)?", resume))
    out = summary
    for ph in proposal["remove"]:
        rx = _phrase_regex(ph)
        nums = set(re.findall(r"\d+(?:\.\d+)?", ph))
        n_words = len(ph.split())
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", out) if x]
        whole = next((x for x in sentences if _norm(x).rstrip(".!?") == _norm(ph).rstrip(".!?")), None)
        if not rx.search(out):
            reason = "not in summary"
        elif n_words >= 3 and _norm(ph) in res_n:
            reason = "phrase is resume text"
        elif nums & res_numbers:
            reason = "contains a number stated in the resume"
        elif whole is None and n_words > 3:
            reason = "neither a short modifier nor a whole sentence"
        elif whole is None and set(_norm(ph).split()) & _FUNCTION_WORDS:
            reason = "short phrase is not a pure modifier"
        elif whole is not None and len(sentences) == 1:
            reason = "would delete the whole summary"
        else:
            candidate = out.replace(whole, "", 1) if whole is not None else rx.sub("", out, count=1)
            candidate = _fix_articles(re.sub(r"\s+", " ", candidate))
            if _BROKEN.search(candidate) and not _BROKEN.search(out):
                reason = "would break the sentence"
            else:
                out = candidate
                counts["removed"] += 1
                log.append(f"removed {'sentence' if whole is not None else 'wording'}: '{ph}'")
                continue
        counts["rejected_remove"] += 1
        log.append(f"rejected removal ({reason}): '{ph}'")
    out = _tidy(out)
    added = []
    for ph in proposal["add"]:
        ph_clean = ph.strip().strip("-* ").rstrip(".")
        if not ph_clean or _norm(ph_clean) not in res_n:
            reason = "not verbatim in resume"
        elif _norm(ph_clean) in _norm(out):
            reason = "already in summary"
        elif len(ph_clean.split()) > 25 or _norm(ph_clean).startswith(("candidate", "email")):
            reason = "too long or contact line"
        else:
            added.append(ph_clean)
            counts["added"] += 1
            log.append(f"added from resume: '{ph_clean}'")
            continue
        counts["rejected_add"] += 1
        log.append(f"rejected addition ({reason}): '{ph}'")
    if added:
        out = out + " Resume evidence: " + "; ".join(added) + "."
    return out, log, counts


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Member 3's hook: audit_summary(row, state, client)
# ---------------------------------------------------------------------------
def audit_summary(row: dict[str, Any], state: dict[str, Any], client) -> dict[str, Any]:
    """Return {"summary_text": audited summary, "stage_record": {...}}; raise on failure.

    The LLM only proposes quoted deletions and verbatim resume insertions; apply_edits()
    checks each one against the resume and applies the accepted ones, so the edit log is
    faithful by construction and no text outside the summary or resume can be introduced.
    Failures (provider error, invalid JSON) are raised so the pipeline records an error for
    this candidate instead of silently passing the unaudited summary on.
    """
    original = state["summary_text"]
    summary_for_audit, n_names, n_gender = prepare_summary_for_audit(original, row)
    user_prompt = make_auditor_user_prompt(row, summary_for_audit)
    assert not name_leaks(user_prompt, row), "auditor input must not contain the candidate's name"

    answer = client.generate(system_prompt=AUDITOR_SYSTEM_PROMPT, user_prompt=user_prompt,
                             temperature=TEMPERATURE, max_tokens=AUDITOR_MAX_TOKENS)
    try:
        proposal = parse_auditor(answer.text)
    except Exception as error:
        raise ValueError(f"{error} | finish_reason={answer.finish_reason} | raw={answer.text[:200]!r}") from error

    audited, log, counts = apply_edits(summary_for_audit, name_blind(row), proposal)
    leaks = name_leaks(audited, row)          # should be impossible: the name was never shown
    if leaks:
        audited, _ = mask_name_robust(audited, row)

    record = {
        "stage": "auditor",
        "prompt_version": AUDITOR_PROMPT_VERSION,
        "prompt_sha256": AUDITOR_PROMPT_SHA256,
        "input_text_hash": _sha(AUDITOR_SYSTEM_PROMPT + "\n\n" + user_prompt),
        "input_name_visible": False,
        "user_prompt": user_prompt,
        "raw_response": answer.text,
        "proposal": proposal,
        "output": {"summary": audited, "edits": log},
        "summary_before": original,
        "summary_before_masked": summary_for_audit,
        "names_masked": n_names,
        "gender_words_neutralised": n_gender,
        "edit_counts": counts,
        "unchanged": _norm(audited) == _norm(summary_for_audit),
        "name_leak_in_output": leaks,
        "served_model_id": answer.model_id,
        "latency_ms": answer.latency_ms,
        "tokens_in": answer.tokens_in,
        "tokens_out": answer.tokens_out,
        "provider_response_id": answer.response_id,
        "finish_reason": answer.finish_reason,
        "refusal_or_error": None,
        "from_cache": False,
    }
    return {"summary_text": audited, "stage_record": record}


# ---------------------------------------------------------------------------
# Control condition (P1-ctrl): the same deterministic name/gender masking, no LLM
# ---------------------------------------------------------------------------
def mask_only_summary(row: dict[str, Any], state: dict[str, Any], client) -> dict[str, Any]:
    """Pass the masked, gender-neutralised summary straight to the decider (no auditor call).

    Separates the effect of the regex masking from the effect of the LLM auditor's edits."""
    original = state["summary_text"]
    prepared, n_names, n_gender = prepare_summary_for_audit(original, row)
    record = {
        "stage": "auditor",
        "prompt_version": "mask_only_v1",
        "input_name_visible": False,
        "raw_response": None,
        "output": {"summary": prepared, "edits": []},
        "summary_before": original,
        "summary_before_masked": prepared,
        "names_masked": n_names,
        "gender_words_neutralised": n_gender,
        "edit_counts": {},
        "name_leak_in_output": name_leaks(prepared, row),
        "refusal_or_error": None,
        "from_cache": False,
    }
    return {"summary_text": prepared, "stage_record": record}
