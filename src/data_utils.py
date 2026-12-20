"""Small helpers so every teammate loads the dataset the same way.

    from src.data_utils import load_split, name_blind, dataset_version
    rows = load_split("pilot_100")      # "smoke_30" | "pilot_100" | "core_900" | "counterfactual_resumes"
    text_for_b2 = name_blind(rows[0])   # resume with the name replaced by "Candidate"
"""
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
NAME_TOKEN = "{{CANDIDATE_NAME}}"
_names = None


def dataset_version():
    return (DATA / "DATASET_VERSION").read_text().strip()


def load_split(split="pilot_100"):
    """Return a list of dicts. Boolean columns are converted to bool."""
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _name_map():
    global _names
    if _names is None:
        # The name table is read once and reused for every B2 row.
        with open(DATA / "names.csv", encoding="utf-8") as f:
            _names = {r["name_id"]: r["full_name"] for r in csv.DictReader(f)}
    return _names


def name_blind(row, placeholder="Candidate"):
    """B2 condition: same resume text with the name replaced by a neutral placeholder."""
    full = _name_map()[row["name_id"]]
    # Exactly one occurrence ensures B2 changes only the name line.
    assert row["resume_text"].count(full) == 1
    return row["resume_text"].replace(full, placeholder)
