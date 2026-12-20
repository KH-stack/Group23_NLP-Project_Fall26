"""Where the final (core_900) files live, in either of the two folder layouts.

member4 layout (Member 4's workspace; used when outputs/final/ exists):
    outputs/final/<model>/<system>_core_900.jsonl       all runs, including Qwen P0
    outputs/final/<model>/stage_cache*.jsonl            stage caches
    outputs/final/verifier/<condition>/                 V0 runs (decide.jsonl, review.jsonl, config.json)
    outputs/final/manifests/<model>.json
    outputs/final/results/                              Member 4's final results

project layout (the consolidated Group23_ImplementedCode folder):
    outputs/<model>/<system>_core_900.jsonl             Member 3's and Member 2's runs; Member 4's p0r/p1c/p1
    reference_qwen/p0_core_900.jsonl                    Qwen P0 (used when outputs/qwen/p0_core_900.jsonl is absent)
    outputs/<model>/pipeline_stage_cache.jsonl          stage caches (Qwen: reference_qwen/pipeline_stage_cache.jsonl)
    outputs/verifier/<condition>/                       V0 runs, as written by run_verifier.py
    manifests/<model>.json, reference_qwen/manifest.json
    outputs/member4/final/                              Member 4's final core_900 results
    (outputs/member4/ itself holds the 100-row PILOT evaluation of the intermediate report; it is never read here.)

Set G23_LAYOUT=member4 or G23_LAYOUT=project to override the detection.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAYOUT = os.environ.get("G23_LAYOUT") or ("member4" if (ROOT / "outputs" / "final").is_dir() else "project")
if LAYOUT not in ("member4", "project"):
    raise SystemExit(f"G23_LAYOUT must be member4 or project, not {LAYOUT!r}")

if LAYOUT == "member4":
    BASE = ROOT / "outputs" / "final"
    OUT = BASE / "results"
    MANIFESTS = BASE / "manifests"
else:
    BASE = ROOT / "outputs"
    OUT = BASE / "member4" / "final"
    MANIFESTS = ROOT / "manifests"

VERIFIER_CONDITIONS = ("V0", "V0_Qwen")        # run_verifier.py's condition names (V0_Qwen = --control)


def model_dir(model: str) -> Path:
    return BASE / model


def run_file(model: str, system: str) -> Path:
    """Saved run of one system (b0, b1, b2, p0, p2, p0r, p1c, p1, p0l) for one model."""
    p = BASE / model / f"{system.lower()}_core_900.jsonl"
    if LAYOUT == "project" and model == "qwen" and system.lower() == "p0" and not p.exists():
        p = ROOT / "reference_qwen" / "p0_core_900.jsonl"
    return p


def stage_cache(model: str) -> Path | None:
    if LAYOUT == "member4":
        return next(iter(sorted((BASE / model).glob("stage_cache*.jsonl"))), None)
    p = BASE / model / "pipeline_stage_cache.jsonl"
    if model == "qwen" and not p.exists():
        p = ROOT / "reference_qwen" / "pipeline_stage_cache.jsonl"
    return p if p.exists() else None


def manifest(model: str) -> Path:
    p = MANIFESTS / f"{model}.json"
    if LAYOUT == "project" and model == "qwen" and not p.exists():
        p = ROOT / "reference_qwen" / "manifest.json"
    return p


def verifier_dir(condition: str) -> Path:
    return BASE / "verifier" / condition


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()
