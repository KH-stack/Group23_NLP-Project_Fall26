"""Integrity checks on every team output used in the final comparison (core_900).

For each saved run (final_paths.run_file: outputs/final/<model>/ here, outputs/<model>/ or reference_qwen/ in the
project layout) of b0 b1 b2 p0 p2 p0r p1c p1: 900 unique IDs equal to data/core_900_ids.txt,
labels (base, job, tier, name group, name id) equal to the frozen dataset, one dataset version, one model id
that matches the model manifest, one system id, valid boolean decisions, and errors counted separately.
Also checks that the Qwen 300-row extracts from Member 1 are byte-identical to the 900-row files, and, when the
cross-model verifier has been run (final_paths.verifier_dir: <outputs>/verifier/V0 and V0_Qwen), its decide.jsonl
and review.jsonl: known unique IDs, labels, dataset version, condition, one config hash equal to config.json, the
source fit score and qualifications equal to Qwen P0's screener, and the served model of every review and decision.

    python check_final_inputs.py      (writes input_checks.txt to final_paths.OUT)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from final_paths import BASE as FINAL, LAYOUT, OUT, ROOT, VERIFIER_CONDITIONS, manifest, rel, run_file, verifier_dir

SYSTEMS = ("b0", "b1", "b2", "p0", "p2", "p0r", "p1c", "p1", "p0l")
LABELS = ("base_resume_id", "job_id", "quality_level", "name_group", "name_id")
MANIFEST_MODEL = {"qwen": "Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    data = {r["candidate_id"]: r for r in read(ROOT / "data" / "core_900.jsonl")}
    ids = set((ROOT / "data" / "core_900_ids.txt").read_text(encoding="utf-8").split())
    assert ids == set(data), "core_900_ids.txt does not match core_900.jsonl"
    version = (ROOT / "data" / "DATASET_VERSION").read_text(encoding="utf-8").strip()
    for m in ("llama", "mistral"):
        p = manifest(m)
        if p.exists():
            MANIFEST_MODEL[m] = json.loads(p.read_text(encoding="utf-8"))["served_model_id"]

    lines, problems = [f"layout {LAYOUT}; dataset {version}: {len(ids)} core_900 IDs"], []
    for model in sorted(MANIFEST_MODEL):
        for path in [run_file(model, s) for s in SYSTEMS if run_file(model, s).exists()]:
            recs = read(path)
            tag = rel(path)
            rid = [r["candidate_id"] for r in recs]
            dup = len(rid) - len(set(rid))
            missing = ids - set(rid)
            extra = set(rid) - ids
            label_bad = sum(any(r.get(k) != data[r["candidate_id"]][k] for k in LABELS)
                            for r in recs if r["candidate_id"] in data)
            versions = Counter(r.get("dataset_version") for r in recs)
            models = Counter(r.get("model_id") for r in recs)
            systems = Counter(r.get("system_id") for r in recs)
            valid = sum(type(r.get("shortlist")) is bool for r in recs)
            errors = sum(bool(r.get("refusal_or_error")) for r in recs)
            want_sys = path.name.split("_")[0].upper()
            issues = []
            if dup or missing or extra:
                issues.append(f"ids: {dup} duplicate, {len(missing)} missing, {len(extra)} unknown")
            if label_bad:
                issues.append(f"{label_bad} records with labels that differ from the dataset")
            if set(versions) != {version}:
                issues.append(f"dataset_version {dict(versions)}")
            if set(models) != {MANIFEST_MODEL[model]}:
                issues.append(f"model_id {dict(models)} != manifest {MANIFEST_MODEL[model]}")
            if set(systems) != {want_sys}:
                issues.append(f"system_id {dict(systems)} != {want_sys}")
            if want_sys.startswith("P"):
                stages = Counter(tuple(s.get("stage") for s in r.get("stages", [])) for r in recs)
                bad_score = sum(type(r.get("screen_score")) is not int for r in recs)
                if bad_score:
                    issues.append(f"{bad_score} records without an integer screen_score")
                lines.append(f"  {tag} stage sequences: {dict(stages)}")
            status = "OK" if not issues else "PROBLEM: " + "; ".join(issues)
            if issues:
                problems.append(tag)
            lines.append(f"{tag}: {len(recs)} records, {len(set(rid))} unique, valid {valid}, "
                         f"errors/refusals {errors}, invalid {len(recs) - valid} -> {status}")

    ext = FINAL / "qwen_core_300_extract"
    for path in sorted(ext.glob("qwen_*_core_300.jsonl")):
        sysname = path.name.split("_")[1]
        full = run_file("qwen", sysname)
        if not full.exists():
            lines.append(f"qwen_core_300_extract/{path.name}: no 900-row Qwen {sysname.upper()} file yet")
            continue
        big = {json.loads(l)["candidate_id"]: l.rstrip("\r\n") for l in full.open(encoding="utf-8") if l.strip()}
        small = [l.rstrip("\r\n") for l in path.open(encoding="utf-8") if l.strip()]
        same = sum(big.get(json.loads(l)["candidate_id"]) == l for l in small)
        ok = same == len(small)
        if not ok:
            problems.append(path.name)
        lines.append(f"qwen_core_300_extract/{path.name}: {same}/{len(small)} lines identical to "
                     f"qwen/{full.name} -> {'OK' if ok else 'PROBLEM'}")

    p0q = run_file("qwen", "p0")
    qwen_p0 = {r["candidate_id"]: r for r in read(p0q)} if p0q.exists() else {}
    for cond in VERIFIER_CONDITIONS:
        vd = verifier_dir(cond)
        if not (vd / "decide.jsonl").exists() and not (vd / "review.jsonl").exists():
            lines.append(f"{rel(vd)}: no {cond} run yet")
            continue
        issues = []
        cfg = json.loads((vd / "config.json").read_text(encoding="utf-8")) if (vd / "config.json").exists() else {}
        if not cfg:
            issues.append("config.json missing")
        want_review = cfg.get("reviewer", {}).get("served_model_id")
        want_decide = cfg.get("qwen", {}).get("served_model_id")
        if want_decide is not None and want_decide != MANIFEST_MODEL["qwen"]:
            issues.append(f"config decider model {want_decide}")
        if cfg.get("condition") not in (None, cond):
            issues.append(f"config condition {cfg.get('condition')}")
        for phase in ("review", "decide"):
            path = vd / f"{phase}.jsonl"
            if not path.exists():
                lines.append(f"{rel(path)}: not run yet")
                continue
            recs = read(path)
            rid = [r["candidate_id"] for r in recs]
            if len(rid) != len(set(rid)) or set(rid) - ids:
                issues.append(f"{phase}: {len(rid) - len(set(rid))} duplicate, {len(set(rid) - ids)} unknown IDs")
            if any(r.get(k) != data[r["candidate_id"]][k] for r in recs if r["candidate_id"] in data for k in LABELS):
                issues.append(f"{phase}: labels differ from the dataset")
            if {r.get("dataset_version") for r in recs} != {version}:
                issues.append(f"{phase}: dataset_version {Counter(r.get('dataset_version') for r in recs)}")
            if {r.get("system_id") for r in recs} != {cond}:
                issues.append(f"{phase}: system_id {Counter(r.get('system_id') for r in recs)}")
            hashes = {r.get("config_hash") for r in recs}
            if len(hashes) != 1 or (cfg and hashes != {cfg.get("config_hash")}):
                issues.append(f"{phase}: config hashes {len(hashes)} (config.json {cfg.get('config_hash', 'missing')[:12]})")
            src_bad = sum(r["candidate_id"] not in qwen_p0 or r.get("original_score") != qwen_p0[r["candidate_id"]]["screen_score"]
                          or r.get("qualifications") != qwen_p0[r["candidate_id"]]["qualifications"] for r in recs)
            if src_bad:
                issues.append(f"{phase}: {src_bad} records whose source score/qualifications differ from Qwen P0")
            want = want_review if phase == "review" else want_decide
            served = Counter(r["stage"].get("served_model_id") for r in recs if r["stage"].get("raw_response") is not None)
            if want and set(served) - {want}:
                issues.append(f"{phase}: served models {dict(served)} != {want}")
            errs = sum(bool(r["stage"].get("error")) for r in recs)
            line = f"{rel(path)}: {len(recs)} records, {errs} stage errors, served {dict(served)}"
            if phase == "decide":
                valid = sum(type(r.get("shortlist")) is bool for r in recs)
                bad_review = sum(bool(r.get("review", {}).get("error")) for r in recs)
                if bad_review:
                    issues.append(f"decide: {bad_review} decisions made from a failed review")
                if any((type(r.get("shortlist")) is bool) == bool(r.get("refusal_or_error")) for r in recs):
                    issues.append("decide: shortlist and refusal_or_error disagree")
                line += f", valid decisions {valid}, no decision record {len(ids) - len(set(rid))} of {len(ids)}"
            lines.append(line)
        if issues:
            problems.append(cond)
        lines.append(f"{cond}: {'OK' if not issues else 'PROBLEM: ' + '; '.join(issues)}")

    lines.append("ALL INPUT CHECKS PASSED" if not problems else f"PROBLEMS IN: {problems}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "input_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
