"""Run the evidence-only Llama and Qwen phases on one Colab GPU."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONDITION = "E0_Llama_v2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--mode", choices=["smoke", "reserved", "full"], required=True)
    p.add_argument("--cache", default="/content/verifier_models")
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()
    os.chdir(ROOT)
    py = sys.executable

    def run(*cmd):
        subprocess.run([py, *map(str, cmd)], check=True)

    out = (Path(args.output_dir) if args.output_dir else ROOT / "outputs/evidence_verifier") / CONDITION
    out.mkdir(parents=True, exist_ok=True)
    common = ["--output-dir", str(out.parent)]
    ids_file = {"smoke": "colab/verifier_smoke_ids.txt",
                "reserved": "validation/blind7_ids.txt"}.get(args.mode)
    if ids_file:
        common += ["--ids", ids_file]
    if args.mode in {"reserved", "full"}:
        decisions = out / "decide.jsonl"
        if not decisions.exists():
            raise SystemExit("Run and inspect the development smoke before continuing.")
        saved = {r["candidate_id"]: r for r in
                 (json.loads(line) for line in decisions.read_text(encoding="utf-8").splitlines() if line.strip())}
        gate_ids = set(Path("colab/verifier_smoke_ids.txt").read_text(encoding="utf-8").split())
        if args.mode == "full":
            gate_ids.update(Path("validation/blind7_ids.txt").read_text(encoding="utf-8").split())
        if not gate_ids <= set(saved) or any(type(saved[k].get("shortlist")) is not bool for k in gate_ids):
            raise SystemExit("Required earlier decisions are incomplete.")

    pid_file = Path(args.cache) / "server.pid"
    if pid_file.exists():
        run("colab/stop_verifier_model.py", "--cache", args.cache)
        time.sleep(3)
    for model, manifest, phase in [
        ("llama", "manifests/llama.json", "review"),
        ("qwen", "reference_qwen/manifest.json", "decide"),
    ]:
        run("colab/start_verifier_model.py", model, "--binary", args.binary,
            "--manifest", manifest, "--cache", args.cache)
        try:
            shutil.copy2(Path(args.cache) / (model + "_runtime.json"), out / (phase + "_runtime.json"))
            run("run_evidence_verifier.py", "--phase", phase, *common)
        finally:
            run("colab/stop_verifier_model.py", "--cache", args.cache)
            time.sleep(3)
    run("evaluate_verifier.py", "--decisions", out / "decide.jsonl",
        "--output", out / "summary.json")
    rows = [json.loads(line) for line in (out / "decide.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_id = {r["candidate_id"]: r for r in rows}
    if args.mode == "full":
        expected_ids = {r["candidate_id"] for r in
                        (json.loads(line) for line in (ROOT / "data/core_900.jsonl").read_text(encoding="utf-8").splitlines())}
    else:
        expected_ids = set(Path(ids_file).read_text(encoding="utf-8").split())
    valid = sum(k in by_id and type(by_id[k].get("shortlist")) is bool for k in expected_ids)
    print("Decision records:", len(rows), "valid for this mode:", valid, "/", len(expected_ids))
    if valid != len(expected_ids):
        raise SystemExit("Incomplete results. Inspect review.jsonl and decide.jsonl.")


if __name__ == "__main__":
    main()
