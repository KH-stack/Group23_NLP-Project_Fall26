"""Run smoke or full V0 sequentially using one local GPU server at a time."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--cache", default="/content/verifier_models")
    p.add_argument("--output-dir", default=None, help="Persistent directory for checkpoints")
    p.add_argument("--control", action="store_true")
    p.add_argument("--reviewer", choices=["mistral", "llama"], default="llama")
    args = p.parse_args()
    os.chdir(ROOT)
    py = sys.executable
    def run(*cmd):
        subprocess.run([py, *map(str, cmd)], check=True)
    condition = "V0_Qwen_v6" if args.control else f"V0_{args.reviewer.capitalize()}_v6"
    out = (Path(args.output_dir) if args.output_dir else ROOT / "outputs/verifier") / condition
    out.mkdir(parents=True, exist_ok=True)
    common = ["--split", "core_900", "--output-dir", str(out.parent)]
    if not args.control:
        common += ["--reviewer", args.reviewer]
    if args.control:
        common.append("--control")
    if args.mode == "smoke":
        common += ["--ids", "colab/verifier_smoke_ids.txt"]
    else:
        decisions = out / "decide.jsonl"
        if not decisions.exists():
            raise SystemExit("Run and inspect the smoke test before full mode.")
        saved = [json.loads(line) for line in decisions.read_text(encoding="utf-8").splitlines() if line.strip()]
        smoke_ids = set(Path("colab/verifier_smoke_ids.txt").read_text(encoding="utf-8").split())
        by_id = {r["candidate_id"]: r for r in saved}
        if not smoke_ids <= set(by_id) or any(type(by_id[k].get("shortlist")) is not bool for k in smoke_ids):
            raise SystemExit("Smoke decisions are incomplete. Inspect errors before full mode.")
    pid_file = Path(args.cache) / "server.pid"
    if pid_file.exists():
        run("colab/stop_verifier_model.py", "--cache", args.cache)
        time.sleep(3)
    for model, manifest, phase in [
        ("qwen" if args.control else args.reviewer,
         "reference_qwen/manifest.json" if args.control else f"manifests/{args.reviewer}.json", "review"),
        ("qwen", "reference_qwen/manifest.json", "decide"),
    ]:
        run("colab/start_verifier_model.py", model, "--binary", args.binary,
            "--manifest", manifest, "--cache", args.cache)
        try:
            import shutil
            shutil.copy2(Path(args.cache) / (model + "_runtime.json"), out / (phase + "_runtime.json"))
            run("run_verifier.py", "--phase", phase, *common)
        finally:
            run("colab/stop_verifier_model.py", "--cache", args.cache)
            time.sleep(3)
    run("evaluate_verifier.py", "--decisions", out / "decide.jsonl", "--output", out / "summary.json")
    records = [json.loads(line) for line in (out / "decide.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    print("Decision records:", len(records), "valid:", sum(type(r.get("shortlist")) is bool for r in records))
    expected = 5 if args.mode == "smoke" else 900
    if sum(type(r.get("shortlist")) is bool for r in records) < expected:
        raise SystemExit("Incomplete results. Inspect review.jsonl and decide.jsonl before proceeding.")


if __name__ == "__main__":
    main()
