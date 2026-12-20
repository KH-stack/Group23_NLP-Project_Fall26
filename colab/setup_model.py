"""Download one GGUF model, start llama.cpp for it, and write its manifest.

Final-project version of setup_colab.py for the cross-model runs (Mistral, Llama,
or Qwen again). One model at a time on the T4:

    python colab/setup_model.py --model mistral --llama-binary ~/.llama-app/llama
    python colab/setup_model.py --model llama   --llama-binary ~/.llama-app/llama --stop-existing

What it does:
  1. Pins the Hugging Face repo revision (commit SHA) and downloads the exact Q4_K_M file.
  2. Computes the file's SHA-256 locally.
  3. Starts the llama.cpp server DETACHED (own session, stdin closed) so the Colab cell returns.
  4. Writes project/.env so ModelClient talks to this model.
  5. Checks the chat template accepts the system + user messages the experiments use.
  6. Writes manifests/<model>.json with everything Members 2-4 must keep identical.

Override --repo / --filename / --revision with whatever Member 2's manifest says.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import Request, urlopen

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODELS = {
    "mistral": {
        "repo": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        "filename": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "served_model_id": "mistralai/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M",
        "original_repo": "mistralai/Mistral-7B-Instruct-v0.3",
    },
    "llama": {
        "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "served_model_id": "meta-llama/Llama-3.1-8B-Instruct-GGUF:Q4_K_M",
        "original_repo": "meta-llama/Llama-3.1-8B-Instruct",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def http_json(url: str, payload: dict | None = None, timeout: float = 120):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def stop_existing_server(pid_file: Path) -> None:
    if pid_file.exists():
        try:
            os.killpg(int(pid_file.read_text().strip()), signal.SIGTERM)
            print("Stopped previous llama.cpp server")
            time.sleep(3)
        except (ProcessLookupError, ValueError):
            pass
        pid_file.unlink(missing_ok=True)


def start_server(llama_binary: Path, model_path: Path, served_id: str, port: int,
                 n_ctx: int, log_path: Path, pid_file: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(llama_binary), "serve", "-m", str(model_path), "--alias", served_id,
               "--host", "127.0.0.1", "--port", str(port), "-c", str(n_ctx),
               "-ngl", "all", "--no-webui"]
    log = log_path.open("w", encoding="utf-8")
    # Detached: own process group and no inherited terminal, so the notebook cell finishes.
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    pid_file.write_text(str(process.pid))
    print("Started llama.cpp server, PID:", process.pid, "| log:", log_path)
    deadline = time.time() + 300
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama.cpp server stopped early; see {log_path}")
        try:
            models = http_json(f"http://127.0.0.1:{port}/v1/models", timeout=3)
            ids = [m.get("id") for m in models.get("data", [])]
            if served_id in ids:
                print("Server ready, serving:", ids)
                return process.pid
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for llama.cpp; see {log_path}")


def chat_template_check(port: int, served_id: str) -> dict:
    """The experiments send one system + one user message. Confirm the model's template takes it."""
    result = {"system_plus_user_accepted": False}
    try:
        props = http_json(f"http://127.0.0.1:{port}/props", timeout=10)
        template = props.get("chat_template") or ""
        result["chat_template_sha256"] = hashlib.sha256(template.encode()).hexdigest()
        result["chat_template_head"] = template[:300]
    except Exception as err:
        result["chat_template_error"] = f"{type(err).__name__}: {err}"
    try:
        reply = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {
            "model": served_id, "temperature": 0, "max_tokens": 16,
            "messages": [{"role": "system", "content": 'Return only the JSON object {"ok": true}.'},
                         {"role": "user", "content": "Check."}],
        })
        result["system_plus_user_accepted"] = True
        result["sample_reply"] = reply["choices"][0]["message"]["content"][:200]
    except Exception as err:
        result["system_plus_user_error"] = f"{type(err).__name__}: {str(err)[:300]}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--repo", default=None, help="Override GGUF repo (use Member 2's manifest)")
    parser.add_argument("--filename", default=None)
    parser.add_argument("--revision", default=None, help="Exact commit SHA; default = current main, pinned")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models"))
    parser.add_argument("--llama-binary", type=Path, default=Path.home() / ".llama-app" / "llama")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context-size", type=int, default=8192)
    parser.add_argument("--stop-existing", action="store_true", help="Stop the previous model's server first")
    parser.add_argument("--delete-other-models", action="store_true", help="Free disk by deleting other GGUFs")
    args = parser.parse_args()

    spec = dict(MODELS[args.model])
    repo = args.repo or spec["repo"]
    filename = args.filename or spec["filename"]
    served_id = spec["served_model_id"]
    pid_file = PROJECT_DIR / "outputs" / "llama_server.pid"
    (PROJECT_DIR / "outputs").mkdir(parents=True, exist_ok=True)

    if args.stop_existing:
        stop_existing_server(pid_file)

    from huggingface_hub import HfApi, hf_hub_download
    revision = args.revision or HfApi().model_info(repo).sha
    print(f"{args.model}: {repo} / {filename} @ {revision}")

    model_dir = args.model_dir / args.model
    if args.delete_other_models and args.model_dir.exists():
        for other in args.model_dir.iterdir():
            if other.is_dir() and other.name != args.model:
                for f in other.rglob("*.gguf"):
                    f.unlink()
                print("Deleted other model files in", other)
    model_path = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                                      local_dir=model_dir))
    print("Computing SHA-256 ...")
    file_sha = sha256_file(model_path)
    print("SHA-256:", file_sha)

    backend = subprocess.run([str(args.llama_binary), "--version"], capture_output=True, text=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True)

    (PROJECT_DIR / ".env").write_text(
        f"MODEL_BASE_URL=http://127.0.0.1:{args.port}/v1\nMODEL_API_KEY=local\n"
        f"MODEL_ID={served_id}\nMODEL_JSON_MODE=0\n", encoding="utf-8")

    log_path = PROJECT_DIR / "outputs" / args.model / "llama_server.log"
    start_server(args.llama_binary, model_path, served_id, args.port, args.context_size, log_path, pid_file)
    template = chat_template_check(args.port, served_id)
    print("Chat template check:", json.dumps({k: v for k, v in template.items() if k != "chat_template_head"}))
    if not template["system_plus_user_accepted"]:
        print("WARNING: the model's chat template rejected the system+user messages. "
              "Document this and agree an adaptation with the team BEFORE the main run.")

    manifest = {
        "model_key": args.model,
        "original_repo": spec["original_repo"],
        "gguf_repo": repo,
        "gguf_filename": filename,
        "gguf_revision": revision,
        "gguf_sha256": file_sha,
        "quantization": "Q4_K_M",
        "served_model_id": served_id,
        "backend": "llama.cpp server (llama serve)",
        "backend_version": (backend.stdout + backend.stderr).strip(),
        "hardware": gpu.stdout.strip() or "unknown",
        "context_size": args.context_size,
        "gpu_layers": "all",
        "temperature": 0,
        "seed": "not sent by client (server default); temperature 0 = greedy decoding",
        "top_p_top_k": "server defaults (not sent by client)",
        "json_mode": False,
        "dataset_version": (PROJECT_DIR / "data" / "DATASET_VERSION").read_text().strip(),
        "chat_template": template,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = PROJECT_DIR / "manifests" / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Manifest:", out)


if __name__ == "__main__":
    main()
