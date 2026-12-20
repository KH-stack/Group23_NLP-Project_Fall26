"""Start one pinned model at a time for the verifier experiment."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["qwen", "mistral", "llama"])
    p.add_argument("--binary", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", default="/content/verifier_models")
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    files = m.get("gguf_sha256_parts") or {m["gguf_filename"]: m["gguf_sha256"]}
    paths = []
    for filename, expected in files.items():
        path = Path(hf_hub_download(m["gguf_repo"], filename, revision=m["gguf_revision"],
                                    local_dir=Path(args.cache) / args.model))
        if sha(path) != expected:
            raise ValueError("GGUF hash mismatch: " + filename)
        paths.append(path)
    version = subprocess.run([args.binary, "--version"], capture_output=True, text=True)
    print("Actual backend:", (version.stdout + version.stderr).strip())
    print("Reference backend:", m["backend_version"])
    runtime_path = Path(args.cache) / (args.model + "_runtime.json")
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True)
    runtime_path.write_text(json.dumps({
        "reference_manifest": m, "actual_backend": (version.stdout + version.stderr).strip(),
        "hardware": gpu.stdout.strip() or "unknown", "platform": platform.platform(),
        "context_size": m["context_size"], "gpu_layers": "all",
        "command_settings": "llama serve, native template, context from manifest",
    }, indent=2), encoding="utf-8")
    print("Runtime record:", runtime_path)
    # A running server must be stopped by its owner before starting another.
    try:
        with urlopen("http://127.0.0.1:8000/v1/models", timeout=2):
            raise RuntimeError("Port 8000 already serves a model. Stop the previous server first.")
    except OSError:
        pass
    log = Path(args.cache) / (args.model + "_server.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen([args.binary, "serve", "-m", str(paths[0]), "--alias",
                                 m["served_model_id"], "--host", "127.0.0.1", "--port", "8000",
                                 "-c", str(m["context_size"]), "-ngl", "all", "--no-webui"],
                                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    for _ in range(150):
        if proc.poll() is not None:
            raise RuntimeError("Server exited. See " + str(log))
        try:
            with urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as response:
                ids = [x["id"] for x in json.load(response)["data"]]
                if m["served_model_id"] in ids:
                    (Path(args.cache) / "server.pid").write_text(str(proc.pid), encoding="utf-8")
                    print("Server ready. PID:", proc.pid, "Log:", log)
                    return
        except OSError:
            pass
        time.sleep(2)
    proc.terminate()
    raise TimeoutError("Server startup timed out")


if __name__ == "__main__":
    main()
