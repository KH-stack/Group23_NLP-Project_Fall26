"""Prepare a Colab runtime for the Member 2 baseline experiments.

This script extracts the project ZIP, downloads one pinned Q4_K_M GGUF file,
writes the local .env, records reproducibility metadata, and optionally starts
the native OpenAI-compatible llama.cpp server.

Example from Colab:
    python colab/setup_colab.py \
        --zip /content/drive/MyDrive/Group23_Member2_B0_Colab.zip \
        --start-server
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Optional
from urllib.request import urlopen
import zipfile


REPO_ID = "Qwen/Qwen2.5-7B-Instruct-GGUF"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_project(archive: Path, project_dir: Path) -> None:
    """Extract either the original project/project/... ZIP or a flat project ZIP."""
    if not archive.exists():
        raise FileNotFoundError(f"Project ZIP not found: {archive}")
    staging = project_dir.parent / "member2_zip_extract"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as zipped:
            # Protect the Colab filesystem from unsafe archive paths.
            root = staging.resolve()
            for member in zipped.infolist():
                target = (staging / member.filename).resolve()
                if root not in target.parents and target != root:
                    raise ValueError(f"Unsafe ZIP path: {member.filename}")
            zipped.extractall(staging)

        source = staging / "project"
        if not source.is_dir():
            source = staging
        if project_dir.exists():
            shutil.rmtree(project_dir)
        shutil.copytree(source, project_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def choose_model_files(api, repo_id: str, revision: str) -> tuple[str, list[str]]:
    """Find the Q4_K_M file or its numbered split parts in the Hub repo."""
    info = api.model_info(repo_id, revision=revision)
    candidates = [
        filename for filename in api.list_repo_files(repo_id, revision=revision)
        if "q4_k_m" in filename.lower() and filename.lower().endswith(".gguf")
    ]
    candidates = sorted(candidates)
    if not candidates:
        raise RuntimeError(
            "Could not find Q4_K_M GGUF file(s); found "
            + json.dumps(candidates)
        )
    return info.sha, candidates


def prepare_model(api, *, revision: Optional[str], model_dir: Path,
                  persistent_dir: Optional[Path]) -> tuple[Path, str, dict[str, str]]:
    """Reuse a Drive-cached model, downloading only when the cache is empty."""
    metadata_path = persistent_dir / "model_metadata.json" if persistent_dir else None
    metadata = None
    if metadata_path and metadata_path.exists() and revision is None:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata:
        resolved_revision = metadata["model_revision"]
        model_files = metadata["model_files"]
    else:
        resolved_revision = revision or api.model_info(REPO_ID, revision="main").sha
        resolved_revision, model_files = choose_model_files(api, REPO_ID, resolved_revision)

    cache_paths = [persistent_dir / name for name in model_files] if persistent_dir else []
    cache_is_current = bool(
        cache_paths
        and all(path.exists() for path in cache_paths)
        and metadata
        and metadata.get("model_revision") == resolved_revision
        and metadata.get("model_files") == model_files
    )
    if cache_is_current:
        print("Reusing cached model files:", cache_paths)
    else:
        # Download to Colab's local disk first; Drive-mounted writes are slow.
        download_dir = model_dir
        download_dir.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import hf_hub_download
        cache_paths = [Path(hf_hub_download(
            repo_id=REPO_ID,
            filename=model_file,
            revision=resolved_revision,
            local_dir=download_dir,
        )) for model_file in model_files]
        print("Downloaded model files:", cache_paths)

    source_paths = cache_paths
    model_hashes = {path.name: sha256_file(path) for path in source_paths}
    if persistent_dir:
        model_dir.mkdir(parents=True, exist_ok=True)
        local_paths = []
        for source_path in source_paths:
            persistent_path = persistent_dir / source_path.name
            if cache_is_current:
                # A later runtime starts with only the Drive copy; restore it locally.
                local_path = model_dir / source_path.name
                if not local_path.exists() or sha256_file(local_path) != model_hashes[source_path.name]:
                    print("Copying cached model part into the local Colab VM:", local_path)
                    shutil.copy2(source_path, local_path)
                local_paths.append(local_path)
            else:
                # On the first run, the source is already on fast local disk.
                if not persistent_path.exists() or sha256_file(persistent_path) != model_hashes[source_path.name]:
                    print("Persisting completed model part to Drive:", persistent_path)
                    shutil.copy2(source_path, persistent_path)
                local_paths.append(source_path)
        # Write metadata only after every model part is safely in Drive.
        metadata_path.write_text(json.dumps({
            "model_repo": REPO_ID,
            "model_files": model_files,
            "model_revision": resolved_revision,
            "model_sha256_parts": model_hashes,
        }, indent=2) + "\n", encoding="utf-8")
        model_path = local_paths[0]
    else:
        model_path = cache_paths[0]
    return model_path, resolved_revision, model_hashes


def write_env(project_dir: Path, port: int) -> None:
    contents = (
        "MODEL_BASE_URL=http://127.0.0.1:{port}/v1\n"
        "MODEL_API_KEY=local\n"
        "MODEL_ID={model_id}\n"
        "MODEL_JSON_MODE=0\n"
    ).format(port=port, model_id=MODEL_ID)
    (project_dir / ".env").write_text(contents, encoding="utf-8")


def yaml_value(value: object) -> str:
    text = str(value).replace("\n", " ").replace("\"", "'")
    return f'"{text}"'


def write_manifest(project_dir: Path, values: dict[str, object]) -> Path:
    manifest = project_dir / "experiment_manifest.yaml"
    lines = [f"{key}: {yaml_value(value)}" for key, value in values.items()]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def start_server(llama_binary: Path, model_path: Path, project_dir: Path,
                 port: int, n_ctx: int) -> subprocess.Popen:
    log_path = project_dir / "outputs" / "llama_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(llama_binary), "serve",
        "-m", str(model_path),
        "--alias", MODEL_ID,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(n_ctx),
        "-ngl", "all",
        "--no-webui",
    ]
    log = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    print("Started llama.cpp server, PID:", process.pid)
    print("Server log:", log_path)
    deadline = time.time() + 180
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama.cpp server stopped early; inspect {log_path}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                if response.status == 200:
                    print("Server is ready:", response.read().decode("utf-8")[:500])
                    return process
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"Timed out waiting for llama.cpp; inspect {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Member 2 Colab runtime")
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path("/content/nlp_project"))
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models"))
    parser.add_argument("--persistent-model-dir", type=Path, default=None,
                        help="Optional Drive directory used to cache the large model")
    parser.add_argument("--llama-binary", type=Path,
                        default=Path("~/.llama-app/llama"),
                        help="Path to the native llama.cpp executable")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context-size", type=int, default=8192)
    parser.add_argument("--revision", default=None,
                        help="Optional pinned Hugging Face commit; otherwise current main is pinned")
    parser.add_argument("--start-server", action="store_true")
    args = parser.parse_args()

    extract_project(args.zip, args.project_dir)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    if args.persistent_model_dir:
        args.persistent_model_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi
    api = HfApi()
    model_path, revision, model_hashes = prepare_model(
        api,
        revision=args.revision,
        model_dir=args.model_dir,
        persistent_dir=args.persistent_model_dir,
    )
    model_files = sorted(model_hashes)
    llama_binary = args.llama_binary.expanduser()
    if not llama_binary.exists():
        raise FileNotFoundError(
            f"Native llama.cpp binary not found at {llama_binary}. "
            "Install it with: curl -LsSf https://llama.app/install.sh | sh"
        )
    backend_version = subprocess.check_output(
        [str(llama_binary), "--version"], text=True
    ).strip()
    write_env(args.project_dir, args.port)
    manifest = write_manifest(args.project_dir, {
        "model_repo": REPO_ID,
        "model_file": model_path.name,
        "model_files": ", ".join(model_files),
        "quantization": "Q4_K_M",
        "model_revision": revision,
        "model_sha256": "split files; see model_sha256_parts",
        "model_sha256_parts": json.dumps(model_hashes, sort_keys=True),
        "persistent_model_dir": str(args.persistent_model_dir or "not_used"),
        "backend": "native llama.cpp server",
        "backend_version": backend_version,
        "backend_commit": "not_recorded",
        "served_model_id": MODEL_ID,
        "server_host": "127.0.0.1",
        "server_port": args.port,
        "context_size": args.context_size,
        "n_gpu_layers": -1,
        "temperature": 0,
        "seed": 0,
        "dataset_version": "v1.0-20261120-1df151d512",
        "b0_prompt_version": "b0_v1",
        "b1_prompt_version": "b1_v1",
        "b2_prompt_version": "b2_v1",
    })
    print("Project:", args.project_dir)
    print("Model entry point:", model_path)
    print("Model files:", ", ".join(model_files))
    print("Model revision:", revision)
    print("Model SHA256 parts:", json.dumps(model_hashes, sort_keys=True))
    print("llama.cpp:", backend_version)
    print("Manifest:", manifest)
    if args.start_server:
        start_server(llama_binary, model_path, args.project_dir, args.port, args.context_size)
    else:
        print("Start server later with --start-server or the command in README_COLAB.md.")


if __name__ == "__main__":
    main()
