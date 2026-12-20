"""Check provider configuration and model availability without an inference call."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def _load_simple_dotenv(path: Path) -> None:
    """Load the three non-secret config values without requiring dependencies."""
    if not path.exists():
        return
    # Keep this checker dependency-free: the real client uses python-dotenv.
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", default=None,
                        help="Optional exact model ID to check")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _load_simple_dotenv(project_root / ".env")
    base_url = os.getenv("MODEL_BASE_URL", "").strip()
    api_key = os.getenv("MODEL_API_KEY", "").strip()
    model_id = args.expected or os.getenv("MODEL_ID", "").strip()
    if not base_url or not api_key or not model_id or api_key == "your-api-key":
        raise SystemExit("Set MODEL_BASE_URL, MODEL_API_KEY, and MODEL_ID in .env first.")

    # GET /models verifies configuration without spending money on inference.
    request = Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            models = json.load(response)
    except Exception as error:
        raise SystemExit(f"Endpoint model-list check failed: {type(error).__name__}: {error}") from error
    # Convert the provider response into a set for a simple exact-ID lookup.
    available = {item["id"] for item in models.get("data", []) if "id" in item}
    print(f"Endpoint: {base_url}")
    print(f"Configured model: {model_id}")
    if model_id in available:
        print("STATUS: model ID is listed by the endpoint; no inference call was made.")
    else:
        print("STATUS: configured model ID was not listed by the endpoint.")
        # Offer likely alternatives if the configured model is unavailable.
        matches = sorted(item for item in available if "Qwen" in item or "qwen" in item)
        if matches:
            print("Qwen-like IDs currently listed:")
            for item in matches[:30]:
                print(f"  {item}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
