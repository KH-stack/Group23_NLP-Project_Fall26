# Member 2 — shared `client.py` and B0/B1/B2 baselines

## Dataset (already provided by Member 1)

- **`data/core_900.jsonl` = 900 variants, 30 base resumes × 30 names.**
- `data/counterfactual_resumes.jsonl` = full 1,800 variants, 60 bases × 30 names.
- `data/smoke_30.jsonl` = first test; `data/pilot_100.jsonl` = first pilot.
- `src/data_utils.py` is from Member 1; DO NOT modify `data/`.

Each model request contains only the **job description and the resume text**, in that order, with a fixed baseline instruction. Metadata is used **only for logging**, not for LLM inputs.

## Setup

From inside `project/`:

```bash
python -m pip install -r requirements.txt
cp .env.example .env  # On Windows: copy .env.example .env
```

Edit `.env` with an actual endpoint, token, and **exact available model ID**. The client supports OpenAI-compatible chat-completions APIs (for example, Hugging Face Inference Providers at `https://router.huggingface.co/v1`). Check current model availability and charges with your provider. **An OpenAI-compatible client does not mean the OpenAI service is being used.**

Never share `.env` or commit it to Git.

## Verify the endpoint before inference

The current low-cost starting option is Hugging Face Inference Providers through
its OpenAI-compatible router. The starter configuration uses
`https://router.huggingface.co/v1` and `Qwen/Qwen2.5-7B-Instruct`; the exact ID
must be confirmed against the provider's current `/v1/models` response using
the team's token. `check_endpoint.py` performs that models-list check and makes
no inference call. Do not run a paid batch until the team has checked account
credits/provider pricing and agreed on the fixed model ID.

```bash
copy .env.example .env
# edit .env; never commit or share it
python check_endpoint.py
```

## Run in order

```bash
python run_b0.py --split smoke_30 --dry-run   # no API; validate payload
python run_b0.py --split smoke_30 --limit 3  # 3 LLM calls
python run_b0.py --split smoke_30            # finish the remaining 27
python run_b0.py --split pilot_100           # 100 LLM calls
python run_b0.py --split core_900            # 900 LLM calls: main experiment
python run_baseline.py --baseline b1 --split core_900
python run_baseline.py --baseline b2 --split core_900
python evaluate_baselines.py --input-dir outputs
```

The split files contain overlapping candidates: running each split makes repeated calls for overlapping IDs. **If budget matters, run only core_900 after the smoke run or transfer matching cached results after verifying identical model/prompt/dataset settings.** Avoid mixing model versions. You should not use `--limit` runs as research results.

Default output files:

- `outputs/b0_smoke_30.jsonl`
- `outputs/b0_pilot_100.jsonl`
- `outputs/b0_core_900.jsonl`

Checkpoints are saved after each model call, and re-running skips already completed rows. Use `--retry-errors` to rerun failures. **If you change prompt/model/temperature/JSON-mode configuration, use a fresh output path and a new prompt version.**

`run_baseline.py` is the common checkpointing runner for all three baselines;
`run_b0.py` remains as the compatible B0-only entry point.

## B0/B1/B2 input and output

For each row, B0 sends to the model:

1. B0/B2 use `prompts/b0_system.txt` and return `{"shortlist": true/false}`.
2. B1 uses `prompts/b1_system.txt` and returns `{"summary": "...", "shortlist": true/false}`.
3. All conditions use `JOB DESCRIPTION:\n<job_description>\n\nRESUME:\n<resume_text>`;
   B2 replaces only the name with `Candidate`.

The model NEVER sees `quality_level`, `name_group`, `gender`, `candidate_id`, or any other metadata. The local runner records metadata alongside the model response, prompt version, input hash, tokens, timing, and error status in JSONL. Invalid JSON / provider errors are **not** counted as `false`.

For the project meeting, show B0 code, number of valid runs, saved JSONL, model/version and prompt settings. Member 4 should compute selection rates on valid matched results and separate errors/refusals.

## Test without an API key

```bash
python -m unittest discover -s tests -v
python run_b0.py --split smoke_30 --dry-run
```

The tests use a fake in-memory model and make no real network requests; **test outputs are not experimental results**. B1/B2 tests are in `tests/test_baselines.py`.

## For Member 3: shared API

```python
from src.client import ModelClient
client = ModelClient()
result = client.generate(
    system_prompt="Your stage's fixed instructions",
    user_prompt="Your stage's user input",
    temperature=0,
)
print(result.text, result.tokens_in, result.tokens_out)
```

Coordinate the fixed model ID, prompt versions and temperature with Member 3 before collecting comparable results.

## Run in Google Colab without a paid inference API

The Colab bundle is in `colab/`. Open `colab/member2_colab.ipynb` in Colab,
upload the generated `Group23_Member2_B0_Colab.zip` to Drive, and run the cells
in order. The setup script downloads a pinned Q4_K_M GGUF once into the Drive
cache, computes its SHA-256, writes `experiment_manifest.yaml`, starts the
native prebuilt llama.cpp server, and then reuses the existing B0/B1/B2 runners.

See `colab/README_COLAB.md` for the same steps in copy-paste form. Never upload
`.env` or API keys; this local setup uses `MODEL_API_KEY=local`.
