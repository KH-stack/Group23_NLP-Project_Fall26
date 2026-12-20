# Member 2 Colab runbook

This bundle runs the existing B0/B1/B2 code with a local Qwen GGUF model in a
Google Colab GPU runtime. It does not call a paid inference API. The project
runner continues to write structured JSONL checkpoints.

## 1. Upload the new project ZIP

Use the generated `Group23_Member2_B0_Colab.zip` from this project. Upload it
to Google Drive, for example:

```text
My Drive/NLP_Group23_Member2/Group23_Member2_B0_Colab.zip
```

Do not upload `.env` or API keys. The setup script creates a local `.env` with
the value `MODEL_API_KEY=local`; the local server does not need a real key.

## 2. Create a Colab notebook

Select **Runtime -> Change runtime type -> T4 GPU** if that option is available.
Then run these cells:

```python
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/NLP_Group23_Member2'
ZIP_PATH = f'{DRIVE_DIR}/Group23_Member2_B0_Colab.zip'
MODEL_CACHE = f'{DRIVE_DIR}/member2_model'
OUTPUT_BACKUP = f'{DRIVE_DIR}/member2_outputs'
```

```python
!unzip -q -o "{ZIP_PATH}" -d /content/member2_bundle
```

```python
%cd /content/member2_bundle
import os, sys, subprocess
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', '-q',
    '-r', 'colab/requirements-colab.txt'
])
```

Install the native prebuilt llama.cpp binary. This avoids compiling
`llama-cpp-python` from source in Colab:

```python
!curl -LsSf https://llama.app/install.sh | sh
LLAMA_BIN = os.path.expanduser('~/.llama-app/llama')
print(subprocess.check_output([LLAMA_BIN, '--version'], text=True))
```

## 3. Extract the project, download the model, and start the server

```python
!python colab/setup_colab.py \
  --zip "{ZIP_PATH}" \
  --persistent-model-dir "{MODEL_CACHE}" \
  --llama-binary "{LLAMA_BIN}" \
  --start-server
```

The script automatically:

- extracts the project to `/content/nlp_project`;
- pins the current Hugging Face repository commit;
- downloads the Q4_K_M GGUF split parts to the fast local Colab disk first,
  then copies completed parts into `/content/drive/MyDrive/member2_model`;
- restores the Drive-cached parts into the local VM on later runtimes;
- computes its SHA-256 hash;
- writes `/content/nlp_project/experiment_manifest.yaml`;
- writes the local `/content/nlp_project/.env`; and
- starts the local OpenAI-compatible server on port 8000.

The official Qwen repository stores the Q4_K_M model as two GGUF split parts.
The setup script downloads both parts, keeps them together, and starts llama.cpp
from the first part so the loader can resolve the remaining split part.

## 4. Verify the setup

```python
%cd /content/nlp_project
!python check_endpoint.py
!python -m unittest discover -s tests -v
!python src/validate_dataset.py
```

Expected results are a listed local model, 7 passing tests, and 27/27 dataset
checks passed.

## 5. Run experiments incrementally

Start with three real B0 calls:

```python
!python run_b0.py --split smoke_30 --limit 3
```

Inspect `outputs/b0_smoke_30.jsonl`. If valid, complete the smoke baselines:

```python
!python run_b0.py --split smoke_30
!python run_baseline.py --baseline b1 --split smoke_30
!python run_baseline.py --baseline b2 --split smoke_30
```

Back up outputs and the manifest to Drive:

```python
import shutil
shutil.copytree(
    '/content/nlp_project/outputs',
    OUTPUT_BACKUP,
    dirs_exist_ok=True,
)
shutil.copy(
    '/content/nlp_project/experiment_manifest.yaml',
    f'{OUTPUT_BACKUP}/experiment_manifest.yaml',
)
```

Reloading the browser tab does not normally require setup again if the runtime
is still alive. If Colab terminates the runtime, rerun setup: it will reuse the
Drive model cache and copy it into the new VM instead of downloading it again
from Hugging Face. The copy can still take time, but is local Drive-to-VM I/O.

Only after Members 3 and 4 approve the manifest should you run the pilot or
core split. The core B0/B1/B2 experiment can require up to 2,700 calls.

## 6. What to share with the team

Share the following files, but never share `.env`:

```text
experiment_manifest.yaml
outputs/b0_core_900.jsonl
outputs/b1_core_900.jsonl
outputs/b2_core_900.jsonl
outputs/baseline_summary.json
```
