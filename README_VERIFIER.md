# Cross-model verifier, version 6

The current condition is Qwen screener, Llama verifier, Qwen decider. It is
recorded as `V0_Llama_v6`. Earlier Mistral and Llama pilots remain separate.
This version changes the verifier method after the free-form reviews in the
five-case V5 pilot contained unsupported or contradictory claims. Report that
change when describing the experiment; do not pool V5 and V6 results.

V6 reuses each saved Qwen P0 screener assessment. Llama sees the job, named
resume, and original assessment. It labels every required and preferred job
qualification as `supported`, `partial`, or `not_shown`, cites numbered resume
lines for the first two statuses, and gives a 1–10 fit score. The code checks
that all requirements are present and that cited line numbers exist. It then
builds the text sent to Qwen from the exact job requirements, Llama's labels,
and cited resume lines. Llama does not write that text freely. Qwen sees this
text and the reviewed score to make the final shortlist decision. The
optional `--control` uses Qwen as the reviewer with the same V6 method.

The parser establishes structural validity and exact citations, not whether
Llama assigned the right status or score. Inspect every five-case smoke
checklist against the frozen resumes before considering the full 900.

## Inputs and model settings

The Qwen reference outputs and manifest are in `reference_qwen/`. The Llama
manifest is in `manifests/llama.json`. The original Qwen stage objects lack a
served model ID. Source reuse checks the candidate, dataset, model ID,
prompt hash, input hash, and assessment agreement. Confirm with Member 3 that
the reference manifest applies to the original P0 records.

`colab/start_verifier_model.py` downloads and verifies the pinned GGUF files,
starts one native llama.cpp server at a time, and records the actual backend
version and hardware. The helper does not pin the executable itself. Save
the runtime records and server logs with the results.

## Local checks

From the project root:

```bash
python -m unittest discover -s tests
python run_verifier.py --phase check
```

## Colab run

Open `colab/verifier_colab.ipynb` in the Drive project. Run its setup cells,
then its five-candidate smoke cell. It writes to
`outputs/verifier/V0_Llama_v6/`. Inspect `review.jsonl` checklists and
`decide.jsonl` decisions. Only after the checks are satisfactory, run the
full cell. The full run reuses successful V6 smoke records. If the runtime
disconnects, reconnect to the same Drive project and rerun the full cell to
continue. `run_verifier.py --retry-errors` explicitly retries failed records.

Keep the V6 prompt, code, model settings, and dataset fixed for the full run.
Do not silently edit failed reviews. Check coverage and error counts before
interpreting the evaluation in `outputs/verifier/V0_Llama_v6/summary.json`.
