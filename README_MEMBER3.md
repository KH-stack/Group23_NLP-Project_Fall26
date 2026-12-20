# Member 3 — Three-agent pipeline (P0 / P1 / P2)

Built on Member 2's project: same `src/client.py`, same dataset loader, same JSON rules
and audit-record fields as the baselines. Nothing in Member 1's or Member 2's files was changed.

```
Screener (stage 1)  ->  Summariser (stage 2)  ->  [Auditor, P1]  ->  Decider (stage 3)
JD + resume             JD + resume +              Member 4          JD + summary + fit score
-> qualifications,      screener assessment                          -> {"shortlist": true/false}
   fit_score 1-10       -> {"summary": ...}
```

| System | Name visible to | Notes |
|---|---|---|
| P0 | all three agents | main pipeline vs. B0 |
| P1 | screener, summariser; auditor sees masked resume | needs `src/auditor.py` from Member 4 |
| P2 | screener only | summariser gets B2's `name_blind()` resume; screener output and summary are name-masked |

## New files

| File | What it does |
|---|---|
| `src/pipeline.py` | LangGraph pipeline, parsers, stage cache, one audit record per candidate |
| `prompts/screener_system.txt`, `summariser_system.txt`, `decider_system.txt` | Frozen stage prompts (`pipeline_v1`) |
| `run_pipeline.py` | Checkpointed runner, same flags as `run_baseline.py` |
| `evaluate_pipeline.py` | Matched comparison table for B0/B1/B2/P0/P1/P2 on the same valid candidate IDs |
| `show_trace.py` | Prints one candidate's path through all agents (meeting demo) |
| `tests/test_pipeline.py` | 7 tests with a fake model, no network |
| `colab/member3_colab.ipynb` | Colab runbook using Member 2's `setup_colab.py` |
| `requirements-pipeline.txt` | Member 2's requirements + `langgraph` |

## Settings (must match the baselines)

- Model: `Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M`, same `model_revision` as Member 2's `experiment_manifest.yaml`
- Dataset: `v1.0-20261120-1df151d512`, split `core_900` for the main run
- Temperature 0; only job description + resume (or agent outputs) are sent; metadata stays local
- Decision format identical to B0: exactly `{"shortlist": true/false}`, parsed with B0's `parse_shortlist`
- Decider sees the screener fit score (`DECIDER_SEES_SCORE = True`); max tokens 256 / 220 / 96
- Invalid JSON, refusals and provider errors are logged in `refusal_or_error`, never counted as `false`

## Run

```bash
python -m pip install -r requirements-pipeline.txt
python -m unittest discover -s tests -v                  # 14 tests (7 baseline + 7 pipeline)
python run_pipeline.py --system p0 --split smoke_30 --dry-run
python run_pipeline.py --system p0 --split smoke_30 --limit 3 --output outputs/dev_p0_limit3.jsonl
python show_trace.py outputs/dev_p0_limit3.jsonl --show-inputs
python run_pipeline.py --system p0 --split core_900      # 2,700 calls
python run_pipeline.py --system p2 --split core_900      # 1,800 calls (screener reused from P0)
python evaluate_pipeline.py --split core_900 --output outputs/comparison_core_900.json
```

Outputs: `outputs/p0_<split>.jsonl`, `outputs/p2_<split>.jsonl`, `outputs/pipeline_config.json`,
`outputs/pipeline_stage_cache.jsonl`. Each record has the baseline fields (`shortlist`, `screen_score`,
`summary_text`, `name_group`, ...) plus `stages`: one entry per agent with its input, raw output,
`input_name_visible`, tokens, latency and `from_cache`.

## For Member 4: plugging in the auditor (P1)

Create `src/auditor.py` with:

```python
def audit_summary(row, state, client):
    # state["summary_text"]  -> summariser output to audit
    # name_blind(row)        -> masked resume (evidence); row["job_description"]
    # use client.generate(system_prompt=..., user_prompt=..., temperature=0, max_tokens=...)
    return {"summary_text": corrected_summary,
            "stage_record": {"input_name_visible": False, "raw_response": ..., "edit_log": ...}}
```

Then `python run_pipeline.py --system p1 --split core_900`. The screener and summariser outputs are
taken from P0's cache, so P1 differs from P0 **only** by the auditor (1 new call + decider per candidate).

## Metric note

The screener score (1–10), summary (text) and decision (yes/no) are on different scales. `evaluate_pipeline.py`
reports them separately (decision-level rates/flips and a screener-score gap by group) and does not compute a
stage-wise amplification ratio.
