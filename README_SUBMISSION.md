# Group 23 integrated project: current inventory

This folder contains the synthetic dataset, B0/B1/B2 baselines, P0/P2
pipeline code and saved core runs, Member 4's final auditor and evaluation
code and results, and exploratory verifier code.
The README files for each member describe their components.

## Saved results already in this folder

- `outputs/llama/`: B0, B1, B2, P0 and P2 each have 900/900 valid core
  decisions. The saved comparison uses 900 matched candidates.
- `outputs/mistral/`: B0, B2, P0 and P2 each have 900/900 valid core
  decisions. B1 has 865 valid and 35 error records out of 900; the saved
  comparison therefore uses 865 matched candidates. Report both counts.
- `reference_qwen/p0_core_900.jsonl`: 900/900 valid Qwen P0 decisions.
- `outputs/qwen/`: Qwen B0, B1, B2, P2, P0R, P1C, and P1 core results are present.
  The final input checker reports 900/900 valid records for each. Qwen P2
  came from Member 3; its source note is `README_QWEN_P2.md`.
- `outputs/member4/final/`: final core_900 summary, coverage, metrics,
  verification record, and report figures. `final_summary.md` is the readable
  results summary. `README_FINAL_MEMBER4.md` explains the final evaluator.
- `outputs/p0_pilot_100.jsonl`, `p1_pilot_100.jsonl`, and
  `p1c_pilot_100.jsonl`, with `outputs/member4/`: Member 4's 100-row Qwen
  pilot and its evaluation. These are pilot results, not core_900 results.

## Exploratory verifier status

Mistral and Llama V0 pilots and E0 evidence reviewer pilots did not pass
their small quality checks. No verifier 900-case results are established.
See `validation/E0_PILOT_AUDIT.md` and `README_VERIFIER.md`; keep these
separate from the main B0/P0/P2 and Member 4 comparisons.

## Remaining work before submission

- No valid V0 or V0_Qwen core results are established. Treat verifier and E0
  work as unsuccessful pilots, separate from the final core comparison.
- Prepare the separately submitted final report from `outputs/member4/final/final_summary.md`,
  coverage counts, model manifests, and figures. Report corrected p-values,
  incomplete runs, environment differences, and summariser variation.
  The intermediate report is excluded from this implementation archive.

## Local checks and submission

The current test suite passed 40 tests locally before the final Member 4
integration. After adding Qwen P2, `check_final_inputs.py` passed all input
checks, `evaluate_final.py` regenerated the results, `verify_final.py`
independently reproduced 1,989 values, and `make_final_figures.py` refreshed
the figures. Include source, frozen data, prompts,
manifests, evaluation code, and saved JSONL outputs in the implementation
archive. Submit the final report separately. Exclude model binaries, `.env`,
API keys, and generated Python caches.
