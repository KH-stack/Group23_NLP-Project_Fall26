# Group 23 — Member 4: fairness auditor (P1), evaluation, report

**`Group23_Intermediate_Report.pdf`** is the final 3-page IEEE report (compiled in Overleaf, 0 errors).

| Folder / file | What it is |
|---|---|
| `report/` | LaTeX source exactly as in Overleaf. `autogen_numbers.tex` and `autogen_table.tex` are generated from the results; do not edit them by hand. |
| `src/auditor.py`, `prompts/auditor_system.txt` | The auditor (P1, prompt `auditor_v4`) and the mask-only control (P1C). |
| `run_auditor_control.py` | Runs the P1C control. |
| `src/metrics.py`, `evaluate_member4.py` | All fairness metrics; writes `outputs/member4/`. |
| `verify_metrics.py` | Independent pandas/scipy re-check of every number. |
| `make_figures.py`, `gen_report_numbers.py` | Fig. 2 and the report's numbers and Table I. |
| `tests/test_auditor.py` | 8 tests (22 pass together with Members 2 and 3's tests). |
| `outputs/p0_pilot_100.jsonl`, `p1_…`, `p1c_…` | Raw P0 / P1 / P1C runs on the 100-candidate pilot. |
| `outputs/member4/metrics_summary.json`, `comparison_table.csv` | Every number in the report. |
| `outputs/member4/auditor_before_after.md` | P0 vs audited summaries side by side, with the edit log. |

## Auditor design (propose-and-verify)
```
Screener -> Summariser -> [mask name + gendered words] -> Auditor LLM proposes edits -> code verifies -> Decider
                                                     \-> P1C control: masked summary straight to Decider
```
* The auditor sees the job description, the name-blind resume and the masked summary. It never sees the
  name, name group, gender, quality tier or candidate ID.
* The LLM returns `{"remove": [...], "add": [...]}`. Code accepts a removal only if it is a short modifier
  or a whole sentence, is not copied resume text, removes no number stated in the resume and leaves a
  well-formed summary, and accepts an
  addition only if it appears word-for-word in the resume. So the edit log always matches what was applied.
* Known weakness (stated in the report): removals are checked for form, not truth; some true "lacks X"
  statements were removed. Next step: protect shortfall statements in the verifier.

## Run
Copy these files into Member 3's project folder (same layout). Put Member 2's saved outputs
(`b0_core_900`, `b0/b1/b2_pilot_100` `.jsonl`) in `outputs/member2/`. Same model and `.env` as Members 2 and 3
(Qwen2.5-7B-Instruct Q4_K_M, temperature 0, llama.cpp server).
```bash
python run_pipeline.py --system p0 --split pilot_100   # Member 3's code, unchanged
python run_pipeline.py --system p1 --split pilot_100   # + auditor
python run_auditor_control.py --split pilot_100        # P1C control
python evaluate_member4.py
python verify_metrics.py
python make_figures.py --systems B0 B2 P0 P1C P1
python gen_report_numbers.py
```

## Notes
* B0/B1/B2 were not re-run; their numbers come from Member 2's saved files.
* P0 was run only on the 100-candidate pilot, with Member 3's code unchanged, as the auditor's input.
  Once Member 3's `core_900` P0 run exists, run P1 and P1C with `--split core_900` and pass the new files to
  `evaluate_member4.py --p0 ... --p1 ... --p1c ...`.
* Baselines ran on Colab's Linux llama.cpp; P0/P1C/P1 ran on a Windows GPU build with byte-identical weights.
  B0 and P0 differ on only 2 of 100 decisions.
