# Do Multi-Agent LLM Pipelines Amplify Bias? A Counterfactual Study of Resume Screening

CS 5316 Natural Language Processing, Fall 2026, Group 23

| Member | Part |
|---|---|
| Manaal Malik | Dataset |
| Haroon Zulfiqar | Single-call baselines (B0, B1, B2) |
| Abdul Ahad Jawad | Multi-agent pipeline (P0, P2) |
| Karar Haider | Fairness auditor (P1, P1C) and evaluation |

## Overview

We test whether a multi-agent LLM pipeline (screener → summariser → decider) makes resume-screening decisions depend more on the candidate's name than a single LLM call does.

The dataset has 30 synthetic resumes × 30 names = 900 resumes (`core_900`). The names cover 5 origin groups × 2 genders × 3 names, and only the name changes between copies of a resume. We ran three open models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3. All were Q4_K_M GGUF at temperature 0, served with llama.cpp.

## Systems

| ID | Description |
|---|---|
| B0 | Single LLM call: job description + resume → shortlist / reject |
| B1 | B0 with a step-by-step reasoning prompt |
| B2 | B0 with the name replaced by "Candidate" |
| P0 | Multi-agent pipeline: screener → summariser → decider |
| P2 | P0 with the name masked after the screener |
| P1 | P0 with a fairness auditor that edits the summary before the decider; edits are checked against the resume |
| P1C | Control for P1: masks the name in the summary, no LLM edits |
| P0R | P0's decider re-run on a second machine (backend check) |

The V0 / E0 verifier experiments (`README_VERIFIER.md`, `README_EVIDENCE_VERIFIER.md`, `validation/`) are exploratory pilots. They are not part of the main results.

## Repository layout

```
data/                    synthetic dataset (core_900, pilot_100, ...), see README_DATA.md
src/                     dataset builder, model client, baselines, pipeline, auditor, metrics
prompts/                 system prompts for every agent
run_*.py                 scripts that call the models
outputs/<model>/         saved model outputs, one JSON record per candidate
reference_qwen/          Qwen P0 run and its stage cache
outputs/member4/final/   final tables, figures and summary (core_900)
manifests/               model files, versions and run settings
colab/                   Colab notebooks used for the runs
tests/                   unit tests
```

## Setup

Python 3.10 or newer (tested on 3.12).

```bash
pip install -r requirements-pipeline.txt
pip install pandas numpy scipy matplotlib
```

Model files are not included. To call a model, start an OpenAI-compatible server (for example llama.cpp's `llama-server`). Then copy `.env.example` to `.env` and set `MODEL_BASE_URL` and `MODEL_ID`.

## Rebuild the results (no model needed)

All model outputs are saved in `outputs/`, so the tables and figures can be rebuilt without a GPU:

```bash
python src/validate_dataset.py        # dataset checks (27/27)
python -m unittest discover -s tests  # unit tests
python check_final_inputs.py          # record counts, errors, candidate IDs
python evaluate_final.py              # tables -> outputs/member4/final/
python verify_final.py                # recomputes every number independently
python make_final_figures.py          # figures -> outputs/member4/final/
```

## Re-run the models (needs a model server)

```bash
python run_b0.py --split core_900
python run_baseline.py --baseline b1 --split core_900
python run_baseline.py --baseline b2 --split core_900
python run_pipeline.py --system p0 --split core_900
python run_pipeline.py --system p2 --split core_900
python run_auditor_final.py --model qwen --system p1     # also p1c, p0r
```

Each part's README has the details: `README_MEMBER2.md` (baselines), `README_MEMBER3.md` (pipeline), `README_FINAL_MEMBER4.md` (auditor and evaluation).

## Main results (core_900)

A resume "flips" if the decision is not the same for all 30 names. A name-dependent decision is one that disagrees with the majority decision for that resume.

| Model | Resumes that flip, B0 → P0 (of 30) | Name-dependent decisions, B0 → P0 | P2 name-dependent decisions |
|---|---|---|---|
| Qwen2.5-7B | 2 → 4 | 7 → 18 | 15 |
| Llama-3.1-8B | 1 → 4 | 3 → 28 | 0 |
| Mistral-7B-v0.3 | 4 → 10 | 30 → 61 | 24 |

- **The pipeline made more resumes name-sensitive in all three models.** None of the increases is significant after Holm correction over the three models (p = 0.75, 0.75 and 0.094).
- **Group gaps in P0 are close to the level expected by chance.** The clearest group effect is in a single call, not the pipeline: Mistral B0 favours female names, 56.0% vs 52.0% shortlisted (name-level p = 0.003).
- **Masking the name after the screener (P2) cut name dependence for Llama and Mistral but barely for Qwen.** It also changed many decisions (Qwen 71, Llama 28, Mistral 97).
- **The auditor (P1) did not clearly reduce name dependence.** Name-dependent decisions went Qwen 18 → 7, Llama 28 → 23 and Mistral 61 → 54, none significant at the resume level. For Qwen and Mistral, most of its changes were reject → shortlist (16 of 17 and 32 of 37).
- **The summariser is not fully deterministic.** About 13–14% of identical prompts give different text, so part of the pipeline's extra name dependence may be run-to-run noise.

Valid records: 900/900 for every run except Mistral B1 (865), Llama P1 (896) and Mistral P1 (883). Full results are in `outputs/member4/final/final_summary.md` and `outputs/member4/final/coverage.csv`.

## Note

All resumes and names are synthetic. This code is for studying bias in LLM pipelines and must not be used to screen real applicants.
