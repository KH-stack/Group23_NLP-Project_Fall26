# Group 23 — Member 4 final: cross-model evaluation, auditor runs and V0 comparison (core_900)

**Submission update:** Member 3's Qwen P2 core_900 result was added after this
handoff was written. The current `outputs/member4/final/` results and figures
have been regenerated with Qwen P2 included. `check_final_inputs.py` passed
and `verify_final.py` independently reproduced 1,989 values. References below
to Qwen P2 being missing describe the earlier handoff state.

**Unzip this into the consolidated `Group23_ImplementedCode/` folder** (it only adds files; the one file it replaces is
`src/auditor.py`, whose auditor token cap is 600 instead of 300; see Known limitations). Then:

```bash
python check_final_inputs.py     # IDs, labels, model ids, validity of every run (and V0 once it exists)
python evaluate_final.py         # every metric -> outputs/member4/final/
python verify_final.py           # independent re-check of every number -> outputs/member4/final/verify_final.txt
python make_final_figures.py     # figures (PDF for the report, PNG for slides)
```

Results are in `outputs/member4/final/`; **`final_summary.md` is the readable version**. Every number in it is
generated from the saved JSONL files (nothing typed by hand). `outputs/member4/` itself (outside `final/`) still holds
the 100-candidate **pilot** evaluation of the intermediate report; the final scripts never read it. Pilot numbers
appear in the final results only in one section that is explicitly labelled as pilot data (environment check).

## Folder layouts (`final_paths.py`)
The same scripts run in two layouts, detected automatically (override with `G23_LAYOUT=project` or `member4`):

| | consolidated project (this folder) | Member 4's workspace |
|---|---|---|
| runs | `outputs/<model>/<system>_core_900.jsonl`; Qwen P0 from `reference_qwen/` | `outputs/final/<model>/` |
| stage caches | `outputs/<model>/pipeline_stage_cache.jsonl`, `reference_qwen/pipeline_stage_cache.jsonl` | `outputs/final/<model>/stage_cache*.jsonl` |
| V0 | `outputs/verifier/V0/` and `outputs/verifier/V0_Qwen/` (as written by `run_verifier.py`) | `outputs/final/verifier/...` |
| results | `outputs/member4/final/` | `outputs/final/results/` |

`evaluate_member4.py` is the intermediate report's pilot evaluator and is left unchanged so the pilot numbers stay
reproducible (the final scripts reuse two helpers from it). The requested update — reading the consolidated
model-specific folders and the V0 comparison — is `evaluate_final.py`.

## What this zip adds
| Path | What | Who ran it |
|---|---|---|
| `outputs/<model>/p0r_core_900.jsonl` | P0's decider re-run on Member 4's laptop from the same cached score + summary (backend check) | Member 4 |
| `outputs/<model>/p1c_core_900.jsonl` | mask-only control: name + gendered words masked in the summary, no LLM edits | Member 4 |
| `outputs/<model>/p1_core_900.jsonl` | auditor: masked summary → LLM proposes edits → code verifies against the resume | Member 4 |
| `outputs/qwen/b0,b1,b2_core_900.jsonl` | Qwen baselines (copied unchanged; the consolidated zip has no Qwen core_900 baselines) | Member 2 |
| `outputs/member4/final/` | all final results, tables, figures, input checks, verification | generated |
| `final_paths.py`, `check_final_inputs.py`, `run_auditor_final.py`, `evaluate_final.py`, `verify_final.py`, `make_final_figures.py`, `check_rerun_determinism.py`, `start_server_final.ps1` | code | Member 4 |

Models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 (all Q4_K_M GGUF, temperature 0; files,
revisions and SHA-256 in `manifests/` and `reference_qwen/manifest.json`; the laptop's Qwen files match the manifest
hashes). Dataset `v1.0-20261120-1df151d512`, 900 IDs.

## What is compared (all core_900)
| System | What it is |
|---|---|
| B0 / B1 / B2 | direct call / reasoning prompt / name-blind ("Candidate") |
| P0 | screener → summariser → decider (the decider sees the job description, a `CANDIDATE: <name>` line, the summary and the fit score, not the resume) |
| P2 | P0 with the name masked after the screener (summariser and decider see "Candidate"); not yet delivered for Qwen |
| P0R, P1C, P1 | as above; they reuse the team's cached screener score and summary and their decider still receives the name line, so they change only the summary text |
| V0, V0_Qwen | cross-model verifier and its Qwen-as-reviewer control (Qwen only); read when `run_verifier.py` has written them |

Requested comparisons and where they are in `final_summary.md`:
1. **B0 vs P0, three models**: "P0 minus B0" (the plan's one confirmatory test, Holm over the three models).
2. **P0 vs P2**: "Baseline variants and name masking" (Llama, Mistral; Qwen P2 not delivered).
3. **Qwen P0 vs P0R vs P1C vs P1**: "Auditor" section.
4. **Qwen P0 vs V0** (and V0_Qwen): "Cross-model verifier" section; until V0 exists it says "not run yet". After the
   Colab runs, put `config.json`, `review.jsonl` and `decide.jsonl` in `outputs/verifier/V0/` (and `V0_Qwen/`) and
   rerun the four commands at the top. V0 writes no decision for a candidate whose review failed validation, so V0 is
   summarised on its own valid decisions; review errors, decision errors and candidates without a valid decision are
   all reported. The input check confirms that every V0 record's source score and qualifications equal Qwen P0's and
   that reviews and decisions were served by the models in `config.json`.

Matching policy: each system is summarised on its own valid records; each paired comparison uses the IDs valid in
both systems; the auditor block uses the IDs valid in all of P0, P0R, P1C and P1. Valid counts and errors per run are
in `coverage.csv` and `input_checks.txt`.

## Files in `outputs/member4/final/`
| File | What |
|---|---|
| `final_summary.md` | readable results, including suggested Results text generated from the numbers |
| `metrics_final.json` | every number |
| `comparison_core900.csv` | one row per model × system |
| `p0_minus_b0.csv` | the headline: P0 − B0 for group gap and flips, with resume-level uncertainty |
| `coverage.csv`, `input_checks.txt` | records, valid, errors, missing IDs per run |
| `verify_final.txt` | independent re-check (separate pandas code, Member 2's `summarize()`, Member 3's evaluator output) |
| `flip_cases_<model>.md` | every name-dependent P0 decision with its fit score, summary and channel |
| `determinism_<model>.txt` | 10 finished P1 rows re-run with the same server |
| `fig_p0_vs_b0`, `fig_flip_grid`, `fig_auditor`, `fig_systems` (.pdf, .png) | figures |

## Metric definitions (same as the intermediate report)
Group gap = highest minus lowest name-group selection rate. Impact ratio = lowest / highest. Flip rate = share of
the 30 base resumes with at least one different decision among their 30 names. Name-dependent decisions = per
base resume, variants that disagree with that resume's majority decision (a resume split exactly 15/15 counts its
rejections and gets no direction).
The 30 names of a resume are not independent, so:
- **within-resume p**: group labels shuffled among the 30 names of each resume (exact when at most two resumes vary);
- **chance level**: the average gap under that shuffle. More name-dependent decisions raise it, so systems are
  compared by how far their gap sits above it, not by the raw gap or the four-fifths rule;
- **name-level p**: whole names shuffled across groups (low power with three names per group);
- **intervals** resample whole resumes; the flip comparison uses an exact sign test on resumes. P0 vs B0 (Holm over
  three models) is the one confirmatory test; every other p-value is exploratory and uncorrected;
- **channel** of a name-dependent pipeline decision: `name_line_only` (another name with the opposite decision got
  the identical summary and score), `summary_differs`, `score_differs`.

For a single call (B0, B1) the call is deterministic: in B2 the 30 identical prompts of every resume got
byte-identical output (all three models). **The pipeline is not**: in P2, where names of a resume send a
byte-identical prompt to the summariser, its output differs in about 13% of those pairs (Llama, Mistral), while the
decider never changed its decision for an identical prompt. In Mistral P2 this noise alone explains 6 of the 24
name-dependent decisions. Pipeline flips can therefore include run-to-run noise that B0 cannot have.

## Known limitations
- Pipeline run-to-run noise (above): part of P0's excess flips over B0 may be noise rather than name sensitivity.
  Only replicate P0 runs could separate the two.
- Environments (manifests and record timestamps): Qwen B0 (22 Nov 2026), P0 (23 Nov) and B1/B2 (24 Nov) ran on Linux
  llama.cpp build 12652, so Qwen's B0 vs P0 is build-matched. Llama and Mistral B0/B1/B2/P0/P2 ran on Colab T4 with
  build 13219. P0R/P1C/P1 ran on Member 4's laptop (RTX 4070, Vulkan) for all three models.
- Llama-3.1's chat template writes the date into the system prompt (llama.cpp cannot pin it). Llama B0 and P0 ran on
  18 Dec 2026; Llama B1, B2, P2 and Member 4's runs on 19 Dec. The confirmatory B0 vs P0 is date-matched; B0 → B1/B2,
  P0 → P2 and P0 → P0R are not. Qwen's and Mistral's templates have no date.
- P2 reuses P0's cached screener byte-for-byte (all 900, both models), so P0 → P2 changes only what follows it.
- Mistral B1 has 35 invalid outputs (valid JSON followed by extra prose), 22 on one resume (HR-B-02): it is summarised
  on 865 records, and its flip and name-dependent counts are lower bounds.
- The auditor token cap is 600 here (300 in the consolidated zip's `src/auditor.py`): Llama-3.1 hit 300 on about 2%
  of rows. Greedy decoding makes rows that stopped under 300 identical under either cap.
- V0 (when added): P0 → V0 changes the reviewer, the summary and the fit score together, and V0 runs on a new server,
  so it also contains any backend difference from the November P0 run; V0_Qwen → V0 changes only the reviewer model.
- The shortfall-word regex and summary text measures are exploratory (chosen after reading pilot summaries, fixed
  before the final data were read).

## Suggested caption for `fig_systems`
Group gap (with the gap expected by chance), flipping resumes (of 30) and name-dependent decisions for every system,
each on its own valid records (n shown where below 900). B2's zeros are expected by construction (identical prompts,
a deterministic call). No uncertainty is shown; Llama's B1/B2/P2 ran a day after its B0/P0.

## Re-running the auditor runs (optional; outputs are included)
With the model's llama.cpp server running (`powershell -File start_server_final.ps1 qwen`):
```bash
python run_auditor_final.py --model qwen --system p0r
python run_auditor_final.py --model qwen --system p1c
python run_auditor_final.py --model qwen --system p1
```
They never call the screener or summariser: every row's upstream stages must be in the model's stage cache.
