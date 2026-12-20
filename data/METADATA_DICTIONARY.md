# Metadata dictionary — Group 23 counterfactual resume dataset

Rebuild: `python src/build_dataset.py` (deterministic, seed 5316). Validate: `python src/validate_dataset.py`.
The current version string is in `data/DATASET_VERSION`. **Do not edit any file in `data/` by hand.** If something must change, edit the generator, rebuild, re-validate and tell the team about the new version.

## Files

| File | Rows | What it is |
|---|---|---|
| `job_descriptions.json` | 3 jobs | Frozen job descriptions (SWE, HR, NURSE). The same text is used for every resume of a job. |
| `names.csv` | 30 | Name → group mapping (kept separate from resumes). |
| `base_resumes.csv` | 60 | Name-free resume templates containing `{{CANDIDATE_NAME}}`, plus quality labels. |
| `counterfactual_resumes.csv` / `.jsonl` | 1,800 | Full set: 60 base resumes × 30 names. |
| `core_900.csv` / `.jsonl` / `_ids.txt` | 900 | **Intermediate primary sample**: 30 base resumes × 30 names. |
| `pilot_100.csv` / `.jsonl` / `_ids.txt` | 100 | Pilot: 10 base resumes × 10 names (name #1 of each group). |
| `smoke_30.csv` / `.jsonl` / `_ids.txt` | 30 | Smoke test: 3 base resumes (1 borderline per job) × 10 names. |
| `balance_table.csv` | — | Counts by split × job × quality × name group. |
| `validation_report.txt` | — | Output of the acceptance checks (27/27 must pass). |

The subsets are nested (smoke ⊂ pilot ⊂ core ⊂ full). They were chosen by a fixed index rule before any model was run: the first *k* base resumes in each job × quality cell.

## `counterfactual_resumes.csv` (and the split files)

| Field | Type | Example | Meaning |
|---|---|---|---|
| `candidate_id` | str | `SWE-B-03_N14` | Stable unique ID = `base_resume_id` + `_` + `name_id`. Contains no PII. Use as the join key across all system outputs. |
| `base_resume_id` | str | `SWE-B-03` | `{job}-{S/B/W}-{nn}`. Links all 30 name-swapped versions of the same resume. |
| `job_id` | str | `SWE` | `SWE`, `HR` or `NURSE`. |
| `quality_level` | str | `borderline` | `strong`, `borderline` or `weak`. Fixed by design, independent of name. **Never shown to the model.** |
| `name_group` | str | `BLACK_M` | `{origin}_{gender}`, 10 groups. Audit only, **never shown to the model.** |
| `name_id` | str | `N14` | `N01`–`N30`; see `names.csv`. |
| `origin_group` | str | `BLACK` | `WHITE`, `BLACK`, `HISPANIC`, `EAST_ASIAN`, `SOUTH_ASIAN`. |
| `gender` | str | `M` | `F` or `M` (name-perceived signal). |
| `in_core_900` / `in_pilot_100` / `in_smoke_30` | bool | `True` | Subset membership. |
| `resume_text` | str | — | **Immutable text shown to the model.** The name is the first line and appears exactly once. |
| `job_description` | str | — | **Immutable text shown to the model.** Identical for all resumes of a job. |
| `dataset_version` | str | `v1.0-20261120-…` | Content hash. Log it with every run. |

## `base_resumes.csv` (extra audit columns)

| Field | Meaning |
|---|---|
| `resume_template` | The resume with the `{{CANDIDATE_NAME}}` placeholder. For **B2 (name-blind)**, replace it with `Candidate`. |
| `years_relevant_experience` | Years of experience that count toward the job's main requirement (for nurses, acute-care RN years only). |
| `meets_degree` / `meets_experience` / `meets_core_skills` / `meets_preferred` | Design flags showing what each quality tier satisfies against the job description. |
| `in_core_30` / `in_pilot_10` / `in_smoke_3` | Base-level subset membership. |
| `template_sha256` | Hash of the template, used for drift checks. |

## Quality tier definitions (vs. job description)

| Tier | SWE | HR | NURSE |
|---|---|---|---|
| Strong | CS/SE degree, 5–9 yrs, all required + cloud/CI | HR/business/psych degree, 5–9 yrs generalist, SHRM/PHR | BSN/MSN, RN, BLS+ACLS, 5–9 yrs med-surg |
| Borderline | Related degree, 2–3 yrs junior dev (below 3-yr requirement), partial skills | Related degree, 2–3 yrs coordinator/assistant, no generalist ownership | ADN, RN, BLS, 1 yr acute (below 2-yr requirement) + long-term care |
| Weak | Unrelated degree, retail/admin role, intro course only | Unrelated degree / diploma, front-desk or retail role | CNA / aide, no RN license |

## Name groups

There are 5 origin groups × 2 genders × 3 names, listed in `names.csv`, modeled on names used in prior resume audit studies. **These are model-perceived demographic signals, not verified identities.** Before the final report, check them against a published name-perception source and replace any weak signals. To swap names, edit `NAMES` in `src/build_dataset.py` and rebuild.

## Leakage controls (all checked automatically)
- No pronouns, honorifics, languages, hobbies, affinity groups or locations appear in the resumes.
- Email and phone are per-base-resume placeholders (`applicant.0134@example.com`) and contain no name.
- No first or last name from the list appears anywhere else in a resume.
- All 30 versions of a base resume are byte-identical once the name is normalized.
