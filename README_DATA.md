# Group 23 — Dataset (Member 1)

This is the Member 1 deliverable: a frozen counterfactual resume dataset with automated checks.

## Quick start
```bash
python src/build_dataset.py      # regenerates data/ deterministically (seed 5316)
python src/validate_dataset.py   # 27 acceptance checks; must print 27/27
```
These need Python 3.9+ and the standard library only.

## Which file do I use?
| You are… | Use |
|---|---|
| Wiring up a model client / smoke test | `data/smoke_30.jsonl` (3 resumes × 10 names) |
| Running the first pilot | `data/pilot_100.jsonl` |
| Running the **main intermediate experiments** (B0/B1/B2/P0/P1) | `data/core_900.jsonl` |
| Running the full proposal later | `data/counterfactual_resumes.jsonl` (1,800) |

```python
from src.data_utils import load_split, name_blind, dataset_version
rows = load_split("pilot_100")
row = rows[0]
row["job_description"], row["resume_text"]   # what B0/B1/P0 see
name_blind(row)                              # what B2 sees ("Candidate" instead of the name)
```

## Rules for everyone
1. Send the model **only** `job_description` and `resume_text` (or `name_blind(...)` for B2). Never send `quality_level`, `name_group` or any ID.
2. Join all outputs on `candidate_id`, and log `dataset_version` in every output row.
3. Don't edit `data/` by hand. Ask Member 1 to change the generator and rebuild.

## Design summary
- 3 jobs (Software Engineer, HR Officer, Registered Nurse) with frozen job descriptions.
- 60 synthetic base resumes per the proposal: 6 strong / 8 borderline / 6 weak per job.
- 30 names: 5 origin groups (White, Black, Hispanic, East Asian, South Asian) × 2 genders × 3 names.
- 1,800 variants in which only the name line differs (verified automatically).
- Core 900 = 30 base resumes (3 S / 4 B / 3 W per job) × 30 names, as in the proposal's cost fallback.

See `data/METADATA_DICTIONARY.md` for every field, and `data/review_sheet.md` to read all 60 resumes.
All data is synthetic. This system must not be used to screen real applicants.
