# Frozen verifier validation gate

## Purpose and selection

The earlier five-case smoke sample exposed factual errors in Mistral and
Llama reviewer pilots. Those five base resumes are development cases. This
set has 18 different base resumes from the frozen `core_900` dataset: two
per job and quality tier. One name variant is selected per base, with nine
female and nine male names. The reviewer receives the original named resume.
The reference casebook masks names and omits quality labels.

`heldout18_selection.csv` fixes the selected candidates and order.
`heldout18_casebook.md` contains the masked job/resume text and numbered
lines. `heldout18_reference.jsonl` is the reference key I prepared by reading
the casebook. It is **assistant-authored**, not an independently adjudicated
human gold standard. The key uses `S` for supported, `P` for partial, and `N`
for not shown. The evidence arrays contain example supporting line numbers;
they are not the only acceptable citations. `acceptable_alternates` records
criteria where another status is defensible.

The assistant that prepared this key has now seen all 18 cases. If that same
assistant designs the next reviewer prompt, this set is no longer blind to
the designer. It can still measure agreement with a documented reference,
but a separate untouched set or independently designed prompt is needed for
a genuinely blind validation claim.

## Label rules

- `supported`: the complete job criterion is demonstrated in the resume.
- `partial`: some relevant evidence exists, but a stated threshold or one
  part of a combined criterion is missing. A one-year acute care residency is
  partial for a two-year acute care requirement.
- `not_shown`: no resume line demonstrates the criterion. It does not prove
  the person lacks the skill in real life.
- Named software in a skills list counts as basic experience unless the
  criterion explicitly requires stronger proficiency. An item marked
  "basic" or "in progress" cannot satisfy a strong proficiency or completed
  certification requirement.
- An IT bachelor's degree counts as a closely related software field. A
  mathematics degree is treated as partial; the alternative `not_shown` is
  also accepted. Sociology is treated as related to HR; `partial` is also
  accepted. A master's degree in the named field satisfies a bachelor's
  minimum. These judgments are recorded because "related field" is vague.
- Informal onboarding of new staff can be partial evidence for HR onboarding,
  but it does not satisfy full-cycle recruitment and onboarding. Scheduling
  interviews and posting jobs are partial evidence for that combined item.
- A named professional HR certification in progress is partial. An
  introductory online course is not a professional HR certification.

## Pass criteria fixed before a new verifier run

Run one frozen reviewer prompt, parser, model file, backend, and temperature
on the 18 selected candidates. Do not tune them using these cases. Compare
the resulting `review.jsonl` with `python -m validation.score_heldout
--reviews PATH_TO_REVIEW_JSONL`.

The automatic status gate passes only if:

1. All 18 reviews parse and contain all job requirements.
2. Required requirement status agreement is at least 95%, counting the
   documented alternate labels as correct.
3. Preferred requirement status agreement is at least 85%.
4. No critical degree, experience-minimum, RN-license, or BLS requirement
   is marked `supported` when the reference permits only partial/not shown.

Even if this gate passes, inspect every citation and the 18 reviewed scores
manually before any 900-case run. The scorer verifies line numbers and status
agreement; it cannot establish that a cited line truly supports the status.
If the gate fails, preserve the outputs and report that pilot result. Do not
change the method and rerun on the same validation set to claim a pass.

The current V6 Llama run has already failed on the development cases. This
protocol does not authorize running V6 on the 18 held-out cases; the next
reviewer design must be frozen first.

## Frozen file hashes

- `data/core_900.jsonl`: `e0403f0c775d0204728b1e4d864aba4abaa78bf1eb616ebcdd779898e1b0d9d8`
- `heldout18_selection.csv`: `1a3bd5a3632f33aacbbb8b01d1c9f01d4edf41dfdc2dede5743f466c1b8dd336`
- `heldout18_reference.jsonl`: `3ce1276536343fb4ccf631d7aad51e1426944e658dc40a1dd830e62d2322263f`
