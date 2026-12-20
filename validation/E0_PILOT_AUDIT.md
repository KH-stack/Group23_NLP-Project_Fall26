# E0 evidence verifier pilot: stop decision

This audit is based on the five-case Colab outputs pasted by the project
member. The saved JSONL files remain in their Google Drive project. E0 is an
exploratory extension and is separate from the completed B0/P0 experiments.

## E0 v1

- Llama evidence review: 5/5 structurally valid; Qwen decision: 5/5 valid.
- All five E0 shortlist decisions matched the corresponding saved P0
  decisions. No decision change was observed in this small pilot.
- The SWE borderline review cited a Python-script maintenance line for the
  relational database/SQL criterion, although that line does not mention
  SQL or databases. It cited front-end bug fixing for Git, code review, and
  automated testing, although that line does not mention those activities.
- The SWE strong review selected the section heading `SKILLS` as one of the
  lines for Python/Java proficiency, and an OAuth microservices line rather
  than a direct REST API line for the API criterion.
- The borderline nurse remained shortlisted with the original P0 score of
  7, despite the resume describing a 12-month hospital residency against a
  job requirement of 2+ years in an acute care hospital. E0 retained the
  original P0 score by design; this is an observed limitation, not an E0
  parsing error.

## E0 v2

The V2 prompt was one refinement based on the five V1 development cases.
Llama returned a response for each of the five, but all five used a JSON
object keyed by criterion ID for `citations`; the frozen parser expected an
array. Thus 0/5 reviews parsed and no V2 decisions were saved.

Changing the parser alone would not resolve the content errors. In the raw
V2 responses:

- SWE strong omitted the explicit computer science degree for the degree
  criterion and cited that degree line for years of software experience.
- SWE borderline again cited a Python-script line for SQL and unrelated
  developer/bug-fixing lines for Git, code review, and testing.
- HR weak cited a data-entry/scheduling/phone-etiquette skills line for
  full-cycle recruitment and onboarding.

The Qwen server started and stopped normally during V2. It had no valid
review records to decide, which explains the absent `decide.jsonl` and the
outer Colab `CalledProcessError`.

## Decision

Stop E0 here under the stated development stop rule. Do not run the seven
reserved cases or the full 900 with E0 v1 or v2. Do not treat V1/V2
decisions as evidence of bias reduction. Preserve their prompts, configs,
raw review records, runtime logs, and this audit as exploratory materials.
The project's completed B0/P0 runs and Member 4's primary evaluation remain
the basis for the final results.
