# E0 evidence verifier pilot, version 2

**Pilot status: stopped.** V2 produced five malformed review records and
still selected unrelated resume lines. See
`validation/E0_PILOT_AUDIT.md` for the observed failures and stop decision.
The reserved seven cases and full 900 were not run for E0.

E0 is a new exploratory condition: Qwen P0 screener, Llama evidence reviewer,
Qwen decision agent. It is separate from the earlier V0 Mistral/Llama trials.
Those trials asked a reviewer to judge every qualification and revise the
score; the five-case pilots exposed factual mistakes. E0 asks the reviewer
only to select exact resume line numbers relevant to each job criterion.

The code builds the decision agent's text from job criteria and the selected
resume lines. It retains the original P0 fit score. Llama does not write a
free-form summary or assign a new score. A selected line can still be
irrelevant, and an omitted line can hide relevant evidence; inspect both.
The E0 results cannot be described as the original V0 method.

The five previously examined candidates in `colab/verifier_smoke_ids.txt`
are development cases. Version 1 completed the five cases but selected
unrelated lines for some SWE requirements. Version 2 makes one prompt
refinement based on those five outputs and saves to a separate directory.
The seven IDs in `validation/blind7_ids.txt` use different core_900 base
resumes. The assistant read their casebook while making a reference key,
before writing the V2 prompt. They remain useful reserved cases, but they
are not a genuinely blind test for an assistant-designed V2 method.

The source Qwen P0 records and both model manifests are reused unchanged.
The reviewer and decider are run sequentially on one GPU, with config hashes,
checkpoint files, actual backend records, and stage outputs in
`outputs/evidence_verifier/E0_Llama_v2/`. A full run must wait until the
development and reserved checks are reviewed. Seven cases are too few for
a strong accuracy claim; they are an early quality check. If V2 still cites
clearly unrelated lines in the five development cases, stop refining this
approach and report the pilot result.

Local commands from the project root:

```bash
python -m unittest discover -s tests
python run_evidence_verifier.py --phase check
```

Colab uses `colab/run_evidence_session.py --binary PATH --mode smoke` first.
After inspecting its citations, `--mode reserved` runs the seven reserved cases.
The script also supports `--mode full` once both are reviewed. Do not start
full mode simply because the JSON files have the expected row counts.
