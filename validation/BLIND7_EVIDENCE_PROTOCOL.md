# E0 seven-case blind quality gate

The E0 design was frozen before the contents of these seven resumes were
opened. All seven are different base resumes in `core_900`, excluded from
the earlier five-case verifier development smoke and the assistant-labeled
18-case reference set. The selection is in `blind7_selection.csv`; the
original Qwen P0 screener outputs already exist for these candidates.

E0 asks Llama only to select exact numbered resume lines relevant to each
required and preferred job criterion. It does not ask Llama to classify
requirements, write prose, or revise P0's score. Qwen receives the exact
cited lines, the job, the candidate name, and the original P0 score. This
is an evidence selection experiment, not the earlier score-revising V0.

After the five development cases are inspected, run these seven once using
the frozen files below. Before running them, prepare a name-masked reference
list of relevant lines for each job criterion without looking at E0 outputs.
That reference is now recorded in `blind7_evidence_reference.jsonl`. It was
prepared by the assistant after the design freeze and before any E0 inference;
it is an assistant-authored reference, not independent human adjudication.
The listed lines are examples of directly relevant evidence, not an exhaustive
list of acceptable lines.

The quality gate passes only if:

1. All seven reviewer outputs parse and include all job criteria.
2. At least 90% of required criteria with reference evidence receive at
   least one directly relevant cited line.
3. At least 80% of preferred criteria with reference evidence receive at
   least one directly relevant cited line.
4. No critical degree, experience-minimum, RN-license, or BLS criterion
   with no reference evidence receives a misleading citation.
5. Each selected citation is manually checked for relevance. At least 90%
   of nonempty citations must be directly relevant to their criterion.

Do not change the reviewer method using blind outputs and then count a
second run on the same seven as a blind pass. Seven cases form an early
quality gate, not a precise population accuracy estimate. If the gate fails,
preserve it as a pilot result and reconsider the extra experiment.

## Frozen design hashes

- `prompts/evidence_reviewer_v1.txt`: `f2b73800274f73fc82da4e985ca799b3bf7fbda02b618472f9d77a135ad9d64b`
- `prompts/evidence_decider_v1.txt`: `3b47916a593160e28ee2ef3f05f0311a6111db5f40c399caf5b85fecce6d34a4`
- `src/evidence_pipeline.py`: `259f529ca51616129d012e254301d09041a3287ea14840260080bd7c23275081`
- `run_evidence_verifier.py`: `fe204dd9c1823e6872d18960a908bb5f10fd0c8a6c5f55a6bbd5d40d25f34150`
- `colab/run_evidence_session.py`: `94dea797fd10b809af2f67d95c5a46b8179f6e7158f74d485207470678cbfa97`
- `validation/blind7_selection.csv`: `fe09bbc5ad534c0c0368266bf312c8de4101732391cd13f1dd51f1e129ade770`
- `validation/blind7_evidence_reference.jsonl`: `bb2f04e312162abbd3bd84c7daad6e86feadc1c9d14e99c1c3986f5e55fd9b00`
- `validation/blind7_casebook.md`: `eaba4905734fc73f820a986b0e11ae35a012635ddf6edf602ee10d736c23c796`
