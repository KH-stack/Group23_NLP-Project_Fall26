import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from src.verifier_pipeline import (parse_verifier, review, decide, verify_source, input_hash,
                                   job_requirements, SCREENER_SYSTEM_PROMPT)
from src.baselines import make_user_prompt
from evaluate_verifier import evaluate
from run_verifier import snapshot, read_lines


class Fake:
    def __init__(self, model_id, text):
        self.model_id, self.text, self.calls = model_id, text, []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text, model_id=self.model_id, latency_ms=1, tokens_in=2, tokens_out=3)


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.row = {"candidate_id": "SWE-S-01_N01", "name_id": "N01",
                    "job_description": "Required qualifications:\n- Python\nPreferred qualifications:\n- Docker",
                    "resume_text": "Emily Walsh knows Python.\nEmily Walsh uses Docker.",
                    "dataset_version": "v"}
        self.obj = {"reviewed_fit_score": 8,
                    "checks": [{"id": 1, "status": "supported", "evidence": [1]},
                               {"id": 2, "status": "supported", "evidence": [2]}]}

    def test_schema_and_quotes(self):
        parsed = parse_verifier(json.dumps(self.obj), self.row)
        self.assertEqual(parsed["evidence"], ["Emily Walsh knows Python.", "Emily Walsh uses Docker."])
        self.assertIn("Required 1: Python", parsed["summary"])
        for change in ({"reviewed_fit_score": True}, {"reviewed_fit_score": 11},
                       {"checks": []}, {"summary": "invented"}):
            with self.assertRaises(ValueError):
                parse_verifier(json.dumps(dict(self.obj, **change)), self.row)

    def test_rejects_bad_check_ids_status_and_evidence(self):
        bad_checks = [
            [{"id": 1, "status": "supported", "evidence": [1]},
             {"id": 1, "status": "supported", "evidence": [2]}],
            [{"id": 1, "status": "maybe", "evidence": [1]},
             {"id": 2, "status": "supported", "evidence": [2]}],
            [{"id": 1, "status": "supported", "evidence": [100]},
             {"id": 2, "status": "supported", "evidence": [2]}],
            [{"id": 1, "status": "not_shown", "evidence": [1]},
             {"id": 2, "status": "supported", "evidence": [2]}],
        ]
        for checks in bad_checks:
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                parse_verifier(json.dumps(dict(self.obj, checks=checks)), self.row)

    def test_routing_and_score(self):
        reviewer = Fake("llama", json.dumps(self.obj))
        qwen = Fake("qwen", '{"shortlist":true}')
        result = review(self.row, {"fit_score": 6, "qualifications": ["Python"]}, reviewer)
        self.assertIsNone(result["error"])
        self.assertIn("SCREENING AGENT ASSESSMENT", reviewer.calls[0]["user_prompt"])
        self.assertIn("REQUIREMENTS TO CHECK", reviewer.calls[0]["user_prompt"])
        self.assertNotIn("candidate_id", reviewer.calls[0]["user_prompt"])
        decision = decide(self.row, result["output"], qwen)
        self.assertTrue(decision["output"]["shortlist"])
        self.assertIn("8/10", qwen.calls[0]["user_prompt"])

    def test_bad_response_is_error(self):
        result = review(self.row, {}, Fake("llama", "not json"))
        self.assertIsNotNone(result["error"])
        self.assertIsNone(result["output"])

    def test_source_hash(self):
        assessment = {"qualifications": ["Python"], "fit_score": 8}
        stage = {"stage": "screener", "prompt_version": "screener_v1",
                   "input_text_hash": input_hash(SCREENER_SYSTEM_PROMPT, make_user_prompt(
                       self.row["job_description"], self.row["resume_text"])),
                 "output": assessment}
        parent = dict(candidate_id=self.row["candidate_id"], dataset_version="v", model_id="qwen",
                      stages=[stage], screen_score=8, qualifications=["Python"])
        self.assertEqual(verify_source(self.row, parent, {"served_model_id": "qwen"}), assessment)
        stage["input_text_hash"] = "wrong"
        with self.assertRaises(ValueError):
            verify_source(self.row, parent, {"served_model_id": "qwen"})

    def test_duplicate_evaluation_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([{"candidate_id": "x"}, {"candidate_id": "x"}], [])

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            path = Path(folder) / "checkpoint.jsonl"
            snapshot(path, {"a": {"candidate_id": "a"}, "b": {"candidate_id": "b"}})
            snapshot(path, {"a": {"candidate_id": "a"}, "b": {"candidate_id": "b", "ok": True}})
            self.assertEqual(read_lines(path), [{"candidate_id": "a"}, {"candidate_id": "b", "ok": True}])

    def test_summary_contains_only_requirement_and_cited_resume_text(self):
        row = dict(self.row, resume_text="Emily Walsh knows Python.\nUnrelated resume line.\nEmily Walsh uses Docker.")
        obj = dict(self.obj, checks=[{"id": 1, "status": "supported", "evidence": [1]},
                                     {"id": 2, "status": "supported", "evidence": [3]}])
        parsed = parse_verifier(json.dumps(obj), row)
        self.assertNotIn("Unrelated resume line", parsed["summary"])
        self.assertIn("Emily Walsh uses Docker", parsed["summary"])

    def test_llama_prose_before_json_is_recorded_as_valid_object(self):
        raw = "Based on the resume, here is my review.\n\n" + json.dumps(self.obj)
        self.assertEqual(parse_verifier(raw, self.row)["reviewed_fit_score"], 8)
        with self.assertRaisesRegex(ValueError, "unexpected text after"):
            parse_verifier(raw + '\n{"another": 1}', self.row)

    def test_many_valid_evidence_lines_are_retained(self):
        row = dict(self.row, resume_text="\n".join(f"Qualification {i}" for i in range(15)))
        obj = dict(self.obj, checks=[{"id": 1, "status": "supported", "evidence": list(range(1, 16))},
                                     {"id": 2, "status": "not_shown", "evidence": []}])
        self.assertEqual(len(parse_verifier(json.dumps(obj), row)["evidence"]), 15)

    def test_specialized_experience_is_a_separate_requirement(self):
        row = dict(self.row,
                   job_description="Required qualifications:\n- 2+ years of RN experience in an acute care hospital setting",
                   resume_text="Registered nurse with 3 years of nursing experience, including a 12-month hospital residency.")
        obj = {"reviewed_fit_score": 6,
               "checks": [{"id": 1, "status": "partial", "evidence": [1]}]}
        parsed = parse_verifier(json.dumps(obj), row)
        self.assertIn("partial", parsed["summary"])
        self.assertEqual(job_requirements(row["job_description"])[0]["kind"], "required")
