import json
import unittest
from types import SimpleNamespace

from src.evidence_pipeline import parse_reviewer, review, decide


class Fake:
    def __init__(self, model_id, text):
        self.model_id = model_id
        self.text = text
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text, model_id=self.model_id,
                               latency_ms=1, tokens_in=2, tokens_out=3)


class EvidenceVerifierTests(unittest.TestCase):
    def setUp(self):
        self.row = {"name_id": "N01", "job_description":
                    "Required qualifications:\n- Python\nPreferred qualifications:\n- Docker",
                    "resume_text": "Emily Walsh\nPython service developer\nDocker user"}
        self.raw = json.dumps({"citations": [{"id": 1, "lines": [2]},
                                             {"id": 2, "lines": [3]}]})

    def test_summary_uses_only_job_and_exact_resume_lines(self):
        parsed = parse_reviewer(self.raw, self.row)
        self.assertIn("Python service developer", parsed["summary"])
        self.assertIn("Docker user", parsed["summary"])
        self.assertNotIn("Emily Walsh", parsed["summary"])

    def test_missing_evidence_is_unknown_not_absence_claim(self):
        raw = json.dumps({"citations": [{"id": 1, "lines": []},
                                        {"id": 2, "lines": [3]}]})
        parsed = parse_reviewer(raw, self.row)
        self.assertIn("No resume line selected by reviewer", parsed["summary"])

    def test_invalid_id_and_line_are_rejected(self):
        for citations in ([{"id": 1, "lines": [2]}, {"id": 1, "lines": [3]}],
                          [{"id": 1, "lines": [99]}, {"id": 2, "lines": [3]}],
                          [{"id": 1, "lines": [2]}]):
            with self.subTest(citations=citations), self.assertRaises(ValueError):
                parse_reviewer(json.dumps({"citations": citations}), self.row)

    def test_limited_routing_and_original_score(self):
        llama = Fake("llama", self.raw)
        qwen = Fake("qwen", '{"shortlist":true}')
        assessment = {"qualifications": ["Python"], "fit_score": 7}
        selected = review(self.row, assessment, llama)
        self.assertIsNone(selected["error"])
        self.assertIn("SCREENING AGENT ASSESSMENT", llama.calls[0]["user_prompt"])
        self.assertNotIn("candidate_id", llama.calls[0]["user_prompt"])
        result = decide(self.row, selected["output"], 7, qwen)
        self.assertTrue(result["output"]["shortlist"])
        self.assertIn("ORIGINAL SCREENING SCORE: 7/10", qwen.calls[0]["user_prompt"])


if __name__ == "__main__":
    unittest.main()
