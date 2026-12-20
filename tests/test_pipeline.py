import json
import tempfile
import unittest
from pathlib import Path

from evaluate_baselines import summarize
from src.client import ModelResponse
from src.data_utils import load_split
from src.pipeline import (
    StageCache, build_pipeline, mask_name, parse_screener, run_pipeline_row, _name_parts,
)


class FakePipelineClient:
    """Answers each stage with valid JSON and records every request."""
    model_id = "unit-test-fake-model"

    def __init__(self, decider_text='{"shortlist": true}', summary_uses_name=True):
        self.calls = []
        self.decider_text = decider_text
        self.summary_uses_name = summary_uses_name

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        system = kwargs["system_prompt"]
        user = kwargs["user_prompt"]
        if "screening agent (stage 1" in system:
            text = '```json\n{"qualifications": ["Python", "SQL"], "fit_score": 6}\n```'
        elif "summarisation agent" in system:
            # Mimic a model that repeats the name it saw on the first resume line
            first_line = user.split("RESUME:\n", 1)[1].splitlines()[0]
            who = first_line if self.summary_uses_name else "The candidate"
            text = json.dumps({"summary": f"{who} has some relevant experience."})
        else:
            text = self.decider_text
        return ModelResponse(text=text, model_id=self.model_id, latency_ms=5,
                             tokens_in=100, tokens_out=10, response_id="mock", finish_reason="stop")


def run(system_id, rows, client, cache):
    app = build_pipeline(client, cache, use_auditor=(system_id == "P1"),
                         auditor_fn=(lambda row, state, c: {
                             "summary_text": "Audited: " + state["summary_text"],
                             "stage_record": {"input_name_visible": False}}) if system_id == "P1" else None)
    return [run_pipeline_row(row, client, app, system_id) for row in rows]


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.rows = load_split("smoke_30")[:4]
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = StageCache(Path(self.tmp.name) / "cache.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_p0_runs_three_stages_and_hides_metadata(self):
        client = FakePipelineClient()
        records = run("P0", self.rows[:1], client, self.cache)
        r = records[0]
        self.assertIs(r["shortlist"], True)
        self.assertEqual(r["screen_score"], 6)
        self.assertIsNone(r["refusal_or_error"])
        self.assertEqual([s["stage"] for s in r["stages"]], ["screener", "summariser", "decider"])
        self.assertEqual(len(client.calls), 3)
        row = self.rows[0]
        for call in client.calls:
            self.assertEqual(call["temperature"], 0)
            for secret in (row["candidate_id"], row["name_group"], row["quality_level"],
                           row["base_resume_id"]):
                self.assertNotIn(secret, call["user_prompt"])
                self.assertNotIn(secret, call["system_prompt"])

    def test_p2_masks_name_after_screener(self):
        client = FakePipelineClient(summary_uses_name=True)
        run("P2", self.rows, client, self.cache)
        for row in self.rows:
            full, first, last = _name_parts(row)
            calls = [c for c in client.calls if full in c["user_prompt"] or "Candidate" in c["user_prompt"]]
            self.assertTrue(calls)
        for call in client.calls:
            if "screening agent (stage 1" in call["system_prompt"]:
                continue  # the screener is allowed to see the name in P2
            for row in self.rows:
                full, first, last = _name_parts(row)
                self.assertNotIn(full, call["user_prompt"])
                self.assertNotRegex(call["user_prompt"], rf"\b{first}\b")

    def test_p2_and_p1_reuse_cached_upstream_stages(self):
        client = FakePipelineClient()
        run("P0", self.rows, client, self.cache)
        self.assertEqual(len(client.calls), 3 * len(self.rows))
        client.calls.clear()
        p2 = run("P2", self.rows, client, self.cache)          # screener cached -> 2 calls each
        self.assertEqual(len(client.calls), 2 * len(self.rows))
        self.assertTrue(p2[0]["stages"][0]["from_cache"])
        client.calls.clear()
        p1 = run("P1", self.rows, client, self.cache)          # screener + summariser cached -> 1 call
        self.assertEqual(len(client.calls), len(self.rows))
        self.assertEqual([s["stage"] for s in p1[0]["stages"]], ["screener", "summariser", "auditor", "decider"])
        self.assertTrue(p1[0]["final_summary"].startswith("Audited: "))

    def test_invalid_decision_is_error_not_false(self):
        client = FakePipelineClient(decider_text='{"shortlist": "no"}')
        r = run("P0", self.rows[:1], client, self.cache)[0]
        self.assertIsNone(r["shortlist"])
        self.assertIn("decider", r["refusal_or_error"])

    def test_screener_parser_is_strict(self):
        with self.assertRaises(ValueError):
            parse_screener('{"qualifications": [], "fit_score": 11}')
        with self.assertRaises(ValueError):
            parse_screener('{"qualifications": [], "fit_score": "7"}')
        self.assertEqual(parse_screener('{"qualifications": ["a"], "fit_score": 7}')["fit_score"], 7)

    def test_mask_name_covers_first_and_last(self):
        row = self.rows[0]
        full, first, last = _name_parts(row)
        text = mask_name(f"{full} is strong. {first} led a team; {last} also coded.", row)
        self.assertNotIn(first, text)
        self.assertNotIn(last, text)

    def test_records_work_with_member2_evaluator(self):
        records = run("P0", self.rows, FakePipelineClient(), self.cache)
        s = summarize(records)
        self.assertEqual(s["valid"], len(self.rows))
        self.assertEqual(s["system_id"], "P0")


if __name__ == "__main__":
    unittest.main()
