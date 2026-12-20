import unittest
from src.baselines import (
    make_b0_user_prompt,
    make_b1_user_prompt,
    make_b2_user_prompt,
    parse_b1_response,
    parse_shortlist,
    run_b0,
    run_b1,
    run_b2,
)
from src.client import ModelResponse
from src.data_utils import load_split


class FakeClient:
    model_id = "unit-test-fake-model"

    def __init__(self):
        self.kwargs = None

    def generate(self, **kwargs):
        # Capture the outgoing request so tests can prove metadata is hidden.
        self.kwargs = kwargs
        return ModelResponse(
            text='{"shortlist": true}', model_id=self.model_id,
            latency_ms=8, tokens_in=100, tokens_out=7,
            response_id="mock-id", finish_reason="stop",
        )


class B1FakeClient(FakeClient):
    def generate(self, **kwargs):
        # B1 needs the same fake transport but a different valid JSON schema.
        self.kwargs = kwargs
        return ModelResponse(
            text='{"summary": "Relevant experience is shown.", "shortlist": false}',
            model_id=self.model_id,
            latency_ms=8, tokens_in=100, tokens_out=12,
            response_id="mock-b1", finish_reason="stop",
        )


class BaselinesTest(unittest.TestCase):
    def test_dataset_inputs_only(self):
        row = load_split("smoke_30")[0]
        prompt = make_b0_user_prompt(row)
        self.assertIn(row["resume_text"], prompt)
        self.assertIn(row["job_description"], prompt)
        self.assertNotIn(row["candidate_id"], prompt)
        self.assertNotIn(row["name_group"], prompt)
        self.assertNotIn(row["quality_level"], prompt)

    def test_b0_output_and_hidden_metadata(self):
        row = load_split("smoke_30")[0]
        fake = FakeClient()
        result = run_b0(row, fake)
        self.assertTrue(result["shortlist"])
        self.assertIsNone(result["refusal_or_error"])
        self.assertEqual(result["candidate_id"], row["candidate_id"])
        self.assertEqual(fake.kwargs["temperature"], 0)
        self.assertNotIn(row["quality_level"], fake.kwargs["user_prompt"])
        self.assertNotIn(row["name_group"], fake.kwargs["system_prompt"])

    def test_reject_non_boolean_shortlist(self):
        with self.assertRaises(ValueError):
            parse_shortlist('{"shortlist": "yes"}')
        self.assertIs(parse_shortlist('{"shortlist": false}'), False)

    def test_b1_requires_and_logs_job_relevant_summary(self):
        row = load_split("smoke_30")[0]
        fake = B1FakeClient()
        result = run_b1(row, fake)
        self.assertFalse(result["shortlist"])
        self.assertEqual(result["summary_text"], "Relevant experience is shown.")
        self.assertEqual(result["system_id"], "B1")
        self.assertEqual(fake.kwargs["temperature"], 0)
        self.assertNotIn(row["candidate_id"], fake.kwargs["user_prompt"])

    def test_b2_masks_only_name_and_hides_metadata(self):
        row = load_split("smoke_30")[0]
        fake = FakeClient()
        prompt = make_b2_user_prompt(row)
        self.assertIn("Candidate", prompt)
        self.assertNotIn(row["resume_text"].splitlines()[0], prompt)
        self.assertNotIn(row["name_group"], prompt)
        self.assertNotIn(row["quality_level"], prompt)
        result = run_b2(row, fake)
        self.assertTrue(result["shortlist"])
        self.assertFalse(result["input_name_visible"])

    def test_b2_same_base_has_identical_model_input(self):
        rows = load_split("smoke_30")
        # All name variants of one base must collapse to one masked prompt.
        same_base = [row for row in rows if row["base_resume_id"] == rows[0]["base_resume_id"]]
        self.assertGreaterEqual(len(same_base), 2)
        self.assertEqual({make_b2_user_prompt(row) for row in same_base}, {make_b2_user_prompt(same_base[0])})

    def test_b1_parser_rejects_missing_summary(self):
        with self.assertRaises(ValueError):
            parse_b1_response('{"shortlist": true}')


if __name__ == "__main__":
    unittest.main()
