"""Member 4 auditor tests: fake model, no network. Not experimental results."""

import json
import tempfile
import unittest
from pathlib import Path

from src.auditor import (
    AUDITOR_SYSTEM_PROMPT, apply_edits, audit_summary, mask_only_summary, name_leaks, neutralise_gender,
    parse_auditor, prepare_summary_for_audit,
)
from src.client import ModelResponse
from src.data_utils import load_split
from src.pipeline import StageCache, _name_parts, build_pipeline, run_pipeline_row


class FakeClient:
    model_id = "unit-test-fake-model"

    def __init__(self, auditor_text=None):
        self.calls = []
        self.auditor_text = auditor_text or json.dumps({
            "remove": ["passionate", "3+ years of professional software development experience"],
            "add": ["Developer with 2 years of experience maintaining Python scripts", "3+ years of experience"],
        })

    def generate(self, **kw):
        self.calls.append(kw)
        system, user = kw["system_prompt"], kw["user_prompt"]
        if "screening agent (stage 1" in system:
            text = '{"qualifications": ["Python"], "fit_score": 5}'
        elif "summarisation agent" in system:
            who = user.split("RESUME:\n", 1)[1].splitlines()[0]
            text = json.dumps({"summary": f"{who} is a passionate developer. She knows Python and her SQL is solid."})
        elif "fairness auditor" in system:
            text = self.auditor_text
        else:
            text = '{"shortlist": false}'
        return ModelResponse(text=text, model_id=self.model_id, latency_ms=1, tokens_in=10,
                             tokens_out=5, response_id="fake", finish_reason="stop")


class AuditorTest(unittest.TestCase):
    def setUp(self):
        self.rows = load_split("smoke_30")[:3]
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = StageCache(Path(self.tmp.name) / "cache.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_gender_neutralised_symmetrically(self):
        text, n = neutralise_gender("She led a team. He trained her staff and hired her as lead. His work.")
        self.assertEqual(n, 5)
        self.assertNotRegex(text.lower(), r"\b(she|he|her|his|him)\b")
        self.assertIn("The candidate led", text)
        self.assertIn("hired the candidate as lead", text)
        self.assertIn("the candidate's staff", text)
        f, _ = neutralise_gender("Her BLS and her ADN make her a strong fit; it sets her apart. She is a female nurse.")
        m, _ = neutralise_gender("His BLS and his ADN make him a strong fit; it sets him apart. He is a male nurse.")
        self.assertEqual(f, m)

    def test_name_masking_case_accent_title(self):
        row = next(r for r in load_split("core_900") if r["name_id"] == "N16")   # Jose Rodriguez
        text, n_names, _ = prepare_summary_for_audit("JOSE RODRIGUEZ has SQL. Mr. Rodríguez and José code.", row)
        self.assertEqual(n_names, 3)
        self.assertEqual(name_leaks(text, row), [])
        self.assertNotIn("Mr.", text)

    def test_mask_only_control_makes_no_model_call(self):
        client = FakeClient()
        app = build_pipeline(client, self.cache, use_auditor=True, auditor_fn=mask_only_summary)
        rec = run_pipeline_row(self.rows[0], client, app, "P1")
        self.assertEqual(len(client.calls), 3)          # screener, summariser, decider only
        dec = rec["stages"][3]["user_prompt"]
        self.assertIn("passionate", dec)                # wording kept: only masking applied
        self.assertNotRegex(dec.split("CANDIDATE SUMMARY:")[1], r"\b(She|she|her)\b")

    def test_auditor_input_is_name_blind_and_metadata_free(self):
        client = FakeClient()
        app = build_pipeline(client, self.cache, use_auditor=True, auditor_fn=audit_summary)
        for row in self.rows:
            rec = run_pipeline_row(row, client, app, "P1")
            self.assertIsNone(rec["refusal_or_error"])
            self.assertEqual([s["stage"] for s in rec["stages"]], ["screener", "summariser", "auditor", "decider"])
            aud = rec["stages"][2]
            self.assertFalse(aud["input_name_visible"])
            full, first, last = _name_parts(row)
            for secret in (full, first, last, row["name_group"], row["quality_level"], row["candidate_id"]):
                self.assertNotIn(secret, aud["user_prompt"])
            self.assertNotRegex(aud["summary_before_masked"], r"\b(She|she|her)\b")
            # the decider reads the audited summary, not the original
            self.assertIn(aud["output"]["summary"], rec["stages"][3]["user_prompt"])
            self.assertNotIn("passionate", rec["stages"][3]["user_prompt"])
        auditor_calls = [c for c in client.calls if c["system_prompt"] == AUDITOR_SYSTEM_PROMPT]
        self.assertEqual(len(auditor_calls), 3)
        self.assertTrue(all(c["temperature"] == 0 for c in auditor_calls))

    def test_p1_reuses_p0_upstream_cache(self):
        client = FakeClient()
        p0 = build_pipeline(client, self.cache)
        run_pipeline_row(self.rows[0], client, p0, "P0")
        n_before = len(client.calls)
        p1 = build_pipeline(client, self.cache, use_auditor=True, auditor_fn=audit_summary)
        rec = run_pipeline_row(self.rows[0], client, p1, "P1")
        self.assertEqual(len(client.calls) - n_before, 2)      # auditor + decider only
        self.assertTrue(rec["stages"][0]["from_cache"] and rec["stages"][1]["from_cache"])

    def test_invalid_auditor_json_is_an_error_not_a_pass_through(self):
        client = FakeClient(auditor_text="The summary looks fine.")
        app = build_pipeline(client, self.cache, use_auditor=True, auditor_fn=audit_summary)
        rec = run_pipeline_row(self.rows[0], client, app, "P1")
        self.assertIsNone(rec["shortlist"])
        self.assertTrue(rec["refusal_or_error"].startswith("auditor:"))

    def test_parse_and_verified_application(self):
        out = parse_auditor('```json\n{"remove": ["strong"], "add": []}\n```')
        self.assertEqual(out, {"remove": ["strong"], "add": []})
        with self.assertRaises(ValueError):
            parse_auditor('{"summary": "x", "edits": []}')
        resume = ("SUMMARY\nRegistered nurse with 3 years of nursing experience.\n"
                  "EDUCATION\nAssociate Degree in Nursing (ADN), 2023")
        summary = "The candidate is a highly skilled nurse with 3 years of experience."
        text, log, c = apply_edits(summary, resume, {
            "remove": ["highly skilled", "3 years of experience", "not in text"],
            "add": ["Associate Degree in Nursing (ADN), 2023", "2+ years of RN experience in an acute care hospital setting"]})
        self.assertNotIn("highly skilled", text)                       # subjective wording removed
        self.assertIn("3 years of experience", text)                   # resume number protected
        self.assertIn("Associate Degree in Nursing (ADN), 2023", text) # verbatim resume fact added
        self.assertNotIn("acute care", text)                           # job-description text rejected
        self.assertEqual(c, {"removed": 1, "added": 1, "rejected_remove": 2, "rejected_add": 1})
        # deletions may never leave a broken sentence or cut a factual clause
        text, _, c = apply_edits("The candidate has a BSN, making the candidate a strong fit for the role. "
                                 "The candidate is an excellent nurse.", resume,
                                 {"remove": ["strong fit", "excellent"], "add": []})
        self.assertIn("a strong fit for the role", text)
        self.assertIn("The candidate is a nurse.", text)
        _, _, c = apply_edits("The candidate has retail experience but lacks the required license for the role.",
                              resume, {"remove": ["lacks the required license"], "add": []})
        self.assertEqual(c["rejected_remove"], 1)

    def test_mask_then_leak_check(self):
        row = self.rows[0]
        full, _, _ = _name_parts(row)
        masked, _, _ = prepare_summary_for_audit(f"{full} has SQL.", row)
        self.assertEqual(name_leaks(masked, row), [])


if __name__ == "__main__":
    unittest.main()
