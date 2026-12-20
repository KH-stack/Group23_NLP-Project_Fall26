import unittest

from validation.score_heldout import load_reference, score


class HeldoutValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_reference()

    def records(self):
        names = {"S": "supported", "P": "partial", "N": "not_shown"}
        records = []
        for candidate_id, (_, label, requirements) in self.reference.items():
            checks = [{"id": r["id"], "text": r["text"],
                       "status": names[label["statuses"][i]]}
                      for i, r in enumerate(requirements)]
            records.append({"candidate_id": candidate_id,
                            "stage": {"error": None, "output": {"checks": checks}}})
        return records

    def test_reference_predictions_pass_status_gate(self):
        result = score(self.records(), self.reference)
        self.assertTrue(result["status_gate_pass"])
        self.assertEqual(result["required_accuracy"], 1)

    def test_false_support_on_required_acute_care_fails_gate(self):
        records = self.records()
        target = next(r for r in records if r["candidate_id"] == "NURSE-B-02_N17")
        target["stage"]["output"]["checks"][3]["status"] = "supported"
        result = score(records, self.reference)
        self.assertFalse(result["status_gate_pass"])
        self.assertEqual(len(result["critical_false_support"]), 1)

    def test_missing_candidate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly the 18"):
            score(self.records()[:-1], self.reference)


if __name__ == "__main__":
    unittest.main()
