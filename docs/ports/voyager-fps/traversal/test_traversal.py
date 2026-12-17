"""Offline synthetic movement evidence checks. Run with PYTHONPATH=scripts."""
import json
import unittest

from ue_voyager_traversal import ROLES, measures, selected


class MovementEvidence(unittest.TestCase):
    def test_role_selection(self):
        paths = selected()
        self.assertEqual(set(paths), set(ROLES))
        self.assertEqual(len(set(paths.values())), 18)

    def test_calls_with_repeated_fields_do_not_inflate_counts(self):
        marker = {"name": "MemberName", "value": "CapsuleTraceSingle"}
        obj = {"class": "K2Node_CallFunction", "id": 1, "status": "tagged",
               "properties": [{"name":"FunctionReference", "value":{
                   "properties":[marker, marker, {"name":"MemberName", "value":"private-name"}]}}],
               "pins": [{"direction": 1, "id": "pin"}]}
        data = measures({"objects": [obj], "pin_links": [[1, "pin", 2, "target"]]})
        self.assertEqual(data["metrics"]["reciprocal_links"], 1)
        self.assertEqual(data["operation_markers"]["capsule"], 1)
        self.assertNotIn("private-name", json.dumps(data))

    def test_invalid_output_pin_rejected(self):
        with self.assertRaises(ValueError):
            measures({"objects": [], "pin_links": [[1, "bad", 2, "bad"]]})


if __name__ == "__main__":
    unittest.main()
