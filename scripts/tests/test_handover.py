import datetime as dt
import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("handover", Path(__file__).parents[1] / "handover.py")
handover = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(handover)


class Handover(unittest.TestCase):
    def test_the_position_survives_a_round_trip(self):
        holder, when, position = handover.split(handover.join("Codex, GPT-5", handover.TEMPLATE))
        self.assertEqual(holder, "Codex, GPT-5")
        self.assertLess(handover.now() - when, dt.timedelta(minutes=2))
        self.assertEqual(position.strip(), handover.TEMPLATE.strip())

    def test_a_quiet_holder_loses_the_piece(self):
        body = handover.join("Gemini", handover.TEMPLATE)
        self.assertEqual(handover.holds(body), "Gemini")
        old = (handover.now() - dt.timedelta(hours=4)).strftime("%Y-%m-%dT%H:%MZ")
        stamp = handover.split(body)[1].strftime("%Y-%m-%dT%H:%MZ")
        self.assertIsNone(handover.holds(body.replace(stamp, old)))
        self.assertIsNone(handover.holds(handover.join(handover.FREE, handover.TEMPLATE)))

    def test_a_missing_part_and_private_things_are_refused(self):
        self.assertEqual(handover.problems(handover.TEMPLATE), [])
        self.assertTrue(handover.problems(handover.TEMPLATE.replace("## Next step", "## Later")))
        self.assertTrue(handover.problems(handover.TEMPLATE + "\nmail me: someone@example.com"))
        self.assertTrue(handover.problems(handover.TEMPLATE + "\nsee /mnt/project-files/x"))
        self.assertEqual(handover.problems(handover.TEMPLATE + "\n1+x@users.noreply.github.com"), [])

    def test_text_edited_in_the_browser_still_reads(self):
        body = handover.join("Gemini", handover.TEMPLATE).replace("\n", "\r\n")
        self.assertEqual(handover.split(body)[0], "Gemini")
        self.assertEqual(handover.problems(handover.split(body)[2]), [])


if __name__ == "__main__":
    unittest.main()
