import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from ue_behavior_index import source, configuration, extract, receipt


class Relationships(unittest.TestCase):
    def test_lexical_not_execution(self):
        text = """
          void Driver::Prepare() {
            ExecutionOrder.ExecuteAfter.Add(Step::Reserve::StaticClass()->GetFName());
            Query.AddRequirement<Speed>(EMassFragmentAccess::ReadOnly, EMassFragmentPresence::Optional);
            Query.AddTagRequirement<Moving>(EMassFragmentPresence::All);
            Queue(); Queue(); /* Obscure(); */
            if (Ready()) { Query.ForEachEntityChunk(Tick); }
            auto l = [](auto& s) { return s.GetMutableFragmentView<Position>(); };
            const char* secret = "do not save this payload, or Bogus()";
          }
          void Driver::Advance() { Changed.Broadcast(); }
        """
        data = source(text)
        self.assertEqual([r[-1] for r in data["scopes"]], ["Prepare", "Advance"])
        self.assertIn([0, "", "Queue", 2], data["calls"])
        self.assertEqual(data["schedule"][0][2:], ["ExecuteAfter", "Add", "Step::Reserve"])
        self.assertEqual(data["requirements"][0][-3:], ["Speed", "ReadOnly", "Optional"])
        self.assertEqual(data["typed_access"][0][1:], [0, "GetMutableFragmentView", "Position"])
        self.assertEqual(data["events"][1][1:], [1, "Changed", "Broadcast"])
        for value in ("Obscure", "Bogus", "payload"):
            self.assertNotIn(value, json.dumps(data))

    def test_no_unrelated_config_values(self):
        data = configuration("""[/Script/Sample.Traffic]
bAutoRegisterWithProcessingPhases=false
MaxSpeed=28.3
MyTitle=999
PasswordThreshold=114
FeatureLimit=private
;DelaySpeed=17
[Secrets]
TopSpeed=22
""")
        self.assertEqual([v[-1] for v in data["parameters"]], ["false", "28.3"])

    def test_anchor_every_row_to_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b"void Sample::Ex() { Tick(); }"
            (root / "src.cpp").write_bytes(data)
            files = {"src.cpp": ("code", len(data), hashlib.sha256(data).hexdigest())}
            result = extract(root, files)
            def check():
                return receipt(gzip.compress(json.dumps(result).encode()), files, "test")
            self.assertEqual(check()["counts"]["call_sites"], 1)
            result["src.cpp"]["calls"][0][0] = 56
            with self.assertRaises(ValueError):
                check()
            (root / "src.cpp").write_bytes(data.replace(b"Tick", b"Step"))
            with self.assertRaisesRegex(ValueError, "Source changed"):
                extract(root, files)
            result.clear()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                check()


if __name__ == "__main__":
    unittest.main()
