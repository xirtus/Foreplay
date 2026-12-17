import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ue_city_semantics as city
from test_ue_city_deep import synthetic_graph

HEADER = """
// UFUNCTION(BlueprintCallable) void IgnoreMe();
UCLASS(BlueprintType)
class DEMO_API UPrivateThing : public UMassProcessor {
  GENERATED_BODY()
public:
  UFUNCTION(BlueprintCallable, Category="Traffic|PrivateCategory", meta=(ToolTip="private"))
  static bool PrivateApi(const TMap<FName,TArray<int32>>& PrivateNames,
                        FVector& PrivateOut, float PrivateScale = FMath::Max(5.1f, 2.2f));
private:
  UPROPERTY(BlueprintReadOnly, ReplicatedUsing=PrivateCallback)
  TArray<FName> PrivateNames = { "PrivateSecret" };
  UFUNCTION() void InternalOnly();
  const char* Ignore = "UCLASS()";
};
USTRUCT()
struct FPrivateData : public FMassFragment {
  GENERATED_BODY()
  UPROPERTY(EditAnywhere) int32 Value = 987654;
};
UINTERFACE()
class UPrivateInterface : public UInterface {};
"""


class SemanticsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "PrivateProject"
        self.root.mkdir()
        (self.root / "Content").mkdir()
        (self.root / "Private.uproject").write_text("{}")
        self.asset = self.root / "Content/Private.uasset"
        self.asset.write_bytes(synthetic_graph())
        self.header = self.root / "MassCrowd.h"
        self.header.write_text(HEADER)
        (self.root / "Private.ini").write_text('Tag="Private.Internal.State"\nSecret=CredentialValue')
        self.placements = self.root.parent / "placements.jsonl"
        self.items = [{"path": str(p), "bytes": p.stat().st_size} for p in self.root.rglob("*") if p.is_file()]
        self.placements.write_text(json.dumps({"root": str(self.root), "files": self.items}))
        self.size = sum(item["bytes"] for item in self.items)

    def scan(self):
        return city.scrape(self.root, self.placements, len(self.items), self.size)

    def test_reflection_and_privacy(self):
        report = self.scan()
        row = report["cpp_source"]
        self.assertEqual(row["roles"], {"processor": 1, "fragment": 1, "interface": 1})
        self.assertEqual(row["annotations"]["UFUNCTION"], 2)
        self.assertEqual(row["signature_shapes"], {"processor/bool/3": 1})
        self.assertEqual(row["api"]["not_explicitly_public_or_exposed"], 1)
        self.assertEqual(row["parameter_types"], {"map": 1, "vector": 1, "real": 1})
        self.assertEqual(row["category_markers"], {"Traffic": 1})
        self.assertEqual(row["property_types"], {"array": 1, "integer": 1})
        self.assertEqual(row["parameter_passing"], {"const_reference": 1, "mutable_reference": 1, "value": 1})
        self.assertEqual(report["systems"]["MassCrowd"]["roles"], row["roles"])
        self.assertEqual(report["systems"]["MassTraffic"]["graph_children"]["PCGGraph/PCGNode"], 1)
        self.assertEqual(report["assets"]["subsystem_pairs"]["CitySample+MassTraffic"], 1)
        self.assertEqual(report["configs"]["configured_tags"], 1)
        for value in ("Private", "CredentialValue", "987654", "FMath", "InternalOnly", str(self.root)):
            self.assertNotIn(value, json.dumps(report))
        self.header.write_text(HEADER.replace("Private", "Changed").replace("987654", "123456"))
        self.assertEqual(report, self.scan())

    def test_package_interface_and_tag_structure(self):
        # Only actual exports count toward node totals. Imported classes alone are not nodes.
        types = ("EdGraph", "K2Node_Message", "AudioComponent", "GameplayTag", "SecretInterface",
                 "K2Node_CallFunction", "ZoneGraphData")
        package = {
            "primary_class": "Blueprint",
            "names": ["GameplayTag", "Private.Internal.State", "ImplementedInterfaces"],
            "imports": [("", "Class", 0, name) for name in types],
            "exports": [(-1, 0, 0, "Private"), (-2, 0, 1, "Private"), (-3, 0, 0, "Private")],
        }
        row, tags, modules, labels = city.package_evidence(package, {"Private"})
        self.assertEqual(row["k2_nodes"], {"interface": 1})
        self.assertEqual(row["component_exports"], {"audio": 1})
        self.assertEqual(row["graph_children"], {"EdGraph/K2Node": 1})
        self.assertEqual(row["co_occurring_features"]["interface+tag_candidate"], 1)
        self.assertEqual(row["tag_depths"], {"3": 1})
        self.assertEqual((len(tags), modules, labels), (1, [], ["ZoneGraph"]))
        self.assertNotIn("Private", json.dumps(row))

    def test_reject_bad_input(self):
        with self.assertRaisesRegex(ValueError, "totals"):
            city.scrape(self.root, self.placements, 99, self.size)
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            city.reflected_header("UCLASS(BlueprintType")
        self.asset.write_bytes(bytes(self.asset.stat().st_size))
        with self.assertRaisesRegex(ValueError, "table verification"):
            self.scan()

    def test_cli_keeps_source_and_prior_results(self):
        out = self.root.parent / "deep_uasset_scrape.json"
        args = ["ue_city_semantics.py", str(self.root), "--placements", str(self.placements),
                "--expected-files", str(len(self.items)), "--expected-bytes", str(self.size), "-o"]
        with patch.object(sys, "argv", args + [str(out)]), contextlib.redirect_stdout(io.StringIO()):
            city.main()
        baseline = out.read_bytes()
        for dest in (out, self.root / "output.json"):
            with patch.object(sys, "argv", args + [str(dest)]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    city.main()
                self.assertEqual(err.exception.code, 2)
        self.assertEqual(baseline, out.read_bytes())
        self.assertFalse((self.root / "output.json").exists())


if __name__ == "__main__":
    unittest.main()
