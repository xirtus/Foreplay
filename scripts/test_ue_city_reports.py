"""Run with python3 -B -m unittest discover -s scripts -p 'test_ue_city_reports.py'."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ue_city_coverage
import ue_city_deep
import ue_city_inventory
import ue_city_semantics
import verify_ue_city_reports as gate
from test_ue_city_coverage import package


class ReportsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()

    def generate(self, minimal=False):
        root = self.base / "Fixture"
        placement = self.base / "placement.jsonl"
        files = {"Fixture.uproject": b"{}", "Content/A.uasset": package("MassTraffic", "/Game/B")}
        if not minimal:
            files.update({
                "Content/B.umap": package("MassCrowd", "/Game/A"),
                "Content/__ExternalActors__/B/C/DE/F.uasset": package("PCG", "/Game/A"),
                "Intermediate/Extra.uasset": package("RuleProcessor", "/Engine/Unused"),
                "Source/Traffic.h": b"UCLASS() class Test { public: UFUNCTION() void Run(int x); };",
                "Config/Fixture.ini": b"[Test]\nCount=1",
                "Content/Extra.ubulk": b"ABC",
            })
        items = []
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
            items.append({"path": str(path), "bytes": len(data)})
        placement.write_text(json.dumps({"root": str(root), "files": items}))
        self.n, self.size = len(items), sum(i["bytes"] for i in items)
        args = root, placement, self.n, self.size
        reports = [ue_city_inventory.inventory(root, self.n, self.size, placement),
                   ue_city_deep.audit(*args), ue_city_coverage.coverage(*args),
                   ue_city_semantics.scrape(*args)]
        return json.loads(json.dumps(reports))

    def test_real_scanners_and_cli(self):
        reports = self.generate()
        paths = [self.base / f"{i}.json" for i in range(4)]
        for path, report in zip(paths, reports):
            path.write_text(json.dumps(report))
        args = [sys.executable, "-B", gate.__file__, *paths, "--expected-files", str(self.n),
                "--expected-bytes", str(self.size), "--expected-sha256", reports[2]["tree"]["sha256"]]
        result = json.loads(subprocess.check_output(args))
        self.assertEqual((result["shallow_parsed"], result["packages"], result["local_edges"]), (1, 4, 3))
        for invalid in ('{"files":1,"files":1}', '{"files":', '{}'):
            paths[1].write_text(invalid)
            proc = subprocess.run(args, capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(proc.stdout)

    def test_optional_groups_and_digest(self):
        reports = self.generate(minimal=True)
        self.assertEqual(gate.verify(*reports, self.n, self.size)["packages"], 1)
        with self.assertRaises(ValueError):
            gate.verify(*reports, self.n, self.size, "0" * 64)
        with self.assertRaises(ValueError):
            gate.verify(*reports, self.n + 1, self.size)

    def test_mismatches(self):
        shallow, deep, coverage, semantic = self.generate()
        graph = coverage["dependencies"]
        for row, key, wrong in [
            (shallow, "placement_sizes_checked", False),
            (shallow["counts"], "assets", 1),
            (shallow["counts"], "unreadable", 1),
            (deep["totals"], "errors", 1),
            (deep["packages"]["maps"]["tables"], "script_modules_per_package_sum", 0),
            (coverage["by_kind"]["assets"], "sha256", "broken"),
            (coverage["by_kind"]["maps"], "files", True),
            (graph["package_imports"], "local", 0),
            (graph["fanout"], "zero", 100),
            (graph, "table_status", {"summary_only": 4}),
            (graph["reachability"]["MassTraffic"], "direct", 0),
            (graph["reachability"]["Crowd"], "reachable_by_kind", {}),
            (semantic["project"], "files", self.n - 1),
            (semantic["assets"], "packages_by_kind", {}),
            (semantic["content_summary"], "parse_errors", 1),
            (semantic["cpp_source"], "arity", {}),
            (semantic["systems"], "MassTraffic", {}),
        ]:
            with self.subTest(key=key):
                original, row[key] = row[key], wrong
                with self.assertRaises(ValueError):
                    gate.verify(shallow, deep, coverage, semantic, self.n, self.size)
                row[key] = original


if __name__ == "__main__":
    unittest.main()
