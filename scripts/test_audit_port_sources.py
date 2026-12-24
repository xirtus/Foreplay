"""Synthetic launcher logs and trees. No local installations required."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import audit_port_sources as audit


class SourceTests(unittest.TestCase):
    def test_ledger_removals_are_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp)/"ledger"
            ledger.write_text('{"entries":1}\n{"id":1,"files":[{}]}\n{"id":1,"deleted":true}\n!\n')
            records, errors = audit.read_log(ledger)
            self.assertEqual(errors, 1)
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0][1])

    def test_rejected_manifest_records(self):
        for path in ("/other", "/allowed/../other", "/allowed"):
            with self.assertRaises(ValueError):
                audit.expected_files({"files":[dict(path=path, bytes=4)]}, Path("/allowed"))
        item = dict(path="/allowed/a", bytes=4)
        with self.assertRaises(ValueError):
            audit.expected_files({"files":[item,item]}, Path("/allowed"))

    def test_size_mismatch_and_partial_plugins(self):
        manifest = {"Source/a.cpp":4, "Binaries/lib":6, "Intermediate/b":7}
        self.assertEqual(audit.compare({"Source/a.cpp":3},manifest)["state"],"partial")
        self.assertEqual(audit.compare({"Source/a.cpp":4},manifest)["state"],"source retained")
        self.assertEqual(audit.compare({"Source/a.cpp":4,"Binaries/lib":5},manifest)["state"],"partial")
        self.assertEqual(audit.compare({},manifest)["state"],"metadata only")
        self.assertEqual(audit.compare(manifest,manifest,1)["state"],"incomplete scan")

    def test_inventory_does_not_follow_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/"folder").mkdir()
            (root/"folder"/"alias").symlink_to(root)
            self.assertEqual(audit.scan(root/"folder"), ({},1))
            self.assertEqual(audit.scan(root/"folder/alias/folder"), ({},1))

    def test_staging_and_original_receipt_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/".fab-staging").mkdir()
            (root/".fab-staging/pending").write_bytes(b"dummy")
            self.assertEqual(audit.scan(root), ({},1))
        self.assertEqual(audit.destination("next"), audit.OUTPUT/"snapshots"/"next")
        for unsafe in ("..", "x/../indices", "/tmp", "."):
            with self.assertRaises(ValueError):
                audit.destination(unsafe)

    def test_aggregate_redaction_and_ledger_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            flux = audit.installation(home, "@FluidFlux")
            flux.mkdir(parents=True)
            asset = flux/"private-identity.uasset"
            asset.write_bytes(b"dummy")
            log = home/audit.EPIC/"fab/placements.jsonl"
            log.parent.mkdir(parents=True)
            log.write_text(json.dumps(dict(listingUid="196c70cd", root=str(flux), id=1,
                                           files=[dict(path=str(asset),bytes=5)])))
            data = audit.audit(home,home/"engine")
            text = json.dumps(data)+audit.report(data)
            self.assertNotIn("private-identity", text)
            self.assertNotIn(str(home), text)
            self.assertEqual(data["products"][2]["matched"],1)
            bad = copy.deepcopy(data)
            bad["products"][2]["matched"] = 0
            with self.assertRaises(ValueError):
                audit.validate(bad)


if __name__ == "__main__":
    unittest.main()
