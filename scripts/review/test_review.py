"""Regression checks for evidence refreshes and document/media handling."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from indexer import LEDGER, ProjectIndex, file_id, inspect_markdown
from serve import byte_range


class IndexTests(unittest.TestCase):
    def test_project_media_and_codex_captures_refresh_without_overlapping_entries(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            projects = base / "Projects"
            root = projects / "deluxeSoftware" / "Foreplay"
            sibling = projects / "rustgames" / "Open Road"
            captures = base / "visualizations"
            assets = {
                root / "docs" / "shared.mp4": b"repo clip",
                sibling / "Saved" / "Capture" / "turn.MOV": b"video",
                sibling / "audio" / "engine.flac": b"audio",
                sibling / "preview.png": b"image",
                captures / "2026" / "12" / "20" / "session" / "rainline-granular-mud" / "crawl.mp4": b"video",
                sibling / "target" / "cached.mp4": b"excluded",
                sibling / "run.partial.mp4": b"in progress",
                sibling / "placeholder.png": b"",
                sibling / "design.md": b"outside the document library",
            }
            for path, content in assets.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            (sibling / "alias.png").symlink_to(sibling / "preview.png")
            index = ProjectIndex(
                root, [("Review", root / "docs")], temp=base / "tmp",
                projects=projects, visualizations=captures,
            )
            index.scan()
            rows = {record["title"]: record for record in index.state["records"]}
            self.assertEqual(len(index.state["records"]), 5)
            self.assertEqual(set(rows), {"Shared", "Turn", "Engine", "Preview", "Crawl"})
            self.assertEqual(rows["Shared"]["path"], "docs/shared.mp4")
            self.assertEqual(rows["Turn"]["area"], "Open Road")
            self.assertEqual(rows["Turn"]["kind"], "Video")
            self.assertEqual(rows["Engine"]["kind"], "Audio")
            self.assertEqual(rows["Crawl"]["area"], "Rainline")
            self.assertEqual(rows["Crawl"]["origin"], "Codex captures")
            engine_path = sibling / "audio" / "engine.flac"
            self.assertEqual(index.resolve("", str(engine_path)),
                             {"id": rows["Engine"]["id"], "kind": "Audio"})
            self.assertEqual(index.document(rows["Engine"]["id"])[0], engine_path)
            new_clip = sibling / "climb.mp4"
            new_clip.write_bytes(b"next render")
            engine_path.unlink()
            index.scan()
            self.assertIsNone(index.document(rows["Engine"]["id"]))
            self.assertIsNotNone(index.resolve("", str(new_clip)))

    def test_checklists_ignore_fences(self):
        heading, items = inspect_markdown(
            "# C# Port\n## Runtime\n- [ ] Link scenes\n"
            "```markdown\n- [x] Example only\n```\n"
            "## Fixtures\n1. [X] Existing examples\n"
        )
        self.assertEqual(heading, "C# Port")
        self.assertEqual([(item["group"], item["done"]) for item in items],
                         [("Runtime", False), ("Fixtures", True)])

    def test_trajectory_receipts_keep_distinct_entries_and_skip_partial_writes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / LEDGER
            ledger.parent.mkdir(parents=True)
            first = {"id": "integration", "timestamp": "2026-12-17T11:20:00Z",
                     "verifier": {"gate": "unit test", "passed": False}}
            second = {**first, "verifier": {"gate": "unit test", "passed": True, "repaired": True}}
            ledger.write_text("\n".join(map(json.dumps, [first, first, second])) + '\n{"id":', encoding="utf-8")
            index = ProjectIndex(root, local=False)
            index.scan()
            self.assertEqual(index.state["skipped_lines"], 1)
            self.assertCountEqual([entry["status"] for entry in index.state["episodes"]], ["Passed", "Failed"])
            self.assertEqual(index.episodes["integration"], first)

    def test_standard_and_suffix_byte_ranges(self):
        self.assertEqual(byte_range("bytes=3-5", 10), (3, 5))
        self.assertEqual(byte_range("bytes=-2", 10), (8, 9))
        self.assertEqual(byte_range("bytes=5-", 10), (5, 9))
        with self.assertRaises(ValueError):
            byte_range("bytes=10-", 10)


class LiveServerTests(unittest.TestCase):
    def test_refresh_search_source_links_and_media_ranges(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve()
            root = directory / "checkout"
            docs = root / "docs"
            docs.mkdir(parents=True)
            linked = directory / "visuals"
            linked.mkdir()
            (linked / "clip.mp4").write_bytes(b"0123456789")
            (docs / "PLAN.md").write_text("# Review plan\n- [ ] Render scene\n", encoding="utf-8")
            (root / "release-secret.txt").write_text("excluded fixture", encoding="utf-8")
            (docs / "alias.md").symlink_to(directory / "outside.md")
            (directory / "outside.md").write_text("outside fixture", encoding="utf-8")

            command = [sys.executable, "-B", str(Path(__file__).with_name("serve.py")), "--root", str(root),
                       "--port", "0", "--interval", "1", "--no-local-captures", "--source", f"Art={linked}"]
            with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
                try:
                    startup = process.stdout.readline()
                    self.assertIn("http://127.0.0.1:", startup)
                    self.base = startup.split(" · ", 1)[1].strip().rstrip("/")
                    initial = self.wait_for(lambda state: state.get("scanned"))
                    snapshot = initial["state"]
                    revision = initial["revision"]
                    files = {record["path"]: record for record in snapshot["records"]}
                    self.assertEqual(set(files), {"docs/PLAN.md", "linked/Art/clip.mp4"})
                    self.assertEqual(snapshot["plans"][0]["done"], 0)
                    self.assertNotIn("state", self.json("/api/state?" + urlencode({"since": revision})))

                    plan = files["docs/PLAN.md"]["id"]
                    movie = files["linked/Art/clip.mp4"]["id"]
                    with urlopen(Request(self.base + f"/file/{movie}", headers={"Range": "bytes=2-5"}), timeout=3) as response:
                        self.assertEqual(response.status, 206)
                        self.assertEqual(response.headers["Content-Range"], "bytes 2-5/10")
                        self.assertEqual(response.read(), b"2345")
                    with self.assertRaises(HTTPError) as error:
                        self.json("/file/" + file_id("docs/alias.md"))
                    self.assertEqual(error.exception.code, 404)
                    error.exception.close()

                    report = docs / "report.md"
                    report.write_text("# New research\nObserver metric alpha\n", encoding="utf-8")
                    (docs / "PLAN.md").write_text("# Review plan\n- [x] Render scene\n", encoding="utf-8")
                    report_id = file_id("docs/report.md")
                    updated = self.wait_for(lambda state: state["state"]["plans"][0]["done"] == 1 and
                                            any(row["id"] == report_id for row in state["state"]["records"]))
                    self.assertNotEqual(updated["revision"], revision)
                    self.assertIn(report_id, self.json("/api/search?" + urlencode({"q": "metric alpha"})))
                    self.assertEqual(self.json("/api/resolve?" + urlencode({"source": plan, "path": "report.md"})),
                                     {"kind": "Report", "id": report_id})
                    self.assertIn("Observer metric alpha", self.json(f"/api/document/{report_id}")["text"])

                    report.unlink()
                    self.wait_for(lambda state: all(row["id"] != report_id for row in state["state"]["records"]))
                    self.assertEqual(self.json("/api/search?" + urlencode({"q": "metric alpha"})), {})
                finally:
                    process.terminate()
                    process.wait(timeout=5)

    def json(self, route):
        with urlopen(self.base + route, timeout=3) as response:
            return json.load(response)

    def wait_for(self, condition):
        deadline = monotonic() + 8
        while monotonic() < deadline:
            state = self.json("/api/state")
            if state["scanned"] and condition(state):
                return state
            sleep(0.05)
        self.fail("Index did not refresh before the deadline.")


if __name__ == "__main__":
    unittest.main()
