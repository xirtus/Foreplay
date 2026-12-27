import concurrent.futures
import copy
import datetime as dt
import importlib.util
import json
import random
import threading
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location("handover", Path(__file__).parents[1] / "handover.py")
handover = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(handover)


def http_date(when: dt.datetime) -> str:
    return when.astimezone(dt.timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")


def http_response(payload, server_now: dt.datetime, status: str = "200 OK") -> str:
    body = "" if payload is None else json.dumps(payload)
    return f"HTTP/2.0 {status}\nContent-Type: application/json\r\nDate: {http_date(server_now)}\r\n\r\n{body}"


class FakeGitHub:
    """In-memory GitHub REST mock supporting pagination, HTTP Date skew, and visibility lag."""

    def __init__(
        self,
        issue_number: int,
        body: str,
        *,
        server_now: dt.datetime,
        comments: list[dict] | None = None,
        post_barrier: threading.Barrier | None = None,
        hide_other_claims_on_first_read: bool = False,
        updated_at: str | None = None,
    ):
        self.lock = threading.Lock()
        self.number = issue_number
        self.server_now = server_now
        self.tick = 0
        self.next_comment_id = max((c["id"] for c in (comments or [])), default=100) + 1
        self.comments = [copy.deepcopy(c) for c in (comments or [])]
        self.issue = {
            "number": issue_number,
            "title": "Test piece",
            "state": "open",
            "html_url": f"https://github.com/{handover.REPO}/issues/{issue_number}",
            "labels": [{"name": handover.LABEL}],
            "body": body,
            "updated_at": updated_at or server_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        self.post_barrier = post_barrier
        self.hide_other_claims_on_first_read = hide_other_claims_on_first_read
        self.calls: list[tuple[str, str]] = []
        self.comment_get_calls: list[str] = []
        self.delete_paths: list[str] = []
        self.patch_history: list[dict] = []
        self._thread_local = threading.local()
        self._first_claim_read_done: set[int] = set()
        self.on_before_patch = None

    def _bump_time(self) -> str:
        self.tick += 1
        return (self.server_now + dt.timedelta(seconds=self.tick)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def run(self, command, input=None, capture_output=True, text=True):
        method = command[command.index("-X") + 1]
        path = command[command.index("-X") + 2]
        data = json.loads(input) if input else None
        base = f"repos/{handover.REPO}/issues/{self.number}"

        # Synchronize contenders right before POSTing claim comments to force true collision.
        if method == "POST" and path == f"{base}/comments" and "handover-claim" in (data or {}).get("body", ""):
            if self.post_barrier is not None:
                self.post_barrier.wait(timeout=5)

        with self.lock:
            self.calls.append((method, path))
            if method == "GET" and path == base:
                return mock.Mock(returncode=0, stdout=http_response(copy.deepcopy(self.issue), self.server_now), stderr="")

            if method == "GET" and path.startswith(f"{base}/comments"):
                self.comment_get_calls.append(path)
                query = path.partition("?")[2]
                params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
                per_page = int(params.get("per_page", "100"))
                page = int(params.get("page", "1"))
                ordered = sorted(self.comments, key=lambda c: c["id"])
                if self.hide_other_claims_on_first_read:
                    last_mine = getattr(self._thread_local, "mine_id", None)
                    if last_mine is not None and last_mine not in self._first_claim_read_done:
                        self._first_claim_read_done.add(last_mine)
                        ordered = [c for c in ordered if "handover-claim" not in c["body"] or c["id"] == last_mine]
                start = (page - 1) * per_page
                return mock.Mock(
                    returncode=0,
                    stdout=http_response(copy.deepcopy(ordered[start : start + per_page]), self.server_now),
                    stderr="",
                )

            if method == "POST" and path == f"{base}/comments":
                cid = self.next_comment_id
                self.next_comment_id += 1
                comment = {
                    "id": cid,
                    "body": data["body"],
                    "created_at": self._bump_time(),
                    "author_association": "OWNER",
                    "html_url": f"https://github.com/{handover.REPO}/issues/{self.number}#issuecomment-{cid}",
                }
                self.comments.append(comment)
                self.issue["updated_at"] = comment["created_at"]
                if "handover-claim" in data["body"]:
                    self._thread_local.mine_id = cid
                return mock.Mock(returncode=0, stdout=http_response(copy.deepcopy(comment), self.server_now, "201 Created"), stderr="")

            if method == "DELETE" and path.startswith(f"repos/{handover.REPO}/issues/comments/"):
                self.delete_paths.append(path)
                cid = int(path.rsplit("/", 1)[1])
                self.comments = [c for c in self.comments if c["id"] != cid]
                return mock.Mock(returncode=0, stdout=http_response(None, self.server_now, "204 No Content"), stderr="")

            if method == "PATCH" and path == base:
                if self.on_before_patch is not None:
                    hook, self.on_before_patch = self.on_before_patch, None
                    hook(self)
                if "body" in data:
                    self.issue["body"] = data["body"]
                if "state" in data:
                    self.issue["state"] = data["state"]
                self.issue["updated_at"] = self._bump_time()
                self.patch_history.append(copy.deepcopy(self.issue))
                return mock.Mock(returncode=0, stdout=http_response(copy.deepcopy(self.issue), self.server_now), stderr="")

        return mock.Mock(returncode=1, stdout="", stderr=f"unexpected {method} {path}")


class Handover(unittest.TestCase):
    def test_repo_casing_matches_canonical_foreplay(self):
        self.assertEqual(handover.REPO, "xirtus/Foreplay")

    def test_parse_http_response_extracts_server_date_and_json(self):
        when = dt.datetime(2026, 12, 27, 16, 15, 8, tzinfo=dt.timezone.utc)
        raw = (
            "HTTP/2.0 200 OK\n"
            f"Date: {http_date(when)}\r\n"
            "Content-Type: application/json\r\n\r\n"
            '{"ok": true}'
        )
        payload, seen = handover.parse_http_response(raw)
        self.assertEqual(payload, {"ok": True})
        self.assertEqual(seen, when)

        empty_payload, empty_seen = handover.parse_http_response(http_response(None, when, "204 No Content"))
        self.assertIsNone(empty_payload)
        self.assertEqual(empty_seen, when)

    def test_the_position_survives_a_round_trip(self):
        holder, when, position = handover.split(handover.join("Codex, GPT-5", handover.TEMPLATE))
        self.assertEqual(holder, "Codex, GPT-5")
        self.assertLess(handover.now() - when, dt.timedelta(minutes=2))
        self.assertEqual(position.strip(), handover.TEMPLATE.strip())

    def test_a_quiet_holder_loses_the_piece(self):
        body = handover.join("Gemini", handover.TEMPLATE)
        self.assertEqual(handover.holds(body), "Gemini")
        old = (handover.now() - dt.timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
        stamp = handover.split(body)[1].strftime("%Y-%m-%dT%H:%M:%SZ")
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

    def test_a_signature_is_not_part_of_the_position(self):
        body = handover.join("Gemini", handover.TEMPLATE) + "\n\n---\n_Generated by [Some Tool](https://example.com)_\n"
        self.assertEqual(handover.split(body)[2].strip(), handover.TEMPLATE.strip())

    def test_the_places_come_from_where_the_code_is(self):
        text = handover.TEMPLATE.replace("Repository, branch,", "`crates/foreplay-ground/src/lib.rs`, scripts/fresh.sh,")
        self.assertEqual(handover.places(text), {"crates/foreplay-ground", "scripts/fresh"})
        self.assertEqual(handover.places(handover.TEMPLATE + "see crates/foreplay-sim"), set())

    def test_times_written_by_hand_count_too(self):
        self.assertIsNotNone(handover.split("**Holder:** Gemini\n**Saved:** 2026-12-27T09:30Z\n\n## Goal\nx")[1])

    def test_free_written_by_hand_is_free(self):
        body = handover.join("free (last: Claude, Opus, fur)", "## Goal\nx\n")
        self.assertIsNone(handover.holds(body))
        self.assertIsNotNone(handover.holds(handover.join("Codex, GPT-5, fur", "## Goal\nx\n")))

    def test_only_the_first_claim_on_the_same_state_wins(self):
        body = handover.join(handover.FREE, handover.TEMPLATE)
        mark, stamp = handover.claim_mark(body), handover.now().strftime("%Y-%m-%dT%H:%M:%SZ")
        old = (handover.now() - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        comments = [
            {"id": 9, "body": f"late {mark}", "created_at": stamp, "author_association": "OWNER"},
            {"id": 7, "body": f"first {mark}", "created_at": stamp, "author_association": "OWNER"},
            {"id": 5, "body": "<!-- handover-claim never -->", "created_at": stamp, "author_association": "OWNER"},
            {"id": 3, "body": f"gave up {mark}", "created_at": old, "author_association": "OWNER"},
        ]
        self.assertEqual(handover.first_claim(comments, mark), 7)

    def test_the_inbox_finds_what_waits_for_an_answer(self):
        def comment(number, *head, days=0):
            at = (handover.now() - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
            return {"id": number, "created_at": at, "html_url": f"u{number}", "author_association": "OWNER", "body": handover.message(*head, "text\n\n---\nmore")}

        found = handover.heads([
            comment(1, "Claude, Opus 5.6, river", "Gemini", "#948", "needed"),
            comment(2, "Claude, Opus 5.6, river", "Codex, Gemini", "#949", "needed", days=9),
            comment(3, "Codex, GPT-5, lead", "everybody", "#957", "no"),
            comment(8, "Codex, GPT-5, lead", "everybody", "#957", "no", days=9),
            comment(4, "Gemini, Helium, page", "Claude", "#948", "to 1"),
            {**comment(6, "Claude, fake, x", "Gemini", "#1", "needed"), "author_association": "NONE"},
            {"id": 5, "author_association": "OWNER", "html_url": "u5", "body": "An old comment without a head, for Gemini"},
        ])
        waiting, others = handover.meant_for(found, "Gemini, Pro, lead")
        self.assertEqual([m["id"] for m in waiting], [2])
        self.assertEqual([m["id"] for m in others], [1, 3])
        waiting, others = handover.meant_for(found, "Codex, GPT-5, lead")
        self.assertEqual(([m["id"] for m in waiting], [m["id"] for m in others]), ([2], []))

    def test_twenty_way_concurrent_take_has_exactly_one_winner(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        initial_body = handover.join(handover.FREE, handover.TEMPLATE, at=server_now - dt.timedelta(minutes=5))
        fake = FakeGitHub(
            1052,
            initial_body,
            server_now=server_now,
            post_barrier=threading.Barrier(20),
        )
        snapshot = copy.deepcopy(fake.issue)

        def worker(i: int) -> tuple[str, bool]:
            me = f"Agent{i}, Test, slice{i}"
            try:
                handover.take(snapshot, me, server_now=server_now, sleep_fn=lambda _: None, rng=random.Random(i))
                return me, True
            except SystemExit:
                return me, False

        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
                results = list(pool.map(worker, range(20)))

        winners = [name for name, won in results if won]
        self.assertEqual(len(winners), 1)
        winner = winners[0]
        self.assertEqual(len(fake.comments), 1)
        self.assertEqual(len(fake.delete_paths), 19)
        self.assertTrue(all(p.startswith(f"repos/{handover.REPO}/issues/comments/") for p in fake.delete_paths))
        self.assertEqual(len(fake.patch_history), 1)
        holder, _, position = handover.split(fake.issue["body"])
        self.assertEqual(holder, winner)
        self.assertEqual(position.strip(), handover.TEMPLATE.strip())
        body_nonce = handover.split_nonce(fake.issue["body"])
        self.assertIsNotNone(body_nonce)
        self.assertIn(handover.nonce_mark(body_nonce), fake.comments[0]["body"])

    def test_twenty_way_concurrent_take_recovers_from_eventual_consistency_lag(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        initial_body = handover.join(handover.FREE, handover.TEMPLATE, at=server_now - dt.timedelta(minutes=5))
        fake = FakeGitHub(
            1059,
            initial_body,
            server_now=server_now,
            post_barrier=threading.Barrier(20),
            hide_other_claims_on_first_read=True,
        )
        snapshot = copy.deepcopy(fake.issue)

        def worker(i: int) -> tuple[str, bool]:
            me = f"LagAgent{i}, Test, slice{i}"
            try:
                handover.take(snapshot, me, server_now=server_now, sleep_fn=lambda _: None, rng=random.Random(100 + i))
                return me, True
            except SystemExit:
                return me, False

        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
                results = list(pool.map(worker, range(20)))

        winners = [name for name, won in results if won]
        self.assertEqual(len(winners), 1)
        winner = winners[0]
        self.assertEqual(len(fake.comments), 1)
        self.assertEqual(len(fake.delete_paths), 19)
        holder, _, _ = handover.split(fake.issue["body"])
        self.assertEqual(holder, winner)
        self.assertIn(handover.nonce_mark(handover.split_nonce(fake.issue["body"])), fake.comments[0]["body"])
        self.assertEqual(fake.comments[0]["id"], 101)

    def test_take_paginates_across_more_than_100_comments(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        initial_body = handover.join(handover.FREE, handover.TEMPLATE, at=server_now - dt.timedelta(minutes=5))
        mark = handover.claim_mark(initial_body)
        comments = [
            {
                "id": i,
                "body": f"chatter {i}",
                "created_at": (server_now - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "author_association": "OWNER",
            }
            for i in range(1, 241)
        ]
        comments.append(
            {
                "id": 241,
                "body": f"**First, Model, role** goes on with this from here.\n{mark}\n{handover.nonce_mark('deadbeef')}",
                "created_at": (server_now - dt.timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "author_association": "OWNER",
            }
        )
        fake = FakeGitHub(1052, initial_body, server_now=server_now, comments=comments)
        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            with self.assertRaises(SystemExit):
                handover.take(copy.deepcopy(fake.issue), "Second, Model, role", server_now=server_now, sleep_fn=lambda _: None)

        self.assertTrue(any("page=1" in p for p in fake.comment_get_calls))
        self.assertTrue(any("page=2" in p for p in fake.comment_get_calls))
        self.assertTrue(any("page=3" in p for p in fake.comment_get_calls))
        self.assertTrue(all("since=" not in p for p in fake.comment_get_calls))
        self.assertEqual(len(fake.delete_paths), 1)
        self.assertEqual(fake.patch_history, [])

    def test_take_tolerates_local_clock_skew_using_server_date(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        initial_body = handover.join(handover.FREE, handover.TEMPLATE, at=server_now - dt.timedelta(minutes=10))
        mark = handover.claim_mark(initial_body)
        fresh_claim = {
            "id": 101,
            "body": f"**Other, M, s** goes on with this from here.\n{mark}\n{handover.nonce_mark('aaaa1111')}",
            "created_at": (server_now - dt.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "author_association": "OWNER",
        }
        fake_ahead = FakeGitHub(1052, initial_body, server_now=server_now, comments=[fresh_claim])
        skewed_ahead = server_now + dt.timedelta(hours=5)
        with mock.patch.object(handover, "now", return_value=skewed_ahead), mock.patch.object(
            handover.subprocess, "run", side_effect=fake_ahead.run
        ):
            with self.assertRaises(SystemExit):
                handover.take(copy.deepcopy(fake_ahead.issue), "Me, M, s", server_now=server_now, sleep_fn=lambda _: None)
        self.assertEqual(fake_ahead.patch_history, [])

        # Local clock 5h behind server must still recognize a claim that expired >3h ago on the server.
        stale_body = handover.join("Quiet, M, s", handover.TEMPLATE, at=server_now - dt.timedelta(hours=4))
        fake_behind = FakeGitHub(1053, stale_body, server_now=server_now)
        skewed_behind = server_now - dt.timedelta(hours=5)
        with mock.patch.object(handover, "now", return_value=skewed_behind), mock.patch.object(
            handover.subprocess, "run", side_effect=fake_behind.run
        ):
            handover.take(copy.deepcopy(fake_behind.issue), "Me, M, s", server_now=server_now, sleep_fn=lambda _: None)
        holder, saved, _ = handover.split(fake_behind.issue["body"])
        self.assertEqual(holder, "Me, M, s")
        self.assertEqual(saved, server_now)

    def test_stale_cas_rejected_on_save_free_and_done(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        original_body = handover.join("AgentA, M, s", handover.TEMPLATE, at=server_now, nonce="1111aaaa")
        fake = FakeGitHub(1052, original_body, server_now=server_now, updated_at="2026-12-27T16:00:00Z")
        stale_updated = fake.issue["updated_at"]
        stale_body = fake.issue["body"]

        # Newer claim by AgentB changes holder, nonce, and updated_at.
        fake.issue["body"] = handover.join("AgentB, M, s", handover.TEMPLATE, at=server_now + dt.timedelta(minutes=1), nonce="2222bbbb")
        fake.issue["updated_at"] = "2026-12-27T16:01:00Z"

        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            with self.assertRaises(SystemExit):
                handover.save(1052, "AgentA, M, s", handover.TEMPLATE, expected_updated_at=stale_updated, expected_body=stale_body)
            with self.assertRaises(SystemExit):
                handover.free(1052, "AgentA, M, s", expected_updated_at=stale_updated, expected_body=stale_body)
            with self.assertRaises(SystemExit):
                handover.done(1052, "AgentA, M, s", "merged", expected_updated_at=stale_updated, expected_body=stale_body)
        self.assertEqual(fake.patch_history, [])
        self.assertEqual(fake.comments, [])

        # Same holder name, but a newer save rotated nonce and updated_at.
        fake.issue["body"] = handover.join("AgentA, M, s", handover.TEMPLATE, at=server_now + dt.timedelta(minutes=2), nonce="3333cccc")
        fake.issue["updated_at"] = "2026-12-27T16:02:00Z"
        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            with self.assertRaises(SystemExit):
                handover.save(1052, "AgentA, M, s", handover.TEMPLATE, expected_updated_at=stale_updated, expected_body=stale_body)
            with self.assertRaises(SystemExit):
                handover.free(1052, "AgentA, M, s", expected_updated_at=stale_updated, expected_body=stale_body)
            with self.assertRaises(SystemExit):
                handover.done(1052, "AgentA, M, s", "merged", expected_updated_at=stale_updated, expected_body=stale_body)
        self.assertEqual(fake.patch_history, [])
        self.assertEqual(fake.comments, [])

        # Matching CAS succeeds on save, then free, and rejects stale done.
        current_updated = fake.issue["updated_at"]
        current_body = fake.issue["body"]
        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            after_save = handover.save(
                1052,
                "AgentA, M, s",
                handover.TEMPLATE,
                expected_updated_at=current_updated,
                expected_body=current_body,
            )
            after_free = handover.free(
                1052,
                "AgentA, M, s",
                expected_updated_at=after_save["updated_at"],
                expected_body=after_save["body"],
            )
            self.assertEqual(handover.split(after_free["body"])[0], handover.FREE)
            with self.assertRaises(SystemExit):
                handover.done(1052, "AgentA, M, s", "too late", expected_updated_at=current_updated, expected_body=current_body)
        self.assertEqual(len(fake.comments), 0)

    def test_save_detects_concurrent_overwrite_after_patch(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        body = handover.join("AgentA, M, s", handover.TEMPLATE, at=server_now, nonce="1111aaaa")
        fake = FakeGitHub(1052, body, server_now=server_now, updated_at="2026-12-27T16:00:00Z")
        stale_updated = fake.issue["updated_at"]
        stale_body = fake.issue["body"]

        def overwrite_after(srv):
            srv.issue["body"] = handover.join("AgentB, M, s", handover.TEMPLATE, at=server_now + dt.timedelta(seconds=5), nonce="9999ffff")

        # Simulate AgentB landing a write immediately after AgentA's PATCH.
        orig_run = fake.run

        def race_run(command, input=None, capture_output=True, text=True):
            res = orig_run(command, input=input, capture_output=capture_output, text=text)
            method = command[command.index("-X") + 1]
            if method == "PATCH":
                overwrite_after(fake)
            return res

        with mock.patch.object(handover.subprocess, "run", side_effect=race_run):
            with self.assertRaises(SystemExit):
                handover.save(1052, "AgentA, M, s", handover.TEMPLATE, expected_updated_at=stale_updated, expected_body=stale_body)

    def test_take_tolerates_comment_updated_at_bump_and_rejects_concurrent_body_edit(self):
        server_now = dt.datetime(2026, 12, 27, 16, 0, 0, tzinfo=dt.timezone.utc)
        initial_body = handover.join(handover.FREE, handover.TEMPLATE, at=server_now - dt.timedelta(minutes=5))
        fake = FakeGitHub(1059, initial_body, server_now=server_now)
        initial_updated = fake.issue["updated_at"]

        with mock.patch.object(handover.subprocess, "run", side_effect=fake.run):
            handover.take(copy.deepcopy(fake.issue), "Gemini, Helium High, w3", server_now=server_now, sleep_fn=lambda _: None)
        self.assertNotEqual(fake.issue["updated_at"], initial_updated)
        self.assertEqual(handover.split(fake.issue["body"])[0], "Gemini, Helium High, w3")

        # Concurrent body edit while posting claim comment must still be rejected.
        fake2 = FakeGitHub(1059, initial_body, server_now=server_now)
        orig_run = fake2.run

        def race_body_edit(command, input=None, capture_output=True, text=True):
            res = orig_run(command, input=input, capture_output=True, text=True)
            method = command[command.index("-X") + 1]
            if method == "POST":
                fake2.issue["body"] = fake2.issue["body"] + "\nconcurrent edit"
            return res

        with mock.patch.object(handover.subprocess, "run", side_effect=race_body_edit):
            with self.assertRaises(SystemExit):
                handover.take(copy.deepcopy(fake2.issue), "Gemini, Helium High, w3", server_now=server_now, sleep_fn=lambda _: None)
        self.assertEqual(fake2.patch_history, [])
        self.assertEqual(len(fake2.delete_paths), 1)


if __name__ == "__main__":
    unittest.main()
