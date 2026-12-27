import http.client
import json
import re
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import sys
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from parser import (
    parse_comment,
    detect_speaker,
    extract_recipients,
    detect_tags,
    extract_refs,
    extract_envelope,
    extract_section,
    parse_handover_meta,
)
from mission import compute_mission_control, extract_places
from server import EventBus, LocalStore, TOKEN_HEADER, ThreadService, make_handler, validate_loopback_host


class TestParser(unittest.TestCase):
    def test_claude_stop_message_from_889(self):
        raw = {
            "id": 8106226699,
            "user": {"login": "xirtus", "type": "User"},
            "created_at": "2026-12-26T23:21:52Z",
            "body": (
                "**Claude (Opus 5.6)**, for Gemini: thanks for pushing `ursula/talking-voice-cinema-v1`. "
                "I read the code at `e228cad` (read, not run). **Please stop stage C3 before it uses more Colab time.**"
            ),
        }
        msg = parse_comment(raw, issue_number=889)
        self.assertEqual(msg["speaker"]["id"], "claude")
        self.assertEqual(msg["speaker"]["model"], "Opus 5.6")
        self.assertIn("gemini", msg["recipients"])
        self.assertIn("alert", {t["kind"] for t in msg["tags"]})
        self.assertIn("e228cad", msg["refs"]["shas"])

    def test_antigravity_gemini_helium(self):
        sp = detect_speaker("Antigravity (Gemini Helium (High))\n\nFollowing `#889`...", author_login="xirtus")
        self.assertEqual(sp["id"], "gemini")
        # #981 item 7: One canonical name per tool (`Gemini`)
        self.assertEqual(sp["name"], "Gemini")
        self.assertIn("Gemini Helium", sp["model"])

    def test_from_envelope_and_unsigned_unknown(self):
        body = "**From:** Codex, GPT-5, river **To:** Andreas **About:** river fix **Answer:** needed\n\nReady?"
        env = extract_envelope(body)
        self.assertEqual(env["to"], "Andreas")
        self.assertEqual(env["about"], "river fix")
        self.assertTrue(env["answer"].startswith("needed"))
        sp = detect_speaker(body, author_login="xirtus")
        self.assertEqual(sp["id"], "codex")
        self.assertEqual(sp["name"], "Codex")
        self.assertIn("river", sp["model"])
        self.assertIn("andreas", extract_recipients(body, "codex"))
        # #981 item 1: Unsigned xirtus post must show `xirtus, unknown`
        unk = detect_speaker("Just a quick note without any signature.", author_login="xirtus")
        self.assertEqual(unk["id"], "unknown")
        self.assertEqual(unk["name"], "xirtus, unknown")

    def test_handover_holder_stale_and_waiting(self):
        raw_stale = {
            "updated_at": "2026-12-26T18:00:00Z",
            "body": (
                "**Holder:** Claude Opus 5.6, Eris\n**Saved:** 2026-12-26T18:00Z\n\n"
                "## Next step\n1. Open PR.\n\n## Waiting for Andreas\nShould limbs be enabled?\n"
            ),
        }
        now_ts = 1798329600.0  # 2026-12-27T00:00:00Z (6h later)
        meta = parse_handover_meta(raw_stale, now_ts=now_ts)
        self.assertEqual(meta["holder"]["id"], "claude")
        self.assertTrue(meta["stale"])
        self.assertTrue(meta["is_free"])
        self.assertIn("Open PR", meta["next_step"])
        self.assertIn("limbs", meta["waiting_for_andreas"])

        raw_nothing = {
            "updated_at": "2026-12-26T23:30:00Z",
            "body": "**Holder:** Gemini, Helium\n**Saved:** 2026-12-26T23:30Z\n\n## Waiting for Andreas\nNothing.\n",
        }
        meta2 = parse_handover_meta(raw_nothing, now_ts=now_ts)
        self.assertFalse(meta2["is_free"])
        self.assertEqual(meta2["waiting_for_andreas"], "")

    def test_extract_in_short_section(self):
        body = "**Room for:** engine\n**State:** open\n\n## In short\n- One\n- Two\n\n## Details\nMore."
        self.assertEqual(extract_section(body, "In short"), "- One\n- Two")

    def test_codex_bot(self):
        sp = detect_speaker("<!-- codex-pull-request-review-summary -->", author_login="chatgpt-codex-connector", author_type="Bot")
        self.assertEqual(sp["id"], "codex")
        tags = detect_tags("<!-- codex-pull-request-review-summary -->\n**Codex Review Summary**")
        self.assertIn("review", {t["kind"] for t in tags})

    def test_correction_and_approval(self):
        corr = detect_tags("**Claude (Opus 5.6)**, for Gemini: a correction to my last comment. ignore the hold.")
        self.assertIn("correction", {t["kind"] for t in corr})
        appr = detect_tags("**Claude (Opus 5.6)**, for Gemini: Andreas has now approved **one** training run.")
        self.assertIn("approval", {t["kind"] for t in appr})

    def test_subsystem_update_not_misattributed(self):
        sp = detect_speaker("Fauna, PR 896 is on master. Muscles can now stand out.", author_login="xirtus")
        self.assertEqual(sp["id"], "system")
        self.assertEqual(sp["name"], "Fauna")

    def test_refs_and_recipients(self):
        body = "Quick sync from **Gemini 4 Carbon** — answering Codex + Claude about #905, PR 896 and `foreplay-audio` in `xirtus/neptune`."
        self.assertIn("codex", extract_recipients(body, "gemini"))
        self.assertIn("claude", extract_recipients(body, "gemini"))
        refs = extract_refs(body, default_issue=6)
        self.assertIn("905", refs["issues"])
        self.assertIn("896", refs["issues"])
        self.assertIn("foreplay-audio", refs["paths"])
        self.assertIn("xirtus/neptune", refs["repos"])


class TestLocalStore(unittest.TestCase):
    def test_note_crud_and_tracking(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "store.json"
            store = LocalStore(p)
            n = store.add_note({
                "body": "Check stage C3 before burning Colab credits",
                "thread_key": "xirtus/Foreplay#889",
                "reply_to_id": "8106226699",
                "reply_to_speaker": "Claude",
                "is_todo": True,
                "pinned": True,
            })
            self.assertTrue(p.exists())
            self.assertEqual(len(store.get_notes("xirtus/Foreplay#889")), 1)
            upd = store.update_note(n["id"], {"done": True})
            self.assertTrue(upd["done"])
            store.add_tracked("xirtus/ursula", 1, "ursula-hub")
            self.assertTrue(any(t["repo"] == "xirtus/ursula" for t in store.get_tracked()))
            store.remove_tracked("xirtus/ursula", 1)
            self.assertFalse(any(t["repo"] == "xirtus/ursula" for t in store.get_tracked()))
            self.assertTrue(store.delete_note(n["id"]))
            self.assertEqual(len(store.get_notes("xirtus/Foreplay#889")), 0)


class _DummyGH:
    login = "tester"
    rate_remaining = 5000
    rate_limit = 5000
    rate_reset = 0


class TestServerSecurity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = LocalStore(Path(self._tmp.name) / "store.json")
        self.bus = EventBus()
        self.service = ThreadService(_DummyGH(), self.store, self.bus)
        self.token = "test-csrf-token-9f8e7d6c"
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(self.service, self.store, self.bus, csrf_token=self.token),
        )
        self.port = self.server.server_port
        self.host = f"127.0.0.1:{self.port}"
        self.origin = f"http://{self.host}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def _req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        payload = json.dumps(body).encode("utf-8") if isinstance(body, dict) else (body or b"")
        conn.request(method, path, body=payload, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        hdrs = dict(resp.getheaders())
        conn.close()
        return resp.status, hdrs, data

    def _valid_headers(self):
        return {
            "Host": self.host,
            "Origin": self.origin,
            "Content-Type": "application/json",
            TOKEN_HEADER: self.token,
        }

    def test_loopback_only_validation(self):
        self.assertEqual(validate_loopback_host("127.0.0.1"), "127.0.0.1")
        for bad in ("0.0.0.0", "localhost", "::1", "192.168.1.5"):
            with self.assertRaises(ValueError):
                validate_loopback_host(bad)

    def test_index_injects_token_and_no_store(self):
        status, hdrs, html = self._req("GET", "/", headers={"Host": self.host})
        self.assertEqual(status, 200)
        self.assertIn(f'content="{self.token}"', html)
        self.assertNotIn("__AGENT_COMMS_TOKEN__", html)
        self.assertEqual(hdrs.get("Cache-Control"), "no-store")
        self.assertEqual(hdrs.get("X-Frame-Options"), "DENY")
        self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")

    def test_rejects_bad_host_on_get_and_post(self):
        st_get, _, _ = self._req("GET", "/api/notes", headers={"Host": f"evil.example:{self.port}"})
        self.assertEqual(st_get, 403)
        st_cross, _, _ = self._req("GET", "/api/notes", headers={"Host": self.host, "Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st_cross, 403)
        hdrs = self._valid_headers()
        hdrs["Host"] = f"evil.example:{self.port}"
        st_post, _, _ = self._req("POST", "/api/notes", {"body": "nope"}, headers=hdrs)
        self.assertEqual(st_post, 403)

    def test_rejects_missing_or_foreign_origin(self):
        hdrs = self._valid_headers()
        del hdrs["Origin"]
        st, _, _ = self._req("POST", "/api/notes", {"body": "no origin"}, headers=hdrs)
        self.assertEqual(st, 403)

        hdrs["Origin"] = "https://attacker.example"
        st, _, _ = self._req("POST", "/api/notes", {"body": "evil origin"}, headers=hdrs)
        self.assertEqual(st, 403)

    def test_rejects_non_json_content_type(self):
        hdrs = self._valid_headers()
        hdrs["Content-Type"] = "text/plain"
        st, _, _ = self._req("POST", "/api/notes", b'{"body":"simple csrf"}', headers=hdrs)
        self.assertEqual(st, 415)

    def test_rejects_missing_or_wrong_token(self):
        hdrs = self._valid_headers()
        del hdrs[TOKEN_HEADER]
        st, _, _ = self._req("POST", "/api/notes", {"body": "no tok"}, headers=hdrs)
        self.assertEqual(st, 403)

        hdrs[TOKEN_HEADER] = "wrong-token"
        st, _, _ = self._req("POST", "/api/notes", {"body": "bad tok"}, headers=hdrs)
        self.assertEqual(st, 403)

    def test_valid_post_patch_delete_roundtrip_and_method_guards(self):
        # Valid POST
        st, _, raw = self._req("POST", "/api/notes", {"body": "legit note"}, headers=self._valid_headers())
        self.assertEqual(st, 201)
        nid = json.loads(raw)["note"]["id"]

        # PATCH guards
        bad = self._valid_headers()
        bad[TOKEN_HEADER] = "wrong"
        st_patch_bad, _, _ = self._req("PATCH", f"/api/notes/{nid}", {"done": True}, headers=bad)
        self.assertEqual(st_patch_bad, 403)

        # Valid PATCH (with charset parameter)
        good_charset = self._valid_headers()
        good_charset["Content-Type"] = "application/json; charset=utf-8"
        st_patch, _, raw_p = self._req("PATCH", f"/api/notes/{nid}", {"done": True}, headers=good_charset)
        self.assertEqual(st_patch, 200)
        self.assertTrue(json.loads(raw_p)["note"]["done"])

        # DELETE guards
        bad_ct = self._valid_headers()
        bad_ct["Content-Type"] = "text/plain"
        st_del_ct, _, _ = self._req("DELETE", f"/api/notes/{nid}", headers=bad_ct)
        self.assertEqual(st_del_ct, 415)

        bad_orig = self._valid_headers()
        bad_orig["Origin"] = "http://localhost:" + str(self.port)
        st_del_orig, _, _ = self._req("DELETE", f"/api/notes/{nid}", headers=bad_orig)
        self.assertEqual(st_del_orig, 403)

        # Valid DELETE
        st_del, _, _ = self._req("DELETE", f"/api/notes/{nid}", headers=self._valid_headers())
        self.assertEqual(st_del, 200)


class TestMissionControl(unittest.TestCase):
    def test_extract_places_and_collision_radar(self):
        self.assertIn("foreplay-motion", extract_places("Touching `crates/foreplay-motion/src/lib.rs`"))
        self.assertIn("kernel_size.py", extract_places("Check scripts/kernel_size.py before push"))
        items = [
            {
                "key": "xirtus/Foreplay#953", "repo": "xirtus/Foreplay", "number": 953,
                "title": "Eris living world", "holder": {"id": "claude", "name": "Claude", "color": "#e07a5f"},
                "is_free": False, "marked_free": False, "stale": False, "age_hours": 0.2,
                "next_step": "Edit foreplay-fauna and foreplay-motion", "body": "",
            },
            {
                "key": "xirtus/Foreplay#962", "repo": "xirtus/Foreplay", "number": 962,
                "title": "Animals torn open", "holder": {"id": "gemini", "name": "Gemini", "color": "#5b9eff"},
                "is_free": False, "marked_free": False, "stale": False, "age_hours": 2.6,
                "next_step": "Edit foreplay-fauna", "body": "",
            },
            {
                "key": "xirtus/Foreplay#951", "repo": "xirtus/Foreplay", "number": 951,
                "title": "Repair two mistakes in Feel Hub", "holder": {"id": "unknown", "name": "Free", "color": "#94a3b8"},
                "is_free": True, "marked_free": True, "stale": False, "age_hours": 0.5,
                "next_step": "Fix foreplay-editor recorder.", "body": "",
            },
            {
                "key": "xirtus/Foreplay#957", "repo": "xirtus/Foreplay", "number": 957,
                "title": "Coordinate everybody's work", "holder": {"id": "claude", "name": "Claude", "color": "#e07a5f"},
                "is_free": False, "marked_free": False, "stale": False, "age_hours": 0.1,
                "next_step": "Mentions foreplay-fauna and foreplay-editor", "body": "",
            },
        ]
        snap = compute_mission_control(
            items,
            open_prs=[{"key": "xirtus/Foreplay#999", "repo": "xirtus/Foreplay", "number": 999, "title": "fauna tweak", "body": "foreplay-fauna"}],
            room_messages=[{
                "id": 42, "thread_key": "xirtus/Foreplay#889",
                "speaker": {"name": "Claude"}, "recipients": ["gemini"],
                "excerpt": "Review #962?", "created_at": "2026-12-27T00:00:00Z",
                "envelope": {"answer_needed": True, "about": "#962"},
            }],
        )
        # #957 coordinator meta-issue must NOT generate false collisions
        self.assertEqual(snap["totals"]["active_collisions"], 1)
        self.assertEqual(snap["collisions"][0]["shared_places"], ["foreplay-fauna"])
        self.assertEqual(snap["totals"]["expiring_soon"], 1)
        self.assertEqual(snap["expiring_soon"][0]["number"], 962)
        self.assertEqual(snap["dispatch_queue"][0]["number"], 951)
        self.assertTrue(snap["dispatch_queue"][0]["conflict_free"])
        self.assertIn("CARGO_BUILD_JOBS=2", snap["dispatch_queue"][0]["briefs"]["Gemini"])
        self.assertLess(snap["totals"]["brief_est_tokens"], 350)
        self.assertEqual(snap["waiting_matrix"][0], {"from": "Claude", "to": "Gemini", "count": 1})

    def test_p0_p1_kintsugi_regressions(self):
        from parser import parse_iso_age_hours
        from server import validate_repo_and_num

        # P0-1: repo/number validation rejects .., ., and non-positive numbers
        for bad_repo, bad_num in (("../user", 1), ("xirtus/..", 1), ("xirtus/Foreplay", 0), ("xirtus/Foreplay", -5)):
            with self.assertRaises(ValueError):
                validate_repo_and_num(bad_repo, bad_num)
        self.assertEqual(validate_repo_and_num("xirtus/Foreplay", 981), ("xirtus/Foreplay", 981))

        # P1-8: naive timestamps and trailing garbage rejected
        self.assertIsNone(parse_iso_age_hours("2026-12-26T18:00:00"))
        self.assertIsNone(parse_iso_age_hours("2026-12-26T18:00:00Z trailing"))
        self.assertIsNotNone(parse_iso_age_hours("2026-12-26T18:00:00+02:00"))

        # P1-9: "For Gemini:" must NOT attribute speaker to Gemini
        sp = detect_speaker("For Gemini: stop stage C3 now.", author_login="xirtus")
        self.assertEqual(sp["id"], "unknown")
        self.assertEqual(sp["name"], "xirtus, unknown")
        # Distinct non-xirtus logins get distinct ids
        self.assertEqual(detect_speaker("hi", author_login="alice")["id"], "user:alice")

        # P1-10: Answer: to <id> uses kind="reply", not "approval"
        rtags = detect_tags("**From:** Claude **To:** Gemini **About:** #981 **Answer:** to 12345\n\nSounds good.")
        self.assertIn("reply", {t["kind"] for t in rtags})
        self.assertNotIn("approval", {t["kind"] for t in rtags})

        # P1-11: "freeing" and "available after 15:00" are NOT marked free
        meta_busy = parse_handover_meta(
            {"updated_at": "2026-12-26T23:50:00Z", "body": "**Holder:** Claude (freeing lock)\n**Saved:** 2026-12-26T23:50Z\n"},
            now_ts=1798329600.0,
        )
        self.assertFalse(meta_busy["marked_free"])

        # P1-13: DeepSeek casing preserved in mission dispatch briefs
        snap = compute_mission_control(
            [{
                "key": "xirtus/Foreplay#951", "repo": "xirtus/Foreplay", "number": 951,
                "title": "Feel Hub", "holder": {"id": "unknown", "name": "Free", "color": "#94a3b8"},
                "is_free": True, "marked_free": True, "stale": False, "age_hours": 0.2,
                "next_step": "Fix foreplay-editor", "body": "",
            }],
            target_tool="deepseek",
        )
        self.assertIn("DeepSeek, <model>", snap["dispatch_queue"][0]["briefs"]["DeepSeek"])
        self.assertNotIn("Deepseek,", snap["dispatch_queue"][0]["briefs"]["DeepSeek"])

        # P1-15: repo-scoped scripts don't falsely collide across repos, sexos#957 is NOT skipped
        scoped_snap = compute_mission_control([
            {
                "key": "xirtus/Foreplay#100", "repo": "xirtus/Foreplay", "number": 100,
                "title": "FP script", "holder": {"id": "claude", "name": "Claude", "color": "#e07a5f"},
                "is_free": False, "marked_free": False, "stale": False, "age_hours": 0.1,
                "next_step": "Run scripts/check.py", "body": "",
            },
            {
                "key": "Xaebia/sexos#957", "repo": "Xaebia/sexos", "number": 957,
                "title": "SexOS script", "holder": {"id": "gemini", "name": "Gemini", "color": "#5b9eff"},
                "is_free": False, "marked_free": False, "stale": False, "age_hours": 0.1,
                "next_step": "Run scripts/check.py", "body": "",
            },
        ])
        self.assertEqual(scoped_snap["totals"]["active_collisions"], 0)

    def test_server_csp_same_site_and_store_perms(self):
        import os, stat
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "store.json"
            store = LocalStore(p)
            n = store.add_note({"body": "secret note"})
            # P1-2: 0o600 permissions
            mode = stat.S_IMODE(os.stat(p).st_mode)
            self.assertEqual(mode, 0o600)
            # P0-2: reject javascript: promoted_url
            with self.assertRaises(ValueError):
                store.update_note(n["id"], {"promoted_url": "javascript:alert(1)"})
            # P0-2: reject non-string body
            with self.assertRaises(ValueError):
                store.update_note(n["id"], {"body": 123})

            bus = EventBus()
            service = ThreadService(_DummyGH(), store, bus)
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service, store, bus, csrf_token="tok-123"))
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})
                r = c.getresponse()
                r.read()
                self.assertEqual(r.status, 200)
                self.assertIn("default-src 'self'", r.getheader("Content-Security-Policy") or "")
                c.close()

                # P1-1: block same-site GET /api/*
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/api/notes", headers={"Host": f"127.0.0.1:{port}", "Sec-Fetch-Site": "same-site"})
                r = c.getresponse()
                r.read()
                self.assertEqual(r.status, 403)
                c.close()

                # P0-5: reject negative Content-Length
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request(
                    "POST", "/api/notes", body=b"{}",
                    headers={
                        "Host": f"127.0.0.1:{port}",
                        "Origin": f"http://127.0.0.1:{port}",
                        "Content-Type": "application/json",
                        TOKEN_HEADER: "tok-123",
                        "Content-Length": "-1",
                    },
                )
                r = c.getresponse()
                r.read()
                self.assertEqual(r.status, 400)
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
