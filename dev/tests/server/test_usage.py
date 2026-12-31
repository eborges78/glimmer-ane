"""The figures kept of each request, their sums and the port for this Mac only."""

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from dev.tests.server_fixtures import HarnessTestCase, chat_body, wait_until
from server import server as api
from server.usage import UsageLog, origin


class UsageTests(HarnessTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "kept" / "usage.jsonl"

    def test_a_request_adds_its_figures_and_none_of_its_text(self):
        harness = self.harness(usage=UsageLog(self.path))
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "claude-cli/2.1 (external)",
            "X-Claude-Code-Session-Id": "one",
        }
        for _ in range(2):
            status, _, _ = harness.request(
                "POST", "/v1/chat/completions", chat_body(), headers
            )
            self.assertEqual(status, 200)
        status, _, body = harness.request("GET", "/usage")
        self.assertEqual(status, 200)
        launch = json.loads(body)["launch"]
        self.assertEqual(launch["total"]["requests"], 2)
        self.assertEqual(launch["total"]["sessions"], 1)
        self.assertGreater(launch["total"]["output"], 0)
        self.assertEqual(list(launch["models"]), ["test-model"])
        self.assertEqual(list(launch["clients"]), ["Claude Code"])
        kept = self.path.read_text()
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        for message in chat_body()["messages"]:
            self.assertNotIn(json.dumps(message["content"]), kept)

    def test_earlier_lines_count_in_their_month_but_not_in_the_launch(self):
        self.path.parent.mkdir()
        line = {"time": 1e9, "model": "m", "client": "c", "session": None, "output": 7}
        self.path.write_text(json.dumps(line) + "\nnot json\n" + '{"time": 1e9')
        summary = UsageLog(self.path).summary()
        self.assertEqual(summary["launch"]["total"]["requests"], 0)
        self.assertEqual(summary["all"]["total"]["output"], 7)
        self.assertEqual(list(summary["months"]), ["2001-09"])

    def test_lines_are_summed_once(self):
        log = UsageLog(self.path)
        asked = origin({}, "m")
        for count in (1, 2):
            log.add(asked, {"outcome": "error", "prompt_tokens": 3})
            self.assertEqual(log.summary()["all"]["total"]["requests"], count)

    def test_a_file_begun_anew_is_summed_anew(self):
        log = UsageLog(self.path)
        asked = origin({}, "m")
        for _ in range(3):
            log.add(asked, {"outcome": "error", "prompt_tokens": 3})
        log.summary()
        self.path.write_text("")
        log.add(asked, {"outcome": "error", "prompt_tokens": 3})
        self.assertEqual(log.summary()["all"]["total"]["requests"], 1)

    def test_without_a_log_usage_is_not_found(self):
        harness = self.harness()
        self.assertEqual(harness.request("GET", "/usage")[0], 404)
        self.assertIn(b"<title>Usage", harness.request("GET", "/stats")[2])


class LocalServerTests(HarnessTestCase):
    def test_it_serves_the_same_app_to_this_mac_only(self):
        harness = self.harness()
        local = api.LocalServer(0, harness.server, allowed_hosts=["chat.localhost"])
        thread = threading.Thread(target=local.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(local.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(local.shutdown)
        for address in ("127.0.0.1", "::1"):
            connection = http.client.HTTPConnection(address, local.server_port)
            connection.request("GET", "/ready", headers={"Host": "chat.localhost"})
            self.assertEqual(connection.getresponse().status, 200)
            connection.close()
        for address, served in (
            ("::ffff:127.0.0.1", True),
            ("::1", True),
            ("::ffff:10.0.0.7", False),
            ("fe80::1%en0", False),
        ):
            with self.subTest(address=address):
                self.assertEqual(local.verify_request(None, (address, 5, 0, 0)), served)
        # Reset before it was accepted.
        self.assertFalse(local.verify_request(None, None))
        wait_until(lambda: local.connections.stats()["active"] == 0)


if __name__ == "__main__":
    unittest.main()
