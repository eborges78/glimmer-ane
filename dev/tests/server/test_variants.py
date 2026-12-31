"""Versions of one model, of which the engine holds one at a time."""

import concurrent.futures
import json
import threading
import unittest
from unittest import mock

from dev.tests import native_peer
from dev.tests.server_fixtures import (
    FakeFactory,
    HarnessTestCase,
    chat_body,
    wait_until,
)
from server import backend as backend_api
from server import protocol as wire
from server import runtime as engine_runtime
from server import server as api
from server.errors import APIError
from server.variants import Variants

ROOTS = {"test-model": "/plain", "test-model-short": "/short"}


class VariantsTests(unittest.TestCase):
    def variants(self, patience=1.0):
        variants = Variants(ROOTS, patience=patience)
        variants.replace_engine = mock.Mock(side_effect=lambda change: change())
        return variants

    def test_another_version_replaces_the_engine_once(self):
        variants = self.variants()
        for _ in range(2):
            with variants.using("test-model-short"):
                self.assertEqual(variants.root, "/short")
        self.assertEqual(variants.replace_engine.call_count, 1)

    def test_a_name_of_no_version_takes_the_loaded_one(self):
        variants = self.variants()
        with variants.using("test-model-short"):
            pass
        for name in ("alias", "", None, 3, ["test-model"]):
            with variants.using(name):
                self.assertEqual(variants.current, "test-model-short")
        self.assertEqual(variants.replace_engine.call_count, 1)

    def test_a_running_request_keeps_its_version(self):
        variants = self.variants(patience=0.05)
        with variants.using("test-model"):
            with self.assertRaises(APIError) as refused:
                with variants.using("test-model-short"):
                    self.fail("loaded under a running request")
            self.assertEqual(refused.exception.status, 400)
            with variants.using("test-model"):
                pass
        variants.replace_engine.assert_not_called()
        with variants.using("test-model-short"):
            pass

    def test_another_version_waits_for_a_request_that_ends(self):
        variants = self.variants()
        held = variants.using("test-model")
        held.__enter__()
        timer = threading.Timer(0.05, held.__exit__, (None, None, None))
        timer.start()
        with variants.using("test-model-short"):
            self.assertEqual(variants.current, "test-model-short")

    def test_a_failed_replacement_lets_the_next_request_try(self):
        variants = self.variants()
        variants.replace_engine.side_effect = APIError(503, "gone")
        with self.assertRaises(APIError):
            with variants.using("test-model-short"):
                pass
        self.assertEqual((variants.switching, variants.users), (False, 0))
        with variants.using("test-model"):
            pass

    def test_nothing_is_replaced_for_a_client_that_left(self):
        variants = self.variants()
        with self.assertRaises(ConnectionResetError):
            with variants.using("test-model-short", lambda: True):
                pass
        variants.replace_engine.assert_not_called()
        self.assertEqual((variants.switching, variants.users), (False, 0))

    def test_a_refusal_waits_for_the_replacement(self):
        variants = self.variants()
        started, finish = threading.Event(), threading.Event()

        def replace(change):
            change()
            started.set()
            finish.wait(3)

        variants.replace_engine.side_effect = replace
        with concurrent.futures.ThreadPoolExecutor() as pool:

            def use():
                with variants.using("test-model-short"):
                    return True

            switch = pool.submit(use)
            self.assertTrue(started.wait(1))
            refusal = pool.submit(
                variants.refusal, lambda: None if finish.is_set() else "recovering"
            )
            self.assertFalse(concurrent.futures.wait([refusal], timeout=0.05).done)
            finish.set()
            self.assertIsNone(refusal.result(1))
            self.assertTrue(switch.result(1))


class EngineReplacementTests(HarnessTestCase):
    """Over HTTP, with the real runtime and a scripted engine."""

    def setUp(self):
        self.hold = threading.Event()
        self.hold.set()
        self.commands = []
        self.broken = None
        self.variants = Variants(ROOTS, patience=0.1)
        self.factory = FakeFactory(handler=self.answer)
        console = mock.patch.object(backend_api, "print_status")
        self.console = console.start()
        self.addCleanup(console.stop)
        self.runtime = engine_runtime.MultiplexedRuntime(
            process_factory=self.launch, eager_start=True, pending_limit=4
        )
        self.served = self.harness(
            self.runtime,
            vision=False,
            variants=self.variants,
            served_model_names=("a",),
        )
        self.variants.replace_engine = self.served.backend.replace_engine

    def launch(self):
        self.commands.append(self.variants.root)
        if self.commands[-1] == self.broken:
            raise FileNotFoundError(2, "No such file or directory")
        return self.factory()

    def answer(self, process, message):
        if isinstance(message, wire.StatusRequestFrame):
            process.send(native_peer.status_event(message.correlation_id))
        elif isinstance(message, wire.RequestFrame):
            threading.Thread(target=self.generate, args=(process, message)).start()

    def generate(self, process, message):
        prompt = len(message.prompt_tokens)
        process.send(wire.StartEvent(message.request_id, 0, 0))
        process.send(wire.TokensEvent(message.request_id, 0, (1,)))
        self.hold.wait(3)
        reason = wire.FinishReason.STOP
        process.send(
            wire.DoneEvent(message.request_id, reason, prompt, 1, 10, 20, 30, ())
        )

    def ask(self, model):
        status, _, payload = self.served.request(
            "POST",
            "/v1/chat/completions",
            chat_body(model=model, max_tokens=4, reasoning_effort="none"),
        )
        return status, json.loads(payload)

    def test_a_request_names_the_version_the_engine_holds(self):
        for model, root in (
            ("test-model", "/plain"),
            ("test-model-short", "/short"),
            ("a", "/short"),
            ("test-model", "/plain"),
        ):
            with self.subTest(model=model):
                status, answer = self.ask(model)
                self.assertEqual(status, 200, answer)
                self.assertEqual(self.commands[-1], root)
                self.assertEqual(answer["model"], self.variants.current)
        self.assertEqual(self.commands, ["/plain", "/short", "/plain"])
        # The engine before each has exited, and none of it reads as a failure.
        self.assertIsNotNone(self.factory.processes[0].poll())
        self.assertIsNotNone(self.factory.processes[1].poll())
        self.console.assert_not_called()

    def test_a_version_that_cannot_start_leaves_the_one_before(self):
        self.broken = "/short"
        stopped = self.served.backend.on_stopped = mock.Mock()
        for _ in range(2):
            status, refused = self.ask("test-model-short")
            self.assertEqual(status, 400)
            self.assertEqual(refused["error"]["code"], "model_unavailable")
            self.assertEqual(self.ask("a")[0], 200)
            self.assertEqual(self.variants.current, "test-model")
        self.assertEqual(self.commands, ["/plain"] + ["/short", "/plain"] * 2)
        stopped.assert_not_called()
        self.broken = None
        self.assertEqual(self.ask("test-model-short")[0], 200)

    def test_a_running_request_is_not_interrupted(self):
        self.hold.clear()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            running = pool.submit(self.ask, "test-model")
            wait_until(lambda: self.variants.users == 1)
            status, refused = self.ask("test-model-short")
            self.assertEqual(status, 400)
            self.assertEqual(refused["error"]["code"], "model_busy")
            self.hold.set()
            self.assertEqual(running.result(3)[0], 200)
        self.assertEqual(self.commands, ["/plain"])
        self.assertEqual(self.ask("test-model-short")[0], 200)

    def test_versions_are_listed_and_counting_tokens_loads_none(self):
        _, _, payload = self.served.request("GET", "/v1/models")
        models = {item["id"]: item for item in json.loads(payload)["data"]}
        self.assertEqual(list(models), ["test-model", "test-model-short", "a"])
        self.assertNotIn("root", models["test-model-short"])
        self.assertEqual(models["a"]["root"], "test-model")
        status, _, _ = self.served.request(
            "POST",
            "/v1/messages/count_tokens",
            {
                "model": "test-model-short",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.commands, ["/plain"])


class VariantOptionTests(unittest.TestCase):
    def test_the_option_names_a_directory(self):
        args = api.parse_args(
            ["root", "--model", "a/b", "--variant", "a/c=/x=y", "--variant=d=/z"]
        )
        self.assertEqual(args.variant, [("a/c", "/x=y"), ("d", "/z")])

    def test_it_refuses_the_model_itself_and_no_directory(self):
        for value in ("a/b=/x", "a/c", "a/c=", "=/x"):
            with self.subTest(value), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    api.parse_args(["root", "--model", "a/b", "--variant", value])


if __name__ == "__main__":
    unittest.main()
