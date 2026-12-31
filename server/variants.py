"""Several prepared versions of one model, of which the engine holds one at a time.

A request names the version it wants. When the engine holds another, the request waits
while the engine is replaced; requests that use the held version keep it there.
"""

import contextlib
import threading
import time

from .errors import APIError

# How long a request for another version waits for the running ones to end.
PATIENCE_SECONDS = 10.0


class Variants:
    def __init__(self, roots, *, patience=PATIENCE_SECONDS):
        """`roots` maps each version's name to its model directory; the first is loaded."""
        self.roots = dict(roots)
        self.current = next(iter(self.roots))
        self.patience = patience
        # Takes a function that makes the wanted version current and returns its undoing,
        # calls it once the engine has stopped, and returns when its replacement serves.
        self.replace_engine = None
        self.changed = threading.Condition()
        self.users = 0
        self.switching = False

    @property
    def root(self):
        return self.roots[self.current]

    @contextlib.contextmanager
    def using(self, name, gone=lambda: False):
        """Hold the version `name` loaded; a name of no version takes the loaded one.
        Nothing is replaced for a client that `gone` says has left."""
        self._take(name if isinstance(name, str) and name in self.roots else None, gone)
        try:
            yield
        finally:
            with self.changed:
                self.users -= 1
                self.changed.notify_all()

    def refusal(self, ask):
        """What `ask` answers while no replacement is under way: one is no failure."""
        while True:
            with self.changed:
                self.changed.wait_for(lambda: not self.switching)
            refusal = ask()
            if refusal is None or not self.switching:
                return refusal

    def _load(self, name):
        previous, self.current = self.current, name
        return lambda: setattr(self, "current", previous)

    def _take(self, name, gone):
        deadline = time.monotonic() + self.patience
        with self.changed:
            while True:
                if self.switching:
                    # The engine's start has its own time limit.
                    self.changed.wait()
                    deadline = time.monotonic() + self.patience
                elif name in (None, self.current):
                    self.users += 1
                    return
                elif not self.users:
                    if gone():
                        raise ConnectionResetError("client left before its version")
                    self.switching = True
                    break
                elif not self.changed.wait(deadline - time.monotonic()):
                    if time.monotonic() >= deadline:
                        # 400: clients retry a 409 or a 503 for minutes, in silence.
                        raise APIError(
                            400,
                            f"{self.current} is answering another request, and only "
                            f"one version is in memory at a time: retry {name} when "
                            f"it is done, or use {self.current}",
                            "model_busy",
                        )
        try:
            self.replace_engine(lambda: self._load(name))
        except BaseException:
            with self.changed:
                self.switching = False
                self.changed.notify_all()
            raise
        with self.changed:
            self.switching = False
            self.users += 1
            self.changed.notify_all()
