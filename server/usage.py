"""A line of figures for each finished request, and their sums for the /stats page.

The lines hold counts, times and names, never what a request or an answer says.
"""

import json
import os
import re
import threading
import time
from datetime import datetime

_SESSION_HEADERS = (
    "x-claude-code-session-id",
    "x-opencode-session",
    "x-session-affinity",
    "x-session-id",
)
_CLIENTS = {"claude-cli": "Claude Code", "mozilla": "chat"}
_COUNTS = ("prompt", "cached", "output", "decoded", "decode_ms", "waited", "wait_ms")


def origin(headers, model):
    """Who asks and which model answers."""
    agent = re.match(r"[\w.-]+", headers.get("User-Agent", ""))
    client = agent[0].lower()[:40] if agent else "other"
    sessions = (headers.get(name) for name in _SESSION_HEADERS)
    return {
        "model": model,
        "client": _CLIENTS.get(client, client),
        "session": next((value[:80] for value in sessions if value), None),
    }


def _entry(asked, record):
    metrics = record.get("metrics", {})
    latency = metrics.get("request_latency", {})
    decoded = metrics.get("decode", {}).get("tokens", 0)
    # One cancelled before its output may not have read its prompt.
    read = record.get("completion_tokens", 0) or record["outcome"] == "stop"
    timed = "stream_tokens_per_second" in latency
    return {
        "time": time.time(),
        **asked,
        "outcome": record["outcome"],
        "prompt": record["prompt_tokens"] if read else 0,
        "cached": metrics.get("cache", {}).get("matched_tokens", 0) if read else 0,
        "output": record.get("completion_tokens", 0),
        "decoded": decoded if timed else 0,
        "decode_ms": round(latency["first_token_to_done_ms"], 1) if timed else 0,
        "waited": int("ttft_ms" in latency),
        "wait_ms": round(latency.get("ttft_ms", 0), 1),
    }


class _Sums:
    def __init__(self):
        self.requests = 0
        self.sessions = set()
        self.counts = dict.fromkeys(_COUNTS, 0)

    def add(self, entry):
        self.requests += 1
        if entry.get("session"):
            self.sessions.add(entry["session"])
        for name in _COUNTS:
            self.counts[name] += entry.get(name, 0)

    def read(self):
        return {
            "requests": self.requests,
            "sessions": len(self.sessions),
            **self.counts,
        }


class _Period:
    def __init__(self):
        self.total = _Sums()
        self.models = {}
        self.clients = {}

    def add(self, entry):
        self.total.add(entry)
        self.models.setdefault(entry["model"], _Sums()).add(entry)
        self.clients.setdefault(entry["client"], _Sums()).add(entry)

    def read(self):
        return {
            "total": self.total.read(),
            "models": {name: sums.read() for name, sums in self.models.items()},
            "clients": {name: sums.read() for name, sums in self.clients.items()},
        }


class UsageLog:
    def __init__(self, path):
        self.path = path
        self.started_at = time.time()
        self.lock = threading.Lock()
        self._forget()
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(self._open())

    def _forget(self):
        # Sums of the file's first `_summed` bytes; the rest is read when asked for.
        self._summed = 0
        self._launch, self._all = _Period(), _Period()
        self._days, self._months = {}, {}

    def _open(self):
        return os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_RDWR, 0o600)

    def add(self, asked, record):
        line = json.dumps(_entry(asked, record), ensure_ascii=False) + "\n"
        # One append, so lines never mix, and no wait for a summary being read.
        with open(self._open(), "ab", buffering=0) as file:
            file.write(line.encode())

    def summary(self):
        with self.lock:
            with open(self._open(), "rb") as file:
                # Shorter: the file was replaced.
                if os.fstat(file.fileno()).st_size < self._summed:
                    self._forget()
                file.seek(self._summed)
                for line in file:
                    # A line still being written is read next time.
                    if not line.endswith(b"\n"):
                        break
                    self._summed += len(line)
                    self._sum(line)
            return {
                "started_at": self.started_at,
                "launch": self._launch.read(),
                "all": self._all.read(),
                "months": {name: p.read() for name, p in self._months.items()},
                "days": {name: p.read() for name, p in self._days.items()},
            }

    def _sum(self, line):
        try:
            entry = json.loads(line)
            day = datetime.fromtimestamp(entry["time"]).strftime("%Y-%m-%d")
            periods = [
                self._all,
                self._months.setdefault(day[:7], _Period()),
                self._days.setdefault(day, _Period()),
            ]
            if entry["time"] >= self.started_at:
                periods.append(self._launch)
            for period in periods:
                period.add(entry)
        except (ValueError, KeyError, TypeError):
            # A line cut by a power loss costs that line only.
            pass
