"""Opt-in inference counts for a dedicated extractor."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

_COUNTERS = (
    "compact_calls",
    "compact_pairs",
    "cache_lookups",
    "cache_hits",
    "eligible_groups",
    "nonempty_groups",
)


class InferenceDiagnostics:
    """Collect adapter activity for one successful, serial harness session."""

    __slots__ = ("_claimed", "_lock", "_result")

    def __init__(self) -> None:
        self._lock = Lock()
        self._claimed = False
        self._result: dict[str, int] | None = None

    @contextmanager
    def _collect(self) -> Iterator[dict[str, int]]:
        # Serialize ownership only. Requests within the session must be serial.
        with self._lock:
            if self._claimed:
                raise RuntimeError("InferenceDiagnostics is for single use")
            self._claimed = True
        counts = dict.fromkeys(_COUNTERS, 0)
        yield counts
        # Publish only after normal teardown. Even a saved adapter cannot
        # change this snapshot after exit.
        with self._lock:
            self._result = counts.copy()

    def snapshot(self) -> dict[str, int]:
        """Return independent totals after a successful context exit."""
        with self._lock:
            if self._result is None:
                raise RuntimeError("No completed diagnostic session")
            return self._result.copy()
