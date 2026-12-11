"""HeartbeatWatchdog — fires `on_timeout` once when heartbeat lapses during motion.

Vendor-node-local watchdog helper with zero external SDK imports.

This is the data-only piece; the threading + publishing happens in UnitreeG1Node.
`tick()` is intended to be called from a periodic worker (e.g. 100 ms cadence).
"""

from __future__ import annotations

import time
from typing import Callable


class HeartbeatWatchdog:
    def __init__(
        self,
        timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
        on_timeout: Callable[[], None] = lambda: None,
    ) -> None:
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._on_timeout = on_timeout
        self._last_beat: float = clock()
        self._motion_active: bool = False
        self._already_fired: bool = False

    def beat(self) -> float:
        self._last_beat = self._clock()
        self._already_fired = False
        return self._last_beat + self._timeout_s

    def set_motion_active(self, active: bool) -> None:
        self._motion_active = bool(active)

    def tick(self) -> bool:
        if not self._motion_active or self._already_fired:
            return False
        if self._clock() - self._last_beat <= self._timeout_s:
            return False
        self._already_fired = True
        try:
            self._on_timeout()
        except Exception:
            pass
        return True
