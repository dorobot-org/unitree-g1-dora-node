"""Wraps the ``rt/lowstate`` subscriber with a ``latest()`` interface.

Kills the previous state_read_failed safety_event spam (we had a
deliberate gap where ``main()`` constructed the LocoClient but never
subscribed to ``rt/lowstate``, so the state-loop emitted
``state_read_failed`` at 50 Hz). With this wrapper plus
``__main__.py`` wiring, the subscriber gets the latest LowState from
DDS and the state-loop publishes real state envelopes.

Used by both:
  - :class:`UnitreeG1Node` — passed in via the existing ``lowstate_sub``
    constructor arg (was always there; just never populated).
  - :class:`LowCmdController` — needs ``latest()`` to read
    ``mode_machine`` and current joint q before publishing LowCmd.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional


logger = logging.getLogger("unitree_g1_node.lowstate_sub")


class LowStateSubscriber:
    """Holds the last received LowState; exposes ``latest()``.

    Constructor takes the underlying DDS subscriber type (must accept a
    callback via ``.Init(handler, queue_size)``). Designed so the unit
    tests can substitute :class:`unitree_g1_node._offline_sdk.FakeLowStateSub`
    directly — same ``latest()`` shape.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Any = None
        self._received_ns = 0
        self._received_utc_ns = 0
        self._channel: Any = None

    def attach(self, dds_sub: Any) -> None:
        """Wire ``dds_sub.Init(handler, ...)`` to update ``latest()``."""
        self._channel = dds_sub
        dds_sub.Init(self._on_msg, 10)
        logger.debug("DDS state subscriber attached")

    def _on_msg(self, msg: Any) -> None:
        with self._lock:
            self._latest = msg
            self._received_ns = time.monotonic_ns()
            self._received_utc_ns = time.time_ns()

    def latest(self, *, max_age_ns: int | None = None) -> Optional[Any]:
        sample = self.latest_sample(max_age_ns=max_age_ns)
        return None if sample is None else sample[0]

    def latest_sample(self, *, max_age_ns: int | None = None) -> tuple[Any, int, int] | None:
        with self._lock:
            if self._latest is None:
                return None
            if max_age_ns is not None and time.monotonic_ns() - self._received_ns > max_age_ns:
                return None
            return self._latest, self._received_ns, self._received_utc_ns


def make_lowstate_subscriber() -> LowStateSubscriber:
    """Construct a subscriber, lazily import unitree_sdk2py, and attach to ``rt/lowstate``.

    Raises ``ImportError`` if unitree_sdk2py isn't available. Caller is
    expected to handle the import-failure path (e.g., fall back to
    :class:`unitree_g1_node._offline_sdk.FakeLowStateSub`).
    """
    from unitree_sdk2py.core.channel import ChannelSubscriber  # noqa: PLC0415
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # noqa: PLC0415

    sub = LowStateSubscriber()
    dds_sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.attach(dds_sub)
    return sub
