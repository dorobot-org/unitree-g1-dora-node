"""A read-only reader of the G1 locomotion FSM id, and a background poller for it.

``FsmReader`` holds a subclass of the vendor RPC ``Client`` for the "sport"
service (API version 1.0.0.0) that registers exactly one API: 7001, GetFsmId.
No other API is registered, so the client cannot issue any other request, and
no locomotion client is imported or constructed.

``FsmPoller`` calls the reader every 0.5 s on a daemon thread and caches the
result with the time the request started. The driver reads only that cached
sample (for a grant, for a recovery, and on every tick while the arm overlay is
in use) and never blocks its event loop on the RPC.
``unitree_sdk2py`` is imported only when a reader is constructed.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable, NamedTuple

logger = logging.getLogger("unitree_g1_node.fsm_reader")

_SERVICE_NAME = "sport"
_API_VERSION = "1.0.0.0"
_API_GET_FSM_ID = 7001
_TIMEOUT_S = 0.2
_THREAD_NAME = "unitree-g1-fsm-poller"


class FsmSample(NamedTuple):
    fsm_id: int | None
    ts_ns: int


class FsmReader:
    def __init__(self):
        from unitree_sdk2py.rpc.client import Client  # noqa: PLC0415

        class _GetFsmIdClient(Client):
            def __init__(self):
                super().__init__(_SERVICE_NAME, False)
                self._SetApiVerson(_API_VERSION)
                self._RegistApi(_API_GET_FSM_ID, 0)
                self.SetTimeout(_TIMEOUT_S)

        self._client = _GetFsmIdClient()

    def read(self) -> int | None:
        """The current FSM id, or None on an error code, a timeout, an exception or bad data."""
        try:
            code, data = self._client._Call(_API_GET_FSM_ID, "{}")
            if code != 0 or not isinstance(data, str):
                return None
            value = json.loads(data)
        except Exception:  # noqa: BLE001
            return None
        fsm_id = value.get("data") if isinstance(value, dict) else None
        return fsm_id if type(fsm_id) is int else None


class FsmPoller:
    def __init__(self, reader, *, period_s: float = 0.5, clock: Callable[[], int] = time.monotonic_ns):
        self._reader = reader
        self._period_s = period_s
        self._clock = clock
        self._lock = threading.Lock()
        self._sample: FsmSample | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> FsmSample | None:
        with self._lock:
            return self._sample

    def poll_once(self) -> FsmSample:
        """Read once and cache the result; a failed read caches ``fsm_id=None``."""
        started_ns = self._clock()
        try:
            fsm_id = self._reader.read()
        except Exception:  # noqa: BLE001
            logger.exception("FSM read failed")
            fsm_id = None
        sample = FsmSample(fsm_id, started_ns)
        with self._lock:
            self._sample = sample
        return sample

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=_THREAD_NAME, daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self._period_s)
