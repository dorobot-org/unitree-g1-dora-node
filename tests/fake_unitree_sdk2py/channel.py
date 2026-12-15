"""``unitree_sdk2py.core.channel``: recording publishers and handler-driven subscribers."""

from __future__ import annotations

import copy

from . import _state


def ChannelFactoryInitialize(id: int = 0, networkInterface: str | None = None):  # noqa: N802, A002
    _state.current.factory_init.append((id, networkInterface))


class ChannelPublisher:
    def __init__(self, name: str, type):  # noqa: A002
        self.name = name
        self.type = type
        self.initialized = False
        self.messages: list = []
        _state.current.publishers.append(self)

    def Init(self):  # noqa: N802
        self.initialized = True

    def Write(self, sample, timeout: float | None = None):  # noqa: N802
        result = _state.current.write_results.get(self.name, True)
        if isinstance(result, BaseException):
            raise result
        if result is not False:
            self.messages.append(copy.deepcopy(sample))
        return result

    def Close(self):  # noqa: N802
        pass


class ChannelSubscriber:
    def __init__(self, name: str, type):  # noqa: A002
        self.name = name
        self.type = type
        self.handler = None
        self.closed = False
        _state.current.subscribers.append(self)

    def Init(self, handler=None, queueLen: int = 0):  # noqa: N802, N803
        self.handler = handler

    def Close(self):  # noqa: N802
        self.closed = True
