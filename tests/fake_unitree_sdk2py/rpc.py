"""``unitree_sdk2py.rpc.client.Client`` and the motion clients, recording what they are asked.

``Client`` mirrors the vendor base class: an API must be registered before
``_Call`` reaches the (fake) service, otherwise the call returns 3103. Replies
come from ``FakeSdk.rpc_reply``: a ``(code, data)`` pair, or an exception to raise.
``LocoClient`` and ``MotionSwitcherClient`` record their construction and every
method call, so a test can assert that none happened.
"""

from __future__ import annotations

from . import _state

RPC_ERR_CLIENT_API_NOT_REG = 3103


class Client:
    def __init__(self, serviceName: str, enabaleLease: bool = False):  # noqa: N803
        self.service_name = serviceName
        self.lease = enabaleLease
        self.api_version = None
        self.timeout = 1.0
        self.registered: list[int] = []
        _state.current.rpc_clients.append(self)

    def SetTimeout(self, timeout: float):  # noqa: N802
        self.timeout = timeout

    def _SetApiVerson(self, apiVersion: str):  # noqa: N802, N803
        self.api_version = apiVersion

    def _RegistApi(self, apiId: int, proirity: int):  # noqa: N802, N803
        self.registered.append(apiId)

    def _Call(self, apiId: int, parameter: str):  # noqa: N802, N803
        if apiId not in self.registered:
            return RPC_ERR_CLIENT_API_NOT_REG, None
        _state.current.rpc_calls.append((apiId, parameter))
        reply = _state.current.rpc_reply
        if isinstance(reply, BaseException):
            raise reply
        return reply


class _MotionClient:
    def __init__(self, *args, **kwargs):
        _state.current.motion_constructed.append(type(self).__name__)

    def __getattr__(self, name):
        def record(*args, **kwargs):
            _state.current.motion_calls.append(f"{type(self).__name__}.{name}")
            return 0

        return record


class LocoClient(_MotionClient):
    pass


class MotionSwitcherClient(_MotionClient):
    pass
