"""Refuses to start UnitreeG1Node when another controller holds motion-switcher mode.

Per spec Appendix B line 535, only one process at a time may issue
direct `rt/lowcmd` writes. v1 implementation: probe
MotionSwitcherClient.CheckMode() during start(); if a non-empty mode is
held and the holder is unknown, raise ControllerGuardError. The host
script is expected to explicitly release competing controllers.

This guard does NOT auto-release — that's destructive on a shared DDS
LAN. Operator policy must coordinate.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class ControllerGuardError(RuntimeError):
    pass


class ControllerGuard:
    def __init__(
        self,
        *,
        motion_switcher: Any = None,
        # Optional: a list of mode names we tolerate (e.g., empty / our own).
        allowed_modes: Optional[tuple] = None,
    ):
        self._switcher = motion_switcher
        self._allowed_modes = allowed_modes or ("",)  # empty mode = nobody holds it

    def check(self) -> None:
        if self._switcher is None:
            logger.info("motion_switcher not configured; skipping G1 controller guard check")
            return
        try:
            current = self._switcher.CheckMode()
        except Exception as exc:
            raise ControllerGuardError(
                f"MotionSwitcherClient.CheckMode() raised {type(exc).__name__}: {exc}"
            ) from exc
        # CheckMode returns either a string or a (code, name) tuple depending
        # on unitree_sdk2_python version. Normalize.
        if isinstance(current, tuple):
            current_name = str(current[1]) if len(current) >= 2 else ""
        else:
            current_name = str(current or "")
        if current_name and current_name not in self._allowed_modes:
            raise ControllerGuardError(
                f"Unitree G1 motion mode {current_name!r} is held by another "
                f"controller — refusing to start UnitreeG1Node. Release the "
                f"mode first or pass allowed_modes=({current_name!r},) if "
                f"intentional."
            )
