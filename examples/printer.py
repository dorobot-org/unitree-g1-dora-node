#!/usr/bin/env python3
"""Mode B example sink — prints any messages the unitree-g1 node emits.

Subscribes to cmd_response, capabilities, state, safety_event and prints
each as a tagged JSON line so smoke runs are human-readable.
"""
import json
import sys

from dora import Node


def _print(tag: str, raw) -> None:
    if hasattr(raw, "to_pylist"):
        payloads = raw.to_pylist()
    else:
        payloads = list(raw)
    for entry in payloads:
        try:
            decoded = json.loads(entry) if isinstance(entry, str) else entry
        except (json.JSONDecodeError, TypeError):
            decoded = entry
        print(f"[{tag}] {json.dumps(decoded)}", flush=True)


def main() -> None:
    node = Node()
    for event in node:
        if event.get("type") != "INPUT":
            continue
        tag = event.get("id", "?")
        _print(tag, event.get("value"))


if __name__ == "__main__":
    sys.exit(main() or 0)
