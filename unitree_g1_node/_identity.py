"""Device identity for the G1 body, read from the kernel ARP table.

Only the MAC behind ``peer_ip`` on the wired interface is proven. It does not
prove that DDS samples came from that host, and a stale ARP entry survives a
body swap until the kernel re-resolves it.
"""

from __future__ import annotations

_ARP_RESOLVED = 0x2


def read_peer_mac(iface: str, peer_ip: str, arp_path: str = "/proc/net/arp") -> str | None:
    """Return the lowercase MAC of a resolved ``peer_ip`` entry on ``iface``."""
    try:
        with open(arp_path, encoding="ascii", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    for line in lines[1:]:
        fields = line.split()
        if len(fields) < 6 or fields[0] != peer_ip or fields[5] != iface:
            continue
        try:
            flags = int(fields[2], 16)
        except ValueError:
            continue
        mac = fields[3].lower()
        octets = mac.split(":")
        if (
            not flags & _ARP_RESOLVED
            or len(octets) != 6
            or any(len(o) != 2 or not all(c in "0123456789abcdef" for c in o) for o in octets)
            or all(int(o, 16) == 0 for o in octets)
        ):
            continue
        return mac
    return None


def device_identity(iface: str, body_ip: str, arp_path: str = "/proc/net/arp") -> str | None:
    """Return ``g1-mac:<mac>`` for the body, or None when it cannot be read."""
    mac = read_peer_mac(iface, body_ip, arp_path)
    return None if mac is None else f"g1-mac:{mac}"
