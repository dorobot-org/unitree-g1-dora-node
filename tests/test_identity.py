import pytest

from unitree_g1_node._identity import device_identity, read_peer_mac

HEADER = "IP address       HW type     Flags       HW address            Mask     Device\n"


def _arp(tmp_path, *rows):
    path = tmp_path / "arp"
    path.write_text(HEADER + "".join(rows))
    return str(path)


def _row(ip="192.168.123.161", flags="0x2", mac="AA:BB:CC:00:11:22", dev="enp3s0"):
    return f"{ip:<16} 0x1         {flags}         {mac}     *        {dev}\n"


def test_device_id_from_arp_table_not_env(tmp_path, monkeypatch):
    args = ("enp3s0", "192.168.123.161")
    assert read_peer_mac(*args, arp_path=_arp(tmp_path, _row(dev="wlan0"))) is None
    assert read_peer_mac(*args, arp_path=_arp(tmp_path, _row(flags="0x0"))) is None
    assert read_peer_mac(*args, arp_path=_arp(tmp_path, _row(mac="00:00:00:00:00:00"))) is None
    assert read_peer_mac(*args, arp_path=_arp(tmp_path, _row(ip="192.168.123.99"))) is None
    assert read_peer_mac(*args, arp_path=str(tmp_path / "missing")) is None
    good = _arp(tmp_path, _row(ip="192.168.123.99"), _row())
    assert read_peer_mac(*args, arp_path=good) == "aa:bb:cc:00:11:22"
    monkeypatch.setenv("ROBOT_ID", "other")
    assert device_identity(*args, arp_path=good) == "g1-mac:aa:bb:cc:00:11:22"
    assert device_identity(*args, arp_path=_arp(tmp_path, _row(flags="0x0"))) is None
