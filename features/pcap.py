"""Minimal PCAP writer for tests / replay fixtures (no payload storage concerns).

Writes Ethernet/IPv4/UDP/TCP frames with correct checksums. This is a test
fixture tool only — it never captures or sends traffic.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable, Tuple


def _csum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    total = sum(struct.unpack(f"!{len(data) // 2}H", data))
    total = (total >> 16) + (total & 0xFFFF)
    total += total >> 16
    return (~total) & 0xFFFF


def _ip_pkt(src: str, dst: str, proto: int, payload: bytes, ident: int = 1) -> bytes:
    hdr = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 20 + len(payload), ident, 0, 64, proto, 0,
        bytes(map(int, src.split("."))), bytes(map(int, dst.split("."))),
    )
    return hdr[:10] + struct.pack("!H", _csum(hdr + payload)) + hdr[12:] + payload


def udp_packet(src: str, dst: str, sport: int, dport: int, payload: bytes, ident: int = 1) -> bytes:
    length = 8 + len(payload)
    pseudo = bytes(map(int, src.split("."))) + bytes(map(int, dst.split("."))) + struct.pack("!BBH", 0, 17, length)
    chk = _csum(pseudo + struct.pack("!HHHH", sport, dport, length, 0) + payload)
    return _ip_pkt(src, dst, 17, struct.pack("!HHHH", sport, dport, length, chk) + payload, ident)


def tcp_packet(src: str, dst: str, sport: int, dport: int, flags: int, payload: bytes = b"", ident: int = 1) -> bytes:
    tcp_hdr = struct.pack("!HHIIHHHH", sport, dport, 1, 0, (5 << 12) | flags, 8192, 0, 0)
    pseudo = bytes(map(int, src.split("."))) + bytes(map(int, dst.split("."))) + struct.pack("!BBH", 0, 6, len(tcp_hdr) + len(payload))
    chk = _csum(pseudo + tcp_hdr + payload)
    return _ip_pkt(src, dst, 6, tcp_hdr[:16] + struct.pack("!H", chk) + tcp_hdr[18:] + payload, ident)


def _eth(payload: bytes) -> bytes:
    return b"\x00\x11\x22\x33\x44\x55" + b"\x00\xaa\xbb\xcc\xdd\xee" + struct.pack("!H", 0x0800) + payload


def write_test_pcap(path: str | Path, packets: Iterable[Tuple[float, bytes]]) -> Path:
    """Write ``[(timestamp_seconds, ip_packet), ...]`` as a PCAP file."""
    out = Path(path)
    with out.open("wb") as fh:
        fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, ip_pkt_bytes in packets:
            frame = _eth(ip_pkt_bytes)
            sec, usec = int(ts), int(round((ts - int(ts)) * 1e6))
            fh.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
            fh.write(frame)
    return out


def sample_packets() -> list:
    """Two flows: a 3-packet UDP exchange and a 5-packet TCP exchange."""
    return [
        (0.0, udp_packet("10.0.0.1", "8.8.8.8", 50000, 53, b"query-one")),
        (0.1, udp_packet("8.8.8.8", "10.0.0.1", 53, 50000, b"answer-one")),
        (0.2, udp_packet("10.0.0.1", "8.8.8.8", 50000, 53, b"query-two")),
        (1.0, tcp_packet("10.0.0.1", "93.184.216.34", 51000, 80, 0x02)),
        (1.1, tcp_packet("93.184.216.34", "10.0.0.1", 80, 51000, 0x12)),
        (1.2, tcp_packet("10.0.0.1", "93.184.216.34", 51000, 80, 0x10, b"GET / HTTP/1.0\r\n\r\n")),
        (1.3, tcp_packet("93.184.216.34", "10.0.0.1", 80, 51000, 0x18, b"HTTP/1.0 200 OK\r\n\r\nhello")),
        (1.4, tcp_packet("10.0.0.1", "93.184.216.34", 51000, 80, 0x11)),
    ]
