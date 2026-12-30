"""Regression tests for the SDN-WISE packet / flow-entry classes shared by the
emulator and the simulator."""

import re

from ssdwsn.data.addr import Addr
from ssdwsn.openflow.action import ForwardUnicastAction
from ssdwsn.openflow.entry import Entry
from ssdwsn.openflow.packet import DataPacket, RequestPacket
from ssdwsn.openflow.window import Window
from ssdwsn.util.constants import Constants as ct


def _dst_entry(dst):
    e = Entry()
    e.addWindow(Window().setOperator(ct.EQUAL).setSize(ct.W_SIZE_1)
                .setLhsOperandType(ct.PACKET).setLhs(ct.DST_INDEX)
                .setRhsOperandType(ct.CONST).setRhs(dst))
    e.addAction(ForwardUnicastAction(nxtHop=Addr(7)))
    return e


def test_data_packet_payload_roundtrip():
    payload = bytearray(range(20))
    p = DataPacket(net=1, src=Addr(3), dst=Addr(9), payload=payload)
    assert bytes(p.getPayload()) == bytes(payload)
    assert len(p.toByteArray()) == ct.DFLT_HDR_LEN + len(payload)
    q = DataPacket(bytearray(p.toByteArray()))
    assert q.getSrc() == Addr(3) and q.getDst() == Addr(9)
    assert bytes(q.getPayload()) == bytes(payload)


def test_entry_bytes_roundtrip():
    e = _dst_entry(42)
    e.getStats().setIdle(17)
    e2 = Entry(bytearray(e.toByteArray()))
    assert e2.toByteArray() == e.toByteArray()
    assert e2.getStats().getIdle() == 17
    assert e2.getWindows()[0].getRhs() == 42


def test_wildcard_key_does_not_match_longer_address():
    key = Entry.getEntryWCKey(_dst_entry(5))
    assert re.fullmatch(key, Entry.getPacketWCKey(src=1, dst=5, typ=0))
    assert not re.fullmatch(key, Entry.getPacketWCKey(src=1, dst=50, typ=0))
    assert not re.fullmatch(key, Entry.getPacketWCKey(src=1, dst=15, typ=0))


def test_request_split_and_merge():
    data = DataPacket(net=1, src=Addr(3), dst=Addr(9), payload=bytearray(range(60)))
    raw = bytearray(data.toByteArray())
    parts = RequestPacket.createReqPacket(1, Addr(3), Addr(0), 300, raw)
    n = -(-len(raw) // ct.REQUEST_PAYLOAD_SIZE)
    assert len(parts) == n
    assert all(p.getTotal() == n for p in parts)
    assert all(p.getId() == 300 % 256 for p in parts)
    if n == 2:
        merged = RequestPacket.mergeReqPackets(parts[1], parts[0])
        assert merged.toByteArray() == data.toByteArray()


def test_addr_hash_and_eq():
    assert Addr(5) == Addr(5)
    assert hash(Addr(5)) == hash(Addr(5))
    assert Addr(5) != Addr(6)
    assert (Addr(5) == 5) is False
    assert len({Addr(1), Addr(1), Addr(2)}) == 2


def test_entry_with_two_actions_roundtrip():
    e = _dst_entry(42)
    e.addAction(ForwardUnicastAction(nxtHop=Addr(300)))
    e2 = Entry(bytearray(e.toByteArray()))
    assert len(e2.getActions()) == 2
    assert e2.toByteArray() == e.toByteArray()
