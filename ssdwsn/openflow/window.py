#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
 * Copyright (C) 2022 ssdwsn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""
"""This code is a refactoring of the logic written in SDN-Wise implementation of OpenFlow protocol.
Ref:https://github.com/sdnwiselab/sdn-wise-java
@article{Anadiotis:2019,
    author    = {{Angelos-Christos} Anadiotis and Laura Galluccio and Sebastiano Milardo and Giacomo Morabito and Sergio Palazzo},
    title     = {{SD-WISE: A Software-Defined WIreless SEnsor network}},
    journal   = {Computer Networks},
    volume    = {159},
    pages     = {84 - 95},
    year      = {2019},
    doi       = {10.1016/j.comnet.2019.04.029},
    url       = {http://www.sciencedirect.com/science/article/pii/S1389128618312192},
}
"""

import os
from ssdwsn.util.utils import getBitRange, getCompOperatorFromString, setBitRange, mergeBytes, getOperandFromString, getCompOperatorToString, getNetworkPacketByteName
from ssdwsn.util.constants import Constants as ct


# --- Shared mode convention -------------------------------------------------
# SSDWSN_MODE env var, default "enhanced"; "legacy" reproduces the audited
# defects and must be labelled as legacy in any reported result. Prefer
# ssdwsn.util.mode (created by another worker) but import it defensively so
# this module still works if that file is absent.
def resolve_mode(mode=None):
    """Normalise ``mode`` (str / Enum / Config-like / None) to a string.

    ``None`` means: read the shared convention now (util.mode if present,
    else the SSDWSN_MODE environment variable, default "enhanced").
    """
    if mode is not None:
        value = getattr(mode, "mode", mode)          # Config-like
        value = getattr(value, "value", value)       # Enum-like
        text = str(value).strip().lower()
        if text in ("", "enhanced", "enhance", "new"):
            return "enhanced"
        if text in ("legacy", "original", "old"):
            return "legacy"
        raise ValueError("mode must be 'enhanced' or 'legacy', got %r" % (mode,))
    try:
        from ssdwsn.util.mode import current_mode
        return resolve_mode(current_mode())
    except Exception:
        return resolve_mode(os.environ.get("SSDWSN_MODE", "enhanced"))


def is_legacy_mode(mode=None):
    return resolve_mode(mode) == "legacy"


def is_enhanced_mode(mode=None):
    return resolve_mode(mode) == "enhanced"


class Window(object):
    """Matching Window"""
    def __init__(self, window:bytearray=None, size:int=None):
        """Initiate the matching part of a flow table entry

        Args:
            window (bytearray, optional): array of bytes contains the matching expression. Defaults to None.
            size (int, optional): size in bytes of a window. Defaults to None.
        """
        if not size:
            size = ct.W_SIZE
            
        if window:
            if len(window) == ct.W_SIZE:
                self.window = window
            else:
                self.window = bytearray(size)
        else:
            self.window = bytearray(size)
        
    @classmethod    
    def fromString(cls, val):
        frm = Window()
        operands = val.split(" ")
        if len(operands) == ct.W_LEN:            
            lhs = operands[0]
            tmpLhs = getOperandFromString(lhs)
            frm.setLhsOperandType(tmpLhs[0])
            frm.setLhs(tmpLhs[1])
            
            frm.setOperator(getCompOperatorFromString(operands[1]))

            rhs = operands[2]
            tmpRhs = getOperandFromString(rhs)
            frm.setRhsOperandType(tmpRhs[0])
            frm.setRhs(tmpRhs[1])

            if(lhs in ct.W_LHS_OPTIONS or rhs in ct.W_RHS_OPTIONS):
                frm.setSize(ct.W_SIZE_1)

        return frm

    def getLhsOperandType(self):
        return getBitRange(self.window[ct.W_OP_INDEX], ct.W_LEFT_BIT, ct.W_LEFT_LEN)
    
    def getLhs(self):
        return mergeBytes(self.window[ct.W_LEFT_INDEX_H], self.window[ct.W_LEFT_INDEX_L])    

    def getLhsToString(self):
        return {
            ct.CONST: self.getLhs(),
            ct.PACKET: "P.%s"% getNetworkPacketByteName(self.getLhs()),
            ct.STATUS: "R.%s"% self.getLhs()
        }.get(self.getLhsOperandType(), "")        

    def getRhsOperandType(self):
        return getBitRange(self.window[ct.W_OP_INDEX], ct.W_RIGHT_BIT, ct.W_RIGHT_LEN)
    
    def getRhs(self):
        return mergeBytes(self.window[ct.W_RIGHT_INDEX_H], self.window[ct.W_RIGHT_INDEX_L])    

    def getRhsToString(self):
        return {
            ct.CONST: self.getRhs(),
            ct.PACKET: "P.%s"% getNetworkPacketByteName(self.getRhs()),
            ct.STATUS: "R.%s"% self.getRhs()
        }.get(self.getRhsOperandType(), "")
        
    def getOperator(self):
        return getBitRange(self.window[ct.W_OP_INDEX], ct.W_OP_BIT, ct.W_OP_LEN)

    def setOperator(self, val):
        self.window[ct.W_OP_INDEX] = setBitRange(self.window[ct.W_OP_INDEX], ct.W_OP_BIT, ct.W_OP_LEN, val)
        return self

    def setLhsOperandType(self, val):
        self.window[ct.W_OP_INDEX] = setBitRange(self.window[ct.W_OP_INDEX], ct.W_LEFT_BIT, ct.W_LEFT_LEN, val)
        return self
       
    def setLhs(self, val):
        self.window[ct.W_LEFT_INDEX_H] = int(val) >> 8
        self.window[ct.W_LEFT_INDEX_L] = int(val) & 0xff
        return self
  
    def setLhsOperator(self, val):
        self.window[ct.W_OP_INDEX] = setBitRange(self.window[ct.W_OP_INDEX], ct.W_OP_BIT, ct.W_OP_LEN, val)
        return self
                 
    def setRhsOperandType(self, val):
        self.window[ct.W_OP_INDEX] = setBitRange(self.window[ct.W_OP_INDEX], ct.W_RIGHT_BIT, ct.W_RIGHT_LEN, val)        
        return self
       
    def setRhs(self, val):
        self.window[ct.W_RIGHT_INDEX_H] = int(val) >> 8
        self.window[ct.W_RIGHT_INDEX_L] = int(val) & 0xff
        return self
    
    def getSize(self):
        return getBitRange(self.window[ct.W_OP_INDEX], ct.W_SIZE_BIT, ct.W_SIZE_LEN)

    def setSize(self, val):
        self.window[ct.W_OP_INDEX] = setBitRange(self.window[ct.W_OP_INDEX], ct.W_SIZE_BIT, ct.W_SIZE_LEN, val)
        return self

    def getSizeToString(self):
        return ""
    
    def toByteArray(self):
        return self.window

    def hashCode(self):
        return hash(self.window)        
        

    # --- Enhanced window evaluation -------------------------------------
    # The original runFlowMatch never evaluated windows: it regex-matched
    # a src/dst/typ key, ignoring every other field and operator. These
    # helpers evaluate the actual window expression deterministically.
    @staticmethod
    def _packet_bytes(packet):
        """Normalise a packet to a list of byte values, or None."""
        if packet is None:
            return None
        if isinstance(packet, dict):
            return packet
        for attr in ("toIntArray", "toByteArray"):
            fn = getattr(packet, attr, None)
            if callable(fn):
                return list(fn())
        if isinstance(packet, (bytes, bytearray, list, tuple)):
            return list(packet)
        return None

    def _operand_value(self, operand_type, operand, packet, status_register):
        """Resolve one operand; None means out of range / unavailable."""
        if operand_type == ct.NULL:
            return 0
        if operand_type == ct.CONST:
            return int(operand)
        if operand_type == ct.PACKET:
            data = self._packet_bytes(packet)
            if data is None:
                return None
            if isinstance(data, dict):
                names = {ct.SRC_INDEX: ("src", "SRC"), ct.DST_INDEX: ("dst", "DST"),
                         ct.TYP_INDEX: ("typ", "type", "TYP"),
                         ct.LEN_INDEX: ("len", "LEN"), ct.NET_INDEX: ("net", "NET"),
                         ct.TTL_INDEX: ("ttl", "TTL")}
                for key in (operand,) + names.get(operand, ()):
                    if key in data:
                        return int(data[key])
                return None
            source = data
        elif operand_type == ct.STATUS:
            if status_register is None:
                return None
            source = list(status_register)
        else:
            return None
        if self.getSize() == ct.W_SIZE_1:
            if operand + 1 >= len(source):
                return None
            return mergeBytes(source[operand], source[operand + 1])
        if operand >= len(source):
            return None
        return int(source[operand])

    def matches(self, packet, status_register=None) -> bool:
        """Evaluate this window against a packet (enhanced semantics).

        ``packet`` may be a Packet-like object (toIntArray/toByteArray),
        bytes/bytearray/list of byte values, or a dict keyed by byte
        index or field name (src/dst/typ/...). All operators and operand
        locations (CONST/PACKET/STATUS/NULL) are honoured; an
        out-of-range operand never matches.
        """
        lhs = self._operand_value(self.getLhsOperandType(), self.getLhs(),
                                  packet, status_register)
        rhs = self._operand_value(self.getRhsOperandType(), self.getRhs(),
                                  packet, status_register)
        if lhs is None or rhs is None:
            return False
        op = self.getOperator()
        if op == ct.EQUAL:
            return lhs == rhs
        if op == ct.NOT_EQUAL:
            return lhs != rhs
        if op == ct.GREATER:
            return lhs > rhs
        if op == ct.LESS:
            return lhs < rhs
        if op == ct.GREATER_OR_EQUAL:
            return lhs >= rhs
        if op == ct.LESS_OR_EQUAL:
            return lhs <= rhs
        return False

    def specificity(self):
        """Deterministic specificity score tuple (higher = narrower).

        Equality beats a bounded comparison, which beats a strict
        comparison, which beats inequality; packet/status operands and
        two-byte operands add specificity.
        """
        op_score = {ct.EQUAL: 3, ct.GREATER_OR_EQUAL: 2,
                    ct.LESS_OR_EQUAL: 2, ct.GREATER: 1, ct.LESS: 1,
                    ct.NOT_EQUAL: 0}.get(self.getOperator(), 0)
        operand_score = sum(
            1 for t in (self.getLhsOperandType(), self.getRhsOperandType())
            if t in (ct.PACKET, ct.STATUS))
        return (op_score, operand_score, int(self.getSize()))

    def __eq__(self, other):
        return isinstance(other, Window) and bytes(self.window) == bytes(other.window)

    def __ne__(self, other):
        return not (self == other)

    def __hash__(self):
        return hash(bytes(self.window))

    def __repr__(self):
        return str(self)

    def __str__(self):
        return '{} {} {}'.format(self.getLhsToString(), getCompOperatorToString(int(self.getOperator())), self.getRhsToString())