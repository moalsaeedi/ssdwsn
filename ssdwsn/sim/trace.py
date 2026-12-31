"""Packet-level trace output (JSON Lines).

One JSON object per line, always with ``t`` (simulated time, s) and ``ev``:

=============  ==================================================================
``tx``         a frame went on the air: ``node``, ``dst`` (-1 = broadcast),
               ``kind`` (data/ack), ``type`` (SDN-WISE packet type), ``bytes``,
               ``dur`` (airtime, s)
``collision``  a frame was lost at its intended receiver ``node`` because of
               interference: ``src``, ``type``
``corrupt``    the same, but because of noise or fading
``mac_fail``   the MAC gave up on a frame: ``node``, ``dst``, ``reason``
``gen``        the application generated packet ``uid`` at ``src`` for ``dst``
``deliver``    packet ``uid`` reached its destination: ``hops``, ``delay`` (s)
``drop``       packet ``uid`` was dropped at ``node``: ``reason``
``ctrl_drop``  a control packet was dropped: ``reason``
``ctrl_in``    a packet reached the controller through sink ``node``
``ctrl_out``   the controller sent a packet through sink ``node``
``death``      node ``node`` ran out of energy
``event``      a named counter was incremented: ``name`` (scenario events,
               route repairs, attack drops...)
=============  ==================================================================

Use ``kinds`` to keep only some record types, for example ``{"gen", "deliver", "drop"}``
for an end-to-end packet log.
"""

import json


class Tracer:
    def __init__(self, target, kinds=None, buffer_lines=2000):
        if hasattr(target, "write"):
            self._f = target
            self._own = False
        else:
            self._f = open(target, "w")
            self._own = True
        self.kinds = set(kinds) if kinds else None
        self._buf = []
        self._n = buffer_lines
        self.sim = None
        self.records = 0

    def bind(self, sim):
        self.sim = sim

    def write(self, ev, **fields):
        if self.kinds is not None and ev not in self.kinds:
            return
        rec = {"t": round(self.sim.now, 7) if self.sim else None, "ev": ev}
        rec.update(fields)
        self._buf.append(json.dumps(rec, separators=(",", ":")))
        self.records += 1
        if len(self._buf) >= self._n:
            self.flush()

    def flush(self):
        if self._buf:
            self._f.write("\n".join(self._buf) + "\n")
            self._buf = []
        self._f.flush()

    def close(self):
        self.flush()
        if self._own:
            self._f.close()
