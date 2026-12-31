"""Deterministic discrete-event simulation kernel.

All model components schedule callbacks on a single :class:`Simulator`.  Time is
*simulated* (seconds, float) and never depends on the host CPU, so a run is
fully reproducible for a given configuration and seed.

Randomness is split into independent, named streams (``sim.rng('mac')``,
``sim.rng('traffic')``, ...).  Each stream is derived from the master seed and
its name, so adding random draws in one component (e.g. a new controller) does
not change the random sequence seen by the others.  This gives *common random
numbers* across compared solutions: two controllers evaluated with the same seed
see the same topology, the same traffic arrivals and the same shadowing.
"""

import heapq
import itertools
import random


class Event:
    """A scheduled callback. Cancel it with :meth:`cancel`."""

    __slots__ = ("time", "seq", "fn", "args", "cancelled")

    def __init__(self, time, seq, fn, args):
        self.time = time
        self.seq = seq
        self.fn = fn
        self.args = args
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def __lt__(self, other):
        # FIFO among events scheduled for the same instant
        return (self.time, self.seq) < (other.time, other.seq)


class Simulator:
    """Event queue + simulated clock + reproducible random streams."""

    def __init__(self, seed=1):
        self.seed = seed
        self.now = 0.0
        self._queue = []
        self._seq = itertools.count()
        self._rngs = {}
        self._stopped = False
        #: True once stop() was called (e.g. the network died); stays set
        self.halted = False
        self.events_processed = 0

    # -- randomness -----------------------------------------------------------
    def rng(self, stream):
        """Independent ``random.Random`` for a named stream (deterministic)."""
        r = self._rngs.get(stream)
        if r is None:
            r = random.Random("ssdwsn:%s:%s" % (self.seed, stream))
            self._rngs[stream] = r
        return r

    # -- scheduling -----------------------------------------------------------
    def schedule(self, delay, fn, *args):
        """Run ``fn(*args)`` after ``delay`` seconds of simulated time."""
        if delay < 0:
            raise ValueError("cannot schedule an event in the past (delay=%r)" % delay)
        ev = Event(self.now + delay, next(self._seq), fn, args)
        heapq.heappush(self._queue, ev)
        return ev

    def schedule_at(self, time, fn, *args):
        return self.schedule(max(0.0, time - self.now), fn, *args)

    def stop(self):
        self._stopped = True
        self.halted = True

    def run(self, until):
        """Process events until simulated time ``until`` (inclusive) or stop()."""
        self._stopped = False
        queue = self._queue
        while queue and not self._stopped:
            ev = queue[0]
            if ev.time > until:
                break
            heapq.heappop(queue)
            if ev.cancelled:
                continue
            self.now = ev.time
            self.events_processed += 1
            ev.fn(*ev.args)
        if not self._stopped:
            self.now = max(self.now, until)
        return self.now

    @property
    def pending(self):
        return sum(1 for e in self._queue if not e.cancelled)
