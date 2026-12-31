"""Performance metrics: per-packet records, MAC/PHY counters, energy and lifetime.

Only data packets *generated after the warm-up* are used for delivery ratio,
delay and throughput.  Control overhead and energy are measured over the
measurement window ``[warmup, end]``.
"""

import math
from collections import Counter

PACKET_TYPE_NAMES = {0: "data", 1: "beacon", 2: "report", 3: "request", 4: "response",
                     5: "open_path", 6: "config", 7: "reg_proxy", 8: "aggr"}


def percentile(sorted_values, q):
    if not sorted_values:
        return float("nan")
    k = (len(sorted_values) - 1) * q
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


class Metrics:
    def __init__(self, sim, warmup):
        self.sim = sim
        self.warmup = warmup
        self.network = None
        self.tracer = None
        self.generated = {}         # uid -> (t, src, dst)
        self.delivered = {}         # uid -> (t, hops)
        self.dropped = {}           # uid -> reason (first drop only)
        self.drop_reasons = Counter()
        self.ctrl_drop_reasons = Counter()
        self.frames_tx = Counter()  # packet type name -> frames on air (measurement window)
        self.frames_all = Counter()  # same, whole run (never reset)
        self.bytes_tx = Counter()
        self.airtime = Counter()
        self.collisions = 0
        self.corruptions = 0
        self.cca_busy = 0
        self.retransmissions = 0
        self.duplicates = 0
        self.mac_failures = Counter()
        self.events = Counter()     # controller / data plane events
        self.deaths = {}            # node -> time
        self.samples = []
        self._energy_at_warmup = None
        self._measuring = warmup <= 0
        self.payload_bits_delivered = 0
        self.reports_generated = 0
        self.report_delays = []       # s, reports delivered to a sink (not aggregated)
        #: reports that reached a sink inside an AGGR packet (their own delay is not known)
        self.reports_aggregated = 0
        self.hop_samples = []

    # ------------------------------------------------------------------
    @property
    def measuring(self):
        return self.sim.now >= self.warmup

    def start_measurement(self):
        for n in self.network.nodes:
            n.energy.update(self.sim.now)
        self._energy_at_warmup = {n.idx: n.energy.consumed for n in self.network.nodes}
        self._comm_at_warmup = {n.idx: n.energy.communication for n in self.network.nodes}
        self._radio_at_warmup = {n.idx: n.energy.radio_on_time for n in self.network.nodes}
        self.frames_tx.clear()
        self.bytes_tx.clear()
        self.airtime.clear()
        self.collisions = self.corruptions = self.cca_busy = 0
        self.retransmissions = self.duplicates = 0
        self.mac_failures.clear()
        self.ctrl_drop_reasons.clear()
        self.events.clear()
        self._measuring = True

    # -- channel / mac ----------------------------------------------------
    def on_transmission(self, frame, dur):
        if frame.kind == "ack":
            name = "ack"
        else:
            name = PACKET_TYPE_NAMES.get(frame.packet.getType(), "other")
        self.frames_tx[name] += 1
        self.frames_all[name] += 1
        self.bytes_tx[name] += frame.nbytes
        self.airtime[name] += dur
        if self.tracer is not None:
            self.tracer.write("tx", node=frame.src, dst=frame.dst, kind=frame.kind, type=name,
                              bytes=frame.nbytes, dur=round(dur, 7))

    def on_collision(self, frame, receiver):
        self.collisions += 1
        if self.tracer is not None:
            self.tracer.write("collision", node=receiver, src=frame.src, type=self._ptype(frame))

    def on_corruption(self, frame, receiver):
        self.corruptions += 1
        if self.tracer is not None:
            self.tracer.write("corrupt", node=receiver, src=frame.src, type=self._ptype(frame))

    @staticmethod
    def _ptype(frame):
        return "ack" if frame.kind == "ack" else PACKET_TYPE_NAMES.get(frame.packet.getType(), "other")

    def on_cca_busy(self, node):
        self.cca_busy += 1

    def on_retransmission(self, frame):
        self.retransmissions += 1

    def on_duplicate(self, frame):
        self.duplicates += 1

    def on_mac_failure(self, frame, reason):
        self.mac_failures[reason] += 1
        if self.tracer is not None:
            self.tracer.write("mac_fail", node=frame.src, dst=frame.dst, type=self._ptype(frame), reason=reason)

    def event(self, name, n=1):
        self.events[name] += n
        if self.tracer is not None:
            self.tracer.write("event", name=name, n=n)

    # -- data packets -----------------------------------------------------
    def on_generated(self, uid, src, dst):
        self.generated[uid] = (self.sim.now, src, dst)
        if self.tracer is not None:
            self.tracer.write("gen", uid=uid, src=src, dst=dst)

    def on_delivered(self, uid, hops, payload_bytes):
        if uid in self.delivered or uid not in self.generated:
            return
        self.delivered[uid] = (self.sim.now, hops)
        if self.tracer is not None:
            self.tracer.write("deliver", uid=uid, hops=hops, delay=round(self.sim.now - self.generated[uid][0], 7))
        if self.generated[uid][0] >= self.warmup:
            self.payload_bits_delivered += 8 * payload_bytes

    def on_drop(self, uid, reason, node=None):
        if uid is None:
            return
        self.drop_reasons[reason] += 1
        if self.tracer is not None:
            if node is None:
                self.tracer.write("drop", uid=uid, reason=reason)
            else:
                self.tracer.write("drop", uid=uid, reason=reason, node=node)
        if uid not in self.dropped and uid not in self.delivered:
            self.dropped[uid] = reason

    def on_control_drop(self, reason):
        self.ctrl_drop_reasons[reason] += 1
        if self.tracer is not None:
            self.tracer.write("ctrl_drop", reason=reason)

    def on_report_generated(self):
        if self.sim.now >= self.warmup:
            self.reports_generated += 1

    def on_report_delivered(self, delay):
        if self.sim.now - delay >= self.warmup:
            self.report_delays.append(delay)

    def on_aggregate_delivered(self, reports, delay):
        """An AGGR packet carrying ``reports`` reports reached a sink ``delay`` s after
        the aggregator sent it. The reports count as delivered for ``report_pdr``;
        ``report_delay_*`` stays the delay of plain REPORT packets."""
        if self.sim.now - delay >= self.warmup:
            self.reports_aggregated += reports

    def on_death(self, idx):
        self.deaths[idx] = self.sim.now
        if self.tracer is not None:
            self.tracer.write("death", node=idx)

    # -- time series ------------------------------------------------------
    def sample(self):
        net = self.network
        now = self.sim.now
        battery = [n for n in net.nodes if not n.is_sink]
        res = [n.energy.residual(now) for n in battery]
        gen = sum(1 for t, _, _ in self.generated.values() if t >= self.warmup)
        dlv = sum(1 for u, (t, _) in self.delivered.items() if self.generated[u][0] >= self.warmup)
        self.samples.append({
            "time": round(now, 3),
            "alive": sum(1 for n in battery if n.alive),
            "residual_energy_mean_j": sum(res) / len(res) if res else 0.0,
            "residual_energy_min_j": min(res) if res else 0.0,
            "generated": gen,
            "delivered": dlv,
            "pdr": dlv / gen if gen else float("nan"),
            "frames": sum(self.frames_tx.values()),
            "rules": sum(len(n.flow_table) for n in net.nodes),
        })

    # -- summary ----------------------------------------------------------
    def summary(self):
        net = self.network
        now = self.sim.now
        window = max(1e-9, now - self.warmup)
        gen = {u: v for u, v in self.generated.items() if v[0] >= self.warmup}
        # packets generated too late to be delivered are not counted as lost
        horizon = now - net.cfg.protocol.pending_timeout
        gen_eval = {u: v for u, v in gen.items() if v[0] <= horizon or u in self.delivered}
        delays, hops = [], []
        for u in gen:
            d = self.delivered.get(u)
            if d is not None:
                delays.append((d[0] - gen[u][0]) * 1000.0)
                hops.append(d[1])
        delays.sort()
        n_dlv = len(delays)
        n_gen = len(gen_eval)
        mean_delay = sum(delays) / n_dlv if n_dlv else float("nan")
        jitter = (math.sqrt(sum((x - mean_delay) ** 2 for x in delays) / n_dlv) if n_dlv else float("nan"))

        battery = [n for n in net.nodes if not n.is_sink]
        base = self._energy_at_warmup or {}
        cbase = getattr(self, "_comm_at_warmup", None) or {}
        for n in battery:
            n.energy.update(now)
        consumed = [n.energy.consumed - base.get(n.idx, 0.0) for n in battery]
        comm = [n.energy.communication - cbase.get(n.idx, 0.0) for n in battery]
        rbase = getattr(self, "_radio_at_warmup", None) or {}
        t0 = self.warmup if rbase else 0.0
        radio = [(n.energy.radio_on_time - rbase.get(n.idx, 0.0))
                 / max(1e-9, self.deaths.get(n.idx, now) - t0) for n in battery]
        total_e = sum(consumed)
        mean_e = total_e / len(consumed) if consumed else 0.0
        std_e = (math.sqrt(sum((x - mean_e) ** 2 for x in consumed) / len(consumed)) if consumed else 0.0)
        death_times = sorted(self.deaths[i] for i in self.deaths if not net.nodes[i].is_sink)
        n_bat = len(battery)

        def nth_death(frac):
            k = int(math.ceil(frac * n_bat))
            return death_times[k - 1] if 0 < k <= len(death_times) else float("nan")

        data_frames = self.frames_tx.get("data", 0)
        ctrl_types = ("beacon", "report", "request", "response", "open_path", "config", "reg_proxy", "aggr")
        ctrl_frames = sum(self.frames_tx.get(t, 0) for t in ctrl_types)
        ctrl_bytes = sum(self.bytes_tx.get(t, 0) for t in ctrl_types)
        data_bytes = self.bytes_tx.get("data", 0)
        lost = Counter(self.dropped[u] for u in gen_eval if u in self.dropped and u not in self.delivered)
        undelivered = n_gen - sum(1 for u in gen_eval if u in self.delivered)
        lost["in_flight_or_unknown"] = max(0, undelivered - sum(lost.values()))

        s = {
            "sim_time_s": round(now, 3),
            "measured_window_s": round(window, 3),
            "nodes": net.n,
            "generated": n_gen,
            "delivered": sum(1 for u in gen_eval if u in self.delivered),
            "pdr": (sum(1 for u in gen_eval if u in self.delivered) / n_gen) if n_gen else float("nan"),
            "delay_mean_ms": mean_delay,
            "delay_p50_ms": percentile(delays, 0.5),
            "delay_p95_ms": percentile(delays, 0.95),
            "delay_p99_ms": percentile(delays, 0.99),
            "jitter_ms": jitter,
            "reports_generated": self.reports_generated,
            "report_pdr": ((len(self.report_delays) + self.reports_aggregated) / self.reports_generated)
            if self.reports_generated else float("nan"),
            "report_delay_mean_ms": (1000.0 * sum(self.report_delays) / len(self.report_delays)) if self.report_delays else float("nan"),
            "report_delay_p95_ms": 1000.0 * percentile(sorted(self.report_delays), 0.95),
            "hops_mean": sum(hops) / len(hops) if hops else float("nan"),
            "throughput_bps": self.payload_bits_delivered / window,
            "energy_total_j": total_e,
            "energy_mean_j": mean_e,
            "energy_max_j": max(consumed) if consumed else 0.0,
            "energy_std_j": std_e,
            "energy_comm_mean_j": (sum(comm) / len(comm)) if comm else 0.0,
            "link_changes": getattr(getattr(net, "dynamics", None), "link_changes", 0),
            "radio_duty_cycle": (sum(radio) / len(radio)) if radio else float("nan"),
            "energy_per_delivered_mj": (total_e * 1000.0 / n_dlv) if n_dlv else float("nan"),
            "residual_energy_min_j": min((n.energy.residual(now) for n in battery), default=0.0),
            "first_node_death_s": death_times[0] if death_times else float("nan"),
            "half_nodes_death_s": nth_death(0.5),
            "alive_fraction": (sum(1 for n in battery if n.alive) / n_bat) if n_bat else 1.0,
            "data_frames": data_frames,
            "control_frames": ctrl_frames,
            "control_bytes": ctrl_bytes,
            "data_bytes": data_bytes,
            "control_overhead_ratio": (ctrl_bytes / (ctrl_bytes + data_bytes)) if (ctrl_bytes + data_bytes) else float("nan"),
            "control_frames_per_delivered": (ctrl_frames / n_dlv) if n_dlv else float("nan"),
            "ack_frames": self.frames_tx.get("ack", 0),
            "collisions": self.collisions,
            "corrupted_frames": self.corruptions,
            "retransmissions": self.retransmissions,
            "cca_busy": self.cca_busy,
            "mac_drops": sum(self.mac_failures.values()),
            "duplicates": self.duplicates,
            "requests": self.events.get("request_sent", 0),
            "rules_installed": self.events.get("rule_installed", 0),
            "table_full": self.events.get("table_full", 0),
            "rules_mean": (sum(len(n.flow_table) for n in battery) / n_bat) if n_bat else 0.0,
        }
        for reason, cnt in sorted(lost.items()):
            s["lost_" + reason] = cnt
        for name, cnt in sorted(self.frames_tx.items()):
            s["frames_" + name] = cnt
        return s
