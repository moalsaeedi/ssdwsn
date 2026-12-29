"""Calibrated protocol-fidelity rerun: shared preset and telemetry model.

Calibration preset: the parallel calibration task preset
ns3_41_legacy_sync_v1 (fastsim.protocol.NS3_CALIBRATED_PRESET),
corroborated by an independent sweep here against the ns-3.41
cross-validation anchor (validation/crossval/CROSS_VALIDATION.md):
legacy synchronised reporting, 600 s, seeds 5/6/7, archived topologies
at 25/50/100 motes. ns-3 targets (data PDR / report PDR / data delay):
25: 0.997/0.492/9.6 ms, 50: 0.991/0.362/13.2 ms, 100: 0.982/0.243/19.1 ms.
The ns-3 arm had always-on radios, so the calibrated preset disables
duty cycling to match the anchor configuration; it is therefore a
calibration to that configuration, not to a duty-cycled deployment.
See CALIBRATED_RERUN.md for the fitted values and residual gaps, and
calibration_fit.json for the sweep rows.
"""
import copy
import math
import random

# Fitted preset (see calibration_fit.json). All other ProtocolConfig
# fields keep their cited defaults.
# Parallel calibration task preset (fastsim.protocol
# NS3_CALIBRATED_PRESET, name below), adopted when it appeared in the
# workspace during this rerun. An independent sweep here
# (calibration_fit.json) corroborated the same direction and found a
# marginally closer report/delay fit at cca -85 with mac_min_be=4;
# the shared preset is used for coordination, keeping macMinBE at the
# IEEE 802.15.4 default.
CALIBRATED_PRESET_NAME = "ns3_41_legacy_sync_v1"
CALIBRATED_PRESET = {
    "duty_cycling": False,        # ns-3 anchor arm: always-on radio
    "cca_threshold_dbm": -83.0,   # default -77; fitted
    "capture_sinr_db": -3.0,      # default 3; fitted
}

# Costly imperfect telemetry parameters (Track F agent observation).
# Routine observation is report-path state: delayed, lossy, noisy.
# A telemetry refresh is a poll: it costs packets and energy, takes
# one control epoch to return, and can fail.
TELEMETRY = {
    "delay_s": 30.0,              # observation is state from t-30 s
    "p_miss_per_epoch": 0.25,     # per node, entry not updated this epoch
    "batt_frac_lognoise_sigma": 0.10,
    "link_loss_noise_sigma": 0.15,
    "distance_jitter_p": 0.10,    # +/-1 hop with this probability
    "refresh_delay_epochs": 1,    # result visible next control epoch
    "refresh_success_p": 0.70,
    # Poll cost: request+response per hop. Energy per hop-frame uses
    # CC2420 TX+RX airtime for a 61-byte report-sized frame at
    # 250 kbit/s: (17.4+18.8) mA * 61*8/250000 s = 0.0707 mC per hop
    # per direction; recorded as a separate accounting metric and
    # deducted from the polled node's battery as its share.
    "refresh_ctrl_packets_per_hop": 2,
    "refresh_energy_mc_per_hop": 0.141,
}


class TelemetryCache:
    """Delayed, lossy, noisy agent observation over true telemetry.

    The agent receives, per node, the last successfully delivered
    report-path entry: true (fault-corrupted, as in _telemetry) state
    from `delay_s` ago, with per-epoch missingness and measurement
    noise on battery fraction, per-neighbour link loss and distance.
    alive/next_hop are stale only through delay/missingness, never
    flipped. evidence_quality/stale_fields/conflict_fields are carried
    from the delayed entry, so a faulty-telemetry fault is still
    labelled, but only after the delay and only if delivered.
    telemetry_age_s is set honestly to the entry age.
    """

    def __init__(self, seed, params=None):
        self.p = dict(TELEMETRY, **(params or {}))
        self.rng = random.Random(seed ^ 0x7E1E)
        self.history = []          # (t, obs) true telemetry snapshots
        self.cache = {}            # nid -> received entry (dict)
        self.cache_t = {}          # nid -> sim time entry describes
        self.pending_refresh = {}  # nid -> epoch time it matures
        self.refreshed_ok = set()  # nodes whose poll returned
        self.refresh_attempts = 0
        self.refresh_successes = 0
        self.refresh_ctrl_packets = 0
        self.refresh_energy_mc = 0.0
        self.obs_age_samples = []

    def _noisy(self, entry):
        o = copy.deepcopy(entry)
        rng = self.rng
        if o.get("batt_frac") is not None:
            o["batt_frac"] = min(1.0, max(0.0, o["batt_frac"] * math.exp(
                rng.gauss(0.0, self.p["batt_frac_lognoise_sigma"]))))
        if o.get("link_loss_by_neighbor"):
            noisy = {}
            for v, lp in o["link_loss_by_neighbor"].items():
                noisy[v] = round(min(1.0, max(0.0, lp + rng.gauss(
                    0.0, self.p["link_loss_noise_sigma"]))), 4)
            o["link_loss_by_neighbor"] = noisy
            o["link_loss_neighbors"] = sorted(
                v for v, lp in noisy.items() if lp > 0.5)
        if isinstance(o.get("distance"), int) and o["distance"] < 10 ** 8:
            if rng.random() < self.p["distance_jitter_p"]:
                o["distance"] = max(0, o["distance"] + rng.choice((-1, 1)))
        return o

    def observe(self, t, true_obs, control_period=15.0):
        """Return the agent-visible observation at control epoch t."""
        self.history.append((t, true_obs))
        # Mature pending refreshes against current true state first:
        # a successful poll returns fresh (lightly noisy) state.
        matured = [nid for nid, mt in self.pending_refresh.items()
                   if t >= mt]
        for nid in matured:
            del self.pending_refresh[nid]
            if nid in true_obs and self.rng.random() < \
                    self.p["refresh_success_p"]:
                self.refresh_successes += 1
                self.refreshed_ok.add(nid)
                entry = self._noisy(true_obs[nid])
                entry["stale_fields"] = []
                entry["conflict_fields"] = []
                entry["evidence_quality"] = "fresh"
                self.cache[nid] = entry
                self.cache_t[nid] = t
        # Delayed report-path update.
        target_t = t - self.p["delay_s"]
        delayed = None
        for ht, hobs in self.history:
            if ht <= target_t:
                delayed = (ht, hobs)
            else:
                break
        if delayed is None:
            delayed = self.history[0]
        dt, dobs = delayed
        for nid, entry in dobs.items():
            if nid not in self.cache:
                self.cache[nid] = self._noisy(entry)
                self.cache_t[nid] = dt
            elif self.cache_t[nid] < dt and \
                    self.rng.random() >= self.p["p_miss_per_epoch"]:
                # Only replace with strictly newer report-path state;
                # a matured refresh (cache_t == t) is never overwritten
                # by the delayed stream in the same epoch.
                if self.cache_t[nid] < t:
                    self.cache[nid] = self._noisy(entry)
                    self.cache_t[nid] = dt
        obs = {}
        for nid, entry in self.cache.items():
            o = copy.deepcopy(entry)
            age = t - self.cache_t[nid]
            o["telemetry_age_s"] = age
            if nid != "sink" and not o.get("is_sink"):
                self.obs_age_samples.append(age)
            obs[nid] = o
        # Drop history older than needed.
        self.history = [(ht, h) for ht, h in self.history
                        if ht > target_t - control_period] or \
            [self.history[-1]]
        return obs

    def request_refresh(self, t, nid, hops, control_period=15.0):
        """Register a poll; returns (ctrl_packets, energy_mc) charged."""
        self.refresh_attempts += 1
        hops = max(1, int(hops))
        pkts = self.p["refresh_ctrl_packets_per_hop"] * hops
        energy = self.p["refresh_energy_mc_per_hop"] * hops
        self.refresh_ctrl_packets += pkts
        self.refresh_energy_mc += energy
        self.pending_refresh[nid] = t + \
            self.p["refresh_delay_epochs"] * control_period
        return pkts, energy

    def summary(self):
        ages = self.obs_age_samples
        return {
            "telemetry_refresh_attempts": self.refresh_attempts,
            "telemetry_refresh_successes": self.refresh_successes,
            "telemetry_refresh_ctrl_packets": self.refresh_ctrl_packets,
            "telemetry_refresh_energy_mc": round(self.refresh_energy_mc, 3),
            "telemetry_obs_age_mean_s": round(
                sum(ages) / len(ages), 2) if ages else None,
        }
