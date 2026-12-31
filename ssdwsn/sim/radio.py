"""PHY layer models: path loss, shadowing/fading, IEEE 802.15.4 bit/packet error rate.

All quantities are in dB/dBm.  Path-loss models are pure functions of distance
and configuration; randomness (shadowing, fading) is drawn from the simulator's
named random streams so that runs are reproducible.
"""

import math

SPEED_OF_LIGHT = 299792458.0


def dbm_to_mw(dbm):
    return 10.0 ** (dbm / 10.0)


def mw_to_dbm(mw):
    if mw <= 0:
        return -math.inf
    return 10.0 * math.log10(mw)


# --------------------------------------------------------------------------
# path loss models  (return the loss in dB, positive)
# --------------------------------------------------------------------------
def _wavelength(cfg):
    return SPEED_OF_LIGHT / (cfg.frequency_ghz * 1e9)


def friis_loss(d, cfg):
    d = max(d, 0.01)
    lam = _wavelength(cfg)
    return 20.0 * math.log10(4.0 * math.pi * d / lam)


def log_distance_loss(d, cfg):
    d0 = cfg.reference_distance_m
    d = max(d, 0.01)
    pl0 = friis_loss(d0, cfg)
    if d <= d0:
        return friis_loss(d, cfg)
    return pl0 + 10.0 * cfg.path_loss_exponent * math.log10(d / d0)


def two_ray_ground_loss(d, cfg):
    d = max(d, 0.01)
    ht = hr = cfg.antenna_height_m
    d_cross = 4.0 * math.pi * ht * hr / _wavelength(cfg)
    if d < d_cross:
        return friis_loss(d, cfg)
    return 40.0 * math.log10(d) - 20.0 * math.log10(ht * hr)


def itu_indoor_loss(d, cfg):
    """ITU-R P.1238 indoor model (office, 2.4 GHz: N = 30 dB/decade)."""
    d = max(d, 1.0)
    f_mhz = cfg.frequency_ghz * 1000.0
    n = 30.0
    return 20.0 * math.log10(f_mhz) + n * math.log10(d) + cfg.itu_floor_loss_db * cfg.itu_floors - 28.0


def unit_disk_loss(d, cfg):
    """No loss within ``unit_disk_range_m``, no signal beyond (ns-3
    RangePropagationLossModel). Used for cross-checks against idealised
    models; in-range links are all equally strong."""
    return 0.0 if d <= cfg.unit_disk_range_m else 1e9


PATH_LOSS_MODELS = {
    "unit_disk": unit_disk_loss,
    "friis": friis_loss,
    "log_distance": log_distance_loss,
    "log_normal_shadowing": log_distance_loss,  # + shadowing term
    "two_ray_ground": two_ray_ground_loss,
    "itu_indoor": itu_indoor_loss,
}

# aliases used by the SSDWSN web UI / emulator configuration
PATH_LOSS_ALIASES = {
    "logNormalShadowing": "log_normal_shadowing",
    "twoRayGround": "two_ray_ground",
    "ITU": "itu_indoor",
}


def path_loss_fn(name):
    name = PATH_LOSS_ALIASES.get(name, name)
    try:
        return PATH_LOSS_MODELS[name]
    except KeyError:
        raise ValueError("unknown propagation model %r (choose from %s)"
                         % (name, ", ".join(sorted(PATH_LOSS_MODELS))))


def uses_shadowing(name):
    return PATH_LOSS_ALIASES.get(name, name) == "log_normal_shadowing"


def max_range(cfg):
    """Distance (m) where the mean received power equals the sensitivity."""
    if PATH_LOSS_ALIASES.get(cfg.propagation, cfg.propagation) == "unit_disk":
        return cfg.unit_disk_range_m
    fn = path_loss_fn(cfg.propagation)
    budget = cfg.tx_power_dbm + 2 * cfg.antenna_gain_dbi - cfg.rx_sensitivity_dbm
    lo, hi = 0.01, 1.0
    while fn(hi, cfg) < budget and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if fn(mid, cfg) < budget:
            lo = mid
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------
# IEEE 802.15.4 2.4 GHz O-QPSK error model (IEEE 802.15.4-2006, Annex E)
# --------------------------------------------------------------------------
_BINOM16 = [math.comb(16, k) for k in range(17)]


def oqpsk_ber(sinr_db):
    sinr = 10.0 ** (sinr_db / 10.0)
    total = 0.0
    for k in range(2, 17):
        total += (-1) ** k * _BINOM16[k] * math.exp(20.0 * sinr * (1.0 / k - 1.0))
    ber = (8.0 / 15.0) * (1.0 / 16.0) * total
    return min(max(ber, 0.0), 0.5)


def packet_error_rate(sinr_db, nbytes):
    """Probability that a frame of ``nbytes`` (PSDU incl. MAC header) is corrupted."""
    if sinr_db > 12.0:  # BER < 1e-12: avoid the cost of the series
        return 0.0
    if sinr_db < -6.0:
        return 1.0
    key = round(sinr_db, 2)
    ber = _BER_CACHE.get(key)
    if ber is None:
        ber = _BER_CACHE[key] = oqpsk_ber(key)
    return 1.0 - (1.0 - ber) ** (8 * nbytes)


_BER_CACHE = {}


def ber(sinr_db):
    """Cached O-QPSK bit error rate (SINR rounded to 0.01 dB)."""
    if sinr_db > 12.0:
        return 0.0
    if sinr_db < -6.0:
        return 0.5
    key = round(sinr_db, 2)
    b = _BER_CACHE.get(key)
    if b is None:
        b = _BER_CACHE[key] = oqpsk_ber(key)
    return b


def airtime(nbytes, cfg):
    """Time on air (s) of a PSDU of ``nbytes`` bytes including the PHY header."""
    return (nbytes + cfg.phy_header_bytes) * 8.0 / cfg.bitrate_bps


class LinkModel:
    """Pre-computed mean received power between every pair of nodes.

    ``rx_power(i, j)`` is the mean power (dBm) node ``j`` receives from ``i``.
    Static shadowing is drawn once per link from the ``shadowing`` stream;
    per-frame fading (if enabled) is added by :meth:`sample`.
    """

    def __init__(self, positions, cfg, sim, dynamics=None):
        self.cfg = cfg
        self.n = len(positions)
        self.positions = positions
        fn = path_loss_fn(cfg.propagation)
        shadow = uses_shadowing(cfg.propagation) and cfg.shadowing_std_db > 0
        rng = sim.rng("shadowing")
        self._fading_rng = sim.rng("fading")
        # only keep links whose mean power can matter for reception/interference
        floor = cfg.noise_floor_dbm - 10.0
        eirp = cfg.tx_power_dbm + 2 * cfg.antenna_gain_dbi
        self.loss_fn, self.eirp, self.floor = fn, eirp, floor
        self.static_shadowing = shadow
        # pairs whose power can change during the run (dynamics): their static
        # (location) shadowing is kept: tracked[(i, j)] = [s_ij, s_ji], i < j
        self.tracked = {}
        #: extra attenuation (dB) of directed links (scenario events)
        self.extra = {}
        self._orig = {}
        self.dynamic_apply = None
        track_all = dynamics is not None and dynamics.mobility != "none"
        margin = (4.0 * dynamics.shadowing_std_db
                  if dynamics is not None and dynamics.shadowing_std_db > 0 else None)
        self.power = [dict() for _ in range(self.n)]
        self.distance = [dict() for _ in range(self.n)]
        for i in range(self.n):
            xi, yi = positions[i]
            for j in range(i + 1, self.n):
                xj, yj = positions[j]
                d = math.hypot(xi - xj, yi - yj)
                loss = fn(d, cfg)
                s_ij = rng.gauss(0.0, cfg.shadowing_std_db) if shadow else 0.0
                s_ji = s_ij if (cfg.symmetric_shadowing or not shadow) else rng.gauss(0.0, cfg.shadowing_std_db)
                p_ij = eirp - loss - s_ij
                p_ji = eirp - loss - s_ji
                if p_ij >= floor:
                    self.power[i][j] = p_ij
                    self.distance[i][j] = d
                if p_ji >= floor:
                    self.power[j][i] = p_ji
                    self.distance[j][i] = d
                if track_all or (margin is not None and max(p_ij, p_ji) >= floor - margin):
                    self.tracked[(i, j)] = [s_ij, s_ji]

    def set_pair(self, i, j, d, s_ij, s_ji):
        """Re-evaluate the mean power of link i<->j at distance ``d`` with total
        shadowing ``s_ij`` (i->j) and ``s_ji`` (j->i)."""
        loss = self.loss_fn(d, self.cfg)
        extra = self.extra
        for a, b, s in ((i, j, s_ij), (j, i, s_ji)):
            p = self.eirp - loss - s - extra.get((a, b), 0.0)
            if p >= self.floor:
                self.power[a][b] = p
                self.distance[a][b] = d
            else:
                self.power[a].pop(b, None)
                self.distance[a].pop(b, None)

    def attenuate(self, i, j, db):
        """Add ``db`` of loss to the directed link i -> j (negative to undo)."""
        key = (i, j)
        total = self.extra.get(key, 0.0) + db
        if abs(total) < 1e-9:
            self.extra.pop(key, None)
        else:
            self.extra[key] = total
        pair = (min(i, j), max(i, j))
        if pair in self.tracked and self.dynamic_apply is not None:
            self.dynamic_apply([pair])
            return
        if key not in self._orig:
            self._orig[key] = (self.power[i].get(j), self.distance[i].get(j))
        p0, d0 = self._orig[key]
        if p0 is None:
            return
        p = p0 - self.extra.get(key, 0.0)
        if p >= self.floor:
            self.power[i][j] = p
            self.distance[i][j] = d0
        else:
            self.power[i].pop(j, None)
            self.distance[i].pop(j, None)

    def rx_power(self, i, j):
        return self.power[i].get(j, -math.inf)

    def audible(self, i):
        """Nodes that can sense (energy above noise-10dB) transmissions of ``i``."""
        return self.power[i]

    def sample(self, mean_dbm):
        if self.cfg.fading_std_db > 0:
            return mean_dbm + self._fading_rng.gauss(0.0, self.cfg.fading_std_db)
        return mean_dbm

    def neighbors_ground_truth(self, i):
        """Nodes whose mean power from ``i`` is above the sensitivity."""
        s = self.cfg.rx_sensitivity_dbm
        return [j for j, p in self.power[i].items() if p >= s]
