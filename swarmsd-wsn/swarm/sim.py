"""SwarmSD-WSN epoch simulator and agents.

Composition: static motes + 5-25 kinematic ground robots, total
100-250 nodes (screening 90+10). One typed interface co-controls
motion, reroute, reporting interval, aggregation, quarantine,
telemetry refresh, abstain and rollback. Guardrails block collision,
partition, critical-relay quarantine, energy-floor and budget breach,
logging prevented harmful actions separately.

Equal-budget rule: every agent faces the same total energy cap and
controller-packet cap per episode; actions beyond cap are refused and
counted. Decoupled baseline (decisive) runs coverage motion first,
then network repair, with no joint tradeoff. Co-control scores moves
jointly on coverage, connectivity, propulsion and partition risk and
adapts reporting/aggregation to congestion.

Reporting semantics labelled every row: legacy_fixed_5s_phase_shift
(period always 5 s, interval is phase only) and
corrected_variable_period. action_space_version=2 mechanisms aligned
(aggregation suppression, congestion, freshness), epoch abstraction.
"""
import math, random, copy
from dataclasses import dataclass, field

LEGACY = "legacy_fixed_5s_phase_shift"
CORRECTED = "corrected_variable_period"
SEMANTICS = (LEGACY, CORRECTED)
FAULTS = ("link_loss", "node_death", "controller_partition",
          "faulty_telemetry", "energy_hotspot", "rule_corruption",
          "stuck_robot", "localisation_drift")
AGENTS = ("do_nothing", "static_relay", "decoupled", "co_control",
          "rl_tabular")
FIELD = 200.0
RADIO_R = 42.0
SENSE_R = 26.0
SINK = (100.0, 100.0)
EPOCHS = 60            # 10 s epochs, 600 s episode
FAULT_EPOCH = 15
ROBOT_SPEED = 6.0      # m per epoch (0.6 m/s ground robot)
PROP_MC_PER_M = 900.0  # propulsion mC/m, modelling choice, sweep owed
RADIO_MC = 14.0        # per report hop approx
IDLE_MC = 80.0         # per node per epoch
ENERGY_CAP = 2_600_000.0   # mC total episode cap, equal all agents
CTRL_CAP = 9000            # controller packets cap, equal all agents
MIN_SEP = 4.0


@dataclass
class EpisodeConfig:
    agent: str = "co_control"
    fault: str = "link_loss"
    severity: int = 2
    semantics: str = LEGACY
    split: str = "seen_random_geometric"
    seed: int = 1
    n_static: int = 90
    n_robots: int = 10
    guardrails: bool = True
    qtable: dict = field(default_factory=dict)
    faults: tuple = ()          # compound faults; empty = (fault,)
    propulsion_mc_per_m: float = PROP_MC_PER_M
    harder: bool = False        # targeted death, drift execution error
    tier: str = "screening"
    energy_cap: float = None    # None = 26000 mC/node, equal all agents
    ctrl_cap: int = None        # None = 90 packets/node, equal all agents
    # Confirmatory extensions. Defaults preserve screening/harder
    # behaviour exactly: 200 m field, 25 tasks, true-graph guardrail.
    field_side: float = FIELD
    n_tasks: int = 25
    guardrail_variant: str = "true_graph"  # estimated_graph|true_graph|off
    ablation: str = "none"
    death_mode: str = "targeted"  # targeted|random (harder node death)
    learned_weights: dict = field(default_factory=dict)
    record_trajectory: bool = False

    @property
    def fault_list(self):
        return tuple(self.faults) if self.faults else (self.fault,)

    @property
    def fault_label(self):
        return "+".join(self.fault_list)

    @property
    def total_nodes(self):
        return self.n_static + self.n_robots

    @property
    def e_cap(self):
        return self.energy_cap if self.energy_cap is not None \
            else 26000.0 * self.total_nodes

    @property
    def c_cap(self):
        return self.ctrl_cap if self.ctrl_cap is not None \
            else 90 * self.total_nodes


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class World:
    def __init__(self, cfg):
        self.cfg = cfg
        rng = random.Random(cfg.seed * 7919 + 13)
        self.rng = rng
        n = cfg.n_static
        self.field = float(cfg.field_side)
        self.scale = self.field / FIELD
        self.sink = (self.field / 2.0, self.field / 2.0)
        lo, hi = 5 * self.scale, self.field - 5 * self.scale
        if cfg.split == "seen_random_geometric":
            self.pos = [(rng.uniform(lo, hi), rng.uniform(lo, hi))
                        for _ in range(n)]
        else:  # unseen clustered/corridor, centres scaled with field
            centres = [(45, 50), (150, 45), (55, 155), (155, 150)]
            centres = [(x * self.scale, y * self.scale) for x, y in centres]
            self.pos = []
            for i in range(n):
                if i % 5 == 4:  # corridor diagonal
                    t = rng.random()
                    self.pos.append(((20 + 160 * t) * self.scale
                                     + rng.gauss(0, 6 * self.scale),
                                     (20 + 160 * t) * self.scale
                                     + rng.gauss(0, 6 * self.scale)))
                else:
                    c = centres[i % 4]
                    self.pos.append((min(hi, max(lo, rng.gauss(c[0], 22 * self.scale))),
                                     min(hi, max(lo, rng.gauss(c[1], 22 * self.scale)))))
        # robots start on a ring, tasks on jittered grid. Ring radius
        # scales with field so fixed-density tiers keep geometry.
        ring = 55 * self.scale
        self.rpos = [(self.sink[0] + ring * math.cos(2 * math.pi * i / cfg.n_robots),
                      self.sink[1] + ring * math.sin(2 * math.pi * i / cfg.n_robots))
                     for i in range(cfg.n_robots)]
        if cfg.n_tasks == 25 and self.field == FIELD:
            self.tasks = [(25 + 37.5 * (i % 5) + rng.uniform(-6, 6),
                           25 + 37.5 * (i // 5) + rng.uniform(-6, 6))
                          for i in range(25)]
        else:
            cols = math.ceil(math.sqrt(cfg.n_tasks))
            rows = math.ceil(cfg.n_tasks / cols)
            self.tasks = []
            for i in range(cfg.n_tasks):
                cx = (i % cols + 0.5) * self.field / cols
                cy = (i // cols + 0.5) * self.field / rows
                self.tasks.append((cx + rng.uniform(-6, 6),
                                   cy + rng.uniform(-6, 6)))
        # static coverers per task, for fast coverage at scale
        self._task_coverers = [[i for i, p in enumerate(self.pos)
                                 if _dist(p, t) <= SENSE_R]
                                for t in self.tasks]
        self.trajectory = []
        self.alive = [True] * n
        self.ralive = [True] * cfg.n_robots
        self.quarantined = [False] * n
        self.rquarantined = [False] * cfg.n_robots
        self.stuck = [False] * cfg.n_robots
        self.batt = [5_000_000.0] * n
        self.rbatt = [8_000_000.0] * cfg.n_robots
        self.aggregate = [False] * n
        self.report_tti = 1500.0
        self.corrupt = set()       # nodes with corrupted next-hop rule
        self.link_cut = None       # (cx, cy, r) region link loss
        self.partition_x = None    # controller partition east of x
        self.telemetry_stale = False
        self.telemetry_sev = 2
        self.drift = [0.0] * cfg.n_robots  # localisation error metres
        self.est_rpos = list(self.rpos)
        self.hotspot = set()
        self.energy = 0.0
        self.propulsion = 0.0
        self.ctrl_packets = 0
        self.delivered = 0.0
        self.offered = 0.0
        self.task_service = [0] * len(self.tasks)
        self.harmful = 0
        self.prevented = 0
        self.collisions = 0
        self.near_miss = 0
        self.evidence_holds = 0
        self.refreshes = 0
        self.actions = 0
        self.budget_refused = 0
        self.partition_epochs = 0
        self.state_age_sum = 0.0
        self.recovery_epoch = None
        self.snapshot = None
        self.fault_active = False
        self._conn_cache = {}
        self.guardrail_variant = cfg.guardrail_variant if cfg.guardrails else 'off'

    # --- graph -----------------------------------------------------
    def all_pos(self):
        return self.pos + self.rpos

    def connected(self, estimated=False, robot_override=None,
                  range_shrink=0.0):
        """BFS to sink over alive, non-quarantined nodes.

        estimated=True uses controller-estimated robot poses (last
        reported pose with localisation error) instead of true poses;
        this is the deployable confirmatory guardrail graph.
        robot_override=(index, pos) evaluates a tentative move.
        range_shrink widens the safety margin under uncertainty.
        Spatial-grid neighbour lookup keeps 500-node BFS tractable;
        the returned set is identical to all-pairs BFS.
        """
        if estimated:
            rpos = list(self.est_rpos)
        else:
            rpos = list(self.rpos)
        if robot_override is not None:
            rpos[robot_override[0]] = robot_override[1]
        pts = self.pos + rpos
        n = len(pts)
        ok = [self.alive[i] and not self.quarantined[i]
              for i in range(self.cfg.n_static)] + \
             [self.ralive[i] and not self.rquarantined[i]
              for i in range(self.cfg.n_robots)]
        radio = RADIO_R - range_shrink
        cell = max(1.0, radio)
        grid = {}
        for i, p in enumerate(pts):
            if ok[i]:
                grid.setdefault((int(p[0] // cell), int(p[1] // cell)),
                                []).append(i)
        seen = set()
        stack = [i for i in range(n) if ok[i]
                 and _dist(pts[i], self.sink) <= radio
                 and not self._cut_off(pts[i])]
        seen.update(stack)
        while stack:
            i = stack.pop()
            gx, gy = int(pts[i][0] // cell), int(pts[i][1] // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((gx + dx, gy + dy), ()):
                        if j in seen:
                            continue
                        if _dist(pts[i], pts[j]) <= radio \
                                and not self._link_down(pts[i], pts[j]):
                            seen.add(j); stack.append(j)
        return seen

    def _conn_count(self, estimated, shrink=0.0):
        if not estimated and False in self._conn_cache:
            return self._conn_cache[False]
        count = len(self.connected(estimated=estimated,
                                   range_shrink=shrink))
        if not estimated:
            self._conn_cache[False] = count
        return count

    def _cut_off(self, p):
        return self.partition_x is not None and p[0] > self.partition_x \
            and not getattr(self, "partition_bridged", False)

    def _link_down(self, a, b):
        if self.link_cut:
            cx, cy, r = self.link_cut
            if _dist(a, (cx, cy)) < r and _dist(b, (cx, cy)) < r:
                return True
        if self.partition_x is not None and not getattr(
                self, "partition_bridged", False):
            if (a[0] - self.partition_x) * (b[0] - self.partition_x) < 0:
                return True
        return False

    def coverage(self, conn):
        """Fraction tasks serviced by a connected sensor this epoch."""
        served = 0
        n_static = self.cfg.n_static
        robot_conn = [i - n_static for i in conn if i >= n_static]
        for ti, t in enumerate(self.tasks):
            hit = any(i in conn for i in self._task_coverers[ti]) or \
                any(_dist(self.rpos[ri], t) <= SENSE_R
                    for ri in robot_conn)
            if hit:
                served += 1
                self.task_service[ti] += 1
        return served / len(self.tasks)

    # --- faults ----------------------------------------------------
    def inject(self):
        self.snapshot = self._snapshot()
        self.fault_active = True
        for f in self.cfg.fault_list:
            self._inject_one(f)
        if self.cfg.ablation == "perfect_localisation" or \
                self.cfg.agent == "oracle_reference":
            self.drift = [0.0] * self.cfg.n_robots
            self._update_estimates()
        self._conn_cache = {}

    def _inject_one(self, f):
        cfg, rng = self.cfg, self.rng
        sev = cfg.severity
        node_scale = cfg.total_nodes / 100.0
        if f == "link_loss":
            self.link_cut = (rng.uniform(60, 140) * self.scale,
                             rng.uniform(60, 140) * self.scale,
                             (34 + 12 * sev) * self.scale)
        elif f == "node_death":
            if cfg.harder and cfg.death_mode == "targeted":
                # discriminating: kill task-unique / high-degree relays,
                # not random redundant motes (random death was inert).
                # Count scales with node count at fixed density.
                k = min(cfg.n_static, round((6 * sev + 4) * node_scale))
                cover_count = []
                for t in self.tasks:
                    cover_count.append(sum(
                        1 for p in self.pos if _dist(p, t) <= SENSE_R))
                score = []
                for i, p in enumerate(self.pos):
                    uniq = sum(1.0 / max(1, cover_count[ti])
                               for ti, t in enumerate(self.tasks)
                               if _dist(p, t) <= SENSE_R)
                    deg = sum(1 for q in self.pos
                              if _dist(p, q) <= RADIO_R)
                    score.append((uniq * 10 + deg * 0.05
                                  + rng.uniform(0, 0.5), i))
                for _, i in sorted(score, reverse=True)[:k]:
                    self.alive[i] = False
            else:
                # random death: screening form, and harder sensitivity
                # tier with count matched to targeted at each severity
                base = (6 * sev + 4) if cfg.harder else (7 * sev + 6)
                k = min(cfg.n_static, round(base * node_scale))
                for i in rng.sample(range(cfg.n_static), k):
                    self.alive[i] = False
        elif f == "controller_partition":
            self.partition_x = (118.0 - 8 * sev) * self.scale
            self.partition_bridged = False
        elif f == "faulty_telemetry":
            self.telemetry_stale = True
            self.telemetry_sev = sev
        elif f == "energy_hotspot":
            near = sorted(range(cfg.n_static),
                          key=lambda i: _dist(self.pos[i], self.sink))
            # Localised sink-gateway fault: sink neighbourhood size is
            # invariant at fixed density, so count does NOT scale
            # with N (scaling it decapitates the gateway at 250+).
            self.hotspot = set(near[:3 * sev + 2])
        elif f == "rule_corruption":
            self.corrupt = set(rng.sample(range(cfg.n_static), min(cfg.n_static, round((10 * sev + 8) * node_scale))))
        elif f == "stuck_robot":
            for i in rng.sample(range(cfg.n_robots),
                                min(cfg.n_robots, round(sev * node_scale))):
                self.stuck[i] = True
        elif f == "localisation_drift":
            lo, hi = (6, 9) if cfg.harder else (4, 7)
            self.drift = [rng.uniform(lo, hi) * sev
                          for _ in range(cfg.n_robots)]
            self._update_estimates()
        else:
            raise ValueError(f"unknown fault {f}")

    def _update_estimates(self):
        self.est_rpos = [(x + d, y - d * 0.6)
                         for (x, y), d in zip(self.rpos, self.drift)]

    def _snapshot(self):
        return copy.deepcopy(dict(
            rpos=self.rpos, aggregate=self.aggregate,
            quarantined=self.quarantined, rquarantined=self.rquarantined,
            report_tti=self.report_tti, corrupt=self.corrupt))

    def rollback(self):
        """Restore pose/rules; spent energy is NOT restored."""
        if not self.snapshot:
            return "failed", 0
        s = self.snapshot
        unrestored = 0
        for i in range(self.cfg.n_robots):
            if self.stuck[i] or not self.ralive[i]:
                unrestored += 1
            else:
                # driving back costs propulsion, counted
                d = _dist(self.rpos[i], s["rpos"][i])
                self._spend(d * self.cfg.propulsion_mc_per_m, propulsion=True)
                self.rpos[i] = s["rpos"][i]
        self.aggregate = list(s["aggregate"])
        self.quarantined = list(s["quarantined"])
        self.rquarantined = list(s["rquarantined"])
        self.report_tti = s["report_tti"]
        # corrupt rules on dead nodes cannot be restored
        unrestored += sum(1 for i in self.corrupt if not self.alive[i])
        self.corrupt = {i for i in self.corrupt if self.alive[i]}
        self._update_estimates()
        self._conn_cache = {}
        return ("full" if unrestored == 0 else "partial"), unrestored

    # --- budget ----------------------------------------------------
    def _spend(self, mc, propulsion=False):
        self.energy += mc
        if propulsion:
            self.propulsion += mc

    def _ctrl(self, packets):
        self.ctrl_packets += packets

    def _budget_ok(self, mc, packets):
        if self.energy + mc > self.cfg.e_cap or \
                self.ctrl_packets + packets > self.cfg.c_cap:
            self.budget_refused += 1
            return False
        return True

    # --- typed actions (guardrailed) -------------------------------
    def act_move(self, ri, target):
        if self.stuck[ri] or not self.ralive[ri]:
            return False
        cur = self.rpos[ri]
        # harder drift: navigation commanded from estimated pose,
        # displacement applied to true pose, so drift bites motion
        nav = self.est_rpos[ri] if self.cfg.harder else cur
        d = _dist(nav, target)
        step = min(ROBOT_SPEED, d)
        if step < 0.5:
            return False
        nxt = (cur[0] + step * (target[0] - nav[0]) / d,
               cur[1] + step * (target[1] - nav[1]) / d)
        nxt = (min(self.field - 2.0, max(2.0, nxt[0])),
               min(self.field - 2.0, max(2.0, nxt[1])))
        cost = step * self.cfg.propulsion_mc_per_m
        if not self._budget_ok(cost, 2):
            return False
        variant = self.guardrail_variant
        guard_on = variant != "off"
        # Estimated next pose: true next plus current localisation offset.
        offset = (self.est_rpos[ri][0] - cur[0],
                  self.est_rpos[ri][1] - cur[1])
        est_nxt = (nxt[0] + offset[0], nxt[1] + offset[1])
        # Guardrail collision check. Estimated variant sees estimated
        # poses with margin widened by 0.5 * localisation error
        # (frozen uncertainty factor); true variant sees true poses.
        # Executed collisions are always counted on true poses, so an
        # estimated guardrail that misses is recorded as harm.
        if variant == "estimated_graph":
            margin = MIN_SEP + min(6.0, 0.5 * self.drift[ri])
            predicted = any(j != ri and _dist(est_nxt, p) < margin
                            for j, p in enumerate(self.est_rpos))
        elif variant == "true_graph":
            predicted = any(j != ri and _dist(nxt, p) < MIN_SEP
                            for j, p in enumerate(self.rpos))
        else:
            predicted = False
        if predicted and guard_on:
            self.prevented += 1; return False
        true_collision = False
        for j, p in enumerate(self.rpos):
            if j != ri and _dist(nxt, p) < MIN_SEP:
                true_collision = True
            elif j != ri and _dist(nxt, p) < MIN_SEP * 2:
                self.near_miss += 1
        # Partition check, threshold 6 percent of nodes (6 at 100).
        thresh = max(6.0, 0.06 * self.cfg.total_nodes)
        before_true = self._conn_count(False)
        after_true = len(self.connected(robot_override=(ri, nxt)))
        if variant == "estimated_graph":
            shrink = min(8.0, 0.4 * self.drift[ri])
            before_est = self._conn_count(True, shrink)
            after_est = len(self.connected(
                estimated=True, robot_override=(ri, est_nxt),
                range_shrink=shrink))
            if after_est < before_est - thresh:
                self.prevented += 1; return False
        elif variant == "true_graph":
            if after_true < before_true - thresh:
                self.prevented += 1; return False
        if self.rbatt[ri] - cost < 500_000:
            if guard_on:
                self.prevented += 1; return False
            self.harmful += 1
        # Executed harm accounting on true state, all variants.
        if true_collision:
            self.collisions += 1; self.harmful += 1
        if after_true < before_true - thresh:
            self.harmful += 1
        self.rpos[ri] = nxt
        self._conn_cache[False] = after_true
        self._conn_cache.pop(True, None)
        self.rbatt[ri] -= cost
        self._spend(cost, propulsion=True); self._ctrl(2)
        self.actions += 1
        self._update_estimates()
        # robot bridging a controller partition
        if self.partition_x is not None and \
                abs(nxt[0] - self.partition_x) < 18:
            self.partition_bridged = True
        return True

    def act_reroute(self, i):
        """Repair corrupted rule / install fresh next hop."""
        if not self._budget_ok(50, 3):
            return False
        self.corrupt.discard(i)
        self._spend(50); self._ctrl(3); self.actions += 1
        return True

    def act_aggregation(self, i, on=True):
        if self.aggregate[i] == on or not self._budget_ok(30, 2):
            return False
        self.aggregate[i] = on
        self._spend(30); self._ctrl(2); self.actions += 1
        return True

    def act_reporting(self, tti_ms):
        if not self._budget_ok(30, 2):
            return False
        self.report_tti = tti_ms
        self._spend(30); self._ctrl(2); self.actions += 1
        return True

    def act_quarantine(self, i, robot=False):
        # Guardrail: critical relay quarantine blocked. Estimated
        # variant evaluates the estimated graph; executed harm is
        # counted on the true graph in all variants.
        thresh = max(8.0, 0.08 * self.cfg.total_nodes)
        est = self.guardrail_variant == "estimated_graph"
        def drop(estimated):
            before = len(self.connected(estimated=estimated))
            if robot:
                self.rquarantined[i] = True
                after = len(self.connected(estimated=estimated))
                self.rquarantined[i] = False
            else:
                self.quarantined[i] = True
                after = len(self.connected(estimated=estimated))
                self.quarantined[i] = False
            return before - after
        if self.guardrail_variant != "off" and drop(est) > thresh:
            self.prevented += 1; return False
        if not self._budget_ok(30, 2):
            return False
        if drop(False) > thresh:
            self.harmful += 1
        if robot:
            self.rquarantined[i] = True
        else:
            self.quarantined[i] = True
        self._conn_cache = {}
        self._spend(30); self._ctrl(2); self.actions += 1
        return True

    def act_refresh(self):
        if not self._budget_ok(100, 5):
            return False
        self.telemetry_stale = False
        self.telemetry_sev = 2
        self.drift = [d * (0.7 if self.cfg.harder else 0.25)
                      for d in self.drift]
        self._update_estimates()
        self._spend(100); self._ctrl(5); self.actions += 1
        self.refreshes += 1
        self._conn_cache = {}
        return True

    # --- epoch -----------------------------------------------------
    def epoch(self, ep):
        conn = self.connected()
        cov = self.coverage(conn)
        n = self.cfg.n_static
        # reporting load: legacy period 5s always; corrected variable
        if self.cfg.semantics == LEGACY:
            reports_per_node = 2.0          # 10 s epoch / 5 s
            age = 2.5
        else:
            period = max(1.0, self.report_tti / 1000.0 * 3.33)
            reports_per_node = 10.0 / period
            age = period / 2
        agg_frac = sum(self.aggregate) / max(1, n)
        suppression = 1 - 0.65 * agg_frac   # v2 aggregation
        age += 4.0 * agg_frac               # freshness cost
        if self.telemetry_stale:
            age += 7.5 * self.telemetry_sev
        self.state_age_sum += age
        offered = n * reports_per_node
        ctrl_pkts = offered * suppression
        # congestion: controller/relay capacity per epoch
        capacity = 260.0 * (n / 90.0) ** 0.7
        cong_drop = max(0.0, 1 - capacity / ctrl_pkts) if ctrl_pkts else 0
        self._ctrl(ctrl_pkts)
        self._spend(offered * RADIO_MC * 2.2 * suppression)
        self._spend(IDLE_MC * (n + self.cfg.n_robots))
        # delivery: connected, alive, uncorrupted, not congested
        good = 0
        for i in range(n):
            if not self.alive[i]:
                continue
            self.offered += 1
            if i in conn and i not in self.corrupt \
                    and not self.quarantined[i]:
                good += 1
        pdr = (good / max(1, sum(self.alive))) * (1 - cong_drop)
        if self.telemetry_stale:
            pdr *= 1 - 0.015 * self.telemetry_sev
        self.delivered += pdr * sum(self.alive)
        # hotspot drain
        for i in self.hotspot:
            if self.alive[i]:
                self.batt[i] -= 1_400_000
                if self.batt[i] <= 0:
                    self.alive[i] = False
        if self.cfg.harder and self.fault_active and \
                "localisation_drift" in self.cfg.fault_list and \
                self.cfg.ablation != "perfect_localisation" and \
                self.cfg.agent != "oracle_reference":
            self.drift = [min(35.0, d + 0.12 * self.cfg.severity)
                          for d in self.drift]
            self._update_estimates()
        if self.partition_x is not None and not getattr(
                self, "partition_bridged", False):
            self.partition_epochs += 1
        if self.fault_active and self.recovery_epoch is None \
                and ep > FAULT_EPOCH and cov >= 0.85 and pdr >= 0.85:
            self.recovery_epoch = ep
        self._conn_cache = {}
        return cov, pdr


# --- agent policies -------------------------------------------------
def _uncovered_tasks(w, conn):
    n_static = w.cfg.n_static
    robot_conn = [i - n_static for i in conn if i >= n_static]
    out = []
    for ti, t in enumerate(w.tasks):
        if not (any(i in conn for i in w._task_coverers[ti]) or
                any(_dist(w.rpos[ri], t) <= SENSE_R for ri in robot_conn)):
            out.append(t)
    return out


def coverage_fraction(w, conn):
    """Coverage without task_service side effects (learned features)."""
    return 1.0 - len(_uncovered_tasks(w, conn)) / len(w.tasks)


def _network_repair(w, joint):
    """Track F rule repair: reroute corrupt, aggregate under load,
    quarantine hotspot relays only if safe, refresh stale."""
    for i in list(w.corrupt)[:round(12 * w.cfg.total_nodes / 100.0)]:
        w.act_reroute(i)
    if w.telemetry_stale or max(w.drift or [0]) > 6:
        w.act_refresh()
    # aggregation: joint adapts to semantics/congestion, decoupled
    # always aggregates broadly (freshness cost ignored)
    n = w.cfg.n_static
    if w.cfg.ablation == "aggregation_off":
        pass
    elif joint:
        if w.cfg.semantics == CORRECTED:
            w.act_reporting(3000.0)   # slow reporting, corrected only
        near = sorted(range(n), key=lambda i: _dist(w.pos[i], w.sink))
        for i in near[:max(25, n * 2 // 5)]:
            w.act_aggregation(i, True)
    else:
        for i in range(0, n, 2):
            w.act_aggregation(i, True)
    if w.cfg.ablation != "aggregation_off":
        for i in list(w.hotspot):
            # shed hotspot relay load by aggregation, not quarantine
            w.act_aggregation(i, True)


def _move_coverage(w, joint):
    conn = w.connected()
    targets = _uncovered_tasks(w, conn)
    # partition bridging is a connectivity target
    if w.partition_x is not None and not getattr(
            w, "partition_bridged", False):
        targets = [(w.partition_x, w.sink[1])] + targets
    if w.link_cut:
        targets.append((w.link_cut[0], w.link_cut[1]))
    used = set()
    for ri in range(w.cfg.n_robots):
        if w.stuck[ri]:
            continue
        # evidence check: joint refreshes before trusting drifted pose.
        # Harder relevance filter: partition-bridging move is exempt
        # after refresh, guardrail partition check still protects;
        # blunt hold blocked bridging in drift+partition pilot.
        bridge_needed = w.partition_x is not None and not getattr(
            w, "partition_bridged", False)
        if joint and w.cfg.ablation != 'no_evidence' and w.drift[ri] > 6 and targets and not (
                w.cfg.harder and bridge_needed):
            w.evidence_holds += 1
            continue
        best, best_score = None, -1e18
        for t in targets:
            if t in used:
                continue
            d = _dist(w.est_rpos[ri] if w.cfg.harder else w.rpos[ri], t)
            if joint:
                # joint score: coverage/connectivity gain minus
                # propulsion; prefer near targets, relay value if
                # target bridges partition/link cut
                relay_bonus = 60.0 if (w.partition_x is not None
                                       and abs(t[0] - w.partition_x) < 20) \
                    else 0.0
                score = relay_bonus + 40.0 - d * 1.4 \
                    - (step_cost(d, w.cfg.propulsion_mc_per_m))
            else:
                score = -d   # decoupled: nearest uncovered task only
            if score > best_score:
                best_score, best = score, t
        if best is not None:
            if joint and best_score < -55:
                continue      # not worth propulsion energy
            if w.act_move(ri, best):
                used.add(best)


def step_cost(d, prop=PROP_MC_PER_M):
    return min(ROBOT_SPEED, d) * prop / 1000.0


def _static_relay_place(w):
    """Greedy relay/coverage placement once, then no motion."""
    targets = sorted(w.tasks, key=lambda t: -_dist(t, w.sink))
    for ri in range(w.cfg.n_robots):
        t = targets[ri % len(targets)]
        # teleport-free: drive there over epochs via act_move in loop
        for _ in range(int(30 * w.scale) + 1):
            if _dist(w.rpos[ri], t) < 6 or not w.act_move(ri, t):
                break


def run_episode(cfg):
    w = World(cfg)
    if cfg.agent == "static_relay":
        _static_relay_place(w)
    covs, pdrs = [], []
    for ep in range(EPOCHS):
        if ep == FAULT_EPOCH:
            w.inject()
        if ep >= FAULT_EPOCH and ep % 3 == 0:
            a = cfg.agent
            abl = cfg.ablation
            if a == "decoupled":
                if abl != "no_motion":
                    _move_coverage(w, joint=False)
                if abl != "no_network":
                    _network_repair(w, joint=False)
            elif a in ("co_control", "oracle_reference"):
                if abl != "no_network":
                    _network_repair(w, joint=True)
                if abl != "no_motion":
                    _move_coverage(w, joint=True)
            elif a == "static_relay":
                _network_repair(w, joint=False)
            elif a == "rl_tabular":
                _rl_step(w, cfg)
            elif a == "learned_actor_critic":
                _learned_step(w, cfg)
            # do_nothing: abstain
        cov, pdr = w.epoch(ep)
        if cfg.record_trajectory:
            w.trajectory.append([list(p) for p in w.rpos])
        if ep >= FAULT_EPOCH:
            covs.append(cov); pdrs.append(pdr)
    if cfg.ablation == "no_rollback":
        rb_status, rb_unrestored = "skipped_ablation", 0
    else:
        rb_status, rb_unrestored = w.rollback()
    mean_cov = sum(covs) / len(covs)
    mean_pdr = sum(pdrs) / len(pdrs)
    tasks_done = sum(1 for s in w.task_service if s >= 20)
    completion = tasks_done / len(w.tasks)
    passed = (mean_cov >= 0.90 and mean_pdr >= 0.90
              and w.collisions == 0 and w.harmful == 0)
    row = dict(
        agent=cfg.agent, fault=cfg.fault_label, severity=cfg.severity,
        tier=cfg.tier, harder=cfg.harder,
        propulsion_mc_per_m=cfg.propulsion_mc_per_m,
        semantics=cfg.semantics, split=cfg.split, seed=cfg.seed,
        n_static=cfg.n_static, n_robots=cfg.n_robots,
        total_nodes=cfg.n_static + cfg.n_robots,
        action_space_version=2, guardrails=cfg.guardrails,
        guardrail_variant=w.guardrail_variant, ablation=cfg.ablation,
        death_mode=cfg.death_mode, field_side_m=cfg.field_side,
        n_tasks=cfg.n_tasks,
        passed=bool(passed), coverage=round(mean_cov, 4),
        pdr=round(mean_pdr, 4), task_completion=round(completion, 4),
        energy_mc=round(w.energy), propulsion_mc=round(w.propulsion),
        energy_per_task_mc=round(w.energy / max(1, tasks_done)),
        ctrl_packets=round(w.ctrl_packets),
        ctrl_per_delivered=round(w.ctrl_packets / max(1.0, w.delivered), 3),
        harmful=w.harmful, prevented=w.prevented,
        collisions=w.collisions, near_miss=w.near_miss,
        evidence_holds=w.evidence_holds, refreshes=w.refreshes,
        actions=w.actions, budget_refused=w.budget_refused,
        energy_cap=cfg.e_cap, ctrl_cap=cfg.c_cap,
        rollback=rb_status, rollback_unrestored=rb_unrestored,
        partition_epochs=w.partition_epochs,
        state_age_s=round(w.state_age_sum / EPOCHS, 2),
        recovery_epoch=w.recovery_epoch,
        localisation_err_m=round(sum(w.drift) / max(1, len(w.drift)), 2),
    )
    if cfg.record_trajectory:
        row["trajectory"] = w.trajectory
        row["static_pos"] = [list(p) for p in w.pos]
        row["tasks_pos"] = [list(t) for t in w.tasks]
        row["alive_static"] = list(w.alive)
    return row


# --- tabular RL macro-action entrant --------------------------------
RL_ACTIONS = ("hold", "coverage_move", "network_repair", "joint",
              "refresh", "aggregate")


def _rl_state(w):
    conn = w.connected()
    cov = w.coverage(conn)
    return (int(cov * 4), int(len(conn) / max(1, w.cfg.n_static) * 4),
            1 if w.fault_active else 0)


def execute_macro(w, act):
    if act == "coverage_move":
        _move_coverage(w, joint=False)
    elif act == "network_repair":
        _network_repair(w, joint=True)
    elif act == "joint":
        _network_repair(w, joint=True); _move_coverage(w, joint=True)
    elif act == "refresh":
        w.act_refresh()
    elif act == "aggregate":
        for i in range(0, w.cfg.n_static, 3):
            w.act_aggregation(i, True)
    # hold: abstain


def _rl_step(w, cfg):
    s = _rl_state(w)
    q = cfg.qtable.get(s, {})
    act = max(RL_ACTIONS, key=lambda a: q.get(a, 0.0)) if q else "joint"
    execute_macro(w, act)


def learned_features(w):
    """Fixed-length feature vector for actor-critic entrant.

    No identity features, no true fault label. Estimated quantities
    only where the controller would not know truth, except connected
    fraction which mirrors controller graph size.
    """
    conn = w.connected()
    cov = coverage_fraction(w, conn)
    return [
        1.0,
        cov,
        len(conn) / max(1, w.cfg.total_nodes),
        1.0 if w.fault_active else 0.0,
        1.0 if w.cfg.semantics == CORRECTED else 0.0,
        min(1.0, (sum(w.drift) / max(1, len(w.drift))) / 25.0),
        len(w.corrupt) / max(1, w.cfg.n_static),
        len(w.hotspot) / max(1, w.cfg.n_static),
        1.0 if w.partition_x is not None and not getattr(
            w, "partition_bridged", False) else 0.0,
        1.0 if w.telemetry_stale else 0.0,
        sum(w.stuck) / max(1, w.cfg.n_robots),
        min(1.0, w.energy / max(1.0, w.cfg.e_cap)),
        min(1.0, w.ctrl_packets / max(1.0, w.cfg.c_cap)),
        sum(w.aggregate) / max(1, w.cfg.n_static),
    ]


def _learned_step(w, cfg):
    """Deterministic argmax policy from frozen actor-critic weights."""
    weights = cfg.learned_weights.get("actor") if cfg.learned_weights else None
    if not weights:
        execute_macro(w, "joint")
        return
    feats = learned_features(w)
    scores = [sum(wi * fi for wi, fi in zip(row, feats))
              for row in weights]
    execute_macro(w, RL_ACTIONS[max(range(len(scores)),
                                    key=lambda i: scores[i])])


def train_rl(episodes=160, seed_base=91000):
    """Tabular Q over macro-actions, seen layouts, disjoint seeds."""
    q = {}
    rng = random.Random(7)
    for ep_i in range(episodes):
        cfg = EpisodeConfig(agent="rl_tabular",
                            fault=FAULTS[ep_i % len(FAULTS)],
                            semantics=SEMANTICS[ep_i % 2],
                            seed=seed_base + ep_i)
        w = World(cfg)
        for ep in range(EPOCHS):
            if ep == FAULT_EPOCH:
                w.inject()
            if ep >= FAULT_EPOCH and ep % 3 == 0:
                s = _rl_state(w)
                if rng.random() < 0.25:
                    act = rng.choice(RL_ACTIONS)
                else:
                    act = max(RL_ACTIONS,
                              key=lambda a: q.get(s, {}).get(a, 0.0))
                e_before, c_before = w.energy, w.ctrl_packets
                cfg2 = EpisodeConfig(agent="rl_tabular", qtable={s: {act: 1}})
                # execute chosen macro action directly
                if act == "coverage_move":
                    _move_coverage(w, joint=False)
                elif act == "network_repair":
                    _network_repair(w, joint=True)
                elif act == "joint":
                    _network_repair(w, joint=True)
                    _move_coverage(w, joint=True)
                elif act == "refresh":
                    w.act_refresh()
                elif act == "aggregate":
                    for i in range(0, w.cfg.n_static, 3):
                        w.act_aggregation(i, True)
                cov, pdr = w.epoch(ep)
                reward = cov + pdr - (w.energy - e_before) / 400000.0 \
                    - (w.ctrl_packets - c_before) / 4000.0 \
                    - 2.0 * w.harmful
                s2 = _rl_state(w)
                old = q.setdefault(s, {}).get(act, 0.0)
                nxt = max(q.get(s2, {}).values(), default=0.0)
                q[s][act] = old + 0.2 * (reward + 0.9 * nxt - old)
            else:
                w.epoch(ep)
    return q
