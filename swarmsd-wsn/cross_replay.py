"""Cross-simulator sanity attempt, downgraded per protocol Section 10.

ARGoS/Webots are not installed and no apt package is available on
this VM (checked: which argos3/webots/gazebo empty, apt-cache search
empty; /opt/hatch/bin/argos is an unrelated connector CLI). Installing
either from source/binary into the workspace was not feasible within
this run without spend, so this is an independent kinematic replay
code cross-check, NOT cross-simulator validation.

Thirty scenarios, 10 per scale (100/250/500), decoupled vs co-control
paired, trajectories recorded from the epoch simulator and replayed
here with separate collision/coverage code: linear interpolation at
1 s substeps, collision if robot separation < 4 m, coverage if a task
is within 26 m of an alive static mote or a robot at epoch positions.
Connectivity, network metrics, energy and controller overhead are not
replayed or validated.
"""
import json, math, os, statistics
from concurrent.futures import ProcessPoolExecutor
from swarm import EpisodeConfig, run_episode

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = [(("node_death",), 3), (("link_loss", "node_death"), 2),
         (("node_death", "energy_hotspot"), 3),
         (("localisation_drift", "node_death"), 3),
         (("controller_partition", "stuck_robot"), 3),
         (("faulty_telemetry", "rule_corruption"), 3)]
SCALES = [(100, 90, 10, 200.0, 25), (250, 225, 25, 316.2, 63),
          (500, 450, 50, 447.2, 125)]


def replay(row):
    """Independent collision/coverage replay from trajectory."""
    traj = row["trajectory"]
    collisions = 0
    min_sep = float("inf")
    # 1 s interpolation between 10 s epoch positions
    for a, b in zip(traj, traj[1:]):
        for step in range(10):
            frac = step / 10.0
            pts = [(pa[0] + frac * (pb[0] - pa[0]),
                    pa[1] + frac * (pb[1] - pa[1]))
                   for pa, pb in zip(a, b)]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d = math.hypot(pts[i][0] - pts[j][0],
                                   pts[i][1] - pts[j][1])
                    min_sep = min(min_sep, d)
                    if d < 4.0:
                        collisions += 1
    # coverage at epoch positions, alive statics plus robots
    statics = [p for p, alive in zip(row["static_pos"],
                                     row["alive_static"]) if alive]
    covs = []
    for pts in traj[15:]:  # post-fault epochs
        served = 0
        for t in row["tasks_pos"]:
            if any(math.hypot(p[0] - t[0], p[1] - t[1]) <= 26.0
                   for p in statics) or \
               any(math.hypot(p[0] - t[0], p[1] - t[1]) <= 26.0
                   for p in pts):
                served += 1
        covs.append(served / len(row["tasks_pos"]))
    return dict(replay_collision_substeps=collisions,
                replay_min_sep_m=round(min_sep, 2),
                replay_coverage=round(statistics.mean(covs), 4))


def _job(args):
    scale, ci, rep, agent = args
    total, ns, nr, field, tasks = scale
    faults, sev = CONDS[ci % len(CONDS)]
    cfg = EpisodeConfig(
        agent=agent, faults=faults, severity=sev, harder=True,
        semantics="corrected_variable_period" if rep % 2 else
        "legacy_fixed_5s_phase_shift",
        split="seen_random_geometric" if rep % 2 == 0 else
        "unseen_clustered",
        seed=250000 + ci * 1009 + rep * 101,
        n_static=ns, n_robots=nr, field_side=field, n_tasks=tasks,
        guardrail_variant="estimated_graph", tier="cross_replay",
        record_trajectory=True)
    row = run_episode(cfg)
    out = {k: row[k] for k in ("agent", "fault", "severity",
                               "semantics", "split", "seed",
                               "total_nodes", "passed", "coverage",
                               "collisions", "harmful")}
    out.update(replay(row))
    return out


def main():
    jobs = []
    for scale in SCALES:
        for rep in range(10):
            for agent in ("decoupled", "co_control"):
                jobs.append((scale, rep, rep, agent))
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(_job, jobs))
    pairs = []
    for scale in SCALES:
        for rep in range(10):
            seed = 250000 + rep * 1009 + rep * 101
            dec = [r for r in rows if r["agent"] == "decoupled"
                   and r["total_nodes"] == scale[0]
                   and r["seed"] == seed][0]
            co = [r for r in rows if r["agent"] == "co_control"
                  and r["total_nodes"] == scale[0]
                  and r["seed"] == seed][0]
            pairs.append(dict(
                total_nodes=scale[0], seed=seed, fault=dec["fault"],
                sim_coverage_diff=round(co["coverage"]
                                        - dec["coverage"], 4),
                replay_coverage_diff=round(
                    co["replay_coverage"] - dec["replay_coverage"], 4),
                sim_collisions_dec=dec["collisions"],
                sim_collisions_co=co["collisions"],
                replay_collision_substeps_dec=dec[
                    "replay_collision_substeps"],
                replay_collision_substeps_co=co[
                    "replay_collision_substeps"]))
    def sign(x):
        return (x > 0) - (x < 0)
    agree = sum(1 for p in pairs
                if sign(p["sim_coverage_diff"])
                == sign(p["replay_coverage_diff"]))
    result = dict(
        label="independent_kinematic_replay_code_cross_check_not_"
              "cross_simulator_validation",
        blocker="ARGoS/Webots not installed, no apt package available; "
                "/opt/hatch/bin/argos is unrelated connector CLI",
        scenarios=len(pairs), rows=len(rows),
        coverage_sign_agreement=f"{agree}/{len(pairs)}",
        sim_collisions_total=sum(r["collisions"] for r in rows),
        replay_collision_substeps_total=sum(
            r["replay_collision_substeps"] for r in rows),
        pairs=pairs, rows_detail=rows)
    path = os.path.join(HERE, "results", "confirmatory_cross_replay.json")
    json.dump(result, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("pairs", "rows_detail")}, indent=1))


if __name__ == "__main__":
    main()
