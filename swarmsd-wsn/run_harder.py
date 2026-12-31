"""Track I harder-tier gate.

Fresh seeds (base 120000, disjoint from screening 42000 and pilots
98000/99000), paired across agents/semantics/ablations. Both
semantics, seen/unseen, 10 repeats per condition. Equal energy and
controller caps per condition for every agent (26000 mC/node,
90 packets/node, scaled at 250 nodes).

Tiers:
  core        90+10, single severity-3 (8) + compound (6), 5 agents
  guardoff    core conditions, decoupled/co-control, guardrails off
  propulsion  225..3600 mC/m sweep, 4 discriminating conditions,
              decoupled/co-control/static-relay
  scale250    225+25, core conditions, do-nothing/decoupled/co

Compound severity 3 except link_loss+node_death severity 2
(pilot-calibrated to avoid floor). Harder mode: targeted node
death, drift execution error, relevance-filtered evidence hold.
Usage: python3 run_harder.py [tier ...]  (default all, checkpointed
per tier in results/harder_<tier>.json)
"""
import csv, json, math, os, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor
from swarm import SEMANTICS, AGENTS, EpisodeConfig, run_episode, train_rl
from swarm.sim import FAULTS

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = ("seen_random_geometric", "unseen_clustered")
CONDITIONS = [((f,), 3) for f in FAULTS] + [
    (("controller_partition", "stuck_robot"), 3),
    (("localisation_drift", "link_loss"), 3),
    (("localisation_drift", "node_death"), 3),
    (("node_death", "energy_hotspot"), 3),
    (("faulty_telemetry", "rule_corruption"), 3),
    (("link_loss", "node_death"), 2),
]
PROP_CONDITIONS = [(("link_loss",), 3), (("node_death",), 3),
                   (("controller_partition", "stuck_robot"), 3),
                   (("localisation_drift", "node_death"), 3)]
PROP_VALUES = (225.0, 450.0, 900.0, 1800.0, 3600.0)


def seed_for(cond_idx, rep, split):
    return 120000 + cond_idx * 1009 + rep * 101 + \
        (0 if split.startswith("seen") else 500)


def jobs_for(tier, q):
    jobs = []
    if tier == "core":
        agents, conds = AGENTS, CONDITIONS
    elif tier == "guardoff":
        agents, conds = ("decoupled", "co_control"), CONDITIONS
    elif tier == "scale250":
        agents = ("do_nothing", "decoupled", "co_control")
        conds = CONDITIONS
    elif tier == "propulsion":
        agents = ("static_relay", "decoupled", "co_control")
        conds = PROP_CONDITIONS
    else:
        raise ValueError(tier)
    for ci, (faults, sev) in enumerate(conds):
        # propulsion conditions reuse core condition index for seeds
        seed_idx = CONDITIONS.index((faults, sev))
        for sem in SEMANTICS:
            for split in SPLITS:
                for rep in range(10):
                    for agent in agents:
                        kw = dict(agent=agent, faults=faults, severity=sev,
                                  semantics=sem, split=split,
                                  seed=seed_for(seed_idx, rep, split),
                                  harder=True, tier=tier,
                                  qtable=q if agent == "rl_tabular" else {})
                        if tier == "guardoff":
                            kw["guardrails"] = False
                        if tier == "scale250":
                            kw.update(n_static=225, n_robots=25)
                        if tier == "propulsion":
                            for prop in PROP_VALUES:
                                jobs.append(dict(
                                    kw, propulsion_mc_per_m=prop))
                        else:
                            jobs.append(kw)
    return jobs


def _run(kw):
    return run_episode(EpisodeConfig(**kw))


def paired(rows, tier):
    """Co-control minus decoupled, paired on condition/sem/split/seed
    (and propulsion where applicable)."""
    def key(r):
        return (r["fault"], r["severity"], r["semantics"], r["split"],
                r["seed"], r["propulsion_mc_per_m"], r["total_nodes"],
                r["guardrails"])
    dec = {key(r): r for r in rows if r["agent"] == "decoupled"}
    pairs = [(dec[key(r)], r) for r in rows
             if r["agent"] == "co_control" and key(r) in dec]
    out = {"tier": tier, "pairs": len(pairs)}
    for metric in ("passed", "coverage", "pdr", "energy_per_task_mc",
                   "ctrl_per_delivered", "harmful", "prevented",
                   "collisions", "evidence_holds"):
        diffs = [float(c[metric]) - float(d[metric]) for d, c in pairs]
        if diffs:
            mean = statistics.mean(diffs)
            se = (statistics.stdev(diffs) / math.sqrt(len(diffs))
                  if len(diffs) > 1 else 0.0)
            out[metric + "_diff"] = round(mean, 4)
            out[metric + "_ci95"] = round(1.96 * se, 4)
    out["pass_wins"] = sum(1 for d, c in pairs if c["passed"] and not d["passed"])
    out["pass_losses"] = sum(1 for d, c in pairs if d["passed"] and not c["passed"])
    out["pass_ties"] = len(pairs) - out["pass_wins"] - out["pass_losses"]
    ratios = [c["energy_per_task_mc"] / d["energy_per_task_mc"]
              for d, c in pairs if d["energy_per_task_mc"]]
    out["energy_ratio_mean"] = round(statistics.mean(ratios), 4)
    out["energy_ratio_median"] = round(statistics.median(ratios), 4)
    out["energy_wins"] = sum(1 for d, c in pairs
                             if c["energy_per_task_mc"] < d["energy_per_task_mc"])
    return out


def summary(rows):
    groups = {}
    for r in rows:
        k = (r["tier"], r["agent"], r["fault"], r["severity"],
             r["propulsion_mc_per_m"], r["guardrails"], r["total_nodes"])
        groups.setdefault(k, []).append(r)
    out = []
    for k, sub in sorted(groups.items()):
        conds = {}
        for r in sub:
            conds.setdefault((r["semantics"], r["split"]), []).append(r)
        passk = sum(1 for v in conds.values()
                    if all(x["passed"] for x in v))
        out.append(dict(
            tier=k[0], agent=k[1], fault=k[2], severity=k[3],
            propulsion_mc_per_m=k[4], guardrails=k[5], total_nodes=k[6],
            n=len(sub),
            pass_rate=round(statistics.mean(r["passed"] for r in sub), 3),
            passk10_conditions=f"{passk}/{len(conds)}",
            coverage=round(statistics.mean(r["coverage"] for r in sub), 3),
            pdr=round(statistics.mean(r["pdr"] for r in sub), 3),
            energy_per_task_mc=round(statistics.mean(
                r["energy_per_task_mc"] for r in sub)),
            ctrl_per_delivered=round(statistics.mean(
                r["ctrl_per_delivered"] for r in sub), 3),
            harmful=sum(r["harmful"] for r in sub),
            prevented=sum(r["prevented"] for r in sub),
            collisions=sum(r["collisions"] for r in sub),
            evidence_holds=sum(r["evidence_holds"] for r in sub),
            budget_refused=sum(r["budget_refused"] for r in sub),
            rollback_full=sum(1 for r in sub if r["rollback"] == "full"),
            rollback_partial=sum(1 for r in sub
                                 if r["rollback"] == "partial"),
        ))
    return out


def main():
    tiers = sys.argv[1:] or ["core", "guardoff", "propulsion", "scale250"]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    q = train_rl() if "core" in tiers else {}
    all_rows, meta = [], {}
    for tier in tiers:
        path = os.path.join(HERE, "results", f"harder_{tier}.json")
        if os.path.exists(path):
            rows = json.load(open(path))
            print(tier, "checkpoint loaded", len(rows), flush=True)
        else:
            jobs = jobs_for(tier, q)
            t0 = time.time()
            with ProcessPoolExecutor(4) as ex:
                rows = list(ex.map(_run, jobs, chunksize=8))
            json.dump(rows, open(path, "w"), indent=1)
            with open(path.replace(".json", ".csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            meta[tier] = dict(episodes=len(rows),
                              wall_s=round(time.time() - t0, 1))
            print(tier, meta[tier], flush=True)
        all_rows += rows
        print("paired", paired(rows, tier), flush=True)
        for agent in sorted(set(r["agent"] for r in rows)):
            sub = [r for r in rows if r["agent"] == agent]
            print(" ", tier, agent, "n", len(sub),
                  "pass", round(statistics.mean(r["passed"] for r in sub), 3),
                  "cov", round(statistics.mean(r["coverage"] for r in sub), 3),
                  "pdr", round(statistics.mean(r["pdr"] for r in sub), 3),
                  "E/task", round(statistics.mean(
                      r["energy_per_task_mc"] for r in sub)),
                  "ctrl/del", round(statistics.mean(
                      r["ctrl_per_delivered"] for r in sub), 3),
                  "harm", sum(r["harmful"] for r in sub),
                  "coll", sum(r["collisions"] for r in sub),
                  "prev", sum(r["prevented"] for r in sub), flush=True)
    summ = summary(all_rows)
    with open(os.path.join(HERE, "results", "harder_summary.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)
    paired_all = [paired([r for r in all_rows if r["tier"] == t], t)
                  for t in tiers]
    # propulsion paired by value
    for prop in PROP_VALUES:
        sub = [r for r in all_rows if r["tier"] == "propulsion"
               and r["propulsion_mc_per_m"] == prop]
        if sub:
            paired_all.append(dict(paired(sub, "propulsion"),
                                   propulsion_mc_per_m=prop))
    json.dump(dict(meta=meta, paired=paired_all,
                   note="harder gate, fresh seeds base 120000, paired, "
                        "equal caps per condition, both semantics, "
                        "seen/unseen, 10 repeats"),
              open(os.path.join(HERE, "results", "harder_meta.json"), "w"),
              indent=1)
    print(json.dumps(paired_all, indent=1))


if __name__ == "__main__":
    main()
