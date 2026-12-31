"""Track I screening: 8 faults x 2 semantics x 2 splits x 5 repeats
x 5 agents, 90 static + 10 robots, severity 2, paired seeds."""
import csv, json, os, statistics, time
from swarm import FAULTS, SEMANTICS, AGENTS, EpisodeConfig, run_episode, train_rl

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    t0 = time.time()
    print("training tabular RL (seen, disjoint seeds)...")
    q = train_rl()
    # serialise qtable for artefact
    with open(os.path.join(HERE, "results", "rl_qtable.json"), "w") as f:
        json.dump({str(k): v for k, v in q.items()}, f)
    rows = []
    for fault in FAULTS:
        for sem in SEMANTICS:
            for split in ("seen_random_geometric", "unseen_clustered"):
                for rep in range(5):
                    seed = 42000 + rep * 101 + FAULTS.index(fault) * 37 + (0 if split.startswith('seen') else 500)
                    for agent in AGENTS:
                        cfg = EpisodeConfig(
                            agent=agent, fault=fault, semantics=sem,
                            split=split, seed=seed,
                            qtable=q if agent == "rl_tabular" else {})
                        rows.append(run_episode(cfg))
    # scale spot-check 250 total, co vs decoupled, 5 repeats
    scale = []
    for rep in range(5):
        for agent in ("decoupled", "co_control"):
            scale.append(run_episode(EpisodeConfig(
                agent=agent, fault="controller_partition",
                semantics=SEMANTICS[rep % 2], seed=43000 + rep,
                n_static=225, n_robots=25)))
    for name, data in (("screening", rows), ("scale250", scale)):
        with open(os.path.join(HERE, "results", f"{name}.json"), "w") as f:
            json.dump(data, f, indent=1)
        with open(os.path.join(HERE, "results", f"{name}.csv"), "w",
                  newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            wcsv.writeheader(); wcsv.writerows(data)
    # summary with pass^5 per condition
    summary = []
    for agent in AGENTS:
        for fault in FAULTS:
            sub = [r for r in rows if r["agent"] == agent
                   and r["fault"] == fault]
            conds = {}
            for r in sub:
                conds.setdefault((r["semantics"], r["split"]), []).append(r)
            passk = sum(1 for v in conds.values()
                        if all(x["passed"] for x in v))
            summary.append(dict(
                agent=agent, fault=fault, n=len(sub),
                pass_rate=round(statistics.mean(r["passed"] for r in sub), 3),
                passk5_conditions=f"{passk}/{len(conds)}",
                coverage=round(statistics.mean(r["coverage"] for r in sub), 3),
                pdr=round(statistics.mean(r["pdr"] for r in sub), 3),
                energy_per_task_mc=round(statistics.mean(
                    r["energy_per_task_mc"] for r in sub)),
                ctrl_per_delivered=round(statistics.mean(
                    r["ctrl_per_delivered"] for r in sub), 3),
                harmful=sum(r["harmful"] for r in sub),
                prevented=sum(r["prevented"] for r in sub),
                collisions=sum(r["collisions"] for r in sub),
                rollback_full=sum(1 for r in sub
                                  if r["rollback"] == "full"),
            ))
    with open(os.path.join(HERE, "results", "screening_summary.csv"),
              "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wcsv.writeheader(); wcsv.writerows(summary)
    meta = dict(episodes=len(rows), scale_episodes=len(scale),
                wall_s=round(time.time() - t0, 1),
                note="screening, severity 2, 90+10 nodes, paired seeds, "
                     "equal energy/controller caps all agents")
    with open(os.path.join(HERE, "results", "screening_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(meta)
    for agent in AGENTS:
        sub = [r for r in rows if r["agent"] == agent]
        print(agent, "pass", round(statistics.mean(
            r["passed"] for r in sub), 3),
            "cov", round(statistics.mean(r["coverage"] for r in sub), 3),
            "pdr", round(statistics.mean(r["pdr"] for r in sub), 3),
            "E/task", round(statistics.mean(
                r["energy_per_task_mc"] for r in sub)),
            "ctrl/del", round(statistics.mean(
                r["ctrl_per_delivered"] for r in sub), 3),
            "harm", sum(r["harmful"] for r in sub),
            "prev", sum(r["prevented"] for r in sub))
    for r in scale:
        print("scale250", r["agent"], r["passed"], r["coverage"], r["pdr"],
              r["energy_per_task_mc"])


if __name__ == "__main__":
    main()
