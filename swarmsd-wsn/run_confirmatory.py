"""Track I SwarmSD-WSN confirmatory matrix.

Frozen protocol: papers/track-i-swarmsd/CONFIRMATORY_PROTOCOL.md.
Fresh seed base 240000 (offset 37 avoids implementation pilot seeds),
paired across agents, estimated-graph guardrails primary, fixed-density
scale with scaled tasks, stronger learned entrant (linear actor-critic,
not PPO; tabular fallback if validation fails), propulsion sweep,
ablations, guardrails-off, true-graph diagnostic, oracle subset.
Optional LLM subset not run (protocol reduction order, local latency).
Checkpointed per tier in results/confirmatory_<tier>.json, resume-safe.
Local only, no GitHub push.

Usage: python3 run_confirmatory.py [tier ...] [--force]
"""
import csv, json, math, os, random, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor
from swarm import SEMANTICS, EpisodeConfig, run_episode, train_rl
from swarm.sim import FAULTS
from swarm.actor_critic import (train_actor_critic, validate,
                                weights_hash)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SPLITS = ("seen_random_geometric", "unseen_clustered")
SEED_BASE = 240000
SEED_OFFSET = 37  # avoids implementation pilot seeds at base+rep*101
CONDITIONS = [((f,), 3) for f in FAULTS] + [
    (("controller_partition", "stuck_robot"), 3),
    (("localisation_drift", "link_loss"), 3),
    (("localisation_drift", "node_death"), 3),
    (("node_death", "energy_hotspot"), 3),
    (("faulty_telemetry", "rule_corruption"), 3),
    (("link_loss", "node_death"), 2),
]
DISCRIMINATING = [(("node_death",), 3),
                  (("link_loss", "node_death"), 2),
                  (("node_death", "energy_hotspot"), 3),
                  (("localisation_drift", "node_death"), 3),
                  (("controller_partition", "stuck_robot"), 3),
                  (("faulty_telemetry", "rule_corruption"), 3)]
PROP_CONDITIONS = [(("link_loss",), 3), (("node_death",), 3),
                   (("controller_partition", "stuck_robot"), 3),
                   (("localisation_drift", "node_death"), 3)]
PROP_VALUES = (225.0, 450.0, 900.0, 1800.0, 3600.0)
ABLATIONS = ("no_motion", "no_network", "no_evidence", "no_rollback",
             "aggregation_off", "perfect_localisation")
SCALE = {250: dict(n_static=225, n_robots=25, field_side=316.2,
                   n_tasks=63),
         500: dict(n_static=450, n_robots=50, field_side=447.2,
                   n_tasks=125)}


def seed_for(cond_idx, rep, split):
    return SEED_BASE + SEED_OFFSET + cond_idx * 1009 + rep * 101 + \
        (0 if split.startswith("seen") else 500)


def cond_seed_idx(faults, sev):
    if (faults, sev) in CONDITIONS:
        return CONDITIONS.index((faults, sev))
    # severity-2 singles share scenario seeds with severity-3 singles
    return FAULTS.index(faults[0])


def base_job(agent, faults, sev, sem, split, rep, tier, learned):
    kw = dict(agent=agent, faults=faults, severity=sev, semantics=sem,
              split=split, seed=seed_for(cond_seed_idx(faults, sev),
                                         rep, split),
              harder=True, tier=tier,
              guardrail_variant="estimated_graph")
    if agent == "learned_actor_critic":
        kw["learned_weights"] = learned["weights"]
    elif agent == "rl_tabular":
        kw["qtable"] = learned["qtable"]
    return kw


def jobs_for(tier, learned):
    learned_agent = learned["agent"]
    jobs = []
    if tier in ("primary_core", "severity2"):
        conds = CONDITIONS if tier == "primary_core" else \
            [((f,), 2) for f in FAULTS]
        agents = ("do_nothing", "static_relay", "decoupled",
                  "co_control", learned_agent)
        for faults, sev in conds:
            for sem in SEMANTICS:
                for split in SPLITS:
                    for rep in range(10):
                        for agent in agents:
                            jobs.append(base_job(agent, faults, sev, sem,
                                                 split, rep, tier,
                                                 learned))
    elif tier in ("scale250", "scale500"):
        scale = SCALE[250 if tier == "scale250" else 500]
        agents = ("do_nothing", "decoupled", "co_control", learned_agent)
        for faults, sev in DISCRIMINATING:
            for sem in SEMANTICS:
                for split in SPLITS:
                    for rep in range(10):
                        for agent in agents:
                            kw = base_job(agent, faults, sev, sem, split,
                                          rep, tier, learned)
                            kw.update(scale)
                            jobs.append(kw)
    elif tier == "fixed_area250":
        for faults, sev in DISCRIMINATING:
            for sem in SEMANTICS:
                for split in SPLITS:
                    for rep in range(5):
                        for agent in ("decoupled", "co_control"):
                            kw = base_job(agent, faults, sev, sem, split,
                                          rep, tier, learned)
                            kw.update(n_static=225, n_robots=25,
                                      field_side=200.0, n_tasks=25)
                            jobs.append(kw)
    elif tier in ("guardoff", "true_graph"):
        reps = 10 if tier == "guardoff" else 5
        for faults, sev in CONDITIONS:
            for sem in SEMANTICS:
                for split in SPLITS:
                    for rep in range(reps):
                        for agent in ("decoupled", "co_control"):
                            kw = base_job(agent, faults, sev, sem, split,
                                          rep, tier, learned)
                            if tier == "guardoff":
                                kw["guardrails"] = False
                                kw["guardrail_variant"] = "off"
                            else:
                                kw["guardrail_variant"] = "true_graph"
                            jobs.append(kw)
    elif tier == "propulsion":
        for faults, sev in PROP_CONDITIONS:
            for sem in SEMANTICS:
                for split in SPLITS:
                    for rep in range(10):
                        for agent in ("static_relay", "decoupled",
                                      "co_control"):
                            for prop in PROP_VALUES:
                                kw = base_job(agent, faults, sev, sem,
                                              split, rep, tier, learned)
                                kw["propulsion_mc_per_m"] = prop
                                jobs.append(kw)
    elif tier == "death_sensitivity":
        for death_mode in ("targeted", "random"):
            for sev in (2, 3):
                for sem in SEMANTICS:
                    for split in SPLITS:
                        for rep in range(10):
                            for agent in ("do_nothing", "decoupled",
                                          "co_control"):
                                kw = base_job(agent, ("node_death",), sev,
                                              sem, split, rep, tier,
                                              learned)
                                kw["death_mode"] = death_mode
                                jobs.append(kw)
    elif tier == "ablations":
        for ablation in ABLATIONS:
            for faults, sev in DISCRIMINATING:
                for sem in SEMANTICS:
                    for split in SPLITS:
                        for rep in range(5):
                            for agent in ("decoupled", "co_control"):
                                kw = base_job(agent, faults, sev, sem,
                                              split, rep, tier, learned)
                                if agent == "co_control":
                                    kw["ablation"] = ablation
                                jobs.append(kw)
    elif tier == "oracle":
        for faults, sev in DISCRIMINATING:
            for sem in SEMANTICS:
                for split in SPLITS:
                    for rep in range(10):
                        jobs.append(base_job("oracle_reference", faults,
                                             sev, sem, split, rep, tier,
                                             learned))
    else:
        raise ValueError(tier)
    return jobs


TIERS = ("primary_core", "severity2", "scale250", "scale500",
         "fixed_area250", "guardoff", "true_graph", "propulsion",
         "death_sensitivity", "ablations", "oracle")
EXPECTED = dict(primary_core=2800, severity2=1600, scale250=960,
                scale500=960, fixed_area250=240, guardoff=1120,
                true_graph=560, propulsion=2400,
                death_sensitivity=480, ablations=1440, oracle=240)


def _run(kw):
    return run_episode(EpisodeConfig(**kw))


def prepare_learned(force=False):
    """Train/select stronger learned entrant, frozen and hashed."""
    path = os.path.join(RESULTS, "confirmatory_learned.json")
    if os.path.exists(path) and not force:
        data = json.load(open(path))
        print("learned checkpoint loaded", data["agent"],
              data["weights_hash"][:12], flush=True)
        # qtable keys were tuples; restore for tabular fallback rows
        if data.get("qtable"):
            data["qtable"] = {tuple(map(int, k.split(","))): v
                              for k, v in data["qtable"].items()}
        return data
    q = train_rl(episodes=160, seed_base=91000)
    candidates = []
    for lr in (0.04, 0.08, 0.15):
        weights, log = train_actor_critic(episodes=360,
                                          seed_base=310000, lr=lr)
        val = validate(weights, q, seed_base=320000, repeats=5)
        candidates.append(dict(lr=lr, weights=weights, log=log,
                               validation=val))
        print("actor-critic lr", lr, log, val, flush=True)
    best = max(candidates,
               key=lambda c: (c["validation"]["learned_actor_critic"]
                              ["pass_rate"],
                              -c["validation"]["learned_actor_critic"]
                              ["energy_per_task_mc"]))
    ac_pass = best["validation"]["learned_actor_critic"]["pass_rate"]
    tab_pass = best["validation"]["rl_tabular"]["pass_rate"]
    if ac_pass >= tab_pass:
        agent = "learned_actor_critic"
    else:
        agent = "rl_tabular"  # protocol fallback, failure reported
    data = dict(agent=agent, weights=best["weights"],
                weights_hash=weights_hash(best["weights"]),
                selected_lr=best["lr"],
                candidates=[dict(lr=c["lr"], log=c["log"],
                                 validation=c["validation"])
                            for c in candidates],
                tabular_validation_pass=tab_pass,
                actor_critic_validation_pass=ac_pass,
                label="linear_actor_critic_not_ppo",
                training_seeds="310000..310359 seen only",
                validation_seeds="320000 block seen only",
                qtable={",".join(map(str, k)): v for k, v in q.items()})
    json.dump(data, open(path, "w"), indent=1)
    data["qtable"] = q
    print("learned selected", agent, "ac", ac_pass, "tabular", tab_pass,
          "hash", data["weights_hash"][:12], flush=True)
    return data


# --- statistics ------------------------------------------------------
def pair_rows(rows, a="decoupled", b="co_control", extra_keys=()):
    def key(r):
        return (r["fault"], r["severity"], r["semantics"], r["split"],
                r["seed"], r["propulsion_mc_per_m"], r["total_nodes"],
                r["guardrail_variant"], r["ablation"], r["death_mode"],
                r["field_side_m"], r["n_tasks"]) + \
            tuple(r[k] for k in extra_keys)
    left = {key(r): r for r in rows if r["agent"] == a}
    return [(left[key(r)], r) for r in rows
            if r["agent"] == b and key(r) in left]


def cluster_bootstrap(pairs, values, clusters, reps=2000, seed=99):
    """Percentile CI resampling scenario-seed clusters."""
    if not pairs:
        return None
    by_cluster = {}
    for v, c in zip(values, clusters):
        by_cluster.setdefault(c, []).append(v)
    keys = list(by_cluster)
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        sample = []
        for _ in keys:
            sample.extend(by_cluster[rng.choice(keys)])
        means.append(statistics.mean(sample))
    means.sort()
    return [round(means[int(0.025 * reps)], 4),
            round(means[int(0.975 * reps)], 4)]


def bootstrap_p(values, clusters, reps=2000, seed=7):
    """Two-sided cluster-bootstrap p for mean = 0 (centred)."""
    if not values:
        return 1.0
    obs = statistics.mean(values)
    centred = [v - obs for v in values]
    by_cluster = {}
    for v, c in zip(centred, clusters):
        by_cluster.setdefault(c, []).append(v)
    keys = list(by_cluster)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(reps):
        sample = []
        for _ in keys:
            sample.extend(by_cluster[rng.choice(keys)])
        if abs(statistics.mean(sample)) >= abs(obs):
            extreme += 1
    return round((extreme + 1) / (reps + 1), 4)


def paired_stats(rows, a="decoupled", b="co_control"):
    pairs = pair_rows(rows, a, b)
    if not pairs:
        return dict(pairs=0)
    clusters = [d["seed"] for d, _ in pairs]
    out = dict(pairs=len(pairs))
    for metric in ("passed", "coverage", "pdr", "ctrl_per_delivered",
                   "energy_per_task_mc", "harmful", "collisions",
                   "prevented", "evidence_holds"):
        diffs = [float(c[metric]) - float(d[metric]) for d, c in pairs]
        out[metric + "_diff"] = round(statistics.mean(diffs), 4)
        out[metric + "_ci95"] = cluster_bootstrap(pairs, diffs, clusters)
        out[metric + "_p"] = bootstrap_p(diffs, clusters)
    ratios = [c["energy_per_task_mc"] / d["energy_per_task_mc"]
              for d, c in pairs if d["energy_per_task_mc"]]
    log_ratios = [math.log(r) for r in ratios]
    out["energy_ratio_mean"] = round(statistics.mean(ratios), 4)
    out["energy_ratio_median"] = round(statistics.median(ratios), 4)
    ci = cluster_bootstrap(pairs, log_ratios, clusters)
    out["energy_ratio_ci95"] = [round(math.exp(ci[0]), 4),
                                round(math.exp(ci[1]), 4)]
    out["energy_ratio_p"] = bootstrap_p(log_ratios, clusters)
    out["pass_wins"] = sum(1 for d, c in pairs
                           if c["passed"] and not d["passed"])
    out["pass_losses"] = sum(1 for d, c in pairs
                             if d["passed"] and not c["passed"])
    out["pass_ties"] = len(pairs) - out["pass_wins"] - out["pass_losses"]
    out["energy_wins"] = sum(1 for d, c in pairs
                             if c["energy_per_task_mc"]
                             < d["energy_per_task_mc"])
    return out


def passk(rows, agent):
    conds = {}
    for r in rows:
        if r["agent"] != agent:
            continue
        k = (r["fault"], r["severity"], r["semantics"], r["split"],
             r["total_nodes"], r["propulsion_mc_per_m"],
             r["guardrail_variant"], r["ablation"], r["death_mode"])
        conds.setdefault(k, []).append(r["passed"])
    if not conds:
        return None
    k10 = sum(1 for v in conds.values() if len(v) >= 10 and all(v))
    n10 = sum(1 for v in conds.values() if len(v) >= 10)
    # pass^5 estimator: mean over conditions of C(pass,5)/C(n,5)
    est = []
    for v in conds.values():
        n, p = len(v), sum(v)
        if n >= 5:
            est.append(math.comb(p, 5) / math.comb(n, 5) if p >= 5 else 0.0)
    return dict(conditions=len(conds), pass10=f"{k10}/{n10}",
                pass10_frac=round(k10 / n10, 4) if n10 else None,
                pass5_estimator=round(statistics.mean(est), 4)
                if est else None)


def holm(pvals):
    """Holm-adjusted p-values, dict name -> raw p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[name] = round(running, 4)
    return adj


def agent_summary(rows):
    out = {}
    for agent in sorted(set(r["agent"] for r in rows)):
        sub = [r for r in rows if r["agent"] == agent]
        out[agent] = dict(
            n=len(sub),
            pass_rate=round(statistics.mean(r["passed"] for r in sub), 4),
            coverage=round(statistics.mean(r["coverage"] for r in sub), 4),
            pdr=round(statistics.mean(r["pdr"] for r in sub), 4),
            energy_per_task_mc=round(statistics.mean(
                r["energy_per_task_mc"] for r in sub)),
            ctrl_per_delivered=round(statistics.mean(
                r["ctrl_per_delivered"] for r in sub), 3),
            harmful=sum(r["harmful"] for r in sub),
            collisions=sum(r["collisions"] for r in sub),
            prevented=sum(r["prevented"] for r in sub),
            evidence_holds=sum(r["evidence_holds"] for r in sub),
            budget_refused=sum(r["budget_refused"] for r in sub),
            rollback_full=sum(1 for r in sub if r["rollback"] == "full"),
            rollback_partial=sum(1 for r in sub
                                 if r["rollback"] == "partial"),
            passk=passk(rows, agent))
    return out


def analyse(all_rows):
    by_tier = {t: [r for r in all_rows if r["tier"] == t] for t in TIERS}
    analysis = {}
    for tier, rows in by_tier.items():
        if rows:
            analysis[tier] = dict(
                n=len(rows), expected=EXPECTED[tier],
                agents=agent_summary(rows),
                paired_co_vs_dec=paired_stats(rows))
    core = by_tier.get("primary_core", [])
    if core:
        # semantics split for controller overhead (H4)
        for sem in SEMANTICS:
            sub = [r for r in core if r["semantics"] == sem]
            analysis["primary_core"][f"paired_{sem}"] = paired_stats(sub)
        p = analysis["primary_core"]["paired_co_vs_dec"]
        # H2 sign test on pass^10 condition indicators
        def cond_all(rows, agent):
            conds = {}
            for r in rows:
                if r["agent"] == agent:
                    k = (r["fault"], r["severity"], r["semantics"],
                         r["split"])
                    conds.setdefault(k, []).append(r["passed"])
            return {k: all(v) for k, v in conds.items()}
        dec_c, co_c = cond_all(core, "decoupled"), cond_all(core, "co_control")
        wins = sum(1 for k in dec_c if co_c[k] and not dec_c[k])
        losses = sum(1 for k in dec_c if dec_c[k] and not co_c[k])
        n_disc = wins + losses
        if n_disc:
            tail = sum(math.comb(n_disc, i) for i in range(
                min(wins, losses) + 1)) / 2 ** n_disc
            h2_p = round(min(1.0, 2 * tail), 4)
        else:
            h2_p = 1.0
        analysis["holm_H1_H4"] = holm(dict(
            H1_pass=p["passed_p"], H2_pass10=h2_p,
            H3_energy_ratio=p["energy_ratio_p"],
            H4_ctrl=p["ctrl_per_delivered_p"]))
        analysis["H2_condition_wins_losses"] = dict(wins=wins,
                                                    losses=losses)
    # propulsion by value
    prop = by_tier.get("propulsion", [])
    if prop:
        analysis["propulsion_by_value"] = {
            str(v): paired_stats([r for r in prop
                                  if r["propulsion_mc_per_m"] == v])
            for v in PROP_VALUES}
    # ablations: co ablated vs decoupled reference within ablation
    abl = by_tier.get("ablations", [])
    if abl:
        analysis["ablations_by_name"] = {}
        for name in ABLATIONS:
            sub = [r for r in abl if r["agent"] == "decoupled"
                   or r["ablation"] == name]
            # decoupled rows repeat per ablation; keep one set by
            # pairing on ablation label of co rows only
            dec = {(r["fault"], r["semantics"], r["split"], r["seed"]): r
                   for r in abl if r["agent"] == "decoupled"}
            pairs = [(dec[(r["fault"], r["semantics"], r["split"],
                           r["seed"])], r)
                     for r in abl if r["agent"] == "co_control"
                     and r["ablation"] == name]
            analysis["ablations_by_name"][name] = dict(
                pairs=len(pairs),
                co_pass=round(statistics.mean(c["passed"]
                                              for _, c in pairs), 4),
                dec_pass=round(statistics.mean(d["passed"]
                                               for d, _ in pairs), 4),
                pass_diff=round(statistics.mean(
                    c["passed"] - d["passed"] for d, c in pairs), 4),
                energy_ratio_mean=round(statistics.mean(
                    c["energy_per_task_mc"] / d["energy_per_task_mc"]
                    for d, c in pairs), 4),
                harmful_co=sum(c["harmful"] for _, c in pairs),
                collisions_co=sum(c["collisions"] for _, c in pairs))
    # death sensitivity by mode/severity
    death = by_tier.get("death_sensitivity", [])
    if death:
        analysis["death_by_mode"] = {
            f"{mode}_sev{sev}": paired_stats(
                [r for r in death if r["death_mode"] == mode
                 and r["severity"] == sev])
            for mode in ("targeted", "random") for sev in (2, 3)}
    # inert detection: do-nothing passes with near-perfect cov/pdr
    inert = [r for r in core if r["agent"] == "do_nothing"
             and r["passed"] and r["coverage"] >= 0.99
             and r["pdr"] >= 0.99]
    analysis["inert_do_nothing_ceiling_rows"] = len(inert)
    analysis["inert_note"] = ("Ceiling/floor cells retained per protocol; "
                              "no replacement. Count is do-nothing "
                              "near-perfect rows in primary core.")
    return analysis


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    tiers = args or list(TIERS)
    os.makedirs(RESULTS, exist_ok=True)
    learned = prepare_learned(force=force)
    all_rows, meta = [], {}
    log_path = os.path.join(RESULTS, "confirmatory_run.log")
    for tier in tiers:
        path = os.path.join(RESULTS, f"confirmatory_{tier}.json")
        if os.path.exists(path) and not force:
            rows = json.load(open(path))
            print(tier, "checkpoint loaded", len(rows), flush=True)
            meta[tier] = dict(episodes=len(rows), checkpoint=True)
        else:
            jobs = jobs_for(tier, learned)
            assert len(jobs) == EXPECTED[tier], (tier, len(jobs))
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
            with open(log_path, "a") as f:
                f.write(f"{tier} {meta[tier]}\n")
        all_rows += rows
    analysis = analyse(all_rows)
    summary_rows = []
    for tier in tiers:
        rows = [r for r in all_rows if r["tier"] == tier]
        for agent, s in agent_summary(rows).items():
            summary_rows.append(dict(tier=tier, agent=agent,
                                     **{k: v for k, v in s.items()
                                        if k != "passk"},
                                     pass10=s["passk"]["pass10"],
                                     pass5_estimator=s["passk"]
                                     ["pass5_estimator"]))
    with open(os.path.join(RESULTS, "confirmatory_summary.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    json.dump(dict(meta=meta, analysis=analysis,
                   seed_base=SEED_BASE, seed_offset=SEED_OFFSET,
                   learned_agent=learned["agent"],
                   learned_weights_hash=learned["weights_hash"],
                   note="confirmatory, fresh seeds base 240000, paired, "
                        "estimated-graph guardrails primary, "
                        "fixed-density scale, optional LLM subset "
                        "not run per reduction order"),
              open(os.path.join(RESULTS, "confirmatory_meta.json"), "w"),
              indent=1)
    print(json.dumps(analysis, indent=1)[:12000])


if __name__ == "__main__":
    main()
