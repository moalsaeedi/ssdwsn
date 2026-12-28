"""Stronger learned entrant: NumPy linear actor-critic.

Honest label: actor-critic, NOT PPO. No clipped surrogate objective
is implemented or claimed. Softmax policy over the six macro-actions
in swarm.sim.RL_ACTIONS, linear value baseline, advantage-weighted
policy gradient with entropy bonus, trained on seen
random-geometric layouts only with disjoint training seeds.
Hyperparameters are selected on a disjoint validation seed block;
the selected policy is frozen and hashed before confirmatory
evaluation. Unseen clustered layouts are never used for training
or selection.
"""
import hashlib, json, math, random, time
import numpy as np
from .sim import (EpisodeConfig, World, FAULTS, SEMANTICS, EPOCHS,
                  FAULT_EPOCH, RL_ACTIONS, execute_macro,
                  learned_features, run_episode)

COMPOUNDS = [("controller_partition", "stuck_robot"),
             ("localisation_drift", "node_death"),
             ("node_death", "energy_hotspot"),
             ("link_loss", "node_death")]


def _train_cfg(i, seed_base):
    if i % 3 == 2:
        faults = COMPOUNDS[(i // 3) % len(COMPOUNDS)]
        sev = 2 if faults == ("link_loss", "node_death") else 3
    else:
        faults = (FAULTS[i % len(FAULTS)],)
        sev = 3
    return EpisodeConfig(agent="learned_actor_critic", faults=faults,
                         severity=sev, semantics=SEMANTICS[i % 2],
                         split="seen_random_geometric",
                         seed=seed_base + i, harder=True,
                         tier="learned_training",
                         guardrail_variant="estimated_graph")


def train_actor_critic(episodes=360, seed_base=310000, lr=0.08,
                       value_lr=0.05, entropy=0.01, gamma=0.92,
                       rng_seed=17):
    """Train linear actor-critic; return weights dict and log."""
    rng = random.Random(rng_seed)
    n_feat = 14
    actor = np.zeros((len(RL_ACTIONS), n_feat))
    # Small prior toward joint macro-action, disclosed: joint was the
    # tabular default. Training must still earn its performance.
    actor[RL_ACTIONS.index("joint"), 0] = 0.5
    value = np.zeros(n_feat)
    t0 = time.time()
    ep_returns = []
    for i in range(episodes):
        cfg = _train_cfg(i, seed_base)
        w = World(cfg)
        traj = []  # (features, action_idx, reward)
        for ep in range(EPOCHS):
            if ep == FAULT_EPOCH:
                w.inject()
            if ep >= FAULT_EPOCH and ep % 3 == 0:
                feats = np.array(learned_features(w))
                logits = actor @ feats
                logits = logits - logits.max()
                probs = np.exp(logits); probs /= probs.sum()
                act_idx = rng.choices(range(len(RL_ACTIONS)),
                                      weights=probs)[0]
                e_before, c_before = w.energy, w.ctrl_packets
                h_before = w.harmful + w.collisions
                execute_macro(w, RL_ACTIONS[act_idx])
                cov, pdr = w.epoch(ep)
                reward = (cov + pdr
                          - (w.energy - e_before) / 400000.0
                          - (w.ctrl_packets - c_before) / 3000.0
                          - 2.0 * ((w.harmful + w.collisions) - h_before))
                traj.append((feats, act_idx, reward, probs))
            else:
                w.epoch(ep)
        ep_returns.append(sum(r for _, _, r, _ in traj))
        # Monte Carlo returns with value baseline, one pass per episode.
        ret = 0.0
        for feats, act_idx, reward, probs in reversed(traj):
            ret = reward + gamma * ret
            v = float(value @ feats)
            adv = ret - v
            value += value_lr * adv * feats / max(1.0, float(feats @ feats))
            grad = -probs.copy(); grad[act_idx] += 1.0
            # entropy bonus gradient wrt logits
            ent_grad = -probs * (np.log(probs + 1e-12)
                                 - float(probs @ np.log(probs + 1e-12)))
            actor += lr * (adv * np.outer(grad, feats)
                           + entropy * np.outer(ent_grad, feats)) \
                / max(1.0, float(feats @ feats))
    weights = {"actor": actor.tolist(), "value": value.tolist(),
               "label": "linear_actor_critic_not_ppo",
               "actions": list(RL_ACTIONS)}
    log = dict(episodes=episodes, seed_base=seed_base, lr=lr,
               value_lr=value_lr, entropy=entropy, gamma=gamma,
               wall_s=round(time.time() - t0, 1),
               mean_return_last50=round(float(np.mean(ep_returns[-50:])), 3),
               mean_return_first50=round(float(np.mean(ep_returns[:50])), 3))
    return weights, log


def weights_hash(weights):
    blob = json.dumps(weights, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def validate(weights, qtable, seed_base=320000, repeats=5):
    """Validation on seen layouts, disjoint seeds, both semantics.

    Returns pass rates for actor-critic and tabular reference on
    identical conditions (8 singles severity 3 + 4 compounds).
    """
    conds = [((f,), 3) for f in FAULTS] + [
        (c, 2 if c == ("link_loss", "node_death") else 3)
        for c in COMPOUNDS]
    out = {}
    for agent, kw in (("learned_actor_critic",
                       dict(learned_weights=weights)),
                      ("rl_tabular", dict(qtable=qtable))):
        rows = []
        for ci, (faults, sev) in enumerate(conds):
            for sem in SEMANTICS:
                for rep in range(repeats):
                    cfg = EpisodeConfig(
                        agent=agent, faults=faults, severity=sev,
                        semantics=sem, split="seen_random_geometric",
                        seed=seed_base + ci * 1009 + rep * 101,
                        harder=True, tier="learned_validation",
                        guardrail_variant="estimated_graph", **kw)
                    rows.append(run_episode(cfg))
        out[agent] = dict(
            n=len(rows),
            pass_rate=round(sum(r["passed"] for r in rows) / len(rows), 4),
            energy_per_task_mc=round(
                sum(r["energy_per_task_mc"] for r in rows) / len(rows)),
            ctrl_per_delivered=round(
                sum(r["ctrl_per_delivered"] for r in rows) / len(rows), 3),
            budget_refused=sum(r["budget_refused"] for r in rows))
    return out
