
import numpy as np
import matplotlib.pyplot as plt

# Mode/seed helpers are defined in ssdwsn.util.constants (lightweight, no
# torch/matplotlib) and re-exported here for the agents. The fallback keeps
# the historical `from app.utilts import ...` import path working when the
# inner ssdwsn/ directory is on sys.path instead of the repository root.
try:
    from ssdwsn.util.constants import (  # noqa: F401
        DEFAULT_MODE, DEFAULT_SEED, derived_seed, get_mode, get_seed,
        is_enhanced, is_legacy, seed_all)
except ImportError:  # pragma: no cover - alternate sys.path layout
    from util.constants import (  # noqa: F401
        DEFAULT_MODE, DEFAULT_SEED, derived_seed, get_mode, get_seed,
        is_enhanced, is_legacy, seed_all)


# ---------------------------------------------------------------------------
# Enhanced action handling.
#
# Legacy code renormalised actions with a MinMaxScaler fitted across all
# nodes (and, for forecasting, across node-time rows), so the executed
# action depended on every other node's action and differed from the
# action stored in the replay buffer. Enhanced mode instead bounds each
# action element independently (clip only, no cross-node statistics), and
# the clipped action is exactly the action that is executed and stored.
# ---------------------------------------------------------------------------

def clip_action(action, low, high):
    """Elementwise clip to [low, high]; returns a new float array."""
    return np.clip(np.asarray(action, dtype=float), low, high).copy()


def clip_unit_action(action):
    """Optimisation action (isaggr, nxhop, rptti) bounded to [0, 1]."""
    return clip_action(action, 0.0, 1.0)


def clip_forecast_action(action):
    """Forecast fractional-change action bounded to [-1, 1]."""
    return clip_action(action, -1.0, 1.0)


def decode_forecast(obs_values, action):
    """Decode a stored forecast action to forecast values, per element.

    forecast = max(obs * (1 + clip(action, -1, 1)), 0)

    This keeps the original multiplicative semantics but uses only the
    row's own observation: no MinMaxScaler fitted across nodes/times.
    The stored policy action is the clipped fractional change; the
    executed forecast is this deterministic decode of (obs, stored
    action). Limitation: an observed value of 0 forecasts 0.
    """
    obs_values = np.asarray(obs_values, dtype=float)
    return np.maximum(obs_values * (1.0 + clip_forecast_action(action)), 0.0)


def aggregate_by_node(action, obs_nds):
    """Broadcast each node's mean action back to all of its rows.

    MP-ATCNSF observes each node over obs_time snapshots but sends one
    optimisation command per node. Averaging here, before execution and
    storage, means the per-node executed action equals the stored action
    on every row of that node (instead of a hidden mean + cross-node
    MinMax renormalisation inside step()).
    """
    action = np.asarray(action, dtype=float)
    nodes = np.asarray(obs_nds).reshape(-1)
    if action.shape[0] != nodes.shape[0]:
        raise ValueError("action rows (%d) != node rows (%d)"
                         % (action.shape[0], nodes.shape[0]))
    out = np.empty_like(action)
    for nd in dict.fromkeys(nodes.tolist()):
        rows = np.where(nodes == nd)[0]
        out[rows] = action[rows].mean(axis=0, keepdims=True)
    return out


def _policy_trunk(policy, x):
    """Replicate the PPO_Policy / PPO_Policy_Pred trunk in network.py.

    network.py is outside the approved edit set and its forward() only
    returns the log-probability of a freshly sampled action, which is
    the core PPO defect. Recomputing the distribution parameters here
    lets us evaluate the log-probability of the *stored* action.
    """
    missing = [name for name in
               ("norm", "self_attn", "norm1", "dropout", "ff", "norm2")
               if not hasattr(policy, name)]
    if missing:
        raise TypeError("policy %r lacks trunk attributes %r; cannot "
                        "evaluate stored-action log-probability"
                        % (type(policy).__name__, missing))
    x = policy.norm(x.float())
    attn_output = policy.self_attn(x, x, x)
    x = policy.norm1(x + policy.dropout(attn_output))
    ff_output = policy.ff(x)
    x = policy.norm2(x + policy.dropout(ff_output))
    return x


def _policy_dist_params(policy, x):
    """(loc, scale) exactly as network.py constructs them, per head."""
    import torch as T
    if hasattr(policy, "mu_fc") and hasattr(policy, "std_fc"):
        # PPO_Policy_Pred
        loc = T.tanh(policy.mu_fc(x)) * 1
        scale = T.clip(policy.std_fc(x), 1e-6, 1e-3)
        return loc, scale
    if hasattr(policy, "fc"):
        # PPO_Policy: fixed scale exp(-1e-3) in network.py
        loc = policy.fc(x)
        scale = T.exp(-1e-3 * T.ones_like(loc, dtype=T.float))
        return loc, scale
    raise TypeError("policy %r has no recognised PPO head (mu_fc/std_fc "
                    "or fc)" % (type(policy).__name__,))


def policy_log_prob(policy, obs, action):
    """Log-probability of a given (stored) action under `policy`.

    Enhanced semantics: dropout is disabled (eval mode, restored after)
    so rollout and update evaluate the same deterministic distribution,
    and the spurious tanh-squashing correction from network.py is
    dropped because the action is clipped, not tanh-squashed. The
    density is evaluated at the clipped stored action (standard PPO
    action-clipping approximation; boundary point mass is not modelled).
    Gradients flow to the policy parameters.
    """
    import torch as T
    from torch.distributions import Normal
    try:
        device = next(policy.parameters()).device
    except StopIteration:
        device = T.device("cpu")
    if isinstance(obs, np.ndarray):
        obs_t = T.from_numpy(np.asarray(obs, dtype=float)).to(device)
    else:
        obs_t = obs.to(device)
    if isinstance(action, np.ndarray):
        action_t = T.from_numpy(
            np.asarray(action, dtype=float)).to(device).float()
    else:
        action_t = action.to(device).float()
    was_training = policy.training
    policy.eval()
    try:
        loc, scale = _policy_dist_params(policy, _policy_trunk(policy, obs_t))
        if action_t.shape != loc.shape:
            raise ValueError("stored action shape %r != policy loc shape %r"
                             % (tuple(action_t.shape), tuple(loc.shape)))
        return Normal(loc, scale).log_prob(action_t).sum(dim=-1, keepdim=True)
    finally:
        policy.train(was_training)


def sample_policy_action(policy, obs, low, high):
    """Sample, clip, and return (log_prob, action) as numpy arrays.

    Enhanced: sample in eval mode (no dropout), clip elementwise to
    [low, high], and recompute the log-probability of the clipped action
    that will actually be executed and stored. Legacy: original forward
    output untouched (fresh-sample log-prob, unclipped action).
    """
    import torch as T
    if is_legacy():
        log_prob, action = policy(obs)
        return (log_prob.detach().cpu().numpy(),
                action.detach().cpu().numpy())
    was_training = policy.training
    policy.eval()
    try:
        with T.no_grad():
            _, action = policy(obs)
            action_np = clip_action(action.detach().cpu().numpy(), low, high)
            log_prob = policy_log_prob(policy, obs, action_np)
    finally:
        policy.train(was_training)
    return log_prob.detach().cpu().numpy(), action_np


def ppo_clipped_surrogate_loss(log_prob, old_log_prob, advantages, epsilon):
    """PPO clipped surrogate loss for the same stored action.

    log_prob must be policy_log_prob(policy, obs, stored_action) and
    old_log_prob the value stored at rollout for that same action, so
    the ratio is 1 before the first update on a batch. Returns
    (loss, ratio).
    """
    import torch as T
    ratio = T.exp(log_prob - old_log_prob)
    surrogate_1 = ratio * advantages
    surrogate_2 = T.clip(ratio, 1 - epsilon, 1 + epsilon) * advantages
    loss = -T.minimum(surrogate_1, surrogate_2).mean()
    return loss, ratio

def polyak_average(net, target_net, tau=0.01):
    for qp, tp in zip(net.parameters(), target_net.parameters()):
        tp.data.copy_(tau * qp.data + (1 - tau) * tp.data)

def plot_learning_curve(x, scores, figure_file, title, idx):
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i-100):(i+1)])
    plt.subplot(4, 4, idx)
    plt.plot(x, running_avg)
    plt.title(title)
    plt.savefig(figure_file)
 
class RunningMeanStd:
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.zeros(shape, dtype=np.float32)
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0, keepdims=True)
        batch_var = np.var(x, axis=0, keepdims=True)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        self.mean, self.var, self.count = update_mean_var_count_from_moments(
            self.mean, self.var, self.count, batch_mean, batch_var, batch_count
        )

def update_mean_var_count_from_moments(mean, var, count, batch_mean, batch_var, batch_count):
    delta = batch_mean - mean
    tot_count = count + batch_count

    new_mean = mean + delta * batch_count / tot_count
    m_a = var * count
    m_b = batch_var * batch_count
    M2 = m_a + m_b + np.square(delta) * count * batch_count /tot_count
    new_var = M2 / tot_count
    new_count = tot_count

    return new_mean, new_var, new_count