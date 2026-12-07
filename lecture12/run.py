"""Train SAC, FastSAC, or PPO on a Lecture 3 system, print progress, and save the plot.

python run.py --system landing --preset all                # SAC, FastSAC, and PPO
python run.py --system double_integrator --preset all      # compare with the Lecture 3 LQR (same cost)
python run.py --system landing --preset ppo
python run.py --system landing --preset fastsac --convex   # |u| <= rho2 instead of rho1 <= |u| <= rho2
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ppo import PPO, PPOConfig
from sac import SAC, SACConfig, buffer_add, buffer_init, buffer_sample
from systems_rl import SYSTEMS, Landing1D, SystemEnv, lqr_policy, rollout

# The only differences between SAC and FastSAC (see the table in sac.py).
PRESETS = {
    "sac": dict(n_envs=1, batch=256, updates=1, steps=100_000, learning_starts=5_000,
                cfg=dict()),     # target entropy: -m (SAC), -m/2 (FastSAC), set in train_preset
    "fastsac": dict(n_envs=512, batch=4096, updates=4, steps=2_000_000, learning_starts=51_200,
                    cfg=dict(twin="mean", distributional=True, layernorm=True, alpha0=0.001,
                             log_std_max=0.0, beta2=0.95, weight_decay=0.001)),
    "ppo": dict(n_envs=512, steps=5_000_000, cfg=dict(horizon=32, epochs=5, minibatches=8)),
}
GROUPS = {"sac": ["sac"], "fastsac": ["fastsac"], "ppo": ["ppo"], "both": ["sac", "fastsac"],
          "all": ["sac", "fastsac", "ppo"]}


def make_train(agent, batch, updates):
    """`updates` SAC updates, each on a new batch from the buffer, in one jitted call."""
    @jax.jit
    def train(state, buffer, size, key):
        def body(st, k):
            k1, k2 = jax.random.split(k)
            return agent.update(st, buffer_sample(buffer, size, k1, batch), k2)
        state, infos = jax.lax.scan(body, state, jax.random.split(key, updates))
        return state, jax.tree_util.tree_map(lambda x: x[-1], infos)
    return train


def train_preset(name, env, seed, steps=None):
    p = PRESETS[name]
    n, steps = p["n_envs"], steps or p["steps"]
    target_entropy = -env.act_dim * (0.5 if name == "fastsac" else 1.0)
    agent = SAC(SACConfig(obs_dim=env.obs_dim, act_dim=env.act_dim, v_min=env.return_min,
                          target_entropy=target_entropy, **p["cfg"]))
    train = make_train(agent, p["batch"], p["updates"])
    env_step = jax.jit(env.step)
    env_reset = jax.jit(env.reset, static_argnums=1)
    policy = lambda actor: (lambda obs: agent.act(actor, obs, jax.random.PRNGKey(0), deterministic=True))

    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    state = agent.init(k1)
    capacity = min(steps, 1_000_000)
    buffer = buffer_init(capacity, env.obs_dim, env.act_dim)
    env_state = env_reset(k2, n)
    ep_ret = jnp.zeros(n)
    ptr, size, done_returns = 0, 0, []
    log = {"steps": [], "time": [], "train_return": [], "eval_return": []}
    log_every = max(steps // 40, n)
    next_log, t0 = log_every, time.time()
    print(f"\n{name}: {n} environments, batch {p['batch']}, {p['updates']} updates per step, {steps} steps")

    for it in range(steps // n):
        key, ka, kr, ku = jax.random.split(key, 4)
        obs = env.obs(env_state)
        if size < p["learning_starts"]:
            a = jax.random.uniform(ka, (n, env.act_dim), minval=-1.0, maxval=1.0)   # random actions first
        else:
            a = agent.act(state["actor"], obs, ka)                                  # a ~ pi_theta(.|s), all n at once
        env_state2, r, d = env_step(env_state, a)
        buffer = buffer_add(buffer, ptr, obs, a, r, env.obs(env_state2), d)         # n transitions
        ptr, size = (ptr + n) % capacity, min(size + n, capacity)
        ep_ret = ep_ret + r
        if bool(jnp.any(d)):
            done_returns += list(np.asarray(ep_ret[d]))
            ep_ret = jnp.where(d, 0.0, ep_ret)
            env_state = jnp.where(d[:, None], env_reset(kr, n), env_state2)       # auto-reset
        else:
            env_state = env_state2
        if size >= p["learning_starts"]:
            state, info = train(state, buffer, size, ku)
        if (it + 1) * n >= next_log:
            next_log += log_every
            _, _, ev_return = rollout(env, policy(state["actor"]))
            log["steps"].append((it + 1) * n)
            log["time"].append(time.time() - t0)
            log["train_return"].append(float(np.mean(done_returns[-100:])) if done_returns else np.nan)
            log["eval_return"].append(ev_return)
            extra = f"alpha {float(info['alpha']):.4f}" if size >= p["learning_starts"] else "random actions"
            print(f"  steps {(it + 1) * n:>8d}  time {log['time'][-1]:6.1f} s  train return {log['train_return'][-1]:8.2f}"
                  f"  eval return {ev_return:8.2f}  {extra}")
    return log, rollout(env, policy(state["actor"]))


def train_ppo(env, seed, steps=None):
    """On-policy loop: collect T steps in all environments, update, discard. Same log as train_preset."""
    p = PRESETS["ppo"]
    n, steps = p["n_envs"], steps or p["steps"]
    agent = PPO(PPOConfig(obs_dim=env.obs_dim, act_dim=env.act_dim, **p["cfg"]), env)
    T = agent.cfg.horizon
    policy = lambda params: (lambda obs: agent.act(params, obs, jax.random.PRNGKey(0), deterministic=True))

    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    state = agent.init(k1)
    env_state = jax.jit(env.reset, static_argnums=1)(k2, n)
    ep_ret, done_returns = np.zeros(n), []
    log = {"steps": [], "time": [], "train_return": [], "eval_return": []}
    iters = max(steps // (n * T), 1)
    log_every = max(iters // 40, 1)
    t0 = time.time()
    print(f"\nppo: {n} environments, {T} steps each per iteration, {agent.cfg.epochs} epochs x "
          f"{agent.cfg.minibatches} minibatches, {iters * n * T} steps")

    for it in range(iters):
        key, kc, ku = jax.random.split(key, 3)
        env_state, traj, last_v = agent.collect(state["params"], env_state, kc)      # collect
        state, info = agent.update(state, traj, last_v, ku)                          # evaluate + improve
        r, d = np.asarray(traj["r"]), np.asarray(traj["d"]) > 0.5
        for k in range(T):                                                            # episode returns, for the log
            ep_ret += r[k]
            done_returns += list(ep_ret[d[k]])
            ep_ret[d[k]] = 0.0
        if (it + 1) % log_every == 0 or it == iters - 1:
            _, _, ev_return = rollout(env, policy(state["params"]))
            log["steps"].append((it + 1) * n * T)
            log["time"].append(time.time() - t0)
            log["train_return"].append(float(np.mean(done_returns[-100:])) if done_returns else np.nan)
            log["eval_return"].append(ev_return)
            print(f"  steps {(it + 1) * n * T:>8d}  time {log['time'][-1]:6.1f} s  train return {log['train_return'][-1]:8.2f}"
                  f"  eval return {ev_return:8.2f}  std {float(info['std']):.3f}  kl {float(info['approx_kl']):.4f}")
    return log, rollout(env, policy(state["params"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=SYSTEMS, default="landing")
    ap.add_argument("--preset", choices=GROUPS, default="all")
    ap.add_argument("--steps", type=int, default=None, help="environment steps (default: from the preset)")
    ap.add_argument("--convex", action="store_true", help="landing only: |u| <= rho2 instead of rho1 <= |u| <= rho2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_show", action="store_true", help="save the figure, do not open a window")
    args = ap.parse_args()

    system = Landing1D(nonconvex=not args.convex) if args.system == "landing" else SYSTEMS[args.system]()
    env = SystemEnv(system)
    results = {name: (train_ppo(env, args.seed, args.steps) if name == "ppo" else
                      train_preset(name, env, args.seed, args.steps)) for name in GROUPS[args.preset]}
    finals = {name: res[1] for name, res in results.items()}
    if getattr(system, "lqr_baseline", True):
        finals["lqr"] = rollout(env, lqr_policy(env))

    print()
    for name, (xs, us, ret) in finals.items():
        fuel = np.sum(np.abs(us)) * system.dt
        print(f"{name:8s} return {ret:8.2f}  sum |u| dt {fuel:6.2f}  final x {np.array2string(xs[-1], precision=3)}")
    if hasattr(system, "note"):
        print(system.note)

    # plot: top row: return vs steps, return vs time, controls. Bottom row: system.render for each method.
    fig = plt.figure(figsize=(5 * max(3, len(finals)), 9))
    cols = max(3, len(finals))
    ax_steps, ax_time, ax_u = (fig.add_subplot(2, cols, i + 1) for i in range(3))
    for name, (log, _) in results.items():
        ax_steps.plot(log["steps"], log["eval_return"], label=name)
        ax_time.plot(log["time"], log["eval_return"], label=name)
    if "lqr" in finals:
        for ax in (ax_steps, ax_time):
            ax.axhline(finals["lqr"][2], color="k", ls="--", label="lqr")
    ax_steps.set_xscale("log")
    for ax in (ax_steps, ax_time):
        ax.set_yscale("symlog", linthresh=10.0)     # linear in [-10, 10], log outside: shows both -1e6 and -50
    ax_steps.set_xlabel("environment steps")
    ax_time.set_xlabel("wall-clock time [s]")
    for ax in (ax_steps, ax_time):
        ax.set_ylabel("return from x0")
        ax.legend()
    for name, (_, us, _) in finals.items():
        t = system.dt * np.arange(len(us))
        for j in range(system.m):
            ax_u.step(t, us[:, j], where="post", label=f"{name}: u{j}")
    ax_u.set_xlabel("time [s]")
    ax_u.set_title("controls from x0")
    ax_u.legend(fontsize="small")
    for i, (name, (xs, _, ret)) in enumerate(finals.items()):
        ax = fig.add_subplot(2, cols, cols + i + 1, projection=system.projection)
        system.render(ax, xs)
        ax.set_title(f"{name}: return {ret:.2f}")
    fig.tight_layout()
    out = Path(__file__).parent / "outs"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d_%H%M%S}_{args.system}_{args.preset}.png"
    fig.savefig(path)
    print(f"saved {path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
