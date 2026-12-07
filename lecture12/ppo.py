"""Proximal Policy Optimization in JAX (Lecture 12 slides). Uses the networks and Adam from sac.py.

PPO is conservative policy iteration, on-policy:
    collect    run pi_old = pi_theta for T steps in N environments (all at once)          (B = N)
    evaluate   GAE:  delta_k = r_k + gamma (1 - d_k) V_w(s_{k+1}) - V_w(s_k)
                     A_k = delta_k + gamma lambda (1 - d_k) A_{k+1},   target Vhat_k = A_k + V_w(s_k)
    improve    K epochs of minibatch steps on
                     L(theta) = E[ min(rho A, clip(rho, 1 - eps, 1 + eps) A) ],   rho = pi_theta(a|s) / pi_old(a|s)
               and the critic loss (V_w(s_k) - Vhat_k)^2. Then discard the data.

Actor: pi_theta(u|s) = N(u | mu_theta(s), diag(sigma^2)), with sigma a learned vector (not a function of s).
The environment gets a = clip(u, -1, 1). No reparameterization: the gradient of rho is the score function.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from sac import adam_init, adam_step, mlp_apply, mlp_init

tree_map = jax.tree_util.tree_map


@dataclass(frozen=True)
class PPOConfig:
    obs_dim: int
    act_dim: int
    hidden: int = 256          # width of the 2 hidden layers
    horizon: int = 32          # T: steps per environment per iteration
    epochs: int = 5            # K: passes over the data per iteration
    minibatches: int = 8       # minibatches per epoch
    gamma: float = 0.99        # discount
    gae_lambda: float = 0.95   # GAE lambda: 0 = TD, 1 = Monte Carlo
    clip: float = 0.2          # epsilon
    vf_coef: float = 0.5       # weight of the critic loss
    ent_coef: float = 0.0      # weight of the entropy bonus
    lr: float = 3e-4           # step size eta (Adam)
    max_grad_norm: float = 0.5
    log_std0: float = 0.0      # initial log sigma


def clip_by_global_norm(grads, max_norm):
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)))
    return tree_map(lambda g: g * jnp.minimum(1.0, max_norm / (norm + 1e-8)), grads)


class PPO:
    def __init__(self, cfg: PPOConfig, env):
        self.cfg, self.env = cfg, env
        self.collect = jax.jit(self._collect)
        self.update = jax.jit(self._update)
        self.act = jax.jit(self._act, static_argnames="deterministic")

    def init(self, key):
        """-> train state: params (actor mu, log sigma, critic V) and the Adam state."""
        c = self.cfg
        ka, kv = jax.random.split(key)
        actor = mlp_init(ka, [c.obs_dim, c.hidden, c.hidden, c.act_dim], False)
        actor[-1]["W"] = 0.01 * actor[-1]["W"]                              # start near mu = 0
        critic = mlp_init(kv, [c.obs_dim, c.hidden, c.hidden, 1], False)
        params = {"actor": actor, "log_std": jnp.full(c.act_dim, c.log_std0, dtype=jnp.float32), "critic": critic}
        return {"params": params, "opt": adam_init(params)}

    # --- policy and value
    def log_prob(self, params, obs, u):
        """log N(u | mu_theta(s), diag(sigma^2)). obs (B, obs_dim), u (B, m) -> (B,)."""
        mu, log_std = mlp_apply(params["actor"], obs), params["log_std"]
        return jnp.sum(-0.5 * ((u - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)

    def value(self, params, obs):
        """V_w(s): (B, obs_dim) -> (B,)."""
        return mlp_apply(params["critic"], obs)[:, 0]

    def _act(self, params, obs, key, deterministic=False):
        """-> u (B, m): a sample of pi_theta, or mu clipped to [-1, 1] if deterministic."""
        mu = mlp_apply(params["actor"], obs)
        if deterministic:
            return jnp.clip(mu, -1.0, 1.0)
        return mu + jnp.exp(params["log_std"]) * jax.random.normal(key, mu.shape)

    # --- collect
    def _collect(self, params, env_state, key):
        """Run pi_theta for T steps in all B environments, with auto-reset.
        -> new env state, trajectory {obs (T, B, obs_dim), u (T, B, m), logp, v, r, d (T, B)}, V(s_T) (B,)."""
        def body(env_state, k):
            k1, k2 = jax.random.split(k)
            obs = self.env.obs(env_state)
            u = self._act(params, obs, k1)
            env_state2, r, d = self.env.step(env_state, jnp.clip(u, -1.0, 1.0))
            env_state2 = jnp.where(d[:, None], self.env.reset(k2, obs.shape[0]), env_state2)
            out = {"obs": obs, "u": u, "logp": self.log_prob(params, obs, u), "v": self.value(params, obs),
                   "r": r, "d": d.astype(jnp.float32)}
            return env_state2, out
        env_state, traj = jax.lax.scan(body, env_state, jax.random.split(key, self.cfg.horizon))
        return env_state, traj, self.value(params, self.env.obs(env_state))

    # --- evaluate
    def gae(self, traj, last_v):
        """-> advantages A (T, B), value targets Vhat = A + V (T, B). (1 - d) stops at the end of each episode."""
        c = self.cfg
        v_next = jnp.concatenate([traj["v"][1:], last_v[None]], axis=0)              # V(s_{k+1})
        delta = traj["r"] + c.gamma * (1 - traj["d"]) * v_next - traj["v"]

        def body(a_next, x):
            delta_k, d_k = x
            a = delta_k + c.gamma * c.gae_lambda * (1 - d_k) * a_next
            return a, a
        _, adv = jax.lax.scan(body, jnp.zeros_like(last_v), (delta, traj["d"]), reverse=True)
        return adv, adv + traj["v"]

    # --- improve
    def loss(self, params, mb):
        c = self.cfg
        logp = self.log_prob(params, mb["obs"], mb["u"])
        rho = jnp.exp(logp - mb["logp"])                                                # pi_theta / pi_old
        A = (mb["adv"] - jnp.mean(mb["adv"])) / (jnp.std(mb["adv"]) + 1e-8)           # normalized advantage
        l_clip = jnp.mean(jnp.minimum(rho * A, jnp.clip(rho, 1 - c.clip, 1 + c.clip) * A))
        l_v = jnp.mean((self.value(params, mb["obs"]) - mb["target"]) ** 2)
        entropy = jnp.sum(params["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        info = {"clip_objective": l_clip, "value_loss": l_v, "approx_kl": jnp.mean(mb["logp"] - logp),
                "std": jnp.mean(jnp.exp(params["log_std"]))}
        return -l_clip + c.vf_coef * l_v - c.ent_coef * entropy, info                # minimize: ascent on L^CLIP

    def _update(self, state, traj, last_v, key):
        """GAE, then K epochs of minibatch Adam steps on the same data."""
        c = self.cfg
        adv, target = self.gae(traj, last_v)
        data = {"obs": traj["obs"], "u": traj["u"], "logp": traj["logp"], "adv": adv, "target": target}
        data = tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), data)                 # (T B, ...)
        n = data["adv"].shape[0]
        size = n // c.minibatches

        def epoch(st, k):
            idx = jax.random.permutation(k, n)[: size * c.minibatches].reshape(c.minibatches, size)

            def minibatch(st, i):
                mb = tree_map(lambda x: x[i], data)
                (_, info), g = jax.value_and_grad(self.loss, has_aux=True)(st["params"], mb)
                params, opt = adam_step(st["params"], clip_by_global_norm(g, c.max_grad_norm), st["opt"],
                                        c.lr, 0.999, 0.0)
                return {"params": params, "opt": opt}, info
            return jax.lax.scan(minibatch, st, idx)

        state, infos = jax.lax.scan(epoch, state, jax.random.split(key, c.epochs))
        return state, tree_map(lambda x: x[-1, -1], infos)
