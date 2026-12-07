"""Proximal Policy Optimization in JAX, written in the order of the algorithm on the slide.

Algorithm (slide), one iteration:
    pi_old <- pi_theta, run T steps in N environments                                   collect
    delta_k = r_k + gamma (1 - d_k) V_w(s_{k+1}) - V_w(s_k)
    A_k     = delta_k + gamma lambda (1 - d_k) A_{k+1},   Vhat_k = A_k + V_w(s_k)       gae (evaluate)
    K epochs, each minibatch:
        theta <- theta + eta grad L^CLIP(theta)                                         improve
            L^CLIP = mean_k min(rho_k A_k, clip(rho_k, 1 - eps, 1 + eps) A_k),  rho_k = pi_theta(u_k|s_k) / pi_old(u_k|s_k)
        w     <- w - eta grad (V_w(s_k) - Vhat_k)^2                                     critic
    discard the data

Not on the slide (given): advantage normalization in each minibatch, gradient clipping, the entropy bonus.

Actor: pi_theta(u|s) = N(u | mu_theta(s), diag(sigma^2)), sigma a learned vector (not a function of s).
The environment gets a = clip(u, -1, 1). The gradient of rho is the score function (no reparameterization).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from common import adam_init, ascend, descend, mlp_apply, mlp_init, tree_map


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
    ent_coef: float = 0.0      # weight of the entropy bonus (not on the slide)
    lr: float = 3e-4           # step size eta (Adam)
    max_grad_norm: float = 0.5
    log_std0: float = 0.0      # initial log sigma


class PPO:
    def __init__(self, cfg: PPOConfig, env):
        self.cfg, self.env = cfg, env
        self.ppo_iteration = jax.jit(self._ppo_iteration)
        self.act = jax.jit(self._act, static_argnames="deterministic")

    def init(self, key):
        """-> train state: actor theta = (mu network, log sigma), critic w, and their Adam states."""
        c = self.cfg
        ka, kv = jax.random.split(key)
        mu = mlp_init(ka, [c.obs_dim, c.hidden, c.hidden, c.act_dim])
        mu[-1]["W"] = 0.01 * mu[-1]["W"]                                     # start near mu = 0
        actor = {"mu": mu, "log_std": jnp.full(c.act_dim, c.log_std0, dtype=jnp.float32)}
        critic = mlp_init(kv, [c.obs_dim, c.hidden, c.hidden, 1])
        return {"actor": actor, "critic": critic, "opt_actor": adam_init(actor), "opt_critic": adam_init(critic)}

    # ---------------------------------------------------------------- networks (given)

    def log_prob(self, actor, s, u):
        """log pi_theta(u|s) = log N(u | mu_theta(s), diag(sigma^2)).  s (B, obs_dim), u (B, m) -> (B,)."""
        mu, log_std = mlp_apply(actor["mu"], s), actor["log_std"]
        return jnp.sum(-0.5 * ((u - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)

    def value(self, critic, s):
        """V_w(s): (B, obs_dim) -> (B,)."""
        return mlp_apply(critic, s)[:, 0]

    def _act(self, actor, s, key, deterministic=False):
        """-> u (B, m): a sample of pi_theta, or mu clipped to [-1, 1] if deterministic."""
        mu = mlp_apply(actor["mu"], s)
        if deterministic:
            return jnp.clip(mu, -1.0, 1.0)
        return mu + jnp.exp(actor["log_std"]) * jax.random.normal(key, mu.shape)

    # ---------------------------------------------------------------- algorithm lines

    def collect(self, state, env_state, key):
        """Run pi_old = pi_theta for T steps in all B environments, with auto-reset (given).
        -> new env state, trajectory {s (T, B, obs_dim), u (T, B, m), logp, v, r, d: (T, B)}, V_w(s_T): (B,)."""
        actor, critic = state["actor"], state["critic"]

        def body(env_state, k):
            k1, k2 = jax.random.split(k)
            s = self.env.obs(env_state)
            u = self._act(actor, s, k1)
            env_state2, r, d = self.env.step(env_state, jnp.clip(u, -1.0, 1.0))
            env_state2 = jnp.where(d[:, None], self.env.reset(k2, s.shape[0]), env_state2)
            out = {"s": s, "u": u, "logp": self.log_prob(actor, s, u), "v": self.value(critic, s),
                   "r": r, "d": d.astype(jnp.float32)}
            return env_state2, out
        env_state, traj = jax.lax.scan(body, env_state, jax.random.split(key, self.cfg.horizon))
        return env_state, traj, self.value(critic, self.env.obs(env_state))

    def gae(self, traj, last_v):
        """Evaluate: delta_k = r_k + gamma (1 - d_k) V(s_{k+1}) - V(s_k),
                     A_k = delta_k + gamma lambda (1 - d_k) A_{k+1}  (A_T = 0),   Vhat_k = A_k + V(s_k).

        traj["r"], traj["d"], traj["v"]: (T, B);  last_v = V(s_T): (B,)  ->  A (T, B), Vhat (T, B).
        V(s_{k+1}) is traj["v"][k + 1] for k < T - 1, and last_v for k = T - 1.
        The recursion goes backward in k: a Python loop over k is fine (T is small), or jax.lax.scan(..., reverse=True).
        """
        c = self.cfg
        # TODO: write gae (see the docstring and the slide)
        raise NotImplementedError("gae")

    def clip_objective(self, actor, mb):
        """L^CLIP(theta) = mean_k min(rho_k A_k, clip(rho_k, 1 - eps, 1 + eps) A_k),
                           rho_k = pi_theta(u_k|s_k) / pi_old(u_k|s_k).

        mb: s (M, obs_dim), u (M, m), logp = log pi_old(u|s) (M,), A (M,) (already normalized).  -> scalar.
        Use self.log_prob(actor, ...), and compute rho as exp(log pi_theta - log pi_old). eps = self.cfg.clip.
        """
        # TODO: write clip_objective (see the docstring and the slide)
        raise NotImplementedError("clip_objective")

    def improve(self, state, mb):
        """theta <- theta + eta grad (L^CLIP + ent_coef entropy) (given). Normalizes A first (not on the slide)."""
        c = self.cfg
        mb = {**mb, "A": (mb["A"] - jnp.mean(mb["A"])) / (jnp.std(mb["A"]) + 1e-8)}
        entropy = lambda actor: jnp.sum(actor["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        objective = lambda actor, mb: self.clip_objective(actor, mb) + c.ent_coef * entropy(actor)
        kl = jnp.mean(mb["logp"] - self.log_prob(state["actor"], mb["s"], mb["u"]))      # for the log
        actor, opt, value, _ = ascend(state["actor"], state["opt_actor"], objective, mb,
                                      lr=c.lr, max_grad_norm=c.max_grad_norm)
        return {**state, "actor": actor, "opt_actor": opt}, {"clip_objective": value, "approx_kl": kl}

    def critic(self, state, mb):
        """w <- w - eta grad (V_w(s_k) - Vhat_k)^2 (given)."""
        c = self.cfg
        loss = lambda critic, mb: jnp.mean((self.value(critic, mb["s"]) - mb["V_hat"]) ** 2)
        critic, opt, value, _ = descend(state["critic"], state["opt_critic"], loss, mb,
                                        lr=c.lr, max_grad_norm=c.max_grad_norm)
        return {**state, "critic": critic, "opt_critic": opt}, value

    # ---------------------------------------------------------------- one iteration, in the order of the slide

    def _ppo_iteration(self, state, env_state, key):
        c = self.cfg
        k1, k2 = jax.random.split(key)
        env_state, traj, last_v = self.collect(state, env_state, k1)                 # collect
        A, V_hat = self.gae(traj, last_v)                                             # evaluate
        data = {"s": traj["s"], "u": traj["u"], "logp": traj["logp"], "A": A, "V_hat": V_hat}
        data = tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), data)               # (T B, ...)
        n = data["A"].shape[0]
        size = n // c.minibatches

        def epoch(state, k):                                                          # K epochs
            idx = jax.random.permutation(k, n)[: size * c.minibatches].reshape(c.minibatches, size)

            def minibatch(state, i):
                mb = tree_map(lambda x: x[i], data)
                state, info = self.improve(state, mb)                                 # improve
                state, value_loss = self.critic(state, mb)                            # critic
                return state, {**info, "value_loss": value_loss}
            return jax.lax.scan(minibatch, state, idx)

        state, infos = jax.lax.scan(epoch, state, jax.random.split(k2, c.epochs))
        info = {**tree_map(lambda x: x[-1, -1], infos), "std": jnp.mean(jnp.exp(state["actor"]["log_std"]))}
        return state, env_state, {"r": traj["r"], "d": traj["d"]}, info               # discard the data
