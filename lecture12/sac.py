"""Soft Actor-Critic in JAX, written in the order of the algorithm on the slide. FastSAC = the same code, other settings.

Algorithm (slide), one update on a batch (s, a, r, s', d) from the replay buffer:
    y     = r + gamma (1 - d) (agg_j Q_{wbar_j}(s', a') - alpha log pi_theta(a'|s')),   a' ~ pi_theta(.|s')   soft_target
    w_j   <- w_j - eta grad (Q_{w_j}(s, a) - y)^2                                               evaluate
    a~    = tanh(mu_theta(s) + sigma_theta(s) eps),  eps ~ N(0, I)                               reparameterize
    theta <- theta + eta grad (agg_j Q_{w_j}(s, a~) - alpha log pi_theta(a~|s))                 improve
    wbar  <- tau w + (1 - tau) wbar                                                              slow_copy

    agg_j = min_j (SAC) or mean_j (FastSAC).

Not on the slide (given): the tanh squash and its log pi correction, the temperature tuning (alpha),
and the FastSAC critic (C51 + layer normalization).

| setting          | SAC        | FastSAC                             |
|------------------|------------|-------------------------------------|
| n_envs           | 1          | 512 (all stepped at once)           |
| batch            | 256        | 4096                                |
| twin (agg)       | "min"      | "mean"                              |
| distributional   | False      | True (C51: 51 atoms, cross-entropy) |
| layernorm        | False      | True                                |
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from common import adam_init, ascend, descend, mlp_apply, mlp_init, tree_map


@dataclass(frozen=True)
class SACConfig:
    obs_dim: int
    act_dim: int
    hidden: int = 256               # width of the 2 hidden layers
    layernorm: bool = False         # layer normalization in the hidden layers
    distributional: bool = False    # C51 critic (True) or scalar critic (False)
    n_atoms: int = 51               # C51: number of atoms z_i
    v_min: float = -50.0            # C51: smallest return z_1
    v_max: float = 0.0              # C51: largest return z_51 (all rewards are <= 0 here)
    twin: str = "min"               # agg_j: "min" (SAC) or "mean" (FastSAC)
    gamma: float = 0.99             # discount
    tau: float = 0.005              # slow copy: wbar <- tau w + (1 - tau) wbar
    lr: float = 3e-4                # step size eta (Adam)
    beta2: float = 0.999            # Adam beta2
    weight_decay: float = 0.0       # AdamW weight decay
    alpha0: float = 0.1             # initial temperature
    target_entropy: float = -1.0    # alpha is tuned so that E[-log pi] is near this value
    log_std_min: float = -5.0
    log_std_max: float = 2.0        # FastSAC: 0.0 (max pre-tanh std = 1)


class SAC:
    def __init__(self, cfg: SACConfig):
        self.cfg = cfg
        self.z = jnp.linspace(cfg.v_min, cfg.v_max, cfg.n_atoms)       # (A,) C51 atoms
        self.dz = (cfg.v_max - cfg.v_min) / (cfg.n_atoms - 1)
        self.sac_step = jax.jit(self._sac_step)
        self.act = jax.jit(self._act, static_argnames="deterministic")

    def init(self, key):
        """-> train state: actor theta, critics w_j, target critics wbar_j, log alpha, and their Adam states."""
        c = self.cfg
        out = c.n_atoms if c.distributional else 1
        ka, k1, k2 = jax.random.split(key, 3)
        actor = mlp_init(ka, [c.obs_dim, c.hidden, c.hidden, 2 * c.act_dim], c.layernorm)
        critic = [mlp_init(k, [c.obs_dim + c.act_dim, c.hidden, c.hidden, out], c.layernorm) for k in (k1, k2)]
        log_alpha = jnp.log(jnp.asarray(c.alpha0, dtype=jnp.float32))
        return {"actor": actor, "critic": critic, "target": tree_map(jnp.copy, critic), "log_alpha": log_alpha,
                "opt_actor": adam_init(actor), "opt_critic": adam_init(critic), "opt_alpha": adam_init(log_alpha)}

    # ---------------------------------------------------------------- networks (given)

    def mu_log_std(self, actor, s):
        """pi_theta(.|s) = N(mu_theta(s), diag(sigma_theta(s)^2)).  s (B, obs_dim) -> mu, log sigma: (B, m) each."""
        mu, log_std = jnp.split(mlp_apply(actor, s), 2, axis=-1)
        return mu, jnp.clip(log_std, self.cfg.log_std_min, self.cfg.log_std_max)

    def critic_out(self, critic, s, a):
        """Both critics at (s, a): (2, B, 1) Q values, or (2, B, A) logits over the atoms (C51)."""
        x = jnp.concatenate([s, a], axis=-1)
        return jnp.stack([mlp_apply(p, x) for p in critic])

    def q_values(self, out):
        """critic_out -> Q: (2, B).  C51: Q = sum_i p_i z_i."""
        if self.cfg.distributional:
            return jnp.sum(jax.nn.softmax(out, axis=-1) * self.z, axis=-1)
        return out[..., 0]

    def agg(self, q):
        """agg_j over the two critics: (2, B) -> (B,).  min (SAC) or mean (FastSAC)."""
        return jnp.min(q, axis=0) if self.cfg.twin == "min" else jnp.mean(q, axis=0)

    def _act(self, actor, s, key, deterministic=False):
        if deterministic:
            return jnp.tanh(self.mu_log_std(actor, s)[0])
        return self.reparameterize(actor, s, key)[0]

    # ---------------------------------------------------------------- algorithm lines

    def reparameterize(self, actor, s, key):
        """a~ = tanh(mu_theta(s) + sigma_theta(s) eps),  eps ~ N(0, I).

        s (B, obs_dim) -> a~ (B, m) in (-1, 1), log pi_theta(a~|s) (B,).
        log pi = sum over the m action dimensions of
                 log N(u | mu, sigma^2)  -  log(1 - tanh(u)^2 + 1e-6),     u = mu + sigma eps
        (the second term is the tanh correction).  Use self.mu_log_std and jax.random.normal(key, ...).
        """
        # TODO: write reparameterize (see the docstring and the slide)
        raise NotImplementedError("reparameterize")

    def soft_target(self, state, r, s2, d, key):
        """y = r + gamma (1 - d) (agg_j Q_{wbar_j}(s', a') - alpha log pi_theta(a'|s')),   a' ~ pi_theta(.|s').

        r, d (B,), s2 (B, obs_dim) -> y (B,).  Scalar critic only (C51: soft_target_c51, given).
        Use self.reparameterize(state["actor"], s2, key) for a', the TARGET critics state["target"],
        self.critic_out, self.q_values, self.agg, alpha = jnp.exp(state["log_alpha"]), and self.cfg.gamma.
        """
        # TODO: write soft_target (see the docstring and the slide)
        raise NotImplementedError("soft_target")

    def soft_target_c51(self, state, r, s2, d, key):
        """C51 version of soft_target (given). -> target distribution m (B, A) on the atoms z.
        Move each atom z_i to r + gamma (1 - d) (z_i - alpha log pi(a'|s')), split its probability between
        the two nearest atoms."""
        c = self.cfg
        a2, log_pi2 = self.reparameterize(state["actor"], s2, key)
        p_t = jax.nn.softmax(self.critic_out(state["target"], s2, a2), axis=-1)       # (2, B, A)
        if c.twin == "min":                                                          # critic with smaller Q
            q_t = jnp.sum(p_t * self.z, axis=-1)
            p_next = jnp.where((q_t[0] <= q_t[1])[:, None], p_t[0], p_t[1])
        else:
            p_next = jnp.mean(p_t, axis=0)
        tz = r[:, None] + c.gamma * (1 - d[:, None]) * (self.z[None, :] - jnp.exp(state["log_alpha"]) * log_pi2[:, None])
        b = (jnp.clip(tz, c.v_min, c.v_max) - c.v_min) / self.dz                      # (B, A) atom index, fractional
        w = jnp.clip(1 - jnp.abs(b[:, :, None] - jnp.arange(c.n_atoms)[None, None, :]), 0, 1)   # (B, A_from, A_to)
        return jnp.einsum("bj,bji->bi", p_next, w)

    def evaluate(self, state, s, a, y):
        """w_j <- w_j - eta grad (Q_{w_j}(s, a) - y)^2 for both critics (given).  y is a constant here.
        C51: cross-entropy between the target distribution y (B, A) and the critic distributions."""
        c = self.cfg

        def loss(critic):
            out = self.critic_out(critic, s, a)
            if c.distributional:
                return jnp.mean(jnp.sum(-jnp.sum(y[None] * jax.nn.log_softmax(out, axis=-1), axis=-1), axis=0))
            return jnp.mean(jnp.sum((out[..., 0] - y[None]) ** 2, axis=0))
        critic, opt, value, _ = descend(state["critic"], state["opt_critic"], loss,
                                        lr=c.lr, beta2=c.beta2, weight_decay=c.weight_decay)
        return {**state, "critic": critic, "opt_critic": opt}, value

    def improve_objective(self, actor, critic, log_alpha, s, key):
        """agg_j Q_{w_j}(s, a~) - alpha log pi_theta(a~|s),  a~ from self.reparameterize (mean over the batch).

        -> (objective: scalar, log pi_theta(a~|s): (B,)).  log pi is returned for the temperature tuning.
        `improve` (given) does theta <- theta + eta grad objective.
        """
        # TODO: write improve_objective (see the docstring and the slide)
        raise NotImplementedError("improve_objective")

    def improve(self, state, s, key):
        """theta <- theta + eta grad improve_objective (given)."""
        c = self.cfg
        actor, opt, value, log_pi = ascend(state["actor"], state["opt_actor"], self.improve_objective,
                                           state["critic"], state["log_alpha"], s, key, has_aux=True,
                                           lr=c.lr, beta2=c.beta2, weight_decay=c.weight_decay)
        return {**state, "actor": actor, "opt_actor": opt}, value, log_pi

    def tune_temperature(self, state, log_pi):
        """Not on the slide (given): increase alpha if the entropy -log pi is below the target, else decrease it."""
        loss = lambda log_alpha: -jnp.mean(log_alpha * (log_pi + self.cfg.target_entropy))
        log_alpha, opt, _, _ = descend(state["log_alpha"], state["opt_alpha"], loss, lr=self.cfg.lr)
        return {**state, "log_alpha": log_alpha, "opt_alpha": opt}

    def slow_copy(self, state):
        """wbar <- tau w + (1 - tau) wbar (given)."""
        tau = self.cfg.tau
        return {**state, "target": tree_map(lambda wbar, w: tau * w + (1 - tau) * wbar, state["target"], state["critic"])}

    # ---------------------------------------------------------------- one update, in the order of the slide

    def _sac_step(self, state, batch, key):
        s, a, r, s2, d = batch
        k1, k2 = jax.random.split(key)
        target = self.soft_target_c51 if self.cfg.distributional else self.soft_target
        y = jax.lax.stop_gradient(target(state, r, s2, d, k1))       # soft target (constant)
        state, critic_loss = self.evaluate(state, s, a, y)           # evaluate
        state, objective, log_pi = self.improve(state, s, k2)        # reparameterize + improve
        state = self.tune_temperature(state, log_pi)                 # (not on the slide)
        state = self.slow_copy(state)                                # slow copy
        info = {"critic_loss": critic_loss, "objective": objective, "alpha": jnp.exp(state["log_alpha"]),
                "entropy": -jnp.mean(log_pi)}
        return state, info
