"""Soft Actor-Critic in JAX, with the switches that turn it into FastSAC (Lecture 12 slides).

One algorithm, two presets (see run.py):

| switch           | SAC        | FastSAC                          |
|------------------|------------|----------------------------------|
| n_envs           | 1          | 1000s (all stepped at once)      |
| batch            | 256        | 4096                             |
| twin             | "min"      | "mean"                           |
| distributional   | False      | True (C51: 51 atoms, cross-entropy) |
| layernorm        | False      | True                             |

Notation (same as the slides):
    actor     pi_theta(a|s) = N(a | mu_theta(s), diag(sigma_theta(s)^2)), then a = tanh(.)
    critics   Q_{w_1}, Q_{w_2};  target critics Q_{wbar_1}, Q_{wbar_2} (slow copies, used only in y)
    soft target  y = r + gamma (1 - d) (agg_j Q_{wbar_j}(s', a') - alpha log pi_theta(a'|s')),  a' ~ pi_theta(.|s')
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

tree_map = jax.tree_util.tree_map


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
    twin: str = "min"               # how to combine the two critics: "min" (SAC) or "mean" (FastSAC)
    gamma: float = 0.99             # discount
    tau: float = 0.005              # target update: wbar <- tau w + (1 - tau) wbar
    lr: float = 3e-4                # step size eta (Adam)
    beta2: float = 0.999            # Adam beta2
    weight_decay: float = 0.0       # AdamW weight decay
    alpha0: float = 0.1             # initial temperature
    target_entropy: float = -1.0    # alpha is tuned so that E[-log pi] is near this value
    log_std_min: float = -5.0
    log_std_max: float = 2.0        # FastSAC: 0.0 (max pre-tanh std = 1)


# ---------------------------------------------------------------- networks

def mlp_init(key, sizes, layernorm):
    """sizes = [in, h, h, out]. Returns a list of layers {W (m, n), b (n,) [, g (n,), beta (n,)]}."""
    layers = []
    for i, (k, m, n) in enumerate(zip(jax.random.split(key, len(sizes) - 1), sizes[:-1], sizes[1:])):
        lim = 1.0 / jnp.sqrt(m)
        layer = {"W": jax.random.uniform(k, (m, n), minval=-lim, maxval=lim), "b": jnp.zeros(n)}
        if layernorm and i < len(sizes) - 2:                          # hidden layers only
            layer["g"], layer["beta"] = jnp.ones(n), jnp.zeros(n)
        layers.append(layer)
    return layers


def mlp_apply(layers, x):
    """x: (B, in) -> (B, out). Hidden layers: linear, [layer norm], ReLU."""
    for i, layer in enumerate(layers):
        x = x @ layer["W"] + layer["b"]
        if i < len(layers) - 1:
            if "g" in layer:                                           # LN(h) = g (h - mean) / std + beta
                mu = jnp.mean(x, axis=-1, keepdims=True)
                var = jnp.var(x, axis=-1, keepdims=True)
                x = layer["g"] * (x - mu) / jnp.sqrt(var + 1e-5) + layer["beta"]
            x = jax.nn.relu(x)
    return x


# ---------------------------------------------------------------- Adam

def adam_init(params):
    return {"m": tree_map(jnp.zeros_like, params), "v": tree_map(jnp.zeros_like, params), "t": jnp.zeros(())}


def adam_step(params, grads, opt, lr, beta2, weight_decay, beta1=0.9, eps=1e-8):
    """One AdamW step. Returns (new params, new optimizer state)."""
    t = opt["t"] + 1
    m = tree_map(lambda m, g: beta1 * m + (1 - beta1) * g, opt["m"], grads)
    v = tree_map(lambda v, g: beta2 * v + (1 - beta2) * g * g, opt["v"], grads)
    step = lambda p, m, v: p - lr * ((m / (1 - beta1 ** t)) / (jnp.sqrt(v / (1 - beta2 ** t)) + eps) + weight_decay * p)
    return tree_map(step, params, m, v), {"m": m, "v": v, "t": t}


# ---------------------------------------------------------------- agent

class SAC:
    def __init__(self, cfg: SACConfig):
        self.cfg = cfg
        self.z = jnp.linspace(cfg.v_min, cfg.v_max, cfg.n_atoms)       # (A,) C51 atoms
        self.dz = (cfg.v_max - cfg.v_min) / (cfg.n_atoms - 1)
        self.update = jax.jit(self._update)
        self.act = jax.jit(self._act, static_argnames="deterministic")

    def init(self, key):
        """-> train state: actor, critics, target critics, log alpha, and their optimizer states."""
        c = self.cfg
        out = c.n_atoms if c.distributional else 1
        ka, k1, k2 = jax.random.split(key, 3)
        actor = mlp_init(ka, [c.obs_dim, c.hidden, c.hidden, 2 * c.act_dim], c.layernorm)
        critic = [mlp_init(k, [c.obs_dim + c.act_dim, c.hidden, c.hidden, out], c.layernorm) for k in (k1, k2)]
        log_alpha = jnp.log(jnp.asarray(c.alpha0, dtype=jnp.float32))
        return {"actor": actor, "critic": critic, "target": tree_map(jnp.copy, critic), "log_alpha": log_alpha,
                "opt_actor": adam_init(actor), "opt_critic": adam_init(critic), "opt_alpha": adam_init(log_alpha)}

    # --- actor
    def sample(self, actor, obs, key):
        """Reparameterization. obs (B, obs_dim) -> a (B, act_dim) in [-1, 1], log pi(a|s) (B,)."""
        out = mlp_apply(actor, obs)
        mu, log_std = jnp.split(out, 2, axis=-1)
        log_std = jnp.clip(log_std, self.cfg.log_std_min, self.cfg.log_std_max)
        eps = jax.random.normal(key, mu.shape)
        u = mu + jnp.exp(log_std) * eps                                 # sample of N(mu, sigma^2), differentiable in theta
        a = jnp.tanh(u)
        log_pi = jnp.sum(-0.5 * eps ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)   # log N(u | mu, sigma^2)
                         - jnp.log(1 - a ** 2 + 1e-6), axis=-1)                    # tanh correction
        return a, log_pi

    def _act(self, actor, obs, key, deterministic=False):
        if deterministic:
            mu, _ = jnp.split(mlp_apply(actor, obs), 2, axis=-1)
            return jnp.tanh(mu)
        return self.sample(actor, obs, key)[0]

    # --- critics
    def critic_out(self, critic, obs, a):
        """-> (2, B, out): logits over atoms (C51) or Q values (scalar)."""
        x = jnp.concatenate([obs, a], axis=-1)
        return jnp.stack([mlp_apply(p, x) for p in critic])

    def q_values(self, out):
        """(2, B, out) -> Q: (2, B)."""
        if self.cfg.distributional:
            return jnp.sum(jax.nn.softmax(out, axis=-1) * self.z, axis=-1)   # Q = sum_i p_i z_i
        return out[..., 0]

    def combine(self, q):
        """Twin critics: (2, B) -> (B,)."""
        return jnp.min(q, axis=0) if self.cfg.twin == "min" else jnp.mean(q, axis=0)

    def project(self, p, r, d, log_pi_next, alpha):
        """C51 target. p (B, A): next-state distribution on the atoms z.
        Move each atom to r + gamma (1 - d) (z_i - alpha log pi'), then split its mass between the two nearest atoms.
        -> target distribution m (B, A)."""
        c = self.cfg
        tz = r[:, None] + c.gamma * (1 - d[:, None]) * (self.z[None, :] - alpha * log_pi_next[:, None])   # (B, A)
        b = (jnp.clip(tz, c.v_min, c.v_max) - c.v_min) / self.dz                                         # (B, A) atom index, fractional
        w = jnp.clip(1 - jnp.abs(b[:, :, None] - jnp.arange(c.n_atoms)[None, None, :]), 0, 1)           # (B, A_from, A_to)
        return jnp.einsum("bj,bji->bi", p, w)

    # --- losses
    def critic_loss(self, critic, target, actor, log_alpha, batch, key):
        """Evaluate: fit Q_{w_j}(s, a) to the soft target y (y uses the target critics and is held constant)."""
        s, a, r, s2, d = batch
        alpha = jnp.exp(log_alpha)
        a2, log_pi2 = self.sample(actor, s2, key)                       # a' ~ pi_theta(.|s')
        out_t = self.critic_out(target, s2, a2)                         # (2, B, out), target critics
        out = self.critic_out(critic, s, a)                             # (2, B, out), trained critics
        if self.cfg.distributional:
            p_t = jax.nn.softmax(out_t, axis=-1)                        # (2, B, A)
            if self.cfg.twin == "min":                                  # distribution of the critic with smaller Q
                q_t = jnp.sum(p_t * self.z, axis=-1)
                p_next = jnp.where((q_t[0] <= q_t[1])[:, None], p_t[0], p_t[1])
            else:
                p_next = jnp.mean(p_t, axis=0)
            m = jax.lax.stop_gradient(self.project(p_next, r, d, log_pi2, alpha))       # (B, A)
            ce = -jnp.sum(m[None] * jax.nn.log_softmax(out, axis=-1), axis=-1)       # (2, B) cross-entropy
            return jnp.mean(jnp.sum(ce, axis=0))
        q_next = self.combine(self.q_values(out_t))                     # (B,)
        y = jax.lax.stop_gradient(r + self.cfg.gamma * (1 - d) * (q_next - alpha * log_pi2))
        return jnp.mean(jnp.sum((out[..., 0] - y[None]) ** 2, axis=0))

    def actor_loss(self, actor, critic, log_alpha, s, key):
        """Improve: maximize agg_j Q_{w_j}(s, a~) - alpha log pi(a~|s), a~ reparameterized. (Loss = minus that.)"""
        a, log_pi = self.sample(actor, s, key)
        q = self.combine(self.q_values(self.critic_out(critic, s, a)))
        return jnp.mean(jnp.exp(log_alpha) * log_pi - q), log_pi

    def alpha_loss(self, log_alpha, log_pi):
        """Temperature: increase alpha if the entropy -log pi is below the target, decrease it if above."""
        return -jnp.mean(log_alpha * jax.lax.stop_gradient(log_pi + self.cfg.target_entropy))

    # --- one SAC update
    def _update(self, state, batch, key):
        c = self.cfg
        k1, k2 = jax.random.split(key)
        lc, gc = jax.value_and_grad(self.critic_loss)(state["critic"], state["target"], state["actor"],
                                                      state["log_alpha"], batch, k1)
        critic, opt_c = adam_step(state["critic"], gc, state["opt_critic"], c.lr, c.beta2, c.weight_decay)
        (la, log_pi), ga = jax.value_and_grad(self.actor_loss, has_aux=True)(state["actor"], critic,
                                                                             state["log_alpha"], batch[0], k2)
        actor, opt_a = adam_step(state["actor"], ga, state["opt_actor"], c.lr, c.beta2, c.weight_decay)
        gl = jax.grad(self.alpha_loss)(state["log_alpha"], log_pi)
        log_alpha, opt_l = adam_step(state["log_alpha"], gl, state["opt_alpha"], c.lr, c.beta2, 0.0)
        target = tree_map(lambda wbar, w: c.tau * w + (1 - c.tau) * wbar, state["target"], critic)
        new = {"actor": actor, "critic": critic, "target": target, "log_alpha": log_alpha,
               "opt_actor": opt_a, "opt_critic": opt_c, "opt_alpha": opt_l}
        info = {"critic_loss": lc, "actor_loss": la, "alpha": jnp.exp(log_alpha), "entropy": -jnp.mean(log_pi)}
        return new, info


# ---------------------------------------------------------------- replay buffer

def buffer_init(capacity, obs_dim, act_dim):
    return {"s": jnp.zeros((capacity, obs_dim)), "a": jnp.zeros((capacity, act_dim)), "r": jnp.zeros(capacity),
            "s2": jnp.zeros((capacity, obs_dim)), "d": jnp.zeros(capacity)}


@partial(jax.jit, donate_argnums=0)   # reuse the buffer memory, do not copy it
def buffer_add(buffer, ptr, s, a, r, s2, d):
    """Write n transitions at rows ptr, ptr+1, ... (wrapping around). s (n, obs_dim), a (n, act_dim), r, d (n,)."""
    capacity = buffer["r"].shape[0]
    idx = (ptr + jnp.arange(r.shape[0])) % capacity
    new = {"s": s, "a": a, "r": r, "s2": s2, "d": d.astype(jnp.float32)}
    return tree_map(lambda x, y: x.at[idx].set(y), buffer, new)


def buffer_sample(buffer, size, key, batch):
    """-> (s, a, r, s2, d), batch rows chosen uniformly among the first `size` rows."""
    idx = jax.random.randint(key, (batch,), 0, size)
    return tuple(buffer[k][idx] for k in ("s", "a", "r", "s2", "d"))
