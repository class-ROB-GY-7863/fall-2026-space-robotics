"""Shared code for SAC and PPO (given): networks, Adam, the gradient steps on the slides, the replay buffer.

The slides write gradient steps as
    w     <- w     - eta grad loss         (descend)
    theta <- theta + eta grad objective    (ascend)
Here eta grad is one Adam step. You write only the loss or the objective; `descend` and `ascend` do the step.
"""

from functools import partial

import jax
import jax.numpy as jnp

tree_map = jax.tree_util.tree_map


# ---------------------------------------------------------------- networks

def mlp_init(key, sizes, layernorm=False):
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


# ---------------------------------------------------------------- gradient steps

def adam_init(params):
    return {"m": tree_map(jnp.zeros_like, params), "v": tree_map(jnp.zeros_like, params), "t": jnp.zeros(())}


def adam_step(params, grads, opt, lr, beta2=0.999, weight_decay=0.0, beta1=0.9, eps=1e-8):
    """One AdamW step. Returns (new params, new optimizer state)."""
    t = opt["t"] + 1
    m = tree_map(lambda m, g: beta1 * m + (1 - beta1) * g, opt["m"], grads)
    v = tree_map(lambda v, g: beta2 * v + (1 - beta2) * g * g, opt["v"], grads)
    step = lambda p, m, v: p - lr * ((m / (1 - beta1 ** t)) / (jnp.sqrt(v / (1 - beta2 ** t)) + eps) + weight_decay * p)
    return tree_map(step, params, m, v), {"m": m, "v": v, "t": t}


def clip_by_global_norm(grads, max_norm):
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)))
    return tree_map(lambda g: g * jnp.minimum(1.0, max_norm / (norm + 1e-8)), grads)


def descend(params, opt, loss_fn, *args, lr, beta2=0.999, weight_decay=0.0, max_grad_norm=None, has_aux=False):
    """params <- params - eta grad loss_fn(params, *args).  Returns (params, opt, loss, aux)."""
    out, grads = jax.value_and_grad(loss_fn, has_aux=has_aux)(params, *args)
    value, aux = out if has_aux else (out, None)
    if max_grad_norm is not None:
        grads = clip_by_global_norm(grads, max_grad_norm)
    params, opt = adam_step(params, grads, opt, lr, beta2, weight_decay)
    return params, opt, value, aux


def ascend(params, opt, objective_fn, *args, has_aux=False, **kw):
    """params <- params + eta grad objective_fn(params, *args).  Returns (params, opt, objective, aux)."""
    if has_aux:
        neg = lambda p, *a: (lambda o: (-o[0], o[1]))(objective_fn(p, *a))
    else:
        neg = lambda p, *a: -objective_fn(p, *a)
    params, opt, value, aux = descend(params, opt, neg, *args, has_aux=has_aux, **kw)
    return params, opt, -value, aux


# ---------------------------------------------------------------- replay buffer (SAC)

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
