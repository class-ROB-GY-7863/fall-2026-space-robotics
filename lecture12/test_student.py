"""Quick checks for the TODO functions. Run before training:  uv run python test_student.py

Each test prints PASS, FAIL (with the reason), or TODO (not written yet).
"""

import traceback

import jax
import jax.numpy as jnp
import numpy as np

from ppo import PPO, PPOConfig
from sac import SAC, SACConfig

jax.config.update("jax_enable_x64", True)   # exact comparisons
B, OBS, M = 6, 3, 2
rng = np.random.default_rng(0)


def close(a, b, tol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=tol)


def grad_norm(tree):
    return float(sum(np.sum(np.abs(np.asarray(g))) for g in jax.tree_util.tree_leaves(tree)))


def make_sac(twin="min"):
    agent = SAC(SACConfig(obs_dim=OBS, act_dim=M, hidden=16, twin=twin))
    state = agent.init(jax.random.PRNGKey(1))
    # make the target critics different from the critics, so the tests can tell them apart
    state["target"] = jax.tree_util.tree_map(lambda w: w + 0.1, state["target"])
    return agent, state


# ---------------------------------------------------------------- SAC

def test_reparameterize():
    agent, state = make_sac()
    s, key = jnp.asarray(rng.standard_normal((B, OBS))), jax.random.PRNGKey(2)
    a, log_pi = agent.reparameterize(state["actor"], s, key)
    assert a.shape == (B, M), f"a~ must have shape (B, m) = {(B, M)}, not {a.shape}"
    assert log_pi.shape == (B,), f"log pi must have shape (B,) = {(B,)}, not {log_pi.shape}"
    assert np.all(np.abs(np.asarray(a)) < 1), "a~ must be in (-1, 1): apply tanh"
    mu, log_std = agent.mu_log_std(state["actor"], s)
    u = jnp.arctanh(a)
    expected = jnp.sum(-0.5 * ((u - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)
                       - jnp.log(1 - a ** 2 + 1e-6), axis=-1)
    assert close(log_pi, expected, 1e-4), "log pi is not log N(u | mu, sigma^2) - log(1 - tanh(u)^2 + 1e-6), summed over m"
    g = jax.grad(lambda actor: jnp.sum(agent.reparameterize(actor, s, key)[0]))(state["actor"])
    assert grad_norm(g) > 0, "a~ does not depend on theta: write a~ = tanh(mu + sigma eps), not a sample of a fixed number"


def test_soft_target():
    for twin in ("min", "mean"):
        agent, state = make_sac(twin)
        r, d = jnp.asarray(-rng.uniform(0, 1, B)), jnp.asarray((rng.uniform(size=B) < 0.3).astype(float))
        s2, key = jnp.asarray(rng.standard_normal((B, OBS))), jax.random.PRNGKey(3)
        y = agent.soft_target(state, r, s2, d, key)
        assert y.shape == (B,), f"y must have shape (B,) = {(B,)}, not {y.shape}"
        a2, log_pi2 = agent.reparameterize(state["actor"], s2, key)
        alpha, gamma = jnp.exp(state["log_alpha"]), agent.cfg.gamma
        q_target = agent.agg(agent.q_values(agent.critic_out(state["target"], s2, a2)))
        q_critic = agent.agg(agent.q_values(agent.critic_out(state["critic"], s2, a2)))
        expected = r + gamma * (1 - d) * (q_target - alpha * log_pi2)
        if close(y, r + gamma * (1 - d) * (q_critic - alpha * log_pi2)):
            raise AssertionError("y uses the critics state['critic']: use the target critics state['target']")
        assert close(y, expected), f"y is not r + gamma (1 - d) (agg_j Q_wbar_j(s', a') - alpha log pi(a'|s')) (twin = {twin})"
        assert close(y[d > 0.5], r[d > 0.5]), "y must be r when d = 1"


def test_improve_objective():
    agent, state = make_sac()
    s, key = jnp.asarray(rng.standard_normal((B, OBS))), jax.random.PRNGKey(4)
    out = agent.improve_objective(state["actor"], state["critic"], state["log_alpha"], s, key)
    assert isinstance(out, tuple) and len(out) == 2, "return (objective, log_pi)"
    objective, log_pi = out
    assert jnp.ndim(objective) == 0, "the objective must be a scalar (mean over the batch)"
    a, lp = agent.reparameterize(state["actor"], s, key)
    q = agent.agg(agent.q_values(agent.critic_out(state["critic"], s, a)))
    assert close(log_pi, lp), "return the log pi from reparameterize"
    assert close(objective, jnp.mean(q - jnp.exp(state["log_alpha"]) * lp)), \
        "objective is not mean(agg_j Q_wj(s, a~) - alpha log pi(a~|s)): check the sign and that you use the critics (not targets)"
    g = jax.grad(lambda actor: agent.improve_objective(actor, state["critic"], state["log_alpha"], s, key)[0])(state["actor"])
    assert grad_norm(g) > 0, "the objective does not depend on theta"


# ---------------------------------------------------------------- PPO

def test_gae():
    agent = PPO(PPOConfig(obs_dim=OBS, act_dim=M), env=None)
    T, gamma, lam = 7, agent.cfg.gamma, agent.cfg.gae_lambda
    traj = {"r": jnp.asarray(rng.standard_normal((T, B))), "v": jnp.asarray(rng.standard_normal((T, B))),
            "d": jnp.asarray((rng.uniform(size=(T, B)) < 0.2).astype(float))}
    last_v = jnp.asarray(rng.standard_normal(B))
    A, V_hat = agent.gae(traj, last_v)
    assert A.shape == (T, B) and V_hat.shape == (T, B), f"A and Vhat must have shape (T, B) = {(T, B)}"
    r, v, d = (np.asarray(traj[k]) for k in ("r", "v", "d"))
    expected, a_next = np.zeros((T, B)), np.zeros(B)
    for k in reversed(range(T)):
        v_next = np.asarray(last_v) if k == T - 1 else v[k + 1]
        delta = r[k] + gamma * (1 - d[k]) * v_next - v[k]
        a_next = delta + gamma * lam * (1 - d[k]) * a_next
        expected[k] = a_next
    assert close(A[-1], r[-1] + gamma * (1 - d[-1]) * np.asarray(last_v) - v[-1]), \
        "A_{T-1} must be delta_{T-1}, with V(s_T) = last_v"
    assert close(A, expected), "A is not the GAE recursion A_k = delta_k + gamma lambda (1 - d_k) A_{k+1}"
    assert close(V_hat, expected + v), "Vhat must be A + V"


def test_clip_objective():
    agent = PPO(PPOConfig(obs_dim=OBS, act_dim=M, hidden=16), env=None)
    actor = agent.init(jax.random.PRNGKey(5))["actor"]
    s, u = jnp.asarray(rng.standard_normal((B, OBS))), jnp.asarray(rng.standard_normal((B, M)))
    A = jnp.asarray(rng.standard_normal(B))
    logp = agent.log_prob(actor, s, u)
    L = agent.clip_objective(actor, {"s": s, "u": u, "logp": logp, "A": A})
    assert jnp.ndim(L) == 0, "L^CLIP must be a scalar (mean over the minibatch)"
    assert close(L, jnp.mean(A)), "with pi_theta = pi_old (rho = 1), L^CLIP must be mean(A)"
    shift = jnp.asarray(rng.uniform(-0.8, 0.8, B))            # rho = exp(shift): some inside, some outside the clip
    L = agent.clip_objective(actor, {"s": s, "u": u, "logp": logp - shift, "A": A})
    rho, eps = np.exp(np.asarray(shift)), agent.cfg.clip
    expected = np.mean(np.minimum(rho * np.asarray(A), np.clip(rho, 1 - eps, 1 + eps) * np.asarray(A)))
    assert close(L, expected), "L^CLIP is not mean(min(rho A, clip(rho, 1 - eps, 1 + eps) A)), rho = exp(log pi - log pi_old)"


if __name__ == "__main__":
    for test in (test_reparameterize, test_soft_target, test_improve_objective, test_gae, test_clip_objective):
        name = test.__name__.replace("test_", "")
        try:
            test()
            print(f"PASS  {name}")
        except NotImplementedError:
            print(f"TODO  {name}")
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception:
            print(f"FAIL  {name}: error")
            traceback.print_exc()
