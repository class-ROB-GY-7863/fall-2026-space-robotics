"""Connect the Lecture 3 `System` class to RL.

- Import `System` and the systems from ../lecture3 (Lecture 3 does not change).
- Each system that we use for RL adds a batched JAX dynamics `dynamics_batch`, so that FastSAC can step
  1000s of environments in one call, and `u_max` (actions in [-1, 1]^m are scaled to [-u_max, u_max]).
- `SystemEnv` turns any such system into the batched environment that sac.py uses.

Optional attributes of a system, with the defaults that SystemEnv uses:
    u_max          (m,)   control bound                                   (required)
    x0_std         (n,)   standard deviation of the random initial state  (default: 0)
    obs_scale      (n,)   observation = (x - x_ref) / obs_scale            (default: 1)
    return_min     float  smallest return, for the C51 atoms              (default: -100)
    reward_batch(x, u, x2, done)  -> (B,)                                  (default: -dt (e' Q e + u' R u))
    action_to_u(a)                -> (B, m)                                (default: u_max a)
    lqr_baseline   bool   compare with the Lecture 3 LQR                  (default: True)
    x_max          (n,)   end the episode if |x - x_ref| > x_max          (default: None, no limit)
"""

import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

# --- import from lecture3 without running lecture3/systems/__init__.py (it imports files that are not in git)
def _find_lecture3():
    """The lecture3 folder in this file's folder or in any folder above it."""
    for p in Path(__file__).resolve().parents:
        if (p / "lecture3" / "systems" / "system.py").exists():
            return p / "lecture3"
    raise FileNotFoundError("lecture3 not found: keep this folder inside the course repository")


LECTURE3 = _find_lecture3()
sys.path.insert(0, str(LECTURE3))
if "systems" not in sys.modules:
    _pkg = types.ModuleType("systems")
    _pkg.__path__ = [str(LECTURE3 / "systems")]
    sys.modules["systems"] = _pkg

from controllers.lqr import LQR                       # noqa: E402  (Lecture 3 LQR, used as a baseline)
from systems.double_integrator import DoubleIntegrator  # noqa: E402
from systems.system import System                     # noqa: E402


# ---------------------------------------------------------------- systems

class DoubleIntegratorRL(DoubleIntegrator):
    """Lecture 3 double integrator, x = (px, py, vx, vy), u = (ax, ay), plus what RL needs.
    The reward is the LQR cost, so SAC and LQR optimize the same objective."""

    def __init__(self):
        super().__init__()
        self.u_max = np.array([5.0, 5.0])               # LQR from x0 uses at most 4.6
        self.x0_std = np.array([2.0, 2.0, 1.0, 1.0])
        self.obs_scale = np.array([5.0, 5.0, 2.0, 2.0])
        self.x_max = np.array([10.0, 10.0, 5.0, 5.0])  # leave this box: episode ends (bounded returns)
        self.return_min = -100.0                         # C51 atoms in [-100, 0]: LQR return from x0 is -57
        A, B = self.linearize(self.x0, np.zeros(2))
        self._A, self._B = jnp.asarray(A), jnp.asarray(B)

    def dynamics_batch(self, x, u):
        """x (B, 4), u (B, 2) -> (B, 4)."""
        return x @ self._A.T + u @ self._B.T


class Landing1D(System):
    """1D rocket landing (Lecture 10), x = (r, v), u = thrust per unit mass.

        r_{k+1} = r_k + dt v_k,   v_{k+1} = v_k + dt (u_k - g),   rho1 <= |u_k| <= rho2 (not convex)
        reward = -|u_k| dt - w_crash [r_{k+1} < 0] - w_terminal (r_N^2 + v_N^2) at the last step
    """

    def __init__(self, nonconvex=True):
        self.n, self.m = 2, 1
        self.dt, self.steps = 0.25, 20
        self.grav, self.rho1, self.rho2 = 1.0, 0.5, 2.0
        self.nonconvex = nonconvex
        self.w_terminal, self.w_crash = 2.0, 1.0
        self.x0 = np.array([5.0, 0.0])
        self.x_ref = np.zeros(2)
        self.Q, self.R = np.eye(2), 0.1 * np.eye(1)    # only for LQR in Lecture 3; RL uses reward_batch
        self.C, self.W, self.V = np.eye(2), 1e-6 * np.eye(2), 1e-4 * np.eye(2)
        self.u_max = np.array([self.rho2])
        self.x0_std = np.array([0.5, 0.4])
        self.obs_scale = np.array([6.0, 1.0])
        self.return_min = -50.0
        self.lqr_baseline = False                       # LQR ignores the fuel cost and the thrust set
        self.note = "Lecture 10 convex (lossless) optimum: fuel 5.27 from r0 = 5, v0 = 0"

    def dynamics_batch(self, x, u):
        """x (B, 2), u (B, 1) -> (B, 2)."""
        r, v = x[:, 0], x[:, 1]
        return jnp.stack([r + self.dt * v, v + self.dt * (u[:, 0] - self.grav)], axis=1)

    def dynamics(self, x, u):
        """Lecture 3 interface: one state (2,), one control (1,)."""
        return np.asarray(self.dynamics_batch(jnp.asarray(x)[None], jnp.asarray(u)[None])[0])

    def reference(self, k):
        return self.x_ref, np.array([self.grav])        # hover thrust

    def action_to_u(self, a):
        """a (B, 1) in [-1, 1] -> u (B, 1). Nonconvex: rho1 <= |u| <= rho2."""
        if self.nonconvex:
            return jnp.sign(a) * (self.rho1 + (self.rho2 - self.rho1) * jnp.abs(a))
        return self.rho2 * a

    def reward_batch(self, x, u, x2, done):
        return (-jnp.abs(u[:, 0]) * self.dt
                - self.w_crash * (x2[:, 0] < 0)
                - self.w_terminal * done * (x2[:, 0] ** 2 + x2[:, 1] ** 2))

    def render(self, ax, xs):
        t = self.dt * np.arange(len(xs))
        ax.plot(t, xs[:, 0], "b-", label="height r")
        ax.plot(t, xs[:, 1], "b--", label="speed v")
        ax.axhline(0.0, color="0.5")
        ax.set_xlabel("time [s]")
        ax.legend(fontsize="small")


SYSTEMS = {"landing": Landing1D, "double_integrator": DoubleIntegratorRL}


# ---------------------------------------------------------------- adapter

class SystemEnv:
    """Batched RL environment from a System. All functions act on B environments at the same time.

    state (B, n + 1) = (x, k);  observation (B, n + 1) = ((x - x_ref) / obs_scale, k / N);  action a (B, m) in [-1, 1].
    The episode ends after N = system.steps steps (k is in the observation, so the fixed horizon is Markov).
    """

    def __init__(self, system):
        s = self.system = system
        self.N = s.steps
        self.obs_dim, self.act_dim = s.n + 1, s.m
        self.x0 = jnp.asarray(s.x0)
        self.x_ref = jnp.asarray(s.x_ref)
        self.x0_std = jnp.asarray(getattr(s, "x0_std", np.zeros(s.n)))
        self.obs_scale = jnp.asarray(getattr(s, "obs_scale", np.ones(s.n)))
        self.u_max = jnp.asarray(s.u_max)
        self.return_min = getattr(s, "return_min", -100.0)
        self.Q, self.R = jnp.asarray(s.Q), jnp.asarray(s.R)
        x_max = getattr(s, "x_max", None)
        self.x_max = None if x_max is None else jnp.asarray(x_max)

    def action_to_u(self, a):
        if hasattr(self.system, "action_to_u"):
            return self.system.action_to_u(a)
        return self.u_max * a

    def reward(self, x, u, x2, done):
        if hasattr(self.system, "reward_batch"):
            return self.system.reward_batch(x, u, x2, done)
        e = x - self.x_ref
        return -self.system.dt * (jnp.sum((e @ self.Q) * e, axis=1) + jnp.sum((u @ self.R) * u, axis=1))

    def reset(self, key, B):
        """-> state (B, n + 1): x = x0 + x0_std * noise, k = 0."""
        x = self.x0 + self.x0_std * jax.random.normal(key, (B, self.system.n))
        return jnp.concatenate([x, jnp.zeros((B, 1))], axis=1)

    def obs(self, state):
        x, k = state[:, :-1], state[:, -1:]
        return jnp.concatenate([(x - self.x_ref) / self.obs_scale, k / self.N], axis=1)

    def step(self, state, a):
        """state (B, n + 1), a (B, m) -> next state, reward (B,), done (B,).

        If x2 leaves the box |x - x_ref| <= x_max, the episode ends, with a penalty equal to the cost of
        staying at x2 (with u = 0) for the remaining steps. So leaving the box is never cheaper than staying."""
        x, k = state[:, :-1], state[:, -1]
        u = self.action_to_u(a)
        x2 = self.system.dynamics_batch(x, u)
        k2 = k + 1
        done = k2 >= self.N
        reward = self.reward(x, u, x2, done)
        if self.x_max is not None:
            out = jnp.any(jnp.abs(x2 - self.x_ref) > self.x_max, axis=1) & ~done
            stay = self.reward(x2, jnp.zeros_like(u), x2, jnp.zeros_like(done))      # (B,) cost of one step at x2
            reward = reward + out * (self.N - k2) * stay
            done = done | out
        return jnp.concatenate([x2, k2[:, None]], axis=1), reward, done


def rollout(env, policy, x0=None):
    """Run policy(obs (1, obs_dim)) -> a (1, m) from x0 (default: system.x0), with no noise, until done.
    -> xs (K+1, n), us (K, m), return. K = N, or fewer if the state leaves the box x_max."""
    x0 = env.x0 if x0 is None else jnp.asarray(x0)
    state = jnp.concatenate([x0, jnp.zeros(1)])[None]
    xs, us, total = [np.asarray(x0)], [], 0.0
    for _ in range(env.N):
        a = policy(env.obs(state))
        us.append(np.asarray(env.action_to_u(a))[0])
        state, r, d = env.step(state, a)
        xs.append(np.asarray(state[0, :-1]))
        total += float(r[0])
        if bool(d[0]):
            break
    return np.array(xs), np.array(us), total


def lqr_policy(env):
    """Lecture 3 LQR as a policy in action space: a = clip(u_LQR / u_max, -1, 1)."""
    lqr, s = LQR(env.system), env.system
    def policy(obs):
        x = np.asarray(obs[0, :-1]) * np.asarray(env.obs_scale) + np.asarray(env.x_ref)
        k = int(round(float(obs[0, -1]) * env.N))
        return jnp.clip(jnp.asarray(lqr(x, k) / s.u_max)[None], -1.0, 1.0)
    return policy
