"""Optimization problems for Lecture 9.

Every problem has the form

    minimize f(x)   s.t.   h(x) = 0,   g(x) <= 0

with dimensions

    x : (n,)       decision variable
    f : (n,) -> ()      objective (scalar)
    h : (n,) -> (p,)    equality constraints     (p = 0: none)
    g : (n,) -> (m,)    inequality constraints   (m = 0: none)

Write f, h, g with jax.numpy (jnp). JAX autodiff gives the derivatives:

    grad_f : (n,) -> (n,)       gradient of f
    jac_h  : (n,) -> (p, n)     Jacobian of h, row j is grad h_j(x)^T
    jac_g  : (n,) -> (m, n)     Jacobian of g, row i is grad g_i(x)^T

To add a problem: subclass Problem, set n and x0, write f (and h, g if needed), and add it to PROBLEMS.
"""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


class Problem:
    n = 2                                   # number of variables
    x0 = None                               # initial guess (n,); default zeros
    x_star = None                           # known answer (n,), if any; used for the error plot
    plot_limits = (-2.0, 2.0, -2.0, 2.0)    # x1 min, x1 max, x2 min, x2 max (n = 2 only)

    def f(self, x):
        """Objective. x: (n,) -> scalar."""
        raise NotImplementedError

    def h(self, x):
        """Equality constraints h(x) = 0. x: (n,) -> (p,). Default: no constraint (p = 0)."""
        return jnp.zeros(0)

    def g(self, x):
        """Inequality constraints g(x) <= 0. x: (n,) -> (m,). Default: no constraint (m = 0)."""
        return jnp.zeros(0)

    def __init__(self):
        self.x0 = np.zeros(self.n) if self.x0 is None else np.asarray(self.x0, dtype=float)
        self.grad_f = jax.jit(jax.grad(self.f))     # (n,) -> (n,)
        self.jac_h = jax.jit(jax.jacfwd(self.h))    # (n,) -> (p, n)
        self.jac_g = jax.jit(jax.jacfwd(self.g))    # (n,) -> (m, n)
        self.p = int(self.h(self.x0).shape[0])
        self.m = int(self.g(self.x0).shape[0])

    @property
    def name(self):
        return type(self).__name__

    @property
    def kind(self):
        """'unconstrained', 'equality' (only h), or 'inequality' (at least one g)."""
        if self.m > 0:
            return "inequality"
        return "equality" if self.p > 0 else "unconstrained"

    def plot(self, ax, xs=None, grid=150):
        """x-space plot (n = 2 only): contour of f, constraints, iterates xs (K, 2), and x_star."""
        if self.n != 2:
            ax.text(0.5, 0.5, f"n = {self.n}: no x-space plot", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            return
        x1min, x1max, x2min, x2max = self.plot_limits
        X1, X2 = np.meshgrid(np.linspace(x1min, x1max, grid), np.linspace(x2min, x2max, grid))
        pts = jnp.stack([X1.ravel(), X2.ravel()], axis=1)                  # (grid^2, 2)
        F = np.asarray(jax.vmap(self.f)(pts)).reshape(X1.shape)              # (grid, grid)
        ax.contour(X1, X2, F, levels=15, colors="0.75", linewidths=0.8)
        if self.p:
            H = np.asarray(jax.vmap(self.h)(pts))                           # (grid^2, p)
            for j in range(self.p):
                ax.contour(X1, X2, H[:, j].reshape(X1.shape), levels=[0], colors="k", linewidths=2)
        if self.m:
            G = np.asarray(jax.vmap(self.g)(pts))                           # (grid^2, m)
            not_allowed = (G > 0).any(axis=1).reshape(X1.shape)
            ax.contourf(X1, X2, not_allowed.astype(float), levels=[0.5, 1.5], colors=["0.85"])
            for i in range(self.m):
                ax.contour(X1, X2, G[:, i].reshape(X1.shape), levels=[0], colors="k", linestyles="--")
        if xs is not None:
            ax.plot(xs[:, 0], xs[:, 1], "o-", ms=2, lw=1, color="C0")
            ax.plot(xs[0, 0], xs[0, 1], "s", color="C0")
        if self.x_star is not None:
            ax.plot(*self.x_star, "r*", ms=14)
        ax.set_xlim(x1min, x1max)
        ax.set_ylim(x2min, x2max)
        ax.set_aspect("equal")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(f"{self.name}" + ("  (gray: not allowed)" if self.m else ""))


# ======================================================================
# Problems from the lecture. All use f(x) = 1/2 (x1^2 + 4 x2^2).
# ======================================================================

def f_lecture(x):
    """x: (2,) -> scalar."""
    return 0.5 * (x[0] ** 2 + 4 * x[1] ** 2)


class Unconstrained(Problem):
    """min f(x)."""
    x0 = [1.5, 1.0]
    x_star = [0.0, 0.0]

    def f(self, x):
        return f_lecture(x)


class Equality(Problem):
    """min f(x)  s.t.  x1 + x2 - 1 = 0.   p = 1."""

    def f(self, x):
        return f_lecture(x)

    # TODO: write h(self, x). Shape (1,).


class EqualityInequality(Problem):
    """min f(x)  s.t.  x1 + x2 - 1 = 0,  x1 <= 0.   p = 1, m = 1."""

    def f(self, x):
        return f_lecture(x)

    # TODO: write h(self, x), shape (1,), and g(self, x), shape (1,). Write x1 <= 0 as g(x) = x1.


class EqualityCircle(Problem):
    """min f(x)  s.t.  x1^2 + x2^2 - 1 = 0.   p = 1.   h is not affine: not convex. Watch it fail."""
    x0 = [0.3, 0.6]

    def f(self, x):
        return f_lecture(x)

    def h(self, x):
        return jnp.array([x[0] ** 2 + x[1] ** 2 - 1])                       # (1,)


def cube_thrusters(half=0.5):
    """12 thrusters on a cube of side 2*half [m]. Return B: (6, 12), with wrench = B u."""
    E = np.eye(3)
    cols = []
    for a in range(3):
        b = (a + 1) % 3
        for s in (+1, -1):
            for o in (+1, -1):
                d = s * E[a]
                r = -s * half * E[a] + o * half * E[b]
                cols.append(np.concatenate([d, np.cross(r, d)]))
    return jnp.array(np.array(cols).T)


class ThrusterAllocation(Problem):
    """min 1/2 ||u||^2  s.t.  B u - w = 0,  -u <= 0,  u - umax <= 0.   n = 12, p = 6, m = 24."""
    n = 12
    B = cube_thrusters()                                                    # (6, 12)
    w = jnp.array([0.3, -0.2, 0.1, 0.05, 0.1, -0.05])                       # (6,) desired [force; torque]
    umax = 1.0

    def f(self, u):
        return 0.5 * jnp.sum(u ** 2)

    def h(self, u):
        return self.B @ u - self.w                                          # (6,)

    def g(self, u):
        return jnp.concatenate([-u, u - self.umax])                         # (24,)


PROBLEMS = {
    "unconstrained": Unconstrained,
    "equality": Equality,
    "equality_inequality": EqualityInequality,
    "equality_circle": EqualityCircle,
    "thrusters": ThrusterAllocation,
}
