"""Solvers for Lecture 9, solver selection, and plots of the iterations.

Notation (see problems.py): x (n,), nu (p,) dual variable for h, lam (m,) dual variable for g.
"""

import warnings

import numpy as np


class History:
    """Iterates. xs: (K+1, n), nus: (K+1, p), lams: (K+1, m). Row k is iteration k."""

    def __init__(self, xs, nus, lams, solver):
        self.xs, self.nus, self.lams, self.solver = xs, nus, lams, solver


class Solver:
    """Base class. run() calls step() from the initial guess and records every iterate."""

    def __init__(self, alpha=0.1, eta=0.0, iters=1000, tol=1e-10):
        self.alpha = alpha      # step size
        self.eta = eta          # dual regularization (primal-dual only)
        self.iters = iters      # maximum number of iterations
        self.tol = tol          # stop when no variable changes more than tol

    def step(self, problem, x, nu, lam):
        """One iteration. x: (n,), nu: (p,), lam: (m,). Return the new (x, nu, lam)."""
        raise NotImplementedError

    def run(self, problem, x0=None):
        x = np.asarray(problem.x0 if x0 is None else x0, dtype=float)       # (n,)
        nu, lam = np.zeros(problem.p), np.zeros(problem.m)                  # (p,), (m,)
        xs, nus, lams = [x], [nu], [lam]
        for _ in range(self.iters):
            x_new, nu_new, lam_new = (np.asarray(v, dtype=float) for v in self.step(problem, x, nu, lam))
            xs.append(x_new), nus.append(nu_new), lams.append(lam_new)
            if not np.all(np.isfinite(x_new)) or np.linalg.norm(x_new) > 1e8:
                warnings.warn(f"{type(self).__name__}: iterates diverged")
                break
            change = max(np.abs(x_new - x).max(initial=0), np.abs(nu_new - nu).max(initial=0),
                         np.abs(lam_new - lam).max(initial=0))
            x, nu, lam = x_new, nu_new, lam_new
            if change < self.tol:
                break
        return History(np.array(xs), np.array(nus), np.array(lams), type(self).__name__)


class GradientDescent(Solver):
    """x_{k+1} = x_k - alpha grad f(x_k). Unconstrained problems only."""

    def step(self, problem, x, nu, lam):
        # TODO: one gradient descent step. Return the new x, and nu, lam unchanged.
        raise NotImplementedError


class PrimalDual(Solver):
    """Primal-dual with dual regularization eta >= 0 (eta = 0: plain primal-dual).

        x_{k+1}   = x_k   - alpha (grad f(x_k) + jac_h(x_k)^T nu_k + jac_g(x_k)^T lam_k)    descent in x
        nu_{k+1}  = nu_k  + alpha (h(x_k) - eta nu_k)                                      ascent in nu
        lam_{k+1} = max(0, lam_k + alpha (g(x_k) - eta lam_k))                             ascent in lam, keep >= 0

    jac_h(x)^T nu: (n, p) @ (p,) = (n,).   jac_g(x)^T lam: (n, m) @ (m,) = (n,).
    """

    def step(self, problem, x, nu, lam):
        # TODO: the three updates from the docstring. Use the OLD x in all three lines.
        #       Keep lam >= 0 with np.maximum.
        raise NotImplementedError


def select_solver(problem, alpha=0.1, eta=0.0, iters=1000):
    """Unconstrained: gradient descent. Equality or inequality constraints: primal-dual."""
    if problem.kind == "unconstrained":
        return GradientDescent(alpha=alpha, iters=iters)
    return PrimalDual(alpha=alpha, eta=eta, iters=iters)


def plot_history(history, axs, x_star=None):
    """Three axes: primal variables, dual variables, and the error ||x_k - x*|| (or the step size)."""
    k = np.arange(len(history.xs))
    n = history.xs.shape[1]
    ax = axs[0]
    for i in range(n):
        (line,) = ax.plot(k, history.xs[:, i], label=f"x{i + 1}")
        if x_star is not None:
            ax.axhline(x_star[i], color=line.get_color(), ls=":", lw=1)
    ax.set_title(f"primal variables ({history.solver})" + ("  (dotted: x*)" if x_star is not None else ""))
    ax.set_xlabel("iteration k")
    if n <= 6:
        ax.legend(fontsize="small")

    ax = axs[1]
    p, m = history.nus.shape[1], history.lams.shape[1]
    for j in range(p):
        ax.plot(k, history.nus[:, j], label=f"nu{j + 1}")
    for i in range(m):
        ax.plot(k, history.lams[:, i], "--", label=f"lambda{i + 1}")
    ax.set_title("dual variables (nu solid, lambda dashed)" if p + m else "no dual variables")
    ax.set_xlabel("iteration k")
    if 0 < p + m <= 8:
        ax.legend(fontsize="small")

    ax = axs[2]
    if x_star is not None:
        ax.semilogy(k, np.maximum(np.linalg.norm(history.xs - x_star, axis=1), 1e-16))
        ax.set_title("||x_k - x*||")
    else:
        ax.semilogy(k[1:], np.maximum(np.linalg.norm(np.diff(history.xs, axis=0), axis=1), 1e-16))
        ax.set_title("||x_{k+1} - x_k||  (no known x*)")
    ax.set_xlabel("iteration k")
