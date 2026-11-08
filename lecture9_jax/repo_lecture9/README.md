# Lecture 9: Build Your Own Solver

Four files:

- `problems.py`: the problems. Each problem defines `f`, `h`, `g` with `jax.numpy`. JAX autodiff gives the derivatives.
- `solvers.py`: gradient descent, primal-dual, the choice of solver, and the plots over iterations.
- `run.py`: runs a solver on a problem, prints the result, and saves the plot.
- `README.md`: this file.

## Setup and run

From the repository root (once): `uv add jax`. Then:

```bash
cd lecture9
uv run python run.py --problem unconstrained
uv run python run.py --problem equality
uv run python run.py --problem equality_inequality
uv run python run.py --problem equality_circle                     # not convex: watch it fail
uv run python run.py --problem thrusters --eta 0.01 --iters 5000
```

Options: `--alpha` (step size), `--eta` (dual regularization), `--iters`, `--no_show`.
The figure is saved to `outs/<datetime>_<problem>.png`: the x space (2 variables only),
the primal variables, the dual variables, and the error over iterations.

## Problem form and dimensions

    minimize f(x)   s.t.   h(x) = 0,   g(x) <= 0

| Name | Dimension | Meaning |
|---|---|---|
| `x` | `(n,)` | decision variable |
| `f(x)` | scalar | objective |
| `h(x)` | `(p,)` | equality constraints |
| `g(x)` | `(m,)` | inequality constraints |
| `grad_f(x)` | `(n,)` | gradient of `f` (`jax.grad`) |
| `jac_h(x)` | `(p, n)` | Jacobian of `h`, row `j` is `grad h_j(x)^T` (`jax.jacfwd`) |
| `jac_g(x)` | `(m, n)` | Jacobian of `g`, row `i` is `grad g_i(x)^T` (`jax.jacfwd`) |
| `nu` | `(p,)` | dual variable for `h` |
| `lam` | `(m,)` | dual variable for `g`, always `>= 0` |

## Add a problem

```python
class MyProblem(Problem):
    n = 2
    x0 = [1.0, 1.0]        # initial guess (optional, default zeros)
    x_star = None          # known answer (optional, for the error plot)

    def f(self, x):        # (n,) -> scalar
        return (x[0] - 1) ** 2 + x[1] ** 2

    def h(self, x):        # (n,) -> (p,)   leave out if there are no equality constraints
        return jnp.array([x[0] + x[1] - 1])

    def g(self, x):        # (n,) -> (m,)   leave out if there are no inequality constraints
        return jnp.array([-x[0]])
```

Then add it to `PROBLEMS` at the end of `problems.py`.

## Solver choice

`select_solver` in `solvers.py`: no constraints: gradient descent. Equality or inequality constraints: primal-dual

    x_{k+1}   = x_k   - alpha (grad f(x_k) + jac_h(x_k)^T nu_k + jac_g(x_k)^T lam_k)
    nu_{k+1}  = nu_k  + alpha (h(x_k) - eta nu_k)
    lam_{k+1} = max(0, lam_k + alpha (g(x_k) - eta lam_k))
