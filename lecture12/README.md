# Lecture 12: SAC and FastSAC on the Lecture 3 Systems

Four files:

- `systems_rl.py`: connects the Lecture 3 `System` class to RL. Imports `System`, `DoubleIntegrator`, and `LQR` from `../lecture3` (Lecture 3 does not change), adds the 1D rocket landing (Lecture 10) as a `System`, and `SystemEnv`, which turns a system into a batched RL environment.
- `sac.py`: Soft Actor-Critic in JAX, with the switches that make it FastSAC. Also the replay buffer.
- `run.py`: trains SAC, FastSAC, or both on a system, compares with LQR, prints the results, and saves the plot.
- `README.md`: this file.

## Setup and run

From the repository root (once): `uv add jax`. Then:

```bash
cd lecture12
uv run python run.py --system landing --preset both
uv run python run.py --system double_integrator --preset both     # compare with the Lecture 3 LQR
uv run python run.py --system landing --preset both --convex      # |u| <= rho2 instead of rho1 <= |u| <= rho2
```

Options: `--system`, `--preset` (`sac`, `fastsac`, `both`), `--steps` (environment steps), `--convex`, `--seed`, `--no_show`.
The figure is saved to `outs/<datetime>_<system>_<preset>.png`. Top row: the return from `x0` against
environment steps and against wall-clock time, and the controls. Bottom row: `system.render` for each method.

## From `System` to an RL environment

`SystemEnv(system)` uses the Lecture 3 attributes (`n`, `m`, `dt`, `steps`, `x0`, `x_ref`, `Q`, `R`, `render`)
plus these, which each RL system adds:

| Attribute | Dimension | Meaning | Default |
|---|---|---|---|
| `dynamics_batch(x, u)` | `(B, n), (B, m) -> (B, n)` | the same dynamics, in `jax.numpy`, for B states at once | required |
| `u_max` | `(m,)` | action `a` in `[-1, 1]^m` is scaled to `u = u_max a` | required |
| `x0_std` | `(n,)` | initial state `x0 + x0_std * noise` | 0 |
| `obs_scale` | `(n,)` | observation `(x - x_ref) / obs_scale` | 1 |
| `return_min` | scalar | smallest return, for the C51 atoms | -100 |
| `reward_batch(x, u, x2, done)` | `(B,)` | reward | `-dt (e' Q e + u' R u)`, the LQR cost |
| `action_to_u(a)` | `(B, m)` | action to control | `u_max a` |
| `lqr_baseline` | bool | compare with the Lecture 3 LQR | `True` |

The environment state is `(x, k)`, shape `(B, n + 1)`. The observation adds `k / N`, so the fixed horizon `N = steps` is Markov.

| System | `n`, `m` | Reward | Baseline |
|---|---|---|---|
| `landing` | 2, 1 | fuel `-|u| dt`, crash and terminal penalties; thrust set `rho1 <= |u| <= rho2` | convex optimum, Lecture 10 (fuel 5.27) |
| `double_integrator` | 4, 2 | LQR cost, `|u_i| <= 5` | Lecture 3 LQR (the optimal policy for this cost, if `u` does not saturate) |

To add a Lecture 3 system: subclass it, then add `dynamics_batch` and `u_max` (see `DoubleIntegratorRL`), and add it to `SYSTEMS`.

Note: `systems_rl.py` imports from `lecture3/systems` without running `lecture3/systems/__init__.py`,
because that file imports the spacecraft systems, which are not in git (`.gitignore`).

## SAC (same notation as the slides)

    actor     pi_theta(a|s) = N(a | mu_theta(s), diag(sigma_theta(s)^2)), then a = tanh(.)
    critics   Q_{w_1}, Q_{w_2};  target critics Q_{wbar_1}, Q_{wbar_2}

    y     = r + gamma (1 - d) (agg_j Q_{wbar_j}(s', a') - alpha log pi_theta(a'|s')),   a' ~ pi_theta(.|s')
    w_j   <- w_j - eta grad (Q_{w_j}(s, a) - y)^2                                       evaluate
    a~    = tanh(mu_theta(s) + sigma_theta(s) eps),  eps ~ N(0, I)                       reparameterize
    theta <- theta + eta grad (agg_j Q_{w_j}(s, a~) - alpha log pi_theta(a~|s))         improve
    wbar  <- tau w + (1 - tau) wbar                                                      slow copy

| Function in `sac.py` | Slide line |
|---|---|
| `SAC.sample` | reparameterization, `log pi` with the tanh correction |
| `SAC.critic_loss` | evaluate (soft target `y`) |
| `SAC.actor_loss` | improve |
| `SAC.alpha_loss` | temperature tuning |
| `SAC._update` | one full SAC update |
| `make_train` (`run.py`) | `updates` SAC updates per environment step |

## SAC vs FastSAC

The two presets in `run.py` run the same code. Only these settings change:

| Setting | `sac` | `fastsac` | What it does |
|---|---|---|---|
| `n_envs` | 1 | 512 | environments stepped at the same time |
| `batch` | 256 | 4096 | samples per gradient step |
| `updates` | 1 | 4 | gradient steps per environment step |
| `twin` | `min` | `mean` | how to combine the two critics |
| `distributional` | `False` | `True` | C51 critic: 51 atoms, cross-entropy loss (`SAC.project`) |
| `layernorm` | `False` | `True` | layer normalization in the hidden layers |
| `alpha0`, target entropy | 0.1, `-m` | 0.001, `-m/2` | temperature |
| `log_std_max` | 2 | 0 | maximum pre-tanh standard deviation 1 |
| `beta2`, `weight_decay` | 0.999, 0 | 0.95, 0.001 | AdamW |

## Exercises

1. Run `--system double_integrator --preset both`. How close does SAC get to LQR? LQR is optimal here: why use RL at all?
2. Run `--system landing --preset both`. Which is faster in environment steps? In wall-clock time? Why?
3. Change one FastSAC setting at a time back to its SAC value (for example `twin="min"`). Which ones matter?
4. Landing: compare the fuel with the convex optimum (5.27). Does the policy land? Change `w_terminal`.
5. Landing with `--convex`: does the policy still use the minimum thrust `rho1` in the middle of the descent?
6. Add another Lecture 3 system (for example the unicycle) to `SYSTEMS`.
