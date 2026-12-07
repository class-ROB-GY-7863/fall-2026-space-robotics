# Lecture 12: SAC, FastSAC, and PPO on the Lecture 3 Systems

You write the five functions that are the core of SAC and PPO. Everything else is given.
The code is in the same order as the algorithms on the slides: each line of an algorithm is one function.

## Setup and workflow

From the repository root (once): `uv add jax`. Then, in this folder:

1. Write the five TODO functions (table below). Each docstring gives the formula, the shapes, and the functions to use.
2. Check them: `uv run python test_student.py`. Each function prints `PASS`, `FAIL` (with the reason), or `TODO`.
3. Train:

```bash
uv run python run.py --system double_integrator --preset all   # SAC, FastSAC, PPO, and the Lecture 3 LQR
uv run python run.py --system landing --preset all
```

Options: `--system` (`landing`, `double_integrator`), `--preset` (`sac`, `fastsac`, `ppo`, `both` = SAC and FastSAC, `all`),
`--steps` (environment steps), `--convex` (landing: `|u| <= rho2`), `--seed`, `--no_show`.
The figure is saved to `outs/<datetime>_<system>_<preset>.png`.

## What you write

| File | Function | Slide line |
|---|---|---|
| `sac.py` | `reparameterize` | `a~ = tanh(mu_theta(s) + sigma_theta(s) eps)`, and `log pi_theta(a~|s)` |
| `sac.py` | `soft_target` | `y = r + gamma (1 - d) (agg_j Q_wbar_j(s', a') - alpha log pi_theta(a'|s'))` |
| `sac.py` | `improve_objective` | `agg_j Q_w_j(s, a~) - alpha log pi_theta(a~|s)` (the expression in `theta <- theta + eta grad (...)`) |
| `ppo.py` | `gae` | `delta_k`, `A_k = delta_k + gamma lambda (1 - d_k) A_{k+1}`, `Vhat_k = A_k + V_w(s_k)` |
| `ppo.py` | `clip_objective` | `L^CLIP = mean min(rho A, clip(rho, 1 - eps, 1 + eps) A)` |

You write only the loss or the objective. The gradient steps `w <- w - eta grad (...)` and `theta <- theta + eta grad (...)`
are `descend` and `ascend` in `common.py` (one Adam step each).

## The algorithms in the code

SAC, one update (`SAC._sac_step`):

    y     = soft_target(...)        soft target, held constant           (TODO)
    w_j   <- evaluate(...)          w_j - eta grad (Q_w_j(s, a) - y)^2    (given)
    a~    = reparameterize(...)     inside improve_objective              (TODO)
    theta <- improve(...)           theta + eta grad improve_objective    (TODO: improve_objective)
    alpha <- tune_temperature(...)  not on the slide                      (given)
    wbar  <- slow_copy(...)         tau w + (1 - tau) wbar                (given)

PPO, one iteration (`PPO._ppo_iteration`):

    collect(...)                    run pi_old for T steps in N environments   (given)
    A, Vhat = gae(...)              evaluate                                   (TODO)
    K epochs, each minibatch:
        theta <- improve(...)       theta + eta grad L^CLIP                    (TODO: clip_objective)
        w     <- critic(...)        w - eta grad (V_w(s) - Vhat)^2             (given)
    discard the data

Not on the slides, given in the code: the tanh squash and its `log pi` correction (in the docstring of `reparameterize`),
the temperature tuning, the FastSAC critic (C51 and layer normalization), the advantage normalization and the
gradient clipping in PPO.

## Files

| File | Contents |
|---|---|
| `sac.py` | SAC and FastSAC: 3 TODOs |
| `ppo.py` | PPO: 2 TODOs |
| `common.py` | networks, Adam, `descend` and `ascend`, replay buffer (given) |
| `systems_rl.py` | the Lecture 3 systems as RL environments (`SystemEnv`), the landing problem, `rollout`, the LQR baseline (given) |
| `run.py` | training loops, printout, plots (given) |
| `test_student.py` | checks for the 5 TODOs (given) |

## Systems

`SystemEnv(system)` turns a Lecture 3 `System` into a batched environment: `B` environments at once, state `(x, k)`,
observation `((x - x_ref) / obs_scale, k / N)`, action `a` in `[-1, 1]^m`, scaled to `u = u_max a`.
By default the reward is the LQR cost `-dt (e' Q e + u' R u)`.

| System | `n`, `m` | Reward | Baseline |
|---|---|---|---|
| `landing` | 2, 1 | fuel `-|u| dt`, crash and terminal penalties; thrust set `rho1 <= |u| <= rho2` (not convex) | convex optimum, Lecture 10 (fuel 5.27) |
| `double_integrator` | 4, 2 | LQR cost, `|u_i| <= 5`; the episode ends if the state leaves `|p| <= 10`, `|v| <= 5` | Lecture 3 LQR |

To add a Lecture 3 system: subclass it, add `dynamics_batch` (the same dynamics in `jax.numpy`, for `B` states) and
`u_max`, then add it to `SYSTEMS` in `systems_rl.py`. See `DoubleIntegratorRL`.

## SAC vs FastSAC

The two presets run the same code. Only these settings change (`PRESETS` in `run.py`):

| Setting | `sac` | `fastsac` |
|---|---|---|
| environments at once | 1 | 512 |
| batch | 256 | 4096 |
| gradient steps per environment step | 1 | 4 |
| `agg_j` of the two critics | min | mean |
| critic | scalar | C51 (51 atoms) + layer normalization |

## Exercises

1. Double integrator: how close do SAC, FastSAC, and PPO get to LQR? LQR is optimal here: why use RL at all?
2. Which method is fastest in environment steps? In wall-clock time? Why?
3. Change one FastSAC setting at a time back to its SAC value. Which ones matter?
4. Set `x_max = None` in `DoubleIntegratorRL`. What happens to SAC? To FastSAC? Why does the C51 critic help?
5. Landing: compare the fuel with the convex optimum (5.27). With `--convex`, does the policy still use `rho1`?
6. PPO: change `horizon`, `epochs`, and `clip`, and watch `kl` in the printout.
7. Optional: write the C51 target yourself (`soft_target_c51`).
