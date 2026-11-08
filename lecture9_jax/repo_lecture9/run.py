"""Run the selected solver on a problem, print the result, and save the plot.

python run.py --problem equality_inequality
python run.py --problem thrusters --eta 0.01 --iters 5000
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from problems import PROBLEMS
from solvers import plot_history, select_solver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=PROBLEMS, default="equality_inequality")
    ap.add_argument("--alpha", type=float, default=0.1, help="step size")
    ap.add_argument("--eta", type=float, default=0.0, help="dual regularization (primal-dual only)")
    ap.add_argument("--iters", type=int, default=1000, help="maximum number of iterations")
    ap.add_argument("--no_show", action="store_true", help="save the figure, do not open a window")
    args = ap.parse_args()

    problem = PROBLEMS[args.problem]()
    solver = select_solver(problem, alpha=args.alpha, eta=args.eta, iters=args.iters)
    print(f"{problem.name}: {problem.kind}, n = {problem.n}, p = {problem.p}, m = {problem.m}. "
          f"Solver: {type(solver).__name__}")

    history = solver.run(problem)
    x = history.xs[-1]
    x_star = None if problem.x_star is None else np.asarray(problem.x_star, dtype=float)
    print(f"iterations: {len(history.xs) - 1}")
    print(f"x      = {np.array2string(x, precision=4)},  f(x) = {float(problem.f(x)):.4f}")
    if problem.p:
        print(f"nu     = {np.array2string(history.nus[-1], precision=4)},  ||h(x)|| = {np.linalg.norm(problem.h(x)):.2e}")
    if problem.m:
        print(f"lambda = {np.array2string(history.lams[-1], precision=4)},  max g(x) = {float(np.max(problem.g(x))):.2e}")
    if x_star is not None:
        print(f"x*     = {np.array2string(x_star, precision=4)},  ||x - x*|| = {np.linalg.norm(x - x_star):.2e}")

    fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
    problem.plot(axs[0], history.xs)
    plot_history(history, axs[1:], x_star)
    fig.tight_layout()
    out = Path(__file__).parent / "outs"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d_%H%M%S}_{args.problem}.png"
    fig.savefig(path)
    print(f"saved {path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
