"""Benefit vs. cost of training teachers, for every combination of K-12 grades.

Cost (per student) of training the teachers of one grade:
    cost per teacher x (teachers a student has / students each teacher teaches)
- K-5:  1 classroom teacher with a class of 22      -> cost / 22
- 6-12: 6 subject teachers, each with ~125 students -> 6 cost / 125
All of these are assumptions. The default cost per teacher, $2,000 per year, is
also an assumption; for comparison, US districts spend ~$18,000 per teacher
per year on all professional development (TNTP, "The Mirage", 2015).

Benefit = lifetime potential (area under P, ages 5-25) gained vs. no training.

Usage: python cost_benefit.py [--n 0.3] [--alpha 0.05] [--p0 0.05] [--decay 0]
                              [--cost-per-teacher 2000]
                              [--out figures/cost_benefit.png] [--show]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model import (GRADES, N_GRADES, N_YEARS, FloatArray, IntArray, Params,
                   lifetime_potential, simulate)

DECAYS = [0.0, 0.2, 0.5]
GRADE_COUNTS = [1, 3, 6]


def grade_costs(cost_per_teacher: float, class_size: int = 22,
                secondary_teachers: int = 6, secondary_load: int = 125) -> FloatArray:
    """Cost per student of training each grade's teachers, K-12."""
    elementary = np.full(6, cost_per_teacher / class_size)
    secondary = np.full(7, cost_per_teacher * secondary_teachers / secondary_load)
    return np.concatenate([elementary, secondary])


def all_schedules() -> IntArray:
    """All 2^13 combinations of trained K-12 grades, shape (8192, N_YEARS).

    Row i trains grade g when bit g of i is 1, so row 0 is no training.
    """
    bits = (np.arange(2 ** N_GRADES)[:, None] >> np.arange(N_GRADES)) & 1
    after_school = np.zeros((len(bits), N_YEARS - N_GRADES), dtype=np.int_)
    return np.hstack([bits, after_school])


def benefits(params: Params, schedules: IntArray, chunk: int = 1024) -> FloatArray:
    """Lifetime potential gained vs. row 0 (no training), for each schedule."""
    lifetime = []
    for start in range(0, len(schedules), chunk):
        ages, p = simulate(params, schedules[start:start + chunk])
        lifetime.append(lifetime_potential(ages, p))
    lifetime_arr = np.concatenate(lifetime)
    return lifetime_arr - lifetime_arr[0]


def grade_names(a: IntArray) -> str:
    trained = [GRADES[g] for g in range(N_GRADES) if a[g]]
    return ",".join(trained) if trained else "none"


def best_within_budget(benefit: FloatArray, cost: FloatArray, budget: float) -> int:
    """Index of the highest-benefit schedule costing at most `budget`."""
    return int(np.argmax(np.where(cost <= budget + 1e-9, benefit, -np.inf)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=float, default=Params.n)
    parser.add_argument("--alpha", type=float, default=Params.alpha)
    parser.add_argument("--p0", type=float, default=Params.p0)
    parser.add_argument("--decay", type=float, default=Params.decay)
    parser.add_argument("--cost-per-teacher", type=float, default=2000.0)
    parser.add_argument("--out", type=Path, default=Path("figures/cost_benefit.png"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    params = Params(n=args.n, alpha=args.alpha, p0=args.p0, decay=args.decay)
    schedules = all_schedules()
    costs = grade_costs(args.cost_per_teacher)
    cost = schedules[:, :N_GRADES] @ costs
    benefit = benefits(params, schedules)

    print(f"n={params.n}, alpha={params.alpha}, P0={params.p0}, "
          f"decay={params.decay}, cost per teacher=${args.cost_per_teacher:,.0f}")

    print("\nTraining a single grade")
    print(f"{'grade':>5} {'$/student':>10} {'benefit':>8} {'per $1000':>10}")
    per_1000 = []
    for g in range(N_GRADES):
        i = 2 ** g
        per_1000.append(benefit[i] / cost[i] * 1000)
        print(f"{GRADES[g]:>5} {cost[i]:>10.2f} {benefit[i]:>8.3f} {per_1000[-1]:>10.3f}")

    print("\nBest combination for each budget ($ per student)")
    print(f"{'budget':>7} {'cost':>8} {'benefit':>8}  grades")
    budgets = np.arange(100, cost.max() + 100, 100)
    best = []
    for budget in budgets:
        i = best_within_budget(benefit, cost, budget)
        best.append(i)
        print(f"{budget:>7.0f} {cost[i]:>8.2f} {benefit[i]:>8.3f}  "
              f"{grade_names(schedules[i])}")

    print("\nSensitivity to decay: best set of k trained grades")
    n_trained = schedules.sum(axis=1)
    for decay in DECAYS:
        b = benefits(Params(n=params.n, alpha=params.alpha, p0=params.p0,
                            decay=decay), schedules)
        for k in GRADE_COUNTS:
            i = int(np.argmax(np.where(n_trained == k, b, -np.inf)))
            print(f"  decay={decay:<4} k={k}:  benefit {b[i]:>6.3f}  "
                  f"grades {grade_names(schedules[i])}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.scatter(cost, benefit, s=4, color="lightgray", label="All 8192 combinations")
    ax1.plot(cost[best], benefit[best], "o-", color="tab:red",
             label="Best for each budget")
    for i in best[:6]:
        ax1.annotate(grade_names(schedules[i]), (cost[i], benefit[i]),
                     textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax1.set_xlabel("Training cost ($ per student)")
    ax1.set_ylabel("Lifetime potential gained (ages 5-25)")
    ax1.set_title("Benefit vs. cost of every training combination")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.bar(GRADES, per_1000)
    ax2.set_xlabel("Single trained grade")
    ax2.set_ylabel("Lifetime potential gained per $1000 per student")
    ax2.set_title("Value for money of training one grade")
    ax2.grid(alpha=0.3, axis="y")

    fig.suptitle(f"n = {params.n}, alpha = {params.alpha}, P0 = {params.p0}, "
                 f"decay = {params.decay}, ${args.cost_per_teacher:,.0f} per teacher")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nSaved {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
