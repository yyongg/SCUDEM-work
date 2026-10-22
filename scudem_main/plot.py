"""Plot potential trajectories and the benefit of training each single grade.

Usage: python plot.py [--n 0.3] [--alpha 0.05] [--p0 0.05]
                      [--out figures/potential.png] [--show]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from model import AGE_END, AGE_START, GRADES, N_GRADES, Params
from simulate import run, single_grade_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=float, default=Params.n)
    parser.add_argument("--alpha", type=float, default=Params.alpha)
    parser.add_argument("--p0", type=float, default=Params.p0)
    parser.add_argument("--out", type=Path, default=Path("figures/potential.png"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    params = Params(n=args.n, alpha=args.alpha, p0=args.p0)
    baseline = run(params, "No training", [])
    scenarios = [
        baseline,
        run(params, "K-2", [0, 1, 2]),
        run(params, "Grades 6-8", [6, 7, 8]),
        run(params, "Grades 10-12", [10, 11, 12]),
        run(params, "All K-12", list(range(N_GRADES))),
    ]
    sweep = single_grade_sweep(params)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for res in scenarios:
        ax1.plot(res.ages, res.p, label=res.name)
    ax1.axvspan(AGE_START, AGE_START + N_GRADES, color="gray", alpha=0.08,
                label="K-12")
    ax1.set_xlim(AGE_START, AGE_END)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Potential P")
    ax1.set_title("Potential over time")
    ax1.grid(alpha=0.3)
    ax1.legend()

    gains = [res.lifetime - baseline.lifetime for res in sweep]
    ax2.bar(GRADES, gains)
    ax2.set_xlabel("Single trained grade")
    ax2.set_ylabel("Lifetime potential gain (potential-years, ages 5-25)")
    ax2.set_title("Benefit of training one grade")
    ax2.grid(alpha=0.3, axis="y")

    fig.suptitle(f"n = {params.n}, alpha = {params.alpha}, P0 = {params.p0}")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
