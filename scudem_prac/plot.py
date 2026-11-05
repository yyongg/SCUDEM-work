"""Plot detection success vs. number of species, one curve per warning probability r.

Usage: python plot.py [--r 0.1 0.5 1.0] [--trials 1000] [--max-species 50]
                      [--out figures/detection_vs_species.png] [--show]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from scudem_prac.model import Params
from scudem_prac.simulate import SweepResult, run_sweep


def plot_sweeps(results: list[SweepResult], ax: Axes | None = None) -> Axes:
    """Mean detection success with a 5-95% band for each SweepResult."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    for res in results:
        stats = res.summary()
        line, = ax.plot(res.species, stats["mean"], marker="o", markersize=3,
                        label=f"r = {res.params.r}")
        ax.fill_between(res.species, stats["q05"], stats["q95"],
                        color=line.get_color(), alpha=0.25, linewidth=0)
    p = results[0].params
    ax.set_xlabel("Number of species S")
    ax.set_ylabel("P(random animal is warned)")
    ax.set_title(f"Detection success, N={p.n_animals}, "
                 f"p_hi={p.p_hi}, p_lo={p.p_lo}, p_excel={p.p_excel}")
    ax.grid(alpha=0.3)
    ax.legend(title="Alarm reach")
    return ax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--max-species", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path,
                        default=Path("figures/detection_vs_species.png"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    species = range(1, args.max_species + 1)
    results = [run_sweep(Params(r=r), species, args.trials, args.seed)
               for r in args.r]

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_sweeps(results, ax)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
