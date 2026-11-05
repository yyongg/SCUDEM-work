"""Compare training scenarios against no training.

Usage: python simulate.py [--n 0.3] [--alpha 0.05] [--p0 0.05]
                          [--grades 0 1 2]   # extra custom scenario (0 = K)
"""

import argparse
from dataclasses import dataclass

from model import (GRADES, N_GRADES, FloatArray, IntArray, Params,
                   lifetime_potential, schedule, simulate)


@dataclass
class ScenarioResult:
    name: str
    a: IntArray
    ages: FloatArray
    p: FloatArray

    @property
    def final(self) -> float:
        return float(self.p[-1])

    @property
    def lifetime(self) -> float:
        return float(lifetime_potential(self.ages, self.p))


def run(params: Params, name: str, grades: list[int]) -> ScenarioResult:
    a = schedule(grades)
    ages, p = simulate(params, a)
    return ScenarioResult(name, a, ages, p)


def single_grade_sweep(params: Params) -> list[ScenarioResult]:
    """Train exactly one grade, for each of K-12."""
    return [run(params, f"Grade {GRADES[g]} only", [g]) for g in range(N_GRADES)]


def print_table(params: Params, results: list[ScenarioResult],
                baseline: ScenarioResult) -> None:
    print(f"n={params.n}, alpha={params.alpha}, P0={params.p0}")
    print(f"{'scenario':<18} {'P(25)':>8} {'gain':>9} "
          f"{'lifetime':>9} {'gain':>8}")
    for res in results:
        print(f"{res.name:<18} {res.final:>8.4f} "
              f"{res.final - baseline.final:>+9.5f} {res.lifetime:>9.4f} "
              f"{res.lifetime - baseline.lifetime:>+8.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=float, default=Params.n)
    parser.add_argument("--alpha", type=float, default=Params.alpha)
    parser.add_argument("--p0", type=float, default=Params.p0)
    parser.add_argument("--grades", type=int, nargs="*", default=None)
    args = parser.parse_args()

    params = Params(n=args.n, alpha=args.alpha, p0=args.p0)
    baseline = run(params, "No training", [])
    results = [baseline, run(params, "All K-12", list(range(N_GRADES)))]
    if args.grades is not None:
        results.append(run(params, "Custom", args.grades))
    results += single_grade_sweep(params)
    print_table(params, results, baseline)


if __name__ == "__main__":
    main()
