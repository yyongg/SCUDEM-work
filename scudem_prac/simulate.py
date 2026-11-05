"""Monte Carlo sweep over the number of species.

Usage: python simulate.py [--trials 1000] [--r 0.5] [--max-species 50] [--seed 0]
"""

import argparse
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from scudem_prac.model import FloatArray, IntArray, Params, draw_excels, herd_success, species_sizes


@dataclass
class SweepResult:
    params: Params
    species: IntArray          # (K,) numbers of species tested
    warned: FloatArray         # (K, trials) detection success per simulated herd
    any_detect: FloatArray     # (K, trials)

    def summary(self) -> dict[str, FloatArray]:
        """Mean, sd, 5th and 95th percentiles of `warned` for each S."""
        return {
            "mean": self.warned.mean(axis=1),
            "sd": self.warned.std(axis=1, ddof=1),
            "q05": np.quantile(self.warned, 0.05, axis=1),
            "q95": np.quantile(self.warned, 0.95, axis=1),
            "any_detect": self.any_detect.mean(axis=1),
        }


def run_sweep(params: Params, species: Iterable[int], trials: int = 1000,
              seed: int = 0, batch: int = 200) -> SweepResult:
    rng = np.random.default_rng(seed)
    species_arr: IntArray = np.asarray(list(species), dtype=np.int_)
    warned: FloatArray = np.empty((len(species_arr), trials))
    any_detect: FloatArray = np.empty((len(species_arr), trials))
    for i, s in enumerate(species_arr):
        sizes = species_sizes(int(s), params.n_animals)
        # Batch herds to bound memory: batch * S * n_situations floats.
        for start in range(0, trials, batch):
            stop = min(start + batch, trials)
            excels = draw_excels(rng, stop - start, int(s), params)
            warned[i, start:stop], any_detect[i, start:stop] = herd_success(
                excels, sizes, params)
    return SweepResult(params, species_arr, warned, any_detect)


def print_table(result: SweepResult) -> None:
    p = result.params
    print(f"N={p.n_animals}, situations={p.n_situations}, p_excel={p.p_excel}, "
          f"p_hi={p.p_hi}, p_lo={p.p_lo}, r={p.r}, trials={result.warned.shape[1]}")
    print(f"{'S':>3} {'n/species':>9} {'warned mean':>12} {'sd':>9} "
          f"{'5%':>8} {'95%':>8} {'any-detect':>11}")
    stats = result.summary()
    for i, s in enumerate(result.species):
        print(f"{s:>3} {p.n_animals // s:>9} {stats['mean'][i]:>12.6f} "
              f"{stats['sd'][i]:>9.2e} {stats['q05'][i]:>8.4f} "
              f"{stats['q95'][i]:>8.4f} {stats['any_detect'][i]:>11.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--r", type=float, default=Params.r,
                        help="probability an alarm reaches another species")
    parser.add_argument("--max-species", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    params = Params(r=args.r)
    result = run_sweep(params, range(1, args.max_species + 1), args.trials, args.seed)
    print_table(result)


if __name__ == "__main__":
    main()
