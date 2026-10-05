"""Mixed-species herd predator-detection model.

Model
- A herd of n_animals animals is split as equally as possible among S species.
- The herd migrates through n_situations situations (locations). Each species
  independently excels at each situation with probability p_excel.
- When a predator attacks in situation j, each individual detects it
  independently with probability p_hi if its species excels at j, otherwise
  p_lo.
- Imperfect warnings: if a species detects the predator, all of its own members
  are warned. The alarm reaches each *other* species independently with
  probability r.

Measured quantity
Detection success of a herd = probability that a randomly chosen animal is
warned, averaged over all situations (each situation equally likely). For a
fixed herd this is computed exactly; the randomness comes from which situations
each species excels at.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Params:
    n_animals: int = 1000
    n_situations: int = 100
    p_excel: float = 0.05
    p_hi: float = 0.03
    p_lo: float = 0.0002
    r: float = 0.5


def species_sizes(n_species: int, n_animals: int) -> IntArray:
    """Split animals equally; the remainder goes one each to the first species."""
    base, extra = divmod(n_animals, n_species)
    sizes = np.full(n_species, base, dtype=np.int_)
    sizes[:extra] += 1
    return sizes


def draw_excels(rng: np.random.Generator, n_herds: int, n_species: int,
                params: Params) -> BoolArray:
    """Random skill assignments, shape (n_herds, n_species, n_situations)."""
    return rng.random((n_herds, n_species, params.n_situations)) < params.p_excel


def _exclusive_prod(x: FloatArray, axis: int) -> FloatArray:
    """Product over `axis` excluding each element itself (no division)."""
    x = np.moveaxis(x, axis, 0)
    ones = np.ones_like(x[:1])
    prefix = np.cumprod(np.concatenate([ones, x[:-1]]), axis=0)
    suffix = np.cumprod(np.concatenate([ones, x[:0:-1]]), axis=0)[::-1]
    return np.moveaxis(np.multiply(prefix, suffix), 0, axis)


def herd_success(excels: BoolArray, sizes: IntArray,
                 params: Params) -> tuple[FloatArray, FloatArray]:
    """Exact detection success for a batch of herds.

    excels: bool array (n_herds, n_species, n_situations).
    sizes:  int array (n_species,).
    Returns (warned, any_detect), each shape (n_herds,): the situation-averaged
    fraction of animals warned, and probability that at least one animal detects.
    """
    p: FloatArray = np.where(excels, params.p_hi, params.p_lo)
    n = sizes[None, :, None]
    # Probability that each species (as a whole) detects the predator.
    detect: FloatArray = -np.expm1(n * np.log1p(-p))

    any_detect = 1.0 - np.prod(1.0 - detect, axis=1)

    # Not warned: own species misses AND no other species' alarm arrives.
    no_alarm_from_others = _exclusive_prod(1.0 - params.r * detect, axis=1)
    warned_species = 1.0 - (1.0 - detect) * no_alarm_from_others
    warned = (warned_species * n).sum(axis=1) / sizes.sum()

    return warned.mean(axis=1), any_detect.mean(axis=1)
