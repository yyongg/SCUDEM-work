"""Student-potential model for teacher non-verbal communication training.

Model
    dP/dt = n P (1 - P) + alpha a(t) (1 - P),   0 <= P <= 1

- P:     student potential (fraction of maximum potential).
- n:     natural growth rate of the student (per year).
- alpha: strength of the teacher-training effect (per year).
- a(t):  1 if the student's teacher that year was trained, else 0.

Time t is the student's age, from AGE_START = 5 to AGE_END = 25. Year i covers
ages [5 + i, 6 + i). Years 0-12 are grades K-12, and years 13-19 are after
high school. a(t) is constant within each year, so each year is solved exactly.

Exact solution for constant a (c = alpha a):
    dP / ((1 - P)(nP + c)) = dt  =>  (nP + c) / (1 - P) = R0 exp((n + c) t)
    =>  P(t) = (R(t) - c) / (n + R(t)),  R0 = (n P0 + c) / (1 - P0).
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

AGE_START = 5
AGE_END = 25
N_YEARS = AGE_END - AGE_START
GRADES = ["K"] + [str(g) for g in range(1, 13)]
N_GRADES = len(GRADES)


@dataclass(frozen=True)
class Params:
    n: float = 0.3
    alpha: float = 0.05
    p0: float = 0.05


def schedule(trained_grades: Iterable[int]) -> IntArray:
    """a for each year of the student's life; grade 0 is K, 12 is grade 12."""
    a = np.zeros(N_YEARS, dtype=np.int_)
    for g in trained_grades:
        if not 0 <= g < N_GRADES:
            raise ValueError(f"grade {g} outside K-12 (0-12)")
        a[g] = 1
    return a


def solve_year(p0: float, a: int, params: Params, tau: FloatArray) -> FloatArray:
    """Exact P at times tau (years since the start of the year), constant a."""
    if p0 >= 1.0:
        return np.ones_like(tau)
    n, c = params.n, params.alpha * a
    r = (n * p0 + c) / (1.0 - p0) * np.exp((n + c) * tau)
    return (r - c) / (n + r)


def simulate(params: Params, a: IntArray,
             steps_per_year: int = 50) -> tuple[FloatArray, FloatArray]:
    """Potential P(t) from AGE_START to AGE_END. Returns (ages, P)."""
    if len(a) != N_YEARS:
        raise ValueError(f"schedule must have {N_YEARS} entries, got {len(a)}")
    tau = np.linspace(0.0, 1.0, steps_per_year + 1)
    ages = [np.array([float(AGE_START)])]
    p = [np.array([params.p0])]
    for year, a_year in enumerate(a):
        p_year = solve_year(float(p[-1][-1]), int(a_year), params, tau)
        ages.append(AGE_START + year + tau[1:])
        p.append(p_year[1:])
    return np.concatenate(ages), np.concatenate(p)


def lifetime_potential(ages: FloatArray, p: FloatArray) -> float:
    """Area under P(t) from AGE_START to AGE_END (potential-years)."""
    return float(np.trapezoid(p, ages))
