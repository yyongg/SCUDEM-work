"""Student-potential model for teacher non-verbal communication training.

Model
    dP/dt = n P (1 - P) + alpha a(t) (1 - P) - decay (1 - a(t)) (P - P_base)
    dP_base/dt = n P_base (1 - P_base)

- P:      student potential (fraction of maximum potential), 0 <= P <= 1.
- P_base: the same student's potential with no trained teachers at all.
- n:      natural growth rate of the student (per year).
- alpha:  strength of the teacher-training effect (per year).
- decay:  in a year without a trained teacher, the extra potential gained from
          training (P - P_base) fades at this rate (per year). 0 = no fading.
- a(t):   1 if the student's teacher that year was trained, else 0.

Time t is the student's age, from AGE_START = 5 to AGE_END = 25. Year i covers
ages [5 + i, 6 + i). Years 0-12 are grades K-12, and years 13-19 are after
high school. The equations are solved with small Euler steps.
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
    decay: float = 0.0


def schedule(trained_grades: Iterable[int]) -> IntArray:
    """a for each year of the student's life; grade 0 is K, 12 is grade 12."""
    a = np.zeros(N_YEARS, dtype=np.int_)
    for g in trained_grades:
        if not 0 <= g < N_GRADES:
            raise ValueError(f"grade {g} outside K-12 (0-12)")
        a[g] = 1
    return a


def simulate(params: Params, a: IntArray,
             steps_per_year: int = 100) -> tuple[FloatArray, FloatArray]:
    """Potential P(t) from AGE_START to AGE_END, using Euler steps.

    a: one schedule, shape (N_YEARS,), or a stack of schedules, shape
       (k, N_YEARS); a stack is simulated all at once.
    Returns (ages, P), where P has shape (T,) or (k, T).
    """
    a = np.asarray(a, dtype=np.float64)
    if a.shape[-1] != N_YEARS:
        raise ValueError(f"schedule must have {N_YEARS} entries, got {a.shape[-1]}")
    n, alpha, decay = params.n, params.alpha, params.decay
    dt = 1.0 / steps_per_year
    p = np.full(a.shape[:-1], params.p0)
    p_base = params.p0
    history = [p]
    for step in range(N_YEARS * steps_per_year):
        a_now = a[..., step // steps_per_year]
        dp = (n * p * (1 - p) + alpha * a_now * (1 - p)
              - decay * (1 - a_now) * (p - p_base))
        dp_base = n * p_base * (1 - p_base)
        p = p + dp * dt
        p_base = p_base + dp_base * dt
        history.append(p)
    ages = AGE_START + dt * np.arange(len(history))
    return ages, np.stack(history, axis=-1)


def lifetime_potential(ages: FloatArray, p: FloatArray) -> FloatArray:
    """Area under P(t) from AGE_START to AGE_END (potential-years), per schedule."""
    return np.trapezoid(p, ages, axis=-1)
