"""
QEA3 Day Assignment -- "Who should we train?"  Starter code.

Fill in every TODO. Each one says which problem it belongs to.
Parameters are the base case from the assignment handout.
"""
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- parameters
r, lam, eps, s_g = 0.25, 0.20, 1.0, 0.6     # engagement model
n, theta, P0 = 0.25, 1.5, 0.1               # potential model
t0, t1 = 5.0, 25.0                          # ages simulated
COST_PER_TEACHER, CLASS_SIZE = 2000.0, 22
N_GRADES = 13                               # K (g = 0) ... grade 12 (g = 12)


def u_of_t(t, trained_grades, coverage=1.0):
    """Fraction of the student's teachers who are trained at age t.
    Grade g occupies ages [5 + g, 6 + g)."""
    g = int(np.floor(t - t0))
    return coverage if g in trained_grades else 0.0


def simulate(trained_grades, dt=0.01, lam=lam, theta=theta):
    """Problem 5(a): forward Euler for E, P and the baseline B.
    Returns arrays t, E, P, B."""
    N = int(round((t1 - t0) / dt))
    t = t0 + dt * np.arange(N + 1)
    E = np.zeros(N + 1); P = np.zeros(N + 1); B = np.zeros(N + 1)
    P[0] = B[0] = P0
    for i in range(N):
        u = u_of_t(t[i], trained_grades)
        # TODO (5a): write the three right-hand sides and the Euler updates
        dE = ...
        dP = ...
        dB = ...
        E[i + 1] = ...
        P[i + 1] = ...
        B[i + 1] = ...
    return t, E, P, B


def benefit(t, P, B):
    """Problem 5(b): J = integral of (P - B) dt from age 5 to 25 (use np.trapezoid)."""
    # TODO (5b)
    return ...


def cost_per_student(trained_grades, coverage=1.0):
    """Problem 6(a): dollars of training per student for a plan."""
    # TODO (6a)
    return ...


if __name__ == "__main__":
    # Problem 5(a): reproduce the engagement and potential plots for these plans
    plans = {"K-2": [0, 1, 2], "6-8": [6, 7, 8], "10-12": [10, 11, 12], "All": list(range(13))}
    # TODO (5a): simulate each plan, plot E(t) and P(t) (plus B) on two subplots

    # Problem 5(c): convergence study for the K-2 plan
    # TODO (5c): compute J for dt in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005] and
    #            plot |J(dt) - J(0.001)| against dt on log-log axes

    # Problem 6: enumerate all 2**13 plans.  Hint: plan m trains grade g if (m >> g) & 1.
    # TODO (6b-d)
    pass
