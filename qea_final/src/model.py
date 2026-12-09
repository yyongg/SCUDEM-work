"""
model.py -- Teacher training in non-verbal communication: engagement / potential ODE model.

Rebuilt for the QEA3 final project from the SCUDEM XI 2026 (Problem C) work of
Team 26106 (Yixin Zhou, Yoh Morita, Yong Lu; Olin College of Engineering).

Governing equations (t = age in years, 5 <= t <= 25):

    dE/dt = r * u(t) * s_g * (eps - E) - lam * E          (engagement)
    dP/dt = n * (1 + E) * P**theta * (1 - P)              (potential, trained student)
    dB/dt = n * B**theta * (1 - B)                         (potential, baseline student, E = 0)

    J = integral_5^25 [P(t) - B(t)] dt                      (benefit per student, "potential-years")

u(t) is the fraction of a student's teachers who are trained. Grade g (g = 0 for K, ..., 12)
occupies ages [5 + g, 6 + g). A training plan is a 13-bit mask: bit g = 1 means grade g is trained.
"""
import numpy as np

# ---------------------------------------------------------------- parameters
PARAMS = dict(
    r=0.25,       # engagement build-up rate with trained teachers [1/yr]
    lam=0.20,     # engagement fading rate [1/yr]
    eps=1.0,      # maximum engagement [-]
    s_g=0.6,      # responsiveness of every grade [-]
    n=0.25,       # natural growth rate of potential [1/yr]
    theta=1.5,    # strength of "knowledge builds on knowledge" (Matthew effect) [-]
    P0=0.1,       # potential at age 5, for both students [-]
    coverage=1.0, # fraction of a trained grade's teachers who are trained (u value) [-]
    t0=5.0, t1=25.0, dt=0.01,
    cost_per_teacher=2000.0,  # [$]
    class_size=22,            # students per teacher
)
N_GRADES = 13
GRADE_LABELS = ["K"] + [str(g) for g in range(1, 13)]


def time_grid(p=PARAMS):
    n_steps = int(round((p["t1"] - p["t0"]) / p["dt"]))
    return p["t0"] + p["dt"] * np.arange(n_steps + 1)


def u_of_t(masks, t, p=PARAMS):
    """u(t) for each plan. masks: int array (M,). Returns (M, len(t)) array."""
    masks = np.atleast_1d(np.asarray(masks, dtype=np.int64))
    grade = np.floor(t - p["t0"]).astype(np.int64)             # grade index at each time
    in_school = (grade >= 0) & (grade < N_GRADES)
    g = np.clip(grade, 0, N_GRADES - 1)
    trained = (masks[:, None] >> g[None, :]) & 1
    return p["coverage"] * trained * in_school[None, :]


def simulate(masks, p=PARAMS, method="euler"):
    """Forward-Euler integration of (E, P) for every plan in `masks`, and of B.

    Returns t (T,), E (M,T), P (M,T), B (T,). Vectorised over plans so all 8,192
    combinations run in about a second.
    """
    t = time_grid(p)
    U = u_of_t(masks, t, p)
    M, T = U.shape
    dt = p["dt"]
    E = np.zeros((M, T)); P = np.zeros((M, T)); B = np.zeros(T)
    P[:, 0] = p["P0"]; B[0] = p["P0"]
    k = p["r"] * p["s_g"]
    for i in range(T - 1):
        dE = k * U[:, i] * (p["eps"] - E[:, i]) - p["lam"] * E[:, i]
        dP = p["n"] * (1 + E[:, i]) * P[:, i] ** p["theta"] * (1 - P[:, i])
        dB = p["n"] * B[i] ** p["theta"] * (1 - B[i])
        E[:, i + 1] = E[:, i] + dt * dE
        P[:, i + 1] = P[:, i] + dt * dP
        B[i + 1] = B[i] + dt * dB
    return t, E, P, B


def benefit(t, P, B):
    """J = int (P - B) dt, trapezoid rule. P is (M,T)."""
    return np.trapezoid(P - B[None, :], t, axis=1)


def cost_per_student(masks, p=PARAMS):
    """Training cost per student [$]: one trained teacher per trained grade,
    shared by a class of `class_size`, scaled by coverage u."""
    masks = np.atleast_1d(np.asarray(masks, dtype=np.int64))
    n_trained = np.array([bin(int(m)).count("1") for m in masks])
    return n_trained * p["coverage"] * p["cost_per_teacher"] / p["class_size"]


def mask_from_grades(grades):
    return int(sum(1 << g for g in grades))


def label_of_mask(m):
    gs = [GRADE_LABELS[g] for g in range(N_GRADES) if (m >> g) & 1]
    return ",".join(gs) if gs else "none"


def all_plans(p=PARAMS):
    """Simulate all 2^13 plans. Returns masks, cost, J."""
    masks = np.arange(2 ** N_GRADES)
    t, E, P, B = simulate(masks, p)
    return masks, cost_per_student(masks, p), benefit(t, P, B)


def best_per_budget(masks, cost, J):
    """For each distinct cost level (number of trained grades), the plan with the largest J."""
    levels = np.unique(np.round(cost, 6))
    best = []
    for c in levels:
        idx = np.where(np.isclose(cost, c))[0]
        best.append(idx[np.argmax(J[idx])])
    return np.array(best)


# ------------------------------------------------------------ analytic pieces
def engagement_analytic(t, t_on, t_off, p=PARAMS):
    """Closed-form E(t) for one training block [t_on, t_off) starting from E = 0.
    During training: E = E* (1 - exp(-(k+lam)(t - t_on))), E* = k eps / (k + lam), k = r u s_g.
    After training:  E = E(t_off) exp(-lam (t - t_off))."""
    k = p["r"] * p["coverage"] * p["s_g"]
    a = k + p["lam"]
    Estar = k * p["eps"] / a
    E = np.zeros_like(t, dtype=float)
    on = (t >= t_on) & (t < t_off)
    E[on] = Estar * (1 - np.exp(-a * (t[on] - t_on)))
    Eoff = Estar * (1 - np.exp(-a * (t_off - t_on)))
    after = t >= t_off
    E[after] = Eoff * np.exp(-p["lam"] * (t[after] - t_off))
    return E


def baseline_implicit_time(Bv, p=PARAMS):
    """For theta = 3/2 the baseline ODE is separable with w = sqrt(B):
         n (t - t0) = F(B) - F(B0),  F(B) = -2/sqrt(B) + ln[(1 + sqrt(B)) / (1 - sqrt(B))].
    Returns the age t at which the baseline student reaches potential B."""
    assert abs(p["theta"] - 1.5) < 1e-12
    F = lambda b: -2 / np.sqrt(b) + np.log((1 + np.sqrt(b)) / (1 - np.sqrt(b)))
    return p["t0"] + (F(Bv) - F(p["P0"])) / p["n"]


if __name__ == "__main__":
    for lam in (0.0, 0.2):
        p = dict(PARAMS, lam=lam)
        masks, cost, J = all_plans(p)
        print(f"lambda = {lam}")
        for g in (0, 12):
            m = 1 << g
            print(f"  grade {GRADE_LABELS[g]:>2}: J = {J[m]:.4f}  value = {J[m] / cost[m] * 1000:.2f} per $1000")
        print(f"  full K-12: J = {J[-1]:.3f}, cost = ${cost[-1]:.0f}")
