"""
QEA3 Day Assignment -- "Who should we train?"  SOLUTION code.

Run: python solution_code.py   (about 30 s; the 8,192-plan loop dominates)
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
        dE = r * u * s_g * (eps - E[i]) - lam * E[i]          # build-up (ceiling) minus fading
        dP = n * (1 + E[i]) * P[i] ** theta * (1 - P[i])       # engagement boosts natural growth
        dB = n * B[i] ** theta * (1 - B[i])                    # same law with E = 0
        E[i + 1] = E[i] + dt * dE
        P[i + 1] = P[i] + dt * dP
        B[i + 1] = B[i] + dt * dB
    return t, E, P, B


def benefit(t, P, B):
    """Problem 5(b): J = integral of (P - B) dt from age 5 to 25 (use np.trapezoid)."""
    return np.trapezoid(P - B, t)


def cost_per_student(trained_grades, coverage=1.0):
    """Problem 6(a): dollars of training per student for a plan."""
    # one trained teacher per trained grade, shared by a class, scaled by coverage
    return len(trained_grades) * coverage * COST_PER_TEACHER / CLASS_SIZE


if __name__ == "__main__":
    plans = {"K-2": [0, 1, 2], "6-8": [6, 7, 8], "10-12": [10, 11, 12], "All": list(range(13))}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, g in plans.items():
        t, E, P, B = simulate(g)
        ax[0].plot(t, E, label=name); ax[1].plot(t, P, label=f"{name}: J = {benefit(t, P, B):.3f}")
    ax[1].plot(t, B, "k--", label="baseline B")
    ax[0].set(xlabel="age (yr)", ylabel="E"); ax[1].set(xlabel="age (yr)", ylabel="P")
    ax[0].legend(); ax[1].legend(); fig.tight_layout(); fig.savefig("sol_5a.png")

    # 5(c) convergence
    t, E, P, B = simulate([0, 1, 2], dt=0.001); Jref = benefit(t, P, B)
    dts = np.array([0.2, 0.1, 0.05, 0.02, 0.01, 0.005])
    err = []
    for d in dts:
        t, E, P, B = simulate([0, 1, 2], dt=d)
        err.append(abs(benefit(t, P, B) - Jref))
    err = np.array(err)
    print("5(c) observed order:", np.polyfit(np.log(dts), np.log(err), 1)[0])
    fig, ax = plt.subplots(); ax.loglog(dts, err, "o-"); ax.set(xlabel="dt", ylabel="|J - J_ref|")
    fig.savefig("sol_5c.png")

    # 6(b) value for money of each single grade
    for g in range(N_GRADES):
        t, E, P, B = simulate([g]); J = benefit(t, P, B)
        print(f"6(b) grade {g:2d}: J = {J:.4f}, per $1000 = {1000 * J / cost_per_student([g]):.2f}")

    # 6(c) all plans, best plan for each budget
    results = []
    for m in range(2 ** N_GRADES):
        g = [k for k in range(N_GRADES) if (m >> k) & 1]
        t, E, P, B = simulate(g, dt=0.02)          # dt = 0.02 keeps this loop quick; error ~ 0.2 %
        results.append((cost_per_student(g), benefit(t, P, B), g))
    for k in range(N_GRADES + 1):
        c, J, g = max((x for x in results if len(x[2]) == k), key=lambda x: x[1])
        print(f"6(c) {k:2d} grades (${c:7.2f}/student): best = {g}, J = {J:.3f}")
