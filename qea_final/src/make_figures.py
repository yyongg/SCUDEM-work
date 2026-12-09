"""
make_figures.py -- the four figures and every number used in the QEA3 report.
Run:  python make_figures.py      (writes ../figures/*.png and ../figures/results.json)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, cumulative_trapezoid

from model import (PARAMS, GRADE_LABELS, N_GRADES, simulate, benefit, cost_per_student,
                   mask_from_grades, label_of_mask, all_plans, best_per_budget,
                   engagement_analytic, baseline_implicit_time, time_grid)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

# ---- style: plain axes, no titles or grid; colours in a fixed order
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, GREY = "#191919", "#8a8a8a"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 9,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
R = {}  # numbers for the report


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)


PLANS = [("K–2", [0, 1, 2]), ("Grades 6–8", [6, 7, 8]), ("Grades 10–12", [10, 11, 12]),
         ("All K–12", list(range(13)))]

# ------------------------------------------------ Fig 1: E(t) and P(t) for four plans
masks = [mask_from_grades(g) for _, g in PLANS]
t, E, P, B = simulate(masks)
Jp = benefit(t, P, B)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for i, (name, g) in enumerate(PLANS):
    ax[0].plot(t, E[i], color=C[i])
    if len(g) == 3:  # closed-form solution for the 3-year blocks, as circles
        Ea = engagement_analytic(t, 5 + g[0], 6 + g[-1])
        ax[0].plot(t[::100], Ea[::100], "o", ms=3.5, mfc="white", mec=C[i])
    ax[1].plot(t, P[i], color=C[i], label=name)
ax[1].plot(t, B, "--", color=GREY, label="No training")
ax[1].legend(loc="upper left")
ax[0].set_ylabel("Engagement E"); ax[1].set_ylabel("Potential P")
for a in ax:
    a.set_xlim(5, 25); a.set_xticks(range(5, 26, 5)); a.set_xlabel("Age (years)")
save(fig, "fig1_trajectories.png")
R["peak_E_3yr"] = float(E[0].max()); R["peak_E_full"] = float(E[3].max())
R["P25"] = {name: float(P[i, -1]) for i, (name, _) in enumerate(PLANS)}; R["B25"] = float(B[-1])
R["J_plans"] = {name: float(Jp[i]) for i, (name, _) in enumerate(PLANS)}
k = PARAMS["r"] * PARAMS["s_g"]
R["E_star"] = k / (k + PARAMS["lam"]); R["tau_on"] = 1 / (k + PARAMS["lam"]); R["tau_off"] = 1 / PARAMS["lam"]

# ------------------------------------------------ Fig 2: phase line of P
n, th = PARAMS["n"], PARAMS["theta"]
Pv = np.linspace(0, 1, 400)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for Ev, col, lab in [(0.0, GREY, "E = 0"), (R["E_star"], C[0], f"E = {R['E_star']:.2f}")]:
    ax.plot(Pv, n * (1 + Ev) * Pv ** th * (1 - Pv), color=col, label=lab)
ax.axhline(0, color=INK, lw=0.8)
ax.plot([0], [0], "o", ms=7, mfc="white", mec=INK, zorder=5, clip_on=False)   # unstable
ax.plot([1], [0], "o", ms=7, color=INK, zorder=5, clip_on=False)               # stable
for x in (0.3, 0.6, 0.85):
    ax.annotate("", xy=(x + 0.05, 0), xytext=(x - 0.05, 0), arrowprops=dict(arrowstyle="->", color=INK))
ax.set_xlabel("Potential P"); ax.set_ylabel("dP/dt (1/yr)"); ax.set_xlim(0, 1)
ax.legend(loc="upper left")
save(fig, "fig2_phase.png")

# ------------------------------------------------ Fig 3: exact baseline + Euler convergence
Bgrid = np.linspace(PARAMS["P0"], 0.565, 200)   # stays below B(25) = 0.5715
tB = baseline_implicit_time(Bgrid)
mask_K2 = mask_from_grades([0, 1, 2])


def rhs(tt, y, mask, p=PARAMS):
    g = int(np.floor(tt - p["t0"]))
    u = p["coverage"] * ((mask >> g) & 1) if 0 <= g < N_GRADES else 0.0
    Ee, Pp, Bb = y
    return [p["r"] * u * p["s_g"] * (p["eps"] - Ee) - p["lam"] * Ee,
            p["n"] * (1 + Ee) * Pp ** p["theta"] * (1 - Pp),
            p["n"] * Bb ** p["theta"] * (1 - Bb)]


def J_reference(mask, p=PARAMS):
    """RK45 (rtol 1e-11), integrated year by year so the switches in u(t) are hit exactly."""
    y = [0.0, p["P0"], p["P0"]]; ts, Ps, Bs = [], [], []
    for a in range(int(p["t0"]), int(p["t1"])):
        sol = solve_ivp(rhs, (a, a + 1), y, args=(mask, p), rtol=1e-11, atol=1e-13,
                        dense_output=True)
        tt = np.linspace(a, a + 1, 2001)
        Y = sol.sol(tt); ts.append(tt); Ps.append(Y[1]); Bs.append(Y[2]); y = sol.y[:, -1]
    ts, Ps, Bs = map(np.concatenate, (ts, Ps, Bs))
    _, idx = np.unique(ts, return_index=True)
    return np.trapezoid(Ps[idx] - Bs[idx], ts[idx])


Jref = J_reference(mask_K2)
dts = np.array([0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002])
errs = []
for d in dts:
    p = dict(PARAMS, dt=d)
    tt, Ee, Pp, Bb = simulate([mask_K2], p)
    errs.append(abs(benefit(tt, Pp, Bb)[0] - Jref))
errs = np.array(errs)
slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
R["J_ref_K2"] = float(Jref); R["euler_err_dt001"] = float(errs[dts == 0.01][0]); R["euler_slope"] = float(slope)
t0, E0, P0_, B0 = simulate([0])
R["baseline_max_err_analytic"] = float(np.max(np.abs(np.interp(tB, t0, B0) - Bgrid)))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(t0, B0, color=C[0], label="Euler, Δt = 0.01")
ax[0].plot(tB[::12], Bgrid[::12], "o", ms=4, mfc="white", mec=INK, label="Exact")
ax[0].set_xlim(5, 25); ax[0].set_xticks(range(5, 26, 5)); ax[0].set_xlabel("Age (years)"); ax[0].set_ylabel("Baseline potential B")
ax[0].legend(loc="upper left")
ax[1].loglog(dts, errs, "o-", color=C[0], ms=4)
ax[1].text(0.02, 0.006, f"slope = {slope:.2f}", color=INK)
ax[1].set_xlabel("Time step Δt (years)"); ax[1].set_ylabel("Euler error in J")
save(fig, "fig3_verification.png")

# ------------------------------------------------ all 8,192 plans, two decay rates (figure for λ = 0.2)
for lam in (0.0, 0.2):
    p = dict(PARAMS, lam=lam)
    mk, cost, J = all_plans(p)
    best = best_per_budget(mk, cost, J)
    single = np.array([1 << g for g in range(N_GRADES)])
    vfm = J[single] / cost[single] * 1000
    R[f"lam{lam}"] = dict(J_single=J[single].tolist(), value_per_1000=vfm.tolist(), J_full=float(J[-1]),
                          cost_full=float(cost[-1]), best=[label_of_mask(int(m)) for m in best],
                          best_J=J[best].tolist(), best_cost=cost[best].tolist(),
                          ratio_K_12=float(vfm[0] / vfm[-1]))
    if lam != 0.2:
        continue
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].scatter(cost, J, s=3, color="#c9c9c9", label="All plans", rasterized=True)
    ax[0].plot(cost[best], J[best], "o-", color=C[1], ms=4, label="Best plan for each budget")
    ax[0].set_xlabel("Cost ($ per student)"); ax[0].set_ylabel("Benefit J (potential-years)")
    ax[0].legend(loc="lower right")
    ax[1].bar(range(N_GRADES), vfm, color=C[0], width=0.7)
    ax[1].set_xticks(range(N_GRADES), GRADE_LABELS)
    ax[1].set_xlabel("Single trained grade"); ax[1].set_ylabel("Benefit per $1,000")
    save(fig, "fig5_cost_benefit_lam02.png")

# ------------------------------------------------ numbers only: why early grades win (kernel w(s))
# Linearise P = B + δ for small E:  δ' = a(t) δ + n g(B) E,  a = n[θB^(θ-1)(1-B) - B^θ],  g = B^θ(1-B)
# => J ≈ ∫ w(s) E(s) ds  with  w(s) = n g(B(s)) ∫_s^25 exp(∫_s^τ a) dτ.
tg, _, _, Bt = simulate([0])
a_t = n * (th * Bt ** (th - 1) * (1 - Bt) - Bt ** th)
expA = np.exp(cumulative_trapezoid(a_t, tg, initial=0))            # exp(∫_5^t a)
inner = cumulative_trapezoid(expA[::-1], tg[::-1], initial=0)[::-1] * -1   # ∫_s^25 e^{A(τ)} dτ
w = n * Bt ** th * (1 - Bt) * inner / expA
R["w_peak_age"] = float(tg[np.argmax(w)])
_, Es, _, _ = simulate([1 << g for g in range(N_GRADES)])
J_lin = np.trapezoid(Es * w[None, :], tg, axis=1)
J_full = np.array(R["lam0.2"]["J_single"])
R["kernel_max_rel_err"] = float(np.max(np.abs(J_lin - J_full) / J_full))

# ------------------------------------------------ numbers only: parameter sweep of J_K / J_12
lams = np.linspace(0, 0.5, 11); ths = np.linspace(1.0, 2.0, 11)
ratio = np.zeros((len(ths), len(lams)))
for i, thv in enumerate(ths):
    for j, lv in enumerate(lams):
        p = dict(PARAMS, lam=lv, theta=thv)
        tt, Ee, Pp, Bb = simulate([1, 1 << 12], p)
        Jv = benefit(tt, Pp, Bb); ratio[i, j] = Jv[0] / Jv[1]
R["sweep_ratio_min"] = float(ratio.min()); R["sweep_ratio_max"] = float(ratio.max())

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(R, f, indent=1)
print(json.dumps({k: v for k, v in R.items() if not k.startswith("lam")}, indent=1))
for k in ("lam0.0", "lam0.2"):
    print(k, "ratio", R[k]["ratio_K_12"], "vfm", [round(v, 2) for v in R[k]["value_per_1000"]],
          "J_full", R[k]["J_full"], "best", R[k]["best"][:6])
