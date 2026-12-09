"""
make_figures.py -- every figure and number used in the QEA3 report.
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

# ---- style: validated categorical order (blue, orange, aqua, yellow), recessive chrome
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 11,
    "axes.titleweight": "normal", "axes.titlelocation": "left",
})
R = {}  # numbers for the report


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)


PLANS = [("K–2", [0, 1, 2]), ("Grades 6–8", [6, 7, 8]), ("Grades 10–12", [10, 11, 12]),
         ("All K–12", list(range(13)))]

# ------------------------------------------------ Fig 1: E(t) and P(t), numeric + analytic
masks = [mask_from_grades(g) for _, g in PLANS]
t, E, P, B = simulate(masks)
Jp = benefit(t, P, B)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, (name, g) in enumerate(PLANS):
    ax[0].plot(t, E[i], color=C[i], label=name)
    if len(g) == 3:  # closed-form overlay for the 3-year blocks
        Ea = engagement_analytic(t, 5 + g[0], 6 + g[-1])
        ax[0].plot(t[::100], Ea[::100], "o", ms=4, mfc="white", mec=C[i])
    ax[1].plot(t, P[i], color=C[i], label=f"{name} (J = {Jp[i]:.2f})")
ax[1].plot(t, B, "--", color=BASE, label="Baseline B (no training)")
for a in ax:
    a.axvspan(5, 18, color="#f3f3f3", zorder=0); a.set_xlim(5, 25); a.set_xlabel("Age t (years)")
ax[0].plot([], [], "o", mfc="white", mec=INK2, label="closed-form solution")
ax[0].set_ylabel("Engagement E"); ax[0].set_title("Engagement responds to each training block")
ax[1].set_ylabel("Potential P"); ax[1].set_title("Potential pulls ahead of the baseline")
ax[0].set_ylim(0, 0.5); ax[1].set_ylim(0, 0.9)
ax[0].legend(loc="upper right", fontsize=8.5); ax[1].legend(loc="upper left", fontsize=8.5)
ax[0].text(5.2, 0.47, "school years (shaded)", color=INK2, fontsize=8)
save(fig, "fig1_trajectories.png")
R["peak_E_3yr"] = float(E[0].max()); R["peak_E_full"] = float(E[3].max())
R["P25"] = {name: float(P[i, -1]) for i, (name, _) in enumerate(PLANS)}; R["B25"] = float(B[-1])
R["J_plans"] = {name: float(Jp[i]) for i, (name, _) in enumerate(PLANS)}
k = PARAMS["r"] * PARAMS["s_g"]
R["E_star"] = k / (k + PARAMS["lam"]); R["tau_on"] = 1 / (k + PARAMS["lam"]); R["tau_off"] = 1 / PARAMS["lam"]

# ------------------------------------------------ Fig 2: phase line of P and (E, P) phase plane
n, th = PARAMS["n"], PARAMS["theta"]
Pv = np.linspace(0, 1, 400)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for Ev, col, lab in [(0.0, BASE, "E = 0 (baseline)"), (R["E_star"], C[0], f"E = E* = {R['E_star']:.2f}")]:
    ax[0].plot(Pv, n * (1 + Ev) * Pv ** th * (1 - Pv), color=col, label=lab)
ax[0].axhline(0, color=INK2, lw=1)
ax[0].plot([0], [0], "o", ms=8, mfc="white", mec=INK, zorder=5)
ax[0].plot([1], [0], "o", ms=8, color=INK, zorder=5)
for x in (0.3, 0.6, 0.85):
    ax[0].annotate("", xy=(x + 0.05, 0), xytext=(x - 0.05, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
ax[0].text(0.02, 0.012, "P = 0: unstable\n(non-hyperbolic)", fontsize=8, color=INK2)
ax[0].text(0.80, 0.012, "P = 1: stable", fontsize=8, color=INK2)
ax[0].set_xlabel("Potential P"); ax[0].set_ylabel("dP/dt  (1/yr)"); ax[0].set_xlim(0, 1)
ax[0].set_title("Phase line: engagement scales the growth rate"); ax[0].legend(loc="upper left", fontsize=8.5)
# phase plane trajectories with E-nullcline info
for i, (name, _) in enumerate(PLANS):
    ax[1].plot(P[i], E[i], color=C[i], label=name)
    ax[1].plot(P[i, -1], E[i, -1], "o", color=C[i], ms=6)
ax[1].plot(B, np.zeros_like(B), "--", color=BASE, label="Baseline (E ≡ 0)")
ax[1].axhline(R["E_star"], color=INK2, lw=1, ls=":")
ax[1].text(0.11, R["E_star"] + 0.01, "E* = rs/(rs+λ): fixed point while u = 1", fontsize=8, color=INK2)
ax[1].set_xlabel("Potential P"); ax[1].set_ylabel("Engagement E"); ax[1].set_xlim(0.05, 0.9); ax[1].set_ylim(-0.02, 0.5)
ax[1].set_title("Phase plane (P, E), ages 5→25"); ax[1].legend(loc="center right", fontsize=8.5)
save(fig, "fig2_phase.png")

# ------------------------------------------------ Fig 3: analytic baseline + Euler convergence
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

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(t0, B0, color=C[0], label="Forward Euler, Δt = 0.01 yr")
ax[0].plot(tB[::12], Bgrid[::12], "o", ms=5, mfc="white", mec=INK, label="Exact (implicit) solution")
early = PARAMS["P0"] ** -0.5 - n * (t0 - 5) / 2
ax[0].plot(t0[early > 0.3], early[early > 0.3] ** -2.0, ":", color=C[1], label="Small-P approx. (P^1.5 only)")
ax[0].set_ylim(0, 0.7); ax[0].set_xlim(5, 25)
ax[0].set_xlabel("Age t (years)"); ax[0].set_ylabel("Baseline potential B")
ax[0].set_title("Baseline student: numeric vs exact"); ax[0].legend(loc="upper left", fontsize=8.5)
ax[1].loglog(dts, errs, "o-", color=C[0], label=f"Euler error in J (slope ≈ {slope:.2f})")
ax[1].loglog(dts, errs[-1] * dts / dts[-1], "--", color=BASE, label="first-order reference, ∝ Δt")
ax[1].axvline(0.01, color=INK2, lw=1, ls=":"); ax[1].text(0.0105, errs.min() * 1.2, "Δt used", fontsize=8, color=INK2)
ax[1].set_xlabel("Time step Δt (years)"); ax[1].set_ylabel("|J_Euler − J_RK45|  (potential-years)")
ax[1].set_title("Forward Euler converges at first order (K–2 plan)"); ax[1].legend(loc="upper left", fontsize=8.5)
save(fig, "fig3_verification.png")

# ------------------------------------------------ Fig 4 & 5: all 8,192 plans, two decay rates
for lam in (0.0, 0.2):
    p = dict(PARAMS, lam=lam)
    mk, cost, J = all_plans(p)
    best = best_per_budget(mk, cost, J)
    single = np.array([1 << g for g in range(N_GRADES)])
    vfm = J[single] / cost[single] * 1000
    key = f"lam{lam}"
    R[key] = dict(J_single=J[single].tolist(), value_per_1000=vfm.tolist(), J_full=float(J[-1]),
                  cost_full=float(cost[-1]), best=[label_of_mask(int(m)) for m in best],
                  best_J=J[best].tolist(), best_cost=cost[best].tolist(),
                  ratio_K_12=float(vfm[0] / vfm[-1]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    jit = (np.random.default_rng(0).random(len(cost)) - 0.5) * 12
    ax[0].scatter(cost + jit, J, s=3, color="#c9c9c9", label="All 8,192 plans", rasterized=True)
    ax[0].plot(cost[best], J[best], "o-", color=C[7], ms=5, label="Best plan for each budget")
    for j, m in enumerate(best[1:7], start=1):
        ax[0].annotate(label_of_mask(int(m)), (cost[m], J[m]), xytext=(6, -12), textcoords="offset points",
                       fontsize=7.5, color=INK)
    ax[0].set_xlabel("Training cost ($ per student)"); ax[0].set_ylabel("Benefit J (potential-years)")
    ax[0].set_title(f"Benefit vs cost, λ = {lam}/yr"); ax[0].legend(loc="lower right", fontsize=8.5)
    ax[1].bar(range(N_GRADES), vfm, color=C[0], width=0.75)
    ax[1].set_xticks(range(N_GRADES), GRADE_LABELS); ax[1].grid(axis="x", visible=False)
    for g in (0, 12):
        ax[1].text(g, vfm[g] + vfm.max() * 0.02, f"{vfm[g]:.1f}", ha="center", fontsize=8.5, color=INK)
    ax[1].set_xlabel("Single trained grade"); ax[1].set_ylabel("Benefit per $1,000 (potential-years)")
    ax[1].set_title("Value for money of training one grade")
    save(fig, f"fig{4 if lam == 0 else 5}_cost_benefit_lam{str(lam).replace('.', '')}.png")

# ------------------------------------------------ Fig 6: why early? sensitivity kernel w(s)
# Linearise P = B + δ for small E:  δ' = a(t) δ + n g(B) E,  a = n[θB^(θ-1)(1-B) - B^θ],  g = B^θ(1-B)
# => J ≈ ∫ w(s) E(s) ds  with  w(s) = n g(B(s)) ∫_s^25 exp(∫_s^τ a) dτ.
tg, _, _, Bt = simulate([0])
a_t = n * (th * Bt ** (th - 1) * (1 - Bt) - Bt ** th)
A = cumulative_trapezoid(a_t, tg, initial=0)            # ∫_5^t a
expA = np.exp(A)
inner = cumulative_trapezoid(expA[::-1], tg[::-1], initial=0)[::-1] * -1   # ∫_s^25 e^{A(τ)} dτ
w = n * Bt ** th * (1 - Bt) * inner / expA
gr = n * Bt ** th * (1 - Bt); horizon = inner / expA
R["w_peak_age"] = float(tg[np.argmax(w)])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(tg, w / w.max(), color=C[0], label="w(s): total weight (normalised)")
ax[0].plot(tg, gr / gr.max(), color=C[1], label="n g(B): immediate boost (normalised)")
ax[0].plot(tg, horizon / horizon.max(), color=C[2], label="amplified horizon (normalised)")
ax[0].axvspan(5, 18, color="#f3f3f3", zorder=0); ax[0].set_xlim(5, 25)
ax[0].set_xlabel("Age s when engagement occurs"); ax[0].set_ylabel("Relative value")
ax[0].set_title("Value of one unit of engagement at age s"); ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
# kernel prediction vs full nonlinear J for single grades
_, Es, _, _ = simulate([1 << g for g in range(N_GRADES)])
J_lin = np.trapezoid(Es * w[None, :], tg, axis=1)
J_full = np.array(R["lam0.2"]["J_single"])
R["kernel_max_rel_err"] = float(np.max(np.abs(J_lin - J_full) / J_full))
x = np.arange(N_GRADES)
ax[1].bar(x - 0.2, J_full, 0.38, color=C[0], label="Full nonlinear simulation")
ax[1].bar(x + 0.2, J_lin, 0.38, color=C[1], label="Linearised ∫ w(s) E(s) ds")
ax[1].set_xticks(x, GRADE_LABELS); ax[1].grid(axis="x", visible=False)
ax[1].set_xlabel("Single trained grade"); ax[1].set_ylabel("Benefit J (potential-years)")
ax[1].set_title("Linearisation predicts the per-grade benefit"); ax[1].legend(loc="upper right", fontsize=8.5)
save(fig, "fig6_sensitivity_kernel.png")

# ------------------------------------------------ Fig 7: parameter sweep (future work item)
lams = np.linspace(0, 0.5, 11); ths = np.linspace(1.0, 2.0, 11)
ratio = np.zeros((len(ths), len(lams)))
for i, thv in enumerate(ths):
    for j, lv in enumerate(lams):
        p = dict(PARAMS, lam=lv, theta=thv)
        tt, Ee, Pp, Bb = simulate([1, 1 << 12], p)
        Jv = benefit(tt, Pp, Bb); ratio[i, j] = Jv[0] / Jv[1]
R["sweep_ratio_min"] = float(ratio.min()); R["sweep_ratio_max"] = float(ratio.max())
from matplotlib.colors import LinearSegmentedColormap
blues = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(6.2, 4.4))
im = ax.imshow(ratio, origin="lower", aspect="auto", cmap=blues,
               extent=[lams[0] - 0.025, lams[-1] + 0.025, ths[0] - 0.05, ths[-1] + 0.05])
cs = ax.contour(lams, ths, ratio, levels=[3, 4, 5, 8], colors=INK, linewidths=0.8)
ax.clabel(cs, fmt="%g×", fontsize=8)
ax.plot(PARAMS["lam"], PARAMS["theta"], "*", ms=14, color=C[3], mec=INK, label="base case")
ax.grid(False); ax.set_xlabel("Engagement fading rate λ (1/yr)"); ax.set_ylabel("Matthew-effect exponent θ")
ax.set_title("Benefit of training K ÷ benefit of training grade 12")
fig.colorbar(im, ax=ax, label="J_K / J_12"); ax.legend(loc="upper right", fontsize=8.5)
save(fig, "fig7_parameter_sweep.png")

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(R, f, indent=1)
print(json.dumps({k: v for k, v in R.items() if not k.startswith("lam")}, indent=1))
for k in ("lam0.0", "lam0.2"):
    print(k, "ratio", R[k]["ratio_K_12"], "vfm", [round(v, 2) for v in R[k]["value_per_1000"]],
          "J_full", R[k]["J_full"], "best", R[k]["best"][:6])
