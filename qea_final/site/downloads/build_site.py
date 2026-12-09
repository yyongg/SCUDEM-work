"""Builds index.html from template.html, the assignment LaTeX (via pandoc) and figures/results.json,
and copies the figures and downloadable source files next to it, so site/ can be hosted as-is
(GitHub Pages, any static host, or opened locally)."""
import json, re, subprocess, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
read = lambda *p: open(os.path.join(*p), encoding="utf-8").read()

# ---- assignment: LaTeX -> HTML, solutions folded under each problem
tex = read(ROOT, "assignment", "assignment.tex")
body = tex[tex.index("\\section*{Problem 1"):tex.index("\\end{document}")]
for k, v in {"eq:E": "1", "eq:P": "2", "eq:B": "3", "eq:J": "4"}.items():
    body = body.replace("\\eqref{%s}" % k, "(" + v + ")")
body = body.replace("\\dd", "\\mathrm{d}")
body = re.sub(r"\\centerline\{\\includegraphics\[[^\]]*\]\{([^}]*)\}\}", r"\\includegraphics{\1}", body)
body = body.replace("\\begin{solution}", "\n\nSOLSTART\n\n").replace("\\end{solution}", "\n\nSOLEND\n\n")
src = "\\documentclass{article}\\begin{document}\n" + body + "\\end{document}"
h = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathjax"], input=src.encode("utf-8"),
                   capture_output=True, check=True).stdout.decode("utf-8")
h = h.replace("<p>SOLSTART</p>", '<details class="sol"><summary>Show solution</summary><div class="solbody">')
h = h.replace("<p>SOLEND</p>", "</div></details>")
ALT = {"fig1_trajectories.png": "Engagement and potential against age for four training plans",
       "fig2_phase.png": "Phase line of potential growth and trajectories in the potential-engagement plane",
       "fig3_verification.png": "Euler solution against the exact baseline, and the Euler error converging at first order",
       "fig4_cost_benefit_lam00.png": "Benefit against cost for all 8,192 plans and value for money by grade, no fading",
       "fig5_cost_benefit_lam02.png": "Benefit against cost for all 8,192 plans and value for money by grade, with fading",
       "fig6_sensitivity_kernel.png": "Value of engagement by age and the linearised prediction of each single-grade benefit"}
h = h.replace(' alt="image"', "")
h = re.sub(r'<img\s+src="([^"]+)"', lambda m: '<img loading="lazy" alt="%s" src="figures/%s"' % (
    ALT.get(os.path.basename(m.group(1)), "Solution figure"), os.path.basename(m.group(1))), h)
h = re.sub(r'<h1[^>]*id="([^"]*)"[^>]*>', r'<h3 id="\1">', h).replace("</h1>", "</h3>")

# ---- figures and downloads
R = json.loads(read(ROOT, "figures", "results.json"))
for sub in ("figures", "downloads"):
    os.makedirs(os.path.join(HERE, sub), exist_ok=True)
for f in os.listdir(os.path.join(ROOT, "figures")):
    if f.endswith(".png"):
        shutil.copy(os.path.join(ROOT, "figures", f), os.path.join(HERE, "figures", f))
DOWNLOADS = ["src/model.py", "src/make_figures.py", "figures/results.json",
             "assignment/assignment.tex", "assignment/build.sh", "assignment/assignment.pdf",
             "assignment/assignment_solutions.pdf", "assignment/starter_code.py",
             "assignment/solution_code.py", "site/build_site.py", "site/template.html"]
for rel in DOWNLOADS:
    shutil.copy(os.path.join(ROOT, *rel.split("/")), os.path.join(HERE, "downloads", os.path.basename(rel)))

# ---- fill the template
t = read(HERE, "template.html")
t = t.replace("{{ASSIGNMENT}}", h)
t = t.replace("{{VFM0}}", json.dumps([round(v, 3) for v in R["lam0.0"]["value_per_1000"]]))
t = t.replace("{{VFM2}}", json.dumps([round(v, 3) for v in R["lam0.2"]["value_per_1000"]]))
with open(os.path.join(HERE, "index.html"), "w", encoding="utf-8", newline="\n") as f:
    f.write(t)
print("wrote index.html", len(t))
