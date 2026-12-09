# Who Should We Train? — QEA3 Final Project

Course application + course assignment, adapted from our SCUDEM XI 2026 Problem C submission
(Team 26106: Yixin Zhou, Yoh Morita, Yong Lu; coach Jack Barotta; Olin College of Engineering).

A two-equation ODE model (engagement E driving learning potential P) estimates the long-term
benefit of training teachers in non-verbal communication at any combination of grades K-12,
and compares that benefit with the cost. Result: train from kindergarten upward.

## The website
`site/index.html` is the deliverable: introduction, value, derivation, explanation, analytic and
numerical solution, plots, an in-browser plan explorer, recommendation, limitations, the full course
assignment with fold-out solutions, and downloadable source files. Open it in a browser (equations
render with MathJax, which needs internet), or host the `site/` folder as-is.

**GitHub Pages:** `.github/workflows/pages.yml` (at the repo root) publishes `qea_final/site` on every
push to `main` that changes it. Turn it on once under *Settings → Pages → Source: GitHub Actions*.

## Contents
| Path | What it is |
|---|---|
| `site/index.html` | The website, built from `site/template.html` by `site/build_site.py`. |
| `site/figures/`, `site/downloads/` | Copies of the figures and source files the page shows and links (written by `build_site.py`). |
| `src/model.py` | Model: parameters, vectorised forward-Euler solver, benefit J, cost, enumeration of all 8,192 plans, closed-form pieces. |
| `src/make_figures.py` | Regenerates every figure in `figures/` and `figures/results.json` (all quoted numbers). |
| `assignment/assignment.tex` | Single LaTeX source for the student handout and the solutions. |
| `assignment/assignment.pdf`, `assignment/assignment_solutions.pdf` | Built handout and solutions. |
| `assignment/starter_code.py` | Starter code (TODOs) for students, Problems 5-6. |
| `assignment/solution_code.py` | Completed solution code. |

## Rebuild
```
pip install numpy scipy matplotlib        # plus pandoc (site) and pdflatex (PDFs)
cd src && python make_figures.py          # figures + results.json
cd ../assignment && ./build.sh            # assignment.pdf, assignment_solutions.pdf
cd ../site && python build_site.py        # index.html, figures/, downloads/
```
Edit the report text in `site/template.html` and the assignment in `assignment/assignment.tex`, then
rerun `build_site.py`; never edit `index.html` directly.
