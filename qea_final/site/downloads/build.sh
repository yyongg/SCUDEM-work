#!/bin/sh
# Builds the student handout and the solutions from the single source assignment.tex
pdflatex -interaction=nonstopmode -jobname=assignment assignment.tex >/dev/null
pdflatex -interaction=nonstopmode -jobname=assignment assignment.tex >/dev/null
pdflatex -interaction=nonstopmode -jobname=assignment_solutions "\def\withsolutions{1}\input{assignment.tex}" >/dev/null
pdflatex -interaction=nonstopmode -jobname=assignment_solutions "\def\withsolutions{1}\input{assignment.tex}" >/dev/null
rm -f *.aux *.log *.out
