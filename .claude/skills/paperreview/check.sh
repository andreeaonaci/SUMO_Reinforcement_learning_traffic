#!/bin/bash
# Mechanical checks for paper/main.tex (the paperreview skill, step 1).
#   bash .claude/skills/paperreview/check.sh [paper/main.tex]
# Compiles twice, then reports everything a reader would see as "??" or a dangling item.
set -u
TEX=${1:-paper/main.tex}
DIR=$(dirname "$TEX"); BASE=$(basename "$TEX" .tex)
cd "$DIR" || exit 1
pdflatex -interaction=nonstopmode "$BASE.tex" > /dev/null 2>&1
pdflatex -interaction=nonstopmode "$BASE.tex" > /dev/null 2>&1
LOG=$BASE.log
echo "== pages: $(pdfinfo "$BASE.pdf" 2>/dev/null | awk '/^Pages/ {print $2}')"
echo "== LaTeX errors:"; grep -E "^!" "$LOG" | sort | uniq -c || true
echo "== undefined references / citations:"; grep -E "undefined" "$LOG" | sort -u || true
echo "== '??' visible in the PDF:"; pdftotext "$BASE.pdf" - | grep -n "??" || echo "  none"
echo "== labels never referenced:"
for l in $(grep -o '\\label{[^}]*}' "$BASE.tex" | sed 's/\\label{\(.*\)}/\1/' | sort -u); do
  grep -q "ref{$l}\|eqref{$l}" "$BASE.tex" || echo "  $l"
done
echo "== references to labels that do not exist:"
for r in $(grep -o '\\\(eq\)\?ref{[^}]*}' "$BASE.tex" | sed 's/.*{\(.*\)}/\1/' | sort -u); do
  grep -q "label{$r}" "$BASE.tex" || echo "  $r"
done
echo "== bibitems never cited:"
for b in $(grep -o '\\bibitem{[^}]*}' "$BASE.tex" | sed 's/\\bibitem{\(.*\)}/\1/'); do
  grep -o '\\cite{[^}]*}' "$BASE.tex" | tr ',' '\n' | sed 's/.*{//;s/}//;s/ //g' | grep -qx "$b" || echo "  $b"
done
echo "== citations with no bibitem:"
for c in $(grep -o '\\cite{[^}]*}' "$BASE.tex" | sed 's/\\cite{//;s/}//' | tr ',' '\n' | tr -d ' ' | sort -u); do
  grep -q "bibitem{$c}" "$BASE.tex" || echo "  $c"
done
echo "== overfull boxes > 5pt:"; grep -E "Overfull \\\\hbox \(([5-9]|[0-9]{2,})\." "$LOG" | head || true
echo "== TODO / FIXME left in the source:"; grep -n "TODO\|FIXME\|XXX" "$BASE.tex" || echo "  none"
