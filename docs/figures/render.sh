#!/usr/bin/env bash
# Render a flowchart of the documentation, light and dark, to docs/_static/.
#
#   docs/figures/render.sh crunja_run.tikz [sans|serif]
#
# The figures are drawn with TikZiT (https://tikzit.github.io); their styles are in
# crunja.tikzstyles. Needs pdftocairo, and pdflatex with the packages standalone, tikzit,
# tgheros and sfmath (sans) or lmodern (serif).
# - Font: set here, not in the figure. sans fits the pages of the documentation;
#   serif (Latin Modern) is for a paper, its files stay in docs/_build/figures/.
# - Theme: the dark version is the same figure with other colours. Its style file is
#   made here from crunja.tikzstyles by the colour table below, so sizes and shapes
#   cannot drift apart. Neither version has a background.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
figure="$(basename "${1:?usage: render.sh <figure>.tikz [sans|serif]}")"
font="${2:-sans}"
out="$here/../_build/figures"
mkdir -p "$out"

case "$font" in
  sans) fonts='\usepackage{tgheros}\renewcommand{\familydefault}{\sfdefault}\usepackage[helvet]{sfmath}' ;;
  serif) fonts='\usepackage{lmodern}' ;;
  *) echo "font must be sans or serif, not '$font'" >&2; exit 2 ;;
esac

rgb() { printf '{rgb,255: red,%s; green,%s; blue,%s}' "$1" "$2" "$3"; }

# light colour -> dark colour
sed -e "s/draw=black/draw=$(rgb 230 230 230)/g" \
    -e "s/text=black/text=$(rgb 230 230 230)/g" \
    -e "s/fill=white/fill=$(rgb 38 43 51)/g" \
    -e "s/fill=$(rgb 173 216 230)/fill=$(rgb 31 90 115)/g" \
    -e "s/fill=$(rgb 250 160 160)/fill=$(rgb 138 58 58)/g" \
    -e "s/fill=$(rgb 217 217 217)/fill=$(rgb 74 79 87)/g" \
    -e "s/draw=$(rgb 110 110 110)/draw=$(rgb 154 160 166)/g" \
    "$here/crunja.tikzstyles" > "$out/dark.tikzstyles"
# Every colour of the light file must be in the table above.
allowed="$(rgb 230 230 230)|$(rgb 38 43 51)|$(rgb 31 90 115)|$(rgb 138 58 58)|$(rgb 74 79 87)|$(rgb 154 160 166)"
left="$(grep '^\\tikzstyle' "$out/dark.tikzstyles" \
        | grep -oE '(fill|draw|text)=(\{[^}]*\}|[a-z]+)' \
        | grep -vE "=(none|$allowed)\$" || true)"
if [ -n "$left" ]; then
  echo "colours without a dark counterpart in the table of render.sh:" >&2
  echo "$left" | sort -u >&2
  exit 1
fi
cp "$here/crunja.tikzstyles" "$out/light.tikzstyles"

cd "$out"
for theme in light dark; do
  name="$(basename "$figure" .tikz)_${font}_$theme"
  cat > "$name.tex" <<TEX
\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
$fonts
\usepackage{amsmath}
\usepackage{tikzit}
\input{$theme.tikzstyles}
\tikzset{every picture/.append style={x=0.5cm, y=0.5cm}} % the scale of TikZiT
\begin{document}
\input{../../figures/$figure}
\end{document}
TEX
  pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" > "$name.out" \
    || { tail -30 "$name.out" >&2; exit 1; }
  if [ "$font" = sans ]; then
    result="$here/../_static/$(basename "$figure" .tikz)_$theme.svg"
    mkdir -p "$(dirname "$result")"
    pdftocairo -svg "$name.pdf" "$result"
  else
    result="$name.pdf"
  fi
  realpath "$result"
done
