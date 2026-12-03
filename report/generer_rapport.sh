#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

for outil in pandoc tectonic; do
    if ! command -v "$outil" >/dev/null 2>&1; then
        echo "Outil manquant : $outil. Installe les outils avec : brew bundle --file ../Brewfile" >&2
        exit 1
    fi
done

HEADER_TEX="$(mktemp "${TMPDIR:-/tmp}/rapport_header.XXXXXX.tex")"
trap 'rm -f "$HEADER_TEX"' EXIT

cat <<'EOF' > "$HEADER_TEX"
\usepackage{float}
\usepackage[section]{placeins}
\usepackage{etoolbox}
\usepackage{needspace}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\usepackage{titlesec}

% Placement strict des figures et absence de coupure des tableaux
\makeatletter
\def\fps@figure{htbp}
\makeatother
\BeforeBeginEnvironment{longtable}{\needspace{11\baselineskip}\footnotesize\renewcommand{\arraystretch}{1.12}}
\BeforeBeginEnvironment{figure}{\needspace{14\baselineskip}}
\BeforeBeginEnvironment{Shaded}{\needspace{12\baselineskip}}
\setlength{\LTpre}{5pt}
\setlength{\LTpost}{6pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}

% Espacement sobre des titres pour tenir proprement en <= 10 pages
\titlespacing*{\section}{0pt}{10pt plus 2pt minus 2pt}{4pt plus 1pt}
\titlespacing*{\subsection}{0pt}{8pt plus 2pt minus 2pt}{3pt plus 1pt}
\setlength{\parskip}{3.5pt}
EOF

pandoc rapport.md \
    --standalone \
    --pdf-engine=tectonic \
    --include-in-header="$HEADER_TEX" \
    --metadata=lang:fr-FR \
    --variable=geometry:margin=1.65cm,top=1.55cm,bottom=1.65cm \
    --variable=fontsize:10pt \
    --variable=colorlinks:true \
    --variable=linkcolor:teal \
    --variable=urlcolor:teal \
    --output=../HAMADOUCHE_YACINE.pdf
