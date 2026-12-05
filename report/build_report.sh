#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

for tool in pandoc tectonic; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Missing tool: $tool. Install dependencies with: brew bundle --file ../Brewfile" >&2
        exit 1
    fi
done

HEADER_TEX="$(mktemp "${TMPDIR:-/tmp}/report_header.XXXXXX.tex")"
trap 'rm -f "$HEADER_TEX"' EXIT

cat <<'EOF' > "$HEADER_TEX"
\usepackage{float}
\usepackage[section]{placeins}
\usepackage{etoolbox}
\usepackage{needspace}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\usepackage{titlesec}

% Strict figure placement and keep tables/code blocks unbroken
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

% Compact heading spacing to fit cleanly within <= 10 pages
\titlespacing*{\section}{0pt}{10pt plus 2pt minus 2pt}{4pt plus 1pt}
\titlespacing*{\subsection}{0pt}{8pt plus 2pt minus 2pt}{3pt plus 1pt}
\setlength{\parskip}{3.5pt}
EOF

compile_report() {
    local input_md="$1"
    local lang="$2"
    local output_pdf="$3"

    pandoc "$input_md" \
        --standalone \
        --pdf-engine=tectonic \
        --include-in-header="$HEADER_TEX" \
        --metadata=lang:"$lang" \
        --variable=geometry:margin=1.65cm,top=1.55cm,bottom=1.65cm \
        --variable=fontsize:10pt \
        --variable=colorlinks:true \
        --variable=linkcolor:teal \
        --variable=urlcolor:teal \
        --output="$output_pdf"
}

TARGET="${1:-all}"
case "$TARGET" in
    en)
        compile_report report_en.md en-US report_en.pdf
        ;;
    fr)
        compile_report report_fr.md fr-FR report_fr.pdf
        ;;
    all)
        compile_report report_en.md en-US report_en.pdf
        compile_report report_fr.md fr-FR report_fr.pdf
        ;;
    *)
        echo "Usage: $0 [en|fr|all]" >&2
        exit 1
        ;;
esac
