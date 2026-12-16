"""Shared LaTeX typesetting and vector figure helpers for the Coke materials."""
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tex_text(value):
    """Escape prose and table values without damaging URLs or known formulas."""
    text = str(value).replace("–", "--").replace("—", "---").replace("’", "'")
    maths = []
    patterns = [
        (r"lambda_i\s*>=\s*lambda_1\s*/\s*10", r"\(\lambda_i\geq\lambda_1/10\)"),
        (r"lambda_1\s*/\s*lambda_k\s*<=\s*10", r"\(\lambda_1/\lambda_k\leq10\)"),
        (r"Z'Z/\(n-1\)", r"\(\mathbf Z^{\mathsf T}\mathbf Z/(n-1)\)"),
    ]
    for pattern, formula in patterns:
        def reserve(match, formula=formula):
            maths.append(formula)
            return f"@@MATH{len(maths)-1}@@"
        text = re.sub(pattern, reserve, text)
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
                    "$": r"\$", "#": r"\#", "_": r"\_\allowbreak{}",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}", ">": r"\textgreater{}", "<": r"\textless{}"}
    parts = []
    for segment in re.split(r"(https?://[^\s]+)", text):
        if segment.startswith(("http://", "https://")):
            url = segment.rstrip(".,;")
            parts.append(r"\url{" + url + "}" + segment[len(url):])
        else:
            parts.append("".join(replacements.get(char, char) for char in segment))
    result = "".join(parts)
    for i, formula in enumerate(maths):
        result = result.replace(f"@@MATH{i}@@", formula)
    return result


def latex_table(headers, rows, fractions, *, long=False, caption=None, label=None):
    """Use wrapping columns at a stable size; never resize a table to hide overflow."""
    fractions = np.asarray(fractions, dtype=float)
    fractions /= fractions.sum()
    columns = "@{}" + "".join(r">{\RaggedRight\arraybackslash}p{" + f"{f:.5f}" + r"\tablecontentwidth}" for f in fractions) + "@{}"
    head = " & ".join(r"\textbf{" + tex_text(h) + "}" for h in headers) + r" \\"
    content = [r"\begingroup", r"\setlength{\tabcolsep}{4pt}",
               r"\setlength{\tablecontentwidth}{\dimexpr\linewidth-" + str(2*(len(headers)-1)) + r"\tabcolsep\relax}"]
    if long:
        content += [r"\fontsize{9.5}{12}\selectfont", r"\begin{longtable}{" + columns + "}"]
        if caption:
            content.append(r"\caption{" + tex_text(caption) + "}" + (r"\label{" + label + "}" if label else "") + r"\\")
        content += [r"\toprule", head, r"\midrule\endfirsthead", r"\toprule", head,
                    r"\midrule\endhead", r"\bottomrule\endfoot", r"\bottomrule\endlastfoot"]
    else:
        content += [r"\renewcommand{\arraystretch}{1.2}", r"\begin{tabular}{" + columns + "}", r"\toprule", head, r"\midrule"]
    content += [" & ".join(tex_text(v) for v in row) + r" \\" for row in rows]
    content += [r"\end{longtable}" if long else r"\bottomrule\end{tabular}", r"\endgroup"]
    return "\n".join(content) + "\n"


REPORT_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=23mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,graphicx,booktabs,longtable,array,ragged2e,float,needspace}
\usepackage{microtype,xcolor,xurl,hyperref}
\makeatletter\g@addto@macro\UrlBreaks{\do\_\do\.\do\-}\makeatother
\hypersetup{colorlinks=true,linkcolor=black,urlcolor=blue,pdftitle={Past-year cocaine use: IDA final report}}
\graphicspath{{figures/}}
\newlength{\tablecontentwidth}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setcounter{tocdepth}{1}
\emergencystretch=2em
\title{Past-year cocaine use\\\large Coke in the Drug Consumption survey}
\author{Introduction to Data Analysis --- Final project}
\date{Cocaine analysis}
\begin{document}
\maketitle
"""

def save_vector(fig, destination):
    """Save a sharp, self-contained PDF graphic with embedded TrueType fonts."""
    fig.savefig(destination, bbox_inches="tight", pad_inches=.04, metadata={"Creator":"IDA verified-evidence export"})
    plt.close(fig)
