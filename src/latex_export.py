"""Export existing verified evidence to editable LaTeX and bundled figure files.

No classifier, selection procedure, inference or experiment is run here. Tables
and charts use the already verified result files and documented input counts.
"""
from __future__ import annotations

import json
import re
import shutil
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.config import PROJECT_ROOT
from src.data import INPUT_COLS, DEMOGRAPHIC_COLS, PSYCHOLOGICAL_COLS
from src.reporting import NAMES
from src.extension_config import TABLES, extension_config
from src.extension_analysis import load_extension_evidence, generate_plots, COLORS

REPORT = PROJECT_ROOT / "reports"
SLIDES = PROJECT_ROOT / "presentation"
TARGETS = ["Cannabis", "Nicotine", "Legalh"]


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
\hypersetup{colorlinks=true,linkcolor=black,urlcolor=blue,pdftitle={Past-year drug use: IDA final report}}
\graphicspath{{figures/}}
\newlength{\tablecontentwidth}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setcounter{tocdepth}{1}
\emergencystretch=2em
\title{Past-year drug use\\\large Cannabis, Nicotine and Legalh}
\author{Introduction to Data Analysis --- Final project}
\date{Verified analysis: 13 December 2026}
\begin{document}
\maketitle
"""


class LatexReportWriter:
    """Render the existing report's content calls as native, editable LaTeX."""

    def __init__(self):
        self.parts = [REPORT_PREAMBLE]
        self.current = "Problem statement"
        self.table_number = 0
        self.figure_number = 0
        self.learning_started = False
        self.appendix_started = False
        self.detail_started = False
        self.assets = []
        self.tables = []
        (REPORT / "figures").mkdir(exist_ok=True)
        (REPORT / "tables").mkdir(exist_ok=True)

    def paragraph(self, value, small=False):
        if value.startswith(("Cannabis, Nicotine and Legalh: classification", "Introduction to Data Analysis - final project")):
            return
        if value.startswith("Balanced accuracy = (User recall + Non-user recall)/2."):
            self.parts.append(r"""\begin{equation}
\mathrm{BA}=\frac12\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
\end{equation}
Here $TP$ and $TN$ count correctly classified Users and Non-users; $FN$ counts
missed Users, and $FP$ counts Non-users classified as Users.
""")
            value = value.split("/2.", 1)[1].lstrip()
        prose = tex_text(value)
        self.parts.append((r"{\small " + prose + "}" + r"\par" + "\n") if small else prose + r"\par" + "\n")

    def heading(self, value):
        self.current = value
        self.parts.append(r"\subsection*{" + tex_text(value) + "}\n")

    def section(self, value):
        self.current = value
        self.parts.append(r"\Needspace{10\baselineskip}" + "\n")
        if value.startswith("Appendix") and not self.appendix_started:
            self.parts.append(r"\clearpage\appendix" + "\n")
            self.appendix_started = True
        if value.startswith("8. Learning curves"):
            if not self.learning_started:
                self.parts.append(r"\section{Learning curves}" + "\n")
                self.learning_started = True
            self.parts.append(r"\subsection{" + tex_text(value.split(" - ", 1)[1]) + "}\n")
        elif value.startswith("Appendix A1"):
            self.parts.append(r"\section{Input distributions}\subsection{Demographic attributes}" + "\n")
        elif value.startswith("Appendix A"):
            self.parts.append(r"\subsection{" + tex_text(value.split(". ", 1)[1]) + "}\n")
        elif value.startswith("Appendix B2"):
            self.parts.append(r"\subsection{Descriptive PCA eigenvalues}" + "\n")
        elif value.startswith("Appendix D"):
            if not self.detail_started:
                self.parts.append(r"\section{Detailed inference and selected settings}" + "\n")
                self.detail_started = True
            self.parts.append(r"\subsection{" + tex_text(value.rsplit(" - ", 1)[1]) + r"}\subsubsection{Attribute tests}" + "\n")
        elif value.startswith("Appendix E"):
            self.parts.append(r"\subsubsection{Multivariable odds ratios}" + "\n")
        elif value.startswith("Appendix F"):
            self.parts.append(r"\subsubsection{Selected nested settings}" + "\n")
        else:
            title = re.sub(r"^(?:\d+|Appendix [A-Z])\.\s*", "", value)
            self.parts.append(r"\section{" + tex_text(title) + "}\n")
        if value.startswith("9. PCA classification"):
            self.parts.append(r"""Let $\lambda_1\geq\cdots\geq\lambda_m\geq0$ be training-covariance
eigenvalues, where $m$ is the number of active encoded columns. Define
\begin{align}
r_j&=\lambda_j/\sum_{\ell=1}^{m}\lambda_\ell,
& b_j&=\frac1m\sum_{\ell=j}^{m}\frac1\ell.\\
\text{Kaiser: }r_j&>1/m,
&\text{condition rule: }\lambda_j&\geq\lambda_1/10.
\end{align}
Broken Stick retains the leading components until the first $r_j<b_j$.
Here $r_j$ is component $j$'s explained-variance fraction and $b_j$ is its
Broken Stick expectation. These are the course-verified criteria.
""")

    def table(self, headers, rows, fractions):
        self.table_number += 1
        name = f"evidence_{self.table_number:02d}.tex"
        caption = re.sub(r"^(?:\d+|Appendix [A-Z]\d*)\.\s*", "", self.current)
        if len(rows) <= 20:
            body = (r"\begin{table}[H]\centering" + "\n" +
                    r"\caption{" + tex_text(caption) + r"}\label{tab:evidence" + str(self.table_number) + "}\n" +
                    r"\fontsize{9.5}{12}\selectfont" + "\n" + latex_table(headers, rows, fractions) +
                    r"\end{table}" + "\n")
        else:
            body = latex_table(headers, rows, fractions, long=True,
                               caption=caption, label=f"tab:evidence{self.table_number}")
        (REPORT / "tables" / name).write_text(body)
        self.tables.append(name)
        self.parts.append(r"\input{tables/" + name + "}\n")

    def figure(self, name, extension=True):
        self.figure_number += 1
        base = REPORT / "figures"
        filename = f"{name}.pdf" if extension and (base / f"{name}.pdf").exists() else f"{name}.png"
        if not (base / filename).exists():
            source = PROJECT_ROOT / "outputs/figures" / ("extensions" if extension else "") / filename
            shutil.copy2(source, base / filename)
        self.assets.append(filename)
        caption = FIGURE_CAPTIONS.get(name, name.replace("_", " "))
        self.parts.append(r"\begin{figure}[H]\centering" + "\n" +
                          r"\includegraphics[width=\linewidth,height=.70\textheight,keepaspectratio]{" + filename + "}\n" +
                          r"\caption{" + tex_text(caption) + r"}\label{fig:evidence" + str(self.figure_number) + "}\n" + r"\end{figure}" + "\n")

    def finish(self):
        self.parts.append(r"\clearpage\section{Additional numerical evidence}" + "\n")
        e = load_extension_evidence()
        specifications = [
            ("All-family permutation importance", "permutation_importance", ["target", "model", "attribute", "mean_drop", "fold_sd"], [.16,.14,.26,.23,.21]),
            ("All learning-curve points", "learning_curve_summary", ["target", "model", "mean_n_train", "mean_train_balanced_accuracy", "mean_balanced_accuracy", "sd_balanced_accuracy"], [.15,.14,.16,.19,.19,.17]),
            ("Within-country estimates", "within_country_summary", ["target", "country", "model", "mean_balanced_accuracy", "sd_balanced_accuracy"], [.15,.25,.16,.24,.20]),
            ("Country and class support", "country_support", ["target", "country", "n", "n_nonuser", "n_user", "eligible"], [.16,.27,.12,.17,.15,.13]),
            ("Conditional transfer intervals", "transfer_summary", ["target", "model", "source", "destination", "balanced_accuracy", "conditional_ci_lower", "conditional_ci_upper"], [.15,.12,.12,.16,.15,.15,.15]),
        ]
        labels = {"target":"Target", "model":"Family", "attribute":"Attribute", "mean_drop":"Mean BA decrease",
                  "fold_sd":"Fold SD", "mean_n_train":"Mean training n", "mean_train_balanced_accuracy":"Training BA",
                  "mean_balanced_accuracy":"Mean outer BA", "sd_balanced_accuracy":"Fold SD", "country":"Country",
                  "n":"n", "n_nonuser":"Non-users", "n_user":"Users", "eligible":"Eligible", "source":"Source",
                  "destination":"Destination", "balanced_accuracy":"BA", "conditional_ci_lower":"95% lower", "conditional_ci_upper":"95% upper"}
        for title, key, columns, fractions in specifications:
            self.heading(title)
            rows = []
            for record in e[key][columns].to_dict("records"):
                rows.append([f"{v:.4f}" if isinstance(v, float) else v for v in record.values()])
            self.current = title
            self.table([labels[c] for c in columns], rows, fractions)
        self.heading("Paired feature-comparison intervals")
        paired = pd.read_csv(TABLES / "paired_feature_comparisons.csv")
        paired = paired.loc[paired.variant.ne(paired.reference)]
        self.paragraph("Intervals below condition on fixed out-of-fold predictions. They are pointwise and omit model-retraining, recruitment and domain uncertainty. Mean-fold and pooled differences are distinct estimands.")
        self.current = "Paired feature-comparison intervals"
        self.table(["Target", "Variant", "Reference", "Mean-fold change", "Pooled change", "95% interval"],
                   [[r.target,r.variant,r.reference,f"{r.mean_fold_delta:+.4f}",f"{r.pooled_delta:+.4f}",f"[{r.conditional_ci_lower:.4f}, {r.conditional_ci_upper:.4f}]"] for r in paired.itertuples()],
                   [.15,.23,.19,.14,.13,.16])
        self.parts.append(r"\end{document}" + "\n")
        destination = REPORT / "ida_final_report.tex"
        destination.write_text("\n".join(self.parts))
        (REPORT / "latex_assets.json").write_text(json.dumps(dict(figures=self.assets, tables=self.tables), indent=2)+"\n")
        return destination


FIGURE_CAPTIONS = {
    "multisubstance_comparison":"Tuned-family comparison. Error bars are the sample SD of five outer balanced accuracies, not population confidence intervals.",
    "importance_across_targets":"Logistic original-attribute permutation importance on held-out folds. Values are mean decreases in balanced accuracy.",
    "learning_cannabis":"Cannabis learning curves. Training scores are resubstitution; held-out shading is fold SD. Every training size is retuned within its training subset.",
    "learning_nicotine":"Nicotine learning curves under the same nested procedure and fixed outer tests; shading is held-out fold SD.",
    "learning_legalh":"Legalh learning curves under the same nested procedure and fixed outer tests; shading is held-out fold SD.",
    "geographic_transfer":"Logistic source-only geographic transfer. Intervals describe conditional test uncertainty, not independent-cohort validation.",
    "eda_age":"Observed Age distribution and yearly candidate-target rates; intervals are descriptive Wilson intervals.",
    "eda_gender":"Observed Gender distribution and yearly candidate-target rates.",
    "eda_education":"Observed ordered Education categories and yearly candidate-target rates.",
    "eda_country":"Observed Country distribution and yearly candidate-target rates; sample proportions are not national prevalences.",
    "eda_ethnicity":"Observed Ethnicity distribution and yearly candidate-target rates; several groups have very small support.",
    "eda_score_distributions":"Distributions of all seven quantified psychological measurements.",
    "eda_cannabis_scores":"Psychological score distributions by yearly Cannabis class.",
    "eda_score_correlations":"Correlations between the seven source-quantified psychological measurements.",
}


def save_vector(fig, destination):
    """Save a sharp, self-contained PDF graphic with embedded TrueType fonts."""
    fig.savefig(destination, bbox_inches="tight", pad_inches=.04, metadata={"Creator":"IDA verified-evidence export"})
    plt.close(fig)


def export_report():
    """Reuse every existing report paragraph, table and figure through a LaTeX backend."""
    from src.extension_reporting import build_extension_report
    e = load_extension_evidence()
    (REPORT / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42, "ps.fonttype":42})
    def report_plot(fig, name):
        if name in {"ablation_comparison", "pca_classification"}:
            plt.close(fig)  # Native report tables already supply these comparisons.
        else:
            save_vector(fig, REPORT/"figures"/f"{name}.pdf")
    generate_plots(e, save_plot=report_plot)
    return build_extension_report(writer=LatexReportWriter())


def export_slide_figures():
    """Redraw existing results for one large, legible plot per projector slide."""
    e = load_extension_evidence()
    folder = SLIDES / "figures"; folder.mkdir(exist_ok=True)
    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":14,
                         "axes.labelsize":14,"xtick.labelsize":13,"ytick.labelsize":13,
                         "legend.fontsize":12,"axes.spines.top":False,"axes.spines.right":False})
    def new(height=3.25):
        fig,ax=plt.subplots(figsize=(7.1,height)); ax.set_facecolor("white")
        ax.grid(axis="x",color="#dfe5e8",linewidth=.6);ax.set_axisbelow(True)
        return fig,ax
    def save(fig,name):save_vector(fig,folder/f"{name}.pdf")
    ranking=e['balance_ranking'].head(3).set_index('target').loc[TARGETS]
    fig,ax=new()
    ax.barh(TARGETS,1-ranking.user_fraction,color="#d9e2ec",label="Non-user")
    ax.barh(TARGETS,ranking.user_fraction,left=1-ranking.user_fraction,color="#087f75",label="User")
    for j,row in enumerate(ranking.itertuples()):
        ax.text((1-row.user_fraction)/2,j,f'{row.n_nonuser:,}\n{100*(1-row.user_fraction):.2f}%',ha='center',va='center')
        ax.text(1-row.user_fraction/2,j,f'{row.n_user:,}\n{100*row.user_fraction:.2f}%',ha='center',va='center',color='white')
    ax.invert_yaxis();ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('Proportion of respondents');ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0),frameon=False)
    save(fig,'class_balance')
    rates=pd.read_csv(TABLES/'eda_category_rates.csv')
    age_order=['18-24','25-34','35-44','45-54','55-64','65+']
    fig,ax=new()
    for j,target in enumerate(TARGETS):
        group=rates.query('target == @target and attribute == "Age"').set_index('category').loc[age_order]
        ax.plot(np.arange(6),group.user_rate,marker=['o','s','^'][j],color=list(COLORS.values())[j],label=target,linewidth=2)
    ax.set_xticks(np.arange(6),age_order);ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel='Documented age category',ylabel='Yearly User proportion');ax.legend(frameon=False,ncol=3,loc='upper right')
    save(fig,'age_rates')
    fig,ax=new()
    for j,model in enumerate(['logistic','svm','forest']):
        group=e['multisubstance_summary'].query('model == @model').set_index('target').loc[TARGETS]
        ax.errorbar(group.mean_balanced_accuracy,np.arange(3)+(j-1)*.18,xerr=group.sd_balanced_accuracy,
                    fmt=['o','s','^'][j],color=COLORS[model],label=NAMES[model],capsize=3,markersize=7)
    ax.axvline(.5,color='#8596a5',linestyle='--',label='Majority baseline')
    ax.set_yticks(np.arange(3),TARGETS);ax.invert_yaxis();ax.set_xlim(.46,.88)
    ax.set_xlabel('Mean outer balanced accuracy (error bars: fold SD)')
    ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0))
    save(fig,'model_comparison')
    attributes=['Age','Country','SS','Education','Oscore','Gender']
    matrix=e['permutation_importance'].query('model == "logistic"').pivot(index='attribute',columns='target',values='mean_drop').loc[attributes,TARGETS]
    fig,ax=new(3.2);image=ax.imshow(matrix,cmap='Reds',vmin=0,vmax=.085,aspect='auto')
    ax.grid(False);ax.set_xticks(range(3),TARGETS);ax.set_yticks(range(6),attributes)
    for i in range(6):
        for j in range(3):ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',color='white' if matrix.iloc[i,j]>.05 else '#102a43',fontsize=16)
    fig.colorbar(image,ax=ax,label='Mean held-out BA decrease',pad=.03)
    save(fig,'importance_main')
    for target in TARGETS:
        for model in ['logistic','svm','forest']:
            group=e['learning_curve_summary'].query('target == @target and model == @model').sort_values('train_fraction')
            fig,ax=new();color=COLORS[model]
            ax.plot(group.mean_n_train,group.mean_train_balanced_accuracy,'s--',color='#8596a5',label='Training')
            ax.plot(group.mean_n_train,group.mean_balanced_accuracy,'o-',color=color,label='Held-out',linewidth=2)
            ax.fill_between(group.mean_n_train,group.mean_balanced_accuracy-group.sd_balanced_accuracy,
                            group.mean_balanced_accuracy+group.sd_balanced_accuracy,color=color,alpha=.12,label='Held-out fold SD')
            ax.set(xlabel='Mean training respondents per outer split',ylabel='Balanced accuracy',ylim=(.45,1.0))
            ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01))
            save(fig,f'learning_{target.lower()}_{model}')
    fig,ax=new()
    group=e['transfer_summary'].query('model == "logistic"')
    for j,source in enumerate(['UK','USA']):
        g=group.query('source == @source').set_index('target').loc[TARGETS]
        ax.errorbar(np.arange(3)+(j-.5)*.12,g.balanced_accuracy,
                    yerr=[g.balanced_accuracy-g.conditional_ci_lower,g.conditional_ci_upper-g.balanced_accuracy],
                    fmt=['o','s'][j],capsize=4,color=list(COLORS.values())[j],label='UK to USA' if source=='UK' else 'USA to UK',markersize=7)
    ax.axhline(.5,color='#8596a5',linestyle='--');ax.set_xticks(range(3),TARGETS)
    ax.set_ylim(.4,.85);ax.set_ylabel('Destination balanced accuracy');ax.legend(frameon=False,ncol=2,loc='upper right')
    save(fig,'transfer')
    ss=e['logistic_inference_coefficients'].query('attribute == "SS"').set_index('target').loc[TARGETS]
    fig,ax=new();ax.errorbar(ss.odds_ratio,np.arange(3),xerr=[ss.odds_ratio-ss.or_ci_lower,ss.or_ci_upper-ss.odds_ratio],
                            fmt='o',color='#087f75',capsize=5,markersize=8)
    ax.axvline(1,color='#8596a5',linestyle='--');ax.set_yticks(range(3),TARGETS);ax.invert_yaxis()
    ax.set_xlabel('Adjusted odds ratio per SD of SS (pointwise 95% HC0 interval)')
    ax.set_xlim(.9,2.4);save(fig,'ss_odds_ratios')
    # Source-documented counts provide large, separate input-distribution figures.
    checks=json.loads((PROJECT_ROOT/'outputs/tables/data_checks.json').read_text())
    maps=json.loads((TABLES/'documented_score_maps.json').read_text())
    for column in DEMOGRAPHIC_COLS:
        if column == 'Education':
            continue  # Full labels are supplied as two readable native slide tables.
        counts=checks['demographic_checks'][column]['counts']
        if column=='Age':labels=[x for x in age_order if x in counts]
        else:labels=sorted(counts,key=counts.get,reverse=True)
        fig,ax=new(3.5)
        labels_display=[textwrap.fill(x,width=38) for x in labels]
        ax.barh(labels_display,[counts[x] for x in labels],color='#486581');ax.invert_yaxis()
        ax.set_xlabel('Respondents');ax.tick_params(axis='y',labelsize=12)
        save(fig,f'distribution_{column.lower()}')
    for column in PSYCHOLOGICAL_COLS:
        records=list(maps[column].values());values=[r['quantified'] for r in records];counts=[r['count'] for r in records]
        fig,ax=new();ax.hist(values,bins=20,weights=counts,color='#486581',edgecolor='white',linewidth=.4)
        ax.set(xlabel=f'{column}: source quantified score',ylabel='Respondents')
        save(fig,f'distribution_{column.lower()}')
    return e
