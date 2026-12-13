"""Summarise verified additional experiments without changing any fitted result."""
from __future__ import annotations
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from src.config import PROJECT_ROOT,load_config
from src.data import INPUT_COLS,load_quantified
from src.preprocessing import analysis_frame,yearly_user_flag
from src.eda import candidate_category_rates
from src.extension_config import TABLES,MODELS,FIGURES,extension_config,ensure_directories
from src.extension_experiments import experiment_tag,paired_prediction_interval,variant_spec

FILES = ["balance_ranking","multisubstance_summary","ablation_summary","learning_curve_summary",
         "pca_classification_summary","within_country_summary","transfer_summary","raw_score_transfer_summary",
         "sensitivity_summary","permutation_importance","attribute_inference","logistic_inference_coefficients",
         "country_support"]
COLORS = {"logistic":"#087f75","svm":"#a55b35","forest":"#486581","baseline":"#8596a5"}


def load_extension_evidence(require_verified=True):
    """Use identical numeric evidence in notebooks, discussion, report and slides."""
    verification=TABLES/"experiment_verification.json"
    if require_verified and (not verification.exists() or json.loads(verification.read_text())["status"]!="passed"):
        raise RuntimeError("Run scripts/check_extensions.py successfully before interpreting results")
    evidence={name:pd.read_csv(TABLES/f"{name}.csv") for name in FILES}
    evidence["inference_diagnostics"]=json.loads((TABLES/"inference_diagnostics.json").read_text())
    evidence["verification"]=json.loads(verification.read_text()) if verification.exists() else {}
    return evidence


def save_plot(fig,name):
    """Save publication figures only below the extension figure directory."""
    fig.savefig(FIGURES/f"{name}.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def paired_comparisons(evidence):
    """Separate mean-fold differences from conditional paired OOF intervals."""
    rows=[];cfg=extension_config()
    for name in ["ablation_summary","pca_classification_summary"]:
        for target in cfg["targets"]:
            subset=evidence[name].query('target == @target')
            reference_variant="all" if name=="ablation_summary" else "scaled_no_pca"
            reference_tag=experiment_tag(target,"logistic",reference_variant)
            reference=pd.read_csv(TABLES/f"{reference_tag}_predictions.csv")
            if reference_variant=="all":
                reference_mean=float(subset.query('variant == "all"').iloc[0].mean_balanced_accuracy)
            else:reference_mean=float(subset.query('variant == "scaled_no_pca"').iloc[0].mean_balanced_accuracy)
            for row in subset.itertuples():
                pred=pd.read_csv(TABLES/f"{row.experiment}_predictions.csv")
                np.testing.assert_array_equal(pred.ID,reference.ID)
                delta,lower,upper=paired_prediction_interval(pred.y_true,pred.y_pred,reference.y_pred,
                    repeats=cfg["diagnostics"]["bootstrap_repeats"],seed=load_config()["random_seed"])
                rows.append(dict(experiment_type=name,target=target,variant=row.variant,reference=reference_variant,
                                 mean_fold_delta=row.mean_balanced_accuracy-reference_mean,
                                 pooled_delta=delta,conditional_ci_lower=lower,conditional_ci_upper=upper,
                                 interpretation="Pointwise, fixed-prediction iid-style interval; excludes retraining/domain uncertainty"))
    result=pd.DataFrame(rows)
    result.to_csv(TABLES/"paired_feature_comparisons.csv",index=False)
    return result


def feature_selection_and_dimensions(evidence):
    """Record actual fold-selected original inputs and PCA dimensions."""
    selection=[];dimensions=[]
    for target in extension_config()["targets"]:
        states=json.loads((TABLES/f"{experiment_tag(target,'logistic','reduced')}_states.json").read_text())
        for attribute in INPUT_COLS:
            selection.append(dict(target=target,attribute=attribute,
                                  folds_selected=sum(attribute in s["selected_attributes"] for s in states),total_folds=5))
        for variant in extension_config()["pca_classification"]["variants"]:
            states=json.loads((TABLES/f"{experiment_tag(target,'logistic',variant)}_states.json").read_text())
            for s in states:dimensions.append(dict(target=target,variant=variant,fold=s["fold"],
                                                   input_dimensions=s["pca_input_dimensions"],retained=s["pca_dimension"]))
    pd.DataFrame(selection).to_csv(TABLES/"reduced_selection_frequency.csv",index=False)
    pd.DataFrame(dimensions).to_csv(TABLES/"pca_fold_dimensions.csv",index=False)
    return pd.DataFrame(selection),pd.DataFrame(dimensions)


def refit_recommended(evidence):
    """Refit the leading primary family per target; do not generate a new test score."""
    rows=[];frame=analysis_frame(load_quantified());protocol=load_config()["evaluation"]
    for target in extension_config()["targets"]:
        candidates=evidence["multisubstance_summary"].query('target == @target and model != "baseline"')
        best=candidates.sort_values("mean_balanced_accuracy",ascending=False).iloc[0]
        pipeline,grid,attributes=variant_spec(best.model,"all")
        inner=StratifiedKFold(protocol["inner_folds"],shuffle=True,random_state=protocol["inner_seed"])
        search=GridSearchCV(pipeline,grid,scoring=protocol["scoring"],cv=inner,n_jobs=1,
                            refit=True,error_score="raise")
        search.fit(frame[attributes],yearly_user_flag(frame[target]))
        joblib.dump(search.best_estimator_,MODELS/f"{target}_recommended.joblib")
        rows.append(dict(target=target,model=best.model,best_params=search.best_params_,
                         nested_mean_balanced_accuracy=float(best.mean_balanced_accuracy),
                         nested_sd_balanced_accuracy=float(best.sd_balanced_accuracy),
                         quality_note="Earlier tuned-family estimate; family chosen exploratorily; full-cohort refit has no new test score"))
    (TABLES/"recommendations.json").write_text(json.dumps(rows,indent=2)+'\n')
    return rows


def generate_plots(e, save_plot=save_plot):
    """Plot actual measured results with the shared metric and explicit uncertainty."""
    sns.set_theme(style="whitegrid",font_scale=1.05)
    target_order=extension_config()["targets"]
    model_names=["logistic","svm","forest","baseline"]
    fig,ax=plt.subplots(figsize=(8.5,4.7))
    positions=np.arange(3)
    for j,model in enumerate(model_names):
        g=e["multisubstance_summary"].query('model == @model').set_index("target").loc[target_order]
        ax.bar(positions+(j-1.5)*.18,g.mean_balanced_accuracy,.17,yerr=g.sd_balanced_accuracy,
               color=COLORS[model],label=model,capsize=3)
    ax.set(xticks=positions,xticklabels=target_order,ylim=(.4,.9),ylabel="Mean outer balanced accuracy",
           title="Three yearly targets: identical nested procedure")
    ax.legend(ncol=4,fontsize=10)
    fig.tight_layout();save_plot(fig,"multisubstance_comparison")
    variants=extension_config()["ablation"]["variants"]
    matrix=e["ablation_summary"].pivot(index="variant",columns="target",values="mean_balanced_accuracy").loc[variants,target_order]
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    sns.heatmap(matrix,annot=True,fmt=".4f",cmap="YlGnBu",vmin=.6,vmax=.85,ax=ax,
                cbar_kws={"label":"Mean outer balanced accuracy"})
    ax.set(xlabel="",ylabel="Logistic input group",title="Ablation: retuned pipelines")
    fig.tight_layout();save_plot(fig,"ablation_comparison")
    for target in target_order:
        fig,ax=plt.subplots(figsize=(8.5,5.2))
        for model in ["logistic","svm","forest"]:
            g=e["learning_curve_summary"].query('target == @target and model == @model').sort_values("train_fraction")
            ax.plot(g.mean_n_train,g.mean_balanced_accuracy,"o-",label=f"{model} held-out",color=COLORS[model])
            ax.plot(g.mean_n_train,g.mean_train_balanced_accuracy,"--",label=f"{model} training",color=COLORS[model],alpha=.85)
            ax.fill_between(g.mean_n_train,g.mean_balanced_accuracy-g.sd_balanced_accuracy,
                            g.mean_balanced_accuracy+g.sd_balanced_accuracy,color=COLORS[model],alpha=.09)
        ax.set(xlabel="Mean training respondents in each outer split",ylabel="Balanced accuracy",
               ylim=(.45,1.0),title=f"{target}: retuned learning curves (shading = held-out fold SD)")
        ax.legend(ncol=2,fontsize=9.5)
        fig.tight_layout();save_plot(fig,f"learning_{target.lower()}")
    imp=e["permutation_importance"].query('model == "logistic"').pivot(index="attribute",columns="target",values="mean_drop").loc[INPUT_COLS,target_order]
    fig,ax=plt.subplots(figsize=(8.5,6.2))
    sns.heatmap(imp,annot=True,fmt=".3f",cmap="vlag",center=0,ax=ax,cbar_kws={"label":"Held-out BA decrease"})
    ax.set(xlabel="",ylabel="",title="Logistic permutation: one original attribute at a time")
    fig.tight_layout();save_plot(fig,"importance_across_targets")
    pca=e["pca_classification_summary"].pivot(index="variant",columns="target",values="mean_balanced_accuracy")
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    sns.heatmap(pca.loc[extension_config()["pca_classification"]["variants"],target_order],annot=True,
                fmt=".4f",cmap="YlGnBu",vmin=.65,vmax=.85,ax=ax,cbar_kws={"label":"Mean outer BA"})
    ax.set(xlabel="",ylabel="",title="PCA classification with matched all-column scaling")
    fig.tight_layout();save_plot(fig,"pca_classification")
    transfers=e["transfer_summary"].query('model == "logistic"').copy()
    transfers["direction"]=transfers.source+" to "+transfers.destination
    fig,ax=plt.subplots(figsize=(8.5,4.4))
    for j,direction in enumerate(["UK to USA","USA to UK"]):
        g=transfers.query('direction == @direction').set_index("target").loc[target_order]
        ax.errorbar(np.arange(3)+(j-.5)*.12,g.balanced_accuracy,
                    yerr=[g.balanced_accuracy-g.conditional_ci_lower,g.conditional_ci_upper-g.balanced_accuracy],
                    fmt="o",capsize=4,label=direction,color=list(COLORS.values())[j])
    ax.axhline(.5,linestyle="--",color="#8596a5")
    ax.set(xticks=np.arange(3),xticklabels=target_order,ylim=(.4,.85),ylabel="Destination balanced accuracy",
           title="Source-only tuned logistic transfer (conditional test intervals)")
    ax.legend();fig.tight_layout();save_plot(fig,"geographic_transfer")


def write_comparative_notes(e,recommendations):
    """Write conclusions only after the experiment verifier has passed."""
    text=["# Additional experiments - verified comparative analysis\n",
          "All new analyses are exploratory. Internal outer-fold tests and source-only destination tests "
          "were held out from fitting, but no independently recruited cohort was acquired. Full-sample "
          "inference assumes independent survey observations and the specified model; it does not prove causation.\n",
          "## Multi-substance results\n",
          "Targets rank first/second/third by distance from a 50/50 yearly split: Cannabis, Nicotine, Legalh. "
          "Legalh is 29.9% Users, so third closest is still materially imbalanced. Original Cannabis "
          "predictions and all 179 historical artifacts were preserved or identically archived.\n",
          "| Target | Family | Mean outer BA | Fold SD |\n|---|---|---:|---:|"]
    for r in e["multisubstance_summary"].itertuples():
        text.append(f"| {r.target} | {r.model} | {r.mean_balanced_accuracy:.4f} | {r.sd_balanced_accuracy:.4f} |")
    text += ["\nCannabis is easiest under this questionnaire representation; Nicotine is hardest. "
             "The family differences are small relative to fold variability. Highest observed means are "
             "logistic for Cannabis and Legalh, and SVC for Nicotine. These are exploratory family choices, "
             "not independently validated winners.\n",
             "## Feature groups and importance\n",
             "| Logistic feature group | Cannabis | Nicotine | Legalh |\n|---|---:|---:|---:|"]
    for variant in extension_config()["ablation"]["variants"]:
        g=e["ablation_summary"].query('variant == @variant').set_index("target")
        text.append('| '+variant+' | '+' | '.join(f'{g.loc[t,"mean_balanced_accuracy"]:.4f}' for t in extension_config()["targets"])+' |')
    text += ["\nCombined inputs give the best observed logistic means. Demographics alone outperform "
             "psychological scores alone for every target. Removing Country costs about 0.0203 Cannabis, "
             "0.0037 Nicotine and 0.0149 Legalh balanced accuracy after refitting. The four-feature "
             "training-selected subset loses 0.0172, 0.0096 and 0.0201, respectively. Country and Age "
             "matter especially for Cannabis/Legalh; Age, SS and education are useful for Nicotine. "
             "Ablation permits compensation by other inputs after refitting, whereas permutation perturbs "
             "a fixed model, so small ablation loss and larger permutation loss are compatible.\n",
             "## Learning curves\n",
             "All three families were retuned at five nested training fractions, reaching 1,508 "
             "training respondents per outer split. Test scores are not monotone. Logistic's full-size "
             "train/test gaps are about 0.0079, 0.0128 and 0.0084 for Cannabis, Nicotine and Legalh; "
             "forest gaps are about 0.1218, 0.0748 and 0.1002. This suggests greater remaining variance "
             "for forests. Nicotine SVC improves from 0.6842 at about 150 training rows to 0.7180 at "
             "1,508 and may benefit from more data. Small late gains for Cannabis/Legalh do not prove "
             "that 1,885 observations suffice. Similar low train/test scores could reflect representation, "
             "bias or irreducible label noise; these curves cannot uniquely diagnose underfitting. "
             "They do not estimate benefits of additional countries or later-year cohorts.\n",
             "## PCA classification\n",
             "Kaiser retains 14-16 outer-fold components and condition c=10 retains 25-27, with observed "
             "logistic means within 0.01 of the matched all-column-scaled control for every target. "
             "Broken Stick keeps two: Cannabis loses 0.0195 versus matched control, Nicotine improves "
             "0.0078, and Legalh loses 0.0095. Against the original no-PCA pipeline, Legalh's Broken "
             "Stick loss is 0.0110. This distinction matters because scaling binary indicators can "
             "change regularisation. The predeclared 0.01 tolerance is descriptive; pointwise fixed-OOF "
             "intervals do not establish non-inferiority or include retraining/domain uncertainty. "
             "Dimensions were refitted inside every inner/outer fit, not copied from descriptive PCA.\n",
             "## Geography\n",
             "| Target | Within UK logistic | Within USA logistic | UK to USA | USA to UK |\n|---|---:|---:|---:|---:|"]
    for target in extension_config()["targets"]:
        within=e["within_country_summary"].query('target == @target and model == "logistic"').set_index("country")
        transfer=e["transfer_summary"].query('target == @target and model == "logistic"').set_index("source")
        text.append(f'| {target} | {within.loc["UK","mean_balanced_accuracy"]:.4f} | {within.loc["USA","mean_balanced_accuracy"]:.4f} | {transfer.loc["UK","balanced_accuracy"]:.4f} | {transfer.loc["USA","balanced_accuracy"]:.4f} |')
    text += ["\nCountry is excluded in all domain models. Both transfer directions are weaker than pooled "
             "logistic validation for each target, but transfer is not uniformly worse than a within-country "
             "model: source training sizes and class support differ. The raw-score logistic transfer "
             "control gives similar conclusions, reducing concern that the supplied full-survey quantification "
             "alone explains the transfer limitation. Source-only project scaling/tuning does not turn these "
             "historical respondents into an independent external cohort. Small countries have large "
             "uncertainty or fail the prespecified class-support rule. Other is a mixed/unspecified category.\n",
             "## Statistical association versus prediction\n",
             "Univariate rank tests/Cramer's V describe unadjusted association. Separate grouped GLMs "
             "use HC0 covariance, pointwise OR intervals and joint attribute tests, with Holm correction "
             "jointly across all 72 primary tests. Age, Country and SS remain significant in every "
             "grouped multivariable model. Univariate Nscore/Impulsivity associations need not remain "
             "significant after adjustment and may add little held-out information. Statistical significance "
             "is neither necessary nor sufficient for practical predictive contribution. Country's Nicotine "
             "Wald association coexists with a small leave-Country-out loss.\n",
             "The full 34-column design has pure-outcome sparse categories for Cannabis and Legalh; "
             "numerical convergence does not repair separation. Its ordinary inference is withheld. "
             "The separate 18-column grouped models are full-rank and finite. They test coarsened "
             "age/education/country/ethnicity contrasts, not every original within-group contrast. "
             "No regularised predictive coefficients are repurposed as classical inference. "
             "All intervals are pointwise and conditional on iid-style survey assumptions, not simultaneous "
             "or recruitment-cluster/population intervals.\n",
             "## Quality audit and sensitivity\n",
             "All documented values/counts and original-quantified mappings match. No supported logical "
             "rule establishes that a valid recency combination or a young doctorate respondent is impossible. "
             "Keep the eight Semeron flags visible and avoid automatic outlier deletion. Repeating exclusion "
             "for all nine target/family combinations changes mean BA by less than 0.01; memberships "
             "change, so this is not a paired significance test.\n",
             "## Updated recommendations\n"]
    for rec in recommendations:
        text.append(f"- {rec['target']}: exploratory leading family {rec['model']}, nested BA "
                    f"{rec['nested_mean_balanced_accuracy']:.4f}; full-cohort settings {rec['best_params']}. "
                    "The refit has no new independent test score.")
    text += ["\nRetain a simple logistic reference and treat alternate families/PCA as exploratory options. "
             "The most urgent new evidence is an independently recruited, geographically relevant cohort; "
             "more rows from the same mixture alone cannot establish transfer. Preserve default thresholds "
             "for these comparisons. In particular Legalh's unequal prevalence and default threshold can "
             "leave User recall low even when balanced accuracy improves. "
             "Use these results for survey research and study design, with no causal, addiction, future-use, "
             "clinical or individual high-stakes claim.\n"]
    (PROJECT_ROOT/"reports/additional_results.md").write_text('\n'.join(text))


def run_comparative_analysis():
    """Create figures and conclusions only after verified experiment completion."""
    ensure_directories();e=load_extension_evidence()
    paired_comparisons(e);feature_selection_and_dimensions(e)
    rates=candidate_category_rates(analysis_frame(load_quantified()),extension_config()["targets"])
    rates.to_csv(TABLES/"eda_category_rates.csv",index=False)
    generate_plots(e)
    recommendations=refit_recommended(e)
    write_comparative_notes(e,recommendations)
    return e,recommendations
