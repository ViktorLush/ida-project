"""Summarise verified additional experiments without changing any fitted result."""
from __future__ import annotations
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from src.config import load_config
from src.data import INPUT_COLS,load_quantified
from src.preprocessing import analysis_frame,yearly_user_flag
from src.evaluation import selected_target
from src.extension_config import TABLES,MODELS,extension_config
from src.extension_experiments import experiment_tag,paired_prediction_interval,variant_spec

FILES = ["yearly_user_counts","model_summary","ablation_summary","learning_curve_summary",
         "pca_classification_summary","within_country_summary","transfer_summary","raw_score_transfer_summary",
         "sensitivity_summary","permutation_importance","attribute_inference","logistic_inference_coefficients",
         "country_support"]
COLORS = {"logistic":"#087f75","svm":"#a55b35","forest":"#486581","baseline":"#8596a5"}


def load_extension_evidence(require_verified=True):
    """Use identical numeric evidence in notebooks, discussion, report and slides."""
    verification=TABLES/"experiment_verification.json"
    if require_verified and (not verification.exists() or json.loads(verification.read_text())["status"]!="passed"):
        raise RuntimeError("Run scripts/run_coke.py successfully before interpreting results")
    evidence={name:pd.read_csv(TABLES/f"{name}.csv") for name in FILES}
    evidence["inference_diagnostics"]=json.loads((TABLES/"inference_diagnostics.json").read_text())
    evidence["verification"]=json.loads(verification.read_text()) if verification.exists() else {}
    return evidence


def paired_comparisons(evidence):
    """Separate mean-fold differences from conditional paired OOF intervals."""
    rows=[];cfg=extension_config()
    target = selected_target()
    for name in ["ablation_summary","pca_classification_summary"]:
        subset=evidence[name]
        reference_variant="all" if name=="ablation_summary" else "scaled_no_pca"
        reference_tag=experiment_tag("logistic",reference_variant)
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


def feature_selection_and_dimensions():
    """Record actual fold-selected original inputs and PCA dimensions."""
    selection=[];dimensions=[]
    target = selected_target()
    states=json.loads((TABLES/f"{experiment_tag('logistic','reduced')}_states.json").read_text())
    for attribute in INPUT_COLS:
        selection.append(dict(target=target,attribute=attribute,
                              folds_selected=sum(attribute in s["selected_attributes"] for s in states),total_folds=len(states)))
    for variant in extension_config()["pca_classification"]["variants"]:
        states=json.loads((TABLES/f"{experiment_tag('logistic',variant)}_states.json").read_text())
        for s in states:dimensions.append(dict(target=target,variant=variant,fold=s["fold"],
                                               input_dimensions=s["pca_input_dimensions"],retained=s["pca_dimension"]))
    pd.DataFrame(selection).to_csv(TABLES/"reduced_selection_frequency.csv",index=False)
    pd.DataFrame(dimensions).to_csv(TABLES/"pca_fold_dimensions.csv",index=False)
    return pd.DataFrame(selection),pd.DataFrame(dimensions)


def refit_recommended(evidence):
    """Refit the leading primary family for Coke; do not generate a new test score."""
    rows=[];frame=analysis_frame(load_quantified());protocol=load_config()["evaluation"]
    target = selected_target()
    candidates=evidence["model_summary"].query('model != "baseline"')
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
