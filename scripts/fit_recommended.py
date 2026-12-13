#!/usr/bin/env python3
"""Stage 10 full-cohort research refit, with no new generalisation score."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from src.config import load_config
from src.data import load_quantified, INPUT_COLS
from src.preprocessing import analysis_frame, yearly_user_flag
from src.evaluation import TABLES, MODELS, selected_target
from src.models import model_specs


def fit_recommended():
    """Select the leading mean family, refit it, and keep estimates distinct."""
    summary=pd.read_csv(TABLES/"model_summary.csv")
    best=summary.loc[summary.experiment.ne("baseline")].sort_values(
        "mean_balanced_accuracy",ascending=False).iloc[0]
    frame=analysis_frame(load_quantified())
    y=yearly_user_flag(frame[selected_target()])
    cfg=load_config()
    pipeline,grid=model_specs()[best.experiment]
    inner=StratifiedKFold(cfg["evaluation"]["inner_folds"],shuffle=True,
                          random_state=cfg["evaluation"]["inner_seed"])
    search=GridSearchCV(pipeline,grid,scoring=cfg["evaluation"]["scoring"],
                        cv=inner,refit=True,n_jobs=1,error_score="raise")
    search.fit(frame[INPUT_COLS],y)
    MODELS.mkdir(parents=True,exist_ok=True)
    joblib.dump(search.best_estimator_,MODELS/"recommended.joblib")
    result=dict(model=best.experiment,target=selected_target(),n_rows=len(frame),
                n_user=int(y.sum()),n_nonuser=int((1-y).sum()),
                best_params=search.best_params_,
                nested_mean_balanced_accuracy=float(best.mean_balanced_accuracy),
                nested_sd_balanced_accuracy=float(best.sd_balanced_accuracy),
                quality_note="Nested family estimate from Stage 8; full-cohort refit has no new test score.",
                use="Exploratory survey research only; external confirmation needed.")
    (TABLES/"recommendation.json").write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__ == "__main__":
    print(json.dumps(fit_recommended(),indent=2))
