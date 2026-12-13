"""Held-out error diagnostics, original-attribute permutation and cohort sensitivity."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

from src.config import load_config
from src.data import INPUT_COLS, DEMOGRAPHIC_COLS, decode_demographic, load_quantified
from src.preprocessing import analysis_frame, yearly_user_flag
from src.evaluation import (TABLES, MODELS, nested_splits, selected_target,
                            evaluate_nested, save_split_plan)
from src.models import model_specs
from src.eda import save_figure


def subgroup_errors(frame, predictions):
    """Keep counts beside errors; undefined class recalls stay undefined."""
    joined=frame.merge(predictions,on="ID",validate="one_to_one")
    rows=[]
    for column in DEMOGRAPHIC_COLS:
        labels=decode_demographic(joined[column],column)
        for label in labels.unique():
            g=joined.loc[labels.eq(label)]
            tn,fp,fn,tp=confusion_matrix(g.y_true,g.y_pred,labels=[0,1]).ravel()
            n0,n1=tn+fp,fn+tp
            recall0=tn/n0 if n0 else np.nan
            recall1=tp/n1 if n1 else np.nan
            rows.append(dict(attribute=column,category=label,n=len(g),n_nonuser=n0,n_user=n1,
                             user_recall=recall1,nonuser_recall=recall0,
                             balanced_accuracy=(recall0+recall1)/2,
                             tn=tn,fp=fp,fn=fn,tp=tp))
    return pd.DataFrame(rows)


def heldout_importance(frame,name):
    """Permute each original column on each held-out fold, preserving encoding blocks."""
    X=frame[INPUT_COLS].reset_index(drop=True)
    y=yearly_user_flag(frame[selected_target()]).to_numpy()
    rows=[]
    for fold,(_,test,_) in enumerate(nested_splits(y),1):
        pipeline=joblib.load(MODELS/f"{name}_fold{fold}.joblib")
        result=permutation_importance(pipeline,X.iloc[test],y[test],
                                      scoring=load_config()["evaluation"]["scoring"],
                                      n_repeats=5,random_state=load_config()["random_seed"]+fold,
                                      n_jobs=1)
        for col,values in zip(INPUT_COLS,result.importances):
            for repeat,value in enumerate(values,1):
                rows.append(dict(attribute=col,fold=fold,repeat=repeat,balanced_accuracy_drop=value))
    raw=pd.DataFrame(rows)
    raw.to_csv(TABLES/"permutation_repeats.csv",index=False)
    foldmeans=raw.groupby(["attribute","fold"]).balanced_accuracy_drop.mean().reset_index()
    table=foldmeans.groupby("attribute").balanced_accuracy_drop.agg(["mean","std"]).reset_index()
    table=table.rename(columns={"mean":"mean_drop","std":"fold_sd"}).sort_values("mean_drop",ascending=False)
    table.to_csv(TABLES/"permutation_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,6))
    ax.barh(table.attribute,table.mean_drop,xerr=table.fold_sd,color="#486581",capsize=3)
    ax.axvline(0,color="#9d4b44",linestyle="--")
    ax.set(xlabel="Held-out balanced accuracy decrease (error bars: fold SD)",
           title=f"{name}: permutation of one original attribute")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig,"permutation_importance")
    return table


def run_error_analysis():
    """Inspect leading family without retuning its search space using test errors."""
    summary=pd.read_csv(TABLES/"model_summary.csv")
    name=summary.loc[summary.experiment.ne("baseline")].sort_values(
        "mean_balanced_accuracy",ascending=False).iloc[0].experiment
    frame=analysis_frame(load_quantified())
    predictions=pd.read_csv(TABLES/f"{name}_predictions.csv")
    groups=subgroup_errors(frame,predictions)
    groups.to_csv(TABLES/"subgroup_errors.csv",index=False)
    importance=heldout_importance(frame,name)
    cm=confusion_matrix(predictions.y_true,predictions.y_pred,labels=[0,1])
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    ax.imshow(cm,cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=24,
                    color="white" if cm[i,j]>cm.max()/2 else "#102a43")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Non-user","User"],
           yticklabels=["Non-user","User"],xlabel="Held-out prediction",
           ylabel="Reported yearly class",title=f"{name}: pooled outer predictions")
    ax.grid(False)
    fig.tight_layout()
    save_figure(fig,"confusion_matrix")
    sensitivity=analysis_frame(load_quantified(),exclude_semeron=True)
    save_split_plan(sensitivity,tag="sensitivity")
    pipeline,grid=model_specs()[name]
    result=evaluate_nested(sensitivity,pipeline,grid,INPUT_COLS,f"sensitivity_{name}")
    result.update(model=name,n_rows=len(sensitivity),n_excluded=len(frame)-len(sensitivity),
                  n_user=int(yearly_user_flag(sensitivity[selected_target()]).sum()))
    (TABLES/"sensitivity_summary.json").write_text(json.dumps(result,indent=2)+'\n')
    return name,groups,importance,result
