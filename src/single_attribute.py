"""Evaluate each original attribute together with all of its encoded columns."""
import pandas as pd
import matplotlib.pyplot as plt
from src.data import INPUT_COLS
from src.models import logistic_spec
from src.evaluation import evaluate_nested, TABLES
from src.eda import save_figure


def run_single_attributes(frame):
    """Use the same tuned logistic family and nested protocol for all 12 inputs."""
    results=[]
    for attribute in INPUT_COLS:
        pipeline,grid=logistic_spec([attribute])
        result=evaluate_nested(frame,pipeline,grid,[attribute],f"single_{attribute}")
        results.append(dict(attribute=attribute,**result))
    table=pd.DataFrame(results).sort_values("mean_balanced_accuracy",ascending=False)
    table.to_csv(TABLES/"single_attribute_summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,6))
    ax.barh(table.attribute,table.mean_balanced_accuracy,xerr=table.sd_balanced_accuracy,
            color="#486581",capsize=3)
    ax.axvline(.5,linestyle="--",color="#9d4b44")
    ax.set(xlim=(.35,.9),xlabel="Mean outer balanced accuracy (error bars: fold SD)",
           title="One original attribute at a time: tuned logistic regression")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig,"single_attribute_comparison")
    return table
