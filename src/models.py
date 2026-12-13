"""Classifier pipelines and configuration-based search spaces."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from src.config import load_config
from src.preprocessing import make_preprocessor


def logistic_spec(attributes=None):
    """Regularised additive reference, shared by one-attribute/full comparisons."""
    cfg=load_config()
    model=LogisticRegression(alpha=1.0,l1_ratio=0.,solver="lbfgs",
                             max_iter=cfg["models"]["logistic"]["max_iter"],
                             random_state=cfg["random_seed"])
    pipeline=Pipeline([("preprocess",make_preprocessor(attributes)),("classifier",model)])
    return pipeline, {"classifier__alpha":cfg["models"]["logistic"]["alpha"]}


def model_specs(attributes=None):
    """Return three distinct full-input families plus a prevalence baseline."""
    cfg=load_config()
    specs={"logistic":logistic_spec(attributes)}
    svm=Pipeline([("preprocess",make_preprocessor(attributes)),("classifier",SVC(kernel="rbf"))])
    specs["svm"]=(svm,{f"classifier__{k}":v for k,v in cfg["models"]["svm"].items()})
    settings=cfg["models"]["forest"]
    forest=RandomForestClassifier(n_estimators=settings["n_estimators"],
                                  random_state=cfg["random_seed"],n_jobs=1)
    specs["forest"]=(Pipeline([("preprocess",make_preprocessor(attributes)),("classifier",forest)]),
                      {f"classifier__{k}":v for k,v in settings.items() if k != "n_estimators"})
    specs["baseline"]=(Pipeline([("preprocess",make_preprocessor(attributes)),
                                  ("classifier",DummyClassifier(strategy="most_frequent"))]),{})
    return specs
