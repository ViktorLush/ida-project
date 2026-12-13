"""One reproducible nested stratified protocol for all classifier experiments."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import PROJECT_ROOT, load_config
from src.preprocessing import yearly_user_flag

TABLES = PROJECT_ROOT / "outputs/tables"
MODELS = PROJECT_ROOT / "outputs/models"


def selected_target():
    """Require one real target fixed after EDA, never silently default it."""
    from src.data import REAL_SUBSTANCE_COLS
    selected = load_config()["target"]["selected"]
    if len(selected) != 1 or selected[0] not in REAL_SUBSTANCE_COLS:
        raise ValueError("Exactly one real-substance target must be selected")
    return selected[0]


def nested_splits(y, config=None):
    """Return outer indices and inner indices local to each outer training set."""
    cfg = config or load_config()
    protocol = cfg["evaluation"]
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary yearly classes are required")
    outer = StratifiedKFold(protocol["outer_folds"], shuffle=protocol["shuffle"],
                            random_state=cfg["random_seed"])
    plan = []
    for train, test in outer.split(np.zeros(len(y)), y):
        inner = StratifiedKFold(protocol["inner_folds"], shuffle=protocol["shuffle"],
                                random_state=protocol["inner_seed"])
        inside = list(inner.split(np.zeros(len(train)), y[train]))
        plan.append((train, test, inside))
    return plan


def save_split_plan(frame, tag="primary", target=None, output_dir=None):
    """Persist participant IDs and all training/tuning/test memberships."""
    target = target or selected_target()
    directory = TABLES if output_dir is None else output_dir
    y = yearly_user_flag(frame[target]).to_numpy()
    ids = frame.ID.to_numpy()
    plan = []
    for fold, (train, test, inside) in enumerate(nested_splits(y), 1):
        plan.append(dict(fold=fold, train_ids=ids[train].tolist(), test_ids=ids[test].tolist(),
                         inner=[dict(train_ids=ids[train[a]].tolist(),
                                     validation_ids=ids[train[b]].tolist()) for a,b in inside]))
    payload = dict(target=target, ids=ids.tolist(), labels=y.tolist(),
                   protocol=load_config()["evaluation"], random_seed=load_config()["random_seed"], folds=plan)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{tag}_splits.json").write_text(json.dumps(payload,indent=2)+'\n')
    return payload


def score_predictions(y, predicted):
    """One primary quality measure plus fixed-threshold error diagnostics."""
    tn, fp, fn, tp = confusion_matrix(y,predicted,labels=[0,1]).ravel()
    return dict(balanced_accuracy=float(balanced_accuracy_score(y,predicted)),
                accuracy=float(accuracy_score(y,predicted)),
                user_precision=float(precision_score(y,predicted,zero_division=0)),
                user_recall=float(recall_score(y,predicted,zero_division=0)),
                nonuser_recall=float(tn/(tn+fp)),
                user_f1=float(f1_score(y,predicted,zero_division=0)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def stratified_training_prefix(train, y, fraction, fold):
    """Use deterministic nested class-specific subsets for learning curves."""
    if not 0 < fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    if fraction == 1:
        return train
    from src.extension_config import extension_config
    rng = np.random.default_rng(load_config()["random_seed"] +
                                extension_config()["learning"]["subset_seed_offset"] + fold)
    chosen = []
    for label in [0, 1]:
        group = train[y[train] == label]
        size = int(np.floor(len(group) * fraction))
        if size < load_config()["evaluation"]["inner_folds"]:
            raise ValueError("Training subset has too few examples for inner stratification")
        chosen.extend(rng.permutation(group)[:size])
    # Preserve the source training order while keeping class prefixes nested.
    return train[np.isin(train, chosen)]


def fitted_pipeline_state(pipeline):
    """Expose learned preprocessing for leakage and dimension audits."""
    state = {}
    pre = pipeline.named_steps["preprocess"]
    if hasattr(pre, "selected_attributes_"):
        state["selected_attributes"] = pre.selected_attributes_
        state["mutual_information"] = pre.scores_.tolist()
        pre = pre.preprocessor_
    if "scores" in pre.named_transformers_:
        scaler = pre.named_transformers_["scores"]
        state["score_attributes"] = list(scaler.feature_names_in_)
        state["score_means"] = scaler.mean_.tolist()
        state["score_scales"] = scaler.scale_.tolist()
    if "dimension" in pipeline.named_steps:
        dimension = pipeline.named_steps["dimension"]
        state.update(pca_dimension=int(dimension.n_components_),
                     pca_input_dimensions=int(dimension.n_active_),
                     pca_active=dimension.active_.tolist(),
                     pca_means=dimension.mean_.tolist(),
                     pca_sample_scales=dimension.scale_.tolist(),
                     pca_eigenvalues=dimension.eigenvalues_.tolist())
    return state


def evaluate_nested(frame, pipeline, param_grid, attributes, tag, *, target=None,
                    output_dir=None, model_dir=None, train_fraction=1.0):
    """Tune only within each outer training fold and predict each test row once.

    An empty grid gives an untuned baseline under exactly the same outer splits.
    Saved inner search scores are tuning diagnostics, never reported test quality.
    """
    protocol = load_config()["evaluation"]
    from src.data import REAL_SUBSTANCE_COLS
    target = target or selected_target()
    if target not in REAL_SUBSTANCE_COLS:
        raise ValueError("Target must be a documented real substance")
    directory = TABLES if output_dir is None else output_dir
    models = MODELS if model_dir is None else model_dir
    if protocol["scoring"] != "balanced_accuracy":
        raise ValueError("The predeclared selection measure is balanced_accuracy")
    X = frame.loc[:,attributes].reset_index(drop=True)
    y = yearly_user_flag(frame[target]).to_numpy()
    ids = frame.ID.to_numpy()
    predicted = np.full(len(y),-1,dtype=int)
    fold_ids = np.zeros(len(y),dtype=int)
    folds, tuning, memberships, states = [], [], [], []
    directory.mkdir(parents=True,exist_ok=True)
    models.mkdir(parents=True,exist_ok=True)
    for fold, (train, test, inner) in enumerate(nested_splits(y),1):
        train = stratified_training_prefix(train, y, train_fraction, fold)
        if train_fraction < 1:
            splitter = StratifiedKFold(protocol["inner_folds"], shuffle=protocol["shuffle"],
                                       random_state=protocol["inner_seed"])
            inner = list(splitter.split(np.zeros(len(train)), y[train]))
        search = GridSearchCV(pipeline, param_grid, scoring=protocol["scoring"],
                              cv=inner, refit=True, n_jobs=protocol["n_jobs"],
                              error_score="raise", return_train_score=False)
        search.fit(X.iloc[train],y[train])
        predicted[test] = search.predict(X.iloc[test])
        fold_ids[test] = fold
        row = dict(experiment=tag, fold=fold, n_train=len(train), n_test=len(test),
                   train_balanced_accuracy=float(balanced_accuracy_score(y[train], search.predict(X.iloc[train]))),
                   **score_predictions(y[test],predicted[test]),
                   best_params=json.dumps(search.best_params_,sort_keys=True),
                   inner_best_balanced_accuracy=float(search.best_score_))
        folds.append(row)
        for i, params in enumerate(search.cv_results_["params"]):
            tuning.append(dict(experiment=tag,fold=fold,params=json.dumps(params,sort_keys=True),
                               inner_mean=float(search.cv_results_["mean_test_score"][i]),
                               inner_sd=float(search.cv_results_["std_test_score"][i]),
                               selected=i==search.best_index_))
        joblib.dump(search.best_estimator_,models/f"{tag}_fold{fold}.joblib")
        states.append(dict(fold=fold, **fitted_pipeline_state(search.best_estimator_)))
        memberships.append(dict(fold=fold, train_ids=ids[train].tolist(), test_ids=ids[test].tolist(),
                                inner=[dict(train_ids=ids[train[a]].tolist(),
                                            validation_ids=ids[train[b]].tolist()) for a,b in inner]))
        print(f"{tag} fold {fold}: BA={row['balanced_accuracy']:.4f}; {row['best_params']}",flush=True)
    if np.any(predicted < 0):
        raise AssertionError("Every row must have exactly one held-out prediction")
    pd.DataFrame(dict(ID=ids,fold=fold_ids,y_true=y,y_pred=predicted)).to_csv(
        directory/f"{tag}_predictions.csv",index=False)
    folds = pd.DataFrame(folds)
    folds.to_csv(directory/f"{tag}_folds.csv",index=False)
    pd.DataFrame(tuning).to_csv(directory/f"{tag}_tuning.csv",index=False)
    (directory/f"{tag}_splits.json").write_text(json.dumps(
        dict(target=target, train_fraction=train_fraction, folds=memberships), indent=2)+'\n')
    (directory/f"{tag}_states.json").write_text(json.dumps(states, indent=2)+'\n')
    return dict(experiment=tag,mean_balanced_accuracy=float(folds.balanced_accuracy.mean()),
                sd_balanced_accuracy=float(folds.balanced_accuracy.std(ddof=1)),
                mean_train_balanced_accuracy=float(folds.train_balanced_accuracy.mean()),
                mean_n_train=float(folds.n_train.mean()),
                **{f"pooled_{k}": v for k,v in score_predictions(y,predicted).items()})
