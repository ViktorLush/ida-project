"""Train-only cuts and balanced class weights beside the frozen Coke fits.

Default-cut predictions, grids and joblibs stay in place. New tags are
``threshold``, ``balanced`` and ``balanced_threshold``. A cut is chosen from
out-of-fold scores inside each outer training fold. Balanced weights retune the
existing grids. Neither step reads an outer-test label.
"""
from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone

from src.config import PROJECT_ROOT, load_config
from src.data import INPUT_COLS, decode_demographic, load_quantified
from src.evaluation import (
    evaluate_nested, fitted_pipeline_state, nested_splits, score_predictions, selected_target,
)
from src.extension_config import MODELS, TABLES, extension_config
from src.extension_experiments import (
    conditional_ba_interval, experiment_tag, paired_prediction_interval, variant_spec,
)
from src.models import model_specs
from src.operating_point import estimator_scores, labels_at_threshold, select_ba_threshold
from src.preprocessing import analysis_frame, yearly_user_flag

DECISION_CONFIG = PROJECT_ROOT / "configs" / "coke_decisions.yaml"
RULES = ("threshold", "balanced", "balanced_threshold")
SUMMARY_COLUMNS = [
    "experiment", "model", "rule", "frozen_baseline", "mean_balanced_accuracy",
    "sd_balanced_accuracy", "mean_train_balanced_accuracy", "mean_oof_balanced_accuracy",
    "mean_threshold", "score_kind", "mean_n_train", "pooled_balanced_accuracy",
    "pooled_accuracy", "pooled_user_precision", "pooled_user_recall", "pooled_nonuser_recall",
    "pooled_user_f1", "pooled_tn", "pooled_fp", "pooled_fn", "pooled_tp", "n_rows", "n_user",
]


def decision_settings():
    """Read the declared rules and reject a file the runner does not implement."""
    with DECISION_CONFIG.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    expected = {
        "rules": list(RULES),
        "families": ["logistic", "svm", "forest"],
        "class_weight": "balanced",
        "selection": "mean_inner_balanced_accuracy",
        "tie_break": "nearest_default_then_higher",
        "transfer_rule": "threshold",
    }
    if settings != expected:
        raise ValueError(f"configs/coke_decisions.yaml must match the implemented rules: {expected}")
    return settings


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_ready(value):
    """Convert NumPy scalars before writing JSON."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if np.isnan(value) else value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, payload):
    path.write_text(json.dumps(json_ready(payload), indent=2) + "\n")


def guard_destination(tag):
    """Refuse tags that would replace a frozen baseline or transfer file."""
    suffix = tag.split("__")[-1]
    transfers = {f"transfer_{direction}_{rule}"
                 for direction in ("UK_to_USA", "USA_to_UK")
                 for rule in ("threshold", "balanced")}
    allowed = suffix in RULES or suffix in transfers
    if not allowed or "__all" in tag or suffix.endswith("_raw_scores"):
        raise ValueError(f"Refusing to write frozen tag {tag}")


def weighted_pipeline(model, class_weight):
    pipeline, grid = model_specs()[model]
    if class_weight is not None:
        pipeline.set_params(classifier__class_weight=class_weight)
    return pipeline, grid


def code_signature():
    names = [
        "src/operating_point.py", "src/decision_experiments.py", "src/models.py",
        "src/preprocessing.py", "src/evaluation.py", "configs/experiment.yaml",
        "configs/coke_decisions.yaml",
    ]
    return {name: file_sha256(PROJECT_ROOT / name) for name in names}


def cache_current(tag, signature):
    path = TABLES / f"{tag}_completed.json"
    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    required = [TABLES / f"{tag}_{name}" for name in ("predictions.csv", "folds.csv", "states.json", "splits.json")]
    return saved.get("signature") == signature and all(item.exists() for item in required)


def frozen_paths():
    paths = [TABLES / "model_summary.csv", TABLES / "transfer_summary.csv", TABLES / "recommendations.json"]
    for model in ("logistic", "svm", "forest", "baseline"):
        paths.append(TABLES / f"Coke__{model}__all_predictions.csv")
        paths.append(TABLES / f"Coke__{model}__all_folds.csv")
        for fold in range(1, load_config()["evaluation"]["outer_folds"] + 1):
            paths.append(MODELS / f"Coke__{model}__all_fold{fold}.joblib")
    for model in ("logistic", "svm", "forest"):
        for source, destination in (("UK", "USA"), ("USA", "UK")):
            tag = f"Coke__{model}__transfer_{source}_to_{destination}"
            paths.append(TABLES / f"{tag}_predictions.csv")
            paths.append(MODELS / f"{tag}.joblib")
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Frozen Coke evidence is missing: {missing[0]}")
    # Include every saved artifact under the frozen primary tags, including sidecars.
    return sorted(set(paths) | set(TABLES.glob("Coke__*__all_*")) | set(MODELS.glob("Coke__*__all_*")))


def fingerprint(paths):
    return {str(path.relative_to(PROJECT_ROOT)): file_sha256(path) for path in paths}


def assert_unchanged(before, paths):
    after = fingerprint(paths)
    changed = [key for key, value in before.items() if after.get(key) != value]
    if changed:
        raise RuntimeError("Frozen Coke artifacts changed: " + ", ".join(changed))


def assert_fold_file_matches_predictions(tag):
    predictions = pd.read_csv(TABLES / f"{tag}_predictions.csv")
    folds = pd.read_csv(TABLES / f"{tag}_folds.csv")
    if set(predictions.fold) != set(folds.fold):
        raise AssertionError(f"{tag} folds do not match held-out rows")
    for row in folds.itertuples(index=False):
        part = predictions.loc[predictions.fold == row.fold]
        actual = score_predictions(part.y_true.to_numpy(), part.y_pred.to_numpy())
        for key, value in actual.items():
            np.testing.assert_allclose(getattr(row, key), value, rtol=0, atol=1e-12)
    return predictions, folds


def measured_row(model, rule, tag, *, frozen):
    predictions, folds = assert_fold_file_matches_predictions(tag)
    pooled = score_predictions(predictions.y_true.to_numpy(), predictions.y_pred.to_numpy())
    row = dict(
        experiment=tag, model=model, rule=rule, frozen_baseline=bool(frozen),
        mean_balanced_accuracy=float(folds.balanced_accuracy.mean()),
        sd_balanced_accuracy=float(folds.balanced_accuracy.std(ddof=1)),
        mean_train_balanced_accuracy=float(folds.train_balanced_accuracy.mean()),
        mean_n_train=float(folds.n_train.mean()),
        n_rows=int(len(predictions)), n_user=int(predictions.y_true.sum()),
        **{f"pooled_{key}": value for key, value in pooled.items()},
    )
    if "oof_balanced_accuracy" in folds.columns:
        kinds = folds.score_kind.unique().tolist()
        if len(kinds) != 1:
            raise AssertionError(f"{tag} mixed score types")
        row.update(
            mean_oof_balanced_accuracy=float(folds.oof_balanced_accuracy.mean()),
            mean_threshold=float(folds.threshold.mean()),
            score_kind=str(kinds[0]),
        )
    elif rule == "balanced":
        row.update(
            mean_oof_balanced_accuracy=np.nan,
            mean_threshold=0.0 if model == "svm" else 0.5,
            score_kind="decision_function" if model == "svm" else "predict_proba",
        )
    else:
        row.update(mean_oof_balanced_accuracy=np.nan, mean_threshold=np.nan, score_kind="")
    if np.any(predictions.y_pred.to_numpy() < 0):
        raise AssertionError(f"{tag} has missing predictions")
    return row


def cohort_arrays(frame):
    target = selected_target()
    y = yearly_user_flag(frame[target]).to_numpy()
    if not np.array_equal(frame.ID.to_numpy(), pd.read_csv(TABLES / "Coke__logistic__all_predictions.csv").ID.to_numpy()):
        raise AssertionError("Cohort order does not match the frozen logistic predictions")
    return frame.loc[:, INPUT_COLS], y, frame.ID.to_numpy()


def ensure_oof_rule(frame, model, source_variant, dest_rule, class_weight):
    """Apply one saved fit's scores to a cut chosen inside the outer training fold."""
    source = experiment_tag(model, source_variant)
    dest = experiment_tag(model, dest_rule)
    guard_destination(dest)
    attributes = list(INPUT_COLS)
    joblibs = [MODELS / f"{source}_fold{fold}.joblib"
               for fold in range(1, load_config()["evaluation"]["outer_folds"] + 1)]
    signature = dict(
        procedure="oof_mean_inner_balanced_accuracy", model=model, source=source, destination=dest,
        class_weight=class_weight, code=code_signature(),
        source_folds=file_sha256(TABLES / f"{source}_folds.csv"),
        source_predictions=file_sha256(TABLES / f"{source}_predictions.csv"),
        source_models={path.name: file_sha256(path) for path in joblibs},
    )
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    if cache_current(dest, digest):
        print(f"Reuse verified decision run {dest}", flush=True)
        return
    X, y, ids = cohort_arrays(frame)
    saved = pd.read_csv(TABLES / f"{source}_predictions.csv")
    if not np.array_equal(saved.ID.to_numpy(), ids) or not np.array_equal(saved.y_true.to_numpy(), y):
        raise AssertionError(f"{source} predictions do not match this cohort")
    source_folds = pd.read_csv(TABLES / f"{source}_folds.csv").set_index("fold")
    template, _ = weighted_pipeline(model, class_weight)
    predicted = np.full(len(y), -1, dtype=int)
    held_scores = np.full(len(y), np.nan)
    held_thresholds = np.full(len(y), np.nan)
    fold_ids = np.zeros(len(y), dtype=int)
    fold_rows, states = [], []
    for fold, (train, test, inner) in enumerate(nested_splits(y), 1):
        if not np.all(saved.fold.to_numpy()[test] == fold):
            raise AssertionError(f"{source} held-out fold {fold} does not match the shared split plan")
        params = json.loads(source_folds.loc[fold, "best_params"])
        fitted = joblib.load(MODELS / f"{source}_fold{fold}.joblib")
        if class_weight is None and fitted.named_steps["classifier"].get_params()["class_weight"] is not None:
            raise AssertionError(f"{source} fold {fold} already carries class weights")
        if class_weight is not None and fitted.named_steps["classifier"].class_weight != class_weight:
            raise AssertionError(f"{source} fold {fold} is missing the requested class weight")
        test_scores, default, kind = estimator_scores(fitted, X.iloc[test])
        saved_test = saved.y_pred.to_numpy()[test]
        if not np.array_equal(labels_at_threshold(test_scores, default), saved_test):
            raise AssertionError(f"{source} fold {fold} default cut does not reproduce saved predictions")
        if not np.array_equal(fitted.predict(X.iloc[test]), saved_test):
            raise AssertionError(f"{source} fold {fold} predict() does not match the saved file")
        oof_scores = np.full(len(train), np.nan)
        oof_folds = np.full(len(train), -1, dtype=int)
        for piece, (inner_train, inner_valid) in enumerate(inner, 1):
            estimator = clone(template).set_params(**params)
            estimator.fit(X.iloc[train[inner_train]], y[train[inner_train]])
            part, part_default, part_kind = estimator_scores(estimator, X.iloc[train[inner_valid]])
            if part_kind != kind or part_default != default:
                raise AssertionError("Inner score scale differs from the saved outer model")
            oof_scores[inner_valid] = part
            oof_folds[inner_valid] = piece
        threshold, oof_ba = select_ba_threshold(y[train], oof_scores, default, oof_folds)
        test_pred = labels_at_threshold(test_scores, threshold)
        predicted[test] = test_pred
        held_scores[test] = test_scores
        held_thresholds[test] = threshold
        fold_ids[test] = fold
        train_scores, _, _ = estimator_scores(fitted, X.iloc[train])
        train_ba = score_predictions(y[train], labels_at_threshold(train_scores, threshold))["balanced_accuracy"]
        fold_rows.append(dict(
            experiment=dest, fold=fold, n_train=int(len(train)), n_test=int(len(test)),
            threshold=threshold, score_kind=kind, default_threshold=default,
            oof_balanced_accuracy=oof_ba, train_balanced_accuracy=train_ba,
            **score_predictions(y[test], test_pred),
            best_params=json.dumps(params, sort_keys=True),
            source_model=f"{source}_fold{fold}.joblib",
        ))
        states.append(dict(
            fold=fold, source_model=f"{source}_fold{fold}.joblib", threshold=threshold,
            score_kind=kind, **fitted_pipeline_state(fitted),
        ))
        print(f"{dest} fold {fold}: BA={fold_rows[-1]['balanced_accuracy']:.4f}; threshold={threshold:.6f}", flush=True)
    if np.any(predicted < 0) or not np.isfinite(held_scores).all():
        raise AssertionError("Every row needs one held-out score and prediction")
    pd.DataFrame(dict(
        ID=ids, fold=fold_ids, y_true=y, y_pred=predicted, y_score=held_scores, threshold=held_thresholds,
    )).to_csv(TABLES / f"{dest}_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(TABLES / f"{dest}_folds.csv", index=False)
    write_json(TABLES / f"{dest}_states.json", states)
    splits = json.loads((TABLES / f"{source}_splits.json").read_text())
    splits.update(decision_rule=dest_rule, source_experiment=source, class_weight=class_weight)
    write_json(TABLES / f"{dest}_splits.json", splits)
    summary = measured_row(model, dest_rule, dest, frozen=False)
    write_json(TABLES / f"{dest}_completed.json", dict(signature=digest, summary=summary))


def ensure_balanced_fit(frame, model, class_weight):
    """Retune one family with fixed balanced weights and the estimator default cut."""
    dest = experiment_tag(model, "balanced")
    guard_destination(dest)
    pipeline, grid = weighted_pipeline(model, class_weight)
    signature = dict(
        procedure="balanced_class_weight_default_cut", model=model, destination=dest,
        class_weight=class_weight, grid=grid, code=code_signature(),
        raw_file=file_sha256(PROJECT_ROOT / load_config()["paths"]["quantified"]),
        ids=frame.ID.tolist(), config=load_config(),
    )
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()
    joblibs = [MODELS / f"{dest}_fold{fold}.joblib"
               for fold in range(1, load_config()["evaluation"]["outer_folds"] + 1)]
    if cache_current(dest, digest) and all(path.exists() for path in joblibs):
        print(f"Reuse verified decision run {dest}", flush=True)
        return
    evaluate_nested(frame, pipeline, grid, list(INPUT_COLS), dest, output_dir=TABLES, model_dir=MODELS)
    for path in joblibs:
        fitted = joblib.load(path)
        if fitted.named_steps["classifier"].class_weight != class_weight:
            raise AssertionError(f"{path.name} was fit without the requested class weight")
    summary = measured_row(model, "balanced", dest, frozen=False)
    write_json(TABLES / f"{dest}_completed.json", dict(signature=digest, summary=summary))


def ensure_transfer_cut(frame, model):
    """Move the saved geographic fits' cuts using source inner scores only."""
    labels = decode_demographic(frame.Country, "Country")
    target = selected_target()
    rows = []
    transfer = pd.read_csv(TABLES / "transfer_summary.csv")
    for source_name, destination_name in (("UK", "USA"), ("USA", "UK")):
        source_tag = experiment_tag(model, f"transfer_{source_name}_to_{destination_name}")
        dest = experiment_tag(model, f"transfer_{source_name}_to_{destination_name}_threshold")
        guard_destination(dest)
        signature = dict(
            procedure="transfer_oof_threshold", model=model, source=source_tag, destination=dest,
            code=code_signature(),
            source_predictions=file_sha256(TABLES / f"{source_tag}_predictions.csv"),
            source_model=file_sha256(MODELS / f"{source_tag}.joblib"),
            source_splits=file_sha256(TABLES / f"{source_tag}_splits.json"),
        )
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        cache = TABLES / f"{dest}_completed.json"
        if cache.exists() and json.loads(cache.read_text()).get("signature") == digest and (TABLES / f"{dest}_predictions.csv").exists():
            rows.append(json.loads(cache.read_text())["summary"])
            print(f"Reuse verified decision run {dest}", flush=True)
            continue
        training = frame.loc[labels.eq(source_name)].reset_index(drop=True)
        testing = frame.loc[labels.eq(destination_name)].reset_index(drop=True)
        membership = json.loads((TABLES / f"{source_tag}_splits.json").read_text())
        if membership["train_ids"] != training.ID.tolist() or membership["test_ids"] != testing.ID.tolist():
            raise AssertionError(f"{source_tag} split IDs do not match the country cohorts")
        pipeline, _, attributes = variant_spec(model, "no_country")
        if "Country" in attributes:
            raise AssertionError("Geographic fits must drop Country")
        y_train = yearly_user_flag(training[target]).to_numpy()
        saved = pd.read_csv(TABLES / f"{source_tag}_predictions.csv")
        if not np.array_equal(saved.ID.to_numpy(), testing.ID.to_numpy()):
            raise AssertionError(f"{source_tag} destination IDs changed")
        params = json.loads(transfer.loc[transfer.experiment == source_tag, "best_params"].iloc[0])
        positions = {identifier: index for index, identifier in enumerate(training.ID.tolist())}
        oof_scores = np.full(len(training), np.nan)
        oof_folds = np.full(len(training), -1, dtype=int)
        fitted = joblib.load(MODELS / f"{source_tag}.joblib")
        test_scores, default, kind = estimator_scores(fitted, testing.loc[:, attributes])
        if not np.array_equal(labels_at_threshold(test_scores, default), saved.y_pred.to_numpy()):
            raise AssertionError(f"{source_tag} default cut does not reproduce saved transfer predictions")
        for piece, block in enumerate(membership["inner"], 1):
            inner_train = np.array([positions[identifier] for identifier in block["train_ids"]])
            inner_valid = np.array([positions[identifier] for identifier in block["validation_ids"]])
            estimator = clone(pipeline).set_params(**params)
            estimator.fit(training.loc[:, attributes].iloc[inner_train], y_train[inner_train])
            part, _, _ = estimator_scores(estimator, training.loc[:, attributes].iloc[inner_valid])
            oof_scores[inner_valid] = part
            oof_folds[inner_valid] = piece
        threshold, oof_ba = select_ba_threshold(y_train, oof_scores, default, oof_folds)
        predicted = labels_at_threshold(test_scores, threshold)
        y_test = yearly_user_flag(testing[target]).to_numpy()
        lower, upper = conditional_ba_interval(y_test, predicted)
        delta, low, high = paired_prediction_interval(
            y_test, predicted, saved.y_pred.to_numpy(),
            repeats=extension_config()["diagnostics"]["bootstrap_repeats"],
            seed=load_config()["random_seed"],
        )
        baseline = transfer.loc[transfer.experiment == source_tag].iloc[0]
        row = dict(
            model=model, source=source_name, destination=destination_name, rule="threshold",
            experiment=dest, threshold=threshold, score_kind=kind, oof_balanced_accuracy=oof_ba,
            **score_predictions(y_test, predicted),
            baseline_balanced_accuracy=float(baseline.balanced_accuracy),
            baseline_user_recall=float(baseline.user_recall),
            baseline_nonuser_recall=float(baseline.nonuser_recall),
            paired_ba_difference=delta, paired_ci_lower=low, paired_ci_upper=high,
            conditional_ci_lower=lower, conditional_ci_upper=upper,
            n_train=int(len(training)), n_test=int(len(testing)),
        )
        pd.DataFrame(dict(
            ID=testing.ID.to_numpy(), y_true=y_test, y_pred=predicted, y_score=test_scores, threshold=threshold,
        )).to_csv(TABLES / f"{dest}_predictions.csv", index=False)
        write_json(cache, dict(signature=digest, summary=row))
        print(f"{dest}: destination BA={row['balanced_accuracy']:.4f} (default cut {baseline.balanced_accuracy:.4f})", flush=True)
        rows.append(row)
    return rows


def write_summaries(frame):
    settings = decision_settings()
    y = yearly_user_flag(frame[selected_target()]).to_numpy()
    rows = []
    primary = pd.read_csv(TABLES / "model_summary.csv")
    for record in primary.to_dict("records"):
        tag = record["experiment"]
        predictions, folds = assert_fold_file_matches_predictions(tag)
        np.testing.assert_allclose(record["mean_balanced_accuracy"], folds.balanced_accuracy.mean(), rtol=0, atol=1e-12)
        pooled = score_predictions(predictions.y_true.to_numpy(), predictions.y_pred.to_numpy())
        for key, value in pooled.items():
            np.testing.assert_allclose(record[f"pooled_{key}"], value, rtol=0, atol=1e-12)
        rows.append(dict(
            experiment=tag, model=record["model"], rule="default", frozen_baseline=True,
            mean_balanced_accuracy=float(record["mean_balanced_accuracy"]),
            sd_balanced_accuracy=float(record["sd_balanced_accuracy"]),
            mean_train_balanced_accuracy=float(record["mean_train_balanced_accuracy"]),
            mean_oof_balanced_accuracy=np.nan, mean_threshold=np.nan, score_kind="",
            mean_n_train=float(record["mean_n_train"]),
            n_rows=int(record["n_rows"]), n_user=int(record["n_user"]),
            **{f"pooled_{key}": record[f"pooled_{key}"] for key in pooled},
        ))
    for model in settings["families"]:
        for rule in ("threshold", "balanced", "balanced_threshold"):
            rows.append(measured_row(model, rule, experiment_tag(model, rule), frozen=False))
    summary = pd.DataFrame(rows)[SUMMARY_COLUMNS]
    summary.to_csv(TABLES / "decision_summary.csv", index=False)

    reference = pd.read_csv(TABLES / "Coke__svm__all_predictions.csv")
    paired_rows = []
    repeats = extension_config()["diagnostics"]["bootstrap_repeats"]
    seed = load_config()["random_seed"]
    for model in settings["families"]:
        matched = pd.read_csv(TABLES / f"Coke__{model}__all_predictions.csv")
        for rule in ("threshold", "balanced", "balanced_threshold"):
            candidate = pd.read_csv(TABLES / f"{experiment_tag(model, rule)}_predictions.csv")
            for name, base in (("matched_default", matched), ("svc_default", reference)):
                pd.testing.assert_frame_equal(candidate[["ID", "y_true", "fold"]],
                                              base[["ID", "y_true", "fold"]])
                if not np.array_equal(candidate.y_true.to_numpy(), y):
                    raise AssertionError("Paired labels do not match the cohort")
                delta, low, high = paired_prediction_interval(
                    y, candidate.y_pred.to_numpy(), base.y_pred.to_numpy(), repeats=repeats, seed=seed,
                )
                paired_rows.append(dict(
                    model=model, rule=rule, reference=name, experiment=experiment_tag(model, rule),
                    reference_experiment=experiment_tag("svm" if name == "svc_default" else model, "all"),
                    paired_ba_difference=delta, paired_ci_lower=low, paired_ci_upper=high,
                ))
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(TABLES / "decision_paired.csv", index=False)
    fold_frames = []
    for model in settings["families"]:
        for rule in ("threshold", "balanced_threshold"):
            folds = pd.read_csv(TABLES / f"{experiment_tag(model, rule)}_folds.csv")
            folds.insert(0, "model", model)
            folds.insert(1, "rule", rule)
            fold_frames.append(folds)
    pd.concat(fold_frames, ignore_index=True).to_csv(TABLES / "decision_folds.csv", index=False)
    return summary, paired


def run_decision_rules():
    """Fit the declared decision rules without replacing frozen Coke outputs."""
    settings = decision_settings()
    paths = frozen_paths()
    before = fingerprint(paths)
    frame = analysis_frame(load_quantified()).reset_index(drop=True)
    class_weight = settings["class_weight"]
    for model in settings["families"]:
        ensure_oof_rule(frame, model, "all", "threshold", None)
    for model in settings["families"]:
        ensure_balanced_fit(frame, model, class_weight)
    for model in settings["families"]:
        ensure_oof_rule(frame, model, "balanced", "balanced_threshold", class_weight)
    transfer_rows = []
    for model in settings["families"]:
        transfer_rows.extend(ensure_transfer_cut(frame, model))
    pd.DataFrame(transfer_rows).to_csv(TABLES / "decision_transfer_summary.csv", index=False)
    summary, _paired = write_summaries(frame)
    assert_unchanged(before, paths)
    print(summary[["model", "rule", "mean_balanced_accuracy", "pooled_user_recall", "pooled_nonuser_recall"]].to_string(index=False), flush=True)
    return summary
