"""Source-only balanced-weight transfer and contrasts among saved decision rules.

The pooled balanced-weight fits are not a geographic result. This module retunes
the same grids in the source country with balanced class weights and scores the
other country. Destination labels are not used to choose settings. Frozen
transfer files are only read.
"""
from __future__ import annotations

import hashlib
import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.config import PROJECT_ROOT, load_config
from src.data import decode_demographic, load_quantified
from src.decision_experiments import (
    assert_unchanged, code_signature, file_sha256, fingerprint, frozen_paths, guard_destination, json_ready, write_json,
)
from src.evaluation import score_predictions, selected_target
from src.extension_config import MODELS, TABLES, extension_config
from src.extension_experiments import (
    conditional_ba_interval, experiment_tag, paired_prediction_interval, variant_spec,
)
from src.preprocessing import analysis_frame, yearly_user_flag


def _inner_indices(training, membership):
    positions = {identifier: index for index, identifier in enumerate(training.ID.tolist())}
    return [(
        [positions[identifier] for identifier in block["train_ids"]],
        [positions[identifier] for identifier in block["validation_ids"]],
    ) for block in membership["inner"]]


def run_balanced_geographic_transfer():
    """Retune UK/USA transfers with balanced weights and write a separate summary."""
    paths = frozen_paths()
    before = fingerprint(paths)
    frame = analysis_frame(load_quantified()).reset_index(drop=True)
    labels = decode_demographic(frame.Country, "Country")
    target = selected_target()
    protocol = load_config()["evaluation"]
    transfer = pd.read_csv(TABLES / "transfer_summary.csv")
    rows = []
    for source_name, destination_name in (("UK", "USA"), ("USA", "UK")):
        training = frame.loc[labels.eq(source_name)].reset_index(drop=True)
        testing = frame.loc[labels.eq(destination_name)].reset_index(drop=True)
        y_train = yearly_user_flag(training[target]).to_numpy()
        for model in ("logistic", "svm", "forest"):
            source_tag = experiment_tag(model, f"transfer_{source_name}_to_{destination_name}")
            dest = experiment_tag(model, f"transfer_{source_name}_to_{destination_name}_balanced")
            guard_destination(dest)
            membership = json.loads((TABLES / f"{source_tag}_splits.json").read_text())
            if membership["train_ids"] != training.ID.tolist() or membership["test_ids"] != testing.ID.tolist():
                raise AssertionError(f"{source_tag} split IDs do not match the country cohorts")
            pipeline, grid, attributes = variant_spec(model, "no_country")
            pipeline.set_params(classifier__class_weight="balanced")
            if "Country" in attributes:
                raise AssertionError("Geographic fits must drop Country")
            signature = dict(
                procedure="transfer_balanced_class_weight", model=model, destination=dest,
                class_weight="balanced", grid=grid, code=code_signature(),
                transfer_code=file_sha256(PROJECT_ROOT / "src" / "decision_transfer.py"),
                source_splits=file_sha256(TABLES / f"{source_tag}_splits.json"),
                raw_file=file_sha256(PROJECT_ROOT / load_config()["paths"]["quantified"]),
                config=load_config(),
            )
            digest = hashlib.sha256(json.dumps(json_ready(signature), sort_keys=True).encode()).hexdigest()
            cache = TABLES / f"{dest}_completed.json"
            predictions_path = TABLES / f"{dest}_predictions.csv"
            if cache.exists() and json.loads(cache.read_text()).get("signature") == digest and predictions_path.exists():
                rows.append(json.loads(cache.read_text())["summary"])
                print(f"Reuse verified decision run {dest}", flush=True)
                continue
            search = GridSearchCV(
                pipeline, grid, scoring=protocol["scoring"], cv=_inner_indices(training, membership),
                n_jobs=protocol["n_jobs"], refit=True, error_score="raise",
            )
            search.fit(training.loc[:, attributes], y_train)
            if search.best_estimator_.named_steps["classifier"].class_weight != "balanced":
                raise AssertionError(f"{dest} lost the balanced class weight")
            if any("Country" in cols for _, _, cols in search.best_estimator_.named_steps["preprocess"].transformers):
                raise AssertionError(f"{dest} retained Country")
            predicted = search.predict(testing.loc[:, attributes])
            y_test = yearly_user_flag(testing[target]).to_numpy()
            saved = pd.read_csv(TABLES / f"{source_tag}_predictions.csv")
            if not saved.ID.tolist() == testing.ID.tolist():
                raise AssertionError(f"{source_tag} destination IDs changed")
            lower, upper = conditional_ba_interval(y_test, predicted)
            delta, low, high = paired_prediction_interval(
                y_test, predicted, saved.y_pred.to_numpy(),
                repeats=extension_config()["diagnostics"]["bootstrap_repeats"],
                seed=load_config()["random_seed"],
            )
            baseline = transfer.loc[transfer.experiment == source_tag].iloc[0]
            row = dict(
                model=model, source=source_name, destination=destination_name, rule="balanced",
                experiment=dest, threshold=0.0 if model == "svm" else 0.5, score_kind="",
                inner_best_balanced_accuracy=float(search.best_score_),
                **score_predictions(y_test, predicted),
                baseline_balanced_accuracy=float(baseline.balanced_accuracy),
                baseline_user_recall=float(baseline.user_recall),
                baseline_nonuser_recall=float(baseline.nonuser_recall),
                paired_ba_difference=delta, paired_ci_lower=low, paired_ci_upper=high,
                conditional_ci_lower=lower, conditional_ci_upper=upper,
                n_train=int(len(training)), n_test=int(len(testing)),
                best_params=json.dumps(search.best_params_, sort_keys=True),
            )
            pd.DataFrame(dict(ID=testing.ID.to_numpy(), y_true=y_test, y_pred=predicted)).to_csv(
                predictions_path, index=False)
            joblib.dump(search.best_estimator_, MODELS / f"{dest}.joblib")
            write_json(TABLES / f"{dest}_splits.json", membership)
            write_json(cache, dict(signature=digest, summary=row))
            print(
                f"{dest}: destination BA={row['balanced_accuracy']:.4f} "
                f"(default cut {baseline.balanced_accuracy:.4f})",
                flush=True,
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "decision_transfer_balanced_summary.csv", index=False)
    _write_rule_contrasts()
    assert_unchanged(before, paths)
    return pd.DataFrame(rows)


def _write_rule_contrasts():
    """Paired gaps among the leading added rules, using saved held-out predictions."""
    frame = analysis_frame(load_quantified()).reset_index(drop=True)
    y = yearly_user_flag(frame[selected_target()]).to_numpy()
    repeats = extension_config()["diagnostics"]["bootstrap_repeats"]
    seed = load_config()["random_seed"]
    pairs = [
        ("svm", "balanced", "logistic", "threshold"),
        ("svm", "balanced", "logistic", "balanced"),
        ("svm", "balanced", "forest", "balanced"),
        ("logistic", "threshold", "logistic", "balanced"),
        ("forest", "threshold", "forest", "balanced"),
        ("svm", "threshold", "svm", "balanced"),
    ]
    rows = []
    for model, rule, other_model, other_rule in pairs:
        first = pd.read_csv(TABLES / f"{experiment_tag(model, rule)}_predictions.csv")
        second = pd.read_csv(TABLES / f"{experiment_tag(other_model, other_rule)}_predictions.csv")
        if not first.ID.tolist() == second.ID.tolist() == frame.ID.tolist():
            raise AssertionError("Contrast predictions are not on the frozen cohort order")
        delta, low, high = paired_prediction_interval(
            y, first.y_pred.to_numpy(), second.y_pred.to_numpy(), repeats=repeats, seed=seed,
        )
        rows.append(dict(
            model=model, rule=rule, reference_model=other_model, reference_rule=other_rule,
            paired_ba_difference=delta, paired_ci_lower=low, paired_ci_upper=high,
        ))
    pd.DataFrame(rows).to_csv(TABLES / "decision_rule_contrasts.csv", index=False)
