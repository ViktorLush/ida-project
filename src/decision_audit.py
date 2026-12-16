"""Read-only checks of saved Coke decisions, with optional inner-cut replay."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from src.config import load_config
from src.data import INPUT_COLS, decode_demographic
from src.decision_experiments import (
    RULES, decision_settings, measured_row, weighted_pipeline,
)
from src.evaluation import fitted_pipeline_state, nested_splits, score_predictions, selected_target
from src.extension_config import MODELS, TABLES, extension_config
from src.extension_experiments import conditional_ba_interval, experiment_tag, paired_prediction_interval, variant_spec
from src.operating_point import estimator_scores, labels_at_threshold, select_ba_threshold
from src.preprocessing import yearly_user_flag

KEYS = ['ID', 'y_true', 'fold']


def table(name):
    return pd.read_csv(TABLES/f'{name}.csv', float_precision='round_trip')


def saved_predictions(tag):
    return table(f'{tag}_predictions')


def same_numbers(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def memberships(ids, train, test, inner, fold):
    return dict(fold=fold, train_ids=ids[train].tolist(), test_ids=ids[test].tolist(),
                inner=[dict(train_ids=ids[train[a]].tolist(), validation_ids=ids[train[b]].tolist())
                       for a,b in inner])


def verify_fit(fitted, training, attributes, weight):
    """Check the actual pipeline inputs and fitted scaler against training rows."""
    assert list(fitted.feature_names_in_) == list(attributes)
    assert fitted.named_steps['classifier'].get_params().get('class_weight') == weight
    state = fitted_pipeline_state(fitted)
    columns = state['score_attributes']
    same_numbers(state['score_means'], training[columns].mean())
    same_numbers(state['score_scales'], training[columns].std(ddof=0))
    return state


def replay_cut(template, params, X, y, inner, default, kind):
    """Rebuild only the three train-side OOF fits at the saved parameters in memory."""
    scores = np.full(len(y), np.nan)
    folds = np.full(len(y), -1)
    for number, (train, validation) in enumerate(inner, 1):
        assert not np.intersect1d(train, validation).size
        fitted = clone(template).set_params(**params).fit(X.iloc[train], y[train])
        values, fold_default, fold_kind = estimator_scores(fitted, X.iloc[validation])
        assert (fold_default, fold_kind) == (default, kind)
        assert np.all(folds[validation] == -1)
        scores[validation] = values
        folds[validation] = number
    assert np.all(folds > 0)
    return select_ba_threshold(y, scores, default, folds)


def verify_tuning(tag, grid, fold_rows):
    traces = table(f'{tag}_tuning')
    expected = list(ParameterGrid(grid))
    assert set(traces.fold) == set(fold_rows.fold)
    for row in fold_rows.itertuples():
        entries = traces.loc[traces.fold == row.fold]
        assert [json.loads(p) for p in entries.params] == expected
        assert entries.selected.sum() == 1
        winner = entries.loc[entries.selected].iloc[0]
        assert json.loads(winner.params) == json.loads(row.best_params)
        same_numbers(winner.inner_mean, entries.inner_mean.max())
        same_numbers(winner.inner_mean, row.inner_best_balanced_accuracy)


def verify_nested_decisions(frame, *, replay=False):
    """Check shared folds, saved fits, metrics and cuts against the frozen families."""
    settings = decision_settings()
    model_names = [*settings['families'], 'baseline']
    X = frame[INPUT_COLS]
    y = yearly_user_flag(frame[selected_target()]).to_numpy()
    ids = frame.ID.to_numpy()
    plan = nested_splits(y)
    expected = [memberships(ids, train, test, inner, fold)
                for fold, (train, test, inner) in enumerate(plan, 1)]
    fold_ids = np.zeros(len(y), dtype=int)
    for fold, (_, test, _) in enumerate(plan, 1):
        fold_ids[test] = fold
    key_frame = pd.DataFrame(dict(ID=ids, y_true=y, fold=fold_ids))
    summary = table('decision_summary').set_index('experiment', verify_integrity=True)
    baseline = table('model_summary').set_index('experiment', verify_integrity=True)
    tags = {experiment_tag(model, 'all' if rule == 'default' else rule)
            for model in model_names for rule in (('default',) if model == 'baseline' else ('default', *RULES))}
    assert set(summary.index) == tags
    assert set(baseline.index) == {experiment_tag(model, 'all') for model in model_names}
    cut_rows = []
    for model in model_names:
        for rule in (('default',) if model == 'baseline' else ('default', *RULES)):
            tag = experiment_tag(model, 'all' if rule == 'default' else rule)
            predictions = saved_predictions(tag)
            pd.testing.assert_frame_equal(predictions[KEYS], key_frame)
            assert set(predictions.y_pred.unique()) <= {0, 1}
            split = json.loads((TABLES/f'{tag}_splits.json').read_text())
            assert split['target'] == selected_target() and split['train_fraction'] == 1.0
            assert split['folds'] == expected, tag
            frozen = rule == 'default'
            measured = measured_row(model, rule, tag, frozen=frozen)
            saved = summary.loc[tag]
            for key, value in measured.items():
                if key == 'experiment':
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    same_numbers(saved[key], value)
                elif value == '':
                    assert pd.isna(saved[key])
                else:
                    assert saved[key] == value, (tag, key)
            if frozen:
                for key in baseline.columns.intersection(measured):
                    if isinstance(measured[key], (int, float)):
                        same_numbers(baseline.loc[tag,key], measured[key])
                    else:
                        assert baseline.loc[tag,key] == measured[key]
            folds = table(f'{tag}_folds')
            assert folds.fold.tolist() == list(range(1, len(plan)+1))
            weight = 'balanced' if rule.startswith('balanced') else None
            template, grid = weighted_pipeline(model, weight)
            uses_cut = rule in {'threshold', 'balanced_threshold'}
            source_tag = experiment_tag(model, 'balanced' if weight else 'all') if uses_cut else tag
            source = saved_predictions(source_tag)
            pd.testing.assert_frame_equal(predictions[KEYS], source[KEYS])
            source_folds = table(f'{source_tag}_folds').set_index('fold')
            if uses_cut:
                assert split['source_experiment'] == source_tag and split['decision_rule'] == rule
                assert split['class_weight'] == weight
                cut_rows.append(folds.assign(model=model, rule=rule))
            else:
                verify_tuning(tag, grid, folds)
            for row, (train, test, inner) in zip(folds.itertuples(), plan):
                assert row.n_train == len(train) and row.n_test == len(test)
                filename = f'{source_tag}_fold{row.fold}.joblib'
                fitted = joblib.load(MODELS/filename)
                verify_fit(fitted, X.iloc[train], INPUT_COLS, weight)
                params = json.loads(row.best_params)
                assert params == json.loads(source_folds.loc[row.fold, 'best_params'])
                assert all(fitted.get_params()[key] == value for key, value in params.items())
                default_pred = fitted.predict(X.iloc[test])
                np.testing.assert_array_equal(default_pred, source.y_pred.iloc[test])
                if model != 'baseline':
                    scores, default, kind = estimator_scores(fitted, X.iloc[test])
                    np.testing.assert_array_equal(labels_at_threshold(scores, default), default_pred)
                if uses_cut:
                    assert row.source_model == filename and (row.default_threshold, row.score_kind) == (default, kind)
                    same_numbers(predictions.y_score.iloc[test], scores)
                    same_numbers(predictions.threshold.iloc[test], row.threshold)
                    np.testing.assert_array_equal(labels_at_threshold(scores, row.threshold), predictions.y_pred.iloc[test])
                    if replay:
                        threshold, ba = replay_cut(template, params, X.iloc[train], y[train], inner, default, kind)
                        same_numbers([row.threshold, row.oof_balanced_accuracy], [threshold, ba])
    all_cuts = pd.concat(cut_rows, ignore_index=True).sort_values(['experiment','fold']).reset_index(drop=True)
    saved_cuts = table('decision_folds').sort_values(['experiment','fold']).reset_index(drop=True)
    pd.testing.assert_frame_equal(all_cuts[saved_cuts.columns], saved_cuts)
    return len(tags)


def verify_transfers(frame, *, replay=False):
    """Verify source-only splits and destination predictions for all three rule families."""
    labels = decode_demographic(frame.Country, 'Country')
    target = selected_target()
    attributes = [c for c in INPUT_COLS if c != 'Country']
    protocol = load_config()['evaluation']
    default_summary = table('transfer_summary').set_index('experiment', verify_integrity=True)
    n = 0
    for rule, name in [('threshold','decision_transfer_summary'), ('balanced','decision_transfer_balanced_summary')]:
        summary = table(name)
        assert set(summary.experiment) == {f'{tag}_{rule}' for tag in default_summary.index}
        assert summary.experiment.is_unique
        for row in summary.itertuples():
            source_tag = row.experiment.removesuffix(f'_{rule}')
            reference = default_summary.loc[source_tag]
            assert row.rule == rule
            assert (row.model, row.source, row.destination) == (reference.model, reference.source, reference.destination)
            source = frame.loc[labels.eq(row.source)]
            dest = frame.loc[labels.eq(row.destination)]
            ys, yd = [yearly_user_flag(part[target]).to_numpy() for part in (source, dest)]
            X, Z = source[attributes], dest[attributes]
            ids = source.ID.to_numpy()
            assert not set(ids) & set(dest.ID)
            splitter = StratifiedKFold(protocol['inner_folds'], shuffle=protocol['shuffle'], random_state=protocol['inner_seed'])
            inner = list(splitter.split(X, ys))
            split = json.loads((TABLES/f'{source_tag}_splits.json').read_text())
            assert split['train_ids'] == ids.tolist() and split['test_ids'] == dest.ID.tolist()
            assert split['inner'] == [dict(train_ids=ids[a].tolist(), validation_ids=ids[b].tolist()) for a,b in inner]
            saved = saved_predictions(source_tag)
            candidate = saved_predictions(row.experiment)
            pd.testing.assert_frame_equal(candidate[['ID','y_true']], saved[['ID','y_true']])
            np.testing.assert_array_equal(candidate.ID, dest.ID)
            np.testing.assert_array_equal(candidate.y_true, yd)
            assert (row.n_train, row.n_test) == (len(source), len(dest))
            weight = 'balanced' if rule == 'balanced' else None
            model_tag = row.experiment if weight else source_tag
            fitted = joblib.load(MODELS/f'{model_tag}.joblib')
            verify_fit(fitted, X, attributes, weight)
            scores, default, kind = estimator_scores(fitted, Z)
            model_pred = fitted.predict(Z)
            np.testing.assert_array_equal(labels_at_threshold(scores, default), model_pred)
            if weight:
                assert split == json.loads((TABLES/f'{model_tag}_splits.json').read_text())
                assert all(fitted.get_params()[k] == v for k,v in json.loads(row.best_params).items())
                assert row.threshold == default
                predicted = model_pred
            else:
                np.testing.assert_array_equal(model_pred, saved.y_pred)
                same_numbers(candidate.y_score, scores)
                same_numbers(candidate.threshold, row.threshold)
                assert row.score_kind == kind
                predicted = labels_at_threshold(scores, row.threshold)
                if replay:
                    template, _, _ = variant_spec(row.model, 'no_country')
                    cut, ba = replay_cut(template, json.loads(reference.best_params), X, ys, inner, default, kind)
                    same_numbers([row.threshold, row.oof_balanced_accuracy], [cut, ba])
            np.testing.assert_array_equal(predicted, candidate.y_pred)
            for key, value in score_predictions(yd, predicted).items():
                same_numbers(getattr(row, key), value)
            for key in ('balanced_accuracy','user_recall','nonuser_recall'):
                same_numbers(getattr(row, f'baseline_{key}'), reference[key])
            same_numbers([row.conditional_ci_lower, row.conditional_ci_upper], conditional_ba_interval(yd, predicted))
            same_numbers([row.paired_ba_difference, row.paired_ci_lower, row.paired_ci_upper],
                         paired_prediction_interval(yd, predicted, saved.y_pred.to_numpy(),
                             repeats=extension_config()['diagnostics']['bootstrap_repeats'], seed=load_config()['random_seed']))
            n += 1
    return n


def verify_decision_pairs():
    """Recompute the paired pooled deltas and intervals quoted in the report."""
    repeats = extension_config()['diagnostics']['bootstrap_repeats']
    seed = load_config()['random_seed']
    paired = table('decision_paired')
    contrasts = table('decision_rule_contrasts')
    assert len(paired) == 18 and len(contrasts) == 6
    pairs = [(r, r.experiment, r.reference_experiment) for r in paired.itertuples()]
    pairs += [(r, experiment_tag(r.model,r.rule), experiment_tag(r.reference_model,r.reference_rule))
              for r in contrasts.itertuples()]
    for row, first, second in pairs:
        a, b = saved_predictions(first), saved_predictions(second)
        pd.testing.assert_frame_equal(a[KEYS], b[KEYS])
        same_numbers([row.paired_ba_difference, row.paired_ci_lower, row.paired_ci_upper],
                     paired_prediction_interval(a.y_true.to_numpy(), a.y_pred.to_numpy(), b.y_pred.to_numpy(),
                                                repeats=repeats, seed=seed))
