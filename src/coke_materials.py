"""Produce Coke LaTeX materials using saved reports from the common evaluation."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
from src.config import PROJECT_ROOT
from src.eda import score_distribution_figure
from src.pca import scree_figure
from src.extension_analysis import COLORS, load_extension_evidence
from src.extension_config import TABLES
from src.latex_export import REPORT_PREAMBLE, latex_table, plt, save_vector, tex_text

REPORT = PROJECT_ROOT / 'reports/coke'
SLIDES = PROJECT_ROOT / 'presentation/coke'
MODELS = {'logistic': 'Logistic', 'svm': 'RBF SVC', 'forest': 'Random forest', 'baseline': 'Majority'}
RULES = {'default': 'Default cut', 'threshold': 'Train-chosen cut', 'balanced': 'Balanced weights',
         'balanced_threshold': 'Balanced + chosen cut'}
RULE_ORDER = ['default', 'threshold', 'balanced', 'balanced_threshold']
FAMILY_ORDER = ['logistic', 'svm', 'forest', 'baseline']
VARIANTS = {'all': 'All 12 attributes', 'no_country': 'Except Country',
            'demographic': 'Demographics only', 'psychological': 'Psychological only',
            'reduced': 'Four selected attributes', 'scaled_no_pca': 'Scaled, no PCA',
            'kaiser': 'Kaiser', 'broken_stick': 'Broken Stick', 'condition_covariance': 'Condition Number'}


def read_table(name):
    return pd.read_csv(TABLES/f'{name}.csv')


def decimal(value):
    return f'{value:.4f}'


def mean_sd(row):
    return f'{row.mean_balanced_accuracy:.4f} ({row.sd_balanced_accuracy:.4f})'


def interval(lower, upper):
    return f'[{lower:.3f}, {upper:.3f}]'


def graphics(e, rates, single, leading):
    """Draw legible vector plots from the saved evidence, one per slide."""
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 13, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.axisbelow': True})

    def axes():
        fig, ax = plt.subplots(figsize=(7.5, 3.35))
        ax.grid(axis='y', color='#e3e7ea')
        return fig, ax

    def save(fig, name):
        save_vector(fig, REPORT/'figures'/f'{name}.pdf')
        shutil.copy2(REPORT/'figures'/f'{name}.pdf', SLIDES/'figures'/f'{name}.pdf')

    fig, ax = axes()
    groups = rates.query('attribute == "Age"').reset_index(drop=True)
    ax.errorbar(groups.index, groups.user_rate, yerr=[groups.user_rate-groups.lower,
                groups.upper-groups.user_rate], color=COLORS['logistic'], fmt='o', capsize=4)
    ax.set_xticks(groups.index, [f'{r.category}\n(n={r.n})' for r in groups.itertuples()])
    ax.set(ylabel='Past-year User proportion', xlabel='Age category', ylim=(-.015, .42))
    save(fig, 'age_rates')

    fig, ax = axes()
    groups = rates.query('attribute == "Country"').sort_values('n', ascending=False).reset_index(drop=True)
    ax.errorbar(groups.user_rate, groups.index, xerr=[groups.user_rate-groups.lower,groups.upper-groups.user_rate],
                color=COLORS['logistic'], fmt='o', capsize=4)
    ax.set_yticks(groups.index, [f'{r.category} ({r.n})' for r in groups.itertuples()])
    ax.invert_yaxis()
    ax.set(xlabel='Past-year User proportion (95% Wilson interval)', xlim=(0, 1))
    save(fig, 'country_rates')

    fig, ax = axes()
    means = e['model_summary'].set_index('model').loc[list(MODELS)]
    ax.errorbar(range(4), means.mean_balanced_accuracy, yerr=means.sd_balanced_accuracy,
                fmt='o', capsize=5, color=COLORS['logistic'])
    ax.axhline(.5, linestyle='--', color='#738393')
    ax.set_xticks(range(4), list(MODELS.values()))
    ax.set(ylabel='Mean outer balanced accuracy', ylim=(.45,.69))
    save(fig, 'models')

    attrs = e['permutation_importance'].query('model == @leading').nlargest(6,'mean_drop').sort_values('mean_drop')
    fig, ax = axes()
    ax.barh(attrs.attribute, attrs.mean_drop, xerr=attrs.fold_sd, color=COLORS[leading], capsize=3)
    ax.axvline(0,color='#738393',linewidth=1)
    ax.set(xlabel='Mean decrease in held-out balanced accuracy')
    save(fig, 'importance')

    for model in list(MODELS)[:3]:
        group=e['learning_curve_summary'].query('model == @model').sort_values('train_fraction')
        fig, ax = axes()
        ax.plot(group.mean_n_train, group.mean_train_balanced_accuracy, 's--', color='#61758a', label='Training')
        ax.plot(group.mean_n_train, group.mean_balanced_accuracy, 'o-', color=COLORS[model], label='Held-out')
        ax.fill_between(group.mean_n_train, group.mean_balanced_accuracy-group.sd_balanced_accuracy,
                        group.mean_balanced_accuracy+group.sd_balanced_accuracy, color=COLORS[model], alpha=.15)
        ax.set(xlabel='Mean training respondents per outer split', ylabel='Balanced accuracy', ylim=(.45,1.02))
        ax.legend(loc='lower center', bbox_to_anchor=(.5,1.01), ncol=2, frameon=False)
        save(fig, f'learning_{model}')

    fig, ax = plt.subplots(figsize=(7.5, 4.1))
    ordered=single.sort_values('mean_balanced_accuracy')
    ax.barh(ordered.attribute, ordered.mean_balanced_accuracy-.5, left=.5,
            xerr=ordered.sd_balanced_accuracy, capsize=2, color=COLORS['logistic'])
    ax.axvline(.5,color='#738393',linestyle='--')
    ax.set(xlabel='Mean outer balanced accuracy (error bars show fold SD)')
    save(fig, 'single_attributes')


def _decision_row(table, model, rule):
    found = table.query('model == @model and rule == @rule')
    if len(found) != 1:
        raise AssertionError(f'Missing decision result for {model} / {rule}')
    return found.iloc[0]


def _covers_zero(row):
    return row.paired_ci_lower <= 0 <= row.paired_ci_upper


def _pair_text(row):
    return f'{row.paired_ba_difference:+.4f} [{row.paired_ci_lower:.4f}, {row.paired_ci_upper:.4f}]'


def _direction(row):
    return f'{row.source} to {row.destination}'


def _unhyphenated_recall(table):
    """Keep the header from breaking as re-call inside a narrow column."""
    return table.replace(r'\textbf{Non-user recall}', r'\textbf{Non-user\newline recall}')


def export_decision_slide_tables(summary, balanced_transfer, cut_transfer):
    """Export readable main-talk and appendix slices of the saved decision tables."""
    def save(name, headers, rows, widths):
        fragment = _unhyphenated_recall(latex_table(headers, rows, widths))
        (SLIDES / 'tables' / f'{name}.tex').write_text(fragment)

    def row(record):
        return [MODELS[record.model], RULES[record.rule], mean_sd(record),
                decimal(record.pooled_user_recall), decimal(record.pooled_nonuser_recall)]

    headers = ['Family', 'Rule', 'Mean BA (SD)', 'User recall', 'Non-user recall']
    widths = [.18, .27, .23, .16, .16]
    majority = _decision_row(summary, 'baseline', 'default')
    svc_default = _decision_row(summary, 'svm', 'default')
    svc_balanced = _decision_row(summary, 'svm', 'balanced')
    logistic_rules = summary.query('model == "logistic" and rule != "default"')
    closest = logistic_rules.loc[(logistic_rules.mean_balanced_accuracy - svc_balanced.mean_balanced_accuracy).abs().idxmin()]
    save('decision_comparison', headers, [row(r) for r in (majority, svc_default, svc_balanced, closest)], widths)
    for model in ('logistic', 'svm', 'forest'):
        records = [majority] if model == 'logistic' else []
        records += [_decision_row(summary, model, rule) for rule in RULE_ORDER]
        save(f'decision_{model}', headers, [row(r) for r in records], widths)

    pooled = ['Pooled survey (nested mean)', decimal(svc_default.mean_balanced_accuracy),
              decimal(svc_balanced.mean_balanced_accuracy)]
    directions = [[_direction(r), decimal(r.baseline_balanced_accuracy), decimal(r.balanced_accuracy)]
                  for r in balanced_transfer.query('model == "svm"').itertuples()]
    save('svc_transfer', ['RBF SVC evaluation', 'Default BA', 'Balanced-weight BA'],
         [pooled, *directions], [.48, .23, .29])
    for name, results, heading in [('balanced_weight_transfer', balanced_transfer, 'Balanced BA'),
                                    ('threshold_transfer', cut_transfer, 'Train-chosen BA')]:
        rows = [[_direction(r), MODELS[r.model], decimal(r.baseline_balanced_accuracy),
                 decimal(r.balanced_accuracy), f'{r.paired_ba_difference:+.4f}']
                for r in results.itertuples()]
        save(name, ['Direction', 'Family', 'Default BA', heading, 'Paired change'], rows,
             [.22, .20, .17, .22, .19])


def build_decision_materials(write_table, prose, section, figure):
    """Add the train-only decision rules without altering baseline table text."""
    summary = read_table('decision_summary')
    paired = read_table('decision_paired')
    contrasts = read_table('decision_rule_contrasts')
    balanced_transfer = read_table('decision_transfer_balanced_summary')
    cut_transfer = read_table('decision_transfer_summary')
    folds = read_table('decision_folds')
    scores = read_table('Coke__logistic__threshold_predictions')
    logistic_folds = folds.query('model == "logistic" and rule == "threshold"')
    if set(logistic_folds.score_kind) != {'predict_proba'} or set(logistic_folds.default_threshold) != {0.5}:
        raise AssertionError('Logistic score figure expects probabilities and a default cut of 0.5')
    svc = _decision_row(summary, 'svm', 'balanced')
    svc_default = _decision_row(summary, 'svm', 'default')
    logistic_cut = _decision_row(summary, 'logistic', 'threshold')
    logistic_balanced = _decision_row(summary, 'logistic', 'balanced')
    matched = paired.query('model == "svm" and rule == "balanced" and reference == "matched_default"').iloc[0]
    versus_cut = contrasts.query(
        'model == "svm" and rule == "balanced" and reference_model == "logistic" and reference_rule == "threshold"'
    ).iloc[0]
    versus_logistic = contrasts.query(
        'model == "svm" and rule == "balanced" and reference_model == "logistic" and reference_rule == "balanced"'
    ).iloc[0]
    below = float((scores.y_score < 0.5).mean())
    below_user = float((scores.loc[scores.y_true == 1, 'y_score'] < 0.5).mean())
    median_user = float(scores.loc[scores.y_true == 1, 'y_score'].median())
    median_nonuser = float(scores.loc[scores.y_true == 0, 'y_score'].median())
    cuts = folds.query('model == "logistic" and rule == "threshold"').threshold
    logistic_alphas = {json.loads(item)['classifier__alpha']
                       for item in read_table('Coke__logistic__all_folds').best_params}
    balanced_svc_folds = read_table('Coke__svm__balanced_folds')
    balanced_c = {json.loads(item)['classifier__C'] for item in balanced_svc_folds.best_params}
    balanced_gamma = {json.loads(item)['classifier__gamma'] for item in balanced_svc_folds.best_params}
    forest_depth = {json.loads(item)['classifier__max_depth'] for item in read_table('Coke__forest__balanced_folds').best_params}
    if logistic_alphas != {0.1} or balanced_c != {0.1}:
        raise AssertionError('Decision prose expected the saved logistic penalty and balanced SVC C')
    gamma_text = ', '.join(str(value) for value in sorted(balanced_gamma, key=str))
    depth_text = ('every balanced-weight forest fold selected maximum depth four'
                  if forest_depth == {4} else 'balanced-weight forest depths were ' + ', '.join(map(str, sorted(forest_depth, key=str))))
    higher_transfer = bool((balanced_transfer.balanced_accuracy > balanced_transfer.baseline_balanced_accuracy).all())
    transfer_exceptions = balanced_transfer.loc[balanced_transfer.apply(_covers_zero, axis=1)]
    if len(transfer_exceptions) == 0:
        exception_sentence = 'Every paired interval for those six transfers excludes zero.'
    else:
        exception_text = ', '.join(
            f'{MODELS[row.model]} trained in {row.source} and tested in {row.destination}'
            for row in transfer_exceptions.itertuples())
        exception_sentence = f'The paired interval includes zero for {exception_text}.'
    top_transfer = balanced_transfer.loc[balanced_transfer.balanced_accuracy.idxmax()]
    uk_transfer = balanced_transfer.query('source == "UK"')
    cut_low = cut_transfer.loc[cut_transfer.paired_ba_difference.idxmin()]
    cut_high = cut_transfer.loc[cut_transfer.paired_ba_difference.idxmax()]
    default_gap = svc_default.mean_train_balanced_accuracy - svc_default.mean_balanced_accuracy
    balanced_gap = svc.mean_train_balanced_accuracy - svc.mean_balanced_accuracy

    def comparison_rows():
        rows = []
        for model in FAMILY_ORDER:
            rules = ['default'] if model == 'baseline' else RULE_ORDER
            for rule in rules:
                row = _decision_row(summary, model, rule)
                rows.append([MODELS[model], RULES[rule], mean_sd(row), decimal(row.pooled_user_recall),
                             decimal(row.pooled_nonuser_recall)])
        return rows

    headers = ['Family', 'Rule', 'Mean BA (SD)', 'User recall', 'Non-user recall']
    widths = [.18, .27, .23, .16, .16]
    comparison = write_table('decision_comparison', headers, comparison_rows(), widths)
    comparison_path = REPORT / 'tables' / 'decision_comparison.tex'
    comparison_path.write_text(_unhyphenated_recall(comparison_path.read_text()))
    export_decision_slide_tables(summary, balanced_transfer, cut_transfer)
    transfer_table = write_table(
        'balanced_weight_transfer',
        ['Direction', 'Family', 'Default BA', 'Balanced BA', 'Paired change', '95% interval'],
        [[_direction(row), MODELS[row.model], decimal(row.baseline_balanced_accuracy), decimal(row.balanced_accuracy),
          f'{row.paired_ba_difference:+.4f}', interval(row.paired_ci_lower, row.paired_ci_upper)]
         for row in balanced_transfer.itertuples()],
        [.18, .16, .15, .16, .16, .19])
    cut_table = write_table(
        'threshold_transfer',
        ['Direction', 'Family', 'Default BA', 'Train-chosen BA', 'Paired change', '95% interval'],
        [[_direction(row), MODELS[row.model], decimal(row.baseline_balanced_accuracy), decimal(row.balanced_accuracy),
          f'{row.paired_ba_difference:+.4f}', interval(row.paired_ci_lower, row.paired_ci_upper)]
         for row in cut_transfer.itertuples()],
        [.18, .16, .15, .17, .16, .18])
    paired_rows = []
    for row in paired.itertuples():
        if row.model == 'svm' and row.reference == 'svc_default':
            continue
        reference = 'Same family, default cut' if row.reference == 'matched_default' else 'RBF SVC, default cut'
        paired_rows.append([MODELS[row.model], RULES[row.rule], reference, f'{row.paired_ba_difference:+.4f}',
                            f'[{row.paired_ci_lower:.4f}, {row.paired_ci_upper:.4f}]'])
    paired_table = write_table(
        'decision_paired_intervals',
        ['Family', 'Rule', 'Reference', 'Paired BA change', '95% interval'],
        paired_rows, [.16, .24, .28, .16, .16])
    contrast_table = write_table(
        'decision_rule_contrasts',
        ['First rule', 'Second rule', 'Paired BA change', '95% interval'],
        [[f'{MODELS[row.model]}, {RULES[row.rule]}', f'{MODELS[row.reference_model]}, {RULES[row.reference_rule]}',
          f'{row.paired_ba_difference:+.4f}', f'[{row.paired_ci_lower:.4f}, {row.paired_ci_upper:.4f}]']
         for row in contrasts.itertuples()],
        [.32, .32, .18, .18])
    cut_folds = folds.query('rule in ["threshold", "balanced_threshold"]').sort_values(['model', 'rule', 'fold'])
    fold_table = write_table(
        'decision_fold_cuts',
        ['Family', 'Rule', 'Fold', 'Cut', 'Outer BA', 'OOF selection BA'],
        [[MODELS[row.model], RULES[row.rule], int(row.fold), f'{row.threshold:.4f}',
          decimal(row.balanced_accuracy), decimal(row.oof_balanced_accuracy)] for row in cut_folds.itertuples()],
        [.16, .24, .10, .16, .17, .17])
    _draw_decision_figures(summary, scores, cuts)
    lead = (
        f'Balanced-weight RBF SVC, retuned on the same grid, has the highest observed added mean '
        f'({decimal(svc.mean_balanced_accuracy)}) and detects {svc.pooled_user_recall:.1%} of Users. '
        f'The paired interval does not separate it from the logistic train-chosen cut at {decimal(logistic_cut.mean_balanced_accuracy)}. '
        f'User precision for the balanced-weight SVC is {svc.pooled_user_precision:.1%}.'
    )
    protocol = (
        'The predeclared families label a respondent as a User only at the estimator default. '
        'For logistic regression and the forest that cut is probability 0.5. For the RBF SVC it is a decision score of at least zero. '
        f'Held-out probabilities from the saved logistic fits are below 0.5 for {below:.1%} of respondents and for {below_user:.1%} of Users. '
        f'The median held-out probability is {median_user:.3f} for Users and {median_nonuser:.3f} for Non-users, so the default cut sits above both medians. '
        'The train-chosen cut keeps those saved hyperparameters and moves the cut to maximise the mean inner-fold balanced accuracy on out-of-fold scores in the outer training fold. '
        'Ties use the cut closest to the default, then the higher cut. Balanced weights refit the same grids with class weights inversely proportional to the training-fold class counts and keep the default cut. '
        'A third rule does both. Outer-test labels are not used. The majority baseline and the saved default-cut predictions stay in the comparison.'
    )
    results = (
        f'Balanced-weight RBF SVC reaches {mean_sd(svc)}. Its paired difference versus the default-cut SVC is {_pair_text(matched)}. '
        f'The logistic train-chosen cut reaches {mean_sd(logistic_cut)} and balanced-weight logistic reaches {mean_sd(logistic_balanced)}. '
        f'Paired differences for balanced-weight SVC minus those logistic rules are {_pair_text(versus_cut)} and {_pair_text(versus_logistic)}. '
        'Both intervals include zero, so the highest observed mean is not a separated winner. '
        f'Every saved logistic fold had kept alpha 0.1, and the five train-chosen probability cuts run from {cuts.min():.3f} to {cuts.max():.3f}. '
        f'Their mean out-of-fold selection score is {logistic_cut.mean_oof_balanced_accuracy:.4f}. '
        f'Moving only the SVC cut reaches {decimal(_decision_row(summary, "svm", "threshold").mean_balanced_accuracy)}; '
        f'the paired gap from that rule to balanced-weight SVC excludes zero. '
        f'Applying both changes does not raise the means further '
        f'(SVC {decimal(_decision_row(summary, "svm", "balanced_threshold").mean_balanced_accuracy)}, '
        f'logistic {decimal(_decision_row(summary, "logistic", "balanced_threshold").mean_balanced_accuracy)}, '
        f'forest {decimal(_decision_row(summary, "forest", "balanced_threshold").mean_balanced_accuracy)}).'
    )
    error_counts = (
        f'The default-cut SVC missed {int(svc_default.pooled_fn)} Users and flagged {int(svc_default.pooled_fp)} Non-users. '
        f'Balanced-weight SVC misses {int(svc.pooled_fn)} Users and flags {int(svc.pooled_fp)} Non-users. '
        f'User recall moves from {svc_default.pooled_user_recall:.1%} to {svc.pooled_user_recall:.1%}, and Non-user recall from '
        f'{svc_default.pooled_nonuser_recall:.1%} to {svc.pooled_nonuser_recall:.1%}. '
        f'User precision is {svc.pooled_user_precision:.1%}, above the 22.12% sample share but still a minority of the flagged respondents. '
        f'Every balanced-weight SVC fold selected C=0.1 (gamma {gamma_text}), whereas the default-cut folds had selected C=10.'
    )
    error_fit = (
        f'{depth_text[0].upper() + depth_text[1:]}. '
        f'The balanced-weight SVC training-minus-held-out gap is {balanced_gap:.4f}, compared with {default_gap:.4f} for the default-cut SVC. '
        'These are associations with reported past-year use. They do not assign a diagnosis or a cause.'
    )
    if higher_transfer:
        transfer_claim = 'Retuning in the source country with balanced weights, and still dropping Country, gives a higher destination point estimate in every stored direction.'
    else:
        transfer_claim = 'Retuning in the source country with balanced weights, and still dropping Country, does not raise every destination point estimate.'
    geography = (
        f'{transfer_claim} {exception_sentence} '
        f'UK-trained balanced-weight models have Non-user recall from {uk_transfer.nonuser_recall.min():.3f} to {uk_transfer.nonuser_recall.max():.3f} on the USA sample, so the gain is not a cautious screen. '
        f'The highest destination BA is {decimal(top_transfer.balanced_accuracy)} for {MODELS[top_transfer.model]} trained in {top_transfer.source} and tested in {top_transfer.destination}, '
        f'below the pooled balanced-weight SVC mean of {decimal(svc.mean_balanced_accuracy)}. '
        f'A train-chosen cut on the original unweighted transfer fits moves {MODELS[cut_low.model]} from {cut_low.source} to {cut_low.destination} by {cut_low.paired_ba_difference:+.4f} '
        f'and {MODELS[cut_high.model]} from {cut_high.source} to {cut_high.destination} by {cut_high.paired_ba_difference:+.4f}. '
        'The appendix table shows the other directions. Destination labels were not used to place either rule.'
    )
    chunks = [
        section('Decision cut and class weights'),
        prose(protocol), comparison, prose(results),
        figure('confusion_operating_point',
               'Held-out predictions for the predeclared RBF SVC and for the same grid refit with balanced class weights. Counts are respondents. Row shares are class-wise recalls.'),
        figure('logistic_scores',
               'Held-out probabilities from the saved default-cut logistic fits. Each class is drawn as a density. The dashed line is probability 0.5. The teal lines are the five train-chosen cuts.'),
        prose(error_counts), r'\Needspace{6\baselineskip}' + prose(error_fit),
        transfer_table, prose(geography),
    ]
    appendix = [
        r'\Needspace{8\baselineskip}\subsection{Decision rules}',
        fold_table, paired_table, contrast_table, cut_table,
        prose('Paired intervals resample respondents within class conditional on the fixed predictions. They do not include refitting or a new survey. '
              'OOF selection BA is the mean inner-fold score of the chosen cut. Outer BA is the held-out fold score.'),
    ]
    recommendation = (
        f'Balanced class weights raise this family from {decimal(svc_default.mean_balanced_accuracy)} to {decimal(svc.mean_balanced_accuracy)}, '
        f'with pooled User recall {svc.pooled_user_recall:.1%} and User precision {svc.pooled_user_precision:.1%}. '
        f'The paired interval versus the default-cut SVC is [{matched.paired_ci_lower:.4f}, {matched.paired_ci_upper:.4f}]. '
        f'Intervals versus balanced-weight logistic and the logistic train-chosen cut include zero. '
        'Source-only balanced-weight transfer remains below the pooled mean. '
    )
    return dict(chunks=chunks, appendix=appendix, lead=lead, recommendation=recommendation,
                geography=' Balanced-weight geographic retuning is reported with the decision rules and does not replace the default-cut transfer table.')


def _draw_decision_figures(summary, scores, cuts):
    """Draw the held-out confusion counts and the logistic score separation."""
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.axisbelow': True})

    def panel(ax, path, title):
        predictions = pd.read_csv(TABLES / path)
        y = predictions.y_true.to_numpy()
        pred = predictions.y_pred.to_numpy()
        matrix = np.zeros((2, 2), dtype=int)
        for i in (0, 1):
            for j in (0, 1):
                matrix[i, j] = int(np.sum((y == i) & (pred == j)))
        names = (('Correct Non-user', 'False User'), ('Missed User', 'Correct User'))
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(1.55, -0.55)
        ax.set_aspect('equal')
        for i in range(2):
            for j in range(2):
                color = '#d7f0ec' if i == j else '#f8e6dc'
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor='white', lw=3))
                share = matrix[i, j] / matrix[i].sum()
                ax.text(j, i - 0.12, f'{matrix[i, j]}', ha='center', va='center', fontsize=14, color='#1f2933')
                ax.text(j, i + 0.22, f'{names[i][j]}\n{share:.1%} of class', ha='center', va='center', fontsize=8, color='#1f2933')
        ax.set_xticks([0, 1], ['Predicted Non-user', 'Predicted User'])
        ax.set_yticks([0, 1], ['Non-user', 'User'])
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)

    default_ba = summary.query('model == "svm" and rule == "default"').iloc[0].mean_balanced_accuracy
    balanced_ba = summary.query('model == "svm" and rule == "balanced"').iloc[0].mean_balanced_accuracy
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.7))
    panel(axes[0], 'Coke__svm__all_predictions.csv', f'RBF SVC, default cut\nmean BA {default_ba:.4f}')
    panel(axes[1], 'Coke__svm__balanced_predictions.csv', f'RBF SVC, balanced weights\nmean BA {balanced_ba:.4f}')
    fig.tight_layout()
    save_vector(fig, REPORT / 'figures' / 'confusion_operating_point.pdf')
    shutil.copy2(REPORT / 'figures' / 'confusion_operating_point.pdf', SLIDES / 'figures' / 'confusion_operating_point.pdf')

    fig, ax = plt.subplots(figsize=(7.5, 3.45))
    bins = np.linspace(0, 1, 21)
    ax.hist(scores.loc[scores.y_true == 0, 'y_score'], bins=bins, density=True, color='#486581', alpha=.45, label='Non-users')
    ax.hist(scores.loc[scores.y_true == 1, 'y_score'], bins=bins, density=True, color='#a55b35', alpha=.45, label='Users')
    ax.axvline(0.5, color='#1f2933', linestyle='--', linewidth=1.2, label='Default cut 0.5')
    for index, threshold in enumerate(cuts):
        ax.axvline(threshold, color='#087f75', linewidth=1.1, alpha=.85, label='Train-chosen cuts' if index == 0 else None)
    ax.set(xlabel='Held-out predicted probability of User', ylabel='Density within class', xlim=(0, 1))
    ax.legend(frameon=False, loc='upper right')
    ax.grid(axis='y', color='#e3e7ea')
    save_vector(fig, REPORT / 'figures' / 'logistic_scores.pdf')
    shutil.copy2(REPORT / 'figures' / 'logistic_scores.pdf', SLIDES / 'figures' / 'logistic_scores.pdf')


def export_materials():
    """Export verified data assets and report text. The main slide narrative is authored in Beamer."""
    e=load_extension_evidence()
    for folder in (REPORT, SLIDES):
        (folder/'figures').mkdir(parents=True, exist_ok=True)
        (folder/'tables').mkdir(exist_ok=True)
    rates=read_table('eda_category_rates')
    single=read_table('single_attribute_summary')
    recommendation=json.loads((TABLES/'recommendations.json').read_text())[0]
    leading=recommendation['model']
    graphics(e, rates, single, leading)
    maps = json.loads((TABLES/'documented_score_maps.json').read_text())
    score_values = pd.DataFrame({attribute: np.repeat([row['quantified'] for row in values.values()],
                                                     [row['count'] for row in values.values()])
                                 for attribute, values in maps.items()})
    save_vector(score_distribution_figure(score_values), REPORT/'figures/eda_score_distributions.pdf')

    def write_table(name, headers, rows, widths, *, slide=False):
        (REPORT/'tables'/f'{name}.tex').write_text(latex_table(headers,rows,widths,long=True,
                                                               caption=name.replace('_',' ').capitalize()))
        if slide:
            (SLIDES/'tables'/f'{name}.tex').write_text(latex_table(headers,rows,widths))
        return r'\input{tables/'+name+'}'

    primary=e['model_summary']
    models=write_table('model_comparison',['Family','Mean BA (SD)','User recall','Non-user recall'],
        [[MODELS[r.model],mean_sd(r),decimal(r.pooled_user_recall),decimal(r.pooled_nonuser_recall)]
         for r in primary.itertuples()],[.26,.26,.23,.25],slide=True)
    ablation=e['ablation_summary']
    ablate=write_table('feature_groups',['Logistic inputs','Mean BA (SD)','User recall'],
        [[VARIANTS[r.variant],mean_sd(r),decimal(r.pooled_user_recall)] for r in ablation.itertuples()],
        [.44,.3,.26],slide=True)
    pca=e['pca_classification_summary']
    dims=read_table('pca_fold_dimensions').groupby('variant').retained.agg(['min','max'])
    pca_table=write_table('pca_comparison',['Logistic representation','Mean BA (SD)','Outer dimensions'],
        [[VARIANTS[r.variant],mean_sd(r),str(dims.loc[r.variant,'min']) if dims.loc[r.variant,'min']==dims.loc[r.variant,'max']
          else f"{dims.loc[r.variant,'min']}--{dims.loc[r.variant,'max']}"] for r in pca.itertuples()], [.41,.32,.27],slide=True)
    transfer=e['transfer_summary']
    write_table('logistic_transfer',['Direction','Test BA','User recall','95% interval'],
        [[f'{r.source} to {r.destination}',decimal(r.balanced_accuracy),decimal(r.user_recall),
          interval(r.conditional_ci_lower,r.conditional_ci_upper)] for r in transfer.query('model == "logistic"').itertuples()],
        [.27,.19,.24,.3],slide=True)
    transfers=write_table('all_transfer_tests',['Direction','Family','BA','User recall','Non-user recall','95% interval'],
        [[f'{r.source} to {r.destination}',MODELS[r.model],decimal(r.balanced_accuracy),decimal(r.user_recall),
          decimal(r.nonuser_recall),interval(r.conditional_ci_lower,r.conditional_ci_upper)] for r in transfer.itertuples()],
        [.19,.19,.12,.15,.15,.20])
    within=e['within_country_summary']
    within_table=write_table('within_country',['Country','Family','Mean BA (SD)','User recall'],
        [[r.country,MODELS[r.model],mean_sd(r),decimal(r.pooled_user_recall)] for r in within.itertuples()],
        [.23,.25,.27,.25],slide=True)
    raw=write_table('raw_score_transfer',['Direction','BA','User recall','Non-user recall'],
        [[f'{r.source} to {r.destination}',decimal(r.balanced_accuracy),decimal(r.user_recall),decimal(r.nonuser_recall)]
         for r in e['raw_score_transfer_summary'].itertuples()],[.28,.19,.25,.28],slide=True)
    retention=e['sensitivity_summary'].merge(primary,on='model',suffixes=('_exclude','_retain'))
    semeron=write_table('semeron_sensitivity',['Family','Retained BA','Excluded BA','Change'],
        [[MODELS[r.model],decimal(r.mean_balanced_accuracy_retain),decimal(r.mean_balanced_accuracy_exclude),
          f'{r.mean_balanced_accuracy_exclude-r.mean_balanced_accuracy_retain:+.4f}'] for r in retention.itertuples()],
        [.29,.24,.24,.23],slide=True)
    tests=e['attribute_inference']
    univ=tests.query('analysis == "univariate"').set_index('attribute')
    adjusted=tests.query('analysis == "multivariable"').set_index('attribute')
    inference=write_table('attribute_tests',['Attribute','Effect type','Estimate','95% interval','Raw p','Univariate Holm p','Adjusted Holm p'],
        [[a,'V' if r.effect_name=='Cramers_V' else 'Rank-biserial',f'{r.effect:.3f}',interval(r.ci_lower,r.ci_upper),
          f'{r.p_value:.2g}',f'{r.p_holm_24:.2g}',f'{adjusted.loc[a,"p_holm_24"]:.2g}'] for a,r in univ.iterrows()],
        [.15,.13,.11,.18,.13,.15,.15])
    coef=e['logistic_inference_coefficients']
    odds=write_table('adjusted_odds_ratios',['Term','OR','95% HC0 interval','Raw p','Coefficient Holm p'],
        [[r.term,f'{r.odds_ratio:.3f}',interval(r.or_ci_lower,r.or_ci_upper),f'{r.p_value:.2g}',
          f'{r.p_holm_coefficients:.2g}' if pd.notna(r.p_holm_coefficients) else 'Excluded'] for r in coef.itertuples()],
        [.35,.10,.22,.15,.18])
    significant=adjusted.index[adjusted.reject_holm_24].tolist()
    univ_significant=univ.index[univ.reject_holm_24].tolist()
    selected=e['permutation_importance'].query('model == @leading').nlargest(3,'mean_drop').attribute.tolist()
    interpretation=write_table('association_and_prediction',['Analysis','Attributes'],
        [['Adjusted tests, Holm p < 0.05',', '.join(significant) or 'None'],
         [f'Top three permutation drops, {MODELS[leading]}',', '.join(selected)]],[.5,.5],slide=True)
    support=write_table('country_class_support',['Country','Users','Non-users','Eligible for CV'],
        [[r.country,r.n_user,r.n_nonuser,'Yes' if r.eligible else 'No'] for r in e['country_support'].itertuples()],
        [.36,.18,.20,.26])
    learning=write_table('learning_curve_points',['Family','Mean training n','Training BA','Held-out BA (SD)'],
        [[MODELS[r.model],f'{r.mean_n_train:.1f}',decimal(r.mean_train_balanced_accuracy),mean_sd(r)]
         for r in e['learning_curve_summary'].itertuples()],[.27,.23,.22,.28])
    importance=write_table('all_permutation_importance',['Family','Attribute','Mean BA decrease','Fold SD'],
        [[MODELS[r.model],r.attribute,decimal(r.mean_drop),decimal(r.fold_sd)]
         for r in e['permutation_importance'].itertuples()],[.25,.25,.28,.22])
    one=write_table('one_attribute_models',['Attribute','Mean BA (SD)','User recall'],
        [[r.attribute,mean_sd(r),decimal(r.pooled_user_recall)] for r in single.itertuples()],[.38,.33,.29])
    pairs=write_table('paired_comparisons',['Variant','Reference','Fold mean change','Pooled change','95% interval'],
        [[VARIANTS[r.variant],VARIANTS[r.reference],f'{r.mean_fold_delta:+.4f}',f'{r.pooled_delta:+.4f}',
          interval(r.conditional_ci_lower,r.conditional_ci_upper)] for r in read_table('paired_feature_comparisons').itertuples()
         if r.variant!=r.reference],[.22,.19,.19,.17,.23])
    tuning=[]
    for model in list(MODELS)[:3]:
        for r in read_table(f'Coke__{model}__all_folds').itertuples():
            settings=', '.join(f'{k.removeprefix("classifier__")}={v}' for k,v in json.loads(r.best_params).items())
            tuning.append([MODELS[model],r.fold,settings,decimal(r.balanced_accuracy)])
    tuned=write_table('outer_fold_settings',['Family','Fold','Chosen settings','Outer BA'],tuning,[.24,.11,.48,.17])
    all_rates=write_table('demographic_rates',['Attribute','Category','n','Users','Rate','95% Wilson interval'],
        [[r.attribute,r.category,r.n,r.n_user,f'{r.user_rate:.3f}',interval(r.lower,r.upper)] for r in rates.itertuples()],
        [.16,.30,.10,.11,.12,.21])
    reduction=read_table('reduced_selection_frequency')
    reduction=reduction.query('folds_selected > 0').sort_values('folds_selected',ascending=False)
    chosen=write_table('reduced_feature_frequency',['Original attribute','Outer fits selected (out of five)'],
        [[r.attribute,r.folds_selected] for r in reduction.itertuples()],[.5,.5])
    eigen = read_table('pca_eigenvalues')
    save_vector(scree_figure(eigen), REPORT/'figures/pca_scree.pdf')
    eigens=write_table('descriptive_pca_eigenvalues',['Component','Eigenvalue','Variance fraction','Broken Stick'],
        [[r.component,f'{r.eigenvalue:.6f}',f'{r.explained_fraction:.4f}',f'{r.broken_stick_fraction:.4f}']
         for r in eigen.itertuples()],[.23,.25,.27,.25])
    best=primary.query('model == @leading').iloc[0]
    logistic=primary.query('model == "logistic"').iloc[0]
    cohort=e['yearly_user_counts'].iloc[0]
    diag=e['inference_diagnostics'][0]['full_original_design_diagnostic']
    diagnostics=', '.join(f"{v['attribute']} {v['category']} ({v['n_user']} Users, {v['n_nonuser']} Non-users)"
                          for v in diag['pure_outcome_categories'])
    params=', '.join(f'{key.removeprefix("classifier__")}={value}' for key,value in recommendation['best_params'].items())
    highest_group=max(ablation.itertuples(),key=lambda r:r.mean_balanced_accuracy)
    no_country=ablation.query('variant == "no_country"').iloc[0].mean_balanced_accuracy
    psych=ablation.query('variant == "psychological"').iloc[0].mean_balanced_accuracy
    demo=ablation.query('variant == "demographic"').iloc[0].mean_balanced_accuracy
    full_size=e['learning_curve_summary'].query('model == @leading').sort_values('train_fraction')
    start,end=full_size.iloc[0],full_size.iloc[-1]
    forest_full=e['learning_curve_summary'].query('model == "forest" and train_fraction == 1').iloc[0]
    pca_control=pca.query('variant == "scaled_no_pca"').iloc[0].mean_balanced_accuracy
    pca_changes=', '.join(f'{VARIANTS[r.variant]} {r.mean_balanced_accuracy-pca_control:+.4f}'
                          for r in pca.itertuples() if r.variant!='scaled_no_pca')
    transfer_lr=transfer.query('model == "logistic"').set_index('source')
    within_lr=within.query('model == "logistic"').set_index('country')
    slide_eda=next(r for r in rates.itertuples() if r.attribute=='Age' and r.category=='18-24')
    bounds=max(abs(retention.mean_balanced_accuracy_exclude-retention.mean_balanced_accuracy_retain))

    def figure(name, caption, extension='pdf'):
        return (r'\begin{figure}[H]\centering'+'\n'+
                r'\includegraphics[width=.94\linewidth,height=.58\textheight,keepaspectratio]{'+name+'.'+extension+'}\n'+
                r'\caption{'+tex_text(caption)+'}\n'+r'\end{figure}')

    def prose(value):
        return tex_text(value)+r'\par'

    def section(title):
        return r'\Needspace{8\baselineskip}\section{'+tex_text(title)+'}'

    leading_gap=end.mean_train_balanced_accuracy-end.mean_balanced_accuracy
    forest_gap=forest_full.mean_train_balanced_accuracy-forest_full.mean_balanced_accuracy
    age_rate=f'{slide_eda.user_rate:.1%}'
    coke_mean=decimal(best.mean_balanced_accuracy)
    coke_recall=f'{best.pooled_user_recall:.1%}'
    reference=f'{MODELS[leading]} had the highest observed mean balanced accuracy ({coke_mean}) and detected {coke_recall} of Users in pooled held-out predictions.'
    decision=build_decision_materials(write_table, prose, section, figure)
    report=[REPORT_PREAMBLE, section('Question and findings'), prose(
        'Can the 12 demographic and psychological inputs distinguish respondents who report cocaine use in the last year? '
        'Coke is the source column for cocaine. Users report CL3–CL6 and Non-users report CL0–CL2. The outcome is a self-reported survey association. '
        +reference+' '+decision['lead']+' These results support exploratory work on survey measurement and show substantial errors in identifying Users.'),
        section('Data audit and preparation'), prose(
        f'The 2011–2012 online survey has {int(cohort.n_user):,} Users and {int(cohort.n_nonuser):,} Non-users '
        f'({cohort.user_fraction:.2%} Users). '
        'The audit verified published MD5 checksums, source category and score mappings, and agreement of all response labels between Original.csv and Quantified.csv. '
        'There are no missing values, duplicate IDs or duplicate input profiles. ID gaps and the documented education narrative discrepancy required no edits. '
        'The survey includes eight remaining endorsements of fictitious Semeron. Primary estimates retain these rows because endorsement alone does not establish which responses are invalid. '
        'The separate exclusion analysis checks sensitivity. A recency category per substance gives no dates or amounts for further deterministic consistency rules.'), prose(
        'Age and Education use cumulative thresholds to preserve rank without treating the source codes as distances. Gender, Country and Ethnicity use one-hot indicators because their categories are nominal. '
        'Nscore, Escore, Oscore, Ascore, Cscore, Impulsivity and SS use training-fold scaling because their numerical scales affect penalties and distances. '
        'The model uses 36 encoded columns. ID and other substance responses are excluded to match the questionnaire prediction task. No imputation or engineered attributes are needed. '
        'The released psychological quantification used full-survey margins. A raw-score geographic control examines that measurement choice.'),
        section('Exploratory analysis'), prose(
        f'The 18–24 group has {age_rate} Users. Age and Country plots display raw sample proportions and Wilson intervals so small groups remain visible. '
        'The online snowball sample and differences in group support limit population interpretation. Complete categorical rates and psychological distributions are in the appendix.'),
        figure('age_rates','Past-year Coke use by Age. Error bars show descriptive 95% Wilson intervals.'),
        figure('country_rates','Past-year Coke use by Country. Parentheses give group sizes.'),
        section('Descriptive dimensionality'), prose(
        'Descriptive PCA uses the 12 predictors for the full Coke cohort without using outcome labels. '
        'Centering and sample-SD scaling give unit marginal variance across all 36 encoded columns. This makes the criterion independent of the original units. '
        'Full one-hot groups induce three redundant directions. The first two components explain 22.32% of encoded variance.'),
        r'''\[
        r_j=\frac{\lambda_j}{\sum_{i=1}^{m}\lambda_i},\qquad b_j=\frac{1}{m}\sum_{i=j}^{m}\frac{1}{i}.
        \]
        Here $\lambda_j$ is covariance eigenvalue $j$ in descending order, $m$ is the number of active columns,
        $r_j$ is its variance fraction and $b_j$ is the Broken Stick expectation.''', prose(
        'Kaiser retains fractions strictly above the mean 1/m (15 components). Broken Stick retains the leading consecutive fractions at least as large as their expectations (2). '
        'Condition Number retains eigenvalues at least one tenth of the largest eigenvalue (25), using the inclusive definition on Lecture 4–3 slide 36. '
        'The PS05 strict boundary yields the same count here. Classifier PCA estimates new scales, axes and component counts from training data.'),
        section('Fixed evaluation and tuning'), r'''\[
        \mathrm{BA}=\tfrac12\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
        \]
        $TP$ and $TN$ count correctly classified Users and Non-users, $FN$ counts missed Users, and $FP$ counts false User predictions.''', prose(
        'Balanced accuracy weights both classes equally. Ordinary accuracy would reward the majority label for 77.88% of this sample even with zero User recall. '
        'Five shuffled stratified outer folds (seed 42) use 1,508 training and 377 held-out observations each. Three shuffled inner folds (seed 43) select by balanced accuracy. '
        'Competing variants share outer tests. Encoding, scaling, mutual information selection and PCA are fit inside the training pipeline. The default thresholds and original class weights are fixed. '
        'The decision-rule section varies the cut and the class weights on these same outer folds and does not replace the saved fits. '
        'L2 logistic shrinkage helps stabilise rare indicators and correlated measurements (inverse penalty alpha 100, 10, 1 or 0.1). RBF SVC tests local nonlinear patterns '
        '(C of 0.1, 1 or 10 and gamma of scale, 0.03 or 0.1). A 200-tree forest tests interactions with depth 4 or unrestricted, leaf sizes 2 or 10, and feature fractions 0.5 or 1.0. '
        'Depth and leaf size constrain variance. A majority classifier anchors the comparison. The appendix records settings and outer scores.'),
        section('Single attributes and full classifiers'), prose(
        f'Each original attribute enters a separate tuned logistic model with its entire encoded block. {single.iloc[0].attribute} leads these standalone estimates at '
        f'{single.iloc[0].mean_balanced_accuracy:.4f}. Holding the protocol fixed permits comparison across attributes and models. '+reference), models,
        prose(f'The leading family produced {int(best.pooled_fn)} false Non-users and {int(best.pooled_fp)} false Users out of {int(best.n_rows):,} held-out predictions. '
              f'Non-user recall was {best.pooled_nonuser_recall:.1%}. Recall pools predictions while BA averages fold scores. '
              'Fold SD summarises variability across the five splits. Selecting a family from these scores is exploratory.'),
        figure('models','Predeclared families at the default cut. Error bars show the SD of five outer fold scores.'),
        *decision['chunks'],
        section('Feature groups and predictive importance'), ablate, prose(
        f'{VARIANTS[highest_group.variant]} has the highest observed logistic ablation mean ({highest_group.mean_balanced_accuracy:.4f}). '
        f'Demographic-only BA is {demo:.4f} and psychological-only BA is {psych:.4f}. Dropping Country changes the mean by {no_country-logistic.mean_balanced_accuracy:+.4f}. '
        'The reduced model selects four attributes by mutual information inside each fit, using discrete demographic levels and continuous psychological scores. '
        'Refitted ablations measure substitution by remaining inputs. Fixed-model held-out permutation jointly shuffles each original attribute and its encoded columns. '
        f'The default-cut {MODELS[leading]} has its largest drops for {", ".join(selected)}. Correlated inputs and unrealistic combinations can affect permutation rankings.'),
        figure('importance',f'{MODELS[leading]} original-attribute permutation importance. Error bars show fold SD.'),
        section('Training sample size'), prose(
        f'{MODELS[leading]} changes from {start.mean_balanced_accuracy:.4f} at about {start.mean_n_train:.0f} training respondents to '
        f'{end.mean_balanced_accuracy:.4f} at {end.mean_n_train:.0f}. Its full-size training minus held-out BA gap is {leading_gap:.4f}, compared with {forest_gap:.4f} for the forest. '
        'Every curve retunes at each size using nested class-stratified prefixes of the same training sets. Training BA scores fitted rows. Shading describes held-out fold SD. '
        'The large SVC and forest gaps suggest overfitting. A small gap with modest accuracy, as in logistic, is compatible with underfitting, limited representation or survey noise. '
        'The late SVC gain leaves room for more data. The measured sizes cannot establish a sufficient sample size or quantify gains beyond the observed range.'),
        figure(f'learning_{leading}',f'{MODELS[leading]} learning curve. All five training sizes are retuned.'),
        section('Classification with fold-fitted PCA'), pca_table, prose(
        f'Changes from the matched scaled control are {pca_changes}. The all-attribute original logistic mean is {logistic.mean_balanced_accuracy:.4f}. '
        'The scaled control isolates PCA from the change to sample-SD scaling for all active columns. Constant columns, scaling and eigenvalue criteria are handled inside training. '
        'Only the Condition Number reduction meets the descriptive 0.01 BA tolerance. The conditional paired intervals in the appendix do not establish non-inferiority.'),
        section('Geographic generalization'), support, within_table, transfers, raw, prose(
        'Within-country models drop the constant Country input and require at least 50 respondents and 15 of each class. Transfer fits and tunes exclusively in the source country and scores the whole destination. '
        f'UK-to-USA logistic BA is {transfer_lr.loc["UK","balanced_accuracy"]:.4f} against {within_lr.loc["USA","mean_balanced_accuracy"]:.4f} within USA. '
        f'USA-to-UK logistic BA is {transfer_lr.loc["USA","balanced_accuracy"]:.4f} against {within_lr.loc["UK","mean_balanced_accuracy"]:.4f} within UK. '
        'Both directions score below pooled logistic BA. The destination intervals condition on fixed predictions. Recruitment, source size and class support differ, so the comparisons combine model and sample effects. '
        'The raw questionnaire score control excludes full-survey quantification from the psychological predictors. UK and USA are same-survey geographic holdouts.'
        +decision['geography']),
        section('Statistical associations'), prose(
        'The two-sided tie-corrected Mann–Whitney test compares ranks for ordered attributes and scores. The rank-biserial effect is positive when Users rank higher. '
        'Nominal tests use 19,999 fixed-margin Monte Carlo draws and plus-one p-values to handle sparse cells, with Cramer’s V as an unsigned effect. '
        'Univariate intervals use 1,999 stratified participant bootstrap draws. The joint Holm family covers 12 univariate and 12 adjusted attribute tests. '
        f'Univariate tests passing the correction: {", ".join(univ_significant) or "none"}.'), inference, prose(
        'Separate unpenalised binomial logistic inference uses 18 columns with outcome-independent grouping and HC0 covariance. Age groups are 18–24, 25–34, 35–44 and 45+. '
        'Education groups are school, some college, certificate and degree+. Country is UK, USA or other. Ethnicity is White or other recorded. '
        'Gender and the seven scores are retained. The grouped block Wald tests use the joint 24-test Holm family. The 17 non-intercept coefficient tests use their own Holm correction. '
        'Psychological odds ratios are per SD. The full 34-column design is diagnostic only. Pure outcome categories: '+(diagnostics or 'none found by the category check')+'. '
        'Pointwise HC0 intervals omit recruitment clustering. Covariate adjustment does not establish causality.'), odds, interpretation, prose(
        'The adjusted and univariate tests target associations in the survey. Permutation measures contribution to a fitted predictive model given the other attributes. '
        'Differences between their rankings can arise from dependence among attributes, grouping, thresholds and model form.'),
        section('Semeron sensitivity'), semeron, prose(
        f'Exclusion leaves 1,877 respondents. Across the three families the largest absolute BA change is {bounds:.4f}. '
        'The cohort and stratified folds change together. This sensitivity describes aggregate robustness and does not validate the questionnaire responses.'),
        section('Recommendation and scope'), prose(
        f'{MODELS[leading]} is the reference among the predeclared default-cut families. Full-cohort refit settings are {params}. Its earlier outer mean BA is {coke_mean} '
        f'and its pooled User recall is {coke_recall}. Both error rates and the geographic holdouts constrain potential use. '
        +decision['recommendation']+
        'Use this evidence to guide questionnaire research and future sampling. Independent recruitment would be needed to confirm predictive performance after the exploratory model choice. '
        'The data estimate reported past-year use and provide no clinical diagnosis or causal effect.'),
        section('Sources and reproducibility'), prose(
        'Fehrman, Egan and Mirkes (2019), Drug consumption, collected online in 2011–2012, University of Leicester, CC BY 4.0. '
        'https://doi.org/10.25392/leicester.data.c.4337687.v1 . Raw code mappings use DBDescription.pdf. PCA rules use Lecture 4–3, slide 36, and PS05.'), prose(
        'Run the Coke analysis, export and LaTeX build commands in the repository README. '
        'Settings use configs/experiment.yaml and configs/coke.yaml. The Coke output directory contains saved scores, split IDs and verification. '
        f'The verifier checked {e["verification"]["unique_nested_runs"]} nested experiments, {e["verification"]["transfer_runs"]} primary transfers and '
        f'{e["verification"]["raw_transfer_controls"]} raw-score controls. '
        'scripts/run_coke_decisions.py writes the decision-rule results beside those files and does not replace them. Model fits and raw data stay local.'),
        r'\clearpage\appendix', section('Input distributions and descriptive PCA'), all_rates,
        figure('eda_score_distributions','Target-free distributions of the seven source-quantified psychological inputs.'),
        figure('pca_scree','Descriptive spectrum for the standardized encoded inputs.'), eigens,
        section('Detailed predictive evidence'), one, tuned, chosen, importance, learning,
        r'\Needspace{16\baselineskip}\subsection{Paired uncertainty}', pairs,
        prose('Paired intervals resample within class conditional on the fixed out-of-fold predictions. Fold mean changes and pooled changes are distinct. Retraining and recruitment uncertainty are outside these intervals.'),
        *decision['appendix'],
        r'\end{document}']
    (REPORT/'coke_report.tex').write_text('\n\n'.join(report)+'\n')

    for folder,stem in ((REPORT,'coke_report'),(SLIDES,'coke_presentation')):
        (folder/'LATEX_README.md').write_text(f'# Cocaine analysis\n\nRun `tectonic {stem}.tex` from this folder. '
            f'With TeX Live, run `latexmk -pdf {stem}.tex`. The ZIP includes the referenced tables and figures.\n')
