"""Produce Coke LaTeX materials using saved reports from the common evaluation."""
from __future__ import annotations

import json
import shutil

import pandas as pd
from src.config import PROJECT_ROOT
from src.extension_analysis import COLORS, load_extension_evidence
from src.extension_config import TABLES
from src.latex_export import REPORT_PREAMBLE, latex_table, plt, save_vector, tex_text

REPORT = PROJECT_ROOT / 'reports/coke'
SLIDES = PROJECT_ROOT / 'presentation/coke'
MODELS = {'logistic': 'Logistic', 'svm': 'RBF SVC', 'forest': 'Random forest', 'baseline': 'Majority'}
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
    means = e['multisubstance_summary'].set_index('model').loc[list(MODELS)]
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


def export_materials():
    """Share the same numerical tables between the report and the slides."""
    e=load_extension_evidence()
    for folder in (REPORT, SLIDES):
        (folder/'figures').mkdir(parents=True, exist_ok=True)
        (folder/'tables').mkdir(exist_ok=True)
    rates=read_table('eda_category_rates')
    single=read_table('single_attribute_summary')
    recommendation=json.loads((TABLES/'recommendations.json').read_text())[0]
    leading=recommendation['model']
    graphics(e, rates, single, leading)
    for name in ('eda_score_distributions', 'pca_scree'):
        shutil.copy2(PROJECT_ROOT/'outputs/figures'/f'{name}.png', REPORT/'figures'/f'{name}.png')

    def write_table(name, headers, rows, widths, *, slide=False):
        (REPORT/'tables'/f'{name}.tex').write_text(latex_table(headers,rows,widths,long=True,
                                                               caption=name.replace('_',' ').capitalize()))
        if slide:
            (SLIDES/'tables'/f'{name}.tex').write_text(latex_table(headers,rows,widths))
        return r'\input{tables/'+name+'}'

    primary=e['multisubstance_summary']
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
    geographic=write_table('logistic_transfer',['Direction','Test BA','User recall','95% interval'],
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
    eigen=pd.read_csv(PROJECT_ROOT/'outputs/tables/pca_eigenvalues.csv')
    eigens=write_table('descriptive_pca_eigenvalues',['Component','Eigenvalue','Variance fraction','Broken Stick'],
        [[r.component,f'{r.eigenvalue:.6f}',f'{r.explained_fraction:.4f}',f'{r.broken_stick_fraction:.4f}']
         for r in eigen.itertuples()],[.23,.25,.27,.25])
    best=primary.query('model == @leading').iloc[0]
    logistic=primary.query('model == "logistic"').iloc[0]
    cohort=e['balance_ranking'].query('target == "Coke"').iloc[0]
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
    report_preamble=REPORT_PREAMBLE.replace('Past-year drug use: IDA final report','Past-year cocaine use: IDA final report').replace(
        'Past-year drug use\\\\\\large Cannabis, Nicotine and Legalh','Past-year cocaine use\\\\\\large Coke in the Drug Consumption survey').replace(
        r'\date{Verified analysis: 13 December 2026}', r'\date{Cocaine analysis}')
    report=[report_preamble, section('Question and findings'), prose(
        'Can the 12 demographic and psychological inputs distinguish respondents who report cocaine use in the last year? '
        'Coke is the source column for cocaine. Users report CL3–CL6 and Non-users report CL0–CL2. The outcome is a self-reported survey association. '
        +reference+' These results support exploratory work on survey measurement and show substantial errors in identifying Users.'),
        section('Data audit and preparation'), prose(
        f'The 2011–2012 online survey has {int(cohort.n_user):,} Users and {int(cohort.n_nonuser):,} Non-users '
        f'({cohort.user_fraction:.2%} Users). Coke ranks {int(cohort.balance_rank)} of 18 real substances by distance from equal classes. '
        'The target was requested directly. The audit verified published MD5 checksums, source category and score mappings, and agreement of all response labels between Original.csv and Quantified.csv. '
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
        'The full-cohort descriptive PCA uses the same respondents and inputs as the earlier study, so its target-free eigenspectrum is shared. '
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
        'L2 logistic shrinkage helps stabilise rare indicators and correlated measurements (inverse penalty alpha 100, 10, 1 or 0.1). RBF SVC tests local nonlinear patterns '
        '(C of 0.1, 1 or 10 and gamma of scale, 0.03 or 0.1). A 200-tree forest tests interactions with depth 4 or unrestricted, leaf sizes 2 or 10, and feature fractions 0.5 or 1.0. '
        'Depth and leaf size constrain variance. A majority classifier anchors the comparison. The appendix records settings and outer scores.'),
        section('Single attributes and full classifiers'), prose(
        f'Each original attribute enters a separate tuned logistic model with its entire encoded block. {single.iloc[0].attribute} leads these standalone estimates at '
        f'{single.iloc[0].mean_balanced_accuracy:.4f}. Holding the protocol fixed permits comparison across attributes and models. '+reference), models,
        prose(f'The leading family produced {int(best.pooled_fn)} false Non-users and {int(best.pooled_fp)} false Users out of {int(best.n_rows):,} held-out predictions. '
              f'Non-user recall was {best.pooled_nonuser_recall:.1%}. Recall pools predictions while BA averages fold scores. '
              'Fold SD summarises variability across the five splits. Selecting a family from these scores is exploratory.'),
        figure('models','Shared nested evaluation. Error bars show the SD of five outer fold scores.'),
        section('Feature groups and predictive importance'), ablate, prose(
        f'{VARIANTS[highest_group.variant]} has the highest observed logistic ablation mean ({highest_group.mean_balanced_accuracy:.4f}). '
        f'Demographic-only BA is {demo:.4f} and psychological-only BA is {psych:.4f}. Dropping Country changes the mean by {no_country-logistic.mean_balanced_accuracy:+.4f}. '
        'The reduced model selects four attributes by mutual information inside each fit, using discrete demographic levels and continuous psychological scores. '
        'Refitted ablations measure substitution by remaining inputs. Fixed-model held-out permutation jointly shuffles each original attribute and its encoded columns. '
        f'The leading family has its largest drops for {", ".join(selected)}. Correlated inputs and unrealistic combinations can affect permutation rankings.'),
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
        'The raw questionnaire score control excludes full-survey quantification from the psychological predictors. UK and USA are same-survey geographic holdouts.'),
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
        f'{MODELS[leading]} is the exploratory reference for Coke. Full-cohort refit settings are {params}. Its earlier outer mean BA is {coke_mean} '
        f'and its pooled User recall is {coke_recall}. Both error rates and the geographic holdouts constrain potential use. '
        'Use this evidence to guide questionnaire research and future sampling. Independent recruitment would be needed to confirm predictive performance after the exploratory model choice. '
        'The data estimate reported past-year use and provide no clinical diagnosis or causal effect.'),
        section('Sources and reproducibility'), prose(
        'Fehrman, Egan and Mirkes (2019), Drug consumption, collected online in 2011–2012, University of Leicester, CC BY 4.0. '
        'https://doi.org/10.25392/leicester.data.c.4337687.v1 . Raw code mappings use DBDescription.pdf. PCA rules use Lecture 4–3, slide 36, and PS05.'), prose(
        'Run scripts/run_coke.py from the repository root, then scripts/export_coke.py and scripts/build_latex.py --profile coke --verify-packages. '
        'Settings use experiment.yaml and extensions.yaml with the target-specific coke.yaml override. Saved metrics, split IDs and verification are under outputs/tables/extensions/coke/. '
        f'The verifier checked {e["verification"]["unique_nested_runs"]} nested experiments, {e["verification"]["transfer_runs"]} primary transfers and '
        f'{e["verification"]["raw_transfer_controls"]} raw-score controls. Model fits and raw data stay local.'),
        r'\clearpage\appendix', section('Input distributions and descriptive PCA'), all_rates,
        figure('eda_score_distributions','Target-free distributions of the seven source-quantified psychological inputs.','png'),
        figure('pca_scree','Descriptive spectrum for the standardized encoded inputs.','png'), eigens,
        section('Detailed predictive evidence'), one, tuned, chosen, importance, learning,
        r'\Needspace{16\baselineskip}\subsection{Paired uncertainty}', pairs,
        prose('Paired intervals resample within class conditional on the fixed out-of-fold predictions. Fold mean changes and pooled changes are distinct. Retraining and recruitment uncertainty are outside these intervals.'),
        r'\end{document}']
    (REPORT/'coke_report.tex').write_text('\n\n'.join(report)+'\n')
    write_slides(leading, reference, cohort, best, highest_group, pca_changes, full_size, params,
                 bounds, models, ablate, pca_table, geographic, interpretation, semeron, within_table, raw)
    for folder,stem in ((REPORT,'coke_report'),(SLIDES,'coke_presentation')):
        (folder/'LATEX_README.md').write_text(f'# Cocaine analysis\n\nRun `tectonic {stem}.tex` from this folder. '
            f'With TeX Live, run `latexmk -pdf {stem}.tex`. The ZIP includes the referenced tables and figures.\n')


def write_slides(leading, reference, cohort, best, highest_group, pca_changes, full_size, params,
                 bounds, models, ablate, pca_table, geographic, inference, semeron, within, raw):
    """Use a white Beamer theme, single-idea frames and source-linked timing."""
    template=(PROJECT_ROOT/'presentation/ida_presentation.tex').read_text().split(r'\begin{document}',1)[0]
    template=template.replace('Past-year drug use: IDA final presentation','Past-year cocaine use: IDA final presentation')
    template=template[template.index(r'\documentclass'):]
    slides=[]
    notes=[]

    def add(title, body, minutes, note, source):
        slides.append(r'\begin{frame}{'+tex_text(title)+'}\n'+body+'\n'+r'\end{frame}')
        notes.append((title,minutes,note,source))

    def bullets(*items):
        return r'\begin{itemize}'+'\n'+'\n'.join(r'\item '+tex_text(item) for item in items)+'\n'+r'\end{itemize}'

    def chart(name):
        return r'\chart{'+name+'}'

    def takeaway(value):
        return r'\takeaway{'+tex_text(value)+'}'

    add('Past-year cocaine use',bullets('Coke is the source column for cocaine.',
        'Use 12 demographic and psychological attributes to classify survey responses.',
        'User = CL3–CL6. Non-user = CL0–CL2.', 'Objective: assess associations for questionnaire research.'),.8,
        'The year is relative to each 2011–2012 response. The instructor’s yearly definition applies to one binary Coke target. The study assesses reported consumption and possible research value.',
        'AGENTS.md, configs/experiment.yaml, DBDescription.pdf')
    add('Yearly class balance',r'''\begin{tabular}{@{}lrr@{}}
    \toprule Class & Respondents & Proportion \\\midrule
    User & 417 & 22.12\% \\
    Non-user & 1,468 & 77.88\% \\\bottomrule
    \end{tabular}'''+takeaway(f'Coke ranks {int(cohort.balance_rank)} of 18 real targets by class balance.'),.8,
        'Cocaine is the requested target. Rank uses distance of the yearly User fraction from 0.5. Eight Semeron endorsements remain in the main cohort and are examined separately.',
        'balance_ranking.csv, additional_audit.json')
    add('Input preparation',bullets('Age and Education use ordered thresholds.',
        'Gender, Country and Ethnicity use one-hot indicators.', 'Seven psychological scores are scaled inside folds.',
        'No missing values, duplicate IDs or duplicate input profiles.', 'Exclude IDs and all substance responses from predictors.'),1.0,
        'Thresholds retain order without assuming numerical category distances. One-hot preserves nominal categories and training scaling supports distance and penalty models. Source mappings and checksums were verified. No imputation or feature engineering was needed.',
        'value_audit.csv, additional_audit.json, src/preprocessing.py')
    add('Age and yearly cocaine use',chart('age_rates')+takeaway('95% Wilson intervals describe sample proportions.'),.8,
        'Compare age groups together with their sizes and uncertainty. This exploratory view motivates testing Age. The report contains all demographic and psychological distributions. Recruitment was online and group percentages are not population estimates.',
        'eda_category_rates.csv')
    add('Nested evaluation',bullets('Five shuffled stratified outer folds, seed 42.',
        'Three shuffled stratified inner folds, seed 43.', '1,508 training and 377 held-out respondents per outer fold.',
        'Tune and fit all learned transforms within training.', 'Balanced accuracy averages User and Non-user recall.'),1.2,
        'Equal class weighting prevents the 77.88% Non-user majority from dominating the measure. Same per-target splits apply to variants. Use default thresholds. The two errors are false reports of use and missed reports of use.',
        'configs/experiment.yaml, Coke__svm__all_splits.json')
    add('Classifier comparison',models+takeaway('Mean outer balanced accuracy (fold SD). Recalls pool held-out predictions.'),1.4,
        reference+' L2 logistic shrinkage handles rare indicators. RBF SVC allows local nonlinear structure. The forest estimates interactions and uses finite depth and leaf-size options to control variance. The highest mean is a family choice made on observed outer results.',
        'multisubstance_summary.csv, configs/experiment.yaml')
    add('Predictive feature importance',chart('importance')+takeaway(f'{MODELS[leading]} held-out permutation. Error bars show fold SD.'),1.0,
        'Each original input is shuffled as a group across its encoded columns in held-out folds. This measures a contribution to one fitted family. The six largest mean drops are shown. Correlated inputs can share information. One-input classifiers in the supplement address a separate question.',
        'permutation_importance.csv, single_attribute_summary.csv')
    add('Feature groups',ablate+takeaway('The four-attribute subset is selected within training by mutual information.'),1.1,
        f'{VARIANTS[highest_group.variant]} has the highest observed logistic mean. Refitted ablations allow other attributes to compensate. Psychological-only and demographic-only models are separate runs with the same tests and tuning grid.',
        'ablation_summary.csv, reduced_selection_frequency.csv, paired_feature_comparisons.csv')
    add('Training sample size',chart(f'learning_{leading}')+takeaway('The shading shows held-out fold SD.'),1.0,
        f'Held-out {MODELS[leading]} BA rises from {full_size.iloc[0].mean_balanced_accuracy:.4f} to {full_size.iloc[-1].mean_balanced_accuracy:.4f} across observed sizes. Retune at each size and keep outer tests fixed. The large train/test gap indicates variance or memorization. Additional data may help. The curves cannot establish sample sufficiency.',
        'learning_curve_summary.csv')
    add('Classification with PCA',pca_table+takeaway('Logistic runs share the same training-only scaling control.'),1.2,
        f'Changes from the matched control are {pca_changes}. Only the condition criterion stays within the descriptive 0.01 tolerance. See course formulas in the appendix. Descriptive PCA dimensions are 15, 2 and 25. Paired intervals condition on fixed predictions and cannot establish non-inferiority.',
        'pca_classification_summary.csv, pca_fold_dimensions.csv, Lecture 4–3 slide 36')
    add('Geographic transfer',geographic+takeaway('Fit logistic in the source country. Score the whole destination.'),1.2,
        'All three families are evaluated in each direction without Country. These are same-survey held-out domains. The intervals condition on fixed destination predictions. The within-country and raw-score transfer tables are in the appendix. Source size and support differ.',
        'transfer_summary.csv, raw_score_transfer_summary.csv, within_country_summary.csv')
    add('Association and predictive importance',inference+takeaway('Joint Holm correction across 24 attribute tests.'),1.2,
        'Adjusted associations come from a separate 18-column grouped logistic fit using HC0 Wald tests. Rank-biserial or Cramer’s V and pointwise intervals describe univariate effects. The report gives all tests and adjusted odds ratios. The distinction between fixed-model permutation and conditional association explains why the lists differ.',
        'attribute_inference.csv, logistic_inference_coefficients.csv, permutation_importance.csv')
    add('Semeron sensitivity',semeron+takeaway('Exclusion removes eight respondents and changes stratified folds.'),.8,
        f'The largest absolute mean BA change is {bounds:.4f}. The control captures possible overclaiming. Aggregate stability does not validate any record individually.',
        'sensitivity_summary.csv, additional_audit.json')
    add('Research conclusions',bullets(f'{MODELS[leading]} leads at {best.mean_balanced_accuracy:.4f} mean balanced accuracy.',
        f'Pooled User recall is {best.pooled_user_recall:.1%}.', 'Combined inputs lead the logistic ablations.',
        'Both source-only geographic tests have weak User recall.', 'Exploratory survey evidence. Independent validation remains open.'),1.5,
        f'{reference} Full-cohort refit settings are {params}. This refit quotes the earlier nested estimate. Errors, geographic transport and lack of an independent cohort limit application. The study does not demonstrate a clinical or causal effect.',
        'recommendations.json, multisubstance_summary.csv, transfer_summary.csv')
    main_count=len(slides)
    slides.append(r'\appendix')
    add('Balanced accuracy',r'''\[
        \mathrm{BA}=\tfrac12\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right)
        \]
        \begin{itemize}
        \item $TP$: correctly classified Users.
        \item $TN$: correctly classified Non-users.
        \item $FN$: missed Users.
        \item $FP$: Non-users classified as Users.
        \end{itemize}''',None,'The majority baseline has BA 0.5. Both recalls receive equal weight.','src/evaluation.py')
    add('One original attribute at a time',chart('single_attributes'),None,
        'The models are logistic with the shared settings and splits. Each original input keeps all of its encoded columns.',
        'single_attribute_summary.csv')
    add('Country and yearly cocaine use',chart('country_rates'),None,
        'Sample proportions and Wilson intervals describe the released cohort. Numbers in parentheses give group size.',
        'eda_category_rates.csv')
    for model in ['logistic','svm','forest']:
        if model!=leading:
            add(f'Training sample size for {MODELS[model]}',chart(f'learning_{model}'),None,
                'Training and held-out means at each retuned training size. The shaded region is held-out fold SD.','learning_curve_summary.csv')
    add('PCA cutoffs',r'''\[
        r_j=\frac{\lambda_j}{\sum_{i=1}^{m}\lambda_i},\qquad
        b_j=\frac{1}{m}\sum_{i=j}^{m}\frac{1}{i}
        \]
        \begin{itemize}
        \item $\lambda_j$: decreasing eigenvalues. $m$: active columns.
        \item $r_j$: variance fraction. $b_j$: Broken Stick expectation.
        \item Kaiser: $r_j>1/m$. Broken Stick: leading $r_j\ge b_j$.
        \item Condition Number: $\lambda_j\ge \lambda_1/10$.
        \end{itemize}''',None,'The largest eigenvalue is lambda 1. The inclusive condition boundary follows lecture slide 36. Descriptive dimensions are 15, 2, 25.',
        'Lecture 4–3 slide 36, pca_eigenvalues.csv')
    add('Within-country nested evaluation',within,None,'Eligible groups have at least 50 respondents and at least 15 from each class. UK and USA use all three families. Other eligible groups use logistic.',
        'within_country_summary.csv')
    add('Geographic control with raw scores',raw,None,'The two logistic runs use raw psychological score sums or counts so the source-supplied full-survey quantification is absent.',
        'raw_score_transfer_summary.csv')
    add('Statistical tests',bullets('Ordered levels and scores use Mann–Whitney tests.',
        'Nominal levels use fixed-margin Monte Carlo tests.', 'Effects use rank-biserial correlation or Cramer’s V.',
        'Grouped logistic uses HC0 block Wald tests.', 'Separate Holm correction covers 17 coefficient tests.'),None,
        'The report states bootstrap draw counts, grouping of rare categories and assumptions on observations. Coefficients and effects have pointwise intervals.',
        'attribute_inference.csv, logistic_inference_coefficients.csv')
    add('Model settings searched',bullets('Logistic L2 alpha: 100, 10, 1, 0.1.',
        'RBF SVC C: 0.1, 1, 10. Gamma: scale, 0.03, 0.1.',
        'Random forest: 200 trees, depth 4 or unrestricted.', 'Leaf size: 2 or 10. Feature fraction: 0.5 or 1.0.'),None,
        'Alpha is inverse C. C controls SVC penalty and gamma controls kernel width. The grid preserves the established project protocol.',
        'configs/experiment.yaml, outer_fold_settings table in the report')
    add('Data and course sources',bullets('Fehrman, Egan and Mirkes (2019), University of Leicester.',
        'DOI 10.25392/leicester.data.c.4337687.v1. CC BY 4.0.', 'PCA rules from Lecture 4–3, slide 36.',
        'Complete effects, errors and provenance in the cocaine report.'),None,
        'Data source, methodology and evidence are reproducible through the repository commands.', 'data/README.md, reports/coke/coke_report.tex')
    (SLIDES/'coke_presentation.tex').write_text(template+'\\begin{document}\n'+'\n\n'.join(slides)+'\n\\end{document}\n')
    times=[n[1] for n in notes if n[1] is not None]
    assert len(times)==main_count and abs(sum(times)-15)<1e-8
    manifest=dict(main_slides=main_count,backup_slides=len(notes)-main_count,total_minutes=15,
                  main_minutes=times,titles=[n[0] for n in notes])
    (SLIDES/'slide_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    note_text=['# Cocaine presentation', 'The main talk is 15 minutes. Supplementary slides support five minutes of Q&A.']
    for number,(title,minutes,note,source) in enumerate(notes,1):
        timing=f'{minutes:.1f} minutes' if minutes is not None else 'Q&A'
        note_text += [f'## Slide {number} — {title}',timing,note,'Evidence — '+source]
    (SLIDES/'speaker_notes.md').write_text('\n\n'.join(note_text)+'\n')
