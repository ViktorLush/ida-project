"""Build LaTeX slide tables and supporting frames from verified saved evidence.

This authoring step redraws no experiment and fits no estimator. Compilation is
separate, so collaborators can edit the exported .tex files directly.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from src.config import PROJECT_ROOT
from src.data import INPUT_COLS, PSYCHOLOGICAL_COLS, EDUCATION_CODES
from src.latex_export import SLIDES, TARGETS, TABLES, tex_text, latex_table
from src.extension_analysis import load_extension_evidence

NAMES={'logistic':'Logistic','svm':'RBF SVC','forest':'Random forest','baseline':'Majority'}


def export_slide_content():
    """Export numeric fragments, appendix slides and source-linked speaker notes."""
    e=load_extension_evidence()
    folder=SLIDES/'tables';folder.mkdir(exist_ok=True)
    def table(name,headers,rows,widths):
        (folder/f'{name}.tex').write_text(latex_table(headers,rows,widths))
        return r'\input{tables/'+name+'}'
    def matrix(key,variants,labels):
        values=e[key].pivot(index='variant',columns='target',values='mean_balanced_accuracy')
        return [[label,*[f'{values.loc[variant,t]:.4f}' for t in TARGETS]] for variant,label in zip(variants,labels)]
    table('ablation',['Logistic inputs',*TARGETS],matrix('ablation_summary',
          ['all','no_country','demographic','psychological','reduced'],
          ['All 12 attributes','Except Country','Demographics only','Psychological only','Four selected attributes']),[.4,.2,.2,.2])
    table('pca',['Logistic representation',*TARGETS],matrix('pca_classification_summary',
          ['scaled_no_pca','kaiser','broken_stick','condition_covariance'],
          ['Scaled, no PCA','Kaiser','Broken Stick','Condition Number']),[.4,.2,.2,.2])
    merged=e['sensitivity_summary'].merge(e['multisubstance_summary'][['target','model','mean_balanced_accuracy']],on=['target','model'],suffixes=('_exclude','_retain'))
    def sensitivity_rows(group):
        return [[r.target,f'{r.mean_balanced_accuracy_retain:.4f}',f'{r.mean_balanced_accuracy_exclude:.4f}',f'{r.mean_balanced_accuracy_exclude-r.mean_balanced_accuracy_retain:+.4f}'] for r in group.itertuples()]
    table('semeron',['Target','Retain 1,885','Exclude eight','Change'],sensitivity_rows(merged.query('model == "logistic"')),[.25,.25,.25,.25])
    # Each record carries notes, a precise source and a time only for the main talk.
    notes=[
      ('Past-year User / Non-user',.8,'The fixed question concerns reported use during the last year. It does not concern future use, addiction or diagnosis. Demographics and personality traits could support survey research. Cannabis was selected after the original EDA; the extension adds the next two most balanced real substances. Legalh is the source legal-highs column. Semeron is never a target. All new investigations are exploratory.','AGENTS.md; configs/experiment.yaml; configs/extensions.yaml'),
      ('Source data and quality audit',.7,'Source code tables, every psychological raw-to-quantified value and count, and all substance responses were checked. No missing values, duplicate IDs, feature records or invalid source values were found. The source had already removed 166 inattentive cases, including nine Semeron endorsers. The remaining eight are retained, then excluded in sensitivity runs. The education narrative differs from its code tables by one count at some levels; actual records match the tables. No further deterministic logical exclusion is supported by documented dates or constraints.','additional_audit.json; value_audit.csv; documented_score_maps.json; DBDescription.pdf'),
      ('Input representation',1.,'Age and Education use ordered cumulative thresholds, preserving order without assuming source code distances. Gender, Country and Ethnicity are nominal one-hot groups. Seven source-quantified psychological scores are scaled using training-only means and SDs. ID and other substance responses are excluded. There is no missingness to impute and no engineered score with a concrete demonstrated need. The resulting 36 encoded columns remain grouped by original attribute. Historical full-survey quantification is a provenance limitation addressed by a raw-score geographic control.','src/preprocessing.py; reports/stage_02_preprocessing.md'),
      ('Yearly target balance',.7,'Balance ranking is by absolute distance of the yearly User proportion from one half, excluding Semeron. Cannabis, Nicotine and Legalh rank first, second and third. Selection does not use predictive performance. The source is one online survey sample, so these proportions are not national prevalences.','balance_ranking.csv'),
      ('Age and yearly use',.8,'These source-category rates are descriptive. Younger respondents have higher User rates for these three substances. Categories have unequal support and the oldest category is small. This motivates testing Age but does not permit a causal or population trend claim. Complete demographic and psychological distributions are in the appendix and report.','eda_category_rates.csv; data_checks.json'),
      ('Quality measure',.9,'Both error types misrepresent self-reported use. With no justified asymmetric research costs, balanced accuracy weights both classes equally. It prevents the larger Non-user group for Legalh from determining quality. The majority baseline has balanced accuracy 0.5. The operating threshold stays at the estimator default; no held-out threshold tuning occurs.','configs/experiment.yaml; extension_protocol.md'),
      ('Nested evaluation',1.2,'Five shuffled stratified outer folds use seed 42. Each outer test has 377 respondents; each outer training set has 1,508. Within training, three shuffled stratified folds use seed 43 for selection. All learned transformations, reduced-feature selection and PCA are inside that selection. Comparable variants share held-out rows. The same procedure, metric and grids apply across targets and eligible cohorts; membership stratifies each target. Family choice on observed outer means remains exploratory. No independent cohort has been recruited.','extension_protocol.md; saved split manifests'),
      ('Classifier comparison',1.,'The leading observed means are Cannabis logistic 0.8157, Nicotine SVC 0.7180, Legalh logistic 0.7397. Error bars are fold SD, not population confidence intervals. Logistic shrinkage stabilises correlated scores and rare categories. RBF SVC explores nonlinear local structure. Forest depth and leaf-size controls limit variance. The exact fixed grids and class recalls are in the appendix; small family leads do not prove superiority.','multisubstance_summary.csv; configs/experiment.yaml'),
      ('Original-attribute importance',.9,'This is a common logistic reference across targets, not a mixture of preferred models. Each held-out permutation shuffles one original attribute and all its encoded columns together. Five repeats per fold are averaged. The full 108 target/family/attribute results appear in the report. Importance is conditional on the fitted classifier and correlated remaining inputs; it is not causal.','permutation_importance.csv; permutation_repeats.csv'),
      ('Feature ablation',1.,'All rows are separately tuned logistic models under the same held-out memberships. Combining groups performs better than demographics-only or psychological-only. Removing Country costs around 0.0203 Cannabis, 0.0037 Nicotine, 0.0149 Legalh. The reduced set selects four original attributes by training-only mutual information within every fit; no full-sample importance ranking is reused. Fixed-OOF paired intervals in the report omit retraining and domain uncertainty.','ablation_summary.csv; reduced_selection_frequency.csv; paired_feature_comparisons.csv'),
      ('Learning curve: Nicotine, RBF SVC',1.1,'The held-out mean rises from 0.6842 at the smallest subset to 0.7180 at full size. Nested, class-stratified prefixes share fixed outer tests; every size is retuned within its training subset. Training is resubstitution and shading is held-out fold SD. All nine curves are supplied, with the other eight in the appendix. Larger forest gaps indicate overfitting tendency; small logistic gaps cannot separate underfitting from representation limits and self-report noise. More data may help, but no extrapolated gain or sufficient-sample claim is supported.','learning_curve_summary.csv; saved nested training memberships'),
      ('Classification with PCA',1.1,'These are logistic-only comparisons. Scaling all active encoded columns differs from the original pipeline, so scaled no-PCA is the matched control. Sample-SD scaling, constant-column removal, PCA axes and dimension selection are all fit inside training folds. Outer Kaiser dimensions are 14–16, Broken Stick 2, Condition Number 25–27. Moderate reductions change matched-control means by less than 0.01, descriptively; this is not formal non-inferiority. Broken Stick discards more information. Criteria formulas and original descriptive dimensions are in the appendix.','pca_classification_summary.csv; pca_fold_dimensions.csv; Lecture_4-3.pdf slide 36'),
      ('Geographic transfer',1.1,'Source-only logistic tuning and preprocessing exclude Country, which is constant within source. The whole destination country is then predicted. Both directions are below pooled logistic BA for every target. Intervals condition on destination predictions and omit refitting, recruitment and domain uncertainty. Country sample sizes and class support differ; comparisons with within-country CV are not a controlled estimate of only geography. Six raw-score controls show similar transfer limitations without destination-calibrated psychological quantification. These remain same-survey held-out domains, not an independent cohort.','transfer_summary.csv; within_country_summary.csv; raw_score_transfer_summary.csv'),
      ('Adjusted association: sensation seeking',1.,'These are separate multivariable grouped-binomial logistic inference models, not the penalised predictive classifier. SS odds ratios per SD are about 1.798, 1.395 and 1.766 with pointwise HC0 intervals shown. Grouping fixed without outcomes gives 18 columns; full 34-column ordinary inference is withheld where separation occurs. Univariate ordered/score tests use tie-corrected two-sided Mann–Whitney; nominal tests use 19,999 fixed-margin draws. Joint Holm correction covers 72 attribute tests; 51 coefficient tests form a separate secondary family. Pointwise intervals are not simultaneous adjusted intervals. Statistical significance and predictive importance have different nulls and can disagree.','attribute_inference.csv; logistic_inference_coefficients.csv; inference_diagnostics.json'),
      ('Semeron sensitivity',.7,'Primary analysis retains all released respondents. Exclusion removes eight, leaving 1,877. All nine target/family comparisons were rerun under the same protocol; absolute mean changes remain below one percentage point. Cohorts and folds change, so this is not a paired same-test estimate. Small changes neither validate every self-report nor resolve survey-selection bias.','sensitivity_summary.csv; multisubstance_summary.csv'),
      ('Research conclusions',1.,'The research question is addressed with remaining classification error. Final refits preserve all original attributes and original representation: Cannabis logistic alpha 10, Nicotine SVC C 1 gamma scale, Legalh logistic alpha 1. Their reported quality is the earlier nested estimate, not the full-data training score. Combined inputs are useful; moderate PCA is a descriptive alternative requiring confirmation, not a newly validated optimal pipeline. Transfer is weaker and learning curves cannot prove sufficiency. Additional representative and independently recruited evidence is needed. Plausible use is survey research and measurement design, without claims of cost savings, causality or clinical deployment.','recommendations.json; additional_results.md; extension_protocol.md'),
    ]
    frames=[]
    def add(title,body,note,source):
        frames.append('\\begin{frame}{'+tex_text(title)+'}\n'+body+'\n\\end{frame}\n')
        notes.append((title,None,note,source))
    def chart(title,name,note,source):
        add(title,r'\chart{'+name+'}',note,source)
    add('Classifier search: linear and kernel models',r'''\begin{itemize}
\item Logistic: L2 shrinkage; $\alpha\in\{100,10,1,0.1\}$.
\item RBF SVC: $C\in\{0.1,1,10\}$; $\gamma\in\{\mathrm{scale},0.03,0.1\}$.
\item $\alpha$: inverse $C$; $C$: penalty strength parameter.
\item $\gamma$: kernel width parameter; settings chosen inside training.
\end{itemize}''','The four logistic and nine SVC settings are unchanged from the original plan. Stronger logistic shrinkage helps stabilise rare indicators and correlated measurements. SVC explores nonlinearity. No class weights or thresholds are tuned.','configs/experiment.yaml; src/models.py')
    add('Classifier search: random forest',r'''\begin{itemize}
\item 200 trees; seed 42.
\item Maximum depth: 4 or unrestricted.
\item Minimum leaf size: 2 or 10.
\item Feature fraction: 0.5 or 1.0; eight settings.
\end{itemize}''','A fixed tree count controls compute. Depth and leaf-size choices restrict variance in a survey with 1,885 rows; feature fractions test decorrelation. All eight settings use the same nested protocol.','configs/experiment.yaml; src/models.py')
    for target in TARGETS:
        group=e['multisubstance_summary'].query('target == @target')
        body=table(f'models_{target}',['Family','Mean BA','Fold SD','User recall','Non-user recall'],
            [[NAMES[r.model],f'{r.mean_balanced_accuracy:.4f}',f'{r.sd_balanced_accuracy:.4f}',f'{r.pooled_user_recall:.4f}',f'{r.pooled_nonuser_recall:.4f}'] for r in group.itertuples()],[.26,.17,.17,.2,.2])
        add(f'{target}: classification errors',body+'\n'+r'\takeaway{Recalls pool held-out predictions; BA is the mean of fold scores.}',
            'Each row is a tuned-family outer estimate, including the majority baseline. A pooled mean and a mean of fold values are distinct estimands. These are exploratory family comparisons.','multisubstance_summary.csv')
    dims=pd.read_csv(TABLES/'pca_fold_dimensions.csv')
    add('PCA: Kaiser and Broken Stick',r'''\[
 r_j=\frac{\lambda_j}{\sum_{i=1}^{m}\lambda_i},\qquad
 b_j=\frac1m\sum_{i=j}^{m}\frac1i
\]
\begin{itemize}
\item $\lambda_j$: decreasing covariance eigenvalues; $m$: active inputs.
\item $r_j$: normalised variance; $b_j$: Broken Stick expectation.
\item Kaiser: retain $r_j>1/m$.
\item Broken Stick: retain leading $r_j\geq b_j$; stop at first failure.
\end{itemize}''','PCA uses all sample-SD-standardised encoded inputs, with constant training columns removed. Broken Stick can retain zero; it is never forced to one. The course convention keeps equality at the Broken Stick boundary.','Lecture_4-3.pdf slide 36; src/pca.py; src/extension_features.py')
    add('PCA: Condition Number',r'''\[
  \lambda_j\geq\frac{\lambda_1}{10}
  \quad\Longleftrightarrow\quad
  r_j\geq\frac{r_1}{10}
\]
\begin{itemize}
\item $\lambda_1$: largest eigenvalue; $r_j$: unit-sum eigenvalues.
\item Constant 10 applies to the eigenvalue ratio.
\item Inclusive lecture convention; PS05 uses strict inequality.
\item Descriptive dimensions: Kaiser 15; Broken Stick 2; Condition 25.
\end{itemize}''','The condition rule was verified against lecture slide 36 of 74. Normalising all eigenvalues does not change the ratio. No original eigenvalue is exactly on the boundary, so strict and inclusive give the same descriptive count here. The descriptive full-data transform is never reused in classification.','Lecture_4-3.pdf slide 36; PS05_student.ipynb; pca_eigenvalues.csv')
    for target in TARGETS:
        rows=[]
        for variant,label in [('scaled_no_pca','Scaled, no PCA'),('kaiser','Kaiser'),('broken_stick','Broken Stick'),('condition_covariance','Condition Number')]:
            g=dims.query('target == @target and variant == @variant').sort_values('fold')
            rows.append([label,*g.retained.astype(str).tolist()])
        add(f'{target}: outer PCA dimensions',table(f'dimensions_{target}',['Criterion','1','2','3','4','5'],rows,[.4,.12,.12,.12,.12,.12]),'Counts are refit on each outer training fold; inner fits may retain different counts. Fold numbers use the common per-target split manifest.','pca_fold_dimensions.csv')
    for source in ['UK','USA']:
        group=e['transfer_summary'].query('source == @source')
        for target in TARGETS:
            g=group.query('target == @target')
            body=table(f'transfer_{source}_{target}',['Family','BA','User recall','Non-user recall','95% interval'],
                 [[NAMES[r.model],f'{r.balanced_accuracy:.4f}',f'{r.user_recall:.4f}',f'{r.nonuser_recall:.4f}',f'[{r.conditional_ci_lower:.4f}, {r.conditional_ci_upper:.4f}]'] for r in g.itertuples()],[.24,.15,.18,.19,.24])
            add(f'{target}: {source} to {g.iloc[0].destination}',body+'\n'+r'\takeaway{Source-only fitting; intervals condition on fixed destination predictions.}',
                'All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.','transfer_summary.csv')
    for target in TARGETS:
        g=e['within_country_summary'].query('target == @target and country in ["UK","USA"]')
        add(f'{target}: within-country models',table(f'within_{target}',['Country','Family','Mean BA','Fold SD'],[[r.country,NAMES[r.model],f'{r.mean_balanced_accuracy:.4f}',f'{r.sd_balanced_accuracy:.4f}'] for r in g.itertuples()],[.18,.34,.24,.24]),
            'The same five-outer/three-inner procedure is used within each country, excluding constant Country. UK and USA have 1,044 and 557 respondents. Different source sizes limit direct causal attribution of cross-country score differences. Other eligible countries have logistic results in the report.','within_country_summary.csv; country_support.csv')
    g=e['raw_score_transfer_summary']
    add('Raw psychological scores: geographic control',table('raw_transfer',['Target','UK to USA BA','USA to UK BA'],[[t,*[f'{g.query("target == @t and source == @s").iloc[0].balanced_accuracy:.4f}' for s in ['UK','USA']]] for t in TARGETS],[.34,.33,.33])+r'\takeaway{Source-only logistic models; no destination-calibrated score quantification.}',
        'Six controls replace released quantified psychological scores with original raw sums/counts, interpreted numerically in this sensitivity. They do not replace the primary representation. Transfer limitations remain.','raw_score_transfer_summary.csv; Original.csv')
    add('Separate statistical inference',r'''\begin{itemize}
\item Ordered inputs and scores: tie-corrected Mann--Whitney tests.
\item Nominal inputs: 19,999 fixed-margin Monte Carlo draws.
\item Effects: rank-biserial correlation or Cram\'{e}r's $V$.
\item Pointwise 95\% intervals: 1,999 stratified bootstrap draws.
\item Holm: 36 univariate + 36 adjusted attribute tests.
\item Separate secondary family: 51 coefficient tests.
\end{itemize}''','Univariate Mann–Whitney is two-sided. Rank-biserial is positive for larger User scores. Nominal tests use plus-one p-values, avoiding sparse asymptotic chi-square assumptions. Intervals assume participant-style resampling; unknown recruitment dependence is not captured.','attribute_inference.csv; extension_protocol.md')
    add('Multivariable inference representation',r'''\begin{itemize}
\item Outcome-independent grouping: 18 columns including intercept.
\item Age and Education: four groups each.
\item Country: UK / USA / other; Ethnicity: White / other recorded.
\item Gender and seven psychological scores retained.
\item HC0 covariance; not a recruitment-cluster correction.
\item Full 34-column ordinary inference withheld under separation.
\end{itemize}''','Grouped binomial logistic inference is a separate, unpenalised model with finite fits. Original coding raises separation concerns for Cannabis/Legalh, so conventional full-design odds ratios are not presented as valid inference. Group definitions are fixed without outcomes and fully specified in the report.','inference_diagnostics.json; extension_protocol.md')
    adjusted=e['attribute_inference'].query('analysis == "multivariable"')
    # The saved analysis identifier is checked, rather than silently emitting an empty table.
    if adjusted.empty:
        adjusted=e['attribute_inference'].loc[e['attribute_inference'].analysis.ne('univariate')]
    assert len(adjusted)==36
    for part in range(2):
        attrs=INPUT_COLS[part*6:(part+1)*6]
        rows=[]
        for a in attrs:
            rows.append([a,*[f'{adjusted.query("target == @t and attribute == @a").iloc[0].p_holm_72:.3g}' for t in TARGETS]])
        add(f'Adjusted attribute tests ({part+1}/2)',table(f'adjusted_{part}',['Attribute',*TARGETS],rows,[.34,.22,.22,.22]),'HC0 block-Wald p-values after joint Holm correction across 72 attribute tests. These grouped adjusted tests differ from univariate raw-level tests. Statistical significance is not a predictive importance ranking.','attribute_inference.csv')
    uni=e['attribute_inference'].query('analysis == "univariate" and attribute == "SS"')
    add('Univariate sensation-seeking association',table('ss_univariate',['Target','Rank-biserial','Pointwise 95% interval','Holm p'],[[r.target,f'{r.effect:.3f}',f'[{r.ci_lower:.3f}, {r.ci_upper:.3f}]',f'{r.p_holm_72:.3g}'] for r in uni.itertuples()],[.23,.23,.32,.22]),'Positive rank-biserial values indicate larger SS among Users, with half credit for tied pairs. Confidence intervals are pointwise, while Holm decisions refer to the joint 72-test family.','univariate_inference.csv')
    for model in ['svm','forest']:
        add(f'Semeron sensitivity: {NAMES[model]}',table(f'semeron_{model}',['Target','Retain 1,885','Exclude eight','Change'],sensitivity_rows(merged.query('model == @model')),[.25,.25,.25,.25]),'The same protocol is repeated on a changed cohort of 1,877. These are not paired same-test contrasts. All absolute mean changes are below one percentage point.','sensitivity_summary.csv; multisubstance_summary.csv')
    for target in TARGETS:
        for model in ['logistic','svm','forest']:
            if target=='Nicotine' and model=='svm':continue
            chart(f'{target}: {NAMES[model]} learning curve',f'learning_{target.lower()}_{model}',
                'Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.','learning_curve_summary.csv')
    singles=pd.read_csv(PROJECT_ROOT/'outputs/tables/single_attribute_summary.csv')
    for part in range(2):
        g=singles.iloc[part*6:(part+1)*6]
        add(f'Cannabis: one-attribute classifiers ({part+1}/2)',table(f'single_{part}',['Original attribute','Mean BA','Fold SD'],[[r.attribute,f'{r.mean_balanced_accuracy:.4f}',f'{r.sd_balanced_accuracy:.4f}'] for r in g.itertuples()],[.5,.25,.25]),
            'Preserved original Cannabis analysis. Each original input uses the same logistic grid and nested folds; all encoded columns of a categorical attribute enter together. Low standalone linear performance does not rule out nonlinear or conditional information.','single_attribute_summary.csv; stage_06_single_attribute.md')
    checks=json.loads((PROJECT_ROOT/'outputs/tables/data_checks.json').read_text())
    for column in ['Age','Gender','Country','Ethnicity']:
        chart(f'Sample distribution: {column}',f'distribution_{column.lower()}',
              'Documented source categories and observed counts. These distributions describe the released online sample, not national population shares. Rare category support limits generalisation.','data_checks.json; DBDescription.pdf')
    # Full Education labels need space: split a table, never abbreviate or shrink it.
    education_counts=checks['demographic_checks']['Education']['counts']
    education=[(label,education_counts[label]) for label in EDUCATION_CODES.values()]
    for part in range(2):
        group=education[part*5:(part+1)*5]
        add(f'Sample Education categories ({part+1}/2)',table(f'education_{part}',['Source category','Respondents'],[[a,str(n)] for a,n in group],[.8,.2]),
            'Ordered source Education categories are retained in full. Narrative counts differ by one at a few levels; the released values match the source code tables.','data_checks.json; DBDescription.pdf Tables 5.3 and 5.5')
    for column in PSYCHOLOGICAL_COLS:
        chart(f'Sample distribution: {column}',f'distribution_{column.lower()}',
              'Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.','documented_score_maps.json; DBDescription.pdf')
    add('Sources and reproducibility',r'''\begin{itemize}
\item Fehrman, Egan and Mirkes (2019): quantified survey dataset.
\item DOI: \href{https://doi.org/10.25392/leicester.data.c.4337687.v1}{10.25392/leicester.data.c.4337687.v1}; CC BY 4.0.
\item Course PCA definition: Lecture 4--3, slide 36.
\item Saved splits, settings, predictions and audits: repository outputs.
\item Full effects, intervals, grids and limitations: final report.
\end{itemize}''','Figshare is the primary source; UCI is an alternative copy with the centrally handled Impulsive alias. Raw files and original results remain unchanged. The source pack contains all figures and tables required to compile these slides. See README for analysis and build commands.','data/README.md; README.md; final_review.md')
    (SLIDES/'supplement.tex').write_text('% Generated supporting frames; no experiments run.\n\\appendix\n'+ '\n'.join(frames))
    assert len(notes[:16])==16
    total=sum(n[1] or 0 for n in notes)
    assert abs(total-15)<1e-8,total
    manifest=dict(main_slides=16,backup_slides=len(frames),total_minutes=total,titles=[n[0] for n in notes],
                  targets=TARGETS,main_minutes=[n[1] for n in notes[:16]],source='Native LaTeX Beamer; one original graphic per slide, no repeated image.')
    (SLIDES/'slide_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    text=['# Speaker notes — IDA final presentation\n','16 main slides total 15.0 minutes; supplementary slides are for the five-minute Q&A. All additional analyses are exploratory; no independent cohort is available. Source filenames below resolve to the repository evidence tables unless a different path is given. Presenter allocation and assigned date remain unconfirmed.\n']
    for i,(title,minutes,note,source) in enumerate(notes,1):
        timing=f'{minutes:.1f} min' if minutes is not None else 'Q&A supplement'
        text += [f'## Slide {i} - {title}\n',f'Time: {timing}.\n',note+'\n','Source: '+source+'\n']
    (SLIDES/'speaker_notes.md').write_text('\n'.join(text))
    return manifest
