"""Fifteen-minute consolidated PDF talk with vector evidence and Q&A backups."""
from __future__ import annotations
from io import BytesIO
import json
import re
import numpy as np
import pandas as pd
from pypdf import PdfReader,PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import TableStyle
from src.config import PROJECT_ROOT
from src.data import INPUT_COLS
from src.reporting import paragraph,evidence_table,NAVY,TEAL,GRAY,NAMES
from src.extension_config import TABLES,extension_config
from src.extension_analysis import load_extension_evidence,COLORS

TIMES=[.9,.9,1.2,1.1,.9,.9,1.,1.2,1.1,1.1,1.2,1.,.6,.9,1.]
W,H=960,540


def build_extension_presentation():
    """Present all new questions at the permitted depth without increasing talk time."""
    e=load_extension_evidence();targets=extension_config()['targets']
    recommended=json.loads((TABLES/'recommendations.json').read_text())
    build=PROJECT_ROOT/'tmp/extension-slides';build.mkdir(parents=True,exist_ok=True)
    draft=build/'draft.pdf';c=canvas.Canvas(str(draft),pagesize=(W,H))
    c.setTitle('Yearly drug-use classification: three-substance IDA study');c.setAuthor('IDA project team')
    slide=0;titles=[];notes=[]
    def text(value,top,x=48,width=864,size=21,bold=False,color=NAVY):
        style=ParagraphStyle('slide',fontName='Helvetica-Bold' if bold else 'Helvetica',
                             fontSize=size,leading=size*1.22,textColor=color)
        item=paragraph(value,style);_,height=item.wrap(width,H)
        if top+height>494:raise ValueError(f'Text overflow slide {slide}: {value[:40]}')
        item.drawOn(c,x,H-top-height)
        return height
    def start(title,subtitle=None):
        nonlocal slide
        slide+=1;titles.append(title)
        c.setFillColor(colors.white);c.rect(0,0,W,H,fill=1,stroke=0)
        text(title,30,size=32,bold=True)
        if subtitle:text(subtitle,80,size=16,color=GRAY)
    def table(headers,rows,widths,top,x=48,total=864,font=19):
        item=evidence_table(headers,rows,[v*total for v in widths],font)
        item.setStyle(TableStyle([('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        _,height=item.wrap(total,H)
        if top+height>494:raise ValueError(f'Table overflow slide {slide}: {top+height}')
        item.drawOn(c,x,H-top-height)
    def end(note,source):
        c.setFillColor(GRAY);c.setFont('Helvetica',10)
        c.drawString(48,18,'IDA - yearly User / Non-user - exploratory survey evidence')
        c.drawRightString(912,18,f'{slide} / 15' if slide<=15 else f'{slide} - backup')
        timing=f'{TIMES[slide-1]:.1f} min' if slide<=15 else 'Q&A backup'
        presenter=1 if slide<=4 else 2 if slide<=8 else 3 if slide<=11 else 4
        notes.append(f'## Slide {slide} - {titles[-1]}\n\nTime: {timing}. Suggested presenter {presenter}; assignment unconfirmed.\n\n{note}\n\nSource: {source}\n')
        c.showPage()
    def comparison_rows(name,variants):
        matrix=e[name].pivot(index='variant',columns='target',values='mean_balanced_accuracy')
        return [[v,*[f'{matrix.loc[v,t]:.4f}' for t in targets]] for v in variants]

    start('Reported drug use in the last year')
    text('Can demographics and personality distinguish\nUsers from Non-users?',125,size=35,bold=True)
    text('Cannabis, Nicotine and Legalh\n1,885 online survey respondents, collected in 2011-2012',257,size=24)
    table(['User = 1','Non-user = 0'],[['CL3-CL6: last year to last day','CL0-CL2: outside the last year']],[.5,.5],363,font=21)
    text('Research value: quantify survey associations and guide future measurement studies.',459,size=18)
    end('The target is reported past-year use, not future use, addiction or diagnosis. The instructor yearly definition is fixed and distinct from the published Fehrman split. One binary label per substance uses the same inputs and protocol. Legalh means source legal highs; Semeron is a fictitious control, never a target. The original Cannabis findings motivate additional exploratory experiments, not independent confirmation.',
        'AGENTS.md; experiment.yaml; extensions.yaml. Fehrman, Egan and Mirkes (2019), DOI 10.25392/leicester.data.c.4337687.v1, CC BY 4.0.')

    start('Source data and quality audit','Raw Figshare files remain unchanged; all published MD5 values match')
    table(['Check','Verified result'],[['Shape and completeness','1,885 x 32; no missing values in either CSV'],
          ['Duplicates','No duplicate IDs or 12-input profiles'],
          ['Documented values','Every original/quantified input mapping and score count agrees'],
          ['Drug responses','All recency codes valid; both source CSVs agree cell by cell']],[.31,.69],125,font=20)
    text('Retain eight Semeron endorsers in primary runs. Repeat their exclusion for all three targets and families.',369,size=22)
    text('No documented rule establishes that the two young doctorate respondents are invalid.',452,size=18)
    end('The full documentation audit compares demographic source codes, every psychological raw-to-quantified value and count, and all substance responses. ID gaps are documented, not filled. The source already removed 166 inattentive cases including nine endorsers. Remaining control endorsements flag possible overclaiming without proving which records are invalid. No dates, quantities or validated cross-drug logical constraints allow further deterministic exclusion. Canonical Impulsivity is UCI Impulsive. Raw files and original metrics are preserved.',
        'additional_audit.json; value_audit.csv; documented_score_maps.json; DBDescription.pdf Chapters 1, 4 and 5.')

    start('Encoding and nested validation','One quality measure and one procedure across comparable runs')
    table(['Input group','Treatment'],[['Age, Education','Ordered threshold indicators'],
          ['Gender, Country, Ethnicity','Nominal one-hot indicators'],
          ['Seven psychological scores','Training-fold mean/SD scaling'],
          ['ID and all drug responses','Excluded from predictors']],[.38,.62],122,font=19)
    text('5 outer stratified folds, seed 42\n3 inner tuning folds, seed 43\nBalanced accuracy = (User recall + Non-user recall) / 2',321,size=23,bold=True)
    text('Training-only scaling, selection, PCA and tuning. Fold SD is not a population confidence interval.',457,size=17)
    end('The 36 encoded columns preserve category meaning without treating source code gaps as distances. No imputation or engineered scores are needed. Both classification errors misrepresent reported use; absent asymmetric research costs, BA weights classes equally and avoids Legalh majority dominance. All target/cohort comparisons share memberships, while targets/cohorts use the same procedure with different stratification. The supplied quantification is historical full-survey metadata; a raw-score geographic control addresses that limitation. No thresholds, class weights or grids changed after outer results.',
        'src/preprocessing.py; primary and extension split manifests; extension_protocol.md; sklearn nested-CV documentation.')

    start('EDA and target balance ranking','Rank all real substances by absolute distance from a 50/50 yearly split')
    rank=e['balance_ranking'].head(3)
    table(['Rank','Target','Users','Non-users','User %'],
          [[r.balance_rank,r.target,r.n_user,r.n_nonuser,f'{100*r.user_fraction:.2f}'] for r in rank.itertuples()],[.11,.25,.20,.22,.22],132,font=22)
    text('Cannabis, then Nicotine, then Legalh. The third target is still 70/30 imbalanced.',300,size=25,bold=True)
    text('Country and Age show strong sample associations. SS overlaps with Impulsivity. Keep valid extremes and sparse categories.',386,size=21)
    text('Original standalone Cannabis BA: Country 0.7623, SS 0.7090, Age 0.6956. All 12 results remain in backup.',462,size=16)
    end('Cannabis was originally selected after EDA. Nicotine and Legalh are verified as second/third by balance, not selected on model quality. UK/USA yearly rates differ sharply: Cannabis 29.4/87.6%, Nicotine 41.9/76.8%, Legalh 14.3/54.6%. These are sample patterns, not national prevalence. Score distributions overlap, and SS/Impulsivity correlate around 0.62. Source input distributions and the full original single-attribute table are preserved in backups. Target choice uses this same sample, so it remains exploratory.',
        'balance_ranking.csv; eda_category_rates.csv; original single_attribute_summary.csv; preserved EDA figures.')

    start('Multi-substance classifier comparison','Mean outer balanced accuracy after inner-fold tuning')
    models=e['multisubstance_summary'].pivot(index='model',columns='target',values='mean_balanced_accuracy')
    table(['Family',*targets],[[NAMES[m],*[f'{models.loc[m,t]:.4f}' for t in targets]] for m in ['logistic','svm','forest','baseline']],
          [.37,.21,.21,.21],130,font=22)
    text('L2 logistic: additive shrinkage reference\nRBF SVC: smooth nonlinear interactions\nForest: thresholds and interactions with controlled complexity',338,size=21)
    text('Original Cannabis predictions reproduce exactly. Small leads do not establish superiority.',455,size=17)
    end('Highest observed means are Cannabis logistic 0.8157 (SD 0.0192), Nicotine SVC 0.7180 (SD 0.0348), Legalh logistic 0.7397 (SD 0.0203). Original fixed grids are in backup. Shrinkage stabilises rare levels/correlated scores; SVC explores locality; shallow trees/larger leaves constrain forest variance. The same 200-tree count and seed apply. Legalh baseline predicts Non-user, unlike Cannabis/Nicotine, but all baseline BA values are 0.5. Family selection on these outer estimates adds optimism; no external winner test exists.',
        'multisubstance_summary.csv; original model_summary.csv; model grids in experiment.yaml.')

    start('Predictive importance differs by substance','Logistic reference: held-out permutation of one original attribute')
    rows=[]
    top={t:e['permutation_importance'].query('target == @t and model == "logistic"').sort_values('mean_drop',ascending=False).head(4) for t in targets}
    for i in range(4):
        rows.append([str(i+1),*[f'{top[t].iloc[i].attribute}: {top[t].iloc[i].mean_drop:.3f}' for t in targets]])
    table(['Rank',*targets],rows,[.10,.30,.30,.30],140,font=21)
    text('Age and SS are useful across targets. Country and openness matter especially for Cannabis; Legalh also shows Gender information.',365,size=23)
    text('All families tested. Correlated inputs share information; small negative drops can be noise.',455,size=18)
    end('Five permutations per original attribute per outer fold regenerate all encoded columns together. Full results have 108 target/family/attribute cells. Rankings are model-dependent: the common logistic reference makes cross-target interpretation consistent. An attribute useful alone may contribute little once correlated information remains. Permutation can make unusual combinations. These are predictive associations, not causes or proof that a low-ranked attribute is irrelevant.',
        'permutation_importance.csv; permutation_repeats.csv; 3 targets x 3 families x 12 attributes.')

    start('Feature ablation study','Every variant retunes the logistic pipeline on the same target-specific splits')
    table(['Input group',*targets],comparison_rows('ablation_summary',extension_config()['ablation']['variants']),
          [.37,.21,.21,.21],130,font=20)
    text('Combined inputs lead. Demographic-only exceeds psychological-only for every target.',369,size=24,bold=True)
    text('Reduced = four original attributes selected inside every training fit. Removal permits compensation after refitting; permutation does not.',446,size=18)
    end('Removing Country costs about 0.0203 Cannabis, 0.0037 Nicotine, 0.0149 Legalh. Reduced four-input means lose 0.0172, 0.0096, 0.0201. The reduced set uses training-only mutual information; it is not copied from the original full-sample importance. Demographics are discrete and scores continuous for this selection. Selection repeats inside inner fits and selected attributes can vary across folds/targets. Pairing is by identical held-out rows. Saved bootstrap intervals condition on fixed OOF predictions and do not capture retraining or independent population uncertainty. These ablations apply to logistic only.',
        'ablation_summary.csv; reduced_selection_frequency.csv; paired_feature_comparisons.csv; fold-specific selected-attribute states.')

    start('Learning curves and sample size','All three families retuned at 10%, 25%, 50%, 75% and 100% of outer training')
    c.saveState();c.translate(48,267);c.rotate(90)
    c.setFillColor(GRAY);c.setFont('Helvetica',13);c.drawCentredString(0,0,'Balanced accuracy');c.restoreState()
    for j,target in enumerate(targets):
        x0=68+j*292;left=x0+25;right=x0+253;top=145;bottom=H-363
        text(target,111,x=x0,width=270,size=22,bold=True)
        c.setStrokeColor(colors.HexColor('#d9e2ec'));c.setLineWidth(.6)
        for value in [.5,.7,.9]:
            y=bottom+(value-.45)/.55*180;c.line(left,y,right,y)
            c.setFillColor(GRAY);c.setFont('Helvetica',12);c.drawRightString(left-5,y-4,f'{value:.1f}')
        for model in ['logistic','svm','forest']:
            g=e['learning_curve_summary'].query('target == @target and model == @model').sort_values('train_fraction')
            for kind,dash in [('mean_balanced_accuracy',False),('mean_train_balanced_accuracy',True)]:
                c.setStrokeColor(colors.HexColor(COLORS[model]));c.setLineWidth(1.7)
                c.setDash(4,3) if dash else c.setDash()
                points=[(left+float(r.mean_n_train)/1600*(right-left),bottom+(float(getattr(r,kind))-.45)/.55*180) for r in g.itertuples()]
                for a,b in zip(points,points[1:]):c.line(*a,*b)
                c.setDash()
        c.setFillColor(GRAY);c.setFont('Helvetica',12)
        for v in [0,800,1600]:c.drawCentredString(left+v/1600*(right-left),bottom-18,str(v))
    text('Training respondents per outer split. Solid = held-out, dashed = training.',388,size=17)
    for j,model in enumerate(['logistic','svm','forest']):text(model,420,x=110+j*260,width=230,size=18,bold=True,color=colors.HexColor(COLORS[model]))
    text('Forest gaps suggest variance. Nicotine may benefit from more data. Small late gains do not prove sufficiency.',461,size=17)
    end('Curves use nested, class-stratified prefixes, with fixed outer tests; smaller samples are subsets of larger ones. Actual sizes are around 149/376/753/1130/1508, depending on target. Training curves are resubstitution; fold SD and all size/model scores are in the report. At full size logistic train/test gaps are about .008/.013/.008; forest .122/.075/.100. Nicotine SVC rises .6842 to .7180. Nonmonotone test scores are expected. Curves cannot uniquely distinguish underfitting from representation limits or irreducible self-report noise, estimate gains beyond the observed sizes, or prove that this sample is sufficient.',
        'learning_curve_summary.csv; saved nested training memberships; training and held-out fold scores.')

    start('Classification with fold-fitted PCA','Logistic reference; matched all-column scaling isolates dimension reduction')
    variants=extension_config()['pca_classification']['variants']
    table(['Treatment',*targets],comparison_rows('pca_classification_summary',variants),[.40,.20,.20,.20],130,font=20)
    text('Kaiser: 14-16 components. Broken Stick: 2. Condition rule: 25-27.',337,size=23,bold=True)
    text('Kaiser/condition means stay within 0.01 of the matched control. Broken Stick loses 0.0195 for Cannabis.',398,size=21)
    text('Course cutoffs verified on lecture slide 36. Descriptive dimensions 15/2/25 never enter classification fits.',464,size=16)
    end('Sample-SD scaling, removal of training-constant columns, eigenvectors and component counts are recomputed inside each inner and outer fit. No descriptive PCA is reused. The scaled no-PCA control changes binary scaling relative to the original pipeline, so it is necessary to isolate PCA effects. Leading Broken Stick keeps equality and stops at first failure; zero components means intercept-only, never forced to one. The condition ratio is lambda_i >= lambda_1/10. Kaiser/condition satisfy a descriptive one-point tolerance in mean scores, but conditional fixed-OOF intervals do not establish non-inferiority. Broken Stick loss for Legalh is .0095 against matched control and .0110 against original no-PCA; the baseline distinction matters.',
        'pca_classification_summary.csv; pca_fold_dimensions.csv; paired_feature_comparisons.csv; Lecture_4-3.pdf slide 36.')

    start('Geographic generalisation','Exclude Country; transfer tuning uses source respondents only')
    rows=[]
    for target in targets:
        within=e['within_country_summary'].query('target == @target and model == "logistic"').set_index('country')
        transfer=e['transfer_summary'].query('target == @target and model == "logistic"').set_index('source')
        rows.append([target,f'{within.loc["UK","mean_balanced_accuracy"]:.4f}',f'{within.loc["USA","mean_balanced_accuracy"]:.4f}',
                     f'{transfer.loc["UK","balanced_accuracy"]:.4f}',f'{transfer.loc["USA","balanced_accuracy"]:.4f}'])
    table(['Logistic','Within UK CV','Within USA CV','UK to USA','USA to UK'],rows,[.22,.20,.20,.19,.19],150,font=18)
    text('Both transfer directions are weaker than pooled validation. Transfer is not uniformly worse than within-country fitting.',333,size=23,bold=True)
    text('All families and eligible smaller groups were tested. Raw-score controls give similar limits. These are same-survey holdouts, not an independent cohort.',437,size=18)
    end('Within UK/USA uses the same five/three protocol and all families, without the constant Country input. Supplementary logistic runs require n>=50 and >=15 of each class; Other is a mixed/unspecified group. For transfer, only source rows participate in three-fold selection and scaling, then the whole destination is predicted. Both directions are below pooled logistic BA for each substance, but source sample sizes and minority support differ, so transfer need not be below a within-country model. The six raw psychological score controls remove the released full-survey quantification; similar poor transfer limits persist. Conditional test intervals omit retraining/domain uncertainty. No country-specific causal explanation or national deployment claim is established.',
        'within_country_summary.csv; country_support.csv; transfer_summary.csv; raw_score_transfer_summary.csv.')

    start('Statistical inference is a separate analysis','Exploratory full-sample associations with explicit assumptions')
    table(['Question','Method'],[
        ['Unadjusted attribute association','Mann-Whitney for ordered/scores; fixed-margin Monte Carlo independence for nominal inputs'],
        ['Effect and uncertainty','Rank-biserial or Cramer\'s V; 1,999-draw pointwise 95% bootstrap intervals'],
        ['Adjusted association','Separate unpenalised grouped logistic GLM, HC0 covariance and joint attribute tests'],
        ['Multiple testing','Holm across all 72 primary attribute tests; separate 51-coefficient family']],[.32,.68],123,font=18)
    text('Sparse full-category fits can separate despite numerical convergence. Their ordinary inference is withheld.',376,size=22,bold=True)
    text('Grouped 18-column fits are finite and full-rank; their contrasts differ from predictive coding.',458,size=17)
    end('Univariate MW is two-sided and tie-corrected; rank-biserial is positive for larger User scores. Nominal tests use 19,999 conditional fixed-margin null draws and plus-one p-values, avoiding sparse asymptotic chi-square assumptions. Intervals are pointwise, not simultaneous or population/recruitment-cluster uncertainty. Pure-outcome categories in the original 34-column design create separation concerns for Cannabis/Legalh. Grouping fixed without outcomes uses four age/education groups, UK/USA/other, White/other recorded ethnicities, Gender and seven per-SD scores. HC0 is not a cluster correction. No penalised classifier coefficient is reused as classical inference. The 72-test family includes all 36 univariate plus 36 adjusted attribute tests.',
        'attribute_inference.csv; inference_diagnostics.json; logistic_inference_coefficients.csv; extension_protocol.md.')

    start('Association and predictive importance differ','SS example: adjusted odds ratio per sample SD, with pointwise robust 95% intervals')
    ss=e['logistic_inference_coefficients'].query('attribute == "SS"')
    table(['Target','Adjusted OR','Pointwise 95% CI'],[[r.target,f'{r.odds_ratio:.3f}',f'[{r.or_ci_lower:.3f}, {r.or_ci_upper:.3f}]'] for r in ss.itertuples()],
          [.31,.25,.44],138,font=23)
    text('Age, Country and SS remain significant in all grouped models after the joint Holm correction.',319,size=24,bold=True)
    text('Univariate association can disappear after adjustment. A small p-value need not imply a large prediction gain or a causal effect.',414,size=22)
    end('The SS ORs are approximately 1.798 [1.477,2.190], 1.395 [1.199,1.624], 1.766 [1.469,2.123]. Their coefficient Holm p-values are separately corrected across 51 secondary terms. The joint 72-test attribute correction finds common Age/Country/SS associations, with other patterns substance-specific. Nscore and Impulsivity univariate associations need not remain after adjustment and may add little conditional prediction. Nicotine Country has a significant grouped Wald result but only .0037 refitted ablation loss. Predictive compensation, correlation, thresholds and coarsened inference explain why those are compatible. Holm decisions are not inferred from pointwise interval exclusion. No causal inference or independently validated discovery follows.',
        'multivariable_attribute_inference.csv; univariate_inference.csv; logistic_inference_coefficients.csv; ablation/permutation summaries.')

    start('Semeron exclusion sensitivity','All three families repeated for every target; primary cohort remains unchanged')
    rows=[]
    for target in targets:
        a=e['multisubstance_summary'].query('target == @target and model == "logistic"').iloc[0]
        b=e['sensitivity_summary'].query('target == @target and model == "logistic"').iloc[0]
        rows.append([target,f'{a.mean_balanced_accuracy:.4f}',f'{b.mean_balanced_accuracy:.4f}',f'{b.mean_balanced_accuracy-a.mean_balanced_accuracy:+.4f}'])
    table(['Logistic','Retain all','Exclude 8','Difference'],rows,[.31,.23,.23,.23],155,font=22)
    text('Every target/family changes by less than 0.01. Small family rankings can still change.',345,size=25,bold=True)
    text('Different cohorts imply different fold memberships. This is a descriptive robustness check, not a paired significance test.',430,size=20)
    end('All exclusion cohorts have 1,877 people. New results include all nine target/family comparisons, not only the previous preferred Cannabis model. Aggregate changes remain below one point. This does not prove validity of responses or erase survey selection bias. The eight were not automatically excluded from primary data. A small ranking flip under this choice is another reason to avoid asserting a uniquely superior family.',
        'sensitivity_summary.csv; original sensitivity_summary.json; extension cohort manifests.')

    start('Updated research recommendations')
    table(['Target','Observed leading family','Nested BA','Full-cohort settings'],
          [[r['target'],NAMES[r['model']],f"{r['nested_mean_balanced_accuracy']:.4f}",
            ', '.join(f'{k.replace("classifier__","")}={v}' for k,v in r['best_params'].items())] for r in recommended],
          [.20,.30,.17,.33],137,font=20)
    text('Keep a simple logistic reference. Moderate PCA is a useful candidate for that reference; confirm any chosen variant independently.',341,size=24)
    text('Full-cohort refits have no new test score. Family and variant choices remain exploratory.',453,size=19,bold=True)
    end('Final primary refits select Cannabis logistic alpha=10, Nicotine SVC C=1 gamma=scale, Legalh logistic alpha=1. They preserve all original attributes and the original representation. The quoted quality is the earlier nested tuned-family estimate, not training or final full-data tuning quality. A small family lead does not establish superiority. We do not deploy a post-hoc optimal PCA/ablation combination: all such choices would need confirmation. Default thresholds remain fixed, especially relevant to Legalh User recall.',
        'recommendations.json; multisubstance_summary.csv; preserved original recommendation.json.')

    start('Limits and plausible research value')
    text('The questionnaire contains useful within-survey associations.',119,size=29,bold=True)
    text('Learning curves do not prove data sufficiency. Geographic holdouts show that pooled quality does not establish transfer.',214,size=24)
    text('Priority: an independently recruited, geographically relevant cohort with a prespecified evaluation.',320,size=25,bold=True,color=TEAL)
    text('Self-report, snowball recruitment, demographic imbalance, source quantification and data from 2011-2012 limit claims. Causal, clinical and individual high-stakes uses are unsupported.',418,size=20)
    end('The study answers the stated research question with remaining error. It can guide survey research and future measurement design, without claiming savings or behaviour change. All extra work is exploratory, motivated by original results, and no new independent cohort was collected. More rows from the same mixture are not equivalent to independent geographic evidence. Unknown recruitment dependence limits inferential intervals. The main talk ends here at 15.0 minutes; remaining slides support five minutes of Q&A.',
        'additional_results.md; extension_protocol.md; final_review.md; source DOI 10.25392/leicester.data.c.4337687.v1, CC BY 4.0.')

    for source,destination in [('UK','USA'),('USA','UK')]:
        start(f'Backup: {source} to {destination} transfers','All families exclude Country and tune only inside the source')
        g=e['transfer_summary'].query('source == @source')
        table(['Target','Family','BA','User recall','Non-user recall'],
              [[r.target,r.model,f'{r.balanced_accuracy:.4f}',f'{r.user_recall:.4f}',f'{r.nonuser_recall:.4f}'] for r in g.itertuples()],
              [.24,.20,.18,.19,.19],124,font=18)
        end('These destination errors are computed after source-only fitting. Conditional bootstrap intervals, source/destination memberships and every search trace are saved. They are same-survey domain holdouts, not external-cohort validation. Compare them cautiously with different-size within-country training runs.',
            'transfer_summary.csv; *_transfer_* split/search/prediction artifacts.')
    start('Backup: adjusted attribute tests','Joint Holm correction across all 72 primary tests')
    tests=e['attribute_inference'].query('analysis == "multivariable"').pivot(index='attribute',columns='target',values='p_holm_72')
    table(['Attribute',*targets],[[a,*[f'{tests.loc[a,t]:.2g}' for t in targets]] for a in INPUT_COLS],
          [.34,.22,.22,.22],110,font=17)
    end('These are HC0 block Wald p-values for the grouped inference design. They differ in null and coding from univariate raw-level tests. The report provides all effects, bootstrap intervals, raw p-values, corrected p-values and all 51 secondary coefficient tests. Pointwise intervals are not simultaneous Holm intervals.',
        'attribute_inference.csv; report Appendices D and E.')
    start('Backup: univariate SS effect intervals','Rank-biserial effect: larger positive values mean larger User ranks')
    ss=e['attribute_inference'].query('analysis == "univariate" and attribute == "SS"')
    table(['Target','Rank-biserial','Pointwise 95% CI','Holm p'],
          [[r.target,f'{r.effect:.3f}',f'[{r.ci_lower:.3f}, {r.ci_upper:.3f}]',f'{r.p_holm_72:.2g}'] for r in ss.itertuples()],
          [.23,.23,.32,.22],143,font=21)
    text('1,999 class-stratified bootstrap draws. Nominal effects elsewhere use non-directional Cramer\'s V and conditional Monte Carlo tests.',335,size=22)
    text('Independent-observation and model assumptions do not establish population representativeness or causation.',437,size=20)
    end('The effect is based on pairwise superiority with half credit for ties. The p-values are two-sided tie-corrected MW with Holm correction in the 72-test family. Bootstrap intervals are pointwise and condition on class support. Nominal Monte Carlo p-values use 19,999 fixed-margin draws and plus-one correction. None accounts for unknown recruitment clusters.',
        'univariate_inference.csv; SciPy mannwhitneyu/random_table documentation.')
    start('Backup: PCA fold-specific dimensions','Course criteria are refitted; no descriptive component count is reused')
    dims=pd.read_csv(TABLES/'pca_fold_dimensions.csv')
    rows=[]
    for target in targets:
        for variant in ['kaiser','broken_stick','condition_covariance']:
            g=dims.query('target == @target and variant == @variant').sort_values('fold')
            rows.append([target,variant,', '.join(str(v) for v in g.retained)])
    table(['Target','Criterion','Dimensions in outer folds 1-5'],rows,[.22,.36,.42],120,font=18)
    end('Each outer count is refitted after inner selection, on that outer training set only. Inner counts can differ as well, including handling of rare training-constant indicators. The no-PCA control has 36 active encoded inputs in outer fits. Descriptive Kaiser/Broken Stick/condition dimensions remain 15/2/25. Their full eigenvalues are preserved in the report.',
        'pca_fold_dimensions.csv; *_states.json; Lecture_4-3.pdf slide 36.')
    start('Backup: raw-score transfer control','Logistic; source-only scaling and tuning for original psychological scores')
    rows=[]
    for r in e['raw_score_transfer_summary'].itertuples():
        before=e['transfer_summary'].query('target == @r.target and source == @r.source and model == "logistic"').iloc[0]
        rows.append([r.target,f'{r.source} to {r.destination}',f'{before.balanced_accuracy:.4f}',f'{r.balanced_accuracy:.4f}'])
    table(['Target','Direction','Released quantified','Original raw scores'],rows,[.20,.28,.26,.26],130,font=19)
    text('Similar qualitative limits persist. This control removes the source quantification concern; it does not create an independent survey.',430,size=21)
    end('The supplied psychological quantification uses whole-survey margins. This provenance-motivated six-run control substitutes original raw scores and repeats the logistic source-only procedure without calibrating on destination respondents. Raw sum/count steps are treated numerically in this sensitivity. They do not replace the primary inputs, and all raw source files remain unchanged.',
        'raw_score_transfer_summary.csv; *_raw_scores_* artifacts; Original.csv and DBDescription.pdf.')
    c.save()
    writer=PdfWriter();writer.append(str(draft))
    archived=PdfReader(PROJECT_ROOT/'presentation/original_cannabis/ida_presentation.pdf')
    original_notes=(PROJECT_ROOT/'presentation/original_cannabis/speaker_notes.md').read_text()
    blocks=re.split(r'(?m)^## Slide ',original_notes)
    old_titles=['Psychological distributions','Demographic distributions','Education and ethnicity',
                'Original grids and course cutoffs','Original Cannabis single attributes','Original provenance']
    for j,index in enumerate(range(15,21)):
        writer.add_page(archived.pages[index])
        page=writer.pages[-1];number=slide+j+1
        buffer=BytesIO();overlay=canvas.Canvas(buffer,pagesize=(W,H))
        overlay.setFillColor(colors.white);overlay.rect(0,0,W,32,fill=1,stroke=0)
        overlay.setFillColor(GRAY);overlay.setFont('Helvetica',10)
        overlay.drawString(48,18,'Preserved original Cannabis evidence');overlay.drawRightString(912,18,f'{number} - backup')
        overlay.save();page.merge_page(PdfReader(buffer).pages[0])
        titles.append('Preserved original backup: '+old_titles[j])
        old_block=next((b for b in blocks if b.startswith(str(index+1)+' - ')),None)
        content=old_block.split('\n\n',1)[1] if old_block else 'See archived original speaker notes.'
        notes.append(f'## Slide {number} - {titles[-1]}\n\nPreserved original supporting evidence; Q&A only. Original full archive remains unchanged.\n\n{content}\n')
    out=PROJECT_ROOT/'presentation/ida_presentation.pdf'
    with out.open('wb') as stream:writer.write(stream)
    assert np.isclose(sum(TIMES),15.)
    header=('# Speaker notes - three-substance IDA presentation\n\n'
            '15 main slides total 15.0 minutes, followed by 5 minutes of Q&A. '
            'Slides 16-27 are supporting backups. Suggested unconfirmed allocation: '
            'presenter 1 slides 1-4 (4.1 min), presenter 2 slides 5-8 (4.0 min), '
            'presenter 3 slides 9-11 (3.4 min), presenter 4 slides 12-15 (3.5 min). '
            'No names or assigned December 14/17 date are invented.\n\n'
            'All new findings are exploratory. Internal outer tests and source-only country tests '
            'were held out from fitting, but there is no independently recruited cohort. '
            'Main values come from saved verified evidence. PDF text/tables/charts are vector content, '
            'with editable builder source.\n\n')
    (PROJECT_ROOT/'presentation/speaker_notes.md').write_text((header+'\n'.join(notes)).rstrip()+'\n')
    manifest=dict(main_slides=15,backup_slides=len(titles)-15,total_minutes=sum(TIMES),titles=titles,
                  targets=targets,original_supporting_slides_preserved=6)
    (PROJECT_ROOT/'presentation/slide_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return out
