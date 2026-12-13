#!/usr/bin/env python3
"""Build a 15-minute PDF slide deck with vector evidence and separate speaker notes."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from src.config import PROJECT_ROOT
from src.data import load_quantified,decode_demographic,PSYCHOLOGICAL_COLS,DEMOGRAPHIC_CODE_MAPS
from src.reporting import load_evidence,paragraph,evidence_table,NAVY,TEAL,GRAY,NAMES,PALE

W,H=960,540
TIMES=[.6,.9,1.2,.9,1.,1.,1.2,1.,1.2,1.,1.1,.9,.7,.9,1.4]


def build_presentation():
    """Use saved metrics directly; every required chart/table is vector PDF content."""
    e=load_evidence(); frame=load_quantified()
    out=PROJECT_ROOT/'presentation/ida_presentation.pdf'
    c=canvas.Canvas(str(out),pagesize=(W,H))
    c.setTitle('Past-year Cannabis classification - IDA presentation')
    c.setAuthor('IDA project team')
    slide=0; notes=[]; titles=[]
    def text(value,top,x=48,width=864,size=21,bold=False,color=NAVY):
        style=ParagraphStyle(name='slide',fontName='Helvetica-Bold' if bold else 'Helvetica',
                             fontSize=size,leading=size*1.23,textColor=color)
        obj=paragraph(value,style); _,height=obj.wrap(width,H)
        if top+height>495: raise ValueError(f'Text overflow on slide {slide}: {value[:40]}')
        obj.drawOn(c,x,H-top-height)
        return height
    def start(title,subtitle=None):
        nonlocal slide
        slide+=1; titles.append(title)
        c.setFillColor(colors.white);c.rect(0,0,W,H,fill=1,stroke=0)
        text(title,30,size=32,bold=True)
        if subtitle: text(subtitle,80,size=16,color=GRAY)
    def end(note,source='Generated experiment evidence in outputs/tables/.'):
        c.setFillColor(GRAY);c.setFont('Helvetica',10)
        c.drawString(48,18,'IDA - reported past-year Cannabis use')
        c.drawRightString(W-48,18,f'{slide}'+(' / 15' if slide<=15 else ' - backup'))
        timing=f'{TIMES[slide-1]:.1f} min' if slide<=15 else 'Q&A backup'
        speaker=1 if slide<=4 else 2 if slide<=8 else 3 if slide<=11 else 4
        notes.append(f'## Slide {slide} - {titles[-1]}\n\nTime: {timing}. Suggested presenter {speaker} (allocation unconfirmed).\n\n{note}\n\nSource: {source}\n')
        c.showPage()
    def table(headers,rows,widths,top,x=48,total_width=864,font=18,compact=True):
        obj=evidence_table(headers,rows,[v*total_width for v in widths],font)
        if compact:
            from reportlab.platypus import TableStyle
            obj.setStyle(TableStyle([('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        _,height=obj.wrap(total_width,H)
        if top+height>495: raise ValueError(f'Table overflow slide {slide}: {top+height}')
        obj.drawOn(c,x,H-top-height)
        return height
    def bars(labels,values,top,height,xmin,xmax,errors=None,axis_label='Mean outer balanced accuracy',fmt='.4f'):
        left,right=260,840; rowh=height/len(values)
        def xp(v):return left+(v-xmin)/(xmax-xmin)*(right-left)
        base=0 if xmin<=0<=xmax else xmin
        c.setStrokeColor(colors.HexColor('#d9e2ec'));c.setLineWidth(.6)
        ticks=np.linspace(xmin,xmax,6)
        for v in ticks:
            c.line(xp(v),H-top-height,xp(v),H-top+3)
            c.setFillColor(GRAY);c.setFont('Helvetica',13);c.drawCentredString(xp(v),H-top-height-19,f'{v:.2f}')
        if xmin<.5<xmax and xmin>=0:
            c.setStrokeColor(GRAY);c.setDash(3,3);c.line(xp(.5),H-top-height,xp(.5),H-top);c.setDash()
        for j,(label,value) in enumerate(zip(labels,values)):
            y=H-top-(j+.5)*rowh
            c.setFillColor(NAVY);c.setFont('Helvetica',17);c.drawRightString(left-15,y-6,str(label))
            c.setFillColor(TEAL);c.rect(min(xp(base),xp(value)),y-rowh*.28,abs(xp(value)-xp(base)),rowh*.56,fill=1,stroke=0)
            if errors is not None:
                err=float(errors[j]);c.setStrokeColor(NAVY);c.setLineWidth(1)
                c.line(xp(value-err),y,xp(value+err),y)
                for v in [value-err,value+err]:c.line(xp(v),y-4,xp(v),y+4)
            c.setFillColor(NAVY);c.setFont('Helvetica',17);c.drawString(right+15,y-6,format(value,fmt))
        text(axis_label,top+height+28,x=left,width=650,size=15,color=GRAY)

    start('Past-year Cannabis use')
    text('Classification from demographics\nand personality traits',143,size=36,bold=True,width=820)
    text('1,885 online survey respondents\n999 Users and 886 Non-users',285,size=25)
    text('Introduction to Data Analysis\n15-minute team presentation + 5-minute Q&A',402,size=19,color=GRAY)
    end('Introduce the project as classification of reported past-year consumption. The inputs are demographics and personality scores. The goal is to quantify within-survey associations and compare methods, with no causal or clinical claim. The sample was collected in 2011-2012.',
        'Fehrman, Egan and Mirkes (2019), https://doi.org/10.25392/leicester.data.c.4337687.v1 . CC BY 4.0. recommendation.json.')

    start('Problem and yearly target')
    text('Can questionnaire attributes distinguish reported use in the last year?',115,size=25,bold=True)
    table(['Class','Recency codes','Meaning'],[['User = 1','CL3-CL6','Last year, month, week or day'],
           ['Non-user = 0','CL0-CL2','Never, over 10 years, or outside last year']],[.20,.23,.57],210,font=20)
    text('Research value: compare the information already present in survey attributes.',370,size=23)
    text('Reported use is an association target. It does not diagnose addiction or predict future use.',440,size=18,color=GRAY)
    end('Define the locked yearly target before presenting any results. CL3-CL6 are all inside the last year; CL0-CL2 are outside it. The published Fehrman split includes CL2 as a user and answers a different question. Semeron is a fictitious control, not a target. A false user misrepresents a Non-user response; a false non-user misses a User response. The potential value is survey research and future measurement design, with no unmeasured savings claim.',
        'AGENTS.md; configs/experiment.yaml; DBDescription.pdf recency tables.')

    start('Data and preprocessing','Instructor-listed Figshare files, checked against source documentation')
    text('1,885 rows, 32 columns. No missing values or duplicate predictor profiles.',114,size=23)
    table(['Inputs','Treatment and reason'],[
        ['Age, Education','Ordered threshold indicators preserve category order'],
        ['Gender, Country, Ethnicity','One-hot indicators avoid arbitrary numeric distances'],
        ['Seven psychological scores','Training-fold scaling for regularisation and distances'],
        ['ID and all drug responses','Excluded from predictors to preserve the stated task']],[.38,.62],190,font=18)
    text('Keep all released rows. Test exclusion of eight Semeron endorsers later. No engineered features or imputation needed.',426,size=18)
    end('The raw files remain unchanged and published MD5 values match. Original and quantified IDs align; demographic and response counts match source tables. UCI Impulsive maps centrally to Figshare Impulsivity. The representation has 36 columns: 13 ordered thresholds, 16 nominal indicators and seven scores. Boundary crossings count equally for distance models, rather than source-code gaps. The original attributes cover the question, so no additional features were invented. Semeron endorsement alone does not establish invalidity; the source already excluded 166 inattentive cases, including nine endorsers. Keep the primary cohort and predeclare the eight-row sensitivity.',
        'data/README.md; data_checks.json; reports/stage_02_preparation.md; DBDescription.pdf Chapters 1 and 5.')

    start('EDA target selection','Selection occurred after EDA and before fitting classifiers')
    cand=e['balance'].query('substance in ["Cannabis","Nicotine"]')
    table(['Candidate','Users','Non-users','User proportion'],
          [[x.substance,x.n_user,x.n_nonuser,f'{100*x.user_rate:.2f}%'] for x in cand.itertuples()],[.31,.19,.23,.27],135,font=22)
    text('Select Cannabis: closest class balance and clear demographic/personality variation to study.',298,size=26,bold=True)
    text('Very common substances offer few Non-users. Rarer substances offer fewer Users.',390,size=22)
    text('Nicotine remained plausible. No classifier performance influenced the choice.',455,size=18,color=GRAY)
    end('Both candidates provide meaningful yearly classes. Cannabis is slightly closer to balanced and shows associations useful for the course comparisons. Alcohol, caffeine and chocolate are almost all yearly Users; rare drugs offer fewer positive examples. The choice is exploratory and informed by this full sample. Nested CV will control later fold-level fitting and tuning, not undo the initial exploratory adaptation.',
        'eda_class_balance.csv; eda_category_rates.csv; reports/stage_03_eda.md.')

    start('Personality scores overlap across classes','Descriptive standardised mean differences: User minus Non-user')
    eff=e['effects'].query('target == "Cannabis"')
    bars(eff.attribute.tolist(),eff.standardized_mean_difference.tolist(),130,275,-.7,1.1,
         axis_label='Unadjusted standardised mean difference',fmt='.3f')
    text('SS and Impulsivity correlate at about 0.62. Keep legitimate score extremes and use regularisation.',460,size=18)
    end('Users have higher SS, openness and impulsivity and lower conscientiousness, but distributions overlap. Escore differs little. These unadjusted differences are not adjusted feature importance or causes. The score histograms and class-conditional boxplots cover all seven inputs; demographic distributions appear in backup slides and the report. Sparse ethnic categories and small country groups have wide uncertainty, so we retain their meanings without target-guided merging. EDA supports shrinkage and comparison of additive and nonlinear boundaries.',
        'eda_score_effects.csv; eda_score_correlations.csv; eda_* input distribution figures.')

    start('PCA and linear dimensionality','36 encoded inputs, all standardised for descriptive correlation PCA')
    pc=e['pca']
    table(['Rule','Course convention','Dimension'],[
        ['Kaiser','Eigenvalue above mean',pc['kaiser']],
        ['Broken Stick','Leading components until first fraction below expectation',pc['broken_stick']],
        ['Condition, constant 10','lambda_i >= lambda_1 / 10',pc['condition_covariance']]],[.25,.57,.18],133,font=20)
    text('Three zero eigenvalues reflect dummy dependencies. Rare indicators receive unit variance.',337,size=21)
    text('Lecture slide 36 confirms the condition cutoff. The notebook strict variant also gives 25.',412,size=19)
    text('Descriptive PCA stays outside classifier evaluation. PCA classification is optional and omitted.',465,size=16,color=GRAY)
    end('The covariance eigenvalues sum to 36. Normalising them to unit sum, as in the lecture, leaves the condition ratio unchanged. Kaiser uses a strict above-mean cutoff. Broken Stick retains equality and stops at the first fraction below its expectation. The available lecture confirms the leading-subspace convention, not a count of later crossings. Dimensions are 15, 2 and 25. The first two explain 22.32% of encoded variance, the first fifteen 71.28% and the first twenty-five 93.09%. Full one-hot coding creates three zero directions. Dimensions depend on encoding and rare-category weighting, not twelve latent traits. No full-sample PCA enters a classifier pipeline.',
        '../course-materials/slides/Lecture_4-3.pdf slide 36 of 74, E. Mirkes (2026); related/PS05_student.ipynb; pca_summary.json; pca_eigenvalues.csv.')

    start('Nested stratified cross-validation','One protocol and one selection measure, fixed before classifier runs')
    text('Balanced accuracy = (User recall + Non-user recall) / 2',116,size=24,bold=True)
    text('Both errors misrepresent reported use. No evidence supports unequal costs.',173,size=20)
    table(['Layer','Procedure'],[['Outer evaluation','5 stratified shuffled folds, seed 42. Each row held out once.'],
          ['Inner tuning','3 stratified shuffled folds, seed 43, inside outer training.'],
          ['Fit and compare','Scale and tune within training. Same memberships for every primary comparison.']],[.25,.75],235,font=19)
    text('Fold SD describes split variability. One snowball survey cannot validate population or temporal transfer.',440,size=18)
    end('Each outer test has 377 people and each outer training set 1,508. Within the training set, grid search selects settings using three folds. Only after selection do we predict the untouched outer test. Fixed category dictionaries come from source documentation. Psychological means and scales are learned within each fit; the original supplied quantification is treated as released measurement metadata. Balanced accuracy equally weights both classes and gives the majority baseline 0.5. Accuracy, precision, F1 and recalls are diagnostics. Default thresholds remain fixed. Unknown recruitment dependence, exploratory EDA and later family selection limit claims. Fold SD is not a population confidence interval.',
        'primary_splits.json; configs/experiment.yaml; reports/stage_05_evaluation.md. https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html .')

    start('One original attribute at a time','Tuned L2 logistic regression, with all encoded columns of an attribute together')
    singles=e['singles'].head(6)
    bars(singles.attribute.tolist(),singles.mean_balanced_accuracy.tolist(),140,240,.4,.9,
         singles.sd_balanced_accuracy.tolist(),axis_label='Mean outer balanced accuracy; error bars are fold SD')
    text('Country leads, then SS and Age. Standalone information differs from adjusted importance.',437,size=21)
    end('All twelve original attributes were evaluated with the same nested protocol and alpha grid. The six leading results appear here; the complete twelve-row table is in backup. Country reaches 0.7623, SS 0.7090, Age 0.6956. A score-only logistic fit tests a linear log-odds association, so near-baseline results cannot exclude interactions or nonlinear information. These are standalone comparisons, not causal relevance or conditional importance. All original inputs remain in the full models.',
        'single_attribute_summary.csv; single_*_folds.csv; reports/stage_06_single_attribute.md.')

    start('Three classifier families and a baseline','Grids fixed before full-model results; same inputs and validation')
    table(['Method','Why it suits this comparison'],[
        ['L2 logistic regression','Additive reference. Shrink correlated scores and rare categories.'],
        ['RBF SVC','Smooth nonlinear boundaries and interactions. Tune margin/locality.'],
        ['Random forest','Threshold effects and interactions. Constrain depth and leaf size.'],
        ['Majority baseline','Test value beyond the 53% User majority.']],[.30,.70],130,font=21)
    text('Inner search: 4 logistic, 9 SVC and 8 forest candidates. No outer-score grid expansion, class weighting or threshold tuning.',421,size=20)
    end('The L2 grid spans alpha 100 to 0.1, the inverse of C in scikit-learn 1.10. SVC explores C=0.1,1,10 and gamma=scale,0.03,0.1. Gamma scale derives its value from training data only. Forest uses 200 trees and searches max_depth 4 or unlimited, leaves 2 or 10, and max_features 0.5 or 1.0. Larger leaves and shallower trees constrain variance with fewer than 2,000 people. Fixed tree count limits Monte Carlo variability without another search axis. The nearly balanced classes do not justify extra class weighting. Full grids and selected settings are in backup and the report.',
        'configs/experiment.yaml; src/models.py; reports/stage_07_models.md.')

    start('Comparable outer-fold results','Balanced accuracy after inner-fold tuning; held-out outer folds only')
    models=e['models']
    bars([NAMES[x] for x in models.experiment],models.mean_balanced_accuracy.tolist(),145,235,.4,.95,
         models.sd_balanced_accuracy.tolist(),axis_label='Mean outer balanced accuracy; error bars are fold SD')
    text('Logistic leads forest by 0.0034. The small gap does not establish superiority.',440,size=23,bold=True)
    end('The means are logistic 0.8157, forest 0.8123, SVC 0.8090 and majority 0.5000. Fold SDs are 0.0192, 0.0125, 0.0127 and zero. These evaluate each family plus its inner tuning procedure. No score from inner tuning is presented as prediction quality. All fitted methods improve over baseline within this survey, while their differences are small. Family selection on these estimates can introduce optimism, and the five folds have overlapping training sets. We make no significance or universal best-model claim.',
        'model_summary.csv; logistic_folds.csv; forest_folds.csv; svm_folds.csv; baseline_folds.csv.')

    start('Aggregate and country-specific errors','Logistic regression, pooled predictions made only while each row was held out')
    best=e['best']
    table(['Reported class','Predicted Non-user','Predicted User'],[
        ['Non-user',int(best.pooled_tn),int(best.pooled_fp)],['User',int(best.pooled_fn),int(best.pooled_tp)]],
        [.40,.30,.30],132,total_width=415,font=17)
    group=e['groups'].query('attribute == "Country" and category in ["UK","USA"]')
    table(['Country (n)','User recall','Non-user recall','BA'],
          [[f'{x.category} ({x.n})',f'{x.user_recall:.4f}',f'{x.nonuser_recall:.4f}',f'{x.balanced_accuracy:.4f}'] for x in group.itertuples()],
          [.31,.23,.27,.19],132,x=495,total_width=417,font=16.5)
    text('159 false users and 189 false non-users\nUser recall 0.8108, Non-user recall 0.8205',320,size=23)
    text('Geographic prevalence differences help aggregate prediction while hiding weaker within-country separation.',420,size=22,bold=True)
    end('The total is 348 errors, about 18.5%. User precision is 0.8359 and F1 is 0.8232. The large country prevalence contrast helps the aggregate score. Within UK respondents the model misses many Users; within USA respondents it misses many Non-users. UK within-group BA is 0.7204, USA 0.5840. These are diagnostics within the same survey, not leave-country-out transfer estimates. User recall also differs by age: 0.9683 for 18-24 and 0.4267 for 45-54. Tiny groups do not support stable claims; the 65+ perfect result has only one User, and one ethnicity group has no Non-users, so BA is undefined.',
        'logistic_predictions.csv; subgroup_errors.csv; reports/stage_09_results.md.')

    start('Informative inputs in the fitted model','Permute one original input on held-out folds, preserving its encoded block')
    imp=e['importance'].head(6)
    bars(imp.attribute.tolist(),imp.mean_drop.tolist(),140,240,0,.085,imp.fold_sd.tolist(),
         axis_label='Balanced accuracy decrease; error bars are SD of fold means')
    text('Country, Age, openness and sensation seeking lead. Correlated inputs can share predictive information.',436,size=22)
    end('Five permutations per original attribute per outer fold use seed 42+fold. The pipeline rebuilds every encoded column belonging to that original attribute. Leading mean BA drops are Country 0.0574, Age 0.0378, Oscore 0.0335 and SS 0.0247. This is conditional predictive information in the selected model, unlike the standalone comparison. Impulsivity is useful alone but adds little after overlapping information remains. Small negative drops can be noise or redundancy. Permutation can create uncommon combinations of correlated attributes. None of this establishes causes or clinical relevance.',
        'permutation_importance.csv; permutation_repeats.csv; reports/stage_09_results.md.')

    start('Semeron exclusion sensitivity','Predeclared cohort check, with the same nested procedure')
    sens=e['sensitivity']; rec=e['recommendation']
    table(['Cohort','n','Users / Non-users','Mean BA','Fold SD'],[
        ['Retain all released rows',rec['n_rows'],f"{rec['n_user']} / {rec['n_nonuser']}",f'{best.mean_balanced_accuracy:.4f}',f'{best.sd_balanced_accuracy:.4f}'],
        ['Exclude 8 endorsers',sens['n_rows'],f"{sens['n_user']} / {sens['n_rows']-sens['n_user']}",f"{sens['mean_balanced_accuracy']:.4f}",f"{sens['sd_balanced_accuracy']:.4f}"]],
        [.32,.10,.26,.16,.16],150,font=18)
    text('The aggregate conclusion is stable to this cleaning choice.',325,size=27,bold=True)
    text('Cohorts have different memberships. This is a descriptive check, not a paired test or proof of valid responses.',400,size=21)
    end('The source already removed 166 inattentive cases, including nine Semeron endorsers. Eight remain in the released data. All eight are Cannabis Users in our yearly definition. Removing them leaves 1,877 people, 991 Users and 886 Non-users. Logistic nested BA is 0.8153, close to primary 0.8157. The split algorithm and seeds are identical but row memberships differ with the cohort. We keep the original primary cohort and do not use sensitivity performance to pick a cleaning rule.',
        'configs/experiment.yaml; sensitivity_summary.json; sensitivity_splits.json.')

    start('Recommended research reference')
    text('L2 logistic regression',127,size=40,bold=True,color=TEAL)
    text('Highest observed mean, an additive form, and close results from more complex families.',205,size=25)
    table(['Full-cohort refit','Chosen setting'],[['Regularisation','alpha = 10.0, L2 (equivalent C = 0.1)'],
          ['Solver and threshold','lbfgs, max_iter = 2000, probability threshold = 0.5']],[.35,.65],310,font=19)
    text('Quoted quality is the earlier nested estimate. The full-cohort refit has no new independent test score.',446,size=18)
    end('Recommend logistic as a simple research reference rather than declaring it universally best. The final three-fold selection on all 1,885 respondents chooses alpha=10. Outer folds chose 10,100,10,1,100, which varies because their training sets differ. Full-cohort scales and refit are only for the final research object. Its family quality comes from the earlier nested evaluation, not its own training or full-data tuning score. All 12 original inputs remain, with the fixed yearly Cannabis definition.',
        'recommendation.json; logistic_folds.csv; reports/stage_10_recommendation.md.')

    start('Research value and limits')
    text('The survey contains useful associations beyond prevalence.',122,size=28,bold=True)
    text('Potential use: exploratory survey research and planning a future questionnaire study.',213,size=24)
    text('Limits: self-report, online snowball recruitment, geographic and ethnic imbalance, unknown social dependence, and data from 2011-2012.',299,size=22)
    text('A new representative cohort and a prespecified external test are needed before broader use. Causal, clinical and individual high-stakes claims are unsupported.',414,size=21)
    end('Return to the initial question. The model addresses classification within this survey with substantial remaining error, but it does not demonstrate future-use prediction, addiction diagnosis, behaviour change or measured cost savings. Country-level diagnostics caution against transferring the aggregate score. Full-sample EDA and later family selection remain sources of optimism. A plausible next research step is independent validation with a prespecified protocol. Main talk ends at 15 minutes; the remaining slides support five minutes of questions.',
        'reports/stage_01_problem.md; stage_05_evaluation.md; stage_09_results.md; stage_10_recommendation.md. Dataset DOI: 10.25392/leicester.data.c.4337687.v1 .')

    start('Backup: psychological distributions','All seven original quantified measurements; no deletion of legitimate extremes')
    for k,col in enumerate(PSYCHOLOGICAL_COLS):
        row,j=divmod(k,4); x=48+j*224; top=135+row*165; bw=182; bh=100
        hist,edges=np.histogram(frame[col],bins=14)
        text(col,top,x=x,width=210,size=19,bold=True)
        bottom=H-top-135
        for z,count in enumerate(hist):
            c.setFillColor(TEAL);c.rect(x+z*bw/len(hist),bottom,bw/len(hist)-1,bh*count/max(hist),fill=1,stroke=0)
        c.setFillColor(GRAY);c.setFont('Helvetica',13)
        c.drawString(x,bottom-18,f'{edges[0]:.1f}');c.drawRightString(x+bw,bottom-18,f'{edges[-1]:.1f}')
    text('x: source quantified score     y: count, panel-specific scale',470,size=16,color=GRAY)
    end('These empirical histograms show every original psychological input. Quantified measurements are discrete and bounded, with source-valid extremes. Scaling occurs inside each classifier training fold. Histograms are descriptive only and are not used to fit a validation transform.',
        'Unchanged Quantified.csv; eda_score_summary.csv; eda_score_distributions.png.')

    def demographic_backup(title,columns):
        start(title,'Observed category counts; small groups limit stable subgroup conclusions')
        ncol=len(columns); panel=864/ncol
        for j,col in enumerate(columns):
            x=48+j*panel; labels=decode_demographic(frame[col],col).value_counts()
            rows=[[label,int(count)] for label,count in labels.items()]
            text(col,117,x=x,width=panel-15,size=22,bold=True)
            table(['Category','n'],rows,[.75,.25],161,x=x,total_width=panel-16,font=16 if col=='Education' else 17)
        end('These are sample distributions, not population estimates. Age and Education are ordered, Gender/Country/Ethnicity nominal. Rare categories retain their source meanings. Regularisation addresses unstable fits; no target-guided merging is performed. Education labels are source categories rather than exact years of schooling.',
            'data_checks.json demographic_checks; DBDescription.pdf code tables; eda_category_rates.csv.')
    demographic_backup('Backup: demographic distributions',['Age','Gender','Country'])
    # Shorter education labels preserve every documented level while fitting the slide.
    start('Backup: education and ethnicity','Education remains ordered; Ethnicity remains nominal')
    education=decode_demographic(frame.Education,'Education').value_counts()
    aliases={'Some college or university, no certificate or degree':'Some college, no degree',
             'Professional certificate/ diploma':'Certificate / diploma',
             'Left school before 16 years':'Left before 16',
             **{f'Left school at {a} years':f'Left at {a}' for a in [16,17,18]}}
    table(['Education category','n'],[[aliases.get(label,label),int(count)] for label,count in education.items()],
          [.80,.20],132,total_width=420,font=17)
    ethnic=decode_demographic(frame.Ethnicity,'Ethnicity').value_counts()
    table(['Ethnicity category','n'],[[label,int(count)] for label,count in ethnic.items()],
          [.80,.20],132,x=500,total_width=412,font=17)
    end('Every education and ethnicity level appears. Abbreviations preserve meanings: Some college is some college/university without certificate or degree; Certificate/diploma is the source professional qualification level. White respondents comprise 1,720 of 1,885. Mixed-Black/Asian has only three, all Users, so its BA is undefined. These small groups preclude reliable demographic generalisation.',
        'data_checks.json demographic_checks; DBDescription.pdf Tables 5.3 and 5.5.')

    start('Backup: search spaces and course cutoffs')
    table(['Model','Inner search grid'],[['Logistic','alpha: 100, 10, 1, 0.1 (L2)'],
          ['RBF SVC','C: 0.1, 1, 10; gamma: scale, 0.03, 0.1'],
          ['Forest, 200 trees','depth: 4 / unlimited; leaf: 2 / 10; features: 0.5 / 1.0']],[.29,.71],132,font=18)
    text('Course condition: lambda_i >= lambda_1 / 10. Normalisation to unit sum cancels in the ratio.',325,size=21)
    text('Broken Stick stops at first fraction below expectation. Counting later crossings gives 21, but the course leading rule gives 2.',410,size=20)
    end('Lecture_4-3 slide 36 explicitly gives inclusive condition and leading Broken Stick. The PS05 notebook condition uses strict >, but no eigenvalue lies on the cutoff here: lambda_1/10=0.449233 and lambda_26=0.448311. Both boundaries retain 25. A data-matrix singular-value condition would retain 33 but is a different convention, not this course rule. Each grid is searched only inside outer training.',
        '../course-materials/slides/Lecture_4-3.pdf slide 36 of 74; related/PS05_student.ipynb; pca_eigenvalues.csv; configs/experiment.yaml.')

    start('Backup: all one-attribute results')
    table(['Original attribute','Mean outer balanced accuracy','Fold SD'],
          [[x.attribute,f'{x.mean_balanced_accuracy:.4f}',f'{x.sd_balanced_accuracy:.4f}'] for x in e['singles'].itertuples()],
          [.35,.42,.23],112,font=17)
    end('Every original attribute is evaluated under the same logistic family, alpha grid and outer/inner splits. Country is grouped as seven nominal indicators, not seven separate tests. The low score for Escore cannot rule out nonlinear information. No input is dropped based on these standalone results.',
        'single_attribute_summary.csv; reports/stage_06_single_attribute.md.')

    start('Backup: provenance and reproducibility')
    text('Fehrman, Egan and Mirkes (2019)\nDrug consumption, collected online in 2011-2012\nUniversity of Leicester Figshare, CC BY 4.0',124,size=24)
    text('DOI: 10.25392/leicester.data.c.4337687.v1',255,size=22,color=TEAL)
    text('Checksummed raw files, shared YAML settings, fixed split manifests, inner-search traces and held-out predictions support every result.',325,size=22)
    text('The report includes all eigenvalues, selected fold settings, input EDA and the grading coverage. Notebooks 01-04 import shared computation.',424,size=20)
    end('Data attribution is retained; raw data stay out of Git. The Figshare quantified file is primary and UCI is an alternative copy, with Impulsive centrally aliased. The source narrative differs by one count for some education levels; actual data match the code tables. Shared numeric evidence supplies report and slides. See README for exact commands and reports/final_review.md for actual review evidence. No remote repository or submission is published.',
        'data/README.md; https://doi.org/10.25392/leicester.data.c.4337687.v1 ; run_manifest.json; README.md. Scikit-learn method references: https://scikit-learn.org/stable/ .')

    c.save()
    header=('# Speaker notes - IDA final presentation\n\n'
            '15 main slides total 15.0 minutes, followed by up to 5 minutes of Q&A. '
            'Slides 16-21 are backups. Proposed four-person allocation: presenter 1 '
            'slides 1-4 (3.6 min), presenter 2 slides 5-8 (4.2 min), presenter 3 '
            'slides 9-11 (3.3 min), presenter 4 slides 12-15 (3.9 min). Names and '
            'allocation remain unconfirmed. Presentation date remains December 14 or 17, 2026, '
            'as assigned by the course.\n\nThe deck is PDF with vector text, tables and charts. '
            'Edit this source script and rebuild to change content.\n\n')
    (PROJECT_ROOT/'presentation/speaker_notes.md').write_text(header+'\n'.join(notes))
    (PROJECT_ROOT/'presentation/slide_manifest.json').write_text(json.dumps(
        dict(main_slides=15,backup_slides=slide-15,total_minutes=sum(TIMES),titles=titles),indent=2)+'\n')
    return out

if __name__=='__main__':
    if (PROJECT_ROOT/'presentation/ida_presentation.tex').exists():
        from scripts.build_latex import compile_document
        compile_document('presentation')
    elif (PROJECT_ROOT/'outputs/tables/extensions/experiment_verification.json').exists():
        from src.extension_slides import build_extension_presentation
        print(build_extension_presentation())
    else:
        print(build_presentation())
