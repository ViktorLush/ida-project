"""Consolidated report for verified multi-substance and robustness experiments."""
from __future__ import annotations
import json
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak,Spacer
from src.config import PROJECT_ROOT
from src.data import INPUT_COLS
from src.reporting import styles,paragraph,evidence_table,figure,load_evidence,TEAL,GRAY,NAMES
from src.extension_config import TABLES,extension_config
from src.extension_analysis import load_extension_evidence


def build_extension_report(writer=None):
    """Use generated evidence for all numbers; keep the original PDF archived."""
    e=load_extension_evidence();original=load_evidence();s=styles();story=[];width=A4[0]-96
    targets=extension_config()["targets"]
    dims=pd.read_csv(TABLES/"pca_fold_dimensions.csv")
    paired=pd.read_csv(TABLES/"paired_feature_comparisons.csv")
    recommendations=json.loads((TABLES/"recommendations.json").read_text())
    def p(value,small=False):
        if writer is not None:writer.paragraph(value,small)
        else:story.append(paragraph(value,s["SmallNote" if small else "Body"]))
    def h(value):
        if writer is not None:writer.heading(value)
        else:story.append(paragraph(value,s["SubIDA"]))
    def page(title):
        if writer is not None:
            writer.section(title)
            return
        if story:story.append(PageBreak())
        story.append(paragraph(title,s["HeadingIDA"]))
    def table(headers,rows,fractions,font=9):
        if writer is not None:
            writer.table(headers,rows,fractions)
            return
        story.append(evidence_table(headers,rows,[width*f for f in fractions],font));story.append(Spacer(1,9))
    def fig(name,height=300,extension=True):
        if writer is not None:writer.figure(name,extension)
        else:story.append(figure(("extensions/" if extension else "")+name,width,height))
    def group_matrix(name,variants):
        matrix=e[name].pivot(index="variant",columns="target",values="mean_balanced_accuracy")
        table(["Logistic input/criterion",*targets],[[v,*[f'{matrix.loc[v,t]:.4f}' for t in targets]] for v in variants],[.43,.19,.19,.19])
    def q(value):return f'{value:.2g}'

    story.append(paragraph("Past-year drug use",s["TitleIDA"]))
    p("Cannabis, Nicotine and Legalh: classification, robustness and exploratory inference")
    p("Introduction to Data Analysis - final project - updated 13 December 2026",True)
    h("Problem and motivation")
    p("How well can demographic and personality questionnaire attributes distinguish respondents "
      "reporting use in the last year from those reporting no use in that period? We estimate one "
      "binary target per substance. The model can support survey research and future measurement "
      "design; it does not demonstrate savings, behaviour change, future use or clinical diagnosis. "
      "The 12-month window is relative to each 2011-2012 survey response.")
    table(["Locked class","Source levels","Meaning"],[["User = 1","CL3-CL6","Use during the last year, month, week or day"],
          ["Non-user = 0","CL0-CL2","Never, over ten years ago, or outside the last year"]],[.24,.23,.53])
    p("The published CL0-CL1 / CL2-CL6 split is not used. Semeron is a fictitious control and never a "
      "prediction target. Inputs remain the twelve demographic and psychological attributes; IDs and "
      "all substance responses stay out of predictors.")
    h("Measured findings")
    table(["Target","Observed leading family","Mean outer BA","Fold SD"],
          [[r['target'],NAMES[r['model']],f"{r['nested_mean_balanced_accuracy']:.4f}",f"{r['nested_sd_balanced_accuracy']:.4f}"] for r in recommendations],[.22,.38,.20,.20])
    p("The original Cannabis results are exactly reproduced. Combined inputs perform best in the "
      "logistic ablations. Kaiser and condition-rule PCA preserve observed quality within one point "
      "of a matched scaling control; Broken Stick involves a Cannabis tradeoff. Geographic transfer "
      "is weaker than pooled validation. Age, Country and SS remain associated in separate grouped "
      "multivariable inference, but significance differs from predictive contribution.")
    p("Every additional experiment was executed and checked before these conclusions were written: "
      "107 distinct nested runs, 18 primary geographic transfers and six raw-score controls. These "
      "are exploratory internal and same-survey domain tests, not independently recruited validation. "
      "Original evidence is preserved in the archive and appendices.")

    page("1. Source, cohort and additional quality audit")
    p("The instructor-listed Figshare survey was collected online in 2011-2012 using snowball "
      "recruitment. The released table has 1,885 rows and 32 columns: ID, 12 inputs and 19 responses "
      "including Semeron. Fehrman, Egan and Mirkes (2019), University of Leicester, CC BY 4.0, "
      "DOI 10.25392/leicester.data.c.4337687.v1. Raw files remain unchanged and outside Git.")
    table(["Executed validation","Result"],[
        ["Quantified.csv, Original.csv, DBDescription.pdf","All published MD5 values match"],
        ["Dimensions, IDs, missingness and duplicates","1,885 x 32; no missing values in either CSV; no duplicate IDs, full non-ID records or 12-input profiles"],
        ["Every demographic value","Original code maps to the quantified documented category; all counts match tables"],
        ["Every psychological score","Raw-to-quantified mappings and every score/count checked against PDF Tables 5.6-5.12; zero mismatches"],
        ["Every substance response","Valid CL0-CL6 codes; Original and Quantified responses agree cell by cell"],
        ["Possible quality flags","Eight non-CL0 Semeron endorsements; two 18-24-year-old doctorate respondents; no automatic deletion"]],[.38,.62],9)
    p("The source already removed 166 inattentive cases, including nine Semeron endorsers. Retain "
      "the remaining eight in primary runs because endorsement alone does not establish which records "
      "are invalid. Repeat exclusion for all three fitted families and all three substances.")
    p("There are no dates, amounts or validated cross-drug constraints to establish further temporal "
      "or consumption-combination contradictions. Young doctorate respondents and legitimate extreme "
      "scores are unusual, not impossible under documented rules. We do not invent cleaning rules "
      "from stereotypes or target labels. The audit verifies released values, not the truth of self-report.")
    p("Figshare Impulsivity is canonical; UCI Impulsive is centrally aliased. The Figshare PDF calls "
      "Meth methadone; exact headers and source meanings are retained. The known education narrative "
      "discrepancies remain: downloaded counts match the source code tables. Missing IDs 294, 299 and "
      "742 are not manufactured.")

    page("2. Representation and leakage prevention")
    table(["Original attributes","Encoding and reason"],[
        ["Age, Education","5 and 8 ordered threshold indicators. Separate boundary effects preserve order without treating source code gaps as distances."],
        ["Gender, Country, Ethnicity","2, 7 and 7 full nominal one-hot indicators from documented categories. Numeric nominal codes have no metric meaning."],
        ["Nscore, Escore, Oscore, Ascore, Cscore, Impulsivity, SS","Seven quantified measurements scaled by training-fold mean and SD for comparable regularisation and distances."],
        ["ID and 19 drug responses","Excluded from predictors. ID traces memberships only; responses define separate targets."],
        ["Missing values / engineered attributes","No imputation because data are complete. No new scores or arbitrary interactions; original inputs cover the question."]],[.39,.61],9)
    p("This gives 36 encoded columns. Equal contributions per crossed ordinal boundary are an explicit "
      "rank convention for distance models, not estimates of years. Full nominal coding keeps symmetric "
      "category representation; regularisation handles redundancy. Rare categories and valid extremes "
      "remain unless a separately declared experiment changes representation.")
    p("Every classifier is a pipeline. Inner training fits scaling, adaptive feature selection and PCA "
      "before the classifier; outer test rows do not choose any transformation, dimension, parameter "
      "or threshold. Documented category dictionaries are fixed metadata, not frequencies learned from "
      "outer tests. No descriptive full-sample PCA is reused in classification.")
    h("Source-supplied quantification")
    p("The released psychological quantification was originally calculated on the whole survey. "
      "Primary comparisons treat this as the given measurement representation, as the original "
      "project did. Project-fitted transformations are training-only, but this does not make the "
      "source map an independent external measurement calibration. A separate raw-score logistic "
      "geographic control removes that full-survey quantification; it does not replace primary results.")

    page("3. EDA and the three target choices")
    p("Cannabis was selected after original EDA. For the extension, rank every real substance by "
      "absolute distance of its yearly User fraction from 0.5. This verifies Nicotine second and "
      "Legalh (legal highs) third. Third closest does not mean nearly balanced: Legalh has 29.9% Users.")
    ranking=e['balance_ranking'].head(6)
    table(["Rank","Substance","Users","Non-users","User %"],
          [[x.balance_rank,x.target,x.n_user,x.n_nonuser,f'{100*x.user_fraction:.2f}'] for x in ranking.itertuples()],[.10,.28,.20,.22,.20])
    p("Semeron is not ranked. Alcohol, caffeine and chocolate offer very few Non-users, while rarer "
      "substances offer fewer Users. We use exactly one yearly label per selected substance, with "
      "the same definitions and protocol. These target choices use the full survey's balance and "
      "are exploratory rather than prespecified for an independent confirmation cohort.")
    rates=pd.read_csv(TABLES/'eda_category_rates.csv')
    rows=[]
    for target in targets:
        for country in ['UK','USA']:
            r=rates.query('target == @target and attribute == "Country" and category == @country').iloc[0]
            rows.append([target,country,r.n,r.n_user,f'{100*r.user_rate:.2f}'])
    table(["Target","Country","n","Users","User %"],rows,[.24,.20,.17,.19,.20])
    p("The UK/USA prevalence contrasts are large for every target. These are sample rates, not "
      "national prevalence estimates. Source geography can encode recruitment and composition. "
      "SS and Impulsivity correlate at about 0.62, so predictive information can overlap. Original "
      "score histograms, class boxplots and all demographic distributions remain in Appendix A.")
    p("Original Cannabis standalone comparisons identified Country (0.7623), SS (0.7090) and Age "
      "(0.6956) as informative. Their complete 12-attribute results are preserved below. These "
      "unadjusted relationships motivate regularisation and the new ablations; they do not justify "
      "causal claims or global feature deletion.")

    page("4. Fixed evaluation and model choices")
    p("Balanced accuracy = (User recall + Non-user recall)/2. A false user assigns reported recent "
      "use to a Non-user; a false non-user misses reported use. Without evidence for unequal research "
      "costs, weight both classes equally. This also prevents Legalh's 70.1% Non-user majority from "
      "dominating quality. All majority baselines have BA 0.5. Default estimator thresholds remain fixed.")
    table(["Stage","Procedure and rationale"],[
        ["Outer estimate","5 shuffled stratified folds, seed 42. Every primary row is held out once, with 377 test and 1,508 training respondents."],
        ["Inner search","3 shuffled stratified folds, seed 43, only inside outer training. Select settings by BA, refit on outer training, predict its untouched test."],
        ["Comparable experiments","Same target/cohort shares exact outer/inner memberships. Different targets/cohorts use the same procedure with necessarily different stratification."],
        ["Uncertainty","Arithmetic mean and sample SD of five outer scores. SD is split variability, not a population confidence interval or independent-fold test."]],[.25,.75],9)
    table(["Family","Dataset-specific reason and frozen grid"],[
        ["L2 logistic","Additive, shrinkage-stabilised reference. alpha 100,10,1,0.1; L2, lbfgs, max_iter=2000. alpha is inverse C in sklearn 1.10."],
        ["RBF SVC","Smooth nonlinear boundaries/interactions. C 0.1,1,10; gamma scale,0.03,0.1. Gamma scale is training-derived."],
        ["Random forest","Threshold effects/interactions. 200 trees, seed 42; depth 4/unlimited, minimum leaf 2/10, feature fraction 0.5/1.0."],
        ["Majority baseline","Predict the most frequent training class; shows value beyond prevalence."]],[.25,.75],9)
    p("The 4/9/8 candidate grids cover shrinkage, smoothness and tree complexity without an excessive "
      "search on fewer than 2,000 people. Larger forest leaves/shallow depth constrain variance; fixed "
      "200 trees limits simulation variability. Keep original class weights and thresholds for "
      "comparability, including Legalh; no grid expanded after outer scores. Outer family selection "
      "and full-sample EDA introduce optimism, and unknown recruitment dependence remains.")

    page("5. Multi-substance classification")
    table(["Target","Family","Mean outer BA","Fold SD","User recall"],
          [[x.target,NAMES[x.model],f'{x.mean_balanced_accuracy:.4f}',f'{x.sd_balanced_accuracy:.4f}',f'{x.pooled_user_recall:.4f}']
           for x in e['multisubstance_summary'].itertuples()],[.19,.29,.19,.16,.17],8.8)
    fig('multisubstance_comparison',240)
    p("Cannabis has the highest observed quality and Nicotine the lowest under these inputs. Logistic "
      "leads for Cannabis/Legalh, SVC for Nicotine, but family differences are small relative to fold "
      "variability. The labels differ, so this is not a causal comparison of substance difficulty. "
      "Original Cannabis predictions and means match exactly. None of these family choices has an "
      "independent post-selection test.")

    page("6. Ablation and adaptive reduced features")
    p("Use the predeclared logistic reference to isolate feature groups: all, all except Country, "
      "demographics only, psychological scores only, and four informative original attributes. "
      "The reduced set uses mutual information fitted anew in every inner and outer training fit. "
      "It is not copied from full-sample permutation results. Demographics are discrete for selection; "
      "scores are continuous. All encoded columns of a selected attribute stay together.")
    group_matrix('ablation_summary',extension_config()['ablation']['variants'])
    p("Combined inputs have the best observed logistic means. Demographic-only exceeds psychological-only "
      "for all three targets. Country removal reduces mean BA by 0.0203 Cannabis, 0.0037 Nicotine and "
      "0.0149 Legalh. The four-feature subset loses 0.0172, 0.0096 and 0.0201. These are "
      "model-specific comparisons, not evidence that the same grouping optimises SVC or forest.")
    freq=pd.read_csv(TABLES/'reduced_selection_frequency.csv')
    selection=[]
    for target in targets:
        chosen=freq.query('target == @target and folds_selected > 0').sort_values('folds_selected',ascending=False)
        selection.append([target,', '.join(f'{r.attribute} ({r.folds_selected}/5)' for r in chosen.itertuples())])
    table(["Target","Original-attribute selection frequency"],selection,[.22,.78],9)
    p("Refitting after removal lets other attributes compensate. Permutation instead disrupts a fixed "
      "model. Hence a small no-Country ablation loss can coexist with a larger Country permutation "
      "drop. Stable selection frequency is not proof of a uniquely necessary or causal feature set.")
    p("Paired comparisons retain the same held-out rows. Saved pointwise bootstrap intervals resample "
      "correctness differences within class, conditional on fixed OOF predictions. They omit retraining, "
      "dependent-fold and recruitment/domain uncertainty and do not support independent confirmation.")

    page("7. Predictive importance across substances")
    fig('importance_across_targets',405)
    p("All three families have five-repeat, held-out permutation importance for each original "
      "attribute and target. The logistic comparison above gives Country, Age, openness and SS "
      "particular importance for Cannabis; Age, SS and education for Nicotine; and Age, SS, Country "
      "and Gender for Legalh. The full 108 target/family/attribute summaries and raw repeats are saved.")
    p("Permuting an original column regenerates its entire encoded block. No held-out label refits "
      "a model. Correlation can share information, and permutation can create uncommon combinations. "
      "A near-zero or slightly negative drop can reflect redundancy/noise; it does not establish "
      "absence of association. Predictive importance is model-dependent and does not establish causation.")

    for target in targets:
        page(f"8. Learning curves - {target}")
        fig(f'learning_{target.lower()}',330)
        learning=e['learning_curve_summary'].query('target == @target')
        rows=[]
        for model in ['logistic','svm','forest']:
            small=learning.query('model == @model').sort_values('train_fraction').iloc[0]
            large=learning.query('model == @model').sort_values('train_fraction').iloc[-1]
            rows.append([NAMES[model],f'{small.mean_balanced_accuracy:.4f}',f'{large.mean_balanced_accuracy:.4f}',
                         f'{large.mean_train_balanced_accuracy:.4f}',f'{large.mean_train_balanced_accuracy-large.mean_balanced_accuracy:.4f}'])
        table(['Family','10% test BA','100% test BA','100% train BA','Full-size gap'],rows,[.28,.18,.18,.19,.17],8.7)
        p("Every size retunes on three inner folds within a nested stratified prefix of the outer "
          "training set. Its outer test is fixed. Fractions 10/25/50/75/100% reach 1,508 training "
          "rows, not a tested fit to all 1,885. Training curves are resubstitution scores; shading "
          "is held-out fold SD, not a confidence band. One subset draw per fold is used.")
        if target=='Cannabis':
            p("Late test gains are small/non-monotone. Forest retains a large train/test gap, suggesting "
              "variance, while logistic has a smaller gap. The curve does not prove that the sample "
              "is sufficient or that additional data cannot help.")
        elif target=='Nicotine':
            p("SVC increases from 0.6842 to 0.7180 across the available sizes. Further observations "
              "could help, but no extrapolated gain is estimated. A low train/test plateau could also "
              "reflect representation limits, model bias or irreducible self-report noise.")
        else:
            p("Logistic gains little after roughly half the maximum training size, while forest still "
              "shows a substantial training gap. No unique underfitting diagnosis follows. More "
              "geographically representative observations address a different question from more "
              "rows drawn from the existing mixture.")

    page("9. PCA classification, fitted within folds")
    p("Fit all-column sample-SD scaling, eigenvectors and the course dimension rule afresh inside "
      "every training fit. Remove training-constant encoded columns only. Compare the original "
      "pipeline with an all-column-scaled no-PCA control to distinguish dimension reduction from "
      "upweighting rare binary indicators. A zero-component rule yields an intercept-only classifier.")
    original_rows=e['ablation_summary'].query('variant == "all"').set_index('target')
    table(['Original no-PCA pipeline',*targets],[['Mean outer BA',*[f'{original_rows.loc[t,"mean_balanced_accuracy"]:.4f}' for t in targets]]],[.43,.19,.19,.19])
    group_matrix('pca_classification_summary',extension_config()['pca_classification']['variants'])
    rows=[]
    for variant in ['kaiser','broken_stick','condition_covariance']:
        ranges=[]
        for target in targets:
            z=dims.query('target == @target and variant == @variant').retained
            ranges.append(str(int(z.min())) if z.min()==z.max() else f'{int(z.min())}-{int(z.max())}')
        rows.append([variant,*ranges])
    table(['Retained outer-fold dimensions',*targets],rows,[.43,.19,.19,.19])
    p("Kaiser and condition-rule means stay within 0.01 of the matched scaling control for every "
      "target. Broken Stick keeps two components: Cannabis loses 0.0195, Nicotine gains 0.0078 and "
      "Legalh loses 0.0095 versus control. Legalh's loss versus the original pipeline is 0.0110. "
      "The predeclared 0.01 practical tolerance describes point estimates, not formal non-inferiority; "
      "fixed-OOF intervals can still include larger losses. Results apply to logistic only.")
    p("Lecture_4-3.pdf slide 36 uses strict above-mean Kaiser, leading Broken Stick stopping at first "
      "fraction below expectation, and lambda_i >= lambda_1/10. Unit-sum normalisation cancels in the "
      "ratio. Descriptive full-sample dimensions remain 15/2/25 but are not copied into these fits. "
      "Fold-specific dimensions vary because the training data vary.")

    page("10. Within-country and cross-country prediction")
    p("Exclude Country in every domain model. UK/USA within-country models use the same five/three "
      "nested procedure for all families. Other categories get a supplemental logistic experiment "
      "only if n >= 50 and both classes have at least 15 respondents. Counts/ineligibility remain "
      "visible; Other is a mixed/unspecified source category, not one country.")
    rows=[]
    for target in targets:
        within=e['within_country_summary'].query('target == @target and model == "logistic"').set_index('country')
        trans=e['transfer_summary'].query('target == @target and model == "logistic"').set_index('source')
        rows.append([target,f'{within.loc["UK","mean_balanced_accuracy"]:.4f}',f'{within.loc["USA","mean_balanced_accuracy"]:.4f}',
                     f'{trans.loc["UK","balanced_accuracy"]:.4f}',f'{trans.loc["USA","balanced_accuracy"]:.4f}'])
    table(['Logistic','Within UK CV','Within USA CV','UK to USA','USA to UK'],rows,[.22,.20,.20,.19,.19],8.8)
    fig('geographic_transfer',230)
    p("Transfer tunes only in the source country with the fixed three-fold inner protocol, refits "
      "on all source respondents, then predicts the destination once. Destination labels do not "
      "choose preprocessing, parameters or thresholds. Plotted intervals condition on fixed test "
      "predictions and iid-style within-class sampling; they omit training/domain uncertainty.")
    p("Both transfer directions are weaker than pooled logistic validation for each target, but "
      "not uniformly worse than within-country models. Source sizes, minority support, covariate "
      "composition and prevalences differ. These tests reveal limits of transfer, not causes of "
      "geographic differences. The full 18 family/direction results appear in Appendix C.")

    page("11. Raw-score geographic control")
    p("The released quantification uses full-survey margins. To check whether that representation "
      "alone drives the transfer result, six additional logistic runs replace psychological values "
      "with the original questionnaire raw scores. Raw counts/sums are treated numerically in this "
      "sensitivity; their unit steps are a modelling convention. Demographic encoding, source-only "
      "scaling, inner search and thresholds are unchanged.")
    rows=[]
    primary=e['transfer_summary'].query('model == "logistic"')
    for row in e['raw_score_transfer_summary'].itertuples():
        before=primary.query('target == @row.target and source == @row.source').iloc[0]
        rows.append([row.target,f'{row.source} to {row.destination}',f'{before.balanced_accuracy:.4f}',f'{row.balanced_accuracy:.4f}'])
    table(['Target','Direction','Released quantified','Original raw scores'],rows,[.20,.29,.25,.26])
    p("The qualitative transfer limitation persists. The six-run control is motivated by provenance, "
      "not selection of favourable destination results. It does not replace primary models or "
      "recalibrate on destination labels. It also does not create an independent survey: all people "
      "were recruited through the same historical collection.")
    h("Geographic uncertainty")
    p("A model fitted and tested in a country can still exploit the survey's selection process. "
      "Small minority counts yield unstable class recalls even in the USA sample. Additional "
      "countries, later years and independently recruited respondents would be needed for "
      "geographic or temporal deployment claims. More rows from the same mixture are not equivalent "
      "to that evidence.")

    page("12. Separate statistical inference")
    p("All significance calculations are exploratory full-sample associations and are separate from "
      "predictive hyperparameter fitting. Observations are assumed independent for these tests; "
      "unknown snowball recruitment clustering and non-probability sampling limit inferential scope.")
    table(['Analysis','Method and reason'],[
        ['Univariate ordered/scores','Two-sided, tie-corrected Mann-Whitney test; rank-biserial effect, positive for larger User scores. Ordered category ranks avoid source-code distances.'],
        ['Univariate nominal','Conditional fixed-margin Monte Carlo Pearson independence, 19,999 null draws with plus-one p-values; handles sparse cells. Cramer\'s V is non-directional.'],
        ['Effect intervals','1,999 class-stratified participant bootstrap draws; pointwise 95% intervals. They are not simultaneous population intervals. Nonnegative V bootstrap limits alone do not establish significance.'],
        ['Adjusted association','Separate unpenalised binomial GLM with HC0 sandwich covariance, joint attribute-block Wald tests, and per-SD psychological odds ratios.'],
        ['Multiplicity','Holm jointly across 72 primary tests: 36 univariate and 36 multivariable attribute tests. A separate 51-coefficient Holm family excludes intercepts.']],[.29,.71],9)
    p("The original 34-column reference-coded design has pure-outcome sparse categories: Cannabis "
      "Mixed-Black/Asian has three Users and no Non-users; Legalh 65+ has 18 Non-users and Asian "
      "26 Non-users, with no Users. Numerical convergence does not repair separation. Its ordinary "
      "inference is withheld rather than treating regularised prediction coefficients as classical MLE.")
    p("The predeclared inferential model has 18 columns: Age 18-24/25-34/35-44/45+, Education "
      "school/some college/certificate/degree+, Country UK/USA/other, Ethnicity White/other recorded "
      "categories, Gender and all seven per-SD scores. Ordered groups use threshold contrasts. "
      "These covariate-only groupings reduce sparse parameters and change the estimand; they never "
      "replace predictive encoding. All three fits are finite, full-rank and converged, with design "
      "condition about 9.49. HC0 does not account for unobserved recruitment clusters.")
    p("Psychological scores enter linearly on log-odds and there are no interactions. HC0 changes "
      "variance estimation; it does not validate functional form or remove unmeasured confounding.",True)

    page("13. Significance and predictive contribution")
    adjusted=e['attribute_inference'].query('analysis == "multivariable"').pivot(index='attribute',columns='target',values='p_holm_72')
    table(['Adjusted attribute (grouped GLM)','Cannabis Holm p','Nicotine Holm p','Legalh Holm p'],
          [[a,*[q(adjusted.loc[a,t]) for t in targets]] for a in INPUT_COLS],[.40,.20,.20,.20],8.7)
    p("Age, Country and SS remain significant in every grouped multivariable model. Other findings "
      "are substance-specific. Education is associated after adjustment for Cannabis/Nicotine, "
      "Gender for Cannabis/Legalh, openness for Cannabis/Legalh, and conscientiousness for "
      "Cannabis/Nicotine. These grouped contrasts differ from tests of every original level.")
    ss=e['logistic_inference_coefficients'].query('attribute == "SS"')
    table(['SS, per sample SD','Adjusted OR','Pointwise robust 95% CI','Coefficient Holm p'],
          [[r.target,f'{r.odds_ratio:.3f}',f'[{r.or_ci_lower:.3f}, {r.or_ci_upper:.3f}]',q(r.p_holm_coefficients)] for r in ss.itertuples()],[.24,.18,.34,.24],8.8)
    p("A small p-value is neither a prediction score nor a causal effect. Nscore and Impulsivity "
      "can have univariate associations while adding little conditional prediction or adjusted "
      "evidence. Nicotine Country has a significant grouped Wald association but a small "
      "leave-Country-out loss after refitting. Correlation, operating thresholds, model form and "
      "coarsened inferential contrasts explain why the rankings need not agree.")
    p("Holm decisions are based on corrected p-values, not whether a pointwise 95% interval excludes "
      "its null. Monte Carlo nominal p-values have resolution 1/20,000. The inference is not "
      "independent validation of earlier EDA or exploratory targets; residual confounding remains.")

    page("14. Semeron sensitivity for all three targets")
    rows=[]
    for r in e['sensitivity_summary'].itertuples():
        before=e['multisubstance_summary'].query('target == @r.target and model == @r.model').iloc[0]
        rows.append([r.target,NAMES[r.model],r.n_user,f'{before.mean_balanced_accuracy:.4f}',
                     f'{r.mean_balanced_accuracy:.4f}',f'{r.mean_balanced_accuracy-before.mean_balanced_accuracy:+.4f}'])
    table(['Target','Family','Retained Users','Primary BA','Exclude BA','Difference'],rows,[.18,.25,.16,.14,.14,.13],8.6)
    p("Every exclusion cohort has 1,877 respondents. Mean changes are below one percentage point "
      "in all nine comparisons, supporting stability to this one cleaning decision. Small family "
      "rankings can change, reinforcing caution about declaring a winner from tiny differences.")
    p("Excluding rows changes stratified memberships, so these changes are not paired treatment "
      "effects or a paired significance test. All primary released rows remain. Similar scores "
      "do not prove response validity, eliminate selection bias or establish truth of the labels.")
    h("What the additional quality checks establish")
    p("All known source value and count constraints pass, and the original/quantified files agree. "
      "There is no supported evidence for further deterministic row removal. This is a bounded "
      "documentation audit, not a claim that self-report or every latent demographic relationship "
      "can be independently verified.")

    page("15. Updated recommendations and limits")
    for r in recommendations:
        h(f"{r['target']}: {NAMES[r['model']]}")
        p(f"Observed mean nested BA {r['nested_mean_balanced_accuracy']:.4f}, fold SD "
          f"{r['nested_sd_balanced_accuracy']:.4f}. Full-cohort settings: {r['best_params']}. "
          "This refit has no new independent test score, and the family choice is exploratory.")
    p("The models address the within-survey classification question beyond a majority baseline, "
      "with substantial remaining error. Retain a simple logistic reference, consider moderate PCA "
      "for that reference when parsimony matters, and preserve the original no-PCA model for "
      "comparison. Two-component Broken Stick needs a Cannabis quality tradeoff. Ablation/PCA "
      "conclusions apply to logistic, not untested combinations with other families.")
    p("More observations may help some variance-limited models, especially Nicotine, but learning "
      "curves do not establish sufficiency or extrapolated gains. Independent, geographically "
      "relevant data are more urgent for broader claims than a modest internal score improvement. "
      "Default thresholds were kept fixed; Legalh's unequal prevalence can leave low User recall "
      "even when balanced accuracy improves. A separate train-only threshold study would be future work.")
    p("All additional findings remain exploratory: they were motivated by original full-sample results, "
      "use one convenience survey, and share source-supplied quantification except the explicit "
      "control. Family selection, self-report, recruitment dependence, ethnic imbalance and data "
      "from 2011-2012 limit impact. Same-survey country holdouts are not an independently recruited "
      "external validation. Potential use is survey research and study design, with no causal, "
      "clinical, addiction, future-consumption or individual high-stakes claim.")

    page("16. Reproducibility and sources")
    table(['Order','Commands'],[
        ['Original results','Existing scripts and notebooks 01-04 remain available. Historical original artifacts are unchanged or identically archived.'],
        ['Additional runs','python scripts/run_extensions.py; python scripts/run_inference.py'],
        ['Verify before conclusions','python scripts/check_extensions.py; python scripts/summarize_extensions.py'],
        ['Supporting notebooks','python scripts/execute_notebooks.py --group extension'],
        ['Build and final review','python scripts/build_report.py; python scripts/build_presentation.py; python scripts/final_review.py']],[.32,.68],8.8)
    p("Python 3.12; direct dependency pins and a complete installed-package lock are retained. "
      "configs/experiment.yaml preserves original labels, seeds, grids and validation, while "
      "configs/extensions.yaml freezes additional choices. New outputs use outputs/*/extensions/. "
      "Every split, inner search, model, selected feature, PCA dimension and conditional estimate "
      "is generated from code. Caches resume only matching completed fits and are audited. The "
      "extension manifest records current source/data/dependency hashes; historical hashes remain "
      "historical rather than being overwritten to pretend source code never changed.")
    for reference in [
        'Fehrman, E.; Egan, V.; Mirkes, E. (2019). Drug consumption, collected online in 2011-2012. University of Leicester. DOI 10.25392/leicester.data.c.4337687.v1. CC BY 4.0. Quantified: 7588409.v2; documentation: 7588412.v2; Original: 7588415.v1 (Leicester DOI namespace).',
        'Source DBDescription.pdf Chapters 1, 2, 4 and 5 define recruitment, full-survey quantification, original codes and quantified values. UCI is an alternative copy, not a second cohort: https://archive.ics.uci.edu/dataset/373/drug-consumption-quantified .',
        'E. Mirkes (2026), Data Mining, Lecture_4-3.pdf slide 36 of 74: normalised eigenvalue criteria. PS05 uses a strict condition variant, which does not change this dataset result.',
        'Scikit-learn nested CV: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html . API references: balanced_accuracy_score, mutual_info_classif, LogisticRegression, SVC, RandomForestClassifier.',
        'SciPy Mann-Whitney: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html ; fixed-margin random tables: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.random_table.html .',
        'Statsmodels GLM: https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.html ; multiple correction: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html . Software references checked 13 December 2026.']:
        p(reference,True)

    page('Appendix A1. Shared demographic distributions')
    p('Underlying input distributions are the same for all targets. These preserved source-label plots also show the original two candidate yearly rates. The updated three-target rates are generated in extensions/eda_category_rates.csv.',True)
    for name in ['eda_age','eda_gender','eda_education']:fig(name,180,False);story.append(Spacer(1,10))
    page('Appendix A2. Geography, ethnicity and scores')
    for name in ['eda_country','eda_ethnicity','eda_score_distributions']:fig(name,190,False);story.append(Spacer(1,10))
    page('Appendix A3. Psychological class relationships')
    fig('eda_cannabis_scores',380,False);fig('eda_score_correlations',240,False)
    page('Appendix B. Preserved original Cannabis analyses')
    table(['Original attribute','Nested mean BA','Fold SD'],[[r.attribute,f'{r.mean_balanced_accuracy:.4f}',f'{r.sd_balanced_accuracy:.4f}'] for r in original['singles'].itertuples()],[.46,.30,.24],8.7)
    p('All 12 standalone fits use the same logistic family, original grouping of encoded columns, 5/3 nested procedure and alpha grid. Near-baseline scores do not exclude nonlinear or interaction information.',True)
    p('Original pooled logistic errors remain TN=727, FP=159, FN=189 and TP=810; User recall 0.8108, Non-user recall 0.8205, precision 0.8359, F1 0.8232. Original subgroup diagnostics (UK 0.7204, USA 0.5840) used pooled out-of-fold predictions. They differ from newly trained within-country models and must not be interchanged.',True)
    p('The complete original 18-page report, 21-slide deck, speaker notes and review remain in reports/original_cannabis/ and presentation/original_cannabis/. Original result tables, figures, models and config have preserved hashes. The extension exactly reproduces original primary Cannabis predictions.',True)
    page('Appendix B2. Descriptive PCA eigenvalues')
    p('Historical descriptive correlation PCA: 36 encoded inputs, full-sample ddof=1 scaling, three dummy-dependency zero directions. Course dimensions 15/2/25. These full-sample values never select classifier dimensions.',True)
    table(['PC','Eigenvalue','Variance %','Cumulative %','BS %'],
          [[r.component,f'{r.eigenvalue:.6f}',f'{100*r.explained_fraction:.3f}',f'{100*r.cumulative_fraction:.3f}',f'{100*r.broken_stick_fraction:.3f}'] for r in original['eigenvalues'].itertuples()],[.09,.25,.22,.24,.20],8)
    page('Appendix C. All primary geographic transfers')
    table(['Target','Family','Direction','BA','User recall','Non-user recall'],
          [[r.target,r.model,f'{r.source} to {r.destination}',f'{r.balanced_accuracy:.4f}',f'{r.user_recall:.4f}',f'{r.nonuser_recall:.4f}'] for r in e['transfer_summary'].itertuples()],[.17,.15,.23,.15,.15,.15],8)
    p('All exclude Country. Hyperparameter selection uses source respondents only. Conditional test intervals and within-country results remain in generated evidence; there is no independent external survey.',True)
    for target in targets:
        page(f'Appendix D. Attribute inference - {target}')
        univ=e['attribute_inference'].query('target == @target and analysis == "univariate"').set_index('attribute')
        adjusted=e['attribute_inference'].query('target == @target and analysis == "multivariable"').set_index('attribute')
        rows=[]
        for attr in INPUT_COLS:
            r=univ.loc[attr];rows.append([attr,'V' if r.effect_name=='Cramers_V' else 'RBC',f'{r.effect:.3f}',
                f'[{r.ci_lower:.3f}, {r.ci_upper:.3f}]',q(r.p_value),q(r.p_holm_72),q(adjusted.loc[attr,'p_holm_72'])])
        table(['Attribute','Effect','Estimate','Pointwise 95% CI','Raw p','Univariate Holm','Adjusted Holm'],rows,[.19,.08,.11,.24,.12,.13,.13],7.8)
        p('RBC is rank-biserial, positive for greater User ranks/scores. V is non-directional Cramer\'s V. Raw p belongs to the univariate test. Both Holm columns use the joint 72-test family. Adjusted tests are joint HC0 Wald tests for the separate grouped design. The two analyses test different nulls and representations.',True)
        p('Effect intervals use 1,999 class-stratified bootstrap draws; nominal p-values use 19,999 conditional fixed-margin null draws. Pointwise intervals are not Holm-adjusted simultaneous intervals, and none estimates unknown recruitment-cluster/population uncertainty.',True)
        page(f'Appendix E. Logistic inference ORs - {target}')
        terms=e['logistic_inference_coefficients'].query('target == @target')
        table(['Term','OR','Pointwise robust 95% CI','Raw p','Coefficient Holm'],
              [[r.term,f'{r.odds_ratio:.3f}',f'[{r.or_ci_lower:.3f}, {r.or_ci_upper:.3f}]',q(r.p_value),q(r.p_holm_coefficients) if pd.notna(r.p_holm_coefficients) else 'excluded'] for r in terms.itertuples()],[.40,.10,.24,.12,.14],7.8)
        p('Unpenalised grouped binomial GLM, HC0 covariance; psychological ORs per sample SD. Ordered threshold ORs describe a single grouped boundary crossing with other covariates fixed. References are Female, UK, White and lowest age/education groups. The separate coefficient Holm family has 51 non-intercept tests across all targets. These associations do not establish causes.',True)
        page(f'Appendix F. Selected nested settings - {target}')
        rows=[]
        for model in ['logistic','svm','forest']:
            folds=pd.read_csv(TABLES/f'{target}__{model}__all_folds.csv')
            for r in folds.itertuples():
                settings=', '.join(f'{k.replace("classifier__","")}={v}' for k,v in json.loads(r.best_params).items())
                rows.append([model,r.fold,settings,f'{r.balanced_accuracy:.4f}'])
        table(['Family','Outer fold','Inner-selected settings','Outer BA'],rows,[.18,.12,.54,.16],8.2)
        p('These are settings chosen on each outer training set by three-fold inner tuning. No inner score appears as generalisation quality. Full traces for all 107 nested runs remain in generated evidence. Final full-cohort settings are recorded separately and have no new test score.',True)
    if writer is not None:
        return writer.finish()
    def footer(canvas,doc):
        canvas.setStrokeColor(TEAL);canvas.line(48,38,A4[0]-48,38)
        canvas.setFillColor(GRAY);canvas.setFont('Helvetica',8)
        canvas.drawString(48,25,'IDA - yearly drug-use classification - exploratory survey evidence')
        canvas.drawRightString(A4[0]-48,25,str(doc.page))
    out=PROJECT_ROOT/'reports/ida_final_report.pdf'
    doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=42,bottomMargin=50,
                          title='Past-year drug use: multi-substance IDA report',author='IDA project team')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return out
