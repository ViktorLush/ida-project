#!/usr/bin/env python3
"""Build the Stage 11 PDF from the same saved evidence used by the slides."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, PageBreak, Spacer
from src.config import PROJECT_ROOT
from src.reporting import (load_evidence,styles,paragraph,evidence_table,figure,
                           NAVY,TEAL,GRAY,NAMES)


def build_report():
    """Produce an auditable research report with full methodological caveats."""
    e=load_evidence(); s=styles(); story=[]
    width=A4[0]-96
    out=PROJECT_ROOT/"reports/ida_final_report.pdf"
    def p(text,small=False): story.append(paragraph(text,s["SmallNote" if small else "Body"]))
    def h(text): story.append(paragraph(text,s["SubIDA"]))
    def page(title):
        if story: story.append(PageBreak())
        story.append(paragraph(title,s["HeadingIDA"]))
    def table(headers,rows,fractions,font=9):
        story.append(evidence_table(headers,rows,[width*f for f in fractions],font))
        story.append(Spacer(1,10))
    def fig(name,height=300): story.append(figure(name,width,height))
    r=e["recommendation"]; best=e["best"]; sens=e["sensitivity"]

    story.append(paragraph("Past-year Cannabis use",s["TitleIDA"]))
    p("Binary classification from demographics and personality traits",False)
    p("Introduction to Data Analysis - final project - 12 December 2026",True)
    p("Dataset: Drug Consumption, online survey collected in 2011-2012. "
      "Source: Fehrman, Egan and Mirkes (2019), University of Leicester Figshare, CC BY 4.0.",True)
    h("Research question")
    p("How well can twelve demographic and psychological questionnaire attributes distinguish "
      "respondents reporting Cannabis use in the past year from those reporting no use in that period?")
    table(["Class","Source recency codes","Meaning"],[["User (1)","CL3, CL4, CL5, CL6","Reported use during the last year"],
          ["Non-user (0)","CL0, CL1, CL2","No reported use during the last year"]],[.17,.32,.51])
    p("CL0 is never use, CL1 more than ten years ago, CL2 within ten years but outside the last year, "
      "and CL3-CL6 within the last year, month, week and day. The published Fehrman CL0-CL1 / CL2-CL6 "
      "split answers a different question and is not used. Semeron is a fictitious control, never a target.")
    h("Motivation and measured outcome")
    p("This experiment tests whether existing survey attributes contain useful predictive associations. "
      "It can support exploratory questionnaire research and inform which measurements deserve attention "
      "in a future independently validated study. It does not measure savings or behaviour change.")
    p(f"Cannabis was selected after EDA: {r['n_user']:,} Users and {r['n_nonuser']:,} Non-users. "
      f"The leading family, L2 logistic regression, achieved {best.mean_balanced_accuracy:.4f} mean "
      f"outer balanced accuracy (fold SD {best.sd_balanced_accuracy:.4f}) versus 0.5000 for the "
      "majority baseline. Forest and SVC estimates were close. These are internal survey estimates "
      "after exploratory choices, not external confirmation.")
    h("Interpretation")
    p("The target is reported past-year consumption, not future use, addiction or a clinical diagnosis. "
      "Snowball recruitment, self-report, demographic imbalance and large geographic differences "
      "limit transfer. Associations do not establish causes or justify individual high-stakes decisions.")

    page("1. Dataset and preparation")
    p("One row is one released survey respondent. The instructor-listed Figshare quantified file is "
      "the analysis source; Original.csv and DBDescription.pdf verify the mapping and category tables. "
      "All three files retain their published MD5 checksums and remain unchanged in data/raw/.")
    c=e["checks"]
    table(["Executed check","Result"],[["Schema",f"{c['n_rows']:,} rows, {c['n_cols']} columns: ID, 12 inputs, 19 responses"],
          ["Missing values",str(c['missing_total'])],["Duplicate IDs / predictor profiles",f"{c['duplicate_ids']} / {c['duplicate_predictor_rows']}"],
          ["Duplicate full non-ID records",str(c['duplicate_feature_rows'])],
          ["Category and response counts","All match the source code tables"],
          ["Unused IDs","294, 299 and 742 are absent; no rows manufactured"]],[.40,.60])
    table(["Inputs","Representation and reason"],[
        ["Age, Education","5 and 8 cumulative thresholds preserve documented order. Each boundary can have its own effect; original quantified gaps are not distances."],
        ["Gender, Country, Ethnicity","2, 7 and 7 one-hot indicators. Nominal categories have no numeric order; full coding keeps symmetric category representation."],
        ["Nscore, Escore, Oscore, Ascore, Cscore, Impulsivity, SS","Seven quantified scores, centred/scaled in each training fold for comparable regularisation and distances."],
        ["Excluded predictors","ID is reference-only. All 19 substance responses are excluded to preserve the demographic/personality research question."]],[.36,.64],8.8)
    p("Figshare Impulsivity is the canonical name; UCI Impulsive is centrally aliased. The representation "
      "contains 36 encoded columns. Ordered boundaries count equally for distance models, an explicit "
      "rank convention rather than an estimate of years. No feature engineering was needed: the original "
      "attributes cover the question. No imputation was needed because checks confirmed completeness.")
    p("Retain all 1,885 released respondents. Eight still endorse Semeron, but endorsement alone does not "
      "establish which records are invalid. The collection had already removed 166 inattentive cases, "
      "including nine endorsers. A predeclared exclusion sensitivity repeats the preferred model. Legitimate "
      "score extremes and rare demographic categories remain, with regularisation and cautious interpretation.")

    page("2. Exploratory analysis and target choice")
    p("Matplotlib and Seaborn explore all input distributions, class balance, class-conditional scores, "
      "demographic yearly rates and score correlations. The substance remained open until this stage.")
    candidate=e["balance"].query('substance in ["Cannabis","Nicotine"]')
    table(["Candidate","Non-users","Users","Yearly User %"],
          [[x.substance,x.n_nonuser,x.n_user,f"{x.user_rate*100:.2f}"] for x in candidate.itertuples()],[.31,.23,.20,.26])
    p("Select Cannabis because it is closest to balanced and provides interpretable demographic and "
      "personality associations to study. Nicotine was plausible, but slightly less balanced. Alcohol, "
      "caffeine and chocolate have very few Non-users; rarer substances offer fewer Users. No model "
      "performance informed target selection. Every later result uses the locked yearly Cannabis label.")
    rates=e["rates"].query('target == "Cannabis"')
    rows=[]
    for x in rates[rates.attribute.isin(["Age","Country"])].itertuples():
        rows.append([x.attribute,x.category,x.n,x.n_user,f"{x.user_rate*100:.2f}"])
    table(["Attribute","Category","n","Users","User %"],rows,[.15,.36,.15,.15,.19],8.7)
    p("Country and age show strong unadjusted associations. UK/USA differences may reflect recruitment "
      "and composition as well as context; these are not national prevalences. The 65+ age group has "
      "only 18 respondents, New Zealand five, and Mixed-Black/Asian ethnicity three. Small-group estimates "
      "have wide uncertainty and do not support population or fairness claims.")

    page("3. Input distributions and implications")
    effects=e["effects"].query('target == "Cannabis"')
    table(["Score","Non-user mean","User mean","Standardised mean difference"],
          [[x.attribute,f"{x.nonuser_mean:.3f}",f"{x.user_mean:.3f}",f"{x.standardized_mean_difference:.3f}"] for x in effects.itertuples()],[.22,.25,.23,.30],9)
    p("Users show higher SS, openness and impulsivity, and lower conscientiousness, with substantial "
      "class overlap. Escore differs little. These are unadjusted descriptions rather than adjusted "
      "importance or causal effects. SS and Impulsivity correlate at about 0.62, so standalone information "
      "may overlap. The figure below shows the distribution of every psychological input.")
    fig("eda_score_distributions",315)
    p("Do not delete valid score extremes or merge sparse ethnic groups based on target rates. "
      "Keep the declared representation. Regularised additive, nonlinear kernel and tree models test "
      "different decision boundaries. Appendix A contains every demographic distribution and further "
      "class-conditional/correlation plots. Wilson intervals there are descriptive, not representative "
      "population intervals.",True)

    page("4. PCA and linear dimensionality")
    p("For descriptive PCA only, centre and scale every one of the 36 encoded columns by sample SD "
      "(ddof=1). Diagonalise Z'Z/(n-1), so trace is 36 and average eigenvalue is one. Full one-hot "
      "dependencies create three zero eigenvalues; positive numerical rank is 33. Rare indicators "
      "receive unit variance and multi-column attributes more weight, so dimensions depend on representation.")
    pc=e["pca"]
    table(["Criterion","Convention","Dimension"],[
        ["Kaiser","lambda_j > 1, strict",pc['kaiser']],
        ["Broken Stick","Leading consecutive variance fractions >= (1/36) sum(i=j..36) 1/i, stop at first <",pc['broken_stick']],
        ["Condition, c=10","Largest retained k with lambda_1/lambda_k <= 10; positive eigenvalues only",pc['condition_covariance']]],[.24,.60,.16],9)
    fig("pca_scree",210)
    p("The first eigenvalues are 4.492330, 3.543204 and 2.055069. The first 2, 15 and 25 components "
      "explain 22.32%, 71.28% and 93.09% of encoded variance, respectively. All eigenvalues and "
      "expectations appear in Appendix B and saved tables.")
    h("Conventions verified against the course lecture")
    p("Lecture_4-3.pdf slide 36 of 74 normalises eigenvalues to sum one and retains lambda_i >= lambda_1/10. "
      "Normalisation leaves this ratio unchanged, confirming dimension 25. PS05 uses strict >, which also "
      "gives 25 here. Broken Stick stops at the first fraction strictly below expectation, retaining equality. "
      "A centred-data singular-value convention, sqrt(lambda_1/lambda_k) <= 10, instead gives "
      f"{pc['condition_singular_alternative']}; this is not the course rule. Counting every Broken Stick crossing, "
      f"including later ones after the first failure, would give {pc['broken_stick_total_crossings']}. "
      "These alternatives are computed, not treated as equivalent. The main conventions are declared "
      "in config and tests. The 26th eigenvalue 0.448311 is below the inclusive 0.449233 condition cutoff.")
    p("This target-free full-sample PCA is descriptive. No PCA, scales, eigenvectors or dimensions "
      "from this calculation enter classifier validation. The optional PCA classification comparison "
      "is omitted; heuristic variance criteria do not identify an optimal predictive dimension.")

    page("5. Evaluation methodology")
    h("One quality measure: balanced accuracy")
    p("Balanced accuracy is (User recall + Non-user recall)/2. A false user assigns recent use to "
      "a respondent reporting none; a false non-user misses reported recent use. For this research "
      "question there is no evidence for unequal costs, so weight both classes equally. Cannabis is "
      "53/47 balanced, and the majority baseline has balanced accuracy 0.5 despite 53% raw accuracy. "
      "Every inner search and model ranking uses this measure. Other metrics diagnose errors only.")
    h("One nested stratified protocol")
    table(["Step","Frozen procedure and reason"],[
        ["Outer evaluation","5 shuffled stratified folds, seed 42. Each row is held out once; each test has 377 respondents. Preserve the observed class mixture."],
        ["Inner tuning","3 shuffled stratified folds, seed 43, within each outer training set of 1,508. Select settings by inner balanced accuracy."],
        ["Refit and predict","Refit the chosen pipeline on the outer training side. Predict only its untouched test. Never tune a threshold on outer errors."],
        ["Comparison","All 12 one-attribute and all full-input models use identical primary outer/inner memberships. Persist IDs and labels in split manifests."],
        ["Summary","Mean and sample SD of 5 outer balanced accuracies; pooled held-out confusion counts. Fold SD is not a population confidence interval."]],[.23,.77],9.5)
    h("Leakage prevention")
    p("Pipeline scaling and every hyperparameter choice are fitted only to the training side of the "
      "relevant split. Demographic dictionaries are fixed source metadata, not frequencies estimated "
      "on test rows. The supplied psychological quantification is treated as part of the released "
      "measurement representation; its original full-collection transformation is not relearned here. "
      "No ID or other drug response is a predictor. No resampling or class weights were justified.")
    h("What this estimate covers")
    p("A held-out respondent from the same survey mixture. There is one online snowball sample, no "
      "reliable recruitment-group IDs, no temporal split variable and no external cohort. Unknown "
      "recruitment dependence may remain. Full-sample EDA and target choice preceded CV as required "
      "by the project, so nested CV does not independently confirm the whole discovery process. "
      "Comparing families also adds selection optimism; small differences are descriptive.")

    page("6. One original attribute at a time")
    p("Use L2 logistic regression for every original attribute, grouping all its encoded columns "
      "together. Tune alpha over [100, 10, 1, 0.1] under the identical nested protocol. For continuous "
      "scores this tests a linear log-odds association, so weak performance does not exclude nonlinear "
      "or interaction information. These are standalone comparisons, not adjusted importance.")
    table(["Original attribute","Mean outer balanced accuracy","Fold SD"],
          [[x.attribute,f"{x.mean_balanced_accuracy:.4f}",f"{x.sd_balanced_accuracy:.4f}"] for x in e['singles'].itertuples()],[.40,.38,.22])
    fig("single_attribute_comparison",235)
    p("Country, SS and Age lead. Geographic composition can be predictive without transferring to a "
      "new survey. Escore, Nscore and Ethnicity are near the baseline under this classifier. Keep all "
      "twelve attributes in full models; this exploratory ranking does not justify feature deletion.",True)

    page("7. Classifiers and hyperparameter search")
    table(["Method","Reason and search space"],[
        ["Majority baseline","Predict the most frequent training class. No tuning. Demonstrates value beyond prevalence."],
        ["L2 logistic regression","Additive reference with shrinkage for rare levels and correlated scores. alpha = [100, 10, 1, 0.1], l1_ratio=0, lbfgs, max_iter=2000."],
        ["RBF SVC","Smooth nonlinear boundaries and interactions may describe overlapping score distributions. C = [0.1, 1, 10], gamma = [scale, 0.03, 0.1]."],
        ["Random forest","Threshold effects and interactions need not be additive. 200 trees, seed 42. max_depth = [4, unlimited], min_samples_leaf = [2, 10], max_features = [0.5, 1.0]."]],[.28,.72],9.7)
    p("All three families use all twelve original inputs and the same encoding. L2 shrinkage stabilises "
      "redundant dummy columns; an unpenalised fit is unnecessary. In scikit-learn 1.10, alpha is inverse "
      "C. The logarithmic range spans strong through weak shrinkage and matches the one-attribute search.")
    p("For SVC, C controls margin violations and gamma controls locality. Two fixed gamma values test "
      "smoother and more local patterns among 36 coordinates, while scale derives its value from "
      "training data. Score scaling is inside the pipeline. Equal ordinal boundary distances are "
      "a modelling convention, not a claim about source code gaps.")
    p("For forests, shallow depth and larger leaves constrain variance with fewer than 2,000 observations. "
      "Unlimited depth and smaller leaves allow richer effects. Feature subsampling decorrelates trees. "
      "A fixed 200 trees limits Monte Carlo variability without another search axis. Score scaling "
      "is unnecessary for tree splits but keeps a common interface and preserves feature ordering.")
    p("Exhaustive inner grids contain 4 logistic, 9 SVC and 8 forest candidates, each evaluated on 3 "
      "inner folds per outer split. Searches, preprocessing and refits stay inside outer training. "
      "No grids expanded after test scores. Default estimator thresholds and no class weights apply "
      "throughout. Inner search scores are stored separately and never reported as prediction quality.")
    p("Selected hyperparameters differ across outer folds because training samples differ. Appendix C "
      "reports every selected setting and its corresponding held-out score. A separate final full-cohort "
      "refit chooses settings for the research artefact and does not create another test estimate.")

    page("8. Model comparison and held-out errors")
    table(["Family","Mean BA","Fold SD","Pooled accuracy"],
          [[NAMES[x.experiment],f"{x.mean_balanced_accuracy:.4f}",f"{x.sd_balanced_accuracy:.4f}",f"{x.pooled_accuracy:.4f}"] for x in e['models'].itertuples()],[.37,.21,.21,.21])
    fig("model_comparison",205)
    p("All fitted methods improve substantially over the baseline. Logistic regression leads by only "
      "0.0034 over forest, so superiority is not established. Fold SD describes split variability "
      "and overlapping training sets do not support a simple independent-fold significance test.")
    table(["True yearly class","Predicted Non-user","Predicted User"],
          [["Non-user",int(best.pooled_tn),int(best.pooled_fp)],
           ["User",int(best.pooled_fn),int(best.pooled_tp)]],[.40,.30,.30])
    p(f"Logistic User recall {best.pooled_user_recall:.4f}, Non-user recall {best.pooled_nonuser_recall:.4f}, "
      f"User precision {best.pooled_user_precision:.4f}, User F1 {best.pooled_user_f1:.4f}. "
      f"There are {int(best.pooled_fp)} false users and {int(best.pooled_fn)} false non-users, "
      "348 errors in total. The primary 0.8157 is the mean of outer scores; pooled balanced accuracy "
      "is 0.815676 and differs slightly because fold class counts differ. No threshold was changed.")

    page("9. Error structure and informative inputs")
    groups=e['groups'].query('attribute == "Country" and category in ["UK","USA"]')
    table(["Country","n","User recall","Non-user recall","Within-group BA"],
          [[x.category,x.n,f"{x.user_recall:.4f}",f"{x.nonuser_recall:.4f}",f"{x.balanced_accuracy:.4f}"] for x in groups.itertuples()],[.17,.13,.23,.24,.23])
    p("The aggregate score hides much weaker class separation within countries. The model can exploit "
      "the UK/USA prevalence contrast while missing many UK Users and USA Non-users. This is a "
      "within-country diagnostic, not validation on an unseen country. User recall is 0.9683 at ages "
      "18-24 but 0.4267 at 45-54. Tiny groups do not support stable conclusions: the perfect 65+ "
      "result has only one User, and one ethnicity group has no Non-users so its BA is undefined.")
    fig("permutation_importance",270)
    p("Permute one original input on each outer test fold, allowing the pipeline to regenerate all "
      "its encoded columns together. Five repeats per fold use seed 42+fold; bars show average BA "
      "decrease and SD of five fold means. Country, Age, Oscore and SS lead this conditional "
      "predictive diagnostic. Impulsivity's useful standalone signal can overlap with SS and other "
      "inputs, explaining a near-zero conditional drop.")
    p("Small negative drops can reflect noise or redundancy. Permutation can create uncommon "
      "combinations of correlated attributes. These model-dependent associations do not measure "
      "causal effects or certify that any input is irrelevant.")

    page("10. Sensitivity, recommendation and impact")
    table(["Cohort","n","Users / Non-users","Mean BA","Fold SD"],[
        ["Primary: retain released rows",r['n_rows'],f"{r['n_user']} / {r['n_nonuser']}",f"{best.mean_balanced_accuracy:.4f}",f"{best.sd_balanced_accuracy:.4f}"],
        ["Exclude 8 Semeron endorsers",sens['n_rows'],f"{sens['n_user']} / {sens['n_rows']-sens['n_user']}",f"{sens['mean_balanced_accuracy']:.4f}",f"{sens['sd_balanced_accuracy']:.4f}"]],[.34,.10,.24,.11,.21],8.7)
    p("The predeclared exclusion check repeats the same nested procedure on a different cohort, with "
      "necessarily different memberships. The similar aggregate estimate supports stability to this "
      "one cleaning decision. It is not a paired test or proof of response validity. Primary rows remain unchanged.")
    h("Preferred research model")
    p("Recommend L2 logistic regression as a simple reference: its observed mean is highest, it has an "
      "additive form, and richer families give close estimates. The small lead does not establish a "
      "universally best method. Country, Age, openness and sensation seeking are informative in its "
      "held-out diagnostics, with geography especially limiting transfer.")
    p(f"Three-fold selection on the full cohort chooses alpha={r['best_params']['classifier__alpha']:.1f} "
      "(equivalent C=0.1), L2, lbfgs, max_iter=2000, default probability threshold 0.5. This research "
      "refit is saved locally. Its quoted 0.8157 quality is the earlier nested family estimate; the "
      "refit itself has no new independent test score.")
    h("Does the model address the problem?")
    p("Yes, it demonstrates useful within-survey classification beyond prevalence, while making about "
      "18.5% errors. It supports study of survey associations and planning a future questionnaire "
      "study. It does not demonstrate a causal mechanism, reduced costs or behaviour change.")
    h("Limits and plausible impact")
    p("Self-report can be wrong. Recruitment was online and snowball-based, with strong geographic and "
      "ethnic imbalance. Social dependence may remain, the measurements are source-quantified, and "
      "the survey dates to 2011-2012. Full-sample exploration and later family choice add selection "
      "optimism. Aggregate quality conceals subgroup errors. A new representative cohort and a "
      "prespecified external test are needed before broader use. No individual clinical, high-stakes "
      "or future-use claim follows. The PCA condition convention is verified against the course lecture.")

    page("11. Reproducibility and references")
    p("Python 3.12 is recommended. requirements.txt pins direct dependencies and requirements.lock.txt "
      "records the executed environment. Config centralises the seed, paths, yearly label, cohort "
      "rule, PCA conventions, nested protocol and search grids. Split manifests persist every "
      "outer/inner membership by ID, and run_manifest.json records settings, versions and file hashes.")
    table(["Order","Command"],[["Verify","python scripts/download_data.py; python scripts/check_data.py; python -m unittest discover -s tests"],
        ["Describe","python scripts/run_eda.py; python scripts/run_pca.py"],
        ["Evaluate","python scripts/run_single_attribute.py; python scripts/run_experiments.py"],
        ["Interpret / refit","python scripts/analyze_errors.py; python scripts/fit_recommended.py"],
        ["Build","python scripts/build_report.py; python scripts/build_presentation.py"],
        ["Review","python scripts/final_review.py"]],[.25,.75],8.7)
    p("Notebooks 01-04 import shared computation and run top-to-bottom. Derived tables, figures, "
      "split manifests and fitted models are generated locally and ignored by Git except the "
      "pre-existing yearly counts table. Raw data are never committed. No remote repository or "
      "submission was published. README records commands and verified findings.")
    h("Sources")
    for ref in [
        "Fehrman, E.; Egan, V.; Mirkes, E. (2019). Drug consumption, collected online in 2011-2012. University of Leicester. DOI: 10.25392/leicester.data.c.4337687.v1. CC BY 4.0.",
        "Quantified.csv: DOI 10.25392/leicester.data.7588409.v2. DBDescription.pdf: DOI 10.25392/leicester.data.7588412.v2. Original.csv: DOI 10.25392/leicester.data.7588415.v1. Source PDF Chapters 1, 2 and 5 define collection, quantification and codes.",
        "UCI alternative source: https://archive.ics.uci.edu/dataset/373/drug-consumption-quantified. Primary files here come from Figshare, not a mixture of sources.",
        "Scikit-learn 1.10 documentation: balanced_accuracy_score; nested versus non-nested cross-validation example; OneHotEncoder; LogisticRegression. https://scikit-learn.org/stable/ . Accessed 12 December 2026. Exact page links are in the stage notes.",
        "E. Mirkes (2026), Data Mining, Lecture_4-3.pdf, slide 36 of 74: normalised eigenvalue condition lambda_i >= lambda_1/10 and leading Broken Stick rule. PS05_student.ipynb uses the strict condition variant. The instructor yearly label and grading requirements are transcribed in AGENTS.md."]:
        p(ref,True)
    p("Appendices give the full input EDA, eigenvalues and selected fold settings. Supporting stage "
      "notes document every decision in order. All quoted experiment metrics originate from saved "
      "held-out results rather than hand-edited tables.")

    for title,names in [
        ("Appendix A1. Demographic distributions",["eda_age","eda_gender","eda_education"]),
        ("Appendix A2. Geography and ethnicity",["eda_country","eda_ethnicity"]),
        ("Appendix A3. Psychological class relationships",["eda_cannabis_scores"]),
        ("Appendix A4. Score relationships and class balance",["eda_score_correlations","eda_class_balance"])]:
        page(title)
        p("All inputs are shown using source category labels or quantified psychological measurements. "
          "Candidate demographic rates use the same yearly definition for Cannabis and nicotine. "
          "Intervals describe binomial sampling variability within this survey, not population representativeness.",True)
        maxh=560/len(names)
        for name in names:
            fig(name,maxh)
            story.append(Spacer(1,12))
    page("Appendix B. Complete PCA eigenvalues")
    p("Correlation PCA of 36 standardised encoded inputs, ddof=1. BS denotes the per-component "
      "Broken Stick expectation; the main rule retains the leading consecutive exceedances only.",True)
    table(["PC","Eigenvalue","Variance %","Cumulative %","BS %"],
          [[x.component,f"{x.eigenvalue:.6f}",f"{100*x.explained_fraction:.3f}",f"{100*x.cumulative_fraction:.3f}",f"{100*x.broken_stick_fraction:.3f}"] for x in e['eigenvalues'].itertuples()],[.10,.25,.22,.23,.20],8)

    page("Appendix C. Selected outer-fold settings")
    p("Each row reports settings selected only in that fold's inner training search and quality "
      "on its outer test. No inner score appears as a quality estimate. Forests always have 200 trees.",True)
    rows=[]
    for name in ['logistic','svm','forest']:
        import pandas as pd
        for x in pd.read_csv(PROJECT_ROOT/f'outputs/tables/{name}_folds.csv').itertuples():
            params=', '.join(f"{k.replace('classifier__','')}={v}" for k,v in json.loads(x.best_params).items())
            rows.append([NAMES[name],x.fold,params,f"{x.balanced_accuracy:.4f}"])
    table(["Family","Fold","Selected settings","Outer BA"],rows,[.24,.09,.51,.16],8.4)
    p("Logistic full-cohort refit selects alpha=10.0. Outer estimates above evaluate tuned training "
      "procedures, not this exact all-row fitted object. Full inner search traces and held-out "
      "predictions remain available in the generated evidence tables.")

    def footer(canvas,doc):
        canvas.setStrokeColor(TEAL); canvas.setLineWidth(.5)
        canvas.line(48,38,A4[0]-48,38)
        canvas.setFillColor(GRAY); canvas.setFont('Helvetica',8)
        canvas.drawString(48,25,"IDA - past-year Cannabis classification - survey associations")
        canvas.drawRightString(A4[0]-48,25,str(doc.page))
    doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=48,rightMargin=48,
                         topMargin=42,bottomMargin=50,title="Past-year Cannabis use: IDA final report",
                         author="IDA project team")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return out

if __name__ == '__main__':
    if (PROJECT_ROOT/'reports/ida_final_report.tex').exists():
        from scripts.build_latex import compile_document
        compile_document('report')
    elif (PROJECT_ROOT/'outputs/tables/extensions/experiment_verification.json').exists():
        from src.extension_reporting import build_extension_report
        print(build_extension_report())
    else:
        print(build_report())
