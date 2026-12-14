"""Exploratory attribute tests and separate multivariable logistic inference."""
from __future__ import annotations
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, random_table
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.config import load_config
from src.data import (INPUT_COLS, DEMOGRAPHIC_COLS, NOMINAL_CATEGORICAL_COLS,
                      ORDERED_CATEGORICAL_COLS, PSYCHOLOGICAL_COLS,
                      DEMOGRAPHIC_CODE_MAPS, load_quantified, decode_demographic)
from src.preprocessing import analysis_frame, yearly_user_flag, OrderedThresholdEncoder
from src.extension_config import TABLES, extension_config, ensure_directories


def rank_biserial_from_counts(user, nonuser):
    """Probability-of-superiority effect, with half credit for tied scores."""
    user = np.asarray(user); nonuser = np.asarray(nonuser)
    less = np.cumsum(nonuser,axis=-1)-nonuser
    u = np.sum(user*(less+.5*nonuser),axis=-1)
    return 2*u/(user.sum(axis=-1)*nonuser.sum(axis=-1))-1


def cramers_v(tables):
    """Cramer's V for K-by-2 tables, safely ignoring bootstrap-empty rows."""
    tables = np.asarray(tables,dtype=float)
    n = tables.sum(axis=(-2,-1))
    expected = tables.sum(axis=-1,keepdims=True)*tables.sum(axis=-2,keepdims=True)/n[...,None,None]
    terms = np.divide((tables-expected)**2,expected,out=np.zeros_like(expected),where=expected>0)
    return np.sqrt(np.sum(terms,axis=(-2,-1))/n)


def univariate_test(values, y, nominal, seed):
    """Return a two-sided test and class-stratified pointwise bootstrap effect CI."""
    cfg = extension_config()["inference"]
    levels,code = np.unique(values,return_inverse=True)
    user = np.bincount(code[y==1],minlength=len(levels))
    nonuser = np.bincount(code[y==0],minlength=len(levels))
    boot_rng = np.random.default_rng(seed+10000)
    b_user = boot_rng.multinomial(int(user.sum()),user/user.sum(),size=cfg["bootstrap_repeats"])
    b_nonuser = boot_rng.multinomial(int(nonuser.sum()),nonuser/nonuser.sum(),size=cfg["bootstrap_repeats"])
    if nominal:
        observed = np.column_stack([nonuser,user])
        expected = observed.sum(axis=1,keepdims=True)*observed.sum(axis=0,keepdims=True)/observed.sum()
        statistic = float(np.sum((observed-expected)**2/expected))
        null = random_table.rvs(observed.sum(axis=1),observed.sum(axis=0),
                                size=cfg["nominal_null_draws"],random_state=np.random.default_rng(seed))
        null_statistics = ((null-expected)**2/expected).sum(axis=(1,2))
        pvalue = (1+np.sum(null_statistics >= statistic-1e-12))/(1+len(null))
        effect = float(cramers_v(observed))
        boot = cramers_v(np.stack([b_nonuser,b_user],axis=-1))
        test = "conditional fixed-margin Monte Carlo Pearson independence"
        effect_name = "Cramers_V"
    else:
        test_result = mannwhitneyu(values[y==1],values[y==0],alternative="two-sided",method="asymptotic")
        statistic,pvalue = float(test_result.statistic),float(test_result.pvalue)
        effect = float(rank_biserial_from_counts(user,nonuser))
        boot = rank_biserial_from_counts(b_user,b_nonuser)
        test = "two-sided tie-corrected Mann-Whitney"
        effect_name = "rank_biserial_User_minus_Nonuser"
    lower,upper = np.quantile(boot,[.025,.975])
    return dict(test=test,statistic=statistic,p_value=float(pvalue),effect_name=effect_name,
                effect=effect,ci_lower=float(lower),ci_upper=float(upper),
                interval="pointwise 95% class-stratified participant bootstrap",
                null_draws=cfg["nominal_null_draws"] if nominal else 0,
                bootstrap_draws=cfg["bootstrap_repeats"])


def inference_design(frame, coarse=True):
    """Construct full-rank reference coding, distinct from predictive regularisation.

    Coarsening is fixed without looking at outcomes. Its block tests apply to
    these grouped contrasts, not every original within-group category contrast.
    """
    data = {"Intercept": np.ones(len(frame))}; blocks = {}; metadata = {}
    labels = {c:decode_demographic(frame[c],c) for c in DEMOGRAPHIC_COLS}
    if coarse:
        age_map = {"18-24":0,"25-34":1,"35-44":2,"45-54":3,"55-64":3,"65+":3}
        edu_labels = list(DEMOGRAPHIC_CODE_MAPS["Education"].values())
        edu_map = {label:(0 if i<4 else 1 if i==4 else 2 if i==5 else 3) for i,label in enumerate(edu_labels)}
        for col,mapping,names in [("Age",age_map,["25+","35+","45+"]),
                                   ("Education",edu_map,["some_college+","certificate+","degree+"])]:
            ranks = labels[col].map(mapping).to_numpy()
            blocks[col] = []
            for boundary,name in enumerate(names,1):
                term = f"{col}_ge_{name}"
                data[term] = (ranks>=boundary).astype(float); blocks[col].append(term)
        labels["Country"] = labels["Country"].where(labels["Country"].isin(["UK","USA"]),"Other_countries")
        labels["Ethnicity"] = labels["Ethnicity"].where(labels["Ethnicity"].eq("White"),"Other_recorded_ethnicities")
    else:
        encoder = OrderedThresholdEncoder(ORDERED_CATEGORICAL_COLS)
        matrix = encoder.fit_transform(frame[ORDERED_CATEGORICAL_COLS])
        names = encoder.get_feature_names_out()
        for j,name in enumerate(names):
            data[str(name)] = matrix[:,j]
        for col in ORDERED_CATEGORICAL_COLS:
            blocks[col] = [str(n) for n in names if n.startswith(col+"_")]
    for col,reference in [("Gender","Female"),("Country","UK"),("Ethnicity","White")]:
        blocks[col] = []
        for label in sorted(labels[col].unique()):
            if label == reference:continue
            term = f"{col}={label}_vs_{reference}"
            data[term] = labels[col].eq(label).astype(float).to_numpy();blocks[col].append(term)
    for col in PSYCHOLOGICAL_COLS:
        mean,scale = float(frame[col].mean()),float(frame[col].std(ddof=1))
        data[col] = ((frame[col]-mean)/scale).to_numpy();blocks[col] = [col]
        metadata[col] = dict(mean=mean,sample_sd=scale)
    return pd.DataFrame(data,index=frame.index),blocks,metadata


def multivariable_test(frame, target):
    """Fit grouped exploratory MLE with robust intervals; diagnose the full design."""
    y = yearly_user_flag(frame[target]).to_numpy()
    design,blocks,scales = inference_design(frame,coarse=True)
    result = sm.GLM(y,design,family=sm.families.Binomial()).fit(
        maxiter=200,tol=1e-10,cov_type=extension_config()["inference"]["robust_covariance"])
    if (not result.converged or not np.isfinite(np.asarray(result.params)).all()
            or not np.isfinite(np.asarray(result.cov_params())).all()):
        raise ValueError(f"Invalid grouped inferential fit for {target}")
    block_rows = []
    for attribute in INPUT_COLS:
        indices = [design.columns.get_loc(c) for c in blocks[attribute]]
        restriction = np.eye(design.shape[1])[indices]
        test = result.wald_test(restriction,scalar=True)
        block_rows.append(dict(target=target,attribute=attribute,analysis="multivariable",
                               test="HC0 joint attribute Wald chi-square",df=len(indices),
                               statistic=float(test.statistic),p_value=float(test.pvalue)))
    intervals = result.conf_int(alpha=.05)
    coefficients = []
    for term in design:
        attribute = next((a for a,cols in blocks.items() if term in cols),"Intercept")
        coefficients.append(dict(target=target,attribute=attribute,term=term,beta=float(result.params[term]),
                                 robust_se=float(result.bse[term]),p_value=float(result.pvalues[term]),
                                 odds_ratio=float(np.exp(result.params[term])),
                                 or_ci_lower=float(np.exp(intervals.loc[term,0])),
                                 or_ci_upper=float(np.exp(intervals.loc[term,1]))))
    full,_,_ = inference_design(frame,coarse=False)
    sparse = []
    for col in DEMOGRAPHIC_COLS:
        for label in decode_demographic(frame[col],col).unique():
            mask = decode_demographic(frame[col],col).eq(label).to_numpy()
            n0,n1 = int(np.sum(y[mask]==0)),int(np.sum(y[mask]==1))
            if not n0 or not n1:sparse.append(dict(attribute=col,category=label,n_nonuser=n0,n_user=n1))
    full_diagnostic = dict(design_columns=full.shape[1],design_rank=int(np.linalg.matrix_rank(full)),
                           pure_outcome_categories=sparse,inference_reported=False)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            full_fit = sm.GLM(y,full,family=sm.families.Binomial()).fit(maxiter=200,tol=1e-10,cov_type="HC0")
            full_diagnostic.update(converged=bool(full_fit.converged),
                                   max_abs_coefficient=float(np.abs(full_fit.params).max()),
                                   max_standard_error=float(np.abs(full_fit.bse).max()))
        except (ValueError,np.linalg.LinAlgError) as error:
            full_diagnostic.update(converged=False,error=str(error))
        full_diagnostic["warnings"] = [str(w.message) for w in captured]
    state = dict(target=target,n_rows=len(frame),n_columns=design.shape[1],
                 design_rank=int(np.linalg.matrix_rank(design)),
                 design_condition=float(np.linalg.cond(design)),converged=bool(result.converged),
                 covariance=extension_config()["inference"]["robust_covariance"],
                 max_abs_coefficient=float(np.abs(result.params).max()),
                 max_standard_error=float(np.abs(result.bse).max()),
                 psychological_scaling=scales,blocks=blocks,
                 full_original_design_diagnostic=full_diagnostic)
    (TABLES/f"{target}_inference_design.csv").write_text(design.to_csv(index=False))
    return block_rows,coefficients,state


def run_inference():
    """Run all tests before interpreting them; apply joint, declared corrections."""
    ensure_directories(); frame = analysis_frame(load_quantified())
    univariate,adjusted,coefficients,states = [],[],[],[]
    for t,target in enumerate(extension_config()["targets"]):
        y = yearly_user_flag(frame[target]).to_numpy()
        for j,attribute in enumerate(INPUT_COLS):
            nominal = attribute in NOMINAL_CATEGORICAL_COLS
            if attribute in ORDERED_CATEGORICAL_COLS:
                mapping = {float(code):rank for rank,code in enumerate(DEMOGRAPHIC_CODE_MAPS[attribute])}
                values = frame[attribute].map(mapping).to_numpy()
            else:
                values = frame[attribute].to_numpy()
            test = univariate_test(values,y,nominal,load_config()["random_seed"]+100*t+j)
            univariate.append(dict(target=target,attribute=attribute,analysis="univariate",**test))
        blocks,terms,state = multivariable_test(frame,target)
        adjusted.extend(blocks);coefficients.extend(terms);states.append(state)
        print(f"Completed full-sample exploratory inference: {target}",flush=True)
    tests = pd.DataFrame(univariate+adjusted)
    reject,corrected,_,_ = multipletests(tests.p_value,alpha=extension_config()["inference"]["alpha"],method="holm")
    tests[f"p_holm_{len(tests)}"] = corrected
    tests[f"reject_holm_{len(tests)}"] = reject
    tests.to_csv(TABLES/"attribute_inference.csv",index=False)
    tests.query('analysis == "univariate"').to_csv(TABLES/"univariate_inference.csv",index=False)
    tests.query('analysis == "multivariable"').to_csv(TABLES/"multivariable_attribute_inference.csv",index=False)
    terms = pd.DataFrame(coefficients)
    mask = terms.attribute.ne("Intercept")
    corrected = multipletests(terms.loc[mask,"p_value"],alpha=.05,method="holm")
    terms.loc[mask,"p_holm_coefficients"] = corrected[1]
    terms.loc[mask,"reject_holm_coefficients"] = corrected[0]
    terms.to_csv(TABLES/"logistic_inference_coefficients.csv",index=False)
    (TABLES/"inference_diagnostics.json").write_text(json.dumps(states,indent=2)+'\n')
    return tests,terms,states
