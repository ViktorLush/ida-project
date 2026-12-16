"""Run the frozen additional predictive experiments with shared nested evaluation."""
from __future__ import annotations
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, load_config
from src.data import INPUT_COLS, DEMOGRAPHIC_COLS, PSYCHOLOGICAL_COLS, load_quantified, load_original, decode_demographic
from src.preprocessing import analysis_frame, yearly_user_flag
from src.models import model_specs
from src.evaluation import evaluate_nested, nested_splits, score_predictions, fitted_pipeline_state, selected_target
from src.feature_experiments import ReducedAttributePreprocessor, CoursePCA
from src.extension_config import TABLES, MODELS, extension_config, ensure_directories


def source_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def experiment_tag(model, variant):
    """Use explicit names so no additional run overwrites an original artifact."""
    return f"{selected_target()}__{model}__{variant}"


def variant_spec(model, variant):
    """Share models/grids while changing only the declared feature treatment."""
    cfg = extension_config()
    groups = {"all": INPUT_COLS, "no_country": [c for c in INPUT_COLS if c != "Country"],
              "demographic": DEMOGRAPHIC_COLS, "psychological": PSYCHOLOGICAL_COLS}
    attributes = list(groups.get(variant, INPUT_COLS))
    pipeline, grid = model_specs(attributes)[model]
    if variant == "reduced":
        selector = ReducedAttributePreprocessor(
            cfg["ablation"]["reduced_attributes"], cfg["ablation"]["mi_neighbors"],
            load_config()["random_seed"])
        pipeline.set_params(preprocess=selector)
    elif variant in cfg["pca_classification"]["variants"]:
        pipeline = Pipeline([("preprocess", pipeline.named_steps["preprocess"]),
                             ("dimension", CoursePCA(variant,load_config()["pca"]["condition_constant"])),
                             ("classifier", pipeline.named_steps["classifier"])])
    elif variant not in groups:
        raise ValueError(f"Unknown feature variant {variant}")
    return pipeline, grid, attributes


def run_nested_cached(frame, model, variant="all", *, suffix=None, fraction=1.0):
    """Resume completed runs only if their inputs, grids and fitting code agree."""
    ensure_directories()
    target = selected_target()
    if suffix and suffix.startswith("single_"):
        attributes = [suffix.removeprefix("single_")]
        pipeline, grid = model_specs(attributes)[model]
    else:
        pipeline, grid, attributes = variant_spec(model,variant)
    tag = experiment_tag(model,suffix or variant)
    signature = dict(target=target,model=model,variant=variant,fraction=fraction,grid=grid,
                     ids=frame.ID.tolist(), shared_config=load_config(),extension_config=extension_config(),
                     raw_sha256=source_hash(PROJECT_ROOT/load_config()["paths"]["quantified"]),
                     fitting_source_sha256={str(p.relative_to(PROJECT_ROOT)):source_hash(p) for p in
                                           [PROJECT_ROOT/f"src/{name}.py" for name in
                                            ["evaluation","preprocessing","models","feature_experiments","extension_experiments"]]})
    digest = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    cache = TABLES/f"{tag}_completed.json"
    if cache.exists():
        saved = json.loads(cache.read_text())
        required = [TABLES/f"{tag}_{s}" for s in ["predictions.csv","folds.csv","tuning.csv","states.json","splits.json"]]
        required += [MODELS/f"{tag}_fold{k}.joblib" for k in range(1,load_config()["evaluation"]["outer_folds"]+1)]
        if saved["signature"] == digest and all(p.exists() for p in required):
            print(f"Reuse verified completed run {tag}",flush=True)
            return saved["summary"]
    result = evaluate_nested(frame,pipeline,grid,attributes,tag,
                             output_dir=TABLES,model_dir=MODELS,train_fraction=fraction)
    result.update(target=target,model=model,variant=variant,cohort=suffix or variant,
                  train_fraction=fraction,n_rows=len(frame),
                  n_user=int(yearly_user_flag(frame[target]).sum()))
    cache.write_text(json.dumps(dict(signature=digest,summary=result),indent=2)+'\n')
    return result


def run_models():
    """Compare Coke model families on the same primary cohort."""
    frame = analysis_frame(load_quantified())
    table = pd.DataFrame(run_nested_cached(frame, model) for model in extension_config()["models"])
    table.to_csv(TABLES/"model_summary.csv", index=False)
    return table


def run_ablations():
    """Use one predeclared family to isolate groups of original attributes."""
    frame = analysis_frame(load_quantified())
    rows = [run_nested_cached(frame,extension_config()["reference_model"],variant)
            for variant in extension_config()["ablation"]["variants"]]
    table = pd.DataFrame(rows)
    table.to_csv(TABLES/"ablation_summary.csv",index=False)
    return table


def run_learning_curves():
    """Retune at each training size while preserving each outer held-out set."""
    frame = analysis_frame(load_quantified())
    rows = []
    for model in extension_config()["learning"]["models"]:
        for fraction in extension_config()["learning"]["fractions"]:
            suffix = None if fraction == 1 else f"learning_{fraction:g}"
            rows.append(run_nested_cached(frame,model,suffix=suffix,fraction=fraction))
    table = pd.DataFrame(rows)
    table.to_csv(TABLES/"learning_curve_summary.csv",index=False)
    return table


def run_pca_classification():
    """Fit every criterion and its matched scaling control only within training."""
    frame = analysis_frame(load_quantified())
    rows = [run_nested_cached(frame,extension_config()["reference_model"],variant)
            for variant in extension_config()["pca_classification"]["variants"]]
    table = pd.DataFrame(rows)
    table.to_csv(TABLES/"pca_classification_summary.csv",index=False)
    return table


def paired_prediction_interval(y, first, second, repeats=1999, seed=42):
    """Conditional paired bootstrap BA difference for fixed held-out predictions.

    Class-stratified multinomial draws are exactly the empirical participant
    bootstrap of correctness differences. They do not model retraining uncertainty.
    """
    y = np.asarray(y); first = np.asarray(first); second = np.asarray(second)
    rng = np.random.default_rng(seed)
    differences = []
    for label in [0,1]:
        mask = y == label
        values = (first[mask] == label).astype(int)-(second[mask] == label).astype(int)
        levels,counts = np.unique(values,return_counts=True)
        draws = rng.multinomial(len(values),counts/len(values),size=repeats)
        differences.append(draws @ levels / len(values))
    samples = (differences[0]+differences[1])/2
    return float(np.mean([(first[y==g]==g).mean()-(second[y==g]==g).mean() for g in [0,1]])), *np.quantile(samples,[.025,.975]).tolist()


def conditional_ba_interval(y, predictions):
    """Bootstrap fixed test recalls; not a confidence interval for population transfer."""
    y = np.asarray(y); predictions = np.asarray(predictions)
    rng = np.random.default_rng(load_config()["random_seed"])
    samples = np.zeros(extension_config()["diagnostics"]["bootstrap_repeats"])
    for label in [0,1]:
        n = int(np.sum(y==label))
        if not n:return np.nan,np.nan
        recall = float(np.mean(predictions[y==label] == label))
        samples += .5*rng.binomial(n,recall,size=len(samples))/n
    return tuple(np.quantile(samples,[.025,.975]).tolist())


def run_geography():
    """Evaluate within eligible countries and transfer with source-only selection."""
    frame = analysis_frame(load_quantified())
    labels = decode_demographic(frame.Country,"Country")
    cfg = extension_config(); protocol = load_config()["evaluation"]
    within, support, transfers = [], [], []
    target = selected_target()
    for country in labels.unique():
        cohort = frame.loc[labels.eq(country)].copy()
        y = yearly_user_flag(cohort[target]); counts = np.bincount(y,minlength=2)
        eligible = len(cohort)>=cfg["geography"]["within_minimum_rows"] and min(counts)>=cfg["geography"]["within_minimum_per_class"]
        support.append(dict(target=target,country=country,n=len(cohort),n_nonuser=int(counts[0]),n_user=int(counts[1]),eligible=eligible))
        if not eligible:continue
        names = cfg["geography"]["transfer_models"] if country in cfg["geography"]["transfer_countries"] else [cfg["reference_model"]]
        for model in names:
            result = run_nested_cached(cohort,model,"no_country",suffix=f"within_{country.replace(' ','_')}")
            within.append(dict(country=country,**result))
    for source,destination in [("UK","USA"),("USA","UK")]:
        training = frame.loc[labels.eq(source)].copy()
        testing = frame.loc[labels.eq(destination)].copy()
        y_train = yearly_user_flag(training[target]).to_numpy()
        y_test = yearly_user_flag(testing[target]).to_numpy()
        inner = StratifiedKFold(protocol["inner_folds"],shuffle=protocol["shuffle"],random_state=protocol["inner_seed"])
        memberships = list(inner.split(np.zeros(len(y_train)),y_train))
        for model in cfg["geography"]["transfer_models"]:
            pipeline,grid,attributes = variant_spec(model,"no_country")
            tag = experiment_tag(model,f"transfer_{source}_to_{destination}")
            search = GridSearchCV(pipeline,grid,scoring=protocol["scoring"],cv=memberships,
                                  n_jobs=protocol["n_jobs"],refit=True,error_score="raise")
            search.fit(training[attributes],y_train)
            predicted = search.predict(testing[attributes])
            lower,upper = conditional_ba_interval(y_test,predicted)
            row = dict(target=target,model=model,source=source,destination=destination,
                       experiment=tag,n_train=len(training),n_test=len(testing),
                       **score_predictions(y_test,predicted),conditional_ci_lower=lower,
                       conditional_ci_upper=upper,best_params=json.dumps(search.best_params_,sort_keys=True))
            transfers.append(row)
            joblib.dump(search.best_estimator_,MODELS/f"{tag}.joblib")
            pd.DataFrame(dict(ID=testing.ID.to_numpy(),y_true=y_test,y_pred=predicted)).to_csv(TABLES/f"{tag}_predictions.csv",index=False)
            pd.DataFrame(search.cv_results_).drop(columns=["params"]).to_csv(TABLES/f"{tag}_tuning.csv",index=False)
            (TABLES/f"{tag}_splits.json").write_text(json.dumps(dict(
                source=source,destination=destination,train_ids=training.ID.tolist(),test_ids=testing.ID.tolist(),
                inner=[dict(train_ids=training.ID.iloc[a].tolist(),validation_ids=training.ID.iloc[b].tolist()) for a,b in memberships]),indent=2)+'\n')
            (TABLES/f"{tag}_state.json").write_text(json.dumps(fitted_pipeline_state(search.best_estimator_),indent=2)+'\n')
            print(f"{tag}: destination BA={row['balanced_accuracy']:.4f}",flush=True)
    pd.DataFrame(support).to_csv(TABLES/"country_support.csv",index=False)
    pd.DataFrame(within).to_csv(TABLES/"within_country_summary.csv",index=False)
    table = pd.DataFrame(transfers)
    table.to_csv(TABLES/"transfer_summary.csv",index=False)
    return pd.DataFrame(within),table


def run_sensitivity():
    """Repeat the Semeron exclusion for each Coke model family."""
    frame = analysis_frame(load_quantified(),exclude_semeron=True)
    rows = [run_nested_cached(frame,model,suffix="exclude_semeron")
            for model in extension_config()["learning"]["models"]]
    table = pd.DataFrame(rows)
    table.to_csv(TABLES/"sensitivity_summary.csv",index=False)
    return table


def run_importance():
    """Compare held-out original-attribute importance across Coke model families."""
    frame = analysis_frame(load_quantified()); rows = []
    target = selected_target()
    y = yearly_user_flag(frame[target]).to_numpy()
    for model in extension_config()["learning"]["models"]:
        tag = experiment_tag(model,"all")
        for fold,(_,test,_) in enumerate(nested_splits(y),1):
            fitted = joblib.load(MODELS/f"{tag}_fold{fold}.joblib")
            scores = permutation_importance(fitted,frame[INPUT_COLS].iloc[test],y[test],
                scoring=load_config()["evaluation"]["scoring"],
                n_repeats=extension_config()["diagnostics"]["permutation_repeats"],
                random_state=load_config()["random_seed"]+fold,n_jobs=1)
            for attribute,values in zip(INPUT_COLS,scores.importances):
                for repeat,value in enumerate(values,1):
                    rows.append(dict(target=target,model=model,fold=fold,attribute=attribute,
                                     repeat=repeat,balanced_accuracy_drop=float(value)))
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES/"permutation_repeats.csv",index=False)
    means = raw.groupby(["target","model","attribute","fold"]).balanced_accuracy_drop.mean()
    summary = means.groupby(["target","model","attribute"]).agg(["mean","std"]).reset_index()
    summary = summary.rename(columns={"mean":"mean_drop","std":"fold_sd"})
    summary.to_csv(TABLES/"permutation_importance.csv",index=False)
    return summary


def run_raw_score_transfer():
    """Check geographic transfer without the source's full-survey quantification.

    Raw sum/count scores are already defined by the original questionnaire. All
    newly learned scales and hyperparameters still come solely from the source.
    This is a separate logistic sensitivity, not a replacement primary analysis.
    """
    ensure_directories()
    frame = analysis_frame(load_quantified()); original = load_original()
    np.testing.assert_array_equal(frame.ID,original.ID)
    for column in PSYCHOLOGICAL_COLS:
        frame[column] = original[column].str.extract(r"^(?:S|SS|I)(\d+)$",expand=False).astype(float)
    labels = decode_demographic(frame.Country,"Country")
    protocol = load_config()["evaluation"]; rows = []
    target = selected_target()
    for source,destination in [("UK","USA"),("USA","UK")]:
        train = frame.loc[labels.eq(source)];test = frame.loc[labels.eq(destination)]
        y_train = yearly_user_flag(train[target]).to_numpy();y_test = yearly_user_flag(test[target]).to_numpy()
        model = extension_config()["reference_model"]
        pipeline,grid,attributes = variant_spec(model,"no_country")
        inner = list(StratifiedKFold(protocol["inner_folds"],shuffle=True,
                     random_state=protocol["inner_seed"]).split(np.zeros(len(train)),y_train))
        search = GridSearchCV(pipeline,grid,scoring=protocol["scoring"],cv=inner,
                              n_jobs=1,refit=True,error_score="raise")
        search.fit(train[attributes],y_train);predicted = search.predict(test[attributes])
        tag = experiment_tag(model,f"transfer_{source}_to_{destination}_raw_scores")
        lower,upper = conditional_ba_interval(y_test,predicted)
        rows.append(dict(target=target,model=model,source=source,destination=destination,
                         experiment=tag,n_train=len(train),n_test=len(test),
                         **score_predictions(y_test,predicted),conditional_ci_lower=lower,
                         conditional_ci_upper=upper,best_params=json.dumps(search.best_params_,sort_keys=True)))
        pd.DataFrame(dict(ID=test.ID.to_numpy(),y_true=y_test,y_pred=predicted)).to_csv(TABLES/f"{tag}_predictions.csv",index=False)
        joblib.dump(search.best_estimator_,MODELS/f"{tag}.joblib")
        (TABLES/f"{tag}_state.json").write_text(json.dumps(fitted_pipeline_state(search.best_estimator_),indent=2)+'\n')
        (TABLES/f"{tag}_splits.json").write_text(json.dumps(dict(
            train_ids=train.ID.tolist(),test_ids=test.ID.tolist(),
            inner=[dict(train_ids=train.ID.iloc[a].tolist(),validation_ids=train.ID.iloc[b].tolist()) for a,b in inner]),indent=2)+'\n')
        print(f"{tag}: destination BA={rows[-1]['balanced_accuracy']:.4f}",flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(TABLES/"raw_score_transfer_summary.csv",index=False)
    return result
