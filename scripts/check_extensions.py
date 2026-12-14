#!/usr/bin/env python3
"""Verify every additional experiment before comparative conclusions are generated."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from src.config import PROJECT_ROOT,load_config
from src.data import INPUT_COLS,PSYCHOLOGICAL_COLS,load_quantified,load_original,decode_demographic
from src.preprocessing import analysis_frame,yearly_user_flag
from src.evaluation import nested_splits,score_predictions,stratified_training_prefix
from src.feature_experiments import CoursePCA,ReducedAttributePreprocessor
from src.extension_config import TABLES,MODELS,extension_config
from src.experiments import sha256
from statsmodels.stats.multitest import multipletests


def original_preservation():
    """Check every original numeric artifact and the archived historical PDFs."""
    snapshot=json.loads((PROJECT_ROOT/'outputs/tables/original_snapshot.json').read_text())
    aliases={'reports/ida_final_report.pdf':'reports/original_cannabis/ida_final_report.pdf',
             'reports/final_review.md':'reports/original_cannabis/final_review.md',
             **{f'presentation/{name}':f'presentation/original_cannabis/{name}' for name in
                ['ida_presentation.pdf','speaker_notes.md','slide_manifest.json']}}
    for path,digest in snapshot.items():
        candidate=PROJECT_ROOT/aliases.get(path,path)
        if sha256(candidate)!=digest:raise AssertionError(f'Original artifact changed: {path}')
    return len(snapshot)


def verify_extensions():
    """Audit actual fits, partitions and statistics rather than reported summaries alone."""
    required=['balance_ranking','multisubstance_summary','ablation_summary','learning_curve_summary',
              'pca_classification_summary','within_country_summary','transfer_summary',
              'sensitivity_summary','permutation_importance','attribute_inference',
              'logistic_inference_coefficients','raw_score_transfer_summary']
    tables={name:pd.read_csv(TABLES/f'{name}.csv') for name in required}
    checks=[]
    def passed(name):checks.append(name);print('PASS:',name,flush=True)
    original_count=original_preservation()
    passed(f'All {original_count} original artifacts remain unchanged or identically archived')
    cfg=extension_config();raw=load_quantified();full=analysis_frame(raw)
    audit=json.loads((TABLES/'additional_audit.json').read_text())
    assert audit['status']=='passed' and not audit['issues']
    targets=cfg['targets']
    n_targets=len(targets)
    assert set(targets).issubset(tables['balance_ranking'].target)
    if cfg['balance_ranking']=='absolute_distance_from_half':
        assert tables['balance_ranking'].target.head(n_targets).tolist()==targets
    expected_rows={
        'multisubstance_summary': len(cfg['models']),
        'ablation_summary': len(cfg['ablation']['variants']),
        'learning_curve_summary': len(cfg['learning']['models'])*len(cfg['learning']['fractions']),
        'pca_classification_summary': len(cfg['pca_classification']['variants']),
        'sensitivity_summary': len(cfg['learning']['models']),
    }
    for name,count in expected_rows.items():
        assert tables[name].groupby('target').size().to_dict()==dict.fromkeys(targets,count)
    single_path=TABLES/'single_attribute_summary.csv'
    if single_path.exists():
        tables['single_attribute_summary']=pd.read_csv(single_path)
        assert set(tables['single_attribute_summary'].attribute)==set(INPUT_COLS)
        assert len(tables['single_attribute_summary'])==n_targets*len(INPUT_COLS)
    passed('All prespecified target/model/variant/size combinations and documentation-level value checks exist')
    records={}
    for name in ['multisubstance_summary','ablation_summary','learning_curve_summary',
                 'pca_classification_summary','within_country_summary','sensitivity_summary']:
        for row in tables[name].to_dict('records'):records[row['experiment']]=row
    if single_path.exists():
        records.update({r['experiment']:r for r in tables['single_attribute_summary'].to_dict('records')})
    country_labels=decode_demographic(full.Country,'Country')
    for tag,row in records.items():
        target=row['target'];cohort=row['cohort']
        if cohort=='exclude_semeron':frame=analysis_frame(raw,True)
        elif cohort.startswith('within_'):
            name=cohort[len('within_'):].replace('_',' ')
            frame=full.loc[country_labels.eq(name)].copy()
        else:frame=full
        y=yearly_user_flag(frame[target]).to_numpy();ids=frame.ID.to_numpy()
        pred=pd.read_csv(TABLES/f'{tag}_predictions.csv')
        np.testing.assert_array_equal(pred.ID,ids)
        np.testing.assert_array_equal(pred.y_true,y)
        folds=pd.read_csv(TABLES/f'{tag}_folds.csv')
        states=json.loads((TABLES/f'{tag}_states.json').read_text())
        memberships=json.loads((TABLES/f'{tag}_splits.json').read_text())['folds']
        for k,(train,test,inner) in enumerate(nested_splits(y),1):
            train=stratified_training_prefix(train,y,float(row['train_fraction']),k)
            member=memberships[k-1];state=states[k-1]
            assert member['train_ids']==ids[train].tolist()
            assert member['test_ids']==ids[test].tolist()
            assert not set(member['train_ids'])&set(member['test_ids'])
            for item in member['inner']:
                assert not set(item['train_ids'])&set(item['validation_ids'])
                assert set(item['train_ids'])|set(item['validation_ids'])==set(member['train_ids'])
                assert not set(item['train_ids'])&set(member['test_ids'])
            np.testing.assert_array_equal(pred.fold.iloc[test],k)
            actual=score_predictions(y[test],pred.y_pred.iloc[test])
            for metric,value in actual.items():np.testing.assert_allclose(folds.iloc[k-1][metric],value,rtol=0,atol=1e-12)
            if 'score_attributes' in state:
                expected=frame.iloc[train][state['score_attributes']].mean().to_numpy()
                np.testing.assert_allclose(state['score_means'],expected,rtol=0,atol=1e-12)
            if row['variant']=='reduced':
                selector=ReducedAttributePreprocessor(cfg['ablation']['reduced_attributes'],
                    cfg['ablation']['mi_neighbors'],load_config()['random_seed']).fit(frame.iloc[train],y[train])
                assert state['selected_attributes']==selector.selected_attributes_
            if row['variant'] in cfg['pca_classification']['variants']:
                fitted=joblib.load(MODELS/f'{tag}_fold{k}.joblib')
                encoded=fitted.named_steps['preprocess'].transform(frame[INPUT_COLS].iloc[train])
                expected=CoursePCA(row['variant'],10.).fit(encoded)
                assert state['pca_dimension']==expected.n_components_
                np.testing.assert_allclose(state['pca_means'],expected.mean_,rtol=0,atol=1e-12)
                np.testing.assert_allclose(state['pca_eigenvalues'],expected.eigenvalues_,rtol=1e-10,atol=1e-12)
            if row['variant']=='no_country':
                fitted=joblib.load(MODELS/f'{tag}_fold{k}.joblib')
                assert all('Country' not in cols for _,_,cols in fitted.named_steps['preprocess'].transformers)
        np.testing.assert_allclose(row['mean_balanced_accuracy'],folds.balanced_accuracy.mean(),rtol=0,atol=1e-12)
        np.testing.assert_allclose(row['sd_balanced_accuracy'],folds.balanced_accuracy.std(ddof=1),rtol=0,atol=1e-12)
        np.testing.assert_allclose(row['mean_train_balanced_accuracy'],folds.train_balanced_accuracy.mean(),rtol=0,atol=1e-12)
    passed(f'All {len(records)} unique nested runs have correct saved metrics, isolated partitions and training-only scales')
    passed('Reduced selection and PCA outer fits reproduce from their own training rows; Country is absent from ablated/domain models')
    for target in cfg['targets']:
        y=yearly_user_flag(full[target]).to_numpy()
        for k,(train,test,inner) in enumerate(nested_splits(y),1):
            previous=set()
            for fraction in cfg['learning']['fractions']:
                current=set(stratified_training_prefix(train,y,fraction,k))
                assert previous<=current and not current&set(test)
                previous=current
    passed('Learning samples are nested, stratified, and disjoint from the same fixed outer tests')
    n_transfers=n_targets*2*len(cfg['geography']['transfer_models'])
    assert len(tables['transfer_summary'])==n_transfers
    for row in tables['transfer_summary'].to_dict('records'):
        tag=row['experiment'];member=json.loads((TABLES/f'{tag}_splits.json').read_text())
        source=full.loc[country_labels.eq(row['source'])];dest=full.loc[country_labels.eq(row['destination'])]
        assert member['train_ids']==source.ID.tolist() and member['test_ids']==dest.ID.tolist()
        assert not set(member['train_ids'])&set(member['test_ids'])
        for item in member['inner']:
            assert set(item['train_ids'])|set(item['validation_ids'])==set(member['train_ids'])
            assert not set(item['train_ids'])&set(member['test_ids'])
        fitted=joblib.load(MODELS/f'{tag}.joblib')
        assert all('Country' not in cols for _,_,cols in fitted.named_steps['preprocess'].transformers)
        state=json.loads((TABLES/f'{tag}_state.json').read_text())
        np.testing.assert_allclose(state['score_means'],source[state['score_attributes']].mean().to_numpy(),rtol=0,atol=1e-12)
        pred=pd.read_csv(TABLES/f'{tag}_predictions.csv')
        np.testing.assert_array_equal(pred.ID,dest.ID)
        np.testing.assert_array_equal(pred.y_true,yearly_user_flag(dest[row['target']]))
        for metric,value in score_predictions(pred.y_true,pred.y_pred).items():
            np.testing.assert_allclose(row[metric],value,rtol=0,atol=1e-12)
    passed(f'All {n_transfers} cross-country runs tune within source IDs only and reproduce destination scores')
    raw_scores=full.copy();original=load_original()
    for column in PSYCHOLOGICAL_COLS:
        raw_scores[column]=original[column].str.extract(r'^(?:S|SS|I)(\d+)$',expand=False).astype(float)
    n_controls=n_targets*2
    assert len(tables['raw_score_transfer_summary'])==n_controls
    for row in tables['raw_score_transfer_summary'].to_dict('records'):
        tag=row['experiment'];member=json.loads((TABLES/f'{tag}_splits.json').read_text())
        source=raw_scores.loc[country_labels.eq(row['source'])];dest=raw_scores.loc[country_labels.eq(row['destination'])]
        assert member['train_ids']==source.ID.tolist() and member['test_ids']==dest.ID.tolist()
        assert not set(member['train_ids'])&set(member['test_ids'])
        for item in member['inner']:
            assert set(item['train_ids'])|set(item['validation_ids'])==set(member['train_ids'])
            assert not set(item['train_ids'])&set(member['test_ids'])
        state=json.loads((TABLES/f'{tag}_state.json').read_text())
        np.testing.assert_allclose(state['score_means'],source[state['score_attributes']].mean().to_numpy(),rtol=0,atol=1e-12)
        pred=pd.read_csv(TABLES/f'{tag}_predictions.csv')
        np.testing.assert_array_equal(pred.ID,dest.ID)
        np.testing.assert_array_equal(pred.y_true,yearly_user_flag(dest[row['target']]))
        fitted=joblib.load(MODELS/f'{tag}.joblib')
        assert all('Country' not in cols for _,_,cols in fitted.named_steps['preprocess'].transformers)
        for metric,value in score_predictions(pred.y_true,pred.y_pred).items():
            np.testing.assert_allclose(row[metric],value,rtol=0,atol=1e-12)
    passed(f'All {n_controls} raw-score transfer controls use source-only scaling without full-survey psychological quantification')
    importance=pd.read_csv(TABLES/'permutation_repeats.csv')
    importance_cells=n_targets*len(cfg['learning']['models'])*len(INPUT_COLS)
    assert len(importance)==importance_cells*load_config()['evaluation']['outer_folds']*cfg['diagnostics']['permutation_repeats']
    assert len(tables['permutation_importance'])==importance_cells
    n_tests=n_targets*len(INPUT_COLS)*2
    tests=tables['attribute_inference'];assert len(tests)==n_tests
    assert not tests.duplicated(['target','attribute','analysis']).any()
    correction=multipletests(tests.p_value,method='holm')
    np.testing.assert_allclose(tests[f'p_holm_{n_tests}'],correction[1],rtol=1e-8,atol=1e-12)
    assert np.array_equal(tests[f'reject_holm_{n_tests}'],correction[0])
    univ=tests.query('analysis == "univariate"')
    assert len(univ)==n_tests//2 and (univ.ci_lower<=univ.ci_upper).all()
    assert ((univ.p_value>0)&(univ.p_value<=1)).all()
    terms=tables['logistic_inference_coefficients'].query('attribute != "Intercept"')
    corrected=multipletests(terms.p_value,method='holm')
    np.testing.assert_allclose(terms.p_holm_coefficients,corrected[1],rtol=1e-8,atol=1e-12)
    assert np.isfinite(terms[['odds_ratio','or_ci_lower','or_ci_upper']]).all().all()
    for diagnostic in json.loads((TABLES/'inference_diagnostics.json').read_text()):
        assert diagnostic['converged'] and diagnostic['design_rank']==diagnostic['n_columns']==18
        assert not diagnostic['full_original_design_diagnostic']['inference_reported']
    passed(f'All original-attribute importance cells, {n_tests}-test Holm family, coefficient correction, finite OR intervals and grouped inference fits are verified')
    recommendation_path=TABLES/'recommendations.json'
    if recommendation_path.exists():
        for row in json.loads(recommendation_path.read_text()):
            fitted=joblib.load(MODELS/f"{row['target']}_recommended.joblib")
            scaler=fitted.named_steps['preprocess'].named_transformers_['scores']
            np.testing.assert_allclose(scaler.mean_,full[list(scaler.feature_names_in_)].mean(),rtol=0,atol=1e-12)
            target,model=row['target'],row['model']
            expected=tables['multisubstance_summary'].query('target == @target and model == @model').iloc[0]
            np.testing.assert_allclose(row['nested_mean_balanced_accuracy'],expected.mean_balanced_accuracy)
        passed(f'{n_targets} final research refits use the full cohort and quote earlier family estimates without new test scores')
    payload=dict(status='passed',checks=checks,unique_nested_runs=len(records),transfer_runs=n_transfers,raw_transfer_controls=n_controls,
                 original_artifacts_preserved=original_count,
                 evidence_classification='Exploratory internal, fixed-test domain-shift and full-sample inferential analyses; no independent cohort.')
    (TABLES/'experiment_verification.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload

if __name__=='__main__':verify_extensions()
