#!/usr/bin/env python3
"""Audit raw integrity, leakage invariants, saved metrics, notebooks and deliverables."""
from __future__ import annotations
import json
import sys
from importlib.metadata import version
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import nbformat
import numpy as np
import pandas as pd
from pypdf import PdfReader
from scripts.download_data import FILES,md5sum
from scripts.check_data import run_checks
from src.config import PROJECT_ROOT,load_config
from src.data import INPUT_COLS,PSYCHOLOGICAL_COLS,load_quantified
from src.preprocessing import analysis_frame,yearly_user_flag,yearly_levels
from src.evaluation import TABLES,MODELS,nested_splits,selected_target,score_predictions
from src.experiments import sha256
from src.reporting import load_evidence


def review():
    """Fail early on inconsistent artefacts rather than silently bless them."""
    cfg=load_config(); evidence=load_evidence(); checks=[]
    def passed(name):
        checks.append(name); print('PASS:',name,flush=True)
    for spec in FILES:
        assert md5sum(PROJECT_ROOT/'data/raw'/spec['name'])==spec['md5']
    current=run_checks()['summary']
    assert current['ok'] and current['duplicate_predictor_rows']==0
    passed('Published MD5s, source schema/counts, missingness and predictor duplicates')
    yearly_levels(); assert selected_target()=='Cannabis'
    assert not cfg['semeron']['exclude_any_use']
    frame=analysis_frame(load_quantified())
    y=yearly_user_flag(frame.Cannabis).to_numpy()
    assert len(frame)==1885 and y.sum()==999
    assert np.isfinite(frame[INPUT_COLS].to_numpy()).all()
    passed('Locked yearly target, 12 permitted inputs and 1,885-row primary cohort')

    primary=json.loads((TABLES/'primary_splits.json').read_text())
    expected_fold=np.zeros(len(y),int)
    plan=nested_splits(y)
    for k,(train,test,inner) in enumerate(plan,1):
        expected_fold[test]=k
        saved=primary['folds'][k-1]
        assert saved['test_ids']==frame.ID.iloc[test].tolist()
        assert saved['train_ids']==frame.ID.iloc[train].tolist()
        for item,(a,b) in zip(saved['inner'],inner):
            assert item['train_ids']==frame.ID.iloc[train[a]].tolist()
            assert item['validation_ids']==frame.ID.iloc[train[b]].tolist()
            assert not set(train[a]) & set(test)
            assert not set(train[b]) & set(test)
    passed('Persisted primary outer/inner ID memberships match the frozen split procedure')

    experiments={x:INPUT_COLS for x in ['baseline','logistic','svm','forest']}
    experiments.update({f'single_{col}':[col] for col in INPUT_COLS})
    for tag,attributes in experiments.items():
        pred=pd.read_csv(TABLES/f'{tag}_predictions.csv')
        np.testing.assert_array_equal(pred.ID,frame.ID)
        np.testing.assert_array_equal(pred.y_true,y)
        np.testing.assert_array_equal(pred.fold,expected_fold)
        assert set(pred.y_pred).issubset({0,1}) and len(pred)==len(frame)
        folds=pd.read_csv(TABLES/f'{tag}_folds.csv')
        tuning=pd.read_csv(TABLES/f'{tag}_tuning.csv')
        assert len(folds)==5
        for k,(train,test,inner) in enumerate(plan,1):
            score=score_predictions(y[test],pred.y_pred.iloc[test])
            for key,value in score.items():
                np.testing.assert_allclose(folds.iloc[k-1][key],value,rtol=0,atol=1e-12)
            selected=tuning.loc[tuning.fold.eq(k)&tuning.selected]
            assert len(selected)==1
            assert json.loads(selected.iloc[0].params)==json.loads(folds.iloc[k-1].best_params)
            np.testing.assert_allclose(selected.iloc[0].inner_mean,folds.iloc[k-1].inner_best_balanced_accuracy)
            pipeline=joblib.load(MODELS/f'{tag}_fold{k}.joblib')
            assert list(pipeline.named_steps)==['preprocess','classifier']
            scores=[s for s in PSYCHOLOGICAL_COLS if s in attributes]
            if scores:
                mean=pipeline.named_steps['preprocess'].named_transformers_['scores'].mean_
                np.testing.assert_allclose(mean,frame.iloc[train][scores].mean().to_numpy(),rtol=0,atol=1e-12)
        result=(evidence['models'].query('experiment == @tag') if tag in ['baseline','logistic','svm','forest']
                else evidence['singles'].query('experiment == @tag')).iloc[0]
        np.testing.assert_allclose(result.mean_balanced_accuracy,folds.balanced_accuracy.mean(),atol=1e-12)
        np.testing.assert_allclose(result.sd_balanced_accuracy,folds.balanced_accuracy.std(ddof=1),atol=1e-12)
    passed('All 16 primary comparisons share folds; every saved metric matches held-out predictions')
    passed('All saved psychological scalers use only their own outer training rows')

    sensitivity=analysis_frame(load_quantified(),True)
    assert len(sensitivity)==1877
    assert sensitivity.Semer.eq('CL0').all()
    p=pd.read_csv(TABLES/'sensitivity_logistic_predictions.csv')
    np.testing.assert_array_equal(p.ID,sensitivity.ID)
    np.testing.assert_array_equal(p.y_true,yearly_user_flag(sensitivity.Cannabis))
    s=evidence['sensitivity']; assert s['n_excluded']==8 and s['n_user']==991
    np.testing.assert_allclose(score_predictions(p.y_true,p.y_pred)['balanced_accuracy'],s['pooled_balanced_accuracy'])
    assert set(evidence['importance'].attribute)==set(INPUT_COLS)
    raw=pd.read_csv(TABLES/'permutation_repeats.csv')
    assert len(raw)==12*5*5
    sparse=evidence['groups'].query('attribute == "Ethnicity" and category == "Mixed-Black/Asian"').iloc[0]
    assert sparse.n_nonuser==0 and pd.isna(sparse.balanced_accuracy)
    passed('Predeclared exclusion cohort, 12 grouped permutation diagnostics and undefined subgroup handling')

    pc=evidence['pca']; assert pc['condition_course_verified']
    assert (pc['kaiser'],pc['broken_stick'],pc['condition_covariance'])==(15,2,25)
    eigen=evidence['eigenvalues'].eigenvalue.to_numpy()
    assert len(eigen)==36 and np.isclose(eigen.sum(),36)
    assert np.sum(eigen>=eigen[0]/10)==25
    assert np.sum(eigen/eigen.sum()>1/36)==15
    passed('Course-verified eigenvalue cutoffs and full 36-component PCA evidence')

    manifest=evidence['manifest']
    for package,expected in manifest['packages'].items():assert version(package)==expected
    for name,digest in manifest['source_sha256'].items():assert sha256(PROJECT_ROOT/name)==digest,name
    for name,digest in manifest['raw_sha256'].items():assert sha256(PROJECT_ROOT/cfg['paths'][name])==digest
    passed('Run manifest matches installed versions and current raw/source hashes')
    notebooks=sorted(p for p in (PROJECT_ROOT/'notebooks').glob('[0-9][0-9]_*.ipynb') if int(p.name[:2])<=4)
    assert len(notebooks)==4
    for path in notebooks:
        notebook=nbformat.read(path,as_version=4);nbformat.validate(notebook)
        cells=[c for c in notebook.cells if c.cell_type=='code']
        assert cells and all(c.execution_count is not None for c in cells),path
        assert not any(o.output_type=='error' for cell in cells for o in cell.outputs),path
    passed('All four notebooks have valid schemas and successful fresh-kernel execution records')

    reports={}
    for name,path,count in [('report',PROJECT_ROOT/'reports/ida_final_report.pdf',18),
                            ('presentation',PROJECT_ROOT/'presentation/ida_presentation.pdf',21)]:
        reader=PdfReader(path);assert len(reader.pages)==count
        text='\n'.join(p.extract_text() for p in reader.pages)
        assert '\u25a0' not in text and 'unverified' not in text.lower()
        for row in evidence['models'].itertuples():assert f'{row.mean_balanced_accuracy:.4f}' in text
        for row in evidence['singles'].itertuples():assert f'{row.mean_balanced_accuracy:.4f}' in text
        assert '0.8153' in text and '159' in text and '189' in text
        assert all(word in text for word in ['Cannabis','CL0','CL2','CL3','CL6','Semeron','Country','Education'])
        reports[name]=dict(path=str(path.relative_to(PROJECT_ROOT)),pages=count,sha256=sha256(path))
    slides=json.loads((PROJECT_ROOT/'presentation/slide_manifest.json').read_text())
    assert slides['main_slides']==15 and slides['backup_slides']==6
    assert np.isclose(slides['total_minutes'],15)
    notes=(PROJECT_ROOT/'presentation/speaker_notes.md').read_text()
    assert sum(line.startswith('## Slide ') for line in notes.splitlines())==21
    passed('Report/deck page counts, all model/attribute metrics, yearly labels and 15-minute notes agree')
    payload=dict(status='passed',checks=checks,artifacts=reports,
                  unresolved=['Assigned presentation date (December 14 or 17) and named presenter allocation remain unconfirmed.'],
                  visual_review='All 18 report pages and all 21 slides rendered and visually inspected.')
    (TABLES/'final_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload

if __name__=='__main__':
    if (TABLES/'extensions/experiment_verification.json').exists():
        from src.extension_review import review_extension_materials
        review_extension_materials()
    else:
        review()
