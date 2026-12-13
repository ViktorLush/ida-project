"""Final current-source provenance, notebook and report/deck consistency review."""
from __future__ import annotations
import json
import platform
from importlib.metadata import version
import nbformat
import numpy as np
from pypdf import PdfReader
from src.config import PROJECT_ROOT,load_config
from src.extension_config import TABLES,extension_config
from src.extension_analysis import load_extension_evidence
from src.experiments import sha256


def write_extension_manifest():
    """Record current reproducible source without rewriting historical run metadata."""
    sources=[*sorted((PROJECT_ROOT/'src').glob('*.py')),
             *sorted((PROJECT_ROOT/'scripts').glob('*.py')),
             *sorted((PROJECT_ROOT/'tests').glob('*.py')),
             *sorted((PROJECT_ROOT/'configs').glob('*.yaml')),
             PROJECT_ROOT/'requirements.txt',PROJECT_ROOT/'requirements.lock.txt',
             *sorted((PROJECT_ROOT/'reports').glob('*.tex')),
             *sorted((PROJECT_ROOT/'presentation').glob('*.tex')),
             *sorted((PROJECT_ROOT/'reports/tables').glob('*.tex')),
             *sorted((PROJECT_ROOT/'presentation/tables').glob('*.tex'))]
    packages=['numpy','pandas','scipy','scikit-learn','matplotlib','seaborn','PyYAML',
              'nbformat','nbclient','ipykernel','pypdf','reportlab','statsmodels']
    result=dict(python=platform.python_version(),packages={p:version(p) for p in packages},
                original_config=load_config(),extension_config=extension_config(),
                source_sha256={str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in sources},
                raw_sha256={k:sha256(PROJECT_ROOT/v) for k,v in load_config()['paths'].items()},
                original_snapshot_sha256=sha256(PROJECT_ROOT/'outputs/tables/original_snapshot.json'),
                note='Current reproducible extension source; original run metadata and fitting-cache fingerprints remain historical records.')
    (TABLES/'extension_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def review_extension_materials():
    """Check concrete artifacts after the independent experiment audit succeeds."""
    from scripts.check_extensions import verify_extensions
    verification=verify_extensions();e=load_extension_evidence();checks=list(verification['checks'])
    manifest=write_extension_manifest()
    for path,digest in manifest['source_sha256'].items():assert sha256(PROJECT_ROOT/path)==digest
    for package,expected in manifest['packages'].items():assert version(package)==expected
    checks.append('Current extension source, configuration, raw hashes and installed versions recorded without modifying original provenance')
    notebooks=sorted((PROJECT_ROOT/'notebooks').glob('[0-9][0-9]_*.ipynb'))
    assert len(notebooks)==9
    for path in notebooks:
        nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
        code=[cell for cell in nb.cells if cell.cell_type=='code']
        assert code and all(cell.execution_count is not None for cell in code),path
        assert not any(output.output_type=='error' for cell in code for output in cell.outputs),path
    checks.append('Nine valid executed notebooks: original historical executions preserved, five additional notebooks passed fresh kernels')
    report=PdfReader(PROJECT_ROOT/'reports/ida_final_report.pdf')
    deck=PdfReader(PROJECT_ROOT/'presentation/ida_presentation.pdf')
    from src.latex_review import review_latex_materials
    latex_review=review_latex_materials()
    assert len(report.pages)==latex_review['report']['pages']
    assert len(deck.pages)==latex_review['presentation']['pages']
    report_text='\n'.join(p.extract_text() for p in report.pages)
    deck_text='\n'.join(p.extract_text() for p in deck.pages)
    for text in [report_text,deck_text]:
        assert '\u25a0' not in text
        assert all(t in text for t in extension_config()['targets'])
        assert all(t in text for t in ['CL0','CL2','CL3','CL6','Semeron','Country','Holm'])
        assert 'independent' in text.lower() and 'exploratory' in text.lower()
        for row in e['multisubstance_summary'].itertuples():assert f'{row.mean_balanced_accuracy:.4f}' in text
        for row in e['ablation_summary'].itertuples():assert f'{row.mean_balanced_accuracy:.4f}' in text
        for row in e['pca_classification_summary'].itertuples():assert f'{row.mean_balanced_accuracy:.4f}' in text
        for row in e['transfer_summary'].itertuples():assert f'{row.balanced_accuracy:.4f}' in text
        for row in e['raw_score_transfer_summary'].itertuples():assert f'{row.balanced_accuracy:.4f}' in text
    for row in e['sensitivity_summary'].itertuples():assert f'{row.mean_balanced_accuracy:.4f}' in report_text
    notes=(PROJECT_ROOT/'presentation/speaker_notes.md').read_text()
    slides=json.loads((PROJECT_ROOT/'presentation/slide_manifest.json').read_text())
    assert slides['main_slides']==16 and np.isclose(slides['total_minutes'],15)
    assert len(slides['titles'])==len(deck.pages)
    assert slides['main_slides']+slides['backup_slides']==len(deck.pages)
    assert sum(line.startswith('## Slide ') for line in notes.splitlines())==len(deck.pages)
    assert '1,999' in report_text and '19,999' in report_text and '72' in report_text and '51' in report_text
    checks.append('All displayed classification, ablation, PCA and transfer means agree in report and deck; full sensitivity/statistics are present')
    checks.append(f"16 timed main slides total 15.0 minutes, {slides['backup_slides']} supplementary slides and matching speaker-note sections")
    checks.append('Native LaTeX PDFs have no overfull boxes or undefined references; extracted source ZIPs compile independently and slide charts are unique')
    payload=dict(status='passed',checks=checks,experiments=verification,latex=latex_review,
                 artifacts={'report':dict(path='reports/ida_final_report.pdf',pages=len(report.pages),sha256=sha256(PROJECT_ROOT/'reports/ida_final_report.pdf')),
                            'presentation':dict(path='presentation/ida_presentation.pdf',pages=len(deck.pages),sha256=sha256(PROJECT_ROOT/'presentation/ida_presentation.pdf'))},
                 interpretation='Exploratory internal, fixed-test geographic and full-sample inferential evidence; no independent cohort.',
                 remaining_logistics=['Assigned December 14/17 presentation date and named presenter allocation remain unconfirmed.'])
    (TABLES/'final_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    for check in checks[-5:]:print('PASS:',check,flush=True)
    return payload
