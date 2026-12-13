"""Check LaTeX asset packaging, compilation, timing and slide image uniqueness."""
from __future__ import annotations
import hashlib
import json
import re
import zipfile
from pypdf import PdfReader
from src.config import PROJECT_ROOT


def review_latex_materials():
    """Verify built documents and source bundles without fitting any model."""
    from scripts.build_latex import input_files
    records={}
    for kind,folder,stem in [('report','reports','ida_final_report'),('presentation','presentation','ida_presentation')]:
        root=PROJECT_ROOT/folder
        source=root/f'{stem}.tex'
        dependencies=input_files(source)
        build=json.loads((PROJECT_ROOT/'tmp/latex'/kind/'build_summary.json').read_text())
        assert not build['warnings'],build['warnings']
        pdf=PdfReader(root/f'{stem}.pdf')
        assert len(pdf.pages)==build['pages']
        with zipfile.ZipFile(root/f'{stem}_latex.zip') as archive:
            for path in dependencies:
                assert archive.read(str(path.relative_to(root)))==path.read_bytes(),path
            assert 'LATEX_README.md' in archive.namelist()
        standalone_path=PROJECT_ROOT/'tmp/latex/standalone'/kind/'review.json'
        if not standalone_path.exists():
            raise RuntimeError('Run python scripts/build_latex.py --verify-packages before final review')
        standalone=json.loads(standalone_path.read_text())
        assert standalone['status']=='passed'
        assert standalone['source_pack_sha256']==hashlib.sha256((root/f'{stem}_latex.zip').read_bytes()).hexdigest()
        records[kind]=dict(standalone_compilation_verified=True,pages=len(pdf.pages),source_files=len(dependencies),
                           packaged_assets_verified=True,layout_reference_warnings=0)
    source=(PROJECT_ROOT/'presentation/ida_presentation.tex').read_text()
    supplement=(PROJECT_ROOT/'presentation/supplement.tex').read_text()
    charts=re.findall(r'\\chart\{([^}]+)\}',source+supplement)
    assert len(charts)==len(set(charts)), 'An image was reused on multiple slides'
    digests=[hashlib.sha256((PROJECT_ROOT/'presentation/figures'/f'{name}.pdf').read_bytes()).hexdigest() for name in charts]
    assert len(digests)==len(set(digests)), 'Identical chart content was reused under a different filename'
    assert not any(token in source+supplement for token in [r'\resizebox',r'\tiny',r'\scriptsize',r'\footnotesize','[shrink'])
    slides=json.loads((PROJECT_ROOT/'presentation/slide_manifest.json').read_text())
    main_count=len(re.findall(r'\\begin\{frame\}',source))
    backup_count=len(re.findall(r'\\begin\{frame\}',supplement))
    assert main_count==slides['main_slides']==16
    assert backup_count==slides['backup_slides']
    assert main_count+backup_count==records['presentation']['pages']
    assert abs(sum(slides['main_minutes'])-15)<1e-8
    assert len(slides['titles'])==main_count+backup_count
    records['presentation'].update(main_slides=main_count,supplementary_slides=backup_count,
                                    minutes=15,unique_charts=len(charts),text_size='12pt Beamer body; no shrink-to-fit')
    records['status']='passed'
    (PROJECT_ROOT/'outputs/tables/extensions/latex_review.json').write_text(json.dumps(records,indent=2)+'\n')
    return records
