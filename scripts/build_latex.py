#!/usr/bin/env python3
"""Compile editable report/Beamer sources and package their referenced assets."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pypdf import PdfReader
from src.config import PROJECT_ROOT


def input_files(source):
    """Find local TeX fragments and graphics needed by a standalone source pack."""
    seen=set()
    def visit(path):
        if path in seen:return
        if not path.exists():raise FileNotFoundError(path)
        seen.add(path)
        if path.suffix!='.tex':return
        text=path.read_text()
        for name in re.findall(r'\\input\{([^}]+)\}',text):
            child=source.parent/name
            visit(child if child.suffix else child.with_suffix('.tex'))
        graphics=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text)
        graphics += ['figures/'+name+'.pdf' for name in re.findall(r'\\chart\{([^}]+)\}',text)]
        for name in graphics:
            if '#' in name:continue
            candidates=[source.parent/name,source.parent/'figures'/name]
            if not Path(name).suffix:
                candidates=[p.with_suffix(s) for p in candidates for s in ['.pdf','.png','.jpg']]
            found=next((p for p in candidates if p.exists()),None)
            if found is None:raise FileNotFoundError(f'Missing graphic {name} in {path}')
            visit(found)
    visit(source)
    return sorted(seen)


def document_paths(kind, profile):
    folder = PROJECT_ROOT / ('reports' if kind == 'report' else 'presentation')
    if profile:
        return folder / profile, f'{profile}_{kind}'
    return folder, 'ida_final_report' if kind == 'report' else 'ida_presentation'


def compile_document(kind, profile=None):
    """Use Tectonic or latexmk; retain complete logs in ignored build directories."""
    folder, stem = document_paths(kind, profile)
    source=folder/f'{stem}.tex'
    dependencies=input_files(source)
    build=PROJECT_ROOT/'tmp/latex'/(profile or '')/kind;build.mkdir(parents=True,exist_ok=True)
    environment=os.environ.copy()
    if shutil.which('tectonic'):
        cache=PROJECT_ROOT/'tmp/tectonic-cache'
        if not cache.exists():
            cached=Path.home()/'Library/Caches/Tectonic'
            if cached.exists():shutil.copytree(cached,cache)
            else:cache.mkdir(parents=True)
        environment['TECTONIC_CACHE_DIR']=str(cache)
        command=['tectonic','--keep-logs','--keep-intermediates','--outdir',str(build),str(source)]
    elif shutil.which('latexmk'):
        command=['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',f'-outdir={build}',str(source)]
    else:
        raise RuntimeError('Install Tectonic or a TeX distribution with latexmk, then rerun this command.')
    result=subprocess.run(command,cwd=folder,env=environment,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (build/'compiler-output.txt').write_text(result.stdout)
    if result.returncode:
        print(result.stdout[-7000:],file=sys.stderr)
        raise RuntimeError(f'{kind} compilation failed; full log: {build}/compiler-output.txt')
    generated=build/f'{stem}.pdf'
    reader=PdfReader(generated)
    if not reader.pages:raise RuntimeError('Compiler produced an empty PDF')
    shutil.copy2(generated,folder/f'{stem}.pdf')
    package=folder/f'{stem}_latex.zip'
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in dependencies:archive.write(path,path.relative_to(folder))
        for name in ['LATEX_README.md','speaker_notes.md','slide_manifest.json']:
            if (folder/name).exists():archive.write(folder/name,name)
    log=(build/f'{stem}.log').read_text(errors='replace') if (build/f'{stem}.log').exists() else result.stdout
    warnings=[line for line in log.splitlines() if 'Overfull' in line or 'undefined' in line.lower()]
    print(f'{kind}: {len(reader.pages)} pages; {len(dependencies)} source/assets; {len(warnings)} layout/reference warnings')
    metadata=dict(kind=kind,engine=Path(command[0]).name,pages=len(reader.pages),
                  dependencies=[str(p.relative_to(PROJECT_ROOT)) for p in dependencies],warnings=warnings)
    (build/'build_summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def verify_source_package(kind, profile=None):
    """Compile an extracted ZIP with no repository data or Python imports."""
    folder, stem = document_paths(kind, profile)
    destination=PROJECT_ROOT/'tmp/latex/standalone'/(profile or '')/kind
    if destination.exists():shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with zipfile.ZipFile(folder/f'{stem}_latex.zip') as archive:
        archive.extractall(destination)
    environment=os.environ.copy()
    environment['TECTONIC_CACHE_DIR']=str(PROJECT_ROOT/'tmp/tectonic-cache')
    if shutil.which('tectonic'):
        command=['tectonic','--keep-logs',f'{stem}.tex']
    else:
        command=['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',f'{stem}.tex']
    result=subprocess.run(command,cwd=destination,env=environment,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (destination/'compiler-output.txt').write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f'Standalone {kind} source failed; inspect {destination}/compiler-output.txt')
    pages=len(PdfReader(destination/f'{stem}.pdf').pages)
    assert pages==len(PdfReader(folder/f'{stem}.pdf').pages)
    summary=dict(status='passed',kind=kind,pages=pages,
                 source_pack_sha256=hashlib.sha256((folder/f'{stem}_latex.zip').read_bytes()).hexdigest())
    (destination/'review.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'{kind}: extracted source ZIP compiles independently ({pages} pages)')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',choices=['all','report','presentation'],default='all')
    parser.add_argument('--verify-packages',action='store_true',help='Also compile each extracted standalone source ZIP')
    parser.add_argument('--profile', choices=['coke'], help='Build the target-specific materials')
    arguments=parser.parse_args()
    target=arguments.target
    for kind in ['report','presentation']:
        if target in ['all',kind]:
            compile_document(kind, arguments.profile)
            if arguments.verify_packages:verify_source_package(kind, arguments.profile)
