#!/usr/bin/env python3
"""Execute notebooks in fresh kernels from this environment, without global installs."""
from __future__ import annotations
import json
import os
import sys
import tempfile
import argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import nbformat
from nbclient import NotebookClient
from src.config import PROJECT_ROOT


def main():
    """Regenerate supporting notebook outputs in stage order, aborting on errors."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=['original','extension','all'],default='original')
    group=parser.parse_args().group
    os.environ.setdefault('MPLCONFIGDIR',str(PROJECT_ROOT/'tmp/matplotlib'))
    os.environ.setdefault('IPYTHONDIR',str(PROJECT_ROOT/'tmp/ipython'))
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('OMP_NUM_THREADS','1')
    (PROJECT_ROOT/'tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ida-kernel-',dir=PROJECT_ROOT/'tmp') as tmp:
        kernel=Path(tmp)/'kernels/ida-project'
        kernel.mkdir(parents=True)
        (kernel/'kernel.json').write_text(json.dumps(dict(
            argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
            display_name='IDA project',language='python')))
        previous=os.environ.get('JUPYTER_PATH','')
        os.environ['JUPYTER_PATH']=tmp+(os.pathsep+previous if previous else '')
        for path in sorted((PROJECT_ROOT/'notebooks').glob('[0-9][0-9]_*.ipynb')):
            number=int(path.name[:2])
            if group=='original' and number>4:continue
            if group=='extension' and number<=4:continue
            print(f'Executing {path.name}',flush=True)
            notebook=nbformat.read(path,as_version=4)
            client=NotebookClient(notebook,timeout=1200,kernel_name='ida-project',
                                  resources={'metadata':{'path':str(PROJECT_ROOT)}})
            client.execute()
            nbformat.write(notebook,path)
            print(f'Passed {path.name}',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
