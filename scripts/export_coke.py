#!/usr/bin/env python3
"""Export editable Coke report and slides from verified experiment artifacts."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['IDA_EXTENSION_PROFILE'] = 'coke'

from src.coke_materials import export_materials

if __name__ == '__main__':
    export_materials()
