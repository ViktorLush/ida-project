#!/usr/bin/env python3
"""Export the Coke report and LaTeX assets from verified experiment artifacts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.coke_materials import export_materials

if __name__ == '__main__':
    export_materials()
