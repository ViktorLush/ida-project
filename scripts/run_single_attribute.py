#!/usr/bin/env python3
"""Execute Stage 6 with the protocol fixed in Stage 5."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import load_quantified
from src.preprocessing import analysis_frame
from src.single_attribute import run_single_attributes
if __name__ == "__main__":
    print(run_single_attributes(analysis_frame(load_quantified())).to_string(index=False))
