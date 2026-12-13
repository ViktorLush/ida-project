#!/usr/bin/env python3
"""Archive original evidence and record its hashes before additional runs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.extension_preservation import prepare_original_snapshot
if __name__=='__main__':print(prepare_original_snapshot())
