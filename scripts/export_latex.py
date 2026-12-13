#!/usr/bin/env python3
"""Export verified report content and projector figures; do not rerun experiments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.latex_export import export_report,export_slide_figures
if __name__=='__main__':
    print(export_report())
    export_slide_figures()
    from src.latex_slides import export_slide_content
    manifest=export_slide_content()
    print(f"Exported LaTeX evidence: {manifest['main_slides']} main slides, {manifest['backup_slides']} supplements")
