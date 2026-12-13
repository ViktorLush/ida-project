"""Preserve an existing Cannabis baseline once; never rewrite its snapshot."""
import json
import shutil
from src.config import PROJECT_ROOT
from src.experiments import sha256


def prepare_original_snapshot():
    """Make the preservation step reproducible on a clean original-results setup."""
    record=PROJECT_ROOT/'outputs/tables/original_snapshot.json'
    if record.exists():return record
    required=[PROJECT_ROOT/'outputs/tables/model_summary.csv',
              PROJECT_ROOT/'outputs/tables/single_attribute_summary.csv']
    if not all(p.exists() for p in required):
        raise FileNotFoundError('Reproduce the original Cannabis analyses first; see README setup and original-stage commands.')
    aliases={}
    for folder,names in [('reports',['ida_final_report.pdf','final_review.md']),
                         ('presentation',['ida_presentation.pdf','speaker_notes.md','slide_manifest.json'])]:
        archive=PROJECT_ROOT/folder/'original_cannabis';archive.mkdir(exist_ok=True)
        for name in names:
            source=PROJECT_ROOT/folder/name;destination=archive/name
            if not destination.exists():shutil.copy2(source,destination)
            aliases[str(source.relative_to(PROJECT_ROOT))]=destination
    paths=[]
    for folder in ['outputs/tables','outputs/figures','outputs/models']:
        base=PROJECT_ROOT/folder
        paths.extend(p for p in base.rglob('*')
                     if p.is_file() and p.name!='.gitkeep' and 'extensions' not in p.relative_to(base).parts)
    paths.append(PROJECT_ROOT/'configs/experiment.yaml')
    paths.extend(PROJECT_ROOT/p for p in aliases)
    snapshot={str(p.relative_to(PROJECT_ROOT)):sha256(aliases.get(str(p.relative_to(PROJECT_ROOT)),p)) for p in paths}
    record.write_text(json.dumps(snapshot,indent=2)+'\n')
    return record
