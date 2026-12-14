"""Verify every original/quantified value against the unchanged source PDF tables."""
from __future__ import annotations
import json
import re
import numpy as np
import pandas as pd
from pypdf import PdfReader
from scripts.download_data import FILES, md5sum
from scripts.check_data import run_checks
from src.config import PROJECT_ROOT
from src.data import (DEMOGRAPHIC_COLS, DEMOGRAPHIC_CODE_MAPS, PSYCHOLOGICAL_COLS,
                      REAL_SUBSTANCE_COLS, SUBSTANCE_COLS, decode_demographic,
                      load_original, load_quantified)
from src.preprocessing import yearly_user_flag
from src.extension_config import TABLES, ensure_directories, extension_config


def documented_score_maps(path):
    """Extract exact (raw score, quantified value, count) triples from PDF tables."""
    pages = [p.extract_text() for p in PdfReader(path).pages]
    maps = {}
    for column,number,page in [("Nscore","5.6",22),("Escore","5.7",22),
                               ("Oscore","5.8",23),("Ascore","5.9",23),
                               ("Cscore","5.10",24),("SS","5.11",24),
                               ("Impulsivity","5.12",24)]:
        block = pages[page].split(f"Table {number}:",1)[1].split("Descriptive statistics",1)[0]
        if column in ["SS","Impulsivity"]:
            triples = [(int(score),float(value),int(count)) for value,score,count in
                       re.findall(r"(-?\d+\.\d+)\s+(\d{1,2})\s+(\d{1,4})\s+[\d.]+%",block)]
        else:
            triples = [(int(score),float(value),int(count)) for score,count,value in
                       re.findall(r"(?<![\d.])(\d{1,2})\s+(\d{1,4})\s+(-?\d+\.\d+)",block)]
        if not triples or sum(c for _,_,c in triples) != 1885:
            raise ValueError(f"PDF table extraction/count check failed: {column}")
        maps[column] = {score:dict(quantified=value,count=count) for score,value,count in triples}
    return maps


def original_demographic_maps():
    """Use Chapter 4 source codes with the canonical English category labels."""
    codes = {"Age":[f"Ag{i}" for i in range(1,7)],
             "Education":[f"Ed{i}" for i in range(1,10)],"Gender":["F","M"],
             "Country":["AU","CA","NZ","OT","IE","UK","US"],
             "Ethnicity":["AS","BL","BA","WA","WB","OT","WH"]}
    return {col:dict(zip(codes[col],DEMOGRAPHIC_CODE_MAPS[col].values())) for col in codes}


def balance_ranking(frame):
    """Rank real substances by observed yearly distance from equal class sizes."""
    table = pd.DataFrame([dict(target=col,n_user=int(yearly_user_flag(frame[col]).sum()),
                               n_nonuser=int((1-yearly_user_flag(frame[col])).sum()),
                               user_fraction=float(yearly_user_flag(frame[col]).mean()))
                          for col in REAL_SUBSTANCE_COLS])
    table["distance_from_half"] = (table.user_fraction-.5).abs()
    table = table.sort_values(["distance_from_half","target"]).reset_index(drop=True)
    table.insert(0,"balance_rank",np.arange(1,len(table)+1))
    return table


def run_additional_audit():
    """Fail on invalid values; record plausible anomalies without automatic deletion."""
    ensure_directories()
    raw = load_quantified(); original = load_original()
    integrity = {s["name"]:md5sum(PROJECT_ROOT/"data/raw"/s["name"])==s["md5"] for s in FILES}
    assert all(integrity.values())
    initial = run_checks()["summary"]
    assert initial["ok"]
    issues = []; results = []
    assert original.ID.equals(raw.ID)
    assert np.isfinite(raw.iloc[:,:13].to_numpy()).all()
    for column,mapping in original_demographic_maps().items():
        unknown = int((~original[column].isin(mapping)).sum())
        expected = original[column].map(mapping)
        decoded = decode_demographic(raw[column],column)
        mismatch = int(expected.ne(decoded).sum())
        results.append(dict(attribute=column,unknown_original_values=unknown,
                            original_quantified_mismatches=mismatch,documentation_count_mismatches=0))
        if unknown or mismatch:issues.append(f"{column}: category/code mismatch")
    maps = documented_score_maps(PROJECT_ROOT/"data/raw/DBDescription.pdf")
    for column in PSYCHOLOGICAL_COLS:
        values = original[column].str.extract(r"^(?:S|SS|I)(\d+)$",expand=False)
        if values.isna().any():raise ValueError(f"Malformed original {column} code")
        scores = values.astype(int)
        mapping = maps[column]
        expected = scores.map({k:v["quantified"] for k,v in mapping.items()})
        mismatch = int((~np.isclose(raw[column],expected,atol=5e-6,rtol=0)).sum())
        counts = scores.value_counts().to_dict()
        count_mismatches = sum(counts.get(k,0)!=v["count"] for k,v in mapping.items())
        unknown = int((~scores.isin(mapping)).sum())
        results.append(dict(attribute=column,unknown_original_values=unknown,
                            original_quantified_mismatches=mismatch,
                            documentation_count_mismatches=count_mismatches))
        if unknown or mismatch or count_mismatches:issues.append(f"{column}: score/code/count mismatch")
    response_mismatches = int(raw[SUBSTANCE_COLS].ne(original[SUBSTANCE_COLS]).to_numpy().sum())
    if response_mismatches:issues.append("Original and quantified recency labels disagree")
    ranking = balance_ranking(raw)
    cfg = extension_config()
    assert set(cfg["targets"]).issubset(ranking.target)
    if cfg["balance_ranking"] == "absolute_distance_from_half":
        assert ranking.target.head(len(cfg["targets"])).tolist() == cfg["targets"]
    ranking.to_csv(TABLES/"balance_ranking.csv",index=False)
    pd.DataFrame(results).to_csv(TABLES/"value_audit.csv",index=False)
    (TABLES/"documented_score_maps.json").write_text(json.dumps(maps,indent=2)+'\n')
    age = decode_demographic(raw.Age,"Age")
    education = decode_demographic(raw.Education,"Education")
    young_doctorate = age.eq("18-24") & education.eq("Doctorate degree")
    quality = dict(status="passed" if not issues else "failed",issues=issues,
                   raw_md5_matches=integrity,response_mismatches=response_mismatches,
                   n_rows=len(raw),n_columns=raw.shape[1],
                   missing_quantified=int(raw.isna().sum().sum()),
                   missing_original=int(original.isna().sum().sum()),
                   semeron_any_use=int(raw.Semer.ne("CL0").sum()),
                   young_doctorate_count=int(young_doctorate.sum()),
                   source_note="Tables 4.1-4.11 and 5.1-5.12; Meth is methadone in Figshare documentation.",
                   logical_limits=["One mutually exclusive recency response per substance, with valid CL0-CL6 codes.",
                                   "No dates, quantities or validated cross-drug constraints support further temporal/combination checks.",
                                   "Unusual age/education combinations and legitimate extreme scores are not impossible by documented rules.",
                                   "Eight Semeron endorsements are possible overclaiming flags, not proof which records are invalid."])
    (TABLES/"additional_audit.json").write_text(json.dumps(quality,indent=2)+'\n')
    if issues:raise ValueError(issues)
    return ranking,quality
