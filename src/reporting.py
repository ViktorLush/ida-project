"""Shared evidence loading and compact PDF layout helpers for report and slides."""
from __future__ import annotations

import json
from html import escape
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle, Image
from src.config import PROJECT_ROOT

NAVY=colors.HexColor("#102a43")
TEAL=colors.HexColor("#087f75")
PALE=colors.HexColor("#edf5f5")
GRAY=colors.HexColor("#526575")
NAMES={"logistic":"Logistic regression","forest":"Random forest", "svm":"RBF SVC","baseline":"Majority baseline"}


def load_evidence():
    """Use generated result files as the single numeric source for deliverables."""
    t=PROJECT_ROOT/"outputs/tables"
    evidence={key:pd.read_csv(t/name) for key,name in {
        "models":"model_summary.csv", "singles":"single_attribute_summary.csv",
        "importance":"permutation_importance.csv", "groups":"subgroup_errors.csv",
        "rates":"eda_category_rates.csv", "effects":"eda_score_effects.csv",
        "eigenvalues":"pca_eigenvalues.csv", "balance":"eda_class_balance.csv"}.items()}
    for key,name in {"pca":"pca_summary.json","recommendation":"recommendation.json",
                     "sensitivity":"sensitivity_summary.json","checks":"data_checks.json",
                     "manifest":"run_manifest.json"}.items():
        evidence[key]=json.loads((t/name).read_text())
    evidence["best"]=evidence["models"].set_index("experiment").loc[evidence["recommendation"]["model"]]
    return evidence


def styles():
    """Use a restrained academic hierarchy and readable body text."""
    s=getSampleStyleSheet()
    s.add(ParagraphStyle(name="Body",fontName="Helvetica",fontSize=10.4,leading=14.5,
                         spaceAfter=8,textColor=NAVY))
    s.add(ParagraphStyle(name="SmallNote",fontName="Helvetica",fontSize=8.5,leading=11.5,
                         spaceAfter=6,textColor=GRAY))
    s.add(ParagraphStyle(name="TitleIDA",fontName="Helvetica-Bold",fontSize=27,leading=32,
                         spaceAfter=18,textColor=NAVY))
    s.add(ParagraphStyle(name="HeadingIDA",fontName="Helvetica-Bold",fontSize=18,leading=23,
                         spaceAfter=14,textColor=TEAL))
    s.add(ParagraphStyle(name="SubIDA",fontName="Helvetica-Bold",fontSize=12,leading=16,
                         spaceBefore=8,spaceAfter=7,textColor=NAVY))
    return s


def paragraph(text,style=None):
    """Escape text for safe ReportLab markup and normalise punctuation."""
    text=str(text).replace("–","-").replace("—","-").replace("’","'")
    return Paragraph(escape(text).replace("\n","<br/>"),style or styles()["Body"])


def evidence_table(headers,rows,widths,font_size=9):
    """Wrap long table cells and repeat headers across page breaks."""
    cell=ParagraphStyle(name="cell",fontName="Helvetica",fontSize=font_size,
                         leading=font_size+3,textColor=NAVY)
    head=ParagraphStyle(name="head",parent=cell,fontName="Helvetica-Bold",textColor=colors.white)
    data=[[paragraph(v,head) for v in headers]]
    data.extend([[paragraph(v,cell) for v in row] for row in rows])
    t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),TEAL), ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,PALE]),
        ("LEFTPADDING",(0,0),(-1,-1),7), ("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LINEBELOW",(0,0),(-1,0),.5,TEAL),
    ]))
    if len(rows)>25:
        t.setStyle(TableStyle([("TOPPADDING",(0,0),(-1,-1),3),
                               ("BOTTOMPADDING",(0,0),(-1,-1),3)]))
    return t


def figure(name,width,max_height=None):
    """Preserve figure aspect ratio and fit it within a report page."""
    path=PROJECT_ROOT/"outputs/figures"/f"{name}.png"
    with PILImage.open(path) as im: w,h=im.size
    height=width*h/w
    if max_height and height>max_height:
        width*=max_height/height
        height=max_height
    return Image(str(path),width=width,height=height,hAlign="CENTER")
