"""Render the authors' Hangul names as vector PDFs (pdflatex on this machine has no Korean font support).

Usage (repository root): python3 final_report/tools/make_names.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../figs")
FONT = "/usr/share/fonts/truetype/nanum/NanumMyeongjo.ttf"
plt.rcParams["pdf.fonttype"] = 42  # embed the TrueType font

for name, text in [("name_kim", "김성민"), ("name_cha", "차승준")]:
    prop = font_manager.FontProperties(fname=FONT, size=12)
    fig = plt.figure(figsize=(1, 0.3))
    fig.text(0, 0, text, fontproperties=prop)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.01, transparent=True)
    plt.close(fig)
    print("fig", name)
