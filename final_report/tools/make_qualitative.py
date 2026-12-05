"""Qualitative frames for the final report (moderate push; both rows of the main figure use evaluation slot 3, the same start state).

Reads the evaluation videos in repos/skillmimic-v2/experiments/runs/fix6_reward_followup/v1/main/videos
(local outputs, not in Git) and writes final_report/figs/qualitative.{pdf,png} and qualitative_fail.{pdf,png}.
Each video is 640x240: a 20 px text header, then two 320x220 views. We keep the book-following close-up view.
The distance and direction numbers in the labels are transcribed from that header.

Usage (repository root): python3 final_report/tools/make_qualitative.py
"""
import os
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEOS = os.path.join(HERE, "../../repos/skillmimic-v2/experiments/runs/fix6_reward_followup/v1/main/videos")
OUT = os.path.join(HERE, "../figs")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 7, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def grab(video, index):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "f.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(VIDEOS, video), "-vf",
                        f"select=eq(n\\,{index})", "-vframes", "1", path], check=True)
        image = Image.open(path).convert("RGB")
        image.load()
    return image.crop((320, 20, 640, 240))


def panel_grid(rows, name, width=3.35):
    ncol = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(width, width / ncol * 220 / 320 * len(rows) * 1.02))
    for r, (row_label, cells) in enumerate(rows):
        for c in range(ncol):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
            if c >= len(cells):
                ax.axis("off")
                continue
            video, index, text = cells[c]
            ax.imshow(grab(video, index))
            ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=5.2,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            if c == 0:
                ax.set_ylabel(row_label, fontsize=6.5)
    fig.subplots_adjust(wspace=0.03, hspace=0.04)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("fig", name)


def main():
    os.makedirs(OUT, exist_ok=True)
    panel_grid([
        ("C, lineage 52001", [
            ("moderate_reward_s52001_slot003.mp4", 101, "t=101 handoff\n71 cm, 64°"),
            ("moderate_reward_s52001_slot003.mp4", 179, "t=179 success\n9 cm, 30°"),
            ("moderate_reward_s52001_slot003.mp4", 299, "t=299 end\n12 cm, 30°"),
        ]),
        ("B0 (original B)", [
            ("moderate_B0_slot003.mp4", 101, "t=101 handoff\n71 cm, 66°"),
            ("moderate_B0_slot003.mp4", 179, "t=179 no success\n13 cm, 33°"),
            ("moderate_B0_slot003.mp4", 299, "t=299 end\n19 cm, 34°"),
        ]),
    ], "qualitative")
    panel_grid([
        ("C, slot 1", [
            ("moderate_reward_s52001_slot001.mp4", 96, "t=96 handoff\n86 cm, 80°"),
            ("moderate_reward_s52001_slot001.mp4", 129, "t=129 at position\n5 cm, 60°"),
            ("moderate_reward_s52001_slot001.mp4", 299, "t=299 end\n19 cm, 26°"),
        ]),
        ("C, slot 4", [
            ("moderate_reward_s52001_slot004.mp4", 171, "t=171 Fix6, no handoff\n22 cm, 30°"),
            ("moderate_reward_s52001_slot004.mp4", 199, "t=199 balance lost\n96 cm, 60°"),
            ("moderate_reward_s52001_slot004.mp4", 299, "t=299 book on floor"),
        ]),
    ], "qualitative_fail")

if __name__ == "__main__":
    main()
