# Team 8 · T09 · Diagnosing Terminal Placement Failures in Perturbed Humanoid Book Carrying

Code for the final report `team08_T09_final_report.pdf` (included at the top of this zip).
Authors: 김성민 (20214984), 차승준 (20223843). CSE 59358-01 3D Machine Intelligence, Fall 2026.

- Repository: https://github.com/chaseungjoon/3dv-project (public). The experiments are at commit `82cccaf` on `main`. The `final_report/` folder and this README were added after that commit.
- Baseline: SkillMimic-V2, https://github.com/Ingrid789/SkillMimic-V2 at commit `8e05ad7`. We vendored it into `repos/skillmimic-v2/` and changed it there. Changes from the original setting are listed in Sec. 4 of the report.
- This is a reduced experiment on one ParaHome clip (`place_book`). It does not reproduce the paper's numbers.

## Contents

| Path | What it is |
| --- | --- |
| `team08_T09_final_report.pdf` | Final report (CVPR format) |
| `final_report/` | LaTeX source of the report (`main.tex`, `appendix.tex`, `refs.bib`, CVPR style files), figures (`figs/`) and the scripts that draw them (`tools/`) |
| `scripts/` | One entry point per experiment (`run_*.sh`). Each prepares, runs, evaluates and writes a report, and resumes after an interruption |
| `repos/skillmimic-v2/` | Vendored SkillMimic-V2 with our environment (`environment_iteration/`, Fix6 is `iterations/fix-6/`) and experiment code (`experiments/<study>/`) |
| `repos/skillmimic-v2/experiments/reward_followup/`, `scripts/run_reward_followup.sh` | Follow-up evaluation (report Appendix E, Fig. 3, Fig. 7). Taken from the unmerged branch `step4-reward-followup` (commit `d0f3a5c`, pull request #3) |
| `repos/skillmimic-v2/experiments/runs/fix6_*/v1/main/` | Small result files of the four studies in the main text: `summary.json`, `REPORT.md`, `manifest.json`, `figures/`, plus the four evaluation videos used in Fig. 3 and Fig. 7 |
| `isaacgym-env/` | How we built PyTorch 2.4.1 for the RTX 5070 (sm_120) and set up Isaac Gym Preview 4 |
| `PROGRESS.md`, `PLAN.md`, `NEW_PLAN.md`, `H1_deep_*.md`, `BASELINE.md`, `archive/` ... | Experiment log and plans (Korean) |
| `README_ko.md` | The repository's original README (Korean) |

**Not included:** checkpoints (`*.pth`, `*.ckpt`), raw evaluation trajectories (`*.npz`), the ParaHome dataset, virtual environments, the Isaac Gym package and the PyTorch wheel. Also left out are the upstream demo media (`images/`, `skillmimic/data/videos/`), the large object meshes that `place_book` does not load (only `book.obj`, `desk.obj` and `book_fix/` are kept), and our earlier WristMimic baseline (`repos/t09-wristmimic/`). To run other clips, copy `skillmimic/data/assets/obj/` from upstream commit `8e05ad7`.

## Environment

- Linux, NVIDIA RTX 5070 (12 GB), CUDA 12.8.
- Python 3.8, Isaac Gym Preview 4, PyTorch `2.4.1+cu128sm120` built from source (`isaacgym-env/README.md`; build script and patch in `isaacgym-env/.toolchain/`).
- Python packages are pinned in `repos/skillmimic-v2/pyproject.toml` and `uv.lock`. Main ones: rl-games 1.1.4, gym 0.26.2, numpy 1.23.5, pytorch-lightning 1.9.0, trimesh 4.2.4, matplotlib 3.7.
- The report itself needs a TeX Live installation with `latexmk` and `pdflatex`. The figure scripts need Python 3 with matplotlib, numpy, Pillow and ffmpeg.

Setup:

```bash
# put Isaac Gym in isaacgym-env/isaacgym/ and the torch wheel in isaacgym-env/wheels/ first (see isaacgym-env/README.md)
cd repos/skillmimic-v2
uv sync
bash experiments/scripts/setup.sh   # links ParaHome scenes, trains the history encoder if missing
.venv/bin/python -c 'import isaacgym, torch; assert torch.cuda.is_available()'
```

## Data

- The `place_book` motion clip is in the repository: `repos/skillmimic-v2/skillmimic/data/motions/ParaHome/place_book/002_s6_place_book_2460_2610.pt` (150 frames).
- `setup.sh` downloads ParaHome `seq.zip` (Google Drive id `10MYSSM2H7f6g2n9nnXta48qmAhZ7r4yd`, about 2.7 GB) and keeps only scenes `s6`, `s10` and `s22` (87 MB), which the upstream code reads for furniture positions. Set `PARAHOME_SEQ` to reuse an existing copy.

## Checkpoints

We do not host checkpoints. Each can be regenerated with the commands below.

| Checkpoint | Produced by | Time on RTX 5070 |
| --- | --- | --- |
| History encoder `experiments/checkpoints/hist_encoder/parahome_hist60.ckpt` | `experiments/scripts/setup.sh` | minutes |
| Fix6 `environment_iteration/iterations/fix-6/runs/fix-6_s0/nn/fix-6_s0_00003000.pth` | `cd repos/skillmimic-v2 && bash run_book.sh` | 8.3 h |
| B0 (original B) | `scripts/run_terminal_ab.sh` | about 45 min |
| Retrained B policies used in the stage decomposition | `scripts/run_recovery_retrain.sh` | about 5.5 h |
| A, B, C (six lineages each) | `scripts/run_terminal_start.sh` | 7.1 h with evaluation |
| A′ and the selection arms | `scripts/run_terminal_branch.sh` | 13.5 h with evaluation |

Each B policy is fine-tuned from Fix6 epoch 3000 for 200 epochs (about 15 min, peak 7.0 GB). Run GPU jobs one at a time. Every script resumes when run again with the same command, and `--report-only` rebuilds its report from saved results on the CPU.

## Commands for each table and figure

Run from the repository root (the top of this zip) unless noted.

| Report item | Command |
| --- | --- |
| Paper-budget reproduction (Sec. 1, Table 2 first row) | `cd repos/skillmimic-v2 && bash run_paper_fix_full.sh --s0` (about 3.5 days) |
| Fix6 baseline numbers | `cd repos/skillmimic-v2 && bash run_book.sh`, then `bash environment_iteration/scripts/eval.sh` |
| Table 1 (reward vs. success test) | Definitions in `repos/skillmimic-v2/experiments/terminal_ab/core.py` (`terminal_bonus`) and `experiments/terminal_start/ts_train.py` (`terminal_bonus_no_slow`) |
| Table 2 (cost) | Times from `train_terminal.json` in each run folder and `environment_iteration/iterations/fix-6/runs/fix-6_s0/gpu.csv`. B's peak VRAM came from a 3-epoch rerun of one C training job, read with `nvidia-smi` |
| Table 3, Appendix Table 5 (switch timing) | `scripts/run_terminal_ab.sh`, `run_terminal_handoff_replay.sh`, `run_recovery_timing.sh` (add `--replicate` for the re-test), `run_recovery_ppo.sh`, `run_recovery_short_handoff.sh`, `run_recovery_separation.sh`, `run_recovery_moderate.sh`, `run_recovery_transfer.sh`, `run_recovery_switching_delay.sh` (`--confirm`, `--recovery-pilot`, `--grip-warning-replay`), `run_recovery_loss_lead_pilot.sh`, `run_recovery_retrain.sh` |
| Fig. 1, Appendix Table 6, Fig. 5 (stage decomposition, slow-book gate) | `scripts/run_terminal_diagnosis.sh` (1.8 h) |
| Table 4, Fig. 2 (main comparison) | `scripts/run_terminal_start.sh` (A, B, C) and `scripts/run_terminal_branch.sh` (A′ and the paired comparisons) |
| Sec. 6, Fig. 6, Appendix Table 8 (start-state selection) | `scripts/run_terminal_branch.sh` |
| Appendix Table 7 (per lineage) | Same two runs (`summary.json`: `stats`, `post`) |
| Fig. 3, Fig. 7, Appendix Table 9 (follow-up) | `scripts/run_reward_followup.sh` |
| All figures from the saved summaries (no GPU) | `python3 final_report/tools/make_figs_en.py` and `python3 final_report/tools/make_qualitative.py` |
| Hangul author names in the PDF | `python3 final_report/tools/make_names.py` |
| Report PDF | `cd final_report && latexmk -pdf main.tex` |

`make_figs_en.py` reads only the four `summary.json` files included under `repos/skillmimic-v2/experiments/runs/`, so every plotted figure can be redrawn without a GPU. Pass function names (for example `fig_bottleneck fig_2x2_col`) to draw a subset.
