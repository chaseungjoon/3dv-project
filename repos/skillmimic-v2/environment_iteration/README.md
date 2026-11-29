# environment_iteration

**Fix-6 is the project baseline for SkillMimic-V2 `place_book`.** The commands below use its task, configuration, assets, and reference motion by default. Pass an iteration explicitly to reproduce a different environment. New iterations branch from fix-6 unless `--from` selects a different parent.

At epoch 3,000, fix-6 lifted the book in 96/96 clean stochastic episodes. Strict success was 1/96 (95% Wilson interval 0–6%) and 0/96 with object perturbations (0–4%). The environment loop's strict-success target was 70%. [Fix-6 report](iterations/fix-6/analysis/e3000/REPORT.md) · [Status](STATUS.md) · [Protocol and loop](LOOP.md) · [Agent instructions](AGENTS.md)

Commands (from `repos/skillmimic-v2/`):

| step | who | command | time |
|---|---|---|---|
| train, then evaluate and analyze | human, in tmux | `bash run_book.sh` or `bash environment_iteration/scripts/train.sh` | ~8 h |
| ...interrupted? | human | the same command again (continues from the newest checkpoint) | |
| evaluate + analyze again | either | `bash environment_iteration/scripts/eval.sh` | ~6 min |
| re-analyze from stored traces | either | `bash environment_iteration/scripts/analyze.sh` | seconds |
| render requested clips | either | `bash environment_iteration/scripts/video.sh` | ~2 min |
| render an ad hoc window | either | `bash environment_iteration/scripts/video.sh --cell stoch --seed 101 --window 60:110` | ~1 min |
| start the next iteration | agent | `bash environment_iteration/scripts/new_iteration.sh fix-(n+1) "change"` | instant |
| results table | either | `bash environment_iteration/scripts/status.sh` | instant |
| tests | agent | `bash environment_iteration/scripts/check.sh [--gpu [fix-N]]` | 15 s / ~6 min |

`bash run_all.sh` also runs the current `place_book` baseline. Use `bash run_all.sh --legacy` or `bash run_book.sh --legacy` for the October reproductions. The cup and kettle launchers and the paper-budget, task-avoidance v2, and progress-reward scripts belong to earlier studies with their own setups.

Where to look after a run: `iterations/fix-n/analysis/e3000/REPORT.md` (numbers, failure modes, learning curve),
`video/fix-n/<rollout>/INDEX.md` (clips and what to look for), `iterations/fix-n/ITERATION.md` (changes and
conclusions). Write your observations from the videos into ITERATION.md §7.

Environment variables (rarely needed): `EI_ALLOW_CHANGED=1` resume although the code changed (train.sh),
`EI_KEEP_ALL=1` keep every checkpoint (~13 GB / iteration), `EI_FORCE_GPU=1` skip the "training is running" guard.
