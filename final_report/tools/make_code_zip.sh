#!/usr/bin/env bash
# Build the e-Class code zip: final_report/dist/team08_T09_final_code.zip
#   bash final_report/tools/make_code_zip.sh
# Contents: Git-tracked code and docs (minus checkpoints, raw trajectories, media, unused meshes and the earlier
# WristMimic baseline), the report source and PDF, the small result files of the four main studies, and the
# follow-up experiment code from the unmerged branch step4-reward-followup. See final_report/submission/README.md.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
name=team08_T09_final_code
out="$root/final_report/dist"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
dest="$stage/$name"
mkdir -p "$dest" "$out"

obj=repos/skillmimic-v2/skillmimic/data/assets/obj
# 1. Tracked files.
git ls-files -z -- . \
  ':!repos/t09-wristmimic' ':!repos/parahome' \
  ':!repos/skillmimic-v2/images' ':!repos/skillmimic-v2/skillmimic/data/videos' \
  ':!*.npz' ':!*.mp4' ':!*.gif' ":!$obj/*.obj" \
  ':!AGENTS.md' ':!**/AGENTS.md' ':!CLAUDE.md' ':!**/CLAUDE.md' \
  | tar --null -T - -cf - | tar -xf - -C "$dest"
# meshes that place_book loads
for f in book.obj desk.obj book_fix/box.obj; do
  mkdir -p "$dest/$obj/$(dirname "$f")"
  cp "$obj/$f" "$dest/$obj/$f"
done
cp -r "$obj/book_fix" "$dest/$obj/"

# 2. Follow-up experiment code (unmerged branch, pull request #3).
git archive step4-reward-followup repos/skillmimic-v2/experiments/reward_followup scripts/run_reward_followup.sh \
  | tar -xf - -C "$dest"

# 3. Small result files of the main studies (local outputs, ignored by Git).
runs=repos/skillmimic-v2/experiments/runs
for study in fix6_terminal_diagnosis fix6_terminal_start fix6_terminal_branch fix6_reward_followup; do
  src="$runs/$study/v1/main"
  mkdir -p "$dest/$src"
  for f in summary.json REPORT.md manifest.json figures; do
    [[ -e "$src/$f" ]] && cp -r "$src/$f" "$dest/$src/"
  done
done
mkdir -p "$dest/$runs/fix6_reward_followup/v1/main/videos"
for v in moderate_B0_slot003 moderate_reward_s52001_slot001 moderate_reward_s52001_slot003 moderate_reward_s52001_slot004; do
  cp "$runs/fix6_reward_followup/v1/main/videos/$v.mp4" "$dest/$runs/fix6_reward_followup/v1/main/videos/"
done

# 4. Report and README.
mkdir -p "$dest/final_report"
for f in main.tex appendix.tex refs.bib cvpr.sty ieeenat_fullname.bst team08_T09_final_report.pdf; do
  cp "final_report/$f" "$dest/final_report/"
done
cp -r final_report/figs final_report/tools "$dest/final_report/"
find "$dest/final_report" -name __pycache__ -type d -prune -exec rm -rf {} +
cp final_report/team08_T09_final_report.pdf "$dest/"
mv "$dest/README.md" "$dest/README_ko.md"
cp final_report/submission/README.md "$dest/README.md"

rm -f "$out/$name.zip"
(cd "$stage" && zip -qr -X "$out/$name.zip" "$name")
echo "$out/$name.zip"
du -h "$out/$name.zip"
