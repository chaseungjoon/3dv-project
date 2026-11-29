#!/usr/bin/env bash
# 이전 컵·책·주전자 실험 결과를 프로젝트 루트의 archive/에 기록한다.
#   bash write_results.sh
# 기존 문서는 덮어쓰지 않는다: BASELINE_SKILLMIMIC.md가 없으면 그 이름으로, 있으면 BASELINE_SKILLMIMIC_2.md, _3.md, ...
#   (가장 큰 번호 + 1). 그림도 문서마다 따로 (baseline_curves_N.png). 표(csv)는 최신 것만.
# GPU를 쓰지 않는다 (수 초). 학습 중에 실행해도 된다: 끝나지 않은 run은 상태와 이어서 할 명령을 적는다.
# 그림은 archive/에, 최신 CSV는 experiments/results/tables/에 쓴다. --out <경로>로 새 문서의 위치를 지정할 수 있다.
source "$(dirname "${BASH_SOURCE[0]}")/experiments/scripts/_common.sh"
"$PY" experiments/tools/write_results.py "$@" 2>&1 | grep -v -i warn
