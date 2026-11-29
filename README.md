# T09 휴머노이드 조작 복구 실험

Isaac Gym의 ParaHome `place_book`에서 시연을 따라 책을 옮기던 휴머노이드가 실패한 뒤 원래 과제를 끝낼 수 있는지 연구한다. SkillMimic-V2 **fix-6**을 기본 수행 정책으로 사용하고, 책을 든 뒤 경로를 벗어나거나 파지가 불안정해지는 상태를 다룬다.

복구 정책이 선택한 목표에 도달하면 fix-6에 제어권을 돌려준다. 후보별 최종 과제 성공 확률을 반복 rollout으로 학습하고, **같은 복구 정책에서 학습된 목표 선택(B4)과 거리 기반 목표 선택(B3)**을 비교한다. 첫 단계는 정상적으로 책을 든 상태에서 fix-6이 과제를 끝낼 수 있는지 확인하고, 동일한 실패 상태에서 복구 목표를 바꾸면 성공률이 달라지는지 측정하는 것이다. 현재 수치는 fix-6 기준 실험에서 얻었으며, 복구 방법의 성능은 실험 예정이다. [기준 결과](BASELINE.md) · [연구 계획](PLAN.md)

## 문서

| 문서 | 내용 |
| --- | --- |
| [PROPOSAL.md](PROPOSAL.md) | 복구 연구 질문, 가설과 범위 |
| [PLAN.md](PLAN.md) | 실험 순서, 단계별 진행 조건과 주평가 |
| [RECOVERABILITY_EXPERIMENT_PLAN.md](RECOVERABILITY_EXPERIMENT_PLAN.md) | 상세 프로토콜, 구현안과 계산 예산 |
| [TODO.md](TODO.md) | 현재 할 일과 완료 조건 |
| [BASELINE.md](BASELINE.md) | fix-6 설정, 측정 결과와 원자료 |
| [archive/](archive/README.md) | 이전 팀 제출본, 과제 회피·진행 보상 실험 기록 |

## 저장소 안내

아래 경로는 저장소 루트 기준이다.

| 경로 | 내용 |
| --- | --- |
| [`repos/skillmimic-v2/`](repos/skillmimic-v2/) | 이 프로젝트에서 쓰는 학습·평가 코드와 실행 스크립트 |
| [`repos/skillmimic-v2/skillmimic/`](repos/skillmimic-v2/skillmimic/) | 환경, 정책, 모션과 자산 |
| [`repos/skillmimic-v2/environment_iteration/`](repos/skillmimic-v2/environment_iteration/) | 환경 정의, 공통 평가 규칙, 분석·영상 도구 |
| [`repos/skillmimic-v2/environment_iteration/iterations/fix-6/`](repos/skillmimic-v2/environment_iteration/iterations/fix-6/) | fix-6의 `iteration.json`, `env.yaml`, 평가 결과 |
| [`repos/skillmimic-v2/experiments/`](repos/skillmimic-v2/experiments/) | ParaHome 설치, 인코더 학습, 이전 실험의 실행·분석 도구 |
| [`isaacgym-env/`](isaacgym-env/) | Isaac Gym Preview 4와 RTX 5070용 PyTorch 빌드 기록 |
| [`repos/parahome/`](repos/parahome/) · [`repos/t09-wristmimic/`](repos/t09-wristmimic/) | ParaHome 데이터 도구와 초기 WristMimic 실험 코드 |

## 실행 준비

기준 환경은 Linux, Python 3.8, Isaac Gym Preview 4, CUDA 지원 NVIDIA GPU다. RTX 5070 12 GB에서 PyTorch `2.4.1+cu128sm120`으로 실행했다. 패키지 설정은 [pyproject.toml](repos/skillmimic-v2/pyproject.toml)에 있다.

1. `uv`와 `unzip`을 준비한다. Isaac Gym은 `isaacgym-env/isaacgym/`에 풀고, 프로젝트 설정이 가리키는 PyTorch 휠을 `isaacgym-env/wheels/`에 둔다. 두 패키지는 로컬에서 준비한다. 빌드 경로와 CUDA 의존성은 [Isaac Gym 환경 기록](isaacgym-env/README.md)을 참고한다.
2. 저장소 루트에서 아래 명령을 실행한다. 준비 스크립트는 ParaHome 장면 `s6`, `s10`, `s22`를 연결하고, 인코더 체크포인트가 없으면 학습한다. 장면 파일이 없으면 약 2.7 GB를 내려받는다. 기존 장면 파일이 있다면 `PARAHOME_SEQ`에 그 경로를 지정한다.

```bash
cd repos/skillmimic-v2
uv sync
bash experiments/scripts/setup.sh
.venv/bin/python -c 'import isaacgym, torch; assert torch.cuda.is_available()'
```

기존 정책을 평가하려면 `environment_iteration/iterations/fix-6/runs/fix-6_s0/nn/`에 해당 체크포인트가 있어야 한다. 체크포인트와 NPZ 궤적은 로컬 산출물이다. 체크포인트가 없는 머신에서도 Git에 기록된 JSON, CSV, 그림으로 [기준 결과](BASELINE.md)를 볼 수 있다.

## fix-6 기준 학습과 평가

아래 명령은 `repos/skillmimic-v2/`에서 실행한다. 인자 없이 실행하면 fix-6을 선택한다.

```bash
# 기본 검증
bash environment_iteration/scripts/check.sh

# 임시 디렉터리에서 학습, 재개, 평가, 영상까지 확인
bash environment_iteration/scripts/check.sh --gpu

# 기준 설정으로 학습한 뒤 평가
bash run_book.sh

# 저장된 체크포인트 평가
bash environment_iteration/scripts/eval.sh
```

학습은 RTX 5070에서 약 8시간 걸렸다. `tmux`에서 실행하고, 중단되면 같은 명령으로 재개한다. 완료된 학습과 평가에는 기존 체크포인트와 평가 결과를 재사용한다. GPU 작업은 한 번에 하나씩 실행한다.

| 확인할 파일 | 위치 (`repos/skillmimic-v2/` 기준) |
| --- | --- |
| 환경·학습 인자 | `environment_iteration/iterations/fix-6/iteration.json`, `env.yaml` |
| 체크포인트·학습 로그 | `environment_iteration/iterations/fix-6/runs/fix-6_s0/` |
| 평가 JSON·로컬 NPZ | `environment_iteration/iterations/fix-6/eval/` |
| 집계 표·실패 분석·그림 | `environment_iteration/iterations/fix-6/analysis/e3000/` |
| 영상 목록·장면 이미지 | `environment_iteration/video/fix-6/` |

다른 기준 환경을 재현할 때는 스크립트에 `fix-N`을 명시한다. 새 기준 환경은 `bash environment_iteration/scripts/new_iteration.sh fix-9 "변경 내용"`처럼 아직 쓰지 않은 이름으로 만든다. 기본 부모는 fix-6이다. 이전 컵·책 실험은 `bash run_all.sh --legacy`로 실행할 수 있다. [보관 문서](archive/README.md)

## 복구 실험 준비

하루 안에 연구 방향을 판단하려면 위 실행 준비와 fix-6 3,000 epoch 체크포인트를 갖춘 뒤 저장소 루트에서 실행한다. GPU는 한 번에 한 작업이 사용한다.

```bash
./run_recoverability_mvp.sh
```

기본 실행 한도는 23시간이며, 모든 평가가 끝나면 종료한다. 기본 구성은 개발·평가 split 각각에 자연 실패와 충격 조건을 144회차씩 실행하고, 후보마다 최대 8회 이어서 수행한다. 첫 출력에 결과 폴더가 표시된다. 중단 후 같은 설정과 `--out /path/to/run`을 사용하면 완료된 평가부터 재사용한다. 실행 확인만 하려면 `./run_recoverability_mvp.sh --smoke`를 사용한다. 저장된 결과로 보고서만 다시 만들려면 `./run_recoverability_mvp.sh --report-only --out /path/to/run`을 실행한다.

1. **기준 재현.** 평가 규칙 v1의 정상·초기 교란 조건과 프레임 45·85 시작을 실행한다. 실제 rollout에서 안정적으로 책을 들었던 상태가 과제 끝까지 이어졌는지 확인한다.
2. **복구 목표 비교.** 자연 실패에서는 행동 이력을 맞추고, 책에 수평 충격을 가하기 직전에는 물리 상태와 history를 복제한다. 실패 시점에서 상태 일치를 검증한 뒤 현재·이전·이후 anchor와 그대로 진행하는 조건을 비교한다. 제어 조건을 복제해 물리 엔진의 반복 편차를 잰다.
3. **목표 선택 평가.** 같은 fix-6 위상 제어기를 사용해 거리 기반 선택, 학습된 기하·물리 상태 기반 선택과 경험적 oracle을 비교한다. 추정기 학습에는 개발 split을 쓰고 최종 비교는 독립 split의 시드, 충격 시점과 크기에서 수행한다.

결과는 기본적으로 `repos/skillmimic-v2/experiments/runs/fix6_recoverability/mvp_*/`에 저장한다. `REPORT.md`에서 판단과 신뢰구간, `summary.json`에서 수치, CSV와 NPZ에서 회차별 결과와 궤적을 확인한다. 연구용 PPO 복구 정책은 이 실험의 목표 선택 가능성이 확인된 뒤 학습한다. 이 MVP의 판단 범위는 fix-6 위상 제어기와 후보 목표 집합이다. [실행 목록](TODO.md) · [상세 실험 계획](RECOVERABILITY_EXPERIMENT_PLAN.md)
