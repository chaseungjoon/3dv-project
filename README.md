# T09 휴머노이드 조작 복구 실험

Isaac Gym의 ParaHome `place_book`에서 책을 든 휴머노이드가 교란을 겪은 뒤 어떻게 원래 과제를 끝낼 수 있는지 연구한다. 현재 구성은 SkillMimic-V2 Fix6로 집기와 운반을 시작하고, 책을 안정적으로 든 상태에서 마지막 구간 정책에 제어를 넘긴다. 최종 성공은 책을 든 채 목표 위치 10 cm·방향 30° 이내를 10스텝 유지하는 것이다.

동일 슬롯 재생의 집기 후 충격 조건에서 **같은 Fix6 인계 19.8% → 마지막 구간 정책 인계 34.9%**로 최종 성공률이 올랐다. 정상 시작은 **21.4% → 28.1%**였고, 차이의 95% 신뢰구간에 0이 포함됐다. 다음 실험은 안정 상태에 제때 돌아오지 못하는 교란에서 기존 정책과 더 이른 인계를 비교한다. [실험 결과와 원자료](PLAN.md#완료한-실험)

## 문서

| 문서 | 내용 |
| --- | --- |
| [PROPOSAL.md](PROPOSAL.md) | 연구 질문, 확인한 결과와 남은 가설 |
| [PLAN.md](PLAN.md) | 실험별 수치, 다음 검증 순서와 학습 예상 시간 |
| [TODO.md](TODO.md) | 완료 항목과 다음 실행 목록 |
| [BASELINE.md](BASELINE.md) | 원본 Fix6 설정, 기준 성능과 원자료 |
| [상세 복구 프로토콜](repos/skillmimic-v2/experiments/recoverability/PROTOCOL.md) | 복구 PPO, 후보·라벨·추정기 설계와 장기 실험 예산 |
| [archive/](archive/README.md) | 이전 팀 제출본, 과제 회피·진행 보상 실험 기록 |

## 저장소 안내

아래 경로는 저장소 루트 기준이다.

| 경로 | 내용 |
| --- | --- |
| [`scripts/`](scripts/) | 실험별 실행 진입점 |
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

## 실험 실행

저장소 루트에서 실험에 해당하는 스크립트 하나를 실행한다. 각 스크립트가 해당 실험의 준비·실행·평가·보고서 생성을 처리한다. GPU 실험은 한 번에 하나씩 실행한다.

| 실험 | 실행 명령 | RTX 5070 소요 시간 |
| --- | --- | --- |
| 복구 목표 선택 MVP | `./scripts/run_recoverability_mvp.sh` | 약 20분 |
| 마지막 구간 보상 A/B | `./scripts/run_terminal_ab.sh` | 약 40~50분 예상 |
| 병렬 슬롯에서 정책 인계 | `./scripts/run_terminal_handoff.sh` | 약 4~6분 |
| 동일 슬롯에서 정책 인계 재생 | `./scripts/run_terminal_handoff_replay.sh` | 약 11분 |
| 불안정 구간 인계 시점 비교 | `./scripts/run_recovery_timing.sh` | 약 12~15분 예상 |

가장 최근 결과를 재현하려면 아래 명령을 실행한다. 같은 시작 상태에서 **원본 Fix6**, **같은 Fix6로 인계**, **마지막 구간 정책으로 인계**를 비교한다.

```bash
./scripts/run_terminal_handoff_replay.sh
```

인계 실험은 완료된 마지막 구간 A/B의 체크포인트를 사용한다. 새 A/B를 실행했다면 시작할 때 표시된 결과 폴더를 인계 스크립트의 `--training-run /path/to/run`으로 지정한다. 파일 설치 및 체크포인트 준비는 위 실행 준비 절을 따른다. [A/B 실행 안내](repos/skillmimic-v2/experiments/terminal_ab/README.md) · [인계 실행 안내](repos/skillmimic-v2/experiments/terminal_handoff/README.md) · [동일 슬롯 실행 안내](repos/skillmimic-v2/experiments/terminal_handoff_replay/README.md) · [인계 시점 비교 안내](repos/skillmimic-v2/experiments/recovery_timing/README.md)

- 인계 실험은 Ctrl+C 후 **같은 명령으로 재개**한다. 완료된 기록을 재사용하고 중단된 시드 또는 정책·시드만 다시 실행한다. 인계를 새로 평가하려면 `--out`으로 새 폴더를 지정한다.
- 복구 MVP와 A/B는 처음 생성된 결과 폴더를 같은 옵션의 `--out`으로 지정해 재개한다. A/B는 중단된 학습의 마지막 저장 체크포인트부터 이어 간다.
- `--smoke`는 축소 검증을 실행한다. 보고서는 결과 폴더의 `REPORT.md`에 있고, `--report-only --out /path/to/run`으로 저장된 결과를 다시 집계할 수 있다.
- 새 실험 진입점은 `scripts/`에 둔다. 내부 구현과 실험 전용 도구는 해당 실험 디렉터리에 둔다.
