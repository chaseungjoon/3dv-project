# T09 휴머노이드 책 운반 종단 배치 실험

Isaac Gym의 ParaHome `place_book`에서 책을 운반하는 휴머노이드를 연구한다. SkillMimic-V2의 기본 정책 Fix6로 책을 집고 운반을 시작하고, 운반이 흔들리면 마지막 위치와 방향을 맞추는 정책 B로 넘긴다. 최종 성공은 책을 든 채 목표 위치 10 cm, 방향 30° 이내를 10스텝 연속 유지하는 것이다.

전환 시점 연구에서는 중간 세기 교란에서 즉시 B가 안정 후 B보다 자주 성공했지만(전체 576회 중 25.0% 대 21.9%), 전환을 더 당기거나 실제 전환 상태로 B를 다시 학습해도 확실한 개선은 없었다. 대신 같은 설정으로 다시 학습한 B의 최종 성공이 학습 seed에 따라 0.1~29.1%로 갈렸다. 단계별로 나눠 보니 이 차이는 목표 위치에 도달한 뒤의 방향 맞추기와 10스텝 유지에서 났다. 학습 보상의 유지 점수에서 평가 기준에 없는 '느린 책' 조건 하나를 빼자, 최종 성공이 학습 seed 6개 모두에서 올랐다(14.0% → 36.9%, seed sd 11.3%p → 4.2%p). 보상만 바꿔도 대부분의 효과가 났고, 새 B는 교란 없는 전체 과제에서도 기존 B·Fix6 단독보다 높았다(56.7% 대 40.4%·19.2%). [진행 기록](PROGRESS.md#18-4단계--보상-변경의-효과-범위) [연구 계획](PLAN.md) · [완료 실험](PLAN.md#완료한-실험)

## 문서

| 문서 | 내용 |
| --- | --- |
| [NEW_PLAN.md](NEW_PLAN.md) | 종단 배치 연구의 원안과 전체 설계 |
| [PROPOSAL.md](PROPOSAL.md) | 연구 질문, 확인한 결과와 남은 가설 |
| [PLAN.md](PLAN.md) | 가설, 완료 실험 기록, 단계별 평가·판정 기준 |
| [TODO.md](TODO.md) | 완료 항목과 다음 실행 목록 |
| [BASELINE.md](BASELINE.md) | 원본 Fix6 설정, 기준 성능과 원자료 |
| [이전 복구 프로토콜](repos/skillmimic-v2/experiments/recoverability/PROTOCOL.md) | 별도 복구 동작과 목표 선택을 다시 검토할 때 참고할 설계 |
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

## 지금 할 일

NEW_PLAN 1~4단계를 마쳤다. 다음은 성공이 몰린 방향 30° 경계의 여유를 늘리고 적용 범위를 확인하는 5단계 후보이며 검토 승인 뒤 시작한다. [5단계 후보](PLAN.md#5단계-후보-검토-승인-필요) · [체크리스트](TODO.md)

4단계(보상 단독 군 D 6회 학습 + 교란 없음·중간 세기 전체 과제 평가 + 영상)는 아래 명령으로 다시 실행한다(RTX 5070 약 4.5시간). 2·3단계 결과 폴더가 있어야 한다. 중단 후 같은 명령으로 재개하고, `--report-only`는 CPU에서 보고서만 다시 만든다. [실행과 재개 방법](repos/skillmimic-v2/experiments/reward_followup/README.md)

```bash
./scripts/run_reward_followup.sh
```

## 완료 실험 재현

저장소 루트에서 실험에 해당하는 스크립트 하나를 실행한다. 각 스크립트가 해당 실험의 준비·실행·평가·보고서 생성을 처리한다. GPU 실험은 한 번에 하나씩 실행한다.

| 실험 | 실행 명령 | RTX 5070 소요 시간 또는 실행 안내 |
| --- | --- | --- |
| 복구 목표 선택 MVP | `./scripts/run_recoverability_mvp.sh` | 약 20분 |
| 마지막 구간 보상 A/B | `./scripts/run_terminal_ab.sh` | 약 40~50분 예상 |
| 병렬 슬롯에서 정책 인계 | `./scripts/run_terminal_handoff.sh` | 약 4~6분 |
| 동일 슬롯에서 정책 인계 재생 | `./scripts/run_terminal_handoff_replay.sh` | 약 11분 |
| 불안정 구간 인계 시점 비교 | `./scripts/run_recovery_timing.sh` | 약 12~15분 예상 |
| 별도 복구 정책 파일럿 | `./scripts/run_recovery_ppo.sh` | [실행 안내](repos/skillmimic-v2/experiments/recovery_ppo/README.md) |
| 짧은 복구 정책 적용 후 B로 인계 | `./scripts/run_recovery_short_handoff.sh` | [실행 안내](repos/skillmimic-v2/experiments/recovery_short_handoff/README.md) |
| 책과 손목 거리 신호 비교 | `./scripts/run_recovery_separation.sh` | [실행 안내](repos/skillmimic-v2/experiments/recovery_separation/README.md) |
| 중간 세기 교란에서 즉시 B 평가 | `./scripts/run_recovery_moderate.sh` | [실행 안내](repos/skillmimic-v2/experiments/recovery_moderate/README.md) |
| B 학습 시작 상태 재학습 비교 | `./scripts/run_recovery_retrain.sh` | [실행 안내](repos/skillmimic-v2/experiments/recovery_retrain/README.md) |
| 1단계 종단 배치 실패 분해 | `./scripts/run_terminal_diagnosis.sh` | 약 1.8시간, [실행 안내](repos/skillmimic-v2/experiments/terminal_diagnosis/README.md) |
| 2·3단계 종단 시작 상태·보상 한 항 | `./scripts/run_terminal_start.sh` | 약 7시간, [실행 안내](repos/skillmimic-v2/experiments/terminal_start/README.md) |
| 4단계 보상 변경의 효과 범위 | `./scripts/run_reward_followup.sh` | 약 4.5시간, [실행 안내](repos/skillmimic-v2/experiments/reward_followup/README.md) |

인계 실험은 완료된 마지막 구간 A/B의 체크포인트를 사용한다. `--training-run`을 받는 인계 스크립트에서는 새 A/B 결과 폴더를 그 옵션에 전달한다. [A/B 실행 안내](repos/skillmimic-v2/experiments/terminal_ab/README.md) · [인계 실행 안내](repos/skillmimic-v2/experiments/terminal_handoff/README.md) · [동일 슬롯 실행 안내](repos/skillmimic-v2/experiments/terminal_handoff_replay/README.md) · [인계 시점 비교 안내](repos/skillmimic-v2/experiments/recovery_timing/README.md)

- 인계 실험은 Ctrl+C 후 **같은 명령으로 재개**한다. 완료된 기록을 재사용하고 중단된 시드 또는 정책·시드만 다시 실행한다. 인계를 새로 평가하려면 `--out`으로 새 폴더를 지정한다.
- 복구 MVP와 A/B는 처음 생성된 결과 폴더를 같은 옵션의 `--out`으로 지정해 재개한다. A/B는 중단된 학습의 마지막 저장 체크포인트부터 이어 간다.
- 실험별 지원 옵션은 `--help`로 확인한다. `--smoke`가 있는 실험에서는 축소 검증을 실행할 수 있다. 보고서는 결과 폴더의 `REPORT.md`에 있고, `--report-only --out /path/to/run`으로 저장된 결과를 다시 집계할 수 있다.
- 새 실험 진입점은 `scripts/`에 둔다. 내부 구현과 실험 전용 도구는 해당 실험 디렉터리에 둔다.
