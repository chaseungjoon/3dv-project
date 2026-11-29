# T09 휴머노이드 조작 실험

SkillMimic-V2가 시연을 따라 하도록 학습할 때, 책을 집거나 옮기는 행동을 줄이고도 더 높은 보상을 받는지 조사한다. 실험 대상은 Isaac Gym의 ParaHome `place_book`이며, 학습과 평가의 기준 환경은 **fix-6**이다.

## 문서

| 문서 | 내용 |
| --- | --- |
| [PROPOSAL.md](PROPOSAL.md) | 팀 제안서의 연구 질문, 가설과 연구 범위 |
| [PLAN.md](PLAN.md) | 비교할 체크포인트, 평가 규칙과 실험 순서 |
| [TODO.md](TODO.md) | 현재 할 일과 완료 조건 |
| [BASELINE.md](BASELINE.md) | fix-6 설정, 측정 결과와 원자료 |
| [archive/](archive/README.md) | 팀 제출본, 이전 제안서와 실험 기록 |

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

## 학습과 평가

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

다른 환경을 재현할 때는 스크립트에 `fix-N`을 명시한다. 새 환경은 `bash environment_iteration/scripts/new_iteration.sh fix-9 "변경 내용"`처럼 아직 쓰지 않은 이름으로 만든다. 기본 부모는 fix-6이다. 보상 비교나 탐색 평가의 산출물은 실험명과 학습 시드가 드러나는 별도 경로에 저장한다. 이전 컵·책 실험은 `bash run_all.sh --legacy`로 실행할 수 있다. [보관 문서](archive/README.md)
