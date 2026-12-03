# 2·3단계 · 종단 상태 시작점과 보상 한 항

[NEW_PLAN.md 5절](../../../../NEW_PLAN.md#5-2단계-종단-상태-시작점의-효과-검증)(H2)과 [6절](../../../../NEW_PLAN.md#6-3단계-보상-가설의-최소-비교)(H3)을 한 번의 고정된 실행으로 수행합니다. [1단계](../terminal_diagnosis/README.md)에서 학습 seed 간 최종 성공 차이는 목표 위치 이후(방향·유지)에서 생겼습니다.


**결과(main):** 최종 성공 A 5.0%, B 14.0%, C 36.9%. H2(B − A) +9.0%p [−5.1, +21.3] 불확실, H3(C − B) +23.0%p [+14.8, +30.7] 6/6 seed 효과 있음. [보고서](../runs/fix6_terminal_start/v1/main/REPORT.md)
## 비교군

| 군 | 학습 시작 상태(466개) | 보상 |
|---|---|---|
| A 전환 상태 | 기존 집기 후 233 + 실제 D0 전환 233 (이전 재학습의 `real` bank 그대로) | 기존 B |
| B 종단 상태 | 같은 집기 후 233 + 전환 116 + 목표 근처 실제 상태 117 | 기존 B |
| C 종단+보상 | B와 같음 | 10스텝 유지 항에서 '책이 느릴 것' 조건만 제거 |

- 세 군 모두 Fix6 epoch 3000에서 PPO 200 epoch, 1024 env, 112스텝 episode, minibatch 16384, 종단 보상 가중치 0.60, 마지막 체크포인트를 씁니다. 체크포인트 선택은 하지 않습니다.
- H2 = B − A, H3 = C − B. 한 비교에서 한 가지 요인만 다릅니다.
- 학습 seed는 새 52001–52006(군당 6개)이고 세 군이 같은 seed를 씁니다. 평가 seed는 새 79001–79024, 집기 후 정상 조건 seed는 79101–79104입니다.

## 목표 근처 상태(결과를 보기 전에 정함)

- 이전 정책 13개(B0 + 재학습 12개)마다 새 seed(78001–78013) 하나로 D0 폐루프(Fix6 → 해당 정책)를 돌립니다.
- 인계 뒤 책을 들고 있고(손목 ≤ 0.30 m, 책 ≥ 책상 + 0.05 m, 골반 ≥ 0.50 m), 살아 있고, 책이 목표에서 0.30 m 안이며, 아직 10스텝 성공 전인 스텝을 후보로 둡니다. 회차마다 후보 중 하나를 균등 무작위로 저장합니다(reservoir sampling). 따라서 성공 직전 상태만이 아니라 방향·속도가 다른 미완료 상태가 섞입니다.
- 몸·책 상태와 속도, 관절, 정책이 다음에 읽을 관측, 관측 이력(60 × 394), 관측 위상을 함께 저장합니다. 위상은 시연 마지막 프레임 149에서 고정되므로 bank 프레임도 149를 넘지 않습니다.
- 모든 수집 job을 돌린 뒤 `select_seed`로 117개를 무작위로 고릅니다. 117개가 안 되면 학습 전에 멈춥니다.

## 보상 한 항(C)

기존 종단 보상은 `0.55·근접 + 0.20·근접·방향 + 0.25·유지`이고, 유지 항의 연속 카운트는 `보유 & 10 cm & 30° & 책 속도 ≤ 0.20 m/s & 각속도 ≤ 1.2 rad/s`일 때만 오릅니다. 1단계 반복 실행에서 B0가 성공 조건(보유·10 cm·30°)을 만족한 평가 스텝의 75%가 속도 조건에서 탈락했고, 유지 항이 만점이 된 스텝은 0.0%였습니다. 30°·10 cm 경계를 직접 보상하는 항은 유지 항뿐인데 거의 켜지지 않았고, 최종 성공 판정에는 속도 조건이 없습니다. C는 속도 조건만 제거하고 나머지 항과 가중치는 그대로 둡니다.

## 판정 규칙

- 주 지표: D0 폐루프 전체 시작 회차(72 교란 시작 × 평가 seed 24개)의 최종 성공(인계 후 10 cm·30°·10스텝 연속).
- 효과: 학습 seed 평균 차이의 95% bootstrap 구간(학습 seed는 짝지어, 평가 seed는 공통으로 복원 추출, 10,000회)이 0보다 크고, 6개 중 4개 이상 seed에서 개선.
- 보호 기준: 집기 평균 하락 ≤ 2%p, 위치 도달 평균 하락 ≤ 5%p.
- 보조: 위치 도달, 방향 | 위치, 성공 | 위치, 최장 유지, 바닥 접촉, 낙상, 놓침, 교란 없는 집기 후 상태(기존 B 시험 233개 × seed 4개)의 성공, 학습 seed 간 퍼짐과 1단계 분산 분해.

## 구현

- `ts_config.py`: 고정 설정·seed·판정 규칙, manifest. `ts_bank.py`: bank 생성과 정책별 학습 폴더. `ts_sim.py`: 목표 근처 상태 수집과 D0 평가(`retrain_sim.evaluate` 재사용). `ts_train.py`: 기존 `terminal_ab/worker.py`를 바꾸지 않고, 프로세스 안에서 `core.START_MAX = 149`와 보상 함수만 바꾼 뒤 실행합니다. 학습 첫 reset에서 bank 전체의 복원 오차 ≤ 1e-4 검사를 그대로 통과해야 합니다. `ts_run.py`: 순서·재개. `ts_report.py`: 보고서.
- 고정 입력(`ts_config.py`, `ts_bank.py`, `ts_sim.py`, `ts_train.py`, 재사용하는 `retrain_config.py`, `retrain_sim.py`, `terminal_ab/{core,task,worker}.py`)의 checksum이 manifest에 들어갑니다. 바뀌면 실행이 멈춥니다.

## 준비물

- `runs/fix6_recovery_retrain/v1/main`(재학습 bank, 이전 정책 체크포인트)
- `runs/fix6_terminal_ab/terminal_ab_20261130_031138_560836`(기존 B와 시험 bank)
- `repos/skillmimic-v2/.venv`, GPU 1개

## 실행

저장소 루트에서 실행합니다.

```bash
scripts/run_terminal_start.sh --dry-run        # CPU 점검, job 수·예상 시간
scripts/run_terminal_start.sh --smoke          # 수집 1, 작은 학습 3, 평가 4 (약 15분)
scripts/run_terminal_start.sh                  # 수집 13, 학습 18, 평가 456 (RTX 5070 약 7시간, 실측 7.1시간)
scripts/run_terminal_start.sh --report-only    # CPU, REPORT.md만 다시 생성
```

같은 명령을 다시 실행하면 끝난 job은 건너뛰고 이어서 진행합니다. 학습은 10 epoch마다 저장한 체크포인트에서 재개합니다. `--budget-minutes N`은 N분 전에 멈추고 exit 75로 끝납니다. `--report-only`는 평가가 덜 끝나도 동작하며, 세 군이 모두 끝난 학습 seed만 비교합니다.

## 출력

`repos/skillmimic-v2/experiments/runs/fix6_terminal_start/v1/{smoke,main}/`

- `REPORT.md`, `summary.json`, `figures/paired_seeds.png`
- `capture_<정책>_<seed>.{json,npz}`, `banks.json`, `banks/{switch,terminal}.npz`
- `train/<군>_s<seed>/`(학습 폴더, 체크포인트, `train_terminal.json`, `eval_terminal_post.json`)
- `d0_<정책>_<seed>.{json,npz}`, `logs/`

## 한계

- 목표 근처 상태는 이전 정책 13개가 만든 상태입니다. 새 정책이 실제로 도달하는 분포와 다를 수 있습니다.
- B 학습 episode는 112스텝이라 늦은 시작 상태는 평가 끝(프레임 301)보다 길게 학습합니다. 위상 149 이후의 참조 자세는 마지막 자세로 고정됩니다.
- 학습 seed 6개는 이전 재학습의 seed 간 sd(약 10%p)를 고려하면 작은 효과(5%p 안팎)를 가려내기에는 부족할 수 있습니다.
