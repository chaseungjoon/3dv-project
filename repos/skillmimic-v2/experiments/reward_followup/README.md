# 4단계 · 보상 변경의 효과 범위

[2·3단계](../terminal_start/README.md)에서 C(목표 근처 시작 + 유지 항의 '느림' 조건 제거)가 B보다 최종 성공을 +23.0%p 올렸습니다. C는 시작 상태와 보상을 둘 다 바꾼 군이라, 다음 세 질문이 남았습니다. 이 실험은 세 질문을 한 번의 고정된 실행으로 답합니다.

- **Q1** 보상만 바꿔도 오르나? A(전환 상태 시작)와 같은 bank에 C의 보상만 준 **D**를 새로 학습해 2×2(시작 상태 × 보상)를 채웁니다.
- **Q2** C는 여전히 책을 멈춰 두나? 학습에서 뺀 '느림' 조건을 평가 기록으로 다시 잽니다.
- **Q3** 전체 과제에서 C·D가 기존 B(B0)와 Fix6 단독보다 나은가? 중간 세기 교란과 교란 없음 두 조건에서 비교합니다.

**결과(main):** Q1 D − A +19.6%p [+7.1, +32.5] 6/6 seed 효과 있음(D 24.6%, seed 52002·52004 실패). Q2 통과(성공 구간 속도 C 0.17 m/s, 느린 스텝 비율 C − B −0.5%p [−3.3, +2.4]). Q3 C가 중간 세기 36.9%·교란 없음 56.7%로 기존 B(21.0%·40.4%)와 Fix6 단독(14.2%·19.2%)보다 6/6 seed 높음. 모든 B 계열 정책의 성공 구간 방향 오차 중앙값은 26.5~28.0°(기준 30°)입니다. [보고서](../runs/fix6_reward_followup/v1/main/REPORT.md)

## 비교군

| 시작 상태 \ 보상 | b (느림 조건 포함) | no_slow (느림 조건 제거) |
|---|---|---|
| 전환 상태 (A의 bank) | A (2·3단계) | **D (새로 학습)** |
| 목표 근처 상태 (B의 bank) | B (2·3단계) | C (2·3단계) |

- D는 A와 같은 bank(`banks/switch.npz`, checksum 확인), 같은 학습 seed 52001–52006, 같은 예산(Fix6 epoch 3000에서 PPO 200 epoch, 1024 env, minibatch 16384, 종단 보상 가중치 0.60, 마지막 체크포인트)을 씁니다. 학습 폴더 manifest가 같은 seed의 A와 `reward` 한 값만 달라야 학습이 시작됩니다.
- 학습 코드는 2·3단계의 `ts_train.py`를 그대로 씁니다.

## 평가 조건

| 조건 | 내용 | 평가 seed | 정책 |
|---|---|---|---|
| 중간 세기 교란 | 2·3단계 D0 폐루프와 동일(Δv 8/10/12 m/s, 프레임 87/92/97, 8방향, 불안정 신호 또는 안정 대기 시점에 인계) | 79001–79024 (2·3단계와 같음) | A·B·C·B0는 2·3단계 기록 재사용, F·D 새로 평가 |
| 교란 없음 | 같은 폐루프에서 밀기 힘만 0. 같은 시점에 '빈 펄스'가 지나가고 안정 대기 시점(약 12스텝 뒤)에 인계 | 새 79201–79212 | F, B0, A·B·C·D 24개 |

- F는 Fix6 단독(인계 없음)입니다. 72개 시작 × seed마다 한 번 실행합니다.
- 집기 후 정상 조건(기존 B 시험 상태 233개 × seed 79101–79104)도 D에 대해 다시 잽니다.

## 판정 규칙 (결과를 보기 전에 정함)

- **Q1 주 지표:** 중간 세기 교란에서 D − A 최종 성공. 학습 seed는 짝지어, 평가 seed는 공통으로 복원 추출하는 2단계 bootstrap(10,000회, seed 79503)의 95% 구간이 0보다 크고, 6개 중 4개 이상 seed에서 개선이면 효과. 보호 기준: 집기 하락 ≤ 2%p, 위치 하락 ≤ 5%p.
- **Q1 보조:** C − D(새 보상 아래 목표 근처 시작의 효과), 상호작용 (C − D) − (B − A).
- **Q3:** 조건마다 C·D − B0, C·D − F. 같은 효과 규칙을 쓰고, 기준 정책은 하나라 평가 seed만 재표집합니다. 바닥 접촉·낙상도 보고합니다.
- **Q2:** 기록된 책 위치·자세를 한 제어 스텝으로 차분해 속도·각속도를 구합니다. '느린 스텝 비율' = 인계 뒤 목표 조건(보유·10 cm·30°) 스텝 중 속도 ≤ 0.20 m/s, 각속도 ≤ 1.2 rad/s도 만족한 비율. C의 첫 성공 구간 속도 중앙값 ≤ 0.20 m/s이고 C − B 느린 스텝 비율의 95% 구간 하한이 −5%p보다 크면(B보다 덜 멈추지 않으면) 통과. '느린 성공'(10스텝 연속 느림)과 첫 성공 뒤 유지 비율은 참고로 보고합니다. 새 실행은 시뮬레이터 속도도 기록해 차분 값을 검증합니다.
  - 처음에는 'C − B 느린 성공 > 0'을 기준으로 정했지만, smoke에서 B0를 포함한 모든 정책의 느린 성공이 0%였습니다(목표 스텝의 약 절반만 느림 조건 통과, 10스텝 연속은 거의 없음). 그래서 main 실행 전에 스텝 단위 비율로 바꿨습니다.
- **영상:** C seed 52001(`reward_s52001`, 결과 전 고정)과 B0를 두 조건에서 각 12개 슬롯 녹화(seed 79301/79302). 프레임마다 제어기(Fix6/B)·거리·방향 오차·책 속도를 표시하고 장면 사진을 만듭니다.

## 구현

- `rf_config.py`: 설정·seed·판정 규칙, manifest, D 학습 폴더 준비.
- `rf_sim.py`: 폐루프 평가(`retrain_sim`의 `SwitchingPolicy`와 `capture_events` 재사용, 교란 없음은 힘 0) 및 카메라 녹화.
- `rf_run.py`: 순서·재개·시간 한도. 학습과 집기 후 평가는 `terminal_start/ts_train.py`를 부릅니다.
- `rf_report.py`: 2×2, Q1–Q3 표, 차분 검증, 그림, `summary.json`.
- 고정 입력(`rf_config.py`, `rf_sim.py`, 재사용하는 `ts_config.py`, `ts_train.py`, `retrain_sim.py`, `terminal_ab/{core,task,worker}.py`)의 checksum이 manifest에 들어갑니다. 바뀌면 실행이 멈춥니다.

## 준비물

- 완료된 `runs/fix6_terminal_start/v1/main`(A·B·C 체크포인트, switch bank, D0 기록)
- `repos/skillmimic-v2/.venv`, GPU 1개

## 실행

저장소 루트에서 실행합니다.

```bash
scripts/run_reward_followup.sh --dry-run        # CPU 점검, job 수·예상 시간
scripts/run_reward_followup.sh --smoke          # 작은 학습 1, 평가 6, 짧은 녹화 2 (약 15분)
scripts/run_reward_followup.sh                  # 학습 6, 평가 480, 녹화 4 (RTX 5070 약 5시간)
scripts/run_reward_followup.sh --report-only    # CPU, REPORT.md만 다시 생성
```

같은 명령을 다시 실행하면 끝난 job은 건너뛰고 이어서 진행합니다. `--budget-minutes N`은 N분 전에 멈추고 exit 75로 끝납니다. `--report-only`는 평가가 덜 끝나도 동작하며, 네 군이 모두 끝난 학습 seed만 짝지어 비교합니다.

## 출력

`repos/skillmimic-v2/experiments/runs/fix6_reward_followup/v1/{smoke,main}/`

- `REPORT.md`, `summary.json`, `figures/{success_by_condition,success_window_speed}.png`
- `train/switch_reward_s<seed>/`(학습 폴더, 체크포인트, `train_terminal.json`, `eval_terminal_post.json`)
- `{moderate,normal}_<정책>_<seed>.{json,npz}`, `videos/`(mp4와 장면 사진), `logs/`

## 한계

- 2·3단계 기록의 속도는 위치 차분이라 시뮬레이터 속도와 다를 수 있습니다. 새 실행의 비교 값을 보고서에 함께 적습니다.
- 교란 없음 조건도 Fix6이 집고 나르다 인계하는 폐루프입니다. B 계열 정책 단독으로 처음부터 수행하는 과제는 아닙니다.
- 학습 seed 6개로는 5%p 안팎의 작은 차이를 가려내기 어려울 수 있습니다.
