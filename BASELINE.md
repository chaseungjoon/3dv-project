# fix-6 기준 실험

SkillMimic-V2의 ParaHome `place_book` 결과다. 아래 수치는 모두 fix-6 학습 시드 0에서 나왔다.

## 설정

| 항목 | 값 |
| --- | --- |
| 시연 | `place_book`, 150프레임 |
| 환경 | `SkillMimicParahomeIterOwnStart`, 약 1 kg의 책과 상자 충돌체로 구성한 책상 |
| 모방 보상 | 몸 추적 × 책 추적 × 몸과 책의 상대 위치 추적. 책 위치 가중치 `op=30`, 책 회전 가중치 `or=0` |
| 학습 | 2,048개 환경 × 32스텝 × 3,000 epoch, 총 196,608,000개 표본 |
| 학습 초기화 | 참조 중간 프레임 시작, 적응형 궤적 샘플링(ATS), 확률 0.1의 STF 초기화 잡음, 정책이 도달한 집기 이후 상태 재사용 |
| 학습 종료 | 60스텝 기준. 넘어지거나 책 위치가 참조에서 25 cm 넘게 벗어나면 조기 종료 |
| 표준 평가 | 참조 프레임 2에서 시작, 최대 300스텝. STF 초기화 잡음과 책 위치 조기 종료는 끈다. |
| 평가 반복 | 학습 곡선은 결정적 행동 8개 환경. 최종 평가는 확률적 행동 32개 환경 × 평가 시드 101·102·103, 조건당 96회. |
| 책 교란 | 초기 수평 이동 최대 10 cm, 초기 요 회전 ±45° |
| 장비와 시간 | RTX 5070 12 GB, 학습 구간 합계 약 8.3시간 |

[환경 정의](repos/skillmimic-v2/environment_iteration/iterations/fix-6/iteration.json) · [환경 설정](repos/skillmimic-v2/environment_iteration/iterations/fix-6/env.yaml) · [평가 규칙 v1](repos/skillmimic-v2/environment_iteration/protocol.json)

## 최종 체크포인트 (3,000 epoch)

| 지표 | 교란 없음 (96회) | 책 초기 자세 교란 (96회) |
| --- | ---: | ---: |
| 엄격한 과제 성공, 95% 윌슨 구간 | **1/96 (1.0%, 0–6%)** | **0/96 (0.0%, 0–4%)** |
| 논문 방식의 성공 지표 | 93.8% | 35.4% |
| 들기 성공 | 100.0% | 54.2% |
| 평균 과제 진행률 | 48.4% | 43.0% |
| 시연 구간에서 책을 든 프레임 수, 평균 | 83.9 | 41.0 |
| 시연 구간 내 넘어짐 | 10.4% | 27.1% |

엄격한 성공의 조건은 시연 구간 전체에서 책 위치 오차가 10 cm 이내이고 휴머노이드가 넘어지지 않는 것이다. 과제 진행률은 첫 위반 전까지 지나간 프레임의 비율이다. 들기 성공은 손목이 책에서 20 cm보다 가까울 때 책이 시연 들기 높이의 절반 이상 올라갔는지 본다. 논문 방식의 지표는 책 높이 0.9 m 초과, 손목 거리 20 cm 미만, 골반 높이 0.5 m 초과를 동시에 만족한 프레임이 60개를 넘으면 성공으로 센다. 들기 성공과 논문 방식의 지표는 300스텝 평가 범위에서 센다.

교란이 없을 때 83/96회에서 첫 실패가 `off_path`였다. 책을 든 채 경로를 벗어났으며, 첫 이탈 시점의 중앙값은 평가 스텝 68이었다. 12/96회는 시연보다 먼저 움직인 `lead`였다. 시연 내 최대 책 위치 오차의 중앙값은 25 cm였다. 교란 조건에서는 30/96회가 `no_lift`, 7/96회가 책을 밀거나 쳐서 움직인 `knock`으로 처음 실패했다. [자동 집계 보고서](repos/skillmimic-v2/environment_iteration/iterations/fix-6/analysis/e3000/REPORT.md) · [실패 분석 기록](repos/skillmimic-v2/environment_iteration/iterations/fix-6/ITERATION.md)

## 체크포인트 비교

참조 프레임 2에서 시작한 결정적 평가 결과다. 체크포인트당 8회이며, 누적 보상은 시연 구간에서 살아 있는 스텝의 할인 전 합계로 계산했다. 직전 에피소드 상태를 읽을 수 있는 첫 스텝은 뺐다. 학습 보상은 각 체크포인트 주변 ±25 epoch의 기록이며, 평가 점수와 시작 상태 분포가 다르다.

| 지표 | 1,000 epoch | 1,250 epoch |
| --- | ---: | ---: |
| 들기 성공 | 8/8 | 6/8 |
| 시연 중 평균 보유 프레임 | 73.9 | 29.0 |
| 시연 중 넘어짐 | 0/8 | 8/8 |
| 평균 시연 누적 보상 | 58.9 | 61.5 |
| 평균 운반 구간 보상 | 9.1 | 8.3 |
| 학습 로그의 평균 에피소드 보상 | 19.1 | 21.7 |

누적 점수는 운반 이전 구간에서 올랐다. 넘어짐도 함께 늘었으므로 같은 시작 상태에서 두 정책이 어디까지 조작을 이어 갈 수 있는지 추가로 확인해야 한다. [1,000 epoch 평가](repos/skillmimic-v2/environment_iteration/iterations/fix-6/eval/curve/e1000.json) · [1,250 epoch 평가](repos/skillmimic-v2/environment_iteration/iterations/fix-6/eval/curve/e1250.json)

후반 체크포인트는 확률적 행동으로 다시 살폈다. 시작 프레임과 체크포인트마다 평가 시드 101·102·103에서 32회씩 실행했다. 보유 이동 거리는 책 중심이 참조 프레임 2의 책 중심보다 5 cm 이상 높고 손목 거리가 20 cm 미만인 동안, 목표 방향으로 가장 멀리 이동한 수평 거리다.

| epoch | 프레임 2 누적 보상 | 프레임 2 보유 이동 거리 | 프레임 85 누적 보상 | 프레임 85 보유 이동 거리 |
| --- | ---: | ---: | ---: | ---: |
| 2,250 | 61.7 | 1.09 m | 31.8 | 1.11 m |
| 2,500 | 64.3 | 1.16 m | 30.6 | 1.09 m |
| 2,750 | 81.5 | 1.46 m | 34.1 | 1.11 m |
| 3,000 | 87.9 | 1.61 m | 41.5 | 1.12 m |

2,500 epoch에 나타난 결정적 평가의 운반 저하는 이 확률적 평가에서는 재현되지 않았다. 프레임 85에서 시작하면 네 정책 모두 책을 약 1.1 m 운반했다. 학습 시드 하나의 탐색 결과이므로 다른 학습 실행에서도 같은 현상이 나타나는지는 남은 검증 항목이다. [탐색 기록](repos/skillmimic-v2/environment_iteration/STATUS.md)

## 원자료

- [회차별 CSV](repos/skillmimic-v2/environment_iteration/iterations/fix-6/analysis/e3000/episodes.csv) · [집계 JSON](repos/skillmimic-v2/environment_iteration/iterations/fix-6/analysis/e3000/summary.json)
- [책 경로 그림](repos/skillmimic-v2/environment_iteration/iterations/fix-6/analysis/e3000/object_path.png) · [실패 분포 그림](repos/skillmimic-v2/environment_iteration/iterations/fix-6/analysis/e3000/failures.png)
- [기본 조건 영상 목록](repos/skillmimic-v2/environment_iteration/video/fix-6/e3000_stoch_s101/INDEX.md) · [교란 조건 영상 목록](repos/skillmimic-v2/environment_iteration/video/fix-6/e3000_stoch_perturb_s101/INDEX.md)
