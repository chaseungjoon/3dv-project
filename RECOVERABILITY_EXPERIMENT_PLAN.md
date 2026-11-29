# Recoverability Learning — Fix6 기반 실험 계획

> **연구 제목(가안):** Task-Conditioned Recoverability Learning for Physics-Based Humanoid Object Manipulation  
> **부제:** Learning to Select Recovery Targets and Resume Demonstrated Skills  
> **기준:** 3dv-project / SkillMimic-V2 / fix-6 / ParaHome `place_book`  
> **작성일:** 2026-11-29 · v0.1 (실험 전 계획서)

## 0. 연구 요약 및 실행 원칙

**Research Question:** 휴머노이드가 인간의 시연을 추적하다 물체 운반에 실패했을 때, 현재 물리 상태와 복구 목표별 최종 과제 성공 가능성을 학습하여 스스로 적절한 복구 목표를 선택하고 원래 과제를 완수할 수 있는가?

핵심은 단순히 실패를 예측하거나 추적 오차를 줄이는 것이 아니다. 동일한 실패 상태에서도 어떤 목표로 복구하는지에 따라 이후 과제 성공 가능성이 달라진다는 가설을 검증한다. 이를 위해 실패 상태에서 복수의 복구 목표를 시도하고, 복구 이후 실제 과제 수행 결과를 이용해 목표 조건부 Recoverability Function을 학습한다.

```text
Fix6 policy → 실제 실패 상태 수집 → 복수의 복구 목표 생성
     → 목표 조건부 recovery policy로 복구 시도
     → Fix6로 제어권 반환 및 과제 수행
     → 최종 성공/실패 라벨 → Recoverability Estimator 학습
     → 가장 복구 가치가 높은 목표 선택 → 독립 평가
```

- 1차 범위: 책을 이미 들어 올린 뒤 발생하는 `off_path`, 시간 불일치 및 부분적인 파지 불안정. 책상 주변의 물체 재접근은 후속 범위로 둔다.
- 제외: 낙상 후 기립, 바닥에서 책 다시 집기, 새로운 물체 전체에 대한 일반화, 실물 로봇 검증.
- Fix6 원본 및 기존 평가 규칙 v1은 수정하지 않는다. 연구용 설정과 결과를 별도 경로에 둔다.
- 모든 수치 중 출처가 명시된 기준 결과 외에는 초기 실험 설계값이다. 제안 방법의 성능은 아직 측정하지 않았다.
- 본 계획은 공개 저장소 문서와 설정을 확인하여 작성했다. 실제 코드 실행, 체크포인트 로딩 및 simulator state 복원 가능성은 검증하지 않았다.

## 1. Baseline 분석과 연구 필요성

### 1.1 Fix6에서 확인된 설정

| 항목 | 기준 |
|---|---|
| 데이터 / 환경 | ParaHome `place_book` (150 frames), Isaac Gym, `SkillMimicParahomeIterOwnStart` |
| 학습 | 2,048 envs × 32 steps × 3,000 epochs = 196,608,000 transitions |
| 보상 | body × object × body-object tracking; `op=30`, `or=0` |
| 초기화 | ATS, STF noise probability 0.1, buffer node 사용 |
| 학습 종료 | 60-step episode; 낙상 또는 책 위치 추적 오차 25 cm 초과 시 조기 종료 |
| 표준 평가 | frame 2 시작, 300 steps, STF noise 및 책 위치 조기 종료 비활성화 |
| 최종 평가 | stochastic, 32 envs × seeds 101/102/103 = 조건당 96회 |
| GPU / 기준 시간 | RTX 5070 12 GB, 3,000 epochs 약 8.3 h |

출처: 저장소 [BASELINE.md][baseline], [iteration.json][iteration], [protocol.json][protocol]. 학습 시간은 해당 기록의 값이며 새 방법에 그대로 적용된다고 보장할 수 없다.

### 1.2 관측된 성능

| 지표 | 정상 초기 상태 | 초기 책 자세 교란 |
|---|---:|---:|
| Strict task success | 1/96 (1.0%) | 0/96 (0.0%) |
| Paper success | 93.8% | 35.4% |
| Lift success | 100.0% | 54.2% |
| Task progress | 48.4% | 43.0% |
| Fell in clip | 10.4% | 27.1% |

정상 조건에서 83/96회의 첫 위반은 `off_path`였으며, 첫 이탈 step의 중앙값은 68이다. 이는 운반 중 경로 이탈을 연구 대상으로 선정하는 근거다. 다만 `off_path`는 엄격한 참조 추적 기준 위반이지 물체의 최종 배치 실패를 직접 증명하지 않는다. `paper_success`도 최종 배치를 보장하지 않는 들기/보유 중심 지표다. 두 지표의 차이를 이용해 실제 기능적 과제 성공률을 먼저 측정해야 한다.

### 1.3 기존 연구 계획과의 관계

기존 [PLAN.md][plan]은 보상과 과제 행동의 불일치를 분석한다. 본 연구는 이를 대체하지 않고 후속 질문을 다룬다. 특히 Fix6가 정상적인 post-grasp 상태에서도 최종 배치를 수행하지 못한다면, 복구 모듈의 개선 효과를 최종 성공률로 확인하기 어렵다. 이 경우 §6의 nominal continuation 검사를 먼저 수행하고, 공통 nominal policy를 개선하거나 연구 범위를 운반 재개로 제한해야 한다.

## 2. 연구 가설과 기여 후보

| ID | 검증 가설 | 핵심 비교 | 기각 또는 보류 조건 |
|---|---|---|---|
| H1 | 추적 오차만으로는 복구 가능성을 충분히 설명하지 못한다. | 오차 기반 예측 vs 물리 상태 기반 예측 | held-out Brier score 및 목표 선택 성능 개선 없음 |
| H2 | 동일 실패 상태에서 복구 목표별 최종 성공 가능성이 다르다. | 같은 상태에서 후보별 paired rollout | 후보 간 차이가 반복 편차 수준이거나 모든 후보가 실패 |
| H3 (주가설) | 학습된 recoverability 기반 목표 선택은 동일한 recovery policy의 휴리스틱 선택보다 최종 과제 성공률을 높인다. | B4 vs B3 | 독립 평가에서 유의미한 개선이 없음 |
| H4 | 실제 실패 상태 기반 학습은 단순 무작위 교란 학습보다 효과적이다. | B3 vs B1b (동일 heuristic) | 같은 학습 예산에서 복구 성능 차이가 없음 |
| H5 (선택) | recoverability 경계 중심 curriculum은 복구 가능 영역을 더 효율적으로 확장한다. | B5 vs B4 | 동일 예산에서 개선 없음 |

예상 기여는 (1) post-grasp 실패 상태의 복구 가능성 분석, (2) 목표 조건부·과제 재개 중심 복구 가치 학습, (3) 공통 복구 정책에서의 목표 선택 효과 검증이다. **이 기여의 독창성은 선행연구 대조 후 확정한다.** 복구 성공 확률 예측, 실패 buffer, curriculum, 계층 정책 자체를 새로운 발명이라고 주장하지 않는다.

## 3. 문제 정의

### 3.1 상태, 목표, 정책

- $s_t$: humanoid root pose/velocity, DOF position/velocity, 책 pose/velocity, 물체 및 신체의 상대 상태, 참조 phase, history 등 복구 판단에 필요한 상태.
- $x_t$: estimator가 실제로 관측할 수 있는 상태 특징. simulator 내부 정보 사용 여부를 명시한다.
- $g$: 원래 과제의 목표. 1차 연구에서는 동일한 `place_book` 목표를 고정한다.
- $z_j$: 후보 복구 목표. 물리적으로 가능한 post-grasp 상태 또는 참조 재개 지점.
- $\pi_N$: nominal policy. 기본적으로 고정된 Fix6 checkpoint.
- $\pi_R(a\mid x,z_j)$: 후보 목표에 조건화된 recovery policy.
- $H_R$: 복구에 허용되는 control steps. 초기값 60, validation에서 30/60/90을 비교 가능.
- $H$: 전체 평가 deadline. full episode는 300 control steps; snapshot 평가는 원래 episode에서 남은 시간만 사용한다.

참조 phase를 되돌리거나 이동시키는 것은 목표 재선택의 결과일 수 있지만, simulator 물리 시간은 되돌리지 않는다. 모든 방법은 동일한 실제 시간 예산을 사용한다.

### 3.2 Recoverability의 정의

후보 목표 $z_j$에 대해, 복구 정책을 실행한 후 nominal policy로 제어권을 반환하여 최종 기능적 과제를 달성할 확률을 정의한다.

$$
Q_{\mathrm{rec}}^{\pi_R,\pi_N}(x,z_j,g,b)
=\Pr(Y_{\mathrm{task}}=1\mid x,z_j,g,b;\pi_R\rightarrow\pi_N).
$$

$b$는 남은 시간 예산이다. 이 확률은 정책, 관측, 교란 분포, deadline에 의존한다. 물리적으로 가능한 모든 정책에 대한 최적 도달 가능성이나 불변의 물리적 성질은 아니다.

비교를 위해 복구 목표에 도달할 확률 $Q_{\mathrm{hit}}=\Pr(Y_{\mathrm{hit}}=1\mid x,z_j,g,b)$도 학습하거나 별도로 기록한다. $Y_{\mathrm{hit}}$는 안정적인 handoff 조건 달성, $Y_{\mathrm{task}}$는 원래 최종 과제 달성을 나타낸다. 둘은 같지 않다.

최종 선택:

$$
z^*(x)=\arg\max_{z_j\in\mathcal Z(x)}\widehat Q_{\mathrm{rec}}(x,z_j,g,b).
$$

동률이면 예상 복구 시간이 짧은 후보를 선택한다. 처음부터 복잡한 비용함수나 보상 가중치 조절을 추가하지 않는다. 계속 nominal policy를 실행하는 `continue` 후보도 포함하여 불필요한 복구 개입을 줄인다.

### 3.3 후보 복구 목표 라이브러리

후보는 시연 상태 또는 실제 정상 rollout에서 추출한다. 접촉이 없는 공중 물체 등 비물리적인 reference snapshot은 제외한다. 목표에는 재개 phase, 책 pose, 책 기준 손목 pose, root/feet 상태와 필요시 접촉 조건을 포함한다.

| 후보 | 목표 | 역할 |
|---|---|---|
| Z0 | continue (복구 없이 진행) | 기존 정책이 자체 복구할 수 있는지 확인 |
| Z1 | 현재 phase 인근의 유효한 post-grasp 상태 | 최소 수정 |
| Z2 | 이전의 안정적인 post-grasp anchor | 자세/파지 안정화 후 재개 |
| Z3 | 현재보다 뒤의 유효한 운반 anchor | 현재 상태와 맞는 미래 단계로 연결 |

초기에는 Z1~Z3 각 1개를 사용한다. 실제 phase 후보 범위는 nominal rollout과 validation 결과로 정하고 고정한다. Z3는 책을 들기 등 필수 과제 조건을 우회하지 않는 경우에만 허용한다. 후보가 유효하지 않으면 mask를 적용한다. 목표 library는 학습 split의 상태로만 구축한다. 원래 과제의 목표는 변경하지 않는다.

## 4. 성공·실패 판정과 평가 규칙

### 4.1 기존 평가와 새 평가를 분리

`protocol.json` v1을 그대로 실행하여 기존 `task_success`, `paper_success`, `lift_success`, `task_progress`, `held_frames_clip`, `fell_in_clip`을 재현한다. 새 평가는 `recovery_protocol_v1.json`으로 분리한다. 기존 strict success는 단 한 번의 10 cm 초과도 실패로 간주하므로, 의도적으로 이탈을 만든 복구 실험의 주지표로는 적합하지 않다. 대신 원래 지표도 보조 결과로 보고한다.

### 4.2 Functional task success (주지표)

`place_book` 시연의 마지막 상태 및 실제 목적을 먼저 영상과 데이터로 확인한다. 책을 목표 지지면에 내려놓는 과제라면 아래 기준을 사용한다. 만약 clip이 운반 중 종료된다면 release/support 조건을 임의로 요구하지 말고, 실제 clip의 목표 위치·방향·보유 상태를 기준으로 재정의한다. 이 정의는 **test 결과를 보기 전에** 고정한다.

초기 제안: 목표 위치 오차 ≤ 0.10 m, 목표 회전 오차 ≤ 30° (책의 물리적 대칭 고려), 안정적인 최종 상태 10 consecutive control steps 유지, deadline 내 달성, 낙상 없음. 배치 과제라면 책의 지지면 접촉과 손의 release 및 낮은 물체 속도를 추가한다. 접촉 정보를 확보할 수 없으면 geometry와 velocity proxy를 명시하고 영상으로 검증한다.

### 4.3 복구 사건과 handoff

- post-grasp failure trigger: lift 이후 책 위치 오차 > 0.10 m가 3 control steps 연속 발생. 접촉 손실/슬립 trigger는 측정 가능할 때 별도 추가한다.
- `off_path`와 `lead`를 기존 분류와 함께 기록한다. 단순한 phase mismatch와 물리적 실패를 구별한다.
- handoff 초기 기준: 선택한 목표에 대한 책 위치 오차 ≤ 0.08 m, 회전 오차 ≤ 30°, 물체 기준 손목 오차 ≤ 0.08 m, 안정적인 보유/자세 5 steps 유지. 이 수치는 validation에서 조정 후 고정한다.
- 단순히 손목이 책에 가까운 것은 파지의 증거가 아니다. 손-책 접촉쌍이 확인되면 사용하고, 불가능하면 상대 속도·거리·책 높이의 결합 proxy로 보고한다.
- 복구 실패: $H_R$ 초과, deadline 초과, 낙상, 유효 범위 밖의 책 낙하 등 사전에 정한 조건. 초기 연구에서 제외한 낙상/바닥 낙하는 성공률 분모에서 임의 삭제하지 않는다. post-grasp 조건부 분석과 전체 episode 분석을 분리한다.
- MVP는 첫 실패에 대해 최대 1회의 복구 시도만 허용한다. 복구 이후 재실패를 기록하며, 추가 재시도는 별도 확장 실험에서 검증한다.

## 5. 실패 상태 데이터셋과 재현성

### 5.1 상태 수집

두 가지 분포를 분리하여 구축한다.

1. **Natural failures:** Fix6를 정상 및 기존 초기 교란 조건에서 실행하여 실제 `off_path`, `lead`, slip 등 실패 전후 상태를 수집한다.
2. **Controlled failures:** 정상적으로 책을 보유한 rollout에 외력/충격량 또는 검증된 위치 교란을 적용한다. 물체 위치를 직접 변경할 경우 침투와 비현실적인 속도 상태를 검사한다.

초기 수집 목표는 서로 다른 episode에서 500개 snapshot, 이후 2,000~5,000개로 확장한다. 동일 episode에서 연속 frame을 과다 저장하지 않도록 첫 trigger 중심으로 수집하고, 보조 snapshot은 episode ID로 묶는다. 성공/실패 경계의 다양한 상태를 포함하며, nominal 성공 사례도 함께 저장한다.

### 5.2 Snapshot 저장 항목

| 그룹 | 필수 항목 |
|---|---|
| provenance | `snapshot_id`, `episode_id`, source checkpoint hash, train/eval seed, perturbation ID, original elapsed step |
| simulator | actor root state, DOF state, 책 pose 및 velocity, 제어 target, 관련 물성/scene ID |
| policy | history buffer (Fix6의 hist length 60 확인), 참조 frame/phase, observation normalization, 필요시 recurrent state |
| diagnostics | 실패 유형, 위치·회전 오차, 손-책 상대 상태, 접촉 proxy, root/feet 상태 |
| rollout label | target ID, rollout seed, policy versions, handoff 여부/시간, 최종 성공, 낙상/재실패, transition count |

Isaac Gym의 접촉 solver 내부 상태를 완전하게 복원할 수 있다고 가정하지 않는다. 동일 상태 복제 시 접촉력, 첫 action, 초기 수 step의 trajectory 및 성공률 편차를 검사한다. 재현성이 부족하면 상태를 강제 주입하는 대신 동일 초기 조건과 action prefix를 replay하여 실패 지점을 재구성한다. 재구성 비용도 기록한다.

### 5.3 데이터 분할

- train/validation/test = 60/20/20% (episode 단위 group split).
- 같은 원본 episode의 snapshot, 모든 후보 rollout 및 교란 파생 상태는 같은 split에 둔다.
- 기존 평가 seed 101/102/103은 재현·개발용. 201/202/203은 최종 독립 평가용으로 남겨둔다. 필요하면 추가 독립 seed를 사전 지정한다.
- test snapshot, test label, test 교란 강도 결과를 학습/정규화/목표 library/threshold 선택에 사용하지 않는다.
- snapshot pool은 고정된 Fix6 또는 공통 nominal policy에서 생성한다. 제안 방법이 스스로 쉬운 실패만 선택하여 평가 분모를 바꾸지 못하게 한다.

## 6. 실험 E0 — Fix6 재현 및 nominal continuation 검사

**목적:** 복구 학습 전에 현재 환경이 실제로 운반 및 과제 재개를 수행할 수 있는지 검증한다. 학습 없이 우선 진행한다.

| 조건 | 수행 내용 |
|---|---|
| E0-a | 기존 v1 정상/초기 교란 조건 재현, 96회씩 |
| E0-b | 기존 1,000/1,250/3,000 epoch checkpoint 비교 (확보 가능 시) |
| E0-c | frame 45/85 참조 시작 및 실제 post-grasp anchor 시작 비교 |
| E0-d | 정상 anchor에서 nominal policy로 끝까지 진행하여 functional success 측정 |
| E0-e | 동일 snapshot 반복 복원/rollout, history·phase 일치 검사 |

산출물: `baseline_reproduction.csv`, `nominal_continuation.csv`, `snapshot_restore_check.json`, 정상/실패 영상, frame별 물체 및 몸 상태.

**Gate G0:** 기존 평가와 재현 결과가 큰 차이를 보이면 원인을 해결하기 전 학습하지 않는다. 정상 anchor에서 nominal continuation 성공률이 매우 낮으면 (초기 운영 기준 50% 미만) 복구 후 최종 성공을 학습하기 위한 양성 라벨이 부족할 수 있다. 이 경우 기존 PLAN의 진행 보상 등으로 공통 nominal policy를 개선한 후 모든 비교군에 동일하게 적용하거나, 운반 재개를 주지표로 제한하고 최종 배치 개선 주장은 보류한다. 기준은 test 공개 전 확정한다.

## 7. 실험 E1 — Failure Landscape & 후보별 복구 가능성 분석

**목적:** H1/H2의 사전 검증. 대규모 recovery policy 학습 전에 연구 가설의 타당성을 확인한다.

### 7.1 교란 조건

| 요소 | 개발 조건 (초기안) | 독립 평가 조건 (초기안) |
|---|---|---|
| 발생 시점 | post-grasp 초기/운반 중기 | 다른 운반 phase 또는 미사용 timing |
| 수평 위치 이동 | 2, 5, 10 cm | 7.5, 15 cm |
| yaw 회전 | 10°, 20° | 30° |
| 외부 충격 | 질량 정규화 Δv = 0.10, 0.25 m/s | Δv = 0.15, 0.40 m/s |
| 마찰계수 | 기본값 | 기본값의 0.75배 (선택) |

충격량은 $J=m\Delta v$로 정의하고 실제 force API를 사용할 경우 적용 시간에 따라 환산한다. 처음에는 한 종류의 교란만 적용하고 복합 교란은 후속 실험으로 둔다. 심각도는 pilot에서 성공/실패가 모두 관측되는 범위로 조정한다. 표의 수치는 측정 결과가 아니다.

### 7.2 실행

- 먼저 100~200개 상태를 확보하고, `continue`, 현재/이전/미래 anchor 목표를 동일한 상태에서 비교한다.
- 초기 복구 controller는 기존 Fix6에 적절한 reference를 제공하는 방식 또는 공통 goal-conditioned controller의 짧은 pilot을 사용한다. phase 재지정이 실제 관측 구조에서 가능하지 않으면 이를 baseline이라고 가장하지 않고 구현 가능성을 먼저 검증한다.
- 후보당 4~8 stochastic rollouts. 평가용 동일 snapshot에서는 정책별로 같은 rollout seed 집합을 사용한다.
- 각 후보의 handoff 성공률과 최종 과제 성공률을 따로 계산한다. 가장 가까운 anchor가 가장 높은 최종 성공률을 갖는지 확인한다.
- 동일 위치 오차 구간에서 책 속도, 손-책 상대 상태, root 안정성에 따른 성공률 차이를 분석한다.

**Gate G1:** 후보별 성공률 차이가 존재하고 적어도 일부 실패 상태에서 복구 성공이 관측되어야 한다. 모두 실패하면 목표 library/nominal continuation/복구 controller를 먼저 개선한다. 모두 성공하면 교란 난이도를 높인다. 단순한 phase 재지정으로 거의 모든 상태가 해결된다면 복잡한 모델을 추가하지 않고 연구 가설을 재검토한다.

## 8. 실험 E2 — Goal-Conditioned Recovery Policy 학습

**목적:** estimator가 평가할 실제 복구 행동을 학습한다. estimator만 추가한다고 복구 동작이 생기는 것은 아니다.

### 8.1 학습 방식

- 기존 Fix6 actor/critic에서 초기화하는 것을 우선한다. 목표 입력 차원 추가 시 기존 입력을 보존하고 새 weight만 초기화한다. 불가능하면 동일 구조의 별도 recovery policy를 학습한다.
- nominal policy와 history encoder는 1차 실험에서 freeze한다. 목표 조건부 recovery policy는 모든 후보 목표를 처리하는 하나의 공통 정책으로 구성한다.
- recovery policy 입력: 현재 관측, 목표 anchor와의 상대 pose/velocity, 목표 phase, 남은 복구 시간. 실제 이용 가능한 관측만 사용한다.
- PPO의 on-policy rollout을 사용한다. Failure Buffer는 **reset state 공급용**이며, 과거 action/reward를 PPO의 새 on-policy batch에 그대로 섞지 않는다.
- 초기 보상은 목표 anchor 도달에 대한 dense tracking + handoff 성공 bonus + 낙상/책 낙하 penalty로 구성한다. 복구 모드에서 원래 시간의 참조 pose를 강제하지 않는다. 모든 recovery 비교군에서 보상은 동일하게 유지한다.
- `op=30` 등 Fix6 nominal 설정은 유지한다. 복구 보상의 계수는 validation에서 선정하고 manifest에 기록한다. reward tuning 자체는 연구 기여가 아니다.
- recovery episode의 tracking-error termination은 완화하되 hard failure와 60-step 초기 복구 horizon을 유지한다. 모든 recovery 비교군에 동일 적용한다.
- 학습 reset의 초기 혼합 비율: 정상 anchor 20%, 실패 상태 80%. failure 종류별 균형 sampling을 사용한다. 이 비율은 pilot에서 검증한다.

### 8.2 학습 및 비교

- B1b: controlled perturbation state 기반 uniform reset.
- B2: 실제 실패 상태 기반 uniform reset. B1b와 네트워크, reward, 후보 분포, 학습량, hard termination, horizon을 일치시킨다.
- B2에서 학습한 하나의 recovery checkpoint를 B3/B4 목표 선택 비교에 공통 사용한다. B3/B4 사이에 추가 policy fine-tuning을 하지 않는다.

**Gate G2:** 독립 validation snapshot에서 최소한 일부 목표에 대해 handoff와 최종 성공이 관측되어야 한다. handoff는 증가하지만 최종 성공이 낮으면 nominal continuation 또는 handoff 조건을 재검토한다. 목표를 맞추지 않고 보상을 높이는 현상도 영상으로 점검한다.

## 9. 실험 E3 — Recoverability Estimator 학습 및 검증

### 9.1 라벨 생성

E2의 recovery policy와 nominal policy를 고정하고 snapshot $i$, 후보 $j$마다 $K$번 rollout한다. 목표 도달 후에는 실제로 nominal policy를 실행하여 최종 결과를 측정한다. 복구하지 못했거나 deadline을 초과하면 최종 라벨은 0이다. Z0는 nominal continuation을 그대로 실행한다.

$$
\hat q_{ij}=\frac{1}{K}\sum_{k=1}^{K}Y_{ijk},\qquad Y_{ijk}\in\{0,1\}.
$$

Pilot: 500 snapshots × 4 candidates × 8 rollouts = 16,000 branches. Main: 2,000 snapshots × 4 × 8 = 64,000 branches. 후보가 mask되면 해당 조합은 제외하고 실제 실행 수를 기록한다. $K=8$의 성공률 추정은 불확실하므로 후보 선택이 애매한 validation/test 상태의 oracle 분석은 $K=32$ 이상으로 확대할 수 있다. test oracle용 rollout과 실제 방법 평가용 rollout은 독립 seed를 사용한다.

### 9.2 모델 비교

| ID | 입력 / 방법 | 목적 |
|---|---|---|
| M0 | 목표까지의 위치 오차와 남은 시간을 이용한 logistic model | 단순 오차 기준 |
| M1 | 위치·회전·phase 오차 + 남은 시간 | 강한 geometry/time baseline |
| M2 | M1 + 책 및 손목의 상대 pose/velocity, root/feet 상태 | 물리 상태 효과 |
| M3 | M2 + 실제 접촉 정보 또는 명시된 proxy | 접촉 정보 효과 |
| M4 | M3 + 과거 상태/기존 history embedding | 시계열 정보 효과 (선택) |

모든 모델에 후보 목표 표현과 남은 시간 예산을 일관되게 제공한다. M0도 목표별 거리와 시간 예산을 사용할 수 있도록 하여 비교를 공정하게 한다. M2~M4의 첫 구현은 MLP 2층(128,128), sigmoid output, Adam lr=3e-4, batch size=256, 최대 100 epochs, validation early stopping 10 epochs를 제안한다. history embedding 차원 및 가용성은 실제 코드에서 확인한다. 모델 크기와 입력 정규화 방식은 기록한다.

손실 함수 (rollout count를 반영한 binomial/BCE):

$$
\mathcal L=-\frac{1}{\sum_{ij}K_{ij}}\sum_{ij}K_{ij}\left[\hat q_{ij}\log p_{ij}+(1-\hat q_{ij})\log(1-p_{ij})\right].
$$

성공/실패 불균형은 split별 보고하고, calibration을 왜곡할 수 있는 임의 class weighting은 초기에는 피한다. 필요시 validation에서 calibration을 수행한다. 데이터셋은 policy version에 종속되므로 policy가 바뀌면 기존 라벨을 그대로 현재 정책의 정답으로 사용하지 않는다.

### 9.3 평가

- Brier score, NLL, AUROC/AUPRC, reliability diagram, ECE (bin 수와 표본 수 명시).
- 동일 snapshot 내 후보 순위 정확도, top-1 선택 성공률, oracle regret.
- 오차가 비슷한 상태에서 성공 가능성을 구별하는지, 미사용 교란에서 calibration이 유지되는지 분석한다.
- 예측 성능만 좋고 실제 목표 선택 성능이 개선되지 않으면 H3의 근거가 되지 않는다.

## 10. 실험 E4 — Main Experiment (핵심 비교)

| ID | 방법 | 학습 / 선택 방식 | 검증 목적 |
|---|---|---|---|
| B0 | Fix6 원본 | 기존 policy만 실행 | 기준 |
| B1 | Fix6 추가 학습 | 동일 추가 transition budget, 기존 설정 | 단순 추가 학습 효과 |
| B1b | Random-perturb recovery | 교란 상태 학습 + heuristic 선택 | 강건성 학습 대조 |
| B2 | Failure-buffer recovery | 실제 실패 상태 학습 + 현재 phase anchor 우선 | 고정 목표 선택 진단 |
| B3 | Failure-buffer recovery + heuristic | B2와 동일 checkpoint, 모든 후보 중 정규화된 거리 최소 선택 (Z0 포함 규칙 사전 고정) | 강한 목표 선택 baseline |
| B4 | Proposed | B3와 동일 checkpoint/후보, learned $Q_{rec}$로 선택 | **주가설 검증** |
| B5 | B4 + frontier curriculum | 추가 학습 예산을 맞춘 경계 중심 reset | 선택 확장 |
| O | Empirical oracle | 동일 후보에서 독립 반복 rollout 평균이 최대인 목표 | 진단용 상한 근사, 배포 방법 아님 |

H4의 직접 비교는 B1b와 B3를 동일 heuristic으로 평가한다. B2는 고정 anchor의 진단군이다. B3/B4가 Z0를 포함하는 방식은 validation에서 고정한다. 예: heuristic은 현재 상태가 handoff 기준에 이미 근접하면 Z0, 아니면 정규화된 anchor 거리 최소 선택. B4는 Z0도 확률 예측 후보로 사용한다.

### 10.1 두 가지 평가 프로토콜

**A. Paired snapshot evaluation (주평가):** 모든 방법을 동일한 held-out 실패 snapshot에서 시작한다. 최초 교란과 실패 상태를 공통으로 하여 순수 복구 능력을 비교한다. 최소 100개 독립 episode 기반 snapshot, 가능하면 200개 이상. snapshot당 4 stochastic trials를 초기값으로 사용한다. 실제 남은 episode deadline을 공통 적용한다.

**B. End-to-end evaluation:** frame 2에서 시작해 정상/기존 초기 교란/post-grasp 교란 조건을 실행한다. 동일한 외력 timing rule, 평가 seed, deadline을 사용한다. lift 실패 및 trigger 미발생 episode도 전체 성공률 분모에 포함한다. 기존 96회 평가 형식을 유지하고 가능하면 조건별 추가 반복을 수행한다.

학습 seed는 최소 3개 (0/1/2 권장). 고정 Fix6 seed 0에서 recovery seed만 바꾸는 실험은 recovery 학습 변동성만 평가한다. nominal policy까지 독립 학습한 결과가 확보되지 않으면 그 제한을 명시한다. 가능하면 nominal seed 1/2에서도 핵심 B3/B4 비교를 반복한다.

### 10.2 주평가지표와 통계

| 지표 | 정의 |
|---|---|
| **Post-failure functional task success (primary)** | 공통 실패 snapshot에서 deadline 내 최종 과제 성공 비율 |
| Handoff success | 목표 복구 조건을 만족한 비율 (Z0 선택 시 동일한 정상 상태 복귀 기준으로 기록) |
| Recovery time | trigger부터 handoff까지 실제 control steps / seconds |
| End-to-end functional success | 전체 episode에서 과제 성공 비율 |
| Re-failure rate | handoff 성공 후 재실패한 비율 |
| Normal performance degradation | 교란 없는 조건에서 baseline 대비 성공률 및 기존 추적 성능 변화 |
| Recovery basin coverage | 사전 정의된 교란 grid에서 성공률이 기준 이상인 cell 비율 |
| Compute efficiency | 추가 simulator transitions, wall-clock GPU hours, estimator latency |

Recovery time은 성공한 사례의 시간과 전체 실패율을 함께 제시한다. 실패를 빠른 복구로 계산하지 않는다. 필요하면 timeout을 포함한 time-to-event 분석을 추가한다. Recovery basin은 선택한 저차원 교란 공간의 경험적 coverage이며 전체 물리 상태 공간의 부피가 아니다.

주비교 B4−B3의 성공률 차이(percentage points)와 95% CI를 보고한다. 동일 snapshot의 반복 rollout을 독립 표본으로 간주하지 말고 episode/snapshot 단위 paired cluster bootstrap을 사용한다. 학습 seed별 결과 및 평균/표준편차를 별도로 제시한다. 3개 seed만으로 강한 통계적 일반화를 주장하지 않는다. 부차 비교는 exploratory로 구분하거나 다중비교 보정을 사용한다.

### 10.3 성공 판단 기준 (사전 등록용 제안)

- B4가 B3보다 주지표에서 +10 percentage points 이상 개선되고 paired 95% CI가 0을 초과하면 실질적인 효과의 근거로 판단한다.
- 교란 없는 end-to-end functional success의 하락이 5 percentage points 이내인지 확인한다. 이 허용폭은 pilot에서 근거를 정한 후 test 전에 고정한다. CI가 넓으면 비열등성을 입증했다고 주장하지 않는다.
- estimator의 Brier score가 M1보다 낮고 목표 선택 성능이 개선되는지 확인한다.
- B4가 B3를 이기지 못하더라도 후보별 성공률의 차이, calibration failure, nominal continuation 병목을 분석하여 부정적 결과를 보고한다.

## 11. 실험 E5 — Ablation, Robustness, Recovery Basin

| 실험 | 제거/변경 요소 | 질문 |
|---|---|---|
| A1 | learned selection → nearest anchor | 확률 기반 목표 선택이 필요한가? |
| A2 | $Q_{rec}$ → $Q_{hit}$ | 단순 복구 도달 확률보다 과제 재개 성공 확률이 중요한가? |
| A3 | contact feature 제거 | 접촉 정보가 목표 선택에 기여하는가? |
| A4 | history feature 제거 | 현재 상태만으로 충분한가? |
| A5 | 실제 실패 reset → random perturbation reset | 실제 실패 경험의 효과는 무엇인가? |
| A6 | 미래 anchor 제거 | 다양한 재개 목표가 필요한가? |

A1은 B3/B4 주비교와 동일하므로 중복 학습하지 않는다. A2/A3/A4는 고정된 recovery checkpoint의 라벨을 재사용할 수 있다. A5는 B1b/B3를 재사용한다. A6는 동일 estimator에서 후보 mask만 바꾸는 진단 실험과, 필요할 경우 후보 집합을 고정한 재학습 실험을 구분한다.

Recovery basin은 예를 들어 책의 수평 교란 $\Delta x,\Delta y\in\{-10,-5,0,5,10\}$ cm의 25개 grid에서 공통 snapshot/seed로 평가한다. 각 cell의 성공률과 표본 수를 표시한다. 50% 또는 80% 이상 성공 cell 비율을 사전 지정해 비교하고, 미사용 교란 강도 및 timing에서 별도 평가한다. 회전·속도 교란은 별도 1D 곡선 또는 2D slice로 표현한다.

## 12. 선택 실험 E6 — Recovery Frontier Curriculum

이 단계는 E4에서 learned target selection의 효과가 확인된 후에만 진행한다. 핵심 연구에 불필요한 요소를 동시에 추가하지 않는다.

현재 policy에 대한 $p_i=\max_j\widehat Q_{rec}(x_i,z_j,g,b_i)$를 이용하여 성공과 실패의 경계에 가까운 상태를 더 자주 샘플링한다.

$$
P(i)=\eta\frac{1}{N}+(1-\eta)\frac{p_i(1-p_i)}{\sum_l p_l(1-p_l)}.
$$

초기 $\eta=0.2$. 분모가 0에 가까우면 uniform으로 대체한다. 예측이 잘못된 상태를 배제하지 않도록 uniform exploration을 유지하고, 실패 종류별 quota를 둔다. 일정 transition 간격으로 새 policy rollout 라벨을 수집하고 estimator를 갱신한다. 오래된 라벨의 policy version을 구분한다. 예측 불확실성과 성공 확률 0.5는 동일 개념이 아님에 유의한다.

대조군은 uniform failure sampling과 단순 error-priority sampling. 초기 recovery checkpoint, 총 추가 simulator transitions, 라벨 생성 예산을 일치시킨다. 고정 평가 pool에서 recovery basin coverage 및 성공률의 learning curve/AUC를 비교한다. curriculum의 효과가 없다면 논문 핵심에서 제외한다.

## 13. 구현 계획 (Codex/팀원용)

확인된 기존 경로:

```text
repos/skillmimic-v2/
  environment_iteration/protocol.json
  environment_iteration/iterations/fix-6/iteration.json
  environment_iteration/iterations/fix-6/env.yaml
  experiments/configs/train/parahome.yaml
  experiments/checkpoints/hist_encoder/parahome_hist60.ckpt
```

아래는 **신규 제안 경로**이며 현재 존재한다고 가정하지 않는다. 실제 task class, reset, observation, reward, evaluator 구현 위치는 저장소에서 검색 후 확정한다.

```text
repos/skillmimic-v2/experiments/recoverability/
  README.md
  configs/recovery_protocol_v1.json
  configs/recovery_train.yaml
  collect_failures.py
  snapshot_io.py
  build_target_library.py
  train_recovery.py
  label_recoverability.py
  train_estimator.py
  evaluate_recovery.py
  analyze_results.py
  tests/
    test_snapshot_restore.py
    test_goal_mask.py
    test_handoff.py
    test_deadline.py
    test_split.py
repos/skillmimic-v2/experiments/runs/fix6_recoverability/
  <experiment_id>/<train_seed>/
```

| 단계 | 구현 | 완료 조건 |
|---|---|---|
| P0 | 코드/설정/체크포인트 inventory, commit 고정 | 경로 및 hash manifest 생성 |
| P1 | failure logging, functional evaluator | 원래 평가 재현 및 영상과 label 일치 |
| P2 | snapshot export/restore, controlled perturbation | 반복 복원 및 history/phase 검증 |
| P3 | anchor library, goal mask, handoff | 목표 변경 시 물리 상태 teleport 없음 |
| P4 | recovery policy 및 PPO reset integration | 짧은 smoke test 후 학습 가능 |
| P5 | branch rollout labeling | 후보별 label과 비용 저장 |
| P6 | estimator, heuristic selector | 동일 checkpoint에서 selector 교체 가능 |
| P7 | paired evaluation, analysis | 모든 비교군 동일 평가 manifest |

구현 주의사항:

- 원본 fix-6 설정, checkpoint, protocol v1 및 기존 task-avoidance 실험 결과를 덮어쓰지 않는다.
- 목표 선택이나 handoff 시 책 또는 humanoid의 물리 상태를 강제로 목표 상태로 바꾸지 않는다. snapshot reset은 실험 시작/학습 초기화에만 사용한다.
- phase를 재지정할 때 policy observation/history는 실제 과거 물리 상태를 유지한다. 허구의 reference history로 교체하지 않는다. nominal handoff에서 history와 phase의 의미가 일치하는지 확인한다.
- 기존 net contact force만으로 특정 손가락-책 접촉쌍을 단정하지 않는다. 센서 가용성을 점검한다.
- 실제 실행 명령과 옵션은 기존 CLI 확인 후 README에 기록한다. 본 문서에서 존재 여부가 확인되지 않은 실행 명령을 확정하지 않는다.
- GPU 작업은 기존 프로젝트 규칙에 따라 한 번에 하나씩 수행한다. 팀원 승인 없이 장시간 학습을 시작하지 않는다.

## 14. 계산 예산과 일정

Fix6 기준 3,000 epochs = 196.608M transitions / 약 8.3 GPU hours. 같은 환경 수와 rollout length를 가정하면 500 epochs = 32.768M transitions / 약 1.38 h, 1,000 epochs = 65.536M / 약 2.77 h. 새 reset 및 goal conditioning, 라벨 생성의 오버헤드는 별도로 측정한다.

| 단계 | 초기 예산 | 비고 |
|---|---|---|
| E0/E1 | 기존 checkpoint 평가, 100~200 snapshots | 재학습 없이 시작 |
| E2 pilot | 2개 학습군 × 500 epochs × 1 seed | 약 2.8 h 기준 환산 |
| E3 pilot labeling | 500 × 4 × 8 branches | 최대 16,000 branches, branch 길이에 따라 비용 변동 |
| E4 main training | B1, B1b, B2 각각 1,000 epochs × 3 seeds | 약 24.9 h 기준 환산 |
| E3 main labeling | 2,000 × 4 × 8 branches | 최대 64,000 branches / recovery checkpoint, 추가 예산 |
| E4 B3/B4 | 동일 B2 checkpoint 공유 | 추가 PPO 학습 없음 |
| E5 | 동일 checkpoint 재사용 | 대부분 평가/estimator 재학습 |
| E6 | gate 통과 시 별도 예산 승인 | 선택 사항 |

1,000 epochs는 pilot 기반 초기 main 예산이다. 모든 학습군의 성능이 아직 증가 중이면 동일 transition 수로 연장한다. B3/B4의 핵심 비교는 policy와 라벨 수집 비용을 공유한다. B0는 추가 학습 없는 reference이므로 B4와 계산량이 동일하다고 주장하지 않는다. B1/B1b/B2는 PPO 학습 transition을 맞추고, 제안 방법의 label rollout·snapshot replay까지 포함한 총 비용을 따로 보고한다. 필요시 B1에 같은 총 simulator budget을 부여하는 compute-matched 대조를 추가한다.

예: main labeling의 branch당 최대 300 steps라면 64,000 × 300 = 19.2M transitions/checkpoint의 상한이며, 3개 recovery seed에 독립적으로 수행하면 최대 57.6M이다. 실제 종료 길이, mask, replay 비용에 따라 달라진다. GPU throughput을 측정한 뒤 전체 시간표를 업데이트한다.

| 주차 | 목표 | 산출물 |
|---|---|---|
| 1주차 | E0/E1, 기능적 성공 정의 및 snapshot 검증 | baseline/실패 분석, G0/G1 판단 |
| 2주차 | P3/P4, recovery pilot | recovery checkpoint, G2 판단 |
| 3주차 | E3 pilot, 목표 선택 비교 | estimator 성능, main go/no-go |
| 4~5주차 | E4 독립 seed 및 본 실험 | 주결과, CI, 영상 |
| 6주차 | E5 ablation/robustness | 분석표 및 recovery basin |
| 7주차 이후 | 필요시 E6, 논문 정리 | curriculum 결과 또는 후속 연구 계획 |

일정은 GPU 가용성과 수렴에 따라 달라지는 제안이다. 2주밖에 없다면 E0 → E1 → E2 pilot → E3/E4 B3/B4 단일 seed 비교를 우선하고 결과를 preliminary로 표시한다.

## 15. 논문용 결과 및 재현성 산출물

필수 결과:

1. Baseline failure taxonomy: 정상/교란, `off_path`/`lead`/낙상/기타, 최초 실패 시점.
2. Recoverability analysis: 위치 오차 vs 경험적 최종 성공률, 동일 실패 상태에서 후보별 성공률 차이.
3. Estimator evaluation: Brier/NLL, reliability diagram, 후보 순위 및 oracle regret.
4. Main results: B0/B1/B1b/B2/B3/B4의 주지표, handoff, end-to-end 성공률, 낙상 및 비용.
5. Ablation: $Q_{hit}$ vs $Q_{rec}$, contact/history, candidate library, failure reset.
6. Recovery basin heatmap: 공통 색상 범위, cell별 표본 수, held-out perturbation 결과.
7. Qualitative video: 동일 실패 snapshot에서 B0/B3/B4의 물체 경로, 손 상태, 목표 선택, handoff, 최종 성공을 동기화하여 비교. 실패 사례도 포함한다.

각 실행 폴더에 `manifest.json`, `config.yaml`, `episodes.csv`, `trajectories.npz` 또는 동등한 형식, `summary.json`, `stdout.log`, `checkpoint_hashes.json`을 저장한다. raw data와 aggregation code를 분리하고, 누락/중단 episode의 처리 규칙을 명시한다. 기존 저장소의 결과 저장 규칙과 충돌하지 않도록 별도 폴더를 사용한다.

## 16. 선행연구 및 독창성 검토

아래는 연구 착수 전 대조할 대표 문헌이다. 본 계획에서는 문헌 전체를 체계적으로 재검토하지 않았으므로, 아래 차별화 방향은 검증해야 할 가설이다.

| 연구 | 비교할 개념 | 본 연구에서 검증할 차이 |
|---|---|---|
| [SkillMimic-V2](https://arxiv.org/search/?query=SkillMimic-V2&searchtype=all) | ATS, STF, buffer node, history | 실제 실패 상태에서 복구 목표별 최종 성공을 학습하는지 |
| [InterMimic](https://sirui-xu.github.io/InterMimic/) | physical state initialization, contact-aware imitation | 정상 상태 초기화와 실패 후 과제 재개의 차이 |
| [Recovery RL](https://arxiv.org/abs/2010.15920) | 안전 critic, recovery policy | 안전 영역 복귀와 최종 HOI 과제 성공의 차이 |
| [Reverse Curriculum Generation](https://arxiv.org/abs/1707.05300) | 성공 가능 경계 기반 curriculum | 실제 post-grasp 실패 분포와 목표별 복구 가치 |
| [HER](https://arxiv.org/abs/1707.01495) | 실패 경험 재활용 및 goal relabeling | 원래 과제 목표 유지, 복구 목표만 변경 |
| [Go-Explore](https://arxiv.org/abs/1901.10995) | 상태 저장 및 재탐색 | contact-rich 물리 상태에서 목표 선택과 handoff |

추가 검색 필수: `RecoveryChaining`, `Kintsugi-VLA`, `goal-conditioned recovery policy`, `recoverability estimation`, `learning initiation sets`, `skill chaining`, `humanoid object interaction failure recovery`. 특히 목표별 성공 확률을 이용해 복구 기술을 선택하고 원래 과제로 복귀하는 기존 연구가 있는지 확인한다. 직접적인 선행연구가 발견되면 비교 baseline에 포함하거나 연구 기여를 contact-rich whole-body motion imitation의 구체적 문제로 좁힌다. 이름이나 최초성은 문헌 확인 전에 확정하지 않는다.

## 17. 즉시 실행할 체크리스트

- [ ] 현재 저장소 commit SHA 및 Fix6 3,000 epoch checkpoint 확보/해시 기록.
- [ ] `place_book` 시연 마지막 프레임 확인 및 functional success 정의 확정.
- [ ] 기존 protocol v1 정상/교란 결과 재현.
- [ ] frame 85 및 실제 post-grasp anchor에서 nominal continuation 검사.
- [ ] 첫 `off_path` 전후 상태를 기록하고 실제 물리적 실패와 phase mismatch 구분.
- [ ] snapshot restore 및 history/phase 일치 검증.
- [ ] 동일 실패 상태에서 continue/현재/이전/미래 anchor 비교 pilot.
- [ ] G0/G1 통과 후에만 recovery PPO 학습 시작.
- [ ] recovery checkpoint를 고정하고 후보별 rollout 라벨 수집.
- [ ] M0~M3 estimator 및 B3/B4 paired pilot 비교.
- [ ] 평가 threshold, split, primary metric, compute budget 확정 후 독립 test 실행.

**가장 먼저 해야 할 일:** estimator를 만드는 것이 아니라, Fix6의 정상 post-grasp 상태에서 최종 과제 수행이 가능한지, 그리고 동일한 실패 상태에서 복구 목표를 바꾸면 실제 성공 가능성이 달라지는지 확인하는 것이다. 이 두 결과가 연구의 출발 조건이다.

## 18. 확인한 저장소 자료

- [README / repository](https://github.com/chaseungjoon/3dv-project)
- [BASELINE.md][baseline]
- [PLAN.md][plan]
- [Fix6 iteration.json][iteration]
- [Fix6 env.yaml](https://github.com/chaseungjoon/3dv-project/blob/main/repos/skillmimic-v2/environment_iteration/iterations/fix-6/env.yaml)
- [기존 protocol.json][protocol]

공개 `main` 문서를 기준으로 작성했으며 commit SHA는 확인되지 않았다. 실제 구현 시작 시 SHA를 고정하고 모든 경로, 데이터, 체크포인트 및 평가 정의를 다시 확인한다. 본 문서는 연구 계획이며 학습 결과나 독창성 검증 보고서가 아니다.

[baseline]: https://github.com/chaseungjoon/3dv-project/blob/main/BASELINE.md
[plan]: https://github.com/chaseungjoon/3dv-project/blob/main/PLAN.md
[iteration]: https://github.com/chaseungjoon/3dv-project/blob/main/repos/skillmimic-v2/environment_iteration/iterations/fix-6/iteration.json
[protocol]: https://github.com/chaseungjoon/3dv-project/blob/main/repos/skillmimic-v2/environment_iteration/protocol.json
