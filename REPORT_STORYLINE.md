# 보고서 흐름과 데이터 정제 인계: 책 운반은 왜 마지막에서 실패했는가

> 기준: 2026-12-05 확인한 [`main` 커밋 82cccaf](https://github.com/chaseungjoon/3dv-project/commit/82cccafafa15b23daafc040c27ad26685131d205). [PR #3](https://github.com/chaseungjoon/3dv-project/pull/3)은 당시 미병합이므로 결과를 별도로 표시한다. 전체 실험의 상세 연혁은 [RESEARCH_JOURNEY.md](RESEARCH_JOURNEY.md)에 둔다. **이 문서는 보고서 집필자와 데이터 정제 담당자가 함께 쓰는 인계 명세다.**

## 보고서의 중심 문장

**SkillMimic V2 기반 책 운반 정책은 교란 뒤 목표 근처까지 갈 수 있어도 방향·자세 유지에서 최종 성공이 갈렸고, 이 구간의 성공 판정과 어긋난 학습 보상 조건을 제거하자 성공률과 학습 안정성이 크게 개선됐다.**

이 문장을 보고서의 질문·분석·결과·결론에 일관되게 사용한다. **분기 기반 상태 선택은 추가 이득을 확인하지 못한 비교 실험**으로 정직하게 다룬다. 현재 자료의 범위는 책 놓기 시연 하나와 Fix6 epoch 3000 체크포인트다.

## 권장 제목과 질문

- **제목 후보:** 교란 후 책 운반의 종단 배치 실패 분석과 학습 보상 수정
- **핵심 질문:** 책을 목표 근처까지 가져왔는데도 과제를 끝내지 못하는 이유는 무엇이며, 그 원인을 바꾸면 최종 성공이 개선되는가?
- **검증한 가설:** 정책 간 최종 성공 차이는 위치 도달보다 방향 정렬·10스텝 유지에서 주로 발생한다(H1). 그 단계의 유지 보상 조건 하나가 실제 성공 행동의 학습을 막는다(H3).

## 본문은 세 막으로 쓴다

### 1막. 문제가 어디서 드러났는가 — 짧게

SkillMimic V2 재현과 Fix6 구축을 **연구의 출발점 1~2문단**으로 소개한다. 초기 공개 구성·수정 환경을 논문 수준 학습량까지 돌려도 엄격한 시연 경로 성공은 0%였고, 수정 환경은 책을 들지만 운반 중 놓쳤다. 이후 Fix6가 집기·운반을 맡고, 정책 B가 집기 후 마지막 배치를 맡도록 했다. B는 집기 후 상태에서는 유망했지만 처음부터 단독 실행하면 실패했다. [초기 학습량 실험](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/archive/TRAINING_BUDGET_RESULTS.md) · [Fix6 기준](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/BASELINE.md) · [B 설계](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROPOSAL.md)

전환 시점·조기 경보·짧은 복구·전환 상태 재학습을 한 문단과 **요약표 한 개**로 묶는다. 일부 교란 조건에서 즉시 B가 유리했지만, 더 빠른 전환이나 분포 변경이 최종 성공을 일관되게 높이지 못했다. 특히 동일 보상으로 B를 다시 학습할 때 최종 성공이 시드에 따라 크게 흔들렸다. 그래서 보고서의 질문을 **‘언제 바꿀까?’에서 ‘B가 무엇을 못 배우고 있나?’로 이동**시킨다. [전환 비교 진단](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/REPORT.md) · [PROGRESS 15절](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md)

### 2막. 실패를 나누니 원인이 보였다 — 보고서의 핵심 분석

같은 D0 평가를 `위치 도달 → 방향 30° 진입 → 10스텝 유지`로 분해한다. H1 결과에서 정책 간 log 최종 성공 변동의 방향 항은 **74%**, 유지 항은 **27%**, 위치 항은 **−2%**였다. 이는 위치 전 실패가 적다는 뜻이 아니다. **실패의 절대 건수와 정책 간 성공 차이를 만드는 단계는 다르다**는 점을 그림 한 장으로 보여준다. [PROGRESS 16절](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md)

이어지는 관찰은 명확하다. 성공 판정은 책 보유·위치 10cm·방향 30°·10스텝 유지인데, 기존 유지 보상은 여기에 **‘느린 책’ 조건을 추가**했다. 성공 판정의 공간·방향 조건을 충족한 평가 스텝 중 **69~77%가 그 추가 조건 때문에 유지 보상을 받지 못했다.** 이 관찰로 **같은 시작 상태에서 보상 조건 하나만 바꾸는 실험**을 설계했다. [보상 정의](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROPOSAL.md) · [진단 결과](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md)

### 3막. 무엇이 실제로 성능을 바꿨는가 — 주 결과

**시작 상태 × 보상** 2×2를 본문의 중심 표로 둔다. 숫자는 병합된 [PR #4](https://github.com/chaseungjoon/3dv-project/blob/7bff5273b553fa2ba15b082009efd87ade62e548/H1_deep_research.md)의 같은 평가에서만 가져온다.

| 학습 시작 상태 | 기존 보상 | ‘느린 책’ 조건을 뺀 보상 |
| --- | ---: | ---: |
| 집기 후 + D0 전환 상태 | A **5.0%** | A′ **29.5%** |
| 집기 후 + D0 전환 + 목표 근처 상태 | B **14.0%** | C **36.9%** |

- **보상 단독 효과:** A′−A **+24.6%p [95% 구간 +14.7, +32.5]**, 학습 계보 6/6 개선.
- **새 보상 아래 목표 근처 시작 상태의 추가 효과:** C−A′ **+7.4%p [+5.2, +9.8]**, 6/6 개선.
- **같은 종단 은행에서 보상 효과:** C−B **+23.0%p [+14.8, +30.7]**, 6/6 개선.
- **시드 간 변동:** B의 최종 성공 표준편차 **11.3%p**, C는 **4.2%p**.

결론은 **보상 수정이 이 과제의 가장 큰 확인된 변화이고, 수정 보상 위에서는 목표 근처 상태 학습도 도움을 준다**는 것이다. 기존 보상에서 목표 근처 상태만 추가한 H2는 **+9.0%p [−5.1, +21.3]**으로 불확실했다. 이 순서를 지켜야 처음에는 H2가 불확실했고 나중에는 새 보상 아래에서 추가 효과가 확인된 이유가 전달된다. [PROGRESS 17~18절](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md)

## 분기 기반 선택은 어디에 둘까

**방법을 시험하고 내려놓은 결과**로, 본문 결과 끝에 짧은 절 또는 한 단락만 둔다. 같은 실패 직전 상태를 반복 실행하자 **1,433개 중 501개(35.0%)**에서 성공·실패가 섞였다. 그러나 그 상태를 골라 학습해도 단계별 실패율 기준선 대비 **+0.7%p [−1.4, +2.7]**, 미사용 교란에서는 **+0.0%p [−2.4, +2.1]**였다. 그래서 ‘분기 신호는 측정되지만 추가 학습 이득은 이 실험에서 확인되지 않았다’고 쓴다. 복잡한 선택기를 핵심 기여로 제시하지 않는다. [PR #4 실험 1·2](https://github.com/chaseungjoon/3dv-project/blob/7bff5273b553fa2ba15b082009efd87ade62e548/H1_deep_research.md)

## 필요한 그림·표는 세 개면 충분하다

1. **연구 흐름 그림:** 재현·Fix6 → B 인계 → 전환 방법의 한계 → H1 단계 분해 → 보상 수정 → 분기 선택의 부정적 결과. 각 화살표에 ‘다음 질문’을 한 줄씩 쓴다.
2. **단계별 병목 그림:** 위치 도달, 방향 진입, 유지의 정책 간 변동. 실패 건수와 변동 기여를 서로 다른 표기·축으로 구분한다.
3. **2×2 결과 표:** 위의 A·A′·B·C 표에 학습 시드별 점 또는 범위를 덧붙인다. 서로 다른 실험의 수치를 같은 표에 섞지 않는다.

전환 시점별 상세 수치, 경보 후보별 비교, 분기 선택의 모든 군별 표는 **부록**에 둔다. 본문에서는 이 결과가 왜 핵심 질문을 바꿨는지만 설명한다.

## 데이터 정제 담당자에게 전달할 작업 범위

**목표는 새로운 성공률을 만들어내는 것이 아니라, 보고서의 세 그림·표를 각 실행의 원자료에서 재생성하고 출처를 추적 가능하게 만드는 것**이다. 작업을 `P0 요약표 확인 → P1 회차별 검증 → P2 궤적·영상 점검` 순서로 진행한다. 원본 실행 산출물이 없는 경우에는 저장소 문서의 집계값을 그대로 `reported_only`로 남기고, 회차별 수치인 것처럼 역산하지 않는다.

### 1. 자료 목록과 접근 상태

| 우선순위 | 데이터 묶음 | 보고서에서 쓰는 부분 | 저장소에서 확인할 위치 | 로컬 실행 산출물 |
| --- | --- | --- | --- | --- |
| P0 | 초기 SkillMimic V2 재현 | 출발점 1~2문단 | [초기 기준](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/archive/BASELINE_SKILLMIMIC_2.md), [전체 학습량 결과](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/archive/TRAINING_BUDGET_RESULTS.md) | 있다면 `repos/skillmimic-v2/experiments/results_paper_budget/`의 평가 곡선·요약 |
| P0 | Fix6 기준 | 문제 정의 | [BASELINE](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/BASELINE.md), [자동 분석 REPORT](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/repos/skillmimic-v2/environment_iteration/iterations/fix-6/analysis/e3000/REPORT.md) | 평가 JSON·NPZ, 체크포인트는 실행 PC에 있을 수 있음 |
| P0 | 전환 시점과 조기 경보 | 1막 요약표 | [PLAN 완료 실험](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PLAN.md), [PROGRESS 1~14절](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md), [루트 REPORT](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/REPORT.md) | 여러 `experiments/runs/fix6_recovery_*/.../REPORT.md`, CSV·NPZ는 Git 제외 가능 |
| P0·P1 | B 재학습 및 H1 단계 분해 | 병목 그림 | [PROGRESS 15~16절](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md), [진단 README](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/repos/skillmimic-v2/experiments/terminal_diagnosis/README.md) | `repos/skillmimic-v2/experiments/runs/fix6_terminal_diagnosis/v1/main/episodes.csv`, `replicate_episodes.csv`, `summary.json` |
| P0·P1 | H2·H3와 2×2 | **본문 핵심 표** | [PROGRESS 17~18절](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PROGRESS.md), [H1 심화 결과](https://github.com/chaseungjoon/3dv-project/blob/7bff5273b553fa2ba15b082009efd87ade62e548/H1_deep_research.md), [종단 시작 README](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/repos/skillmimic-v2/experiments/terminal_start/README.md) | `runs/fix6_terminal_start/v1/main/`, `runs/fix6_terminal_branch/v1/main/`의 `summary.json`, `d0_<정책>_.{json,npz}` |
| P1 | 분기 기반 선택 | 부정적 결과 단락·부록 | [H1 심화 결과](https://github.com/chaseungjoon/3dv-project/blob/7bff5273b553fa2ba15b082009efd87ade62e548/H1_deep_research.md), [분기 README](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/repos/skillmimic-v2/experiments/terminal_branch/README.md) | `runs/fix6_terminal_branch/v1/main/`의 `branch_<계보>.json`, `banks.json`, `d0_*`, `unseen_*`, `summary.json` |
| P1·P2 | PR #3 보상 후속 평가 | 별도 검증 단락 | [PR #3 PROGRESS 18절](https://github.com/chaseungjoon/3dv-project/blob/d0f3a5c3897c1315127f67472a516d5df25e2709/PROGRESS.md), [실험 README](https://github.com/chaseungjoon/3dv-project/blob/d0f3a5c3897c1315127f67472a516d5df25e2709/repos/skillmimic-v2/experiments/reward_followup/README.md) | `runs/fix6_reward_followup/v1/main/`의 `summary.json`, 조건별 JSON·NPZ·영상 |

위 `runs/...` 경로는 대부분 **실험 PC의 로컬 출력 경로**다. 원본 파일이 Git에서 보이지 않는 것을 실험이 없었다는 뜻으로 해석하지 않는다. 원자료를 받기 전에는 저장소의 표를 `문서 보고값`으로만 관리한다. 로컬 실행 산출물을 받으면 `manifest.json`, checksum, 생성 시각, PR/커밋을 함께 보관한다.

### 2. 보고서 수치의 출처 우선순위

1. **실험 내부 비교:** 같은 실행의 `summary.json`과 회차별 파일로 수치를 재계산한 값. `manifest`에 기록된 정책·시드·평가 정의가 일치해야 한다.
2. **원자료가 없는 경우:** 해당 브랜치의 `PROGRESS.md` 또는 `H1_deep_research.md`에 적힌 표를 인용하고 `reported_only`로 표시한다.
3. **서로 다른 실험을 연결한 해석:** 표의 수치를 합치지 않고 본문에 ‘후속 질문을 만들었다’는 연구 흐름으로만 사용한다.

`main`의 PR #4 A′와 열린 PR #3 D는 이름·설명이 비슷해도 **다른 실행 ID**로 둔다. 값이 다른 이유가 확인되기 전에는 한 행으로 합치거나 평균하지 않는다. PR #3에서 새로 평가한 F·D와 기존 기록을 재사용한 A·B·C도 `evaluation_origin`으로 구분한다.

### 3. 표준화할 식별자와 단위

최소한 아래 열을 갖는 **실험 원장**을 먼저 만든다. 열 이름은 제안 형식이며 실제 원본 필드명과 매핑표를 별도로 남긴다.

| 열 | 의미·주의 |
| --- | --- |
| `source_ref`, `source_path`, `source_status` | 커밋 SHA 또는 PR head SHA, 원자료 경로, `raw`/`reported_only`/`missing` |
| `experiment_id`, `run_id`, `cohort_id` | 예: `terminal_branch_exp0`, `pr4_main`; 서로 다른 PR·평가 조건을 같은 cohort로 묶지 않음 |
| `policy_id`, `train_seed`, `eval_seed`, `start_slot` | `B0`(초기 B), `A`, `B`, `C`, `Aprime_PR4`, `D_PR3`처럼 이름 충돌 방지 |
| `start_bank`, `reward_variant`, `checkpoint_sha` | 전환/목표 근처 은행, 기존/`no_slow`, 실제 체크포인트 식별자. 모르면 빈값으로 둠 |
| `perturbation_condition`, `perturbation_frame`, `direction`, `magnitude` | 교란 없음·중간·강한·미사용 교란의 정의. 요청값과 실제 충격값을 구분 |
| `switch_rule`, `handoff_step`, `did_handoff` | Fix6 유지, Sham, 안정 후 B, 즉시 B(D0), 대기 등 |
| `evaluation_protocol`, `success_definition`, `denominator_type` | 초기 경로 추적 성공·논문식 지표·후반 최종 배치 성공을 구분; 전체 시작/신호/인계/위치 도달 분모 기록 |
| `terminal_success`, `position_reached`, `orientation_reached`, `hold_10`, `floor_contact`, `fall` | 값이 회차별로 존재할 때만 채움. 보고서 집계에서 회차 값을 만들어내지 않음 |

**회차 단위 기본 키 후보:** `(experiment_id, run_id, policy_id, train_seed, eval_seed, start_slot, perturbation_condition)`. 원본에 같은 키의 여러 행동 반복이 있으면 `action_seed` 또는 `replicate_id`를 추가한다. 병렬 환경 번호가 실행마다 바뀌거나 같은 seed의 폐루프가 비트 단위로 재현되지 않을 수 있으므로, **키가 같다는 이유만으로 서로 다른 실행의 궤적을 동일 상태의 짝으로 보지 않는다.** 짝 비교는 해당 실험 README의 상태 일치·재생 검증을 통과한 집단에서만 수행한다. [단계·분모 정의](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/repos/skillmimic-v2/experiments/terminal_diagnosis/README.md)

### 4. 지표 정의와 분모를 고정

| 지표 | 분자 | 분모 | 보고서에서의 사용 |
| --- | --- | --- | --- |
| 초기 `task_success` | 시연 구간 내내 책 위치 오차 ≤ 10cm이고 낙상 없음 | 해당 초기 재현 평가 전체 | **초기 재현에만** 사용; 후반 최종 배치 성공과 같은 축에 표시하지 않음 |
| 후반 `terminal_success` | 책 보유 + 목표 위치 10cm + 방향 30°를 10스텝 연속 충족 | 명시한 평가 cohort의 전체 시작 | 2×2 표의 주 지표 |
| `direction_given_position` | 위치 진입 후 위치·방향 동시 충족 | 위치에 진입한 회차 | H1 병목 그림 |
| `hold_given_pose` | 위치·방향 동시 충족 뒤 10스텝 연속 유지 | 위치·방향 동시 충족 회차 | H1 병목 그림 |
| `success_given_position` | 최종 성공 | 위치에 진입한 회차 | 보상 수정의 기전 보조 지표 |
| `slow_step_fraction` | 목표 위치·방향·보유 스텝 가운데 속도 조건도 충족한 스텝 | 목표 위치·방향·보유 스텝 | PR #3 참고 지표; 위치 차분과 시뮬레이터 속도 혼합 금지 |

최종 성공은 **인계가 일어난 회차만의 성공률**과 **전체 시작의 성공률**을 별도 열로 둔다. 인계하지 않고 Fix6가 성공한 회차는 전체 시작 결과에는 포함되지만 인계 후 단계별 분모에는 넣지 않는다. `방향 | 위치`와 `유지 | 위치·방향`을 전체 시작 분모의 비율처럼 읽지 않게 표 머리글에 분모를 적는다. [평가 기준](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/PLAN.md) · [단계별 정의](https://github.com/chaseungjoon/3dv-project/blob/82cccafafa15b23daafc040c27ad26685131d205/repos/skillmimic-v2/experiments/terminal_diagnosis/README.md)

### 5. 정제 규칙: 누락·중복·재실행

- **원본 보존:** 받은 CSV·JSON·NPZ·영상은 읽기 전용으로 두고, 변환본을 새 디렉터리에 만든다. 파일 SHA-256과 원본 경로를 원장에 적는다.
- **중복:** `run_id + 파일 checksum`이 동일하면 같은 산출물의 복사본으로 처리한다. 같은 시드지만 checksum이 다르면 독립 재실행일 수 있으므로 덮어쓰지 않는다.
- **미완료·스모크:** `smoke`, 중단 job, 일부 seed만 완료된 `report-only` 결과를 본 실행과 합치지 않는다. 완료된 정책·평가 시드 목록을 manifest와 대조한다.
- **누락:** 정책별 회차 수가 기대치와 다르면 임의로 0 또는 실패로 채우지 않는다. 누락 이유와 해당 비교의 사용 가능 여부를 기록한다.
- **실험 전 판정 변경:** B 재학습에서 주 지표가 위치 도달로 변경된 시점, PR #3에서 느린 성공 기준이 main 실행 전에 스텝 비율로 변경된 이유를 메타데이터에 적는다. 현재 결론을 유리하게 보이도록 사후에 기준을 바꾸지 않는다.
- **단위:** 거리 m/cm, 각도 rad/deg, 속도 m/s, 시간 step/s를 데이터 사전에 명시하고 변환한다. 책의 회전 대칭을 반영한 방향 오차 정의를 유지한다.
- **속도 측정:** 직접 기록된 시뮬레이터 속도와 위치 차분 속도는 다른 변수명으로 둔다. PR #3의 느림 판정 일치율이 62%였으므로 두 측정값을 혼합해 하나의 비율을 만들지 않는다.

### 6. 반드시 통과할 대조 검사

| 검사 | 기대값 또는 처리 |
| --- | --- |
| Fix6 초기 기준 | 정상 96회 중 엄격한 경로 성공 **1회**, 논문식 성공 **93.8%**. 두 지표가 별도 열인지 확인 |
| H1 단계 원장 | 원본 문서의 인계 **20,511회**와 위치 전 실패·방향 실패·유지 실패·성공 집계의 분모·정의를 확인. 원자료가 없으면 문서값으로 표시 |
| H2·H3 표 | 같은 평가에서 A **5.0%**, B **14.0%**, C **36.9%**가 재현되는지 확인 |
| PR #4 실험 0 | A′ **29.5%**, A′−A **+24.6%p**, C−A′ **+7.4%p**가 보고서와 일치하는지 확인 |
| PR #4 실험 1 | 분기 선택 **36.1%**, 단계별 실패율 **35.4%**, **짝 비교 +0.7%p**. 단순 평균 차이와 bootstrap CI를 혼동하지 않음 |
| PR #4 미사용 교란 | 분기−단계별 **+0.0%p [−2.4, +2.1]** 확인 |
| PR #3 별도 표 | D **24.6%**, C **36.9%**, 교란 없음 C **56.7%**. A′와 D를 하나로 합치지 않음 |
| 링크·출처 | 표의 각 숫자에 `source_ref`, 문서 절 또는 파일 경로, cohort, 분모를 기록 |

신뢰구간은 보고서의 원래 방법을 따른다. H1의 분산 기여는 정책별 log 성공을 분해한 값이며 **−2% 위치 항을 음의 성공률로 해석하지 않는다.** H2·H3와 PR #4 비교는 학습 계보와 평가 seed의 복원 추출 방법을 해당 README에 맞춘다. 단순 binomial 구간으로 바꿔 쓰지 않는다.

### 7. 데이터 담당자가 납품할 파일

| 파일 | 최소 내용 |
| --- | --- |
| `source_inventory.csv` | 실험별 source/ref/path/status/checksum, 원본 접근 가능 여부, 담당자 메모 |
| `experiment_ledger.csv` | 정책·은행·보상·시드·평가 조건·성공 정의·PR 상태·분모·완료 여부 |
| `episode_metrics.parquet` 또는 `.csv` | 원본 회차가 있을 때만 표준화된 회차별 지표와 고유 키 |
| `figure_stage_funnel.csv` | H1 그림에 필요한 정책별 단계별 분자·분모·조건부 비율 |
| `table_reward_2x2.csv` | 병합 PR #4의 A·A′·B·C, 학습 시드별 성공·평균·CI·출처 |
| `table_branch_comparison.csv` | 균등/실패 균등/단계별/분기/비용 맞춤, 새 교란, 총 예산 |
| `pr3_pr4_discrepancy.md` | D와 A′의 manifest·코드·체크포인트·평가 차이 확인 결과 또는 미해결 항목 |
| `data_dictionary.md` | 열 정의, 단위, 각 성공 판정, 분모, 결측 처리, 실행별 이름 매핑 |
| `qa_report.md` | 위 대조 검사 통과·불일치·원자료 부재 목록. 불일치를 조용히 수정하지 않음 |

**P0 완료 기준:** 원장과 2×2 표가 만들어지고 모든 주요 수치가 출처·분모와 연결된다. **P1 완료 기준:** H1 단계 그림과 분기 비교표를 원자료에서 재생성하거나, 불가능한 부분을 `reported_only`로 표시한다. **P2 완료 기준:** PR #3의 영상·속도·30° 경계 분석을 원자료와 대조하고 D/A′ 차이를 설명하거나 미해결로 남긴다.

## 별도 자료 PR #3은 이렇게 사용한다

당시 미병합인 [PR #3](https://github.com/chaseungjoon/3dv-project/pull/3)은 **후속 확인 자료**로만 표시한다. 그 브랜치에서 C는 중간 세기 교란 **36.9%**와 교란 없음 **56.7%**로 기존 B의 **21.0%·40.4%**보다 높았다. 책의 첫 성공 구간 속도 중앙값 **0.17m/s**와 제한된 영상 점검에서는 ‘속도 조건 삭제 때문에 마구 흔들어 통과했다’는 현상이 보이지 않았다. 다만 성공 방향 오차가 **26.5~28.0°**로 30° 경계에 가까워 엄격한 자세 기준의 검증이 남았다. [PR #3 PROGRESS 18절](https://github.com/chaseungjoon/3dv-project/blob/d0f3a5c3897c1315127f67472a516d5df25e2709/PROGRESS.md)

PR #3의 전환 은행 + 새 보상 군 **D 24.6%**와 병합 PR #4의 명목상 같은 군 **A′ 29.5%**는 **합치지 않는다.** 문서만으로 수치 차이의 원인을 확인하지 못했다. 각 PR의 내부 비교만 별도로 제시하고, 논문용 통합 표를 만들기 전에 manifest·코드 checksum·체크포인트·평가 궤적을 대조한다.

## 보고서의 마지막 문단은 이렇게 끝낸다

> 이 연구는 SkillMimic V2 재현 실패에서 출발해, 교란 후 정책 전환과 복구 시점을 시험했다. 그 접근의 한계를 확인한 뒤 최종 배치를 단계별로 분석했고, 정책 간 성공 차이가 목표 위치 이후의 방향·유지에 집중됨을 보였다. 성공 판정에 없는 속도 조건이 유지 보상을 차단한다는 진단을 바탕으로 한 항만 수정하자, 책 놓기 시연 하나에서 최종 성공과 학습 시드 간 안정성이 개선됐다. 동일 상태 분기 기반 선택은 측정 가능했지만 강한 기준선 대비 추가 이득을 보이지 않았다. 후속 연구는 다른 시연·체크포인트에서의 재현과 더 엄격한 목표 자세 평가에 집중한다.

## 쓰면서 지킬 세 가지 경계

- 초기 재현의 **엄격한 시연 경로 성공**과 후반의 **최종 배치 10스텝 성공**은 다른 지표다. `0% → 36.9%`를 하나의 성공률 개선으로 쓰지 않는다.
- H1은 **이 과제·정책 집합에서 지지**됐다고 쓰고, 모든 조작 과제에 일반화하지 않는다. 신뢰구간이 0을 포함하는 비교는 ‘효과가 없다’가 아니라 **효과를 확인하지 못했다**고 쓴다.
- 현재 결과를 새 범용 복구 알고리즘의 입증으로 포장하지 않는다. 다른 시연·목표 자세와 독립 Fix6 체크포인트의 재현이 남아 있다.
