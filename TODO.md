# 책 운반 복구 실험 체크리스트

**고정 B의 전환 결과 네 가지를 저장된 궤적으로 비교했다.** 대기군의 전환 전 종료와 전환 후 실패를 구분했고, 거리 경보가 전환을 바꾼 199회 중 168회는 책을 놓치기 시작하기 0~1스텝 전에 전환했다. 즉시 B를 기준으로 유지한다. 전환 시점과 현재 B의 한계를 더 구분하려면 같은 B를 더 일찍 쓰는 재생을 먼저 검토한다. [네 가지 비교 진단](REPORT.md)

## 단계 2 · 지연 실험 개발 평가

- [x] `./scripts/run_recovery_switching_delay.sh`로 소규모 검증과 개발 평가를 시작한다. 같은 명령으로 재개하면 완료 배치를 재사용한다. [실행과 재개 방법](repos/skillmimic-v2/experiments/recovery_switching/README.md#단계-2--전환-지연-개발-평가)
- [x] 기록된 Fix6의 행동과 힘을 같은 슬롯에 적용한 뒤 예정된 시점에 전환한다. Fix6 유지, Sham, 안정 후 B, 즉시 B, 3·5·10·20스텝 대기군을 구현했다. 체크포인트, 불안정 신호와 프레임 2부터 300스텝의 공통 예산을 유지했다.
- [x] 소규모 검증의 72개 슬롯에서 D0의 전환 시점과 같은 궤적에 적용한 성공 판정이 기존 코드와 모두 일치했다. 실제로 다시 실행할 때 생기는 성공 차이는 신호 미발생 회차에 있었다. 대기 중 종료와 중단 후 재개도 확인했다. [소규모 검증 보고서](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage2_delay_v2/smoke/REPORT.md)
- [x] 조건이 일치한 신호 사례에서 안정 복귀 56개와 미복귀 144개를 개발 표본으로 골랐다. 요청 87·97프레임과 새 대각선 조건을 포함했다. 조건별 우열은 탐색 결과로 다룬다. [전이 평가 원자료](repos/skillmimic-v2/experiments/runs/fix6_recovery_transfer/terminal_ab_20261130_031138_560836/v1/main/episodes.csv)
- [x] 16개 시드의 개발 평가 80개 배치를 완료했다. 전이 평가의 상태 불일치 1개를 제외한 신호 사례 280개에서 새 상태 불일치는 없었다. 선택 표본에서는 즉시 B가 15/200회, 10스텝 대기가 8/200회 성공했다. 10스텝 대기에서만 성공한 사례는 1회, 즉시 B에서만 성공한 사례는 8회였다. 대기 중 10스텝군 13회와 20스텝군 86회가 책 바닥 접촉으로 전환 전에 종료됐다. [회차별 결과](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage2_delay_v2/development/episodes.csv)

## 단계 2 · 개발 실행 이후

- [x] 확증 평가의 주 비교를 D0 대 D5로 고정했다. 개발에서 본 성공률 차이와 시드 간 변동을 사용해 새 시드 24개, 총 1,728개 시작 상태를 정했다. 두 정책을 학습한 기존 책 놓기 시연에서 새 Fix6 원본을 기록한다. [실행과 재개 방법](repos/skillmimic-v2/experiments/recovery_switching/README.md#단계-2--새-시드-확증-평가)
- [x] 새 시드 24개로 시작 상태 1,728개를 평가했다. 신호 417회 중 1회는 재실행 뒤에도 책의 회전 속도가 허용 범위를 벗어나 확증 판정을 보류했다. 즉시 B만 성공한 경우는 13회, 5스텝 대기만 성공한 경우는 8회였다. 모든 결과를 미리 알고 시점을 고를 때의 관측 이득은 최대 1.9%p였다. 대표 영상 네 개의 전환과 주요 사건 시점이 수치 평가와 일치했다. [결과, 그림과 영상](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage2_confirm_v1/main/REPORT.md)

## 완료 · 단계 0 재생 검증과 단계 1 전이 평가

- [x] 단계 0에서 같은 48개 시작 상태를 다섯 방식으로 평가했다. 240개 결과에 누락과 중복이 없었다. 기록된 행동과 힘을 재생한 비교군은 상태 검사 297건을 모두 통과했다. 같은 시드로 Fix6를 처음부터 다시 실행했을 때는 상태 검사 40건이 불일치했다. [단계 0 보고서](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage0_v1/smoke_report.md)
- [x] `./scripts/run_recovery_fixed_input_replay.sh`로 원본 Fix6의 행동과 힘을 300스텝 끝까지 재생했다. 48개 모두 기록된 궤적이 같았고, 성공·책 바닥 접촉·낙상의 발생 여부와 시점도 일치했다. 후속 비교에는 같은 시드의 원본 행동과 힘을 재사용한다. [고정 입력 재생 보고서](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage0_v1_fixed_input_v1/REPORT.md)
- [x] `./scripts/run_recovery_transfer.sh`로 단계 1의 64개 배치를 완료했다. 전체 1,152개 시작 상태를 평가했고, 새 시점·새 방향에서 불안정 신호가 발생한 103회 중 102회가 일치했다. Sham 성공률 차이도 허용 범위 안이었다. [전이 평가 보고서](repos/skillmimic-v2/experiments/runs/fix6_recovery_transfer/terminal_ab_20261130_031138_560836/v1/main/REPORT.md)
- [x] 단계 1의 효과를 판정했다. 주 비교에서 즉시 B 3회, 안정 후 B 0회 성공으로 **+2.9%p**였다. 95% 신뢰구간은 **0.0~+6.2%p**로, 계획의 +5%p 개선 및 신뢰구간 기준을 충족하지 못했다. 전체 성공은 즉시 B 221/1,152회, 안정 후 B 209/1,152회였다. 조건별 차이는 단계 2 개발용 탐색에 사용한다.

## 이전에 완료한 실험

- [x] Fix6 기준 설정과 최종 배치 판정을 기록했다. 성공 기준은 책을 든 채 목표 위치 10 cm, 방향 30° 이내를 10스텝 유지하는 것이다. [기준 실험](BASELINE.md)
- [x] 복구 MVP에서 그대로 이어 가기와 다른 자세를 고르는 방법을 비교했다. 실패 상태 153개에서 Fix6의 운반 재개율은 96.4%였다. 정상 집기 후 최종 성공률은 17.5%로 마지막 구간을 먼저 개선하기로 했다.
- [x] 실제로 책을 든 상태에서 A/B 보상을 비교했다. 마지막 구간 정책 B의 성공률은 34.7%, Fix6는 19.3%였다. B로 처음부터 시작한 정상 조건은 0/96회 성공했다.
- [x] 병렬 슬롯에서 안정 후 B 인계를 처음 비교했다. 정상 시작에서 같은 Fix6로 다시 넘겨도 +7.3%p 차이가 나서 재생 방법부터 점검했다.
- [x] 동일 슬롯 재생으로 다시 검증했다. 집은 뒤 가벼운 충격 조건에서 안정 후 B가 같은 Fix6 인계보다 +15.1%p 높았다. 정상 시작 효과는 불확실했다.
- [x] 강한 교란에서 즉시 B를 처음 비교했다. 안정화가 늦은 35회 중 즉시 B가 2회, 안정 후 B가 0회 성공했다.
- [x] 같은 강한 교란을 새 시드 24개로 반복했다. 늦은 141회에서 즉시 B 6회, 안정 후 B 2회 성공이었다. 낙상은 줄었고, 성공률 차이는 목표였던 +10%p에 못 미쳤다.
- [x] 복구 PPO를 짧게 학습해 같은 예산의 대조군과 비교했다. 즉시 B와 복구 PPO의 전체 성공은 각각 116/768회로 같았으며, 복구 PPO에서 전체 낙상이 더 많았다.
- [x] 같은 복구 정책을 5스텝 또는 10스텝만 사용하고 B로 넘겨 봤다. 늦은 사례 141회에서 즉시 B 8회, 5스텝 4회, 10스텝 5회 성공했다.
- [x] 손목과 책이 더 멀어지는 신호를 추가했다. 새 신호가 전환을 바꾼 163회에서는 어느 방식도 최종 성공하지 못했다. 새 신호는 낙상을 줄였고, 최종 성공은 기존 신호가 더 높았다.
- [x] 중간 세기 교란에서 기존 신호를 검증했다. 새 시드의 불안정 사례 137회에서 Fix6 유지 0회, 안정 후 B 8회, 즉시 B 17회가 성공했다.
- [x] 교란 시점·방향을 바꿔 검증하는 일체형 스크립트를 만들고 CPU에서 조건 배정, 배치 재개, 보고서 생성을 확인했다. [사용법](repos/skillmimic-v2/experiments/recovery_transfer/README.md)
- [x] 이번 문서 갱신에서 기본 Fix6·B 체크포인트와 해시를 읽을 수 있는지 확인했다. CPU에서 본 평가 64개 배치와 `--smoke`의 네 배치가 구성됐다.

## 단계 3~5 · 상태에 따라 고를 이득이 있을 때 진행

- [x] 두 방식이 모두 실패한 372회의 궤적을 분석하고, 기존 평가에서 5스텝 대기만 성공했던 8개 상태를 새 행동 난수로 세 번씩 재검사했다. 24쌍 모두 신호 전 궤적이 원본과 일치했다. 즉시 B만 3회, 대기만 2회, 둘 다 성공 10회, 둘 다 실패 9회였다. 세 반복에서 모두 대기만 성공한 상태는 없었다. [실행과 재개 방법](repos/skillmimic-v2/experiments/recovery_switching/README.md#단계-3--실패-분석과-선택-사례-재검사)
- [ ] 상태에 따라 유리한 시점이 달라지면, 신호 시점에 한 번 결정하는 거리·속도 규칙부터 비교한다. 필요하면 로지스틱 회귀와 작은 신경망을 검증한다.
- [ ] 모델·비교군·표본 수·판정 기준을 고정한다. 미사용 시드의 정상 및 교란 조건에서 학습형 선택기와 즉시 B의 **전체 과제 성공률**을 비교하고, 낙상·책 바닥 접촉·추론 시간도 보고한다.
- [ ] 별도 시연과 독립 학습 정책에서 반복해 적용 범위를 확인한다. 모든 전환 후보가 자주 실패한다면 B의 한계와 별도 복구 동작을 후속 과제로 검토한다.

## 후속 · 중간 세기 교란에서 5스텝 복구

- [x] `./scripts/run_recovery_switching_delay.sh --recovery-pilot`로 즉시 B, Fix6로 5스텝 대기 후 B, 기존 복구 정책으로 5스텝 진행 후 B를 비교했다. 이전 평가의 24개 시드와 즉시 B·대기 결과를 재사용했다. 신호가 일치한 416회에서 복구 정책이 정확히 5스텝 적용됐고 추가 상태 불일치는 없었다. [실행 조건과 결과](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_recovery_pilot_v1/main/REPORT.md)
- [x] 복구 후 B와 즉시 B를 비교했을 때 신호 후 30스텝 내 바닥 접촉 차이는 +1.0%p(95% 신뢰구간 −0.7~+2.6%p), 최종 성공 차이는 +1.7%p(−0.2~+3.7%p)였다. 즉시 B를 다음 비교 기준으로 유지한다.
- [x] `./scripts/run_recovery_switching_delay.sh --recovery-analysis`로 복구 후 B만 성공한 12회와 즉시 B만 성공한 5회의 궤적을 공통 신호에 맞춰 비교했다. 5스텝 시점에 두 집단 모두 손목·책 거리 차이의 중앙값은 소수점 한 자리에서 0.0 cm였다. 실패한 방식의 종료 유형은 목표 자세 유지 실패 9회, 바닥 접촉 5회, 기타 3회였다. [회차별 사건과 궤적 그림](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_recovery_pilot_v1/main/trace_analysis/REPORT.md)
- [x] `./scripts/run_recovery_switching_delay.sh --goal-hold-analysis`로 가장 긴 유지 직후 깨진 조건을 확인했다. 먼저 살핀 9회는 위치 6회, 방향 2회, 둘 다 1회였다. 기존 17회 밖에서는 방향 12회, 위치 10회, 둘 다 1회, 시간 한도 1회였다. [실행별 수치와 집계](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_recovery_pilot_v1/main/goal_hold_analysis/REPORT.md)
- [x] `./scripts/run_recovery_switching_delay.sh --carry-failure-analysis`로 목표 자세에 도달하지 못한 718개 실패 실행을 분석했다. 책 보유 기준을 신호 이후 다시 충족하지 못한 실행 205회, 책을 든 상태에서 운반 기준에 못 미친 실행 278회였다. 바닥 접촉 590회 중 465회는 운반 기준에 닿기 전에 발생했다. [실행별 이동 거리와 사건 위치](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_recovery_pilot_v1/main/carry_failure_analysis/REPORT.md)
- [x] `./scripts/run_recovery_switching_delay.sh --grip-warning-analysis`로 Fix6의 저장 궤적을 분석했다. 개발 시드 16개에서 손목·책 거리 20 cm 이상에서 직전 2스텝 동안 1.5 cm 이상 벌어지는 후보를 골랐다. 시험한 하강 속도 후보는 개발 오경보율 10% 기준을 통과하지 못했다. 별도 24개 시드에서 기존 신호 417회 중 50회는 신호 직전 이미 보유 기준을 벗어났다. [경보별 감지 시간과 오경보](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_grip_warning_v1/REPORT.md)
- [x] `./scripts/run_recovery_switching_delay.sh --grip-warning-replay`로 24개 시드의 1,728개 시작 상태를 다시 평가했다. 경보가 적용된 199회 모두 전환 전 상태가 일치했다. 90회는 중앙값 1스텝 일찍 전환했고, 109회는 기존에 없던 전환을 추가했다. 두 집단 모두 두 방식의 최종 성공이 0회였고 바닥 접촉은 각각 1회씩 늘었다. [회차별 결과와 재생 검사](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_grip_warning_replay_v1/main/REPORT.md)

## 후속 · 고정 B의 전환 결과 비교

- [x] `./scripts/run_recovery_switching_delay.sh --timing-diagnosis`로 교란에 따른 효과 차이, 대기 중과 전환 후의 실패, 경보 전환까지의 여유, 행동 난수를 바꾼 반복 결과를 함께 확인했다. [비교 보고서](REPORT.md)
- [ ] 전환 시점의 영향을 더 확인할 경우, 같은 B와 같은 시작 상태에서 거리 경보보다 더 이른 전환을 재생한다. 원본 Fix6 기록의 보유 상실 시점을 기준으로 전환 시점을 지정하고, 바닥 접촉과 최종 성공을 비교한다. 실제로 쓸 경보 규칙을 고르는 평가는 별도다.
- [ ] 이후 현재 B와 비교할 새 B의 학습 상태와 보상 후보를 정한다. 책을 든 채 흔들리는 집기 후 상태를 포함하고, 즉시 전환을 고정한 평가에서 바닥 접촉·낙상·최종 성공을 함께 본다.
