# 책 운반 복구 연구 인수인계

## 지금 이어갈 작업

**전환 절차 점검과 `T_loss` 조기 전환 파일럿을 마쳤다. 다음 작업은 결과에 따른 후속 실험 선택이다(시작 전 검토 승인 필요).** 원본 Fix6 실패 상태 79개를 기록 입력으로 재생하고 `T_loss − 2·5·10·15`스텝 또는 기존 신호 시점에 B로 바꿨다. 상태 평균 최종 성공은 모든 조건에서 0~1.3%였고 Fix6 유지·기존 신호 즉시 B와 차이가 없었다. 일찍 바꾸면 보유 유지가 조금 늘었지만(L15 12.7%) 책 바닥 접촉이 90% 안팎으로 남았다. 연구 방향 12절의 ‘같은 B의 시간 조정을 멈출 조건’에 해당하므로, 즉시 전환을 고정하고 B의 학습 시작 상태를 바꾸는 재학습 비교가 다음 후보다. 주의: 72슬롯 job 안에서 다른 슬롯이 먼저 정책을 바꾸면 아직 바뀌지 않은 슬롯의 GPU 물리도 갈라진다(7.0%). 고정 입력 재생으로 분기 상태를 만들 때는 이 점검을 함께 둔다. [파일럿 보고서](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage4_loss_lead_v1/main/REPORT.md) · [점검 보고서](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage4_interface_v1/main/REPORT.md) · [다음 작업 체크리스트](TODO.md) · [실험 설계 원문](research_direction.md)

## 연구 질문과 기준

Isaac Gym의 ParaHome `place_book` 시뮬레이션에서 책을 드는 휴머노이드를 다룬다. **Fix6는 SkillMimic-V2 기반으로 과제 전체를 수행하는 단일 정책 기준**이다. **B는 Fix6에서 이어서 학습한 집기 이후 마무리 정책**이다. 기존 B의 성공률은 집기 후 평가에서 34.7%, 같은 상태의 Fix6는 19.3%였다. 정상 회차를 처음부터 B로 실행하면 0/96회 성공했다. 최종 성공은 **책을 든 채 목표 위치 10 cm·방향 30° 이내를 10스텝 연속 유지**하는 것이다. [연구 질문과 B 보상](PROPOSAL.md) · [기준 실험](BASELINE.md)

지금 질문은 **교란을 받은 뒤 어떤 몸·책 상태와 관측 이력에서 B가 과제를 끝낼 수 있는가**다. 조기 전환은 그 범위를 확인하는 진단이다. 개선이 나타나면 실제 관측만으로 그 시점을 알아낼 수 있는지 확인한다. B가 맡기 어려운 상태가 병목이라면 B의 학습 시작 상태를 바꾸는 실험으로 이어간다. [새 연구 방향](research_direction.md)

## 이어받을 결과

| 이전 비교 | 다음 작업에 필요한 결과 |
| --- | --- |
| 중간 세기 교란 | 일치 신호 137회에서 Fix6 0회, 안정 후 B 8회, 즉시 B 17회 성공. 즉시 B만 성공한 9회 중 8회는 안정 후 B로 인계되지 않았다. 새 대각선 조건에서는 87프레임 요청 3/40회, 97프레임 요청 0/62회가 즉시 B에서 성공했다. |
| Fix6에서 잠깐 기다린 뒤 B | 새 시드의 일치 표본 416회에서 즉시 B만 성공 13회, 5스텝 대기만 성공 8회. 즉시 B만 성공한 13회도 대기군에서 B까지 전환했고, 그중 10회는 목표 위치나 자세 유지 조건에서 실패했다. |
| 손목·책 거리 경보 | 경보가 전환을 바꾼 199회 중 168회는 상실 0~1스텝 전, 31회는 2~4스텝 전이었다. 이 199회에서는 경보를 추가해도 기존 신호만 써도 최종 성공이 0회였다. |
| 대기만 성공했던 8개 상태를 다시 평가 | 행동 난수를 바꾼 24쌍에서 즉시 B 13회, 대기 후 B 12회 성공. 세 반복에서 모두 대기만 성공한 상태는 없었다. |

최근 비교는 저장된 회차와 궤적을 다시 분석한 결과다. 교란 시점과 방향의 효과, 현재 B의 한계를 따로 확정하려면 새 비교가 필요하다. [네 가지 비교의 원문과 재생성 명령](REPORT.md) · [전체 실험 기록](PROGRESS.md)

## 첫 점검 이후의 실험

1. **비교 계획을 고정한다.** B의 결과를 보기 전에 원본 Fix6 실패 회차를 고른다. 기존 경보 분석에서 쓴 보유 상실 구간의 시작을 `T_loss` 후보로 삼고, 관측 스텝과 행동 스텝이 어떻게 대응하는지 확인한다. 기존 B로 `T_loss`보다 2·5·10·15스텝 앞을 시험한다. 개발 파일럿의 제안 예산은 원본 실패 상태 60~100개, 전환 조건 약 5개, 원본 하나당 후속 행동 난수 3개다. 정상 대조군과 Sham은 별도다. 지금까지 분석한 시드는 개발에 쓴다.
2. **같은 회차를 재생한다.** 원본 행동과 힘을 같은 슬롯에서 재생해 전환 직전까지 상태와 관측 이력이 일치하는지 확인한다. 원본 힘의 시점·지속시간·좌표계·적용 대상과 기존 전체 시간 예산을 유지한다. Fix6 유지와 기존 신호 즉시 B를 기준으로 둔다. 교란 전·중·후 전환을 나눠 기록하고, 비교 시점이 모두 유효한 공통 표본과 제외 사례를 보고한다.
3. **끝까지 성공했는지와 중간에 어디까지 갔는지 본다.** 책 보유, 바닥 접촉, 낙상, 운반·목표 접근, 목표 자세 유지, 최종 성공을 함께 기록한다. 종료·리셋 이전으로 지표 계산을 제한한다. 기존 바닥 접촉 판정은 책 높이에 기반하므로 필요하면 영상과 대조한다. 결과를 보고할 때 원본 회차 수와 행동 반복 수를 구분한다.
4. **결과에 맞춰 다음 질문을 고른다.** 교란 후 개선이 반복되면 관측에서 알아낼 방법을 연구한다. 교란 전 개선은 예방 효과로 해석한다. 보유·운반만 좋아진다면 배치와 시간 예산을 살핀다. 전환 절차를 검증한 뒤에도 개선이 반복되지 않으면 B의 시작 상태를 바꾸는 학습 파일럿을 검토한다. 이때 보상·정책 구조·학습량을 같게 두고 기존 상태, 무작위 교란을 추가한 상태, 실제 실패 전·전환 상태를 추가한 경우를 비교한다.

`T_loss`는 원본 Fix6를 다 실행한 뒤 알 수 있는 시점이다. 실제 감지 성능과 방법 전체의 이득은 별도 평가에서 확인한다. 전체 평가에서는 개발에 쓰지 않은 시드의 정상·초기 실패·신호 미발생까지 포함해 Fix6 단일 정책과 비교한다. [표본과 확인 평가](research_direction.md#8-표본과-실험-예산) · [진행·중단 기준](research_direction.md#12-진행중단-기준)

## 재사용할 코드와 기록

| 항목 | 위치와 용도 |
| --- | --- |
| 고정 입력 재생 | [`run_recovery_fixed_input_replay.sh`](scripts/run_recovery_fixed_input_replay.sh). 원본 Fix6 행동과 힘을 재생하는 기존 실행 경로 |
| 전환 평가 | [`run_recovery_switching_delay.sh`](scripts/run_recovery_switching_delay.sh). 기존 `--confirm`, `--grip-warning-replay`, `--timing-diagnosis`가 연결된 진입점. 실행 옵션과 재개 방법은 [전환 실험 README](repos/skillmimic-v2/experiments/recovery_switching/README.md)에 있다. |
| 원본 회차와 입력 | [기존 확증 평가 폴더](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage2_confirm_v1/main/)의 `manifest.json`, `seed_*_F.json`, `seed_*_F.npz`. manifest의 `checkpoints`에서 `fix6`는 Fix6, `terminal`은 B다. 각 파일의 해시도 여기에 있다. |
| 보유 상실 시점과 분기 구현 | [`grip_warning_analysis.py`](repos/skillmimic-v2/experiments/recovery_switching/grip_warning_analysis.py)의 `warning_rows`와 [기존 경보 회차 표](repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage3_grip_warning_v1/episodes.csv)의 `loss` 열. 원본 재생·전환 구현은 [`warning_replay_sim.py`](repos/skillmimic-v2/experiments/recovery_switching/warning_replay_sim.py)와 [`delay_sim.py`](repos/skillmimic-v2/experiments/recovery_switching/delay_sim.py)에서 확인한다. |

기존 네 가지 진단은 입력 기록이 있는 환경에서 저장소 루트의 `./scripts/run_recovery_switching_delay.sh --timing-diagnosis`로 다시 집계할 수 있다. 새 GPU 실행에는 Isaac Gym Preview 4, CUDA 지원 GPU, ParaHome 데이터, Fix6·B 체크포인트와 원본 궤적이 필요하다. 체크포인트와 궤적은 Git에서 제외되는 로컬 파일이다. 다른 머신으로 넘길 경우 위 manifest가 가리키는 체크포인트와 원본 기록이 필요하다. [환경 준비](README.md#실행-준비)

## 작업 방식

- 사용자에게는 쉬운 한국어로 설명한다. 결과는 표로 보여 주고, 왜 비교했는지와 무엇을 확인했는지 적는다.
- 짧은 실험은 스크립트 작성부터 실행·분석까지 진행하고, `TODO.md`와 `PROGRESS.md`를 갱신해 보고한다. 사용자가 `LGTM`을 주면 다음 실험으로 간다. 약 8시간 걸리는 장시간 학습은 시작 전에 사용자와 상의한다.
- 실험마다 준비·실행·평가·보고를 처리하는 셸 진입점 하나를 `scripts/`에 둔다. 구현은 해당 실험 디렉터리에 둔다. 고정 출력 경로와 재개 방법을 문서에 적고, 재실행 시 완료된 작업을 재사용한다. GPU 작업은 한 번에 하나씩 실행한다. [저장소 작업 규칙](AGENTS.md)
