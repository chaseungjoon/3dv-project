# 책 운반 정책 전환 실험

## 단계 0 · 재생과 기록 검증

저장소 루트에서 아래 명령을 실행한다. Isaac Gym을 실행할 수 있는 GPU 환경과 완료된 중간 교란 실험, 해당 실험의 Fix6와 B 체크포인트가 필요하다. [환경 준비](../../../../README.md#실행-준비) · [중간 교란 실험](../recovery_moderate/README.md)

```bash
./scripts/run_recovery_switching_smoke.sh
```

기존 중간 교란의 요청 프레임과 세기, 네 방향을 사용해 **48개 시작 상태**를 평가한다. 각 상태에서 Fix6 원본, 같은 시드로 다시 시작한 Fix6, Fix6로 다시 넘기는 Sham, 안정 후 B, 즉시 B를 실행한다. 전체 회차는 프레임 2에서 시작하며 최대 300스텝이다. 이 작은 실행은 재생·기록 검증에 사용한다.

기본 결과 위치는 저장소 루트 기준 `repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage0_v1/`이다. Ctrl+C로 중단한 뒤 같은 명령을 다시 실행하면 검증된 완료 배치를 재사용한다. 입력이나 설정을 바꾼 경우 새 `--out`을 지정한다. GPU 작업은 한 번에 하나씩 실행한다.

| 파일 | 내용 |
| --- | --- |
| `smoke_report.md`, `summary.json` | 회차 수, 상태 일치, Fix6 반복·Sham 비교와 확인할 항목 |
| `manifest.json`, `protocol.yaml` | 커밋, 정책 파일·해시, 난수, 교란 조건과 판정 기준 |
| `episodes.csv` | 시작 상태 ID와 비교군별 결과. 집기 실패와 신호 미발생도 포함 |
| `state_match.csv` | 시작 및 인계 전 상태 차이와 불일치 사유 |
| `videos/`, `video_receipt.json` | 즉시 B의 카메라 재생과 헤드리스·카메라 실행의 사건 시점 |
| 배치별 `.log`와 `.npz` | 실행 로그와 원본 궤적 |

`--dry-run`은 CPU에서 입력과 배치 계획을 확인하고, `--report-only`는 저장된 결과를 다시 집계한다. 카메라 구동에 문제가 있을 경우 `--no-video`로 수치 결과를 먼저 정리할 수 있다. 옵션 없이 재실행하면 완료 배치를 재사용하고 카메라 재생을 다시 시도한다.

기존 일치 기준에 몸 속도·회전, 책 각속도, 관절 속도와 진행 카운터를 추가했다. 추가 허용 오차는 `protocol.yaml`에 고정한다. Fix6 반복과 Sham의 성공·낙상·바닥 접촉 차이는 각각 전체와 신호 집단에서 확인한다. 집계의 바닥 접촉은 기존의 책 높이 판정이다. 영상은 카메라를 켠 별도 실행에서 만들고, 프레임에 표시한 제어 스텝을 그 실행에서 기록한 사건 시점과 대조한다. 수치 검증과 영상 확인 결과를 검토한 뒤 본 평가를 시작한다. [단계 0 판정 절차](https://github.com/chaseungjoon/3dv-project/blob/e499fd08efe0b39d7b93ea914069ccce32fd9662/PLAN.md#단계-0-소규모-실행으로-평가-절차-검증)

## Fix6 고정 입력 재생

단계 0의 원본 Fix6 기록에서 같은 48개 슬롯을 시작한다. 이미 저장된 행동과 힘을 같은 순서로 300스텝 동안 적용한다. 저장한 입력이 실제로 전달됐는지 검사하고, 책의 위치가 처음 달라진 시점과 성공·바닥 접촉·낙상 시점을 원본과 비교한다.

```bash
./scripts/run_recovery_fixed_input_replay.sh
```

기본 입력은 `stage0_v1/`의 원본 Fix6 기록이다. 다른 단계 0 결과는 `--source-run`으로 지정한다. 기본 결과는 `repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage0_v1_fixed_input_v1/`에 저장한다.

- `REPORT.md`, `summary.json`, `episodes.csv`에서 궤적 차이와 사건 시점을 확인한다. 책 위치 차이는 수치 확인용 0.00001 m와 기존 위치 허용 오차 0.025 m를 함께 표시한다.
- 중단되면 같은 명령으로 재시도한다. 재생은 한 배치이므로 중단된 실행은 처음부터 다시 시작하고, 완료 기록이 있으면 재사용한다. 실행 로그는 `playback.log`에 남는다.
- `--dry-run`은 CPU에서 원본 파일과 재생 설정을 검증한다. `--report-only`는 저장된 결과로 보고서를 다시 만든다. `--out`으로 출력 경로를 지정할 수 있다.

## 단계 2 · 전환 지연 개발 평가

저장소 루트에서 실행한다. Isaac Gym GPU 환경, 완료된 단계 1 전이 평가와 당시 사용한 Fix6 및 B 체크포인트가 필요하다.

```bash
./scripts/run_recovery_switching_delay.sh
```

먼저 원본과 같은 72개 슬롯에서 여덟 비교군과 기존 즉시 B 코드를 실행한다. Fix6 고정 입력 재생의 궤적, 즉시 B의 전환 시점, 같은 궤적에 적용한 두 성공 판정을 검사한다. 이어서 16개 원본 시드의 같은 슬롯에서 즉시 B와 네 지연군을 다시 실행한다. Fix6, Sham과 안정 후 B에는 기존 궤적을 사용한다. 보고서에는 기존 즉시 B와 이번 즉시 B의 결과 차이도 남긴다. RTX 5070에서는 약 30분이 예상된다.

지연군 D3·D5·D10·D20은 공통 신호 뒤 해당 스텝 수만큼 기록된 Fix6 행동을 계속 적용하고 B로 전환한다. 기존 안정 인계가 먼저 오면 그때 전환하며, 두 전환 조건이 모두 없으면 Fix6를 유지한다. 전환 전에 바닥 접촉이나 낙상으로 회차가 끝나면 전환 전 종료로 센다. 책 놓침은 기존 손목 거리·책 높이 기준에서 3스텝 연속 벗어난 첫 시점으로 기록한다. 목표 도달 판정과 프레임 2부터의 300스텝 예산은 그대로 사용한다. 후속 행동 난수는 원본과 같고 스텝과 슬롯별로 비교군에 공통이다.

개발 표본은 상태가 일치한 신호 사례에서 Fix6의 60스텝 내 안정 복귀 여부를 기준으로 고정한다. 기존 전이 평가에서는 복귀 56개와 미복귀 144개를 골랐다. 전체 일치 사례의 결과도 함께 집계한다. 개발 표본에서 고른 지연의 효과는 별도 데이터에서 확인한다. [단계 2 설계](https://github.com/chaseungjoon/3dv-project/blob/e499fd08efe0b39d7b93ea914069ccce32fd9662/PLAN.md#단계-2-같은-상태에서-대기-시간만-바꿔-비교)

기본 출력은 `repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage2_delay_v2/` 아래 `smoke/`와 `development/`에 저장한다. `REPORT.md`에는 짝지은 성공 차이와 전환 전후 사건을, `episodes.csv`에는 요청·실제 충격 프레임, 전환 상태, 불일치 사유와 전체 회차를 기록한다. 배치별 `.npz`에는 궤적과 실제 전환 상태가 남는다.

Ctrl+C로 멈춘 뒤 같은 명령으로 재개하면 완료 배치를 재사용한다. `--smoke`는 소규모 검증만 실행한다. `--dry-run`은 CPU에서 표본과 배치 계획을 확인하고, `--report-only`는 저장된 결과를 다시 집계한다. 다른 전이 결과를 쓰려면 `--source-run`과 새 `--out`을 지정한다.

## 단계 2 · 새 시드 확증 평가

```bash
./scripts/run_recovery_switching_delay.sh --confirm
```

완료된 개발 평가와 기존 Fix6·B 체크포인트가 필요하다. 개발에서 즉시 B와 성공률이 가장 가까웠던 5스텝 대기를 주 비교로 고정했다. 개발 신호 280개의 짝지은 성공 차이와 시드 간 편차로 계산한 검정력 추정치에 따라 새 시드 24개(72301~72324)와 시작 상태 1,728개를 사용한다. 기존 책 놓기 시연에서 새 Fix6 원본과 두 전환군을 평가한다. RTX 5070에서는 영상 포함 약 30분이 예상된다.

`stage2_confirm_v1/main/`의 `protocol.yaml`에 설정과 체크포인트 해시를 실행 전에 기록한다. 신호 사례의 상태가 일치하지 않으면 같은 입력으로 해당 배치를 한 번 더 실행한다. 불일치가 남으면 가능한 차이 범위와 상태 오류를 보고하고 확증 판정은 보류한다. 최종 성공률과 차이의 95% 신뢰구간은 시드 단위로 재표집한다.

`REPORT.md`, `success_rates.png`, 회차·상태·시드별 CSV와 배치별 궤적을 생성한다. 대표 영상은 한 방식만 성공한 회차부터 시드·슬롯 번호 순으로 최대 두 쌍을 고른다. 저장한 행동과 힘으로 카메라를 켜고 재생한 뒤 평가의 전환·성공·바닥 접촉·낙상 시점과 대조한다.

Ctrl+C 후 같은 명령을 실행하면 완료 배치와 영상을 재사용한다. `--confirm`을 첫 번째 옵션으로 두고, `--dry-run`은 CPU에서 사전 계획을 표시한다. `--smoke`는 별도 시드의 작은 GPU 점검을, `--report-only`는 저장된 결과의 집계를 실행한다. 카메라 환경을 쓸 수 없을 때는 `--no-video`로 수치 결과부터 확인할 수 있다.

## 단계 3 · 실패 분석과 선택 사례 재검사

```bash
./scripts/run_recovery_switching_delay.sh --followup
```

완료된 새 시드 확증 결과가 필요하다. 상태가 일치한 신호 사례에서 즉시 B와 5스텝 대기 모두 실패한 회차는 저장된 궤적으로 분석한다. 바닥 접촉, 낙상, 마지막 책 보유 상태와 목표 위치·방향·유지 판정에 따라 방식별로 한 번씩 센다.

기존 평가에서 5스텝 대기만 성공한 시작 상태는 기록된 Fix6 행동과 충격을 같은 슬롯에서 적용한 뒤 두 방식을 각각 세 번 반복한다. 비교할 때 같은 스텝의 행동 난수를 짝짓는다. 선택한 회차 밖의 슬롯은 원래 Fix6 기록을 끝까지 재생한다. 이 반복으로 선택한 상태에서 효과가 되풀이되는지 확인한다.

기본 출력은 `stage3_followup_v1/`이며 `REPORT.md`, 실패 유형과 반복 결과 CSV, 반복 궤적을 생성한다. 같은 명령으로 재실행하면 완료 배치를 재사용한다. `--followup`을 첫 옵션으로 두고 `--failure-only`로 저장된 궤적의 실패 분석만 할 수 있다. `--dry-run`은 배치 계획을, `--report-only`는 저장된 결과를 집계한다.

## 네 가지 전환 결과 비교 진단

```bash
./scripts/run_recovery_switching_delay.sh --timing-diagnosis
```

완료된 중간 교란 원평가, 전이 평가, 지연 개발·확증 평가, 선택 사례 반복, 거리 경보 분석·재생의 회차 기록과 궤적을 읽는다. 시뮬레이터를 다시 실행하지 않고 교란별 성공과 책 상태, 대기 전후의 종료 유형, 경보로 확보한 시간별 성패, 행동 난수 반복에서 바뀐 성패를 집계한다.

기본 출력은 `stage3_timing_diagnosis_v1/`의 `REPORT.md`, `summary.json`, `manifest.json`이다. 중단 후 같은 명령으로 저장된 평가를 재사용한다. 다른 출력 위치가 필요하면 `--out`을 지정한다.

## B 교체 인터페이스 점검

```bash
./scripts/run_recovery_interface_check.sh --dry-run   # CPU: 계획과 환경 설정 hash 확인
./scripts/run_recovery_interface_check.sh --smoke     # 별도 seed 1개로 전체 경로 확인 (약 2분)
./scripts/run_recovery_interface_check.sh             # 본 실행 22개 job (약 10분)
```

두 부분으로 나뉜다. A는 B의 held-out 집기 후 bank(176개 상태 × seed 4개)를 원래 평가 경로와 전환 런타임 경로로 다시 평가한다. B는 교란 없는 정상 Fix6 운반을 closed loop로 돌리고, 6개 고정 단계(S40·70·95·115·140·165)와 B bank 규칙의 capture 시점에서 Fix6 유지(F), Fix6 사본(Sham), B로 바꾼다. 관측 이력 FIFO, 위상, 정규화기, 행동 clamp, 정책 호출 수와 적용 step 수, 교체 순간의 입력 z값과 행동 점프를 함께 기록한다.

- 같은 seed로 Fix6를 다시 돌리면 접촉력 관측이 run마다 달라 궤적이 갈라진다. 그래서 세 arm 모두 closed loop로 실행하고 주 비교는 B−Sham으로 둔다. F와의 상태 일치는 기존 matching limit으로 진단만 한다.
- 결과는 `repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage4_interface_v1/{smoke,main}/`의 `REPORT.md`, `episodes.csv`, `bank_rows.csv`, job별 `*.json`·`*.npz`·`*.log`에 저장한다.
- 중단되면 같은 명령으로 재개한다. 완료된 job은 영수증과 궤적 hash를 확인한 뒤 재사용한다. `interface_*.py`를 고치면 저장된 manifest와 달라져 실행을 거부하므로 새 `--out`을 쓴다. 저장된 결과로 보고서만 다시 만들 때는 `--report-only`를 쓴다.
- GPU 하나에서 한 번에 한 job만 실행한다. Isaac Gym 환경은 `repos/skillmimic-v2/.venv`를 쓴다.

## T_loss 조기 전환 파일럿

```bash
./scripts/run_recovery_loss_lead_pilot.sh --dry-run   # CPU: 표본 선택과 전환 시점 분포 확인
./scripts/run_recovery_loss_lead_pilot.sh --smoke     # 선택 밖 seed 1개, 상태 4개, F·D0·L2·L15 (약 2분)
./scripts/run_recovery_loss_lead_pilot.sh             # 본 실행 64개 job (약 25분)
./scripts/run_recovery_loss_lead_pilot.sh --report-only
```

확증 평가(`stage2_confirm_v1/main`)의 원본 Fix6 기록만 보고 표본을 정한다. `default_rng(72601)` 순서로 seed를 더해 원본 실패 상태가 60개 이상이 될 때까지 고른다. 대상은 교란 창 안에서 보유 상실(`T_loss`, `grip_warning_analysis`와 같은 정의)이 있었고, 최종 실패했으며, 모든 전환 시점 직전에 책을 들고 살아 있던 상태다. 저장된 경보 분석의 `loss`와 다시 계산한 값이 모두 같아야 진행한다.

각 상태에서 기록된 Fix6 행동과 원본 힘(같은 시작·8스텝·크기·책 몸체·환경 좌표 xy)을 그대로 재생한다. 그리고 `T_loss − 2, 5, 10, 15`(L2~L15)스텝, 또는 기존 신호 시점(D0)에 B로 바꾼다. F는 300스텝 전체를 기록 입력으로 재생한다. B 조건마다 전환 후 행동 난수를 3번 바꾼다. 같은 반복 번호의 조건들은 같은 난수를 쓴다.

- 점검: F 재생 궤적의 비트 단위 일치, 전환 전 적용 행동과 기록 행동의 일치, 전환 후 적용 행동과 B 출력의 일치, 전환 전 궤적의 일치, 힘 적용 스텝과 값, 전환 순간 관측 그룹과 이력 버퍼가 F 재생과 얼마나 다른지(원값과 B 정규화 z).
- 결과는 `repos/skillmimic-v2/experiments/runs/fix6_recovery_switching/stage4_loss_lead_v1/{smoke,main}/`의 `REPORT.md`, `episodes.csv`, job별 `*.json`·`*.npz`·`*.log`, `seed_*_F_snapshot.npz`에 저장한다.
- 중단되면 같은 명령으로 재개한다. B 조건 job은 같은 seed의 F 영수증이 있어야 돈다. manifest는 `loss_lead_config.py`·`loss_lead_sim.py`만 hash로 고정하므로 보고서와 실행기를 고쳐도 재개와 `--report-only`가 된다. 두 파일을 고치면 새 `--out`을 쓴다.
