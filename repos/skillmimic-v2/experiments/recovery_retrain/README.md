# B 재학습 비교

기존 B(terminal A/B의 terminal 정책)와 **보상·구조·학습량을 똑같이** 두고, 학습 시작 상태만 바꿔 다시 학습합니다. 실제 즉시 전환(D0) 시점의 상태를 학습에 넣으면 회복이 나아지는지 확인합니다.

## 군

| 군 | 학습 시작 상태 |
|---|---|
| control | 기존 B bank 233개 |
| noise | 기존 233개 + 같은 233개에 속도 잡음(루트·책 속도, 관절 속도)을 더한 233개 |
| real | 기존 233개 + 교란된 Fix6 closed loop에서 모은 실제 D0 전환 상태 233개 |

- 잡음 표준편차는 차원별 √max(실제 전환 분산 − 기존 분산, 0)입니다.
- 학습 시드는 51001–51004이고, 시작 checkpoint는 Fix6 epoch 3000입니다. PPO 설정은 terminal A/B manifest에서 그대로 복사합니다. 처음 판정은 51001·51002로 했습니다. 대조군 변동(49.1% / 29.9%)을 확인하려고 그 뒤에 51003·51004를 더했고, 지표와 판정 규칙은 그대로 뒀습니다. 보고서에는 두 판정이 모두 실리고, 변경 전 manifest는 `manifest.json.pre_extension`에 있습니다.

## 평가

- 주 평가: 새 시드 75001–75024 × 72 시작 상태에서 교란된 Fix6를 closed loop로 실행하고, 각 슬롯의 D0 시점(불안정 신호, 없으면 안정 복귀)에 평가 정책으로 넘깁니다.
- 주 비교: real − control, noise − control, real − noise의 **위치 도달** 차이입니다. 값은 학습 시드 평균이고, 95% 구간은 평가 시드 bootstrap으로 구합니다. 위치 도달은 책을 든 채 목표 0.10 m 안에 한 번이라도 들어간 경우이고, 각도는 보지 않습니다(terminal A/B의 `position_reached`와 같은 규칙).
- 보조: 최종 성공(10스텝 유지, 0.10 m·30° 이내), 판단 종류별, 바닥 접촉, 보유 상실.
- 보호 지표: 집기 후 held-out(시드 42011–42014) 위치 도달이 대조군보다 5%p 넘게 떨어지면 안 됩니다.
- 판정 규칙(main만 해당): 구간 하한 > 0, 학습 시드 두 개 모두 양수, 보호 지표 통과.
- 지표 변경(2026-12-01): 처음 정한 주 지표는 최종 성공이었습니다. 하지만 기존 B를 그대로 다시 학습한 대조군 51001의 집기 후 최종 성공이 34.7%에서 0.1%로 떨어졌습니다. 끝 시점 책 각도가 30° 기준선 근처(29.5° → 38°)에서 흔들렸기 때문입니다. 그래서 다른 군 결과를 보기 전에 주 지표를 위치 도달로 바꿨습니다. 변경 전 manifest는 `manifest.json.pre_amendment`에 있습니다.

## 준비물

- `runs/fix6_recovery_switching/stage2_confirm_v1/main`(2단계 확인 실행)
- `runs/fix6_terminal_ab/terminal_ab_20261130_031138_560836`(기존 B와 bank)
- `repos/skillmimic-v2/.venv`, GPU 1개

## 실행

```bash
scripts/run_recovery_retrain.sh --dry-run        # CPU 점검
scripts/run_recovery_retrain.sh --smoke          # 약 3분
scripts/run_recovery_retrain.sh                  # main. 30분 전에 멈춥니다(exit 75)
scripts/run_recovery_retrain.sh --report-only    # 보고서만 다시 생성
```

main은 같은 명령을 다시 실행하면 끝난 job은 건너뛰고 이어서 진행합니다. 전체는 약 5.5시간입니다(학습 12회 × 약 16분, D0 평가 336회 × 약 20초). `--budget-minutes 0`을 주면 시간 제한 없이 끝까지 실행합니다.

수집 단계는 실제 전환 상태가 233개 이상 모일 때까지 시드 74001부터 차례로 사용합니다. 고정 입력(config, bank, sim, terminal A/B core·task·worker)이 바뀌면 실행이 멈춥니다. 이때는 원래 파일로 되돌리거나 새 `--out`을 쓰세요.

## 출력

`repos/skillmimic-v2/experiments/runs/fix6_recovery_retrain/v1/{smoke,main}/`

- `REPORT.md`, `summary.json`, `episodes.csv`
- `banks/*.npz`, `banks.json`
- `train/<정책>/`: 학습 checkpoint와 집기 후 평가 결과
- `d0_<정책>_<시드>.{json,npz}`, `logs/`

## 한계

- 속도 잡음 상태의 첫 관측과 관측 이력은 잡음 이전 값입니다.
- control bank는 233개이고 나머지 두 군은 466개입니다. 상태 수 효과는 noise군과의 비교로 함께 봅니다.
