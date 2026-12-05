# H1 심화 · 분기 결과 기반 종단 재시작 선택

[H1_deep_framework.md](../../../../H1_deep_framework.md)의 실험 0·1·2를 한 번의 고정된 실행으로 수행합니다. 출발점은 [terminal_start](../terminal_start/README.md)의 A(전환 상태, 옛 보상), B(종단 상태, 옛 보상), C(종단 상태, 새 보상)입니다.

**결과(main):** A′ 29.5%(A′ − A +24.6%p, 6/6 효과), C − A′ +7.4%p(6/6 효과). 분기 관문 통과(섞임 35.0%)했지만 분기 u + 단계 − 단계별 실패율은 실험 1 +0.7%p [−1.4, +2.7], 비용 맞춤 +0.6%p, 실험 2 +0.0%p로 모두 불확실. 선택 군 34.5~36.1%, 계속 학습 24.7%. [보고서](../runs/fix6_terminal_branch/v1/main/REPORT.md) · [정리](../../../../H1_deep_research.md)

## 실험 0 · 시작 상태 × 보상 2×2

- A′ = A와 같은 전환 bank(집기 후 233 + D0 전환 233) + C의 새 보상(유지 항에서 느린 책 조건 제거).
- 학습·평가·정상 조건 seed를 A·B·C와 똑같이 씁니다(학습 52001–52006, 평가 79001–79024, 정상 79101–79104). 따라서 A′는 terminal_start의 A·B·C와 그대로 짝지어집니다.
- 비교: A′ − A(전환 상태에서 보상 효과), C − A′(새 보상에서 시작 상태 효과), 상호작용 (C − B) − (A′ − A).

## 실험 1 · 재시작 선택 규칙(한 번의 수집·선택 라운드)

현재 B = 같은 계보(학습 seed)의 A′입니다. 모든 군은 A′에서 새 보상으로 PPO 100 epoch를 더 학습합니다(1024 env, 112스텝, 같은 학습 seed, 마지막 체크포인트).

1. **수집**: 계보마다 새 seed 16개(80001–80096)로 D0 폐루프(Fix6 → A′, 72 교란 시작)를 돌립니다. 인계 뒤 처음으로 책을 들고(손목 ≤ 0.30 m, 책 ≥ 책상 + 0.05 m), 골반 ≥ 0.50 m, 책이 목표 10 cm 안에 든 스텝의 상태를 E1, 그중 처음으로 30° 방향까지 맞은 스텝을 E2로 저장합니다. 둘 다 교란이 끝난 뒤이고 관측 위상 82–149여야 합니다.
2. **실패 후보**: 방향 실패 = E1, E2 없음, 성공 없음 → E1 상태. 유지 실패 = E2, 성공 없음 → E2 상태.
3. **분기**: 후보마다 같은 상태를 K = 8개 env에 복원하고 A′(확률적 정책, 학습 때와 같은 행동 잡음)로 min(112, 에피소드 남은 스텝)만큼 굴립니다. 성공 = 10스텝 연속 목표(10 cm·30°·보유), 살아 있고 책이 0.15 m 위에 있는 동안만 유효. p = m/K, u = p(1 − p). 보정용으로 성공 에피소드의 E1 상태 최대 64개도 분기합니다. 물리 확인으로 첫 계보의 실패 후보 64개를 결정적(평균) 행동으로 다시 굴립니다.
4. **관문(사전 고정)**: 모든 계보의 실패 후보 중 섞인(0 < m < K) 비율이 20% 미만이면 실험 1 학습을 하지 않습니다.
5. **bank**: 모든 군 = 집기 후 233 + B가 유지한 전환 116 + 선택 117(같은 크기 466, seed 80901).

| 군 | 선택 117개 |
|---|---|
| 계속 학습 | 선택 없음, A′ bank 그대로(추가 학습 효과 대조) |
| 균등 목표 근처 | 모든 E1 상태(성공·실패 에피소드)에서 균등 |
| 실패 상태 균등 | 방향·유지 실패 후보에서 균등 |
| 단계별 실패율 | 단계 몫 ∝ 수집 실패율(방향: 방향 실패/E1, 유지: 유지 실패/E2), 단계 안 균등 — Empirical Reset Pose Curriculum 대응 기준선 |
| **분기 u + 단계** | 단계 몫 ∝ 실패율 × 단계 평균 u, 단계 안 ∝ u(비복원) |
| 분기 u, 단계 없음 | 방향·유지를 묶어 ∝ u |
| 단계별 실패율 + 비용 | 단계별 실패율 bank, 추가 epoch = 실패 후보 분기 스텝 / (1024 × 32) 올림 — 총 환경 스텝 맞춤 비교 |

- 평가: 새 seed 81001–81012의 D0 폐루프(72 시작 × 12), 정상 조건(B 시험 상태 233 × 4).
- 주 비교: 분기 u + 단계 − 단계별 실패율. 그 밖에 비용 맞춤, 단계 분류 제거, 각 군 − 계속 학습.

## 실험 2 · 보지 않은 교란

A′와 실험 1의 모든 정책을 교란 프레임 84·94·101 × 세기 7·11·14 m/s, 학습에 쓴 모든 방향에서 22.5° 돌린 방향, 새 seed 82001–82008에서 평가합니다.

## 판정 규칙

terminal_start와 같습니다. 주 지표는 전체 시작 회차의 최종 성공이고, 효과 = 계보 짝 차이의 2단계 95% bootstrap 구간(계보와 평가 seed 복원 추출, 10,000회)이 0보다 크고 6개 중 4개 이상 계보에서 개선. 보호 기준: 집기 하락 ≤ 2%p, 위치 하락 ≤ 5%p.

## 구현

- `tb_config.py`: 고정 설정, seed, job 목록, manifest. `tb_sim.py`: 수집(E1/E2 상태 저장), D0 평가(`retrain_sim.evaluate`), 보지 않은 교란 평가. `tb_branch.py`: 후보 라벨, K-복제 chunk bank, 분기 rollout, m·p·u. `tb_bank.py`: A′ bank, 관문, 군별 bank, 학습 폴더. `tb_train.py`: `terminal_ab/worker.py`를 바꾸지 않고 `core.START_MAX = 149`, `core.SOURCE_EPOCH`(A′에서 이어 학습), 새 보상만 바꿔 실행. `tb_run.py`: 순서·재개·관문. `tb_report.py`: 보고서.
- 고정 입력과 재사용하는 상위 코드의 checksum이 manifest에 들어갑니다. 바뀌면 실행이 멈춥니다.

## 준비물

- 완료된 `runs/fix6_terminal_start/v1/main`(A·B·C 결과, switch/terminal bank)과 그 준비물
- `repos/skillmimic-v2/.venv`, GPU 1개

## 실행

저장소 루트에서 실행합니다.

```bash
scripts/run_terminal_branch.sh --dry-run        # CPU 점검, job 수·예상 시간
scripts/run_terminal_branch.sh --smoke          # 계보 1, bank 8, 학습 2 epoch, 평가 seed 1 (약 8분)
scripts/run_terminal_branch.sh                  # 학습 48, 평가·수집·분기 약 1270 job (약 17시간)
scripts/run_terminal_branch.sh --through 0      # 실험 0까지만
scripts/run_terminal_branch.sh --report-only    # CPU, REPORT.md만 다시 생성
```

같은 명령을 다시 실행하면 끝난 job은 건너뛰고 이어서 진행합니다(분기는 chunk 단위, 학습은 10 epoch 체크포인트 단위). `--budget-minutes N`은 N분 전에 멈추고 exit 75로 끝납니다.

## 출력

`repos/skillmimic-v2/experiments/runs/fix6_terminal_branch/v1/{smoke,main}/`

- `REPORT.md`, `summary.json`, `figures/`
- `collect_<계보>_<seed>.{json,npz}`, `*_states.npz`(E1/E2 상태), `branch_<계보>/`(후보, chunk), `branch_<계보>.json`, `detcheck_*.json`, `gate.json`, `banks.json`, `banks/`
- `train/<군>_s<계보>/`, `d0_<정책>_<seed>.*`, `unseen_<정책>_<seed>.*`, `logs/`

## 한계

- 수집·선택 라운드는 한 번뿐입니다(반복 커리큘럼이 아님).
- 분기 결과 m = 0은 '회복 불가능'과 '현재 B가 아직 못 푸는 상태'를 구별하지 못합니다.
- 책 놓기 시연 하나만 사용합니다.
- 폐루프 평가는 비트 단위로 재현되지 않으므로 같은 seed 재실행은 독립 반복으로 취급합니다.
