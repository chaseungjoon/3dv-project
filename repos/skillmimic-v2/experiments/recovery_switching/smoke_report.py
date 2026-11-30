"""Report integrity checks and keep every started episode in the smoke output."""
import csv

from smoke_config import ARMS, EVENT_FIELDS, OUTCOME_FIELDS, START_FRAME, atomic_json


def write_csv(path, rows, empty_fields):
    temp = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row)) or empty_fields
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def outcome_differences(base, rows):
    counts = {}
    for key in OUTCOME_FIELDS:
        gained = sum(not a[key] and b[key] for a, b in zip(base, rows))
        lost = sum(a[key] and not b[key] for a, b in zip(base, rows))
        counts[key] = dict(gained=gained, lost=lost, delta=(gained - lost) / len(base) if base else None)
    return counts


def write_report(out, plan, completed, video=None):
    expected = plan["jobs"][0]["groups"]
    all_checks = [row for result in completed.values() for row in result["state_matches"]]
    all_episodes = [dict(row, action_seed=plan["protocol"]["action_seed"]) for result in completed.values()
                    for row in result["rows"]]
    write_csv(out / "episodes.csv", all_episodes, ["episode_id", "arm", "terminal_success"])
    write_csv(out / "state_match.csv", all_checks, ["episode_id", "arm", "snapshot", "matched", "reason"])
    base = completed.get("fix6", {}).get("rows", [])
    signal_slots = [slot for slot, row in enumerate(base) if row["first_unstable_step"] is not None]
    n_applied = sum(row["impulse_step"] is not None for row in base)
    n_wait = sum(row["wait_step"] is not None for row in base)
    ready = len(completed) == len(plan["jobs"])
    control_dts = {result["control_dt_s"] for result in completed.values()}
    blockers = []
    if base and (not n_applied or not signal_slots or not n_wait):
        blockers.append("원본에서 교란 적용, 불안정 신호, 안정 인계 조건의 사례가 각각 필요합니다.")
    if ready and len(control_dts) != 1:
        blockers.append("비교군의 제어 주기가 일치하지 않습니다.")
    if any(row["start_frame"] != START_FRAME for row in all_episodes):
        blockers.append("프레임 2에서 시작하지 않은 회차가 있습니다.")
    failed = [row for row in all_checks if not row["matched"]]
    if failed:
        blockers.append(f"시작 또는 인계 전 상태 불일치가 {len(failed)}건 있습니다.")

    lines = ["# 단계 0 · 책 운반 재생 및 기록 검증", "",
             f"- 완료 배치 {len(completed)}/{len(plan['jobs'])}, 배치당 시작 상태 {expected}개.",
             f"- 원본의 교란 적용 {n_applied}회, 불안정 신호 {len(signal_slots)}회, 안정 인계 가능 {n_wait}회.",
             f"- 상태 검증 통과 {len(all_checks) - len(failed)}/{len(all_checks)}건.",
             "- 전체 집계는 집기 실패와 신호 미발생 회차를 포함합니다. 상태 불일치는 `state_match.csv`에 남습니다.",
             "- 이 표본은 평가 절차 점검에 사용합니다.", "",
             "| 비교군 | 전체 | 최종 성공 | 책을 들지 못함 | 바닥 접촉 | 낙상 | 실제 인계 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        if arm not in completed:
            continue
        rows = completed[arm]["rows"]
        outcomes = (sum(row[key] for row in rows) for key in OUTCOME_FIELDS)
        success, floor, fall, lift = outcomes
        handoff = sum(row["handoff_step"] is not None for row in rows)
        lines.append(f"| {arm} | {len(rows)} | {success} | {len(rows) - lift} | {floor} | {fall} | {handoff} |")
    lines.extend(["", "## 같은 Fix6를 다시 실행한 결과", ""])
    comparisons = {}
    tolerance = plan["protocol"]["max_success_difference"]
    for arm in ("repeat", "sham"):
        if arm not in completed:
            continue
        rows = completed[arm]["rows"]
        signal_base = [base[i] for i in signal_slots]
        signal_rows = [rows[i] for i in signal_slots]
        comparisons[arm] = {}
        for population, label, a, b in (("all", "전체", base, rows), ("signal", "신호 발생", signal_base, signal_rows)):
            effect = outcome_differences(a, b)
            comparisons[arm][population] = effect
            if a:
                lines.append(f"- {arm} − 원본 Fix6 ({label} {len(a)}회)")
                for key, name in (("terminal_success", "최종 성공"), ("hit_floor", "바닥 접촉"), ("fell", "낙상")):
                    delta = effect[key]
                    lines.append(f"  - {name} {delta['delta'] * 100:+.1f}%p "
                                 f"(새로 발생 {delta['gained']}회, 사라짐 {delta['lost']}회).")
                    if abs(delta["delta"]) > tolerance:
                        blockers.append(f"{arm}의 {label} {name} 차이가 {tolerance * 100:g}%p를 넘었습니다.")
        if arm == "repeat":
            changed = sum(any(a[key] != b[key] for key in EVENT_FIELDS) for a, b in zip(base, rows))
            lines.append(f"- Fix6를 다시 실행했을 때 교란·신호·안정 인계 시점이 달라진 회차 {changed}/{len(base)}회.")
            if changed:
                blockers.append(f"Fix6 반복에서 공통 사건 시점이 달라진 회차가 {changed}개 있습니다.")
        else:
            error = completed[arm]["sham_action_max_difference"]
            lines.append(f"- Sham에서 동일 입력을 받은 두 Fix6의 최대 행동 차이 {error:.3g}.")
            if error > plan["protocol"]["same_input_action_atol"]:
                blockers.append("Sham에서 입력이 같은 Fix6의 행동이 달라졌습니다.")

    lines.extend(["", "## 영상 확인", ""])
    if video is None:
        lines.append("카메라 재생 대기 중입니다. `videos.log`가 있으면 그 로그에서 실행 상태를 확인할 수 있습니다.")
    else:
        lines.append("즉시 B를 카메라를 켠 별도 실행으로 다시 재생했습니다. 영상의 스텝과 카메라 실행의 사건 시점을 대조합니다.")
        lines.extend(["", "| 시작 상태 | 영상 | 헤드리스와 카메라 사건 시점 |", "| --- | --- | --- |"])
        for clip in video["clips"]:
            label = "일치" if clip["exact_match"] else "차이 있음"
            lines.append(f"| `{clip['episode_id']}` | [영상]({clip['path']}) | {label} |")
        lines.extend(["", "성공·바닥 접촉·낙상·인계 시점은 `video_receipt.json`에 두 실행 값이 함께 있습니다."])

    if not ready:
        status = "실행 중 또는 중단됨"
    elif blockers:
        status = "재생 또는 집계 문제 확인 필요"
    elif video is None:
        status = "수치 검증 완료 · 영상 생성 대기"
    else:
        status = "수치 검증 완료 · 영상과 사건 기록 대조 필요"
    lines[2:2] = [f"**{status}**", ""]
    if len(control_dts) == 1:
        lines.append(f"\n제어 주기 {next(iter(control_dts)):.6f}초. 사건 시각은 0부터 시작하는 제어 스텝입니다.")
    if blockers:
        lines.extend(["", "## 본 평가 전 확인할 항목", "", *(f"- {item}" for item in blockers)])
    summary = dict(status=status, completed_jobs=list(completed), expected_jobs=list(ARMS), starts_per_arm=expected,
                   signals=len(signal_slots), state_checks=len(all_checks), mismatched_checks=len(failed),
                   control_dt_s=next(iter(control_dts)) if len(control_dts) == 1 else None,
                   numeric_checks_passed=ready and not blockers, review_items=blockers, comparisons=comparisons,
                   camera=video)
    atomic_json(out / "summary.json", summary)
    path = out / "smoke_report.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)
    return status
