"""Report paired early floor contact and terminal success for the five-step recovery pilot."""
from collections import Counter

from confirm_config import atomic_json
from smoke_report import write_csv
from transfer_report import effect, interval


ARMS = ("D0", "D5", "R5")
METRICS = ("floor_early", "floor_any", "fall_any", "terminal_success")


def summarize(pairs, early_steps):
    rows = []
    for pair in pairs:
        signal = pair["F"]["first_unstable_step"]
        data = {"fix6": pair["F"]}
        for arm in ARMS:
            entry = pair[arm]
            floor, fall = entry["first_floor_step"], entry["first_fall_step"]
            data[arm] = dict(entry, floor_any=floor is not None, fall_any=fall is not None,
                             floor_early=signal is not None and floor is not None and 0 <= floor-signal < early_steps)
        rows.append(data)
    return dict(n=len(rows), arms={arm: {metric: sum(row[arm][metric] for row in rows) for metric in METRICS}
                                   for arm in ARMS}, contrasts={arm: {metric: effect(rows, arm, "R5", metric)
                                    for metric in METRICS} for arm in ("D0", "D5")})


def write_report(out, plan, source_pairs, completed):
    settings = plan["protocol"]
    from_source = {pair["F"]["episode_id"]: pair for pair in source_pairs}
    branches = []
    for data in completed.values():
        branches.extend(dict(row, receipt=data["job"]["name"]) for row in data["rows"])
    ids = [row["episode_id"] for row in branches]
    if len(set(ids)) != len(ids) or set(ids) - from_source.keys():
        raise ValueError("Recovery result contains duplicate or unknown source episodes.")
    paired = [dict(from_source[row["episode_id"]], R5=row) for row in branches]
    signals = [group for group in paired if group["F"]["decision_kind"] == "signal"]
    baseline_eligible = [pair for pair in signals if all(pair[arm]["matched_at_decision"] for arm in ("D0", "D5"))]
    eligible = [pair for pair in baseline_eligible if pair["R5"]["matched_at_decision"]]
    done = len(completed) == len(plan["jobs"])
    if done and len(paired) != settings["starts"]:
        raise ValueError("Completed recovery results are missing episodes.")
    if any(pair["R5"]["recovery_actions"] and pair["F"]["decision_kind"] != "signal" for pair in paired):
        raise ValueError("Recovery ran outside the source instability cases.")
    stats = summarize(eligible, settings["early_steps"])
    overall = summarize(paired, settings["early_steps"])
    uses = Counter(pair["R5"]["recovery_actions"] for pair in eligible)
    missing_old = len(signals)-len(baseline_eligible)
    missing_new = len(baseline_eligible)-len(eligible)
    summary = dict(done=done, completed=len(completed), expected=len(plan["jobs"]), starts=len(paired),
                   signals=len(signals), missing_old=missing_old, missing_new=missing_new,
                   recovery_actions=dict(uses), main=stats, overall=overall)
    all_rows = [dict(pair[arm]) for pair in paired for arm in ARMS]
    write_csv(out / "episodes.csv", all_rows, ["episode_id", "arm"])
    atomic_json(out / "summary.json", summary)

    delta = settings["recovery_steps"]
    window = settings["early_steps"]
    lines = ["# 중간 세기 교란에서 5스텝 복구 정책 시험", "",
             f"- 완료 배치 {len(completed)}/{len(plan['jobs'])}, 원본 시작 상태 {len(paired)}/{settings['starts']}개.",
             f"- 공통 불안정 신호 {len(signals)}개, 세 방식의 상태가 일치한 신호 {len(eligible)}개. "
             f"기존 비교의 불일치 {missing_old}개, 이번 재생의 추가 불일치 {missing_new}개.",
             f"- 같은 기록에서 D0는 즉시 B, D5는 Fix6로 {delta}스텝 뒤 B, R5는 기존 복구 정책으로 {delta}스텝 뒤 B입니다.",
             f"- 초기 접촉은 신호 후 {window}스텝 안에 처음 책이 바닥에 닿은 경우입니다. "
             "기존 중간 세기 교란 회차와 체크포인트를 사용한 탐색 평가입니다."]
    if eligible:
        lines.append(f"- 계획한 {delta}스텝 모두 복구 정책을 적용한 상태는 {uses[delta]}/{len(eligible)}개입니다.")
    for label, data in (("상태가 일치한 신호 사례", stats), ("전체 시작 상태", overall)):
        total = data["n"]
        if not total:
            continue
        lines += ["", f"## {label} {total}개", "",
                  "| 방식 | 초기 바닥 접촉 | 전체 바닥 접촉 | 낙상 | 최종 성공 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for arm in ARMS:
            values = data["arms"][arm]
            cells = [f"{values[metric]}/{total} ({values[metric]/total:.1%})" for metric in METRICS]
            lines.append(f"| {arm} | {' | '.join(cells)} |")
        if label == "상태가 일치한 신호 사례":
            lines += ["", "| 비교 | 초기 바닥 접촉 차이 | 전체 바닥 접촉 차이 | 낙상 차이 | 최종 성공 차이 |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for arm in ("D0", "D5"):
                cells = [interval(data["contrasts"][arm][metric]) for metric in METRICS]
                lines.append(f"| R5 − {arm} | {' | '.join(cells)} |")
            lines += ["", "대괄호는 평가 시드를 묶어 다시 뽑아 계산한 95% 신뢰구간입니다."]
    if stats["n"]:
        score = stats["contrasts"]["D0"]["terminal_success"]
        lines.append(f"\n같은 신호 회차에서 R5만 성공 {score['gained']}회, D0만 성공 {score['lost']}회였습니다.")
    tmp = out / "REPORT.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "REPORT.md")
