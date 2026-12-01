"""Summarize the planned alert cohort and every paired start."""
from collections import Counter
from statistics import median

from confirm_config import atomic_json
from smoke_report import write_csv
from transfer_report import effect, interval


METRICS = dict(terminal_success="최종 성공", hit_floor="바닥 접촉", fell="낙상")


def summarize(pairs):
    outcomes = []
    for base, alarm in pairs:
        entry = {"fix6":base}
        for key, row in (("D0",base),("alarm",alarm)):
            entry[key] = dict(row, hit_floor=row["first_floor_step"] is not None, fell=row["first_fall_step"] is not None)
        outcomes.append(entry)
    return dict(n=len(outcomes), arms={arm: {key:sum(row[arm][key] for row in outcomes) for key in METRICS}
                                        for arm in ("D0", "alarm")}, effects={key:effect(outcomes,"D0","alarm",key) for key in METRICS})


def write_report(out, plan, receipts):
    pairs = []
    for job in plan["jobs"]:
        name, seed = job["name"], job["seed"]
        if job["arm"] != "alarm" or name not in receipts:
            continue
        baseline, new = (receipts[f"seed_{seed}_{arm}"]["rows"] for arm in ("D0","alarm"))
        for base, alarm in zip(baseline,new):
            if base["episode_id"] != alarm["episode_id"]:
                raise ValueError("Replay branches lost their episode pairing.")
            pairs.append((base,alarm))
    changed = [(base,new) for base,new in pairs if new["alarm_step"] is not None]
    matched = [(base,new) for base,new in changed if new["matched_at_decision"]]
    advanced = [base["handoff_step"]-new["handoff_step"] for base,new in matched
                if base["handoff_step"] is not None and new["handoff_step"] is not None
                and new["handoff_step"]<base["handoff_step"]]
    added = sum(base["handoff_step"] is None and new["handoff_step"] is not None for base,new in matched)
    no_move = len(matched)-len(advanced)-added
    first = "completed" if len(receipts)==len(plan["jobs"]) else "partial"
    if first == "completed" and (len(pairs)!=plan["protocol"]["starts"] or len(changed)!=plan["protocol"]["reference_alarm_count"]):
        raise ValueError("Completed comparison does not cover its frozen cohorts.")
    stats = {"planned_matched":summarize(matched), "all":summarize(pairs),
             "unchanged":summarize([(base,new) for base,new in pairs if new["alarm_step"] is None])}
    reasons = dict(Counter(reason for _,row in changed for reason in row["match_reasons"]))
    summary = dict(status=first, batches=len(receipts), starts=len(pairs), alarm_scheduled=len(changed),
                   matched=len(matched), actual_earlier=len(advanced), actual_added=added, no_move=no_move,
                   median_advance_steps=median(advanced) if advanced else None, mismatch_reasons=reasons, **stats)
    rows = []
    for base,new in pairs:
        for row in (base,new):
            rows.append(dict(row, paired_match=new["matched_at_decision"], paired_mismatch_reasons=new["match_reasons"]))
    if len({(row["episode_id"],row["arm"]) for row in rows}) != len(rows):
        raise ValueError("Output contains duplicate episode/arm keys.")
    write_csv(out / "episodes.csv",rows,["episode_id","arm"])
    atomic_json(out / "summary.json",summary)
    lines = ["# 손목·책 거리 경보를 적용한 B 전환 재생", "",
             f"- 완료 배치 {len(receipts)}/{len(plan['jobs'])}, 같은 시작 상태에서 비교한 회차 {len(pairs)}개.",
             "- 앞선 경보 분석의 기준을 고정했습니다. 2스텝 동안 손목·책 거리가 계속 늘어 총 1.5 cm 이상 벌어지고, "
             "현재 거리가 20 cm 이상일 때 경보를 확인했습니다. 기존 안정 또는 불안정 전환이 더 이르면 기존 시점을 유지했습니다.",
             "- 경보를 고른 개발 시드와 겹치지 않는 이전 평가 시드를 사용했습니다. 두 방식의 행동과 충격을 같은 슬롯에서 재생하고, "
             "먼저 전환하는 시점에서 상태와 경보가 실제로 일치하는지 확인했습니다.",
             f"- 원본에서 경보가 추가로 잡힌 {len(changed)}회 중 재생 일치 {len(matched)}회. "
             f"일치 회차에서 실제 전환이 앞당겨진 경우 {len(advanced)}회, 기존 전환이 없던 회차에 전환을 추가한 경우 {added}회, "
             f"전환이 바뀌지 않은 경우 {no_move}회."]
    if advanced:
        lines.append(f"- 두 방식 모두 실제로 전환한 경우 앞당긴 시간의 중앙값은 {median(advanced):g}스텝이었습니다.")
    if reasons:
        lines.append("- 경보 회차의 불일치 사유와 횟수는 `summary.json`과 `episodes.csv`에 기록했습니다.")
    lines += ["", "| 비교 집단 | 지표 | 기존 즉시 B | 경보 추가 | 경보 추가 − 기존 (95% 신뢰구간) |",
              "| --- | --- | ---: | ---: | ---: |"]
    for label,key in (("경보 대상 중 상태가 일치", "planned_matched"),("전체 시작 상태", "all"),("추가 경보 없음", "unchanged")):
        data = stats[key]
        if not data["n"]:
            continue
        for metric, text in METRICS.items():
            a,b = (data["arms"][arm][metric] for arm in ("D0","alarm"))
            n = data["n"]
            lines.append(f"| {label} | {text} | {a}/{n} ({a/n:.1%}) | {b}/{n} ({b/n:.1%}) | {interval(data['effects'][metric])} |")
    lines += ["", "차이의 방향은 **경보 추가 − 기존 즉시 B**입니다. 신뢰구간은 평가 시드 단위로 재표집했습니다. "
              "바닥 접촉과 낙상은 기존 성공 판정의 공통 종료 시점까지 기록했습니다.", "",
              "[회차별 결과와 재생 검사](episodes.csv) · [집계 JSON](summary.json)"]
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(out / "REPORT.md")
