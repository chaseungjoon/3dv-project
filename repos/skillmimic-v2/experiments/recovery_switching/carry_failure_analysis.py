"""Measure how far the book moved in failures that never reached the full goal pose."""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from confirm_config import atomic_json, checksum
from goal_hold_analysis import conditions
from recovery_trace_analysis import CHANNELS, DEFAULT_SOURCE, load_cohort, read_json
from smoke_report import write_csv
from smoke_sim import first_event
from timing_sim import READY_STEPS, goal_masks


ARMS = ("D0", "R5")
STAGES = dict(no_hold="신호 뒤 책 보유 기준을 한 번도 충족하지 못함",
              early="책은 들었으나 운반 기준에 미달",
              carry="운반 기준에 도달했으나 목표 위치에 미달",
              position="책을 든 채 목표 위치에 도달")


def load_trajectory(path, geometry):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in CHANNELS}
    goal, passed, _ = conditions(arrays, geometry)
    book, rotation, wrist, alive = (arrays[key] for key in CHANNELS)
    _, carry, forward = goal_masks(book, rotation, wrist, alive, geometry)
    return dict(goal=goal, held=passed["grip"] & alive, position=passed["position"], carry=carry, forward=forward,
                nearest_xy=np.linalg.norm(book[..., :2]-geometry["endpoint"][:2], axis=-1),
                goal_distance=np.linalg.norm(book-geometry["endpoint"], axis=-1))


def describe(trajectory, row, signal, travel_m):
    slot = row["env"]
    held = trajectory["held"][signal:, slot]
    full_held = np.flatnonzero(held) + signal
    first_carry = first_event(trajectory["carry"][signal:, slot])
    at_position = trajectory["position"][signal:, slot] & held
    if at_position.any():
        stage = "position"
    elif first_carry is not None:
        stage = "carry"
    else:
        stage = "early" if full_held.size else "no_hold"
    forward, distance, xy = (trajectory[key][:, slot] for key in ("forward", "goal_distance", "nearest_xy"))
    furthest = float(forward[full_held].max()) if full_held.size else None
    info = dict(episode_id=row["episode_id"], seed=row["seed"], arm=row["arm"], signal=signal, stage=stage,
                held_at_signal=bool(trajectory["held"][signal-1, slot]),
                start_progress_pct=100*float(forward[signal-1])/travel_m,
                best_held_progress_pct=None if furthest is None else 100*furthest/travel_m,
                held_advance_cm=None if furthest is None else 100*(furthest-float(forward[signal-1])),
                nearest_held_goal_cm=None if not full_held.size else 100*float(distance[full_held].min()),
                first_carry_step=None if first_carry is None else signal+first_carry)
    grip, floor = row["first_grip_loss_step"], row["first_floor_step"]
    if grip is not None:
        grip -= READY_STEPS-1
        if grip < signal:
            raise ValueError("The first recorded loss interval began before the signal.")
    for name, step in (("grip_loss", grip), ("floor", floor)):
        info[f"{name}_step"] = step
        if step is not None:
            info[f"{name}_steps_after_signal"] = step-signal+1
            info[f"{name}_progress_pct"] = 100*float(forward[step])/travel_m
            info[f"{name}_remaining_xy_cm"] = 100*float(xy[step])
            info[f"{name}_before_carry"] = first_carry is None or step <= signal+first_carry
    return info


def evaluate(cohort, geometry):
    cache, rows = {}, []
    for pair in cohort:
        for arm in ARMS:
            row = pair[arm]
            if row["terminal_success"]:
                continue
            folder, result = pair["traces"][arm]
            path = folder / result["trace"]
            if path not in cache:
                cache[path] = load_trajectory(path, geometry)
            trajectory = cache[path]
            signal = pair["signal"]
            if not trajectory["goal"][signal:, pair["slot"]].any():
                rows.append(describe(trajectory, row, signal, geometry["carry_distance"]))
    return rows


def median(values):
    available = [value for value in values if value is not None]
    return float(np.median(available)) if available else None


def summarize(rows):
    fields = ("start_progress_pct", "best_held_progress_pct", "held_advance_cm", "nearest_held_goal_cm")
    stats = dict(n=len(rows), starts=len({row["episode_id"] for row in rows}), stages=dict(Counter(row["stage"] for row in rows)),
                 held_at_signal=sum(row["held_at_signal"] for row in rows),
                 medians={field: median(row[field] for row in rows) for field in fields})
    for event in ("grip_loss", "floor"):
        cases = [row for row in rows if row[f"{event}_step"] is not None]
        stats[event] = dict(n=len(cases), before_carry=sum(row[f"{event}_before_carry"] for row in cases),
                            before_80pct=sum(row[f"{event}_progress_pct"]<80 for row in cases),
                            progress_pct=median(row[f"{event}_progress_pct"] for row in cases),
                            remaining_xy_cm=median(row[f"{event}_remaining_xy_cm"] for row in cases),
                            steps_after_signal=median(row[f"{event}_steps_after_signal"] for row in cases))
    return stats


def fmt(value, suffix=""):
    return "—" if value is None else f"{value:.1f}{suffix}"


def write_report(out, sizes, stats):
    order = (*ARMS, "all")
    total = stats["all"]
    lines = ["# 목표 자세에 닿기 전에 실패한 운반", "",
             f"상태가 일치한 신호 시작 상태 {sizes}개에서 즉시 B와 5스텝 복구 후 B를 비교했습니다. "
             f"아래 결과는 신호 후 최종 목표의 위치·방향·책 보유 조건을 같은 스텝에 한 번도 충족하지 못한 "
             f"{total['n']}개 실패 실행을 대상으로 합니다. 시작 상태는 {total['starts']}개입니다.", "",
             "- 진행률은 책이 운반 시작점에서 목표 방향으로 이동한 수평 거리를 기준 경로 길이로 나눈 값입니다. "
             "신호 시점의 위치는 첫 행동을 적용하기 직전에 읽었습니다.",
             "- 운반 기준은 책을 든 상태에서 목표 방향으로 80% 이상 이동하고 경로 옆으로 25 cm 이내에 있는 경우입니다. "
             "목표 위치는 책을 든 채 목표점 10 cm 이내에 들어간 경우입니다.",
             "- 책 보유 상실 위치는 보유 기준을 3스텝 연속 벗어난 첫 구간의 시작점입니다. "
             "바닥 접촉 위치는 처음 접촉이 기록된 시점의 책 중심입니다.", "",
             "## 책을 든 상태에서 도달한 가장 먼 구간", "",
             "| 도달 구간 | 즉시 B | 5스텝 복구 후 B | 합계 |", "| --- | ---: | ---: | ---: |"]
    for stage, label in STAGES.items():
        values = " | ".join(str(stats[arm]["stages"].get(stage, 0)) for arm in order)
        lines.append(f"| {label} | {values} |")
    totals = " | ".join(str(stats[key]["n"]) for key in order)
    lines += [f"| 합계 | {totals} |", "", "| 진행 상태의 중앙값 | 즉시 B | 5스텝 복구 후 B | 전체 |",
              "| --- | ---: | ---: | ---: |"]
    for label, field, suffix in (("신호 직전 진행률", "start_progress_pct", "%"),
                               ("책을 든 채 도달한 최대 진행률", "best_held_progress_pct", "%"),
                               ("신호 직전부터 추가로 이동한 거리", "held_advance_cm", " cm"),
                               ("책을 든 채 목표점에 가장 가까워진 거리", "nearest_held_goal_cm", " cm")):
        values = " | ".join(fmt(stats[arm]["medians"][field], suffix) for arm in order)
        lines.append(f"| {label} | {values} |")
    lines += ["", "책을 든 뒤의 이동 거리와 목표까지의 거리에는 신호 후 한 번 이상 책 보유 기준을 만족한 실행만 포함했습니다.",
              "", "## 책을 놓친 위치", "",
              "| 사건 | 발생 실행 | 책을 든 채 운반 기준에 닿기 전 | 사건 위치 진행률 중앙값 | 목표점까지 수평 거리 중앙값 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, key in (("책 보유 상실", "grip_loss"), ("첫 바닥 접촉", "floor")):
        for arm in order:
            event = stats[arm][key]
            lines.append(f"| {label} · {arm if arm!='all' else '전체'} | {event['n']} | {event['before_carry']} | "
                         f"{fmt(event['progress_pct'], '%')} | {fmt(event['remaining_xy_cm'], ' cm')} |")
    floor = total["floor"]
    lines += ["", f"바닥 접촉 {floor['n']}회 중 {floor['before_80pct']}회는 접촉 순간 책의 전방 진행률도 80% 미만이었습니다. "
              f"신호부터 첫 책 보유 상실까지의 중앙값은 {fmt(total['grip_loss']['steps_after_signal'])}스텝, "
              f"바닥 접촉까지의 중앙값은 {fmt(floor['steps_after_signal'])}스텝입니다.", "",
              f"신호 직전부터 책 보유 기준에 미달했던 실행은 {total['n']-total['held_at_signal']}회입니다.", "",
              "두 방식에서 선택된 실패 실행의 위치를 집계했습니다. 각 방식의 효과는 같은 신호 집단 전체에서 비교한 이전 평가를 따릅니다.",
              "", "[실행별 이동 거리와 사건 위치](carry_events.csv) · [집계 JSON](summary.json)"]
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(out / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    source = (caller / args.source_run if args.source_run else DEFAULT_SOURCE).resolve()
    out = (caller / args.out if args.out else source / "carry_failure_analysis").resolve()
    plan, cohort = load_cohort(source)
    rows = evaluate(cohort, plan["geometry"])
    prior = source / "goal_hold_analysis/summary.json"
    if prior.is_file() and len(rows) != sum(read_json(prior)["no_goal_failures"].values()):
        raise ValueError("The failed cohort differs from the goal hold analysis.")
    if len(rows) != len({(row["episode_id"], row["arm"]) for row in rows}):
        raise ValueError("The failed cohort includes duplicate executions.")
    traces = {str(folder / result["trace"]): result["trace_sha256"] for pair in cohort for folder,result in pair["traces"].values()}
    manifest = dict(source=str(source), source_manifest_sha256=checksum(source / "manifest.json"), traces=traces,
                    script_sha256=checksum(__file__), carry_distance_m=plan["geometry"]["carry_distance"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        saved = read_json(path)
        if any(saved[key] != manifest[key] for key in ("source", "source_manifest_sha256", "traces")):
            raise ValueError("Analysis sources changed. Use a new --out.")
    atomic_json(path, manifest)
    stats = {arm: summarize([row for row in rows if row["arm"]==arm]) for arm in ARMS}
    stats["all"] = summarize(rows)
    write_csv(out / "carry_events.csv", rows, ["episode_id", "arm"])
    atomic_json(out / "summary.json", dict(matched_starts=len(cohort), **stats))
    write_report(out, len(cohort), stats)
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
