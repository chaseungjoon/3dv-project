"""Identify which success condition first breaks after a brief valid goal hold."""
import argparse
from collections import Counter
import csv
from math import cos, radians
import os
from pathlib import Path

import numpy as np

from confirm_config import atomic_json, checksum
from followup_report import classify
from protocol import HOLD_STEPS
from recovery_trace_analysis import CHANNELS, DEFAULT_SOURCE, WINNERS, load_cohort, read_json
from smoke_report import write_csv
from timing_sim import goal_masks


LABELS = dict(position="위치", direction="방향", grip="책 보유", ended="회차 종료", budget="시간 한도")


def conditions(arrays, geometry):
    book, rotation, wrist, alive = (arrays[key] for key in CHANNELS)
    position_error = np.linalg.norm(book - geometry["endpoint"], axis=-1)
    rotation_dot = np.maximum(np.abs(rotation @ geometry["endpoint_rotation"]),
                              np.abs(rotation @ geometry["endpoint_rotation_symmetric"]))
    direction_error = 2*np.rad2deg(np.arccos(rotation_dot.clip(0, 1)))
    height = book[..., 2] - geometry["desk_top"]
    passed = dict(position=position_error<=.10, direction=rotation_dot>=cos(radians(15)),
                  grip=(wrist<=.30) & (book[..., 2]>=geometry["desk_top"]+.05), ended=alive)
    goal, _, _ = goal_masks(book, rotation, wrist, alive, geometry)
    if not np.array_equal(goal, np.logical_and.reduce(tuple(passed.values()))):
        raise ValueError("The separate checks disagree with the experiment's success criteria.")
    measures = dict(position_cm=100*position_error, direction_deg=direction_error,
                    wrist_cm=100*wrist, desk_clearance_cm=100*height)
    return goal, passed, measures


def streaks(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def describe_attempt(passed, measures, slot, start, stop, signal):
    horizon = passed["ended"].shape[0]
    reasons = [key for key, mask in passed.items() if not mask[stop, slot]] if stop<horizon else ["budget"]
    if not reasons:
        raise ValueError("A goal streak ended while its success conditions still held.")
    result = dict(start_after_signal=start-signal+1, length=stop-start,
                  break_after_signal=stop-signal+1 if stop<horizon else None, reasons="+".join(reasons))
    for key, values in measures.items():
        result[f"last_valid_{key}"] = float(values[stop-1, slot])
        result[f"first_invalid_{key}"] = float(values[stop, slot]) if stop<horizon else None
    return result


def analyze(cohort, geometry):
    cache = {}
    rows, skipped = [], Counter()
    for pair in cohort:
        signal, slot = pair["signal"], pair["slot"]
        scope = "changed" if pair["winner"] is not None else "outside"
        for arm in WINNERS:
            directory, result = pair["traces"][arm]
            path = directory / result["trace"]
            if path not in cache:
                with np.load(path, allow_pickle=False) as trace:
                    arrays = {key: trace[key] for key in CHANNELS}
                cache[path] = arrays, conditions(arrays, geometry)
            arrays, (goal, passed, measures) = cache[path]
            row = pair[arm]
            full = streaks(goal[:, slot])
            if any(end-start>=HOLD_STEPS for start,end in full) != row["terminal_success"]:
                raise ValueError(f"Success changed when rescoring {row['episode_id']} {arm}.")
            if row["terminal_success"]:
                continue
            attempts = [(max(start, signal), stop) for start, stop in full if stop>signal]
            if not attempts:
                skipped[scope] += 1
                continue
            cause = classify(arrays, row, geometry)["category"]
            info = dict(episode_id=row["episode_id"], seed=row["seed"], arm=arm, scope=scope,
                        ending=cause, attempts=len(attempts))
            longest = max(attempts, key=lambda run: run[1]-run[0])
            for label, (start, stop) in (("first", attempts[0]), ("longest", longest)):
                description = describe_attempt(passed, measures, slot, start, stop, signal)
                info.update({f"{label}_{key}": value for key,value in description.items()})
            rows.append(info)
    return rows, skipped


def summarize(rows):
    return dict(branches=len(rows), starts=len({row["episode_id"] for row in rows}),
                arms=dict(Counter(row["arm"] for row in rows)),
                first=dict(Counter(row["first_reasons"] for row in rows)),
                longest=dict(Counter(row["longest_reasons"] for row in rows)),
                includes_position=sum("position" in row["longest_reasons"].split("+") for row in rows),
                median_longest=float(np.median([row["longest_length"] for row in rows])) if rows else None)


def write_report(out, size, changed, summary, skipped, reached_failures):
    groups = ("focus", "outside_same", "outside_all")
    lines = ["# 목표 자세를 유지하지 못한 이유", "",
             f"상태가 일치한 {size}개 신호 회차에서 즉시 B와 5스텝 복구 후 B의 기록을 다시 계산했습니다. "
             f"앞서 성패가 갈린 {changed}개 중 목표 자세 유지 실패로 분류된 회차를 먼저 봤습니다. "
             f"나머지 {size-changed}개 시작 상태에서도 실패한 두 방식의 궤적을 같은 기준으로 확인했습니다.", "",
             "- 목표 자세는 위치 오차 10 cm 이하, 방향 오차 30° 이하, 책 보유 조건을 같은 스텝에 모두 충족한 상태입니다.",
             "- 가장 긴 연속 유지 구간이 끝난 바로 다음 스텝을 확인했습니다. 길이가 같으면 첫 구간을 썼습니다. 함께 깨진 조건은 한 줄에 묶었습니다.",
             "- 바깥 표본의 같은 종료 유형은 마지막까지 책을 든 채 목표 자세 연속 유지에 실패한 실행입니다. "
             "전체 열에는 목표 자세에 한 번이라도 도달했다가 이후 바닥 접촉·낙상 등으로 끝난 실행도 포함합니다.", "",
             "| 가장 긴 유지 직후 먼저 깨진 조건 | 처음 본 9회 | 바깥 표본의 같은 종료 유형 | 바깥 표본에서 목표에 도달한 실패 |",
             "| --- | ---: | ---: | ---: |"]
    reasons = set().union(*(summary[key]["longest"] for key in groups))
    for reason in sorted(reasons, key=lambda key: (-summary["outside_all"]["longest"].get(key, 0), key)):
        label = "·".join(LABELS[item] for item in reason.split("+"))
        counts = " | ".join(str(summary[key]["longest"].get(reason, 0)) for key in groups)
        lines.append(f"| {label} | {counts} |")
    totals = " | ".join(str(summary[key]["branches"]) for key in groups)
    lines += [f"| 합계 | {totals} |", "", "첫 유지 시도를 기준으로 같은 계산도 했습니다.", "",
              "| 첫 유지 직후 먼저 깨진 조건 | 처음 본 9회 | 바깥 표본의 같은 종료 유형 | 바깥 표본에서 목표에 도달한 실패 |",
              "| --- | ---: | ---: | ---: |"]
    reasons = set().union(*(summary[key]["first"] for key in groups))
    for reason in sorted(reasons, key=lambda key: (-summary["outside_all"]["first"].get(key, 0), key)):
        label = "·".join(LABELS[item] for item in reason.split("+"))
        counts = " | ".join(str(summary[key]["first"].get(reason, 0)) for key in groups)
        lines.append(f"| {label} | {counts} |")
    context = summary["outside_all"]
    no_goal = sum(skipped.values())
    lines.extend(["", f"전체 실패 실행 {no_goal+reached_failures}회 중 {no_goal}회는 신호 후 목표 자세에 한 번도 도달하지 못했습니다. "
                  f"나머지 {reached_failures}회는 목표 자세에 적어도 한 번 도달했습니다.", "",
                  f"바깥 표본에서 목표에 도달하고도 실패한 {context['branches']}회는 서로 다른 시작 상태 {context['starts']}개에서 나왔습니다. "
                  f"바깥 표본에서 실패했고 목표 자세에 한 번도 이르지 못한 {skipped['outside']}회는 두 표에서 제외했습니다.",
                  "", "[실행별 첫 이탈과 직전·직후 수치](exit_events.csv) · [집계 JSON](summary.json)"])
    path = out / "REPORT.tmp"
    path.write_text("\n".join(lines)+"\n")
    path.replace(out / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    source = (caller / args.source_run if args.source_run else DEFAULT_SOURCE).resolve()
    out = (caller / args.out if args.out else source / "goal_hold_analysis").resolve()
    plan, cohort = load_cohort(source)
    rows, skipped = analyze(cohort, plan["geometry"])
    focus = [row for row in rows if row["scope"] == "changed" and row["ending"] == "short_hold"]
    prior = source / "trace_analysis/case_events.csv"
    if prior.is_file():
        with prior.open(newline="") as stream:
            expected = {row["episode_id"] for row in csv.DictReader(stream) if row["loser_category"] == "short_hold"}
        if expected != {row["episode_id"] for row in focus}:
            raise ValueError("The focused cases differ from the previous trajectory analysis.")
    outside = [row for row in rows if row["scope"] == "outside"]
    same = [row for row in outside if row["ending"] == "short_hold"]
    summary = dict(focus=summarize(focus), outside_same=summarize(same), outside_all=summarize(outside))
    traces = {str(directory / result["trace"]): result["trace_sha256"] for pair in cohort
              for directory, result in pair["traces"].values()}
    manifest = dict(source=str(source), source_manifest_sha256=checksum(source / "manifest.json"),
                    traces=traces, hold_steps=HOLD_STEPS, script_sha256=checksum(__file__))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        previous = read_json(path)
        if any(previous[key] != manifest[key] for key in ("source", "source_manifest_sha256", "traces")):
            raise ValueError("Analysis sources changed. Use a new --out.")
    atomic_json(path, manifest)
    changed = sum(pair["winner"] is not None for pair in cohort)
    atomic_json(out / "summary.json", dict(matched_starts=len(cohort), changed_starts=changed,
                                           goal_reached_failures=len(rows), no_goal_failures=dict(skipped), **summary))
    write_csv(out / "exit_events.csv", rows, ["episode_id", "arm", "ending"])
    write_report(out, len(cohort), changed, summary, skipped, len(rows))
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
