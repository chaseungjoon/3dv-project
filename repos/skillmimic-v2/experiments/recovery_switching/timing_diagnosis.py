"""Reanalyze the four timing questions using the saved paired rollouts."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
from statistics import median

import numpy as np

from confirm_config import DEFAULT_CONFIRM_OUT, atomic_json, checksum
from delay_config import DEFAULT_OUT as DELAY_OUT, DEFAULT_SOURCE as TRANSFER, START_FRAME
from followup_report import CATEGORIES, classify
from grip_warning_analysis import DEFAULT_OUT as WARNING
from recovery_trace_analysis import CHANNELS, read_json
from warning_replay_run import DEFAULT_OUT as REPLAY_OUT


BASE = DEFAULT_CONFIRM_OUT.parent
DEFAULT_OUT = BASE / "stage3_timing_diagnosis_v1"


def read_csv(folder, filename="episodes.csv"):
    with (folder / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, fields):
    paired = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in fields)
        arm = row["arm"]
        if arm in paired[key]:
            raise ValueError(f"Duplicate arm {arm} for {key}.")
        paired[key][arm] = row
    return list(paired.values())


def success(row):
    return row["terminal_success"] == "True"


class Traces:
    def __init__(self):
        self.saved = {}
        self.inputs = {}

    def get(self, folder, name, keys=CHANNELS):
        path = folder / f"{name}.json"
        key = (path, keys)
        if key not in self.saved:
            receipt = read_json(path)
            trace = folder / receipt.get("trace", f"{name}.npz")
            digest = checksum(trace)
            if digest != receipt["trace_sha256"]:
                raise ValueError(f"Saved trace changed: {trace}.")
            with np.load(trace, allow_pickle=False) as saved:
                self.saved[key] = {key: saved[key] for key in keys}
            self.inputs[str(trace)] = digest
            self.inputs[str(path)] = checksum(path)
        return self.saved[key]


def matched_signals(rows):
    arms = {"fix6", "sham", "wait", "early"}
    return [pair for pair in groups(rows, ("seed", "env")) if set(pair) == arms and pair["fix6"]["first_unstable_step"]
            and all(row["matched_at_decision"] == "True" for row in pair.values())]


def transfer_analysis(moderate, traces):
    buckets = {"중간 교란 원평가": (moderate, matched_signals(read_csv(moderate)))}
    for pair in matched_signals(read_csv(TRANSFER)):
        base = pair["fix6"]
        direction = "대각선" if base["condition"] in ("both_new", "new_heading") else "기존 방향"
        label = f"요청 {base['requested_pulse_frame']} · {direction}"
        buckets.setdefault(label, (TRANSFER, []))[1].append(pair)
    data = {}
    for label, (folder, pairs) in buckets.items():
        lift_speed, distance = [], []
        for pair in pairs:
            base = pair["fix6"]
            arrays = traces.get(folder, f"test_{base['seed']}_fix6", ("early_book", "wrist_d"))
            slot, signal = int(base["env"]), int(base["first_unstable_step"])
            lift_speed.append(float(arrays["early_book"][slot, 9]))
            distance.append(100*float(arrays["wrist_d"][signal-1, slot]))
        gains = [pair for pair in pairs if success(pair["early"]) and not success(pair["wait"])]
        data[label] = dict(n=len(pairs), d0=sum(success(pair["early"]) for pair in pairs),
                           wait=sum(success(pair["wait"]) for pair in pairs), gains=len(gains),
                           gain_without_wait=sum(not p["fix6"]["wait_step"] for p in gains),
                           no_wait=sum(not pair["fix6"]["wait_step"] for pair in pairs),
                           d0_early_grip_loss=sum(pair["early"]["early_grip_loss"] == "True" for pair in pairs),
                           median_actual_frame=median(int(p["fix6"]["impulse_step"])+START_FRAME for p in pairs),
                           median_wrist_cm=median(distance), median_vz=median(lift_speed))
    return data


def ending(arrays, row, geometry, slot=None):
    numeric = ("episode_end_step", "first_unstable_step", "first_grip_loss_step", "first_floor_step", "first_fall_step")
    converted = dict(row, **{key:int(row[key]) if row[key] else None for key in numeric})
    converted["env"] = int(row["env"]) if slot is None else slot
    return classify(arrays, converted, geometry)["category"]


def delay_analysis(traces):
    development = DELAY_OUT / "development"
    check = DEFAULT_CONFIRM_OUT / "main"
    data = {}
    for folder, arms in ((development, ("D3", "D5", "D10", "D20")), (check, ("D5",))):
        geometry = read_json(folder / "manifest.json")["geometry"]
        pairs = [p for p in groups(read_csv(folder), ("episode_id",)) if p["D0"]["decision_kind"] == "signal"]
        if folder == development:
            pairs = [p for p in pairs if p["D0"]["selected"] == "True" and p["D0"]["transfer_unmatched"] == "[]"
                     and all(p[arm]["matched_at_decision"] == "True" for arm in ("D0", *arms))]
        else:
            pairs = [p for p in pairs if all(p[arm]["matched_at_decision"] == "True" for arm in ("D0", *arms))]
        for arm in arms:
            lost = [p for p in pairs if success(p["D0"]) and not success(p[arm])]
            counts = Counter()
            wait_steps, height_deltas = [], []
            for pair in lost:
                row = pair[arm]
                name = row.get("receipt") or f"seed_{row['seed']}_{arm}"
                counts[ending(traces.get(folder, name), row, geometry)] += 1
                if row["handoff_step"]:
                    immediate = pair["D0"]
                    wait_steps.append(int(row["handoff_step"]) - int(immediate["handoff_step"]))
                    height_deltas.append(100 * (json.loads(row["book_state_at_switch"])[2]
                                                - json.loads(immediate["book_state_at_switch"])[2]))
            data[("개발" if folder==development else "새 시드")+f" {arm}"] = dict(
                n=len(pairs), all_ended_early=sum(p[arm]["failed_before_switch"] == "True" for p in pairs),
                d0_only=len(lost), d0_only_ended_early=sum(p[arm]["failed_before_switch"] == "True" for p in lost),
                d0_only_switched=len(wait_steps), endings=dict(counts),
                d0_only_pre_switch_loss=sum(p[arm]["grip_loss_phase"] == "while_waiting" for p in lost),
                median_wait_steps=median(wait_steps) if wait_steps else None,
                median_height_delta_cm=median(height_deltas) if height_deltas else None)
    return data


def alarm_analysis():
    comparison = {row["episode_id"]:row for row in read_csv(WARNING) if row["split"] == "comparison"}
    buckets = {key:[] for key in ("상실 시작 스텝", "상실 1스텝 전", "상실 2~4스텝 전")}
    for pair in groups(read_csv(REPLAY_OUT / "main"), ("episode_id",)):
        alarm = pair["alarm"]
        if alarm["alarm_step"] and alarm["paired_match"] == "True":
            lead = int(comparison[alarm["episode_id"]]["loss"]) - int(alarm["handoff_step"])
            key = ("상실 시작 스텝" if lead == 0 else "상실 1스텝 전" if lead == 1 else "상실 2~4스텝 전")
            if not 0<=lead<=4:
                raise ValueError("An alarm case falls outside the established lead groups.")
            buckets[key].append(pair)
    result = {}
    for name, pairs in buckets.items():
        result[name] = dict(n=len(pairs), **{arm:dict(floor=sum(bool(p[arm]["first_floor_step"]) for p in pairs),
                                                     successes=sum(success(p[arm]) for p in pairs)) for arm in ("D0", "alarm")})
    return result


def repeat_analysis(traces):
    folder = BASE / "stage3_followup_v1"
    plan = read_json(folder / "manifest.json")
    jobs = {job["name"]:job for job in plan["jobs"]}
    rows = read_csv(folder, "repeats.csv")
    good = [p for p in groups(rows, ("episode_id", "repeat")) if all(row["matched_at_decision"] == "True" for row in p.values())]
    data = {}
    for arm in ("D0", "D5"):
        by_case, endings = defaultdict(list), Counter()
        for pair in good:
            row = pair[arm]
            by_case[row["episode_id"]].append(success(row))
            if not success(row):
                name = f"seed_{row['seed']}_r{row['repeat']}_{arm}"
                slot = jobs[name]["slots"].index(int(row["env"]))
                endings[ending(traces.get(folder,name), row, plan["geometry"], slot)] += 1
        data[arm] = dict(states=len(by_case), varied=sum(len(set(values))>1 for values in by_case.values()),
                         success=sum(sum(values) for values in by_case.values()), failure=sum(endings.values()),
                         endings=dict(endings))
    return data


def named_counts(items):
    return ", ".join(f"{CATEGORIES[key]} {count}회" for key,count in sorted(items.items(), key=lambda kv:(-kv[1],kv[0])))


def write_report(out, data):
    lines = ["# B 전환 실험 네 가지 결과의 비교 진단", "",
             "저장된 평가 회차와 궤적을 다시 짝지어 분석했다. 결과가 갈린 경로를 찾는 사후 분석이며, 충격 요인이나 실패 원인을 분리해 새로 조작한 실험은 별도로 필요하다.", "",
             "## 1. 즉시 B의 이점이 교란 조건에 따라 달라진 이유", "",
             "| 표본 | 일치 신호 | 즉시 B / 안정 후 B 성공 | 안정 인계 없음 | 즉시 B만 성공 중 안정 인계 없음 | 즉시 B 뒤 20스텝의 보유 상실 | 실제 충격 중앙 프레임 | 신호 직전 손목·책 거리 | 신호 직전 책 수직 속도 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    ordered = ["중간 교란 원평가"] + [f"요청 {frame} · {heading}" for frame in (87,92,97) for heading in ("기존 방향","대각선")]
    for label in ordered:
        v = data["transfer"][label]
        gains = f"{v['gain_without_wait']}/{v['gains']}" if v["gains"] else "—"
        lines.append(f"| {label} | {v['n']} | {v['d0']} / {v['wait']} | {v['no_wait']} | {gains} | "
                     f"{v['d0_early_grip_loss']} | {v['median_actual_frame']:g} | {v['median_wrist_cm']:.1f} cm | {v['median_vz']:+.2f} m/s |")
    lines += ["", "거리와 속도는 중앙값이며, 수직 속도가 음수면 책이 내려가던 상태다. 보유 상실에는 회차 종료 뒤 보유 조건이 깨진 경우도 들어 있다.", "",
              "중간 교란 원평가에서는 즉시 B에서만 성공한 9회 중 8회에 안정 인계가 없었다. 97프레임 요청 대각선에서는 즉시 B로도 성공이 없었고 신호 직전 책 수직 속도 중앙값이 음수였다. 충격 시점과 방향별로 신호가 생긴 사례가 달라지므로, 각 요인의 효과는 이 표에서 따로 확정할 수 없다.", "",
              "## 2. 대기 중 종료와 전환 후 실패", "",
              "| 표본과 대기 시간 | 전체 전환 전 종료 | 즉시 B만 성공 | 이 중 전환 전 종료 | 지연 후 B까지 전환 | 지연군 종료 상태 |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for label, v in data["delay"].items():
        lines.append(f"| {label} | {v['all_ended_early']}/{v['n']} | {v['d0_only']} | {v['d0_only_ended_early']} | "
                     f"{v['d0_only_switched']} | {named_counts(v['endings'])} |")
    lines += ["", "| 즉시 B만 성공한 표본 | 실제 추가 대기 중앙값 | B 전환 시 책 높이 차이 중앙값 | 대기 중 보유 상실 |",
              "| --- | ---: | ---: | ---: |"]
    for label, v in data["delay"].items():
        wait = f"{v['median_wait_steps']:g}스텝" if v["median_wait_steps"] is not None else "—"
        height = f"{v['median_height_delta_cm']:+.1f} cm" if v["median_height_delta_cm"] is not None else "—"
        lines.append(f"| {label} | {wait} | {height} | {v['d0_only_pre_switch_loss']} |")
    lines += ["", "높이 차이는 지연군에서 B를 시작할 때의 높이에서 즉시 B를 시작할 때의 높이를 뺀 값이다. 두 높이는 서로 다른 스텝에서 측정했다. 대기 중 보유 상실은 기존 판정이 전환 전에 확정된 횟수다.", "",
              "## 3. 거리 경보로 확보한 시간이 얼마나 됐나", "",
              "| 원본 Fix6에서 책을 놓치기 시작한 때와 새 전환의 간격 | 상태 일치 | 바닥 접촉 기존 → 경보 추가 | 최종 성공 기존 → 경보 추가 |",
              "| --- | ---: | ---: | ---: |"]
    for label, v in data["alarm"].items():
        lines.append(f"| {label} | {v['n']} | {v['D0']['floor']} → {v['alarm']['floor']} | {v['D0']['successes']} → {v['alarm']['successes']} |")
    lines += ["", "시간 차이는 새 행동을 쓰기 전의 원본 Fix6 기록으로 계산했다. 같은 B로 더 일찍 전환했을 때의 효과는 이 평가에서 확인하지 못했다.", "",
              "## 4. 대기만 성공하던 상태에서 결과가 바뀐 지점", "",
              "| 방식 | 새 난수에서 성공 여부가 바뀐 상태 | 성공 / 반복 24회 | 실패한 실행의 종료 상태 |",
              "| --- | ---: | ---: | --- |"]
    for arm, v in data["repeat"].items():
        lines.append(f"| {arm} | {v['varied']}/{v['states']} | {v['success']} | {named_counts(v['endings'])} |")
    lines += ["", "원래 5스텝 대기만 성공했던 8개 상태를 골라 본 반복이다. 신호 전 재생은 같았고, 두 방식 모두 같은 초기 상태 안에서 성공과 실패가 함께 나타났다. 상태별 선택의 전체 이득을 판단하려면 결과를 보지 않고 고른 새 상태에서도 비교해야 한다.", "", "[집계 수치](summary.json)"]
    path = out / "REPORT.tmp"
    path.write_text("\n".join(lines)+"\n")
    path.replace(out / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_OUT).resolve()
    moderate = Path(read_json(TRANSFER / "manifest.json")["transfer_design"]["source_run"])
    traces = Traces()
    data = dict(transfer=transfer_analysis(moderate, traces), delay=delay_analysis(traces),
                alarm=alarm_analysis(), repeat=repeat_analysis(traces))
    inputs = [folder / "episodes.csv" for folder in (moderate, TRANSFER, DELAY_OUT / "development", DEFAULT_CONFIRM_OUT / "main",
                                                      WARNING, REPLAY_OUT / "main")]
    inputs.extend(folder / "manifest.json" for folder in (TRANSFER, DELAY_OUT / "development", DEFAULT_CONFIRM_OUT / "main"))
    inputs.extend(BASE / "stage3_followup_v1" / name for name in ("manifest.json", "repeats.csv"))
    manifest = dict(inputs={**{str(path):checksum(path) for path in inputs}, **traces.inputs}, script_sha256=checksum(__file__))
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "manifest.json", manifest)
    atomic_json(out / "summary.json", data)
    write_report(out, data)
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
