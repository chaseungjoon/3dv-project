"""Measure whether saved Fix6 observations warn of an imminent loss of book hold."""
import argparse
from collections import Counter
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np

from confirm_config import DEFAULT_CONFIRM_OUT, HERE, REPO, atomic_json, checksum
from confirm_run import receipt
from delay_config import DEFAULT_SOURCE as DEFAULT_TRANSFER
from smoke_report import write_csv
from smoke_sim import first_event, load_trace
from timing_protocol import FULL_HORIZON, PUSH_STEPS, READY_STEPS, START_MAX
from timing_runner import read_completed
from protocol import START_FRAME
from recovery_trace_analysis import read_json

sys.path.append(str(HERE.parent / "recovery_separation"))
from separation_config import earlier_switches


DEFAULT_CHECK = DEFAULT_CONFIRM_OUT / "main"
DEFAULT_OUT = DEFAULT_CONFIRM_OUT.parent / "stage3_grip_warning_v1"
WINDOW = 30
HISTORY = 2
FPR_LIMIT = .10
MIN_LEAD = 2
WRIST_MIN_M = .20
FIRST_KEYS = ("book", "wrist_d", "alive", "reachable", "pulse_steps", "early_signals", "wait_steps")


def rule_candidates():
    distances = (None, .015, .025, .035)
    speeds = (None, .20, .35, .50, .75)
    return [dict(distance_m=d, descent_m_s=s) for d,s in product(distances, speeds) if d is not None or s is not None]


def get_inputs(path, is_development):
    plan_file = path / "manifest.json"
    plan = read_json(plan_file)
    if is_development:
        if plan["profile"] != "main" or "transfer_design" not in plan:
            raise ValueError("Select the complete original transfer evaluation for development.")
        results = read_completed(path, plan)
        if len(results) != len(plan["jobs"]):
            raise ValueError("Development source is incomplete.")
        batches = [result for result in results.values() if result["job"]["arm"] == "fix6"]
    else:
        if plan["profile"] != "confirm":
            raise ValueError("Select the held-out transfer confirmation as the comparison split.")
        batches = [receipt(path, job) for job in plan["jobs"] if job["arm"] == "F"]
        if any(result is None for result in batches):
            raise ValueError("Comparison source is incomplete.")
    return plan, batches


def source_rollouts(path, batches):
    for batch in batches:
        arrays = load_trace(path, batch)
        view = {key: arrays[key] for key in FIRST_KEYS}
        if view["alive"].shape != (FULL_HORIZON, batch["job"]["groups"]):
            raise ValueError("The saved source trace has an unexpected shape.")
        yield batch["job"]["seed"], view


def warning_masks(trace, desk_top, dt, rules):
    wrist = trace["wrist_d"]
    height = trace["book"][..., 2]
    held = (wrist <= .30) & (height >= desk_top + .05) & trace["alive"]
    obs = np.arange(HISTORY, min(len(wrist), START_MAX - START_FRAME + 1))
    action = obs + 1
    old = np.where(trace["early_signals"] >= 0, trace["early_signals"], trace["wait_steps"])
    pulse = trace["pulse_steps"]
    eligible = ((pulse >= 0) & (obs[:, None] - HISTORY >= pulse - 1)
                & ((old < 0) | (action[:, None] < old)) & trace["reachable"][obs] & held[obs])
    approach = (wrist[obs] >= WRIST_MIN_M) & (wrist[obs] > wrist[obs-1]) & (wrist[obs-1] > wrist[obs-2])
    falling = (height[obs] < height[obs-1]) & (height[obs-1] < height[obs-2])
    separation = wrist[obs]-wrist[obs-HISTORY]
    descent = (height[obs-HISTORY]-height[obs])/(dt*HISTORY)
    predictions = []
    for rule in rules:
        hit = np.zeros_like(eligible)
        if rule["distance_m"] is not None:
            hit |= approach & (separation >= rule["distance_m"])
        if rule["descent_m_s"] is not None:
            hit |= falling & (descent >= rule["descent_m_s"])
        hit &= eligible
        predictions.append(np.where(hit.any(axis=0), action[hit.argmax(axis=0)], -1))
    return predictions, held


def warning_rows(path, plan, batches, dt, rules, known_rule):
    rows = []
    unaffected = 0
    for seed, trace in source_rollouts(path, batches):
        warnings, held = warning_masks(trace, plan["geometry"]["desk_top"], dt, rules)
        original_actions, older = earlier_switches(trace, known_rule)
        for slot, recorded_pulse in enumerate(trace["pulse_steps"]):
            pulse = int(recorded_pulse)
            if pulse < 0:
                unaffected += 1
                continue
            if pulse < 1 or not held[pulse-1, slot]:
                raise ValueError(f"Book hold is missing before the scheduled force in {seed}:{slot:03}.")
            death = first_event(~trace["alive"][:, slot])
            end = FULL_HORIZON if death is None else death+1
            deadline = min(pulse+PUSH_STEPS+WINDOW, FULL_HORIZON)
            raw_held = ((trace["wrist_d"][:, slot] <= .30)
                        & (trace["book"][:, slot, 2] >= plan["geometry"]["desk_top"] + .05))
            interrupted = ~raw_held[pulse:end]
            loss = None
            if len(interrupted) >= READY_STEPS:
                start = first_event(np.lib.stride_tricks.sliding_window_view(interrupted, READY_STEPS).all(axis=-1))
                if start is not None and pulse+start < deadline:
                    loss = int(pulse+start)
            early = int(trace["early_signals"][slot])
            known = int(older[slot])
            candidate = [int(steps[slot]) for steps in warnings]
            if any(step >= original_actions[slot] for step in candidate if original_actions[slot] >= 0 and step >= 0):
                raise ValueError("A candidate used observations after an original policy decision.")
            rows.append(dict(episode_id=f"{seed}:{slot:03}", seed=seed, env=slot, pulse=int(pulse), loss=loss,
                             original_signal=None if early<0 else early, existing_decision=int(original_actions[slot]),
                             held_at_signal=None if early<0 else bool(held[early-1, slot]),
                             early_terminal_without_loss=loss is None and death is not None and death<deadline,
                             known_warning=None if known<0 else known, candidates=candidate))
    return rows, unaffected


def compare(rows, field):
    result = Counter(episodes=len(rows))
    leads = []
    for row in rows:
        loss, alarm = row["loss"], row[field]
        if loss is None:
            result["negative"] += 1
            result["false_alerts"] += alarm is not None
            continue
        result["positive"] += 1
        if alarm is not None:
            if alarm <= loss:
                leads.append(loss - alarm)
                for steps in (0, 1, 2, 5):
                    result[f"lead{steps}"] += loss-alarm>=steps
            else:
                result["late"] += 1
    summary = {key: result[key] for key in ("episodes", "positive", "negative", "false_alerts", "late", "lead0", "lead1", "lead2", "lead5")}
    summary["fpr"] = result["false_alerts"]/result["negative"] if result["negative"] else None
    summary["median_lead"] = float(np.median(leads)) if leads else None
    return summary


def choose(rows, rules):
    results = []
    for i, rule in enumerate(rules):
        scored = [dict(row, prediction=None if row["candidates"][i]<0 else row["candidates"][i]) for row in rows]
        results.append(dict(index=i, rule=rule, **compare(scored, "prediction")))
    compatible = [item for item in results if item["fpr"] is not None and item["fpr"]<=FPR_LIMIT]
    best = max(compatible, key=lambda item: (item[f"lead{MIN_LEAD}"], item["lead5"], -item["false_alerts"])) if compatible else None
    return best, results


def development_families(scored):
    families = {}
    for item in scored:
        rule = item["rule"]
        if rule["distance_m"] is None:
            label = "하강 속도"
        elif rule["descent_m_s"] is None:
            label = "손목·책 거리"
        else:
            label = "거리 또는 하강 속도"
        families.setdefault(label, []).append(item)
    return {name: dict(candidates=len(items), qualified=sum(item["fpr"]<=FPR_LIMIT for item in items),
                       min_fpr=min(item["fpr"] for item in items)) for name,items in families.items()}


def check_rows(rows, selected):
    for row in rows:
        step = -1 if selected is None else row["candidates"][selected["index"]]
        row["new_warning"] = None if step<0 else step
        for field, key in (("new_warning", "combined"), ("known_warning", "known_combined")):
            times = [time for time in (row[field], row["original_signal"]) if time is not None]
            row[key] = min(times) if times else None
    summary = {key: compare(rows, key) for key in ("original_signal", "known_warning", "known_combined", "new_warning", "combined")}
    signals = [row for row in rows if row["original_signal"] is not None]
    summary["signal_states"] = dict(total=len(signals), already_unheld=sum(not row["held_at_signal"] for row in signals),
                                   still_held=sum(row["held_at_signal"] for row in signals))
    summary["extra_before_original_decision"] = sum(row["new_warning"] is not None and row["existing_decision"]>=0 for row in rows)
    summary["extra_without_original_decision"] = sum(row["new_warning"] is not None and row["existing_decision"]<0 for row in rows)
    summary["early_terminal_without_loss"] = sum(row["early_terminal_without_loss"] for row in rows)
    for key in ("known_warning", "new_warning"):
        summary[key]["extra_lead2"] = sum(row[key] is not None and row["loss"] is not None and row["loss"]-row[key]>=MIN_LEAD
                                           and (row["original_signal"] is None or row["loss"]-row["original_signal"]<MIN_LEAD)
                                           for row in rows)
    return summary


def describe_rule(rule):
    if rule is None:
        return "개발의 오경보 기준을 통과한 후보가 없습니다."
    parts = []
    if rule["distance_m"] is not None:
        parts.append(f"손목·책 거리 {100*WRIST_MIN_M:g} cm 이상에서 직전 2스텝 동안 {100*rule['distance_m']:g} cm 이상 증가")
    if rule["descent_m_s"] is not None:
        parts.append(f"책이 직전 2스텝 동안 계속 하강하고 평균 속도가 {rule['descent_m_s']:g} m/s 이상")
    return " 또는 ".join(parts) + "."


def write_report(out, study):
    result = study["check"]
    old = result["original_signal"]
    states = result["signal_states"]
    lines = ["# 책 보유 상실을 미리 알 수 있는 시간", "",
             "기록된 Fix6 행동을 끝까지 적용한 궤적을 사용했습니다. 두 관측값을 계산할 때 현재와 이미 지나간 스텝만 썼습니다.", "",
             f"- 개발 시드 {study['development_seeds']}개에서 후보를 정했고 겹치지 않는 {study['check_seeds']}개 시드에서 검토했습니다.",
             f"- 비교 시드의 전체 {old['episodes']+study['check_without_pulse']}회 중 실제 충격이 가해진 {old['episodes']}회를 평가했습니다. "
             f"충격 도중과 끝난 뒤 {WINDOW}스텝 안의 첫 책 보유 상실은 {old['positive']}회였습니다.",
             f"- 책 보유 상실은 손목 30 cm·책상 위 5 cm 기준을 {READY_STEPS}스텝 연속 벗어난 구간의 첫 스텝입니다. "
             f"확정된 보유 상실 없이 먼저 종료된 회차는 {result['early_terminal_without_loss']}회입니다.",
             "- 경보가 뜬 관측 다음 스텝부터 행동을 바꿀 수 있다고 계산했습니다. 추가 후보는 현재 책 보유와 접근 조건을 충족하고, 기존 즉시 또는 안정 전환보다 먼저 행동할 수 있는 때만 셌습니다.",
             f"- 기존 불안정 신호 {states['total']}회 중 신호 직전 이미 책 보유 기준을 벗어난 경우는 {states['already_unheld']}회였고 "
             f"{states['still_held']}회는 기준을 충족했습니다.", "",
             "## 개발에서 정한 추가 후보", "", describe_rule(study["selected"]["rule"] if study["selected"] else None), "",
             f"기존 신호만 썼을 때의 오경보와 별도로, 추가 후보 자체의 오경보율 {FPR_LIMIT:.0%} 이하를 만족하는 후보 중 "
             f"보유 상실보다 {MIN_LEAD}스텝 이상 앞서 잡는 건수가 가장 많은 후보를 골랐습니다. "
             "오경보는 정해 둔 시간 범위에 책 보유 상실이 기록되지 않은 회차에서 나온 경보입니다.", "",
             "| 개발 후보 종류 | 오경보 기준을 통과한 후보 | 가장 낮은 오경보율 |", "| --- | ---: | ---: |"]
    for label, data in study["development_families"].items():
        lines.append(f"| {label} | {data['qualified']}/{data['candidates']} | {data['min_fpr']:.1%} |")
    lines += ["", "## 겹치지 않는 시드의 결과", "",
             f"| 경보 | 상실 2스텝 전까지 포착 / {old['positive']}회 | 상실 5스텝 전까지 포착 | 오경보 / 상실 미발생 {old['negative']}회 |",
             "| --- | ---: | ---: | ---: |"]
    labels = dict(original_signal="기존 불안정 신호", known_warning="이전 손목 거리 경보만", known_combined="기존 신호 + 이전 손목 거리 경보",
                  new_warning="이번 추가 후보만", combined="기존 신호 + 이번 후보")
    for key, label in labels.items():
        numbers = result[key]
        lines.append(f"| {label} | {numbers['lead2']} | {numbers['lead5']} | {numbers['false_alerts']} ({numbers['fpr']:.1%}) |")
    lines.extend(["", f"이번 후보를 더했을 때 기존 신호만으로는 2스텝 전에 못 잡았던 보유 상실을 "
                  f"{result['new_warning']['extra_lead2']}회 더 잡았습니다. 이 후보가 상실 시점까지 잡은 "
                  f"{result['new_warning']['lead0']}회 중 {result['new_warning']['lead0']-result['new_warning']['lead1']}회는 "
                  "보유 상실이 시작된 스텝에 처음 행동을 바꿀 수 있었습니다.", "",
                  "이 결과는 기록에서 경보를 낼 수 있는 시간을 측정한 것입니다. 실제로 경보에 맞춰 정책을 바꾼 뒤의 최종 성공률과 바닥 접촉은 별도 평가 항목입니다.", "",
                  "[회차별 경보와 보유 상실](episodes.csv) · [개발 후보별 집계](development_rules.csv) · [요약 JSON](summary.json)"])
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(out / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    dev_path = (caller / args.development if args.development else DEFAULT_TRANSFER).resolve()
    check_path = (caller / args.check if args.check else DEFAULT_CHECK).resolve()
    out = (caller / args.out if args.out else DEFAULT_OUT).resolve()
    dev_plan, dev_batches = get_inputs(dev_path, True)
    check_plan, check_batches = get_inputs(check_path, False)
    for key in ("checkpoint_sha256", "geometry", "train_seed"):
        if dev_plan[key] != check_plan[key]:
            raise ValueError(f"The assessment and development splits use different {key}.")
    if dev_plan["transfer_design"] != check_plan["design"]:
        raise ValueError("The assessment and development splits use different perturbations.")
    dev_seeds, check_seeds = ({batch["job"]["seed"] for batch in batches} for batches in (dev_batches, check_batches))
    if dev_seeds & check_seeds or min(len(dev_seeds),len(check_seeds))<2:
        raise ValueError("Independent development and comparison seeds are required.")
    dts = {batch["control_dt_s"] for batch in check_batches}
    if len(dts) != 1:
        raise ValueError("Control period changed across the comparison split.")
    dt = dts.pop()
    donor = Path(check_plan["checkpoints"]["terminal"]).parents[3].name
    old_file = REPO / "experiments/runs/fix6_recovery_separation" / donor / "v1/main/manifest.json"
    known_rule = read_json(old_file)["design"]["selected"]["rule"]
    rules = rule_candidates()
    dev, dev_skipped = warning_rows(dev_path, dev_plan, dev_batches, dt, rules, known_rule)
    selected, scored = choose(dev, rules)
    out.mkdir(parents=True, exist_ok=True)
    inputs = {str(folder / batch["trace"]): batch["trace_sha256"] for folder,batches in ((dev_path,dev_batches),(check_path,check_batches))
              for batch in batches}
    settings = dict(sources=inputs, script_sha256=checksum(__file__), control_dt_s=dt, horizon_after_force=WINDOW,
                    min_lead=MIN_LEAD, fpr_limit=FPR_LIMIT, development_seeds=sorted(dev_seeds), comparison_seeds=sorted(check_seeds),
                    previous_rule=known_rule, selected=selected)
    frozen = out / "manifest.json"
    if frozen.is_file():
        previous = read_json(frozen)
        if previous["sources"] != inputs:
            raise ValueError("Analysis source changed. Use a new --out.")
    atomic_json(frozen, settings)
    check, check_skipped = warning_rows(check_path, check_plan, check_batches, dt, rules, known_rule)
    study = dict(development=check_rows(dev, selected), check=check_rows(check, selected), selected=selected,
                 development_families=development_families(scored),
                 development_seeds=len(dev_seeds), check_seeds=len(check_seeds), development_without_pulse=dev_skipped,
                 check_without_pulse=check_skipped)
    write_csv(out / "episodes.csv", [dict({k:v for k,v in row.items() if k!="candidates"}, split=split)
                                      for split, rows in (("development", dev), ("comparison", check)) for row in rows], [])
    write_csv(out / "development_rules.csv", [dict({k:v for k,v in item.items() if k!="rule"}, **item["rule"]) for item in scored], [])
    atomic_json(out / "summary.json", study)
    write_report(out, study)
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
