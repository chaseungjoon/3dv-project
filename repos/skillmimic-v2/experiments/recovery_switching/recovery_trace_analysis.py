"""Align the stored D0 and R5 trajectories for the paired outcomes that changed."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from confirm_config import atomic_json, checksum
from confirm_report import collect
from confirm_run import collect_batches, receipt
from followup_report import CATEGORIES, classify
from recovery_pilot_run import DEFAULT_OUT
from smoke_report import write_csv
from timing_sim import goal_masks


DEFAULT_SOURCE = DEFAULT_OUT / "main"
WINDOW = 60
CHECKPOINTS = (0, 5, 10, 15, 30, 60)
CHANNELS = ("book", "rot", "wrist_d", "alive")
LIMITS_CM = {"wrist": 3.5, "height": 5.0}
SUSTAINED = 3
WINNERS = ("R5", "D0")


def read_json(path):
    return json.loads(path.read_text())


def load_cohort(source):
    plan_path = source / "manifest.json"
    plan = read_json(plan_path)
    summary = read_json(source / "summary.json")
    if plan["profile"] != "pilot" or not summary["done"]:
        raise ValueError("Select the completed 5-step recovery pilot.")
    base_path = Path(plan["source"])
    if checksum(base_path / "manifest.json") != plan["source_manifest_sha256"]:
        raise ValueError("Confirmation source manifest changed.")
    base_plan = read_json(base_path / "manifest.json")
    base = {}
    collect_batches(base_path, base_plan, base, execute=False)
    frozen = {entry["job"]["name"]: checksum(base_path / f"{entry['job']['name']}.json") for entry in base.values()}
    if frozen != plan["source_receipts"]:
        raise ValueError("Confirmation source receipts changed.")
    _, _, _, eligible = collect(base_plan, base)
    ids = set(plan["eligible_signal_ids"])
    if ids != {pair["F"]["episode_id"] for pair in eligible}:
        raise ValueError("Confirmed signal cohort differs from the pilot.")

    def mismatch_count(result):
        return sum(row["episode_id"] in ids and not row["matched_at_decision"] for row in result["rows"])

    recovery = {}
    for job in plan["jobs"]:
        original = base[f"seed_{job['seed']}_F"]
        result = receipt(source, job, original)
        if result is None:
            raise ValueError(f"Missing pilot result {job['name']}.")
        if mismatch_count(result):
            retry = receipt(source, dict(job, name=job["name"]+"_retry"), original)
            if retry is not None and mismatch_count(retry) < mismatch_count(result):
                result = retry
        recovery[job["seed"]] = result

    cohort = []
    for pair in eligible:
        seed, slot = pair["F"]["seed"], pair["F"]["env"]
        r5 = recovery[seed]["rows"][slot]
        d0 = pair["D0"]
        if d0["episode_id"] != r5["episode_id"]:
            raise ValueError("Recovery slot does not match the original case.")
        if not r5["matched_at_decision"]:
            continue
        winner = None
        if d0["terminal_success"] != r5["terminal_success"]:
            winner = "R5" if r5["terminal_success"] else "D0"
        cohort.append(dict(episode_id=r5["episode_id"], signal=pair["F"]["first_unstable_step"], seed=seed, slot=slot,
                           winner=winner, D0=d0, R5=r5,
                           traces={"D0": (base_path, base[f"seed_{seed}_D0"]), "R5": (source, recovery[seed])}))
    observed = Counter(pair["winner"] for pair in cohort)
    reported = summary["main"]["contrasts"]["D0"]["terminal_success"]
    if len(cohort) != summary["main"]["n"] or (observed["R5"], observed["D0"]) != (reported["gained"], reported["lost"]):
        raise ValueError("The selected episodes do not reproduce the pilot summary.")
    return plan, cohort


def load_pairs(source):
    plan, cohort = load_cohort(source)
    selected = [pair for pair in cohort if pair["winner"] is not None]
    dts = {pair["traces"][arm][1]["control_dt_s"] for pair in selected for arm in WINNERS}
    if len(dts) != 1:
        raise ValueError("Selected control intervals differ.")
    manifest = dict(source=str(source), source_manifest_sha256=checksum(source / "manifest.json"), matched_signals=len(cohort),
                    control_dt_s=dts.pop(), window_steps=WINDOW, observation_steps=CHECKPOINTS, sustained_steps=SUSTAINED,
                    descriptive_thresholds_cm=LIMITS_CM, script_sha256=checksum(__file__),
                    cases=[dict(episode_id=pair["episode_id"], winner=pair["winner"], traces={
                        arm: dict(path=str(pair["traces"][arm][0] / pair["traces"][arm][1]["trace"]),
                                  sha256=pair["traces"][arm][1]["trace_sha256"]) for arm in WINNERS}) for pair in selected])
    return manifest, plan["geometry"], selected


def first_separation(values, limit):
    above = np.lib.stride_tricks.sliding_window_view(values >= limit, SUSTAINED).all(axis=-1)
    below = np.lib.stride_tricks.sliding_window_view(values <= -limit, SUSTAINED).all(axis=-1)
    matches = np.flatnonzero(above | below)
    return int(matches[0]) if matches.size else None


def goal_streak(goal):
    transitions = np.flatnonzero(np.diff(np.r_[False, goal, False]))
    if not transitions.size:
        return None, 0
    starts, ends = transitions[::2], transitions[1::2]
    return int(starts[0]), int((ends-starts).max())


def paired_trajectory(pair, geometry, cache):
    signal, slot = pair["signal"], pair["slot"]
    info = dict(episode_id=pair["episode_id"], winner=pair["winner"], signal=signal)
    series = {}
    for arm in WINNERS:
        directory, result = pair["traces"][arm]
        path = directory / result["trace"]
        if path not in cache:
            with np.load(path, allow_pickle=False) as saved:
                cache[path] = {key: saved[key] for key in CHANNELS}
        arrays = cache[path]
        row = pair[arm]
        if row["first_unstable_step"] != signal or signal + WINDOW > len(arrays["alive"]):
            raise ValueError(f"Signal alignment is invalid for {pair['episode_id']} {arm}.")
        book, rotation, wrist_distance, alive = (arrays[key][signal-1:, slot] for key in CHANNELS)
        wrist = np.where(alive, 100*wrist_distance, np.nan)
        height = np.where(alive, 100*book[:, 2], np.nan)
        series[arm] = dict(wrist=wrist, height=height)
        goal, _, _ = goal_masks(book[1:], rotation[1:], wrist_distance[1:], alive[1:], geometry)
        start, length = goal_streak(goal)
        info[f"{arm}_first_goal_after_signal"] = None if start is None else start+1
        info[f"{arm}_longest_goal_hold_steps"] = length
        for label, field in (("grip_loss", "first_grip_loss_step"), ("floor", "first_floor_step"),
                             ("fall", "first_fall_step"), ("success", "success_step")):
            step = row[field]
            info[f"{arm}_{label}_after_signal"] = None if step is None else step-signal+1
        if arm != info["winner"]:
            info["loser_category"] = classify(arrays, row, geometry)["category"]
    delta = {key: series["R5"][key] - series["D0"][key] for key in LIMITS_CM}
    for key, values in delta.items():
        info[f"first_{key}_difference_step"] = first_separation(values, LIMITS_CM[key])
    samples = []
    for step in range(WINDOW+1):
        row = dict(episode_id=info["episode_id"], winner=info["winner"], steps_after_signal=step)
        for arm, channels in series.items():
            for key, values in channels.items():
                row[f"{arm}_{key}_cm"] = float(values[step]) if np.isfinite(values[step]) else None
        for key, values in delta.items():
            row[f"delta_{key}_cm"] = float(values[step]) if np.isfinite(values[step]) else None
        samples.append(row)
    return info, samples


def median(values):
    items = [value for value in values if value is not None]
    return float(np.median(items)) if items else None


def summarize(cases, samples):
    by_winner = {}
    for arm in WINNERS:
        group = [row for row in cases if row["winner"] == arm]
        rows = [row for row in samples if row["winner"] == arm]
        result = dict(n=len(group), loser_causes=dict(Counter(row["loser_category"] for row in group)))
        result["separation"] = {}
        for key in LIMITS_CM:
            steps = [e[f"first_{key}_difference_step"] for e in group if e[f"first_{key}_difference_step"] is not None]
            result["separation"][key] = dict(n=len(steps), median=median(steps), within_window=sum(step<=WINDOW for step in steps))
        loser = "D0" if arm == "R5" else "R5"
        result["loser_short_hold_lengths"] = sorted(row[f"{loser}_longest_goal_hold_steps"] for row in group
                                                    if row["loser_category"] == "short_hold")
        result["observations"] = {}
        for step in CHECKPOINTS:
            paired = [row for row in rows if row["steps_after_signal"] == step and row["delta_wrist_cm"] is not None]
            result["observations"][str(step)] = dict(n=len(paired), **{key: median(row[f"delta_{key}_cm"] for row in paired)
                                                                       for key in LIMITS_CM})
        result["events"] = {}
        for method in WINNERS:
            result["events"][method] = {event: dict(n=sum(row[f"{method}_{event}_after_signal"] is not None for row in group),
                                                    median=median(row[f"{method}_{event}_after_signal"] for row in group))
                                        for event in ("grip_loss", "floor", "fall", "success")}
        by_winner[arm] = result
    return by_winner


def plot(out, samples, dt):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True, sharey="row", layout="constrained")
    grouped = defaultdict(list)
    for row in samples:
        grouped[row["winner"], row["steps_after_signal"]].append(row)
    palette = ("#20658b", "#9c5525")
    for column, (winner, color) in enumerate(zip(WINNERS, palette)):
        axes[0, column].set_title(f"{winner}-only successes (n = {len(grouped[winner, 0])})")
        for index, (key, y_label) in enumerate((("wrist", "Wrist distance (cm)"), ("height", "Book height (cm)"))):
            ax = axes[index, column]
            xs = np.arange(WINDOW+1)*dt
            stats = []
            for step in range(WINDOW+1):
                values = [row[f"delta_{key}_cm"] for row in grouped[winner, step] if row[f"delta_{key}_cm"] is not None]
                stats.append(np.percentile(values, [25, 50, 75]) if values else [np.nan]*3)
            low, mid, high = np.array(stats).T
            ax.plot(xs, mid, color=color, linewidth=1.8)
            ax.fill_between(xs, low, high, color=color, alpha=.16)
            ax.axhline(0, color="#555555", linewidth=.9)
            ax.axvline(5*dt, color="#777777", linestyle=":", linewidth=1)
            if column == 0:
                ax.set_ylabel(y_label)
            ax.grid(axis="y", alpha=.2)
        axes[1, column].set_xlabel("Seconds after common signal")
    fig.suptitle("Paired R5 minus D0 trajectories")
    temp = out / "trajectory_differences.tmp.png"
    fig.savefig(temp, dpi=150)
    plt.close(fig)
    temp.replace(out / "trajectory_differences.png")


def fmt(value, signed=False):
    if value is None:
        return "—"
    if signed:
        return "0.0" if round(value, 1) == 0 else f"{value:+.1f}"
    return f"{value:g}"


def write_report(out, manifest, by_winner, cases):
    lines = ["# 5스텝 복구에서 성패가 갈린 17회", "",
             f"이전 평가에서 세 방식의 상태가 일치한 {manifest['matched_signals']}회 중 즉시 B(D0)와 "
             f"5스텝 복구 후 B(R5)의 최종 성공 여부가 갈린 {len(cases)}회의 저장 궤적을 비교했습니다.", "",
             "- 0스텝은 공통 신호가 들어온 직후 첫 행동을 적용하기 전입니다. 5스텝은 복구 동작이 끝나고 B가 다음 행동을 내기 직전입니다.",
             "- 거리와 높이 차이는 R5에서 D0를 뺀 값입니다. 두 회차가 모두 살아 있는 시점만 포함합니다. "
             "그림의 실선은 중앙값이고, 띠는 가운데 50%입니다.",
             "- 첫 뚜렷한 차이는 손목·책 거리 3.5 cm 또는 책 높이 5 cm 이상이 같은 방향으로 3스텝 연속 이어진 첫 시점입니다. "
             "이 기준은 궤적 차이를 요약하는 용도입니다.", ""]
    for winner in WINNERS:
        group = by_winner[winner]
        loser = "D0" if winner == "R5" else "R5"
        lines.extend([f"## {winner}만 성공한 {group['n']}회", "",
                      "| 신호 후 스텝 | 두 방식 모두 진행 중 | 손목·책 거리 차이 (cm) | 책 높이 차이 (cm) |",
                      "| --- | ---: | ---: | ---: |"])
        for step, info in group["observations"].items():
            lines.append(f"| {step} | {info['n']} | {fmt(info['wrist'], True)} | {fmt(info['height'], True)} |")
        lines.extend(["", "| 첫 사건 | D0 발생 횟수 / 중앙 스텝 | R5 발생 횟수 / 중앙 스텝 |",
                      "| --- | ---: | ---: |"])
        for key, label in (("grip_loss", "책 보유 기준 3스텝 연속 미달"), ("floor", "바닥 접촉"),
                           ("fall", "낙상"), ("success", "최종 성공")):
            values = [group["events"][arm][key] for arm in ("D0", "R5")]
            lines.append(f"| {label} | {values[0]['n']} / {fmt(values[0]['median'])} | {values[1]['n']} / {fmt(values[1]['median'])} |")
        wrist, height = (group["separation"][key] for key in LIMITS_CM)
        lines += ["", "| 첫 뚜렷한 차이 | 60스텝 이내 | 두 방식이 모두 진행 중일 때 전체 | 발생 스텝 중앙값 |",
                  "| --- | ---: | ---: | ---: |"]
        for label, item in (("손목·책 거리", wrist), ("책 높이", height)):
            lines.append(f"| {label} | {item['within_window']} | {item['n']} | {fmt(item['median'])} |")
        endings = ", ".join(f"{CATEGORIES[key]} {count}회" for key, count in sorted(group["loser_causes"].items(),
                                                                                         key=lambda item: (-item[1], item[0])))
        short = ", ".join(str(steps) for steps in group["loser_short_hold_lengths"])
        lines.extend(["", f"- 실패한 {loser}의 종료 상태는 {endings}였습니다."])
        if short:
            lines.append(f"- 목표 자세를 맞췄다가 놓친 회차의 최장 연속 유지 길이는 {short}스텝이었습니다.")
        lines.append("")
    lines.extend(["이미 성패가 갈린 회차를 골라 본 결과입니다. 새 회차의 성공을 예측할 규칙을 고르려면 별도 표본에서 확인해야 합니다.",
                  "", "[궤적 차이 그림](trajectory_differences.png) · [회차별 사건](case_events.csv) · [스텝별 거리와 높이](paired_samples.csv)"])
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
    out = (caller / args.out if args.out else source / "trace_analysis").resolve()
    manifest, geometry, pairs = load_pairs(source)
    cache, cases, samples = {}, [], []
    for pair in pairs:
        info, trajectory = paired_trajectory(pair, geometry, cache)
        cases.append(info)
        samples.extend(trajectory)
    out.mkdir(parents=True, exist_ok=True)
    existing = out / "manifest.json"
    # A rerun produces the same files from verified inputs, including when a report was interrupted.
    manifest["observation_steps"] = list(manifest["observation_steps"])
    if existing.is_file():
        prior = read_json(existing)
        if any(prior[key] != manifest[key] for key in ("source", "source_manifest_sha256", "cases")):
            raise ValueError("Analysis source changed. Use a new --out.")
    atomic_json(existing, manifest)
    by_winner = summarize(cases, samples)
    write_csv(out / "case_events.csv", cases, ["episode_id", "winner"])
    write_csv(out / "paired_samples.csv", samples, ["episode_id", "steps_after_signal"])
    atomic_json(out / "summary.json", dict(n=len(cases), by_winner=by_winner))
    plot(out, samples, manifest["control_dt_s"])
    write_report(out, manifest, by_winner, cases)
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
