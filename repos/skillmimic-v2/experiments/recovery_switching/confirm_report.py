"""Summarize a single prespecified paired comparison using seed-level resampling."""
from collections import Counter, defaultdict

import numpy as np

from confirm_config import ARMS, PRIMARY_ARMS, atomic_json
from smoke_report import write_csv


def summarize(pairs, protocol):
    by_seed = defaultdict(list)
    for pair in pairs:
        by_seed[pair["F"]["seed"]].append(pair)
    if not pairs:
        return None
    buckets = []
    for group in by_seed.values():
        immediate, delay = ([pair[arm]["terminal_success"] for pair in group] for arm in PRIMARY_ARMS)
        counts = Counter(zip(immediate, delay))
        buckets.append([len(group), counts[True, False], counts[False, True], counts[True, True], counts[False, False]])
    totals = np.array(buckets)
    n, immediate_only, delay_only, both, neither = map(int, totals.sum(axis=0))
    rates = dict(D0=(immediate_only+both)/n, D5=(delay_only+both)/n,
                 difference=(immediate_only-delay_only)/n, delay_only=delay_only/n)
    intervals = dict.fromkeys(rates)
    if len(buckets) >= 2:
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        draws = rng.integers(len(buckets), size=(protocol["bootstrap_draws"], len(buckets)))
        bn, bi, bd, bb, _ = totals[draws].sum(axis=1).T
        estimates = ((bi+bb)/bn, (bd+bb)/bn, (bi-bd)/bn, bd/bn)
        intervals = {key: list(map(float, np.quantile(values, [.025, .975]))) for key, values in zip(rates, estimates)}
    episodes = {arm: [pair[arm] for pair in pairs] for arm in ARMS}
    events = {arm: {field: sum(row[field] is not None for row in rows)
                    for field in ("first_grip_loss_step", "first_floor_step", "first_fall_step", "handoff_step")}
              for arm, rows in episodes.items()}
    return dict(n=n, seeds=len(buckets), counts=dict(D0_only=immediate_only, D5_only=delay_only, both=both, neither=neither),
                rates=rates, intervals=intervals, events=events,
                failed_before_switch={arm: sum(row["failed_before_switch"] for row in rows) for arm, rows in episodes.items()})


def collect(plan, completed):
    grouped = defaultdict(dict)
    rows = []
    for job in plan["jobs"]:
        receipt = completed.get(job["name"])
        if receipt is None:
            continue
        for row in receipt["rows"]:
            group = grouped[row["episode_id"]]
            if row["arm"] in group:
                raise ValueError(f"Duplicate episode/arm: {row['episode_id']} {row['arm']}.")
            group[row["arm"]] = row
            rows.append(dict(row, receipt=receipt["job"]["name"]))
    complete = [group for group in grouped.values() if set(group) == set(ARMS)]
    signals = [group for group in complete if group["F"]["decision_kind"] == "signal"]
    matched = [group for group in signals if all(group[arm]["matched_at_decision"] for arm in PRIMARY_ARMS)]
    return rows, complete, signals, matched


def video_plan(matched, completed):
    categories = ((True, False), (False, True), (True, True), (False, False))
    ordered = sorted(matched, key=lambda pair: (pair["F"]["seed"], pair["F"]["env"]))
    selections = [pair for kind in categories if (pair := next((pair for pair in ordered if tuple(
        pair[arm]["terminal_success"] for arm in PRIMARY_ARMS) == kind), None)) is not None][:2]
    plan = {}
    for pair in selections:
        for arm in PRIMARY_ARMS:
            row = pair[arm]
            name = f"seed_{row['seed']}_{arm}"
            spec = plan.setdefault(f"video_{name}", dict(receipt=completed[name]["job"]["name"], slots=[]))
            spec["slots"].append(row["env"])
    return plan


def percent(value):
    return f"{value:.1%}"


def interval(values, scale):
    return "—" if values is None else f"{100*values[0]:+.1f}~{100*values[1]:+.1f}{scale}"


def plot(out, primary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    rates = [primary["rates"][arm]*100 for arm in PRIMARY_ARMS]
    for step, rate, arm in zip((0, 5), rates, PRIMARY_ARMS):
        low, high = primary["intervals"][arm]
        ax.vlines(step, 100*low, 100*high, color="#1b5377", linewidth=2)
        ax.plot(step, rate, "o", color="#1b5377", markersize=8)
    ax.set(xlim=(-1, 6), ylim=(0, None), xticks=(0, 5), xlabel="Delay after signal (control steps)",
           ylabel="Terminal success (%)", title=f"Matched signal episodes (n = {primary['n']})")
    ax.grid(axis="y", alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)
    temp = out / "success_rates.tmp.png"
    fig.savefig(temp, dpi=160)
    plt.close(fig)
    temp.replace(out / "success_rates.png")


def write_report(out, plan, completed, clips=()):
    protocol = plan["protocol"]
    rows, complete, signals, matched = collect(plan, completed)
    done = len(completed) == len(plan["jobs"])
    if done and len(complete) != protocol["starts"]:
        raise ValueError("Complete arms are missing or duplicated.")
    dt_values = {value["control_dt_s"] for value in completed.values()}
    if len(dt_values) > 1:
        raise ValueError("Control timestep differs across arms.")
    dt = next(iter(dt_values), None)
    primary = summarize(matched, protocol)
    all_starts = summarize(complete, protocol)
    missing = len(signals) - len(matched)
    bounds = None
    if signals and missing:
        net = primary["rates"]["difference"]*len(matched) if primary else 0
        bounds = [(net-missing)/len(signals), (net+missing)/len(signals)]
    sample_limited = primary is None or primary["seeds"] < 16
    status = "평가 진행 중" if not done else "소규모 검증 완료"
    if done and plan["profile"] == "confirm":
        if missing or sample_limited:
            status = "재생 일치 또는 표본 조건 미충족"
        else:
            low, high = primary["intervals"]["difference"]
            status = ("즉시 B가 더 많이 성공" if low > 0 else
                      "5스텝 대기가 더 많이 성공" if high < 0 else "성공률 차이는 불확실")
    summary = dict(completed_batches=len(completed), total_batches=len(plan["jobs"]), done=done,
                   signals=len(signals), missing=missing, bounds=bounds, control_dt_s=dt,
                   primary=primary, all_starts=all_starts, status=status, videos=list(clips))
    write_csv(out / "episodes.csv", rows, ["episode_id", "arm", "terminal_success"])
    write_csv(out / "branches.csv", [row for row in rows if row["arm"] in PRIMARY_ARMS], ["episode_id", "arm"])
    checks = [{key: value for key, value in row.items() if key.startswith(("initial_", "early_"))
               or key in {"episode_id", "arm", "decision_kind", "matched_at_decision", "match_reasons",
                          "first_prefix_difference_step", "receipt"}} for row in rows if row["arm"] in PRIMARY_ARMS]
    write_csv(out / "state_match.csv", checks, ["episode_id", "arm", "matched_at_decision"])
    seeds = defaultdict(list)
    for pair in matched:
        seeds[pair["F"]["seed"]].append(pair)
    per_seed = []
    for seed, pairs in sorted(seeds.items()):
        values = summarize(pairs, protocol)
        per_seed.append(dict(seed=seed, n=values["n"], **values["counts"]))
    write_csv(out / "per_seed.csv", per_seed, ["seed", "n"])

    lines = ["# 단계 2 전환 지연 · 새 회차 평가", "", f"**{status}**", "",
             f"- 완료 배치 {len(completed)}/{len(plan['jobs'])}, 짝지은 시작 상태 {len(complete)}/{protocol['starts']}개.",
             f"- 공통 신호 {len(signals)}회 중 상태 일치 {len(matched)}회. 확인 후 남은 불일치 {missing}회.",
             "- 기존 책 놓기 시연과 같은 두 정책으로, 개발에 쓰지 않은 평가 시드의 새 회차를 기록했습니다."]
    if dt:
        lines.append(f"- 제어 주기 {dt:.4f}초, 5스텝 대기 {5*dt:.3f}초.")
    power = protocol["power"]
    lines.append(f"- 개발 신호 {power['development_pairs']}회에서 추정한 검정력은 {percent(power['projection'])}였습니다. "
                 f"고정한 24개 시드에서 개발 때의 차이 {100*power['d0_minus_d5']:.2f}%p가 유지된다고 가정했습니다.")
    if bounds:
        lines.append(f"- 불일치 결과를 가장 유리하거나 불리하게 가정한 전체 신호 성공률 차이는 {interval(bounds, '%p')}입니다.")
    for title, values in (("주 비교 · 상태가 일치한 신호 사례", primary), ("전체 시작 상태", all_starts)):
        if values is None:
            continue
        n = values["n"]
        counts = values["counts"]
        lines.extend(["", f"## {title}", "", f"{n}개 사례, 시드 {values['seeds']}개.", "",
                      "| 방식 | 최종 성공 | 95% 신뢰구간 | 책 놓침 | 바닥 접촉 | 낙상 | 전환 전 종료 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for arm in PRIMARY_ARMS:
            rate = values['rates'][arm]
            e = values["events"][arm]
            lines.append(f"| {arm} | {round(n*rate)}/{n} ({percent(rate)}) | {interval(values['intervals'][arm], '%')} | "
                         f"{e['first_grip_loss_step']} | {e['first_floor_step']} | {e['first_fall_step']} | "
                         f"{values['failed_before_switch'][arm]} |")
        lines += ["", f"- 즉시 B − 5스텝 대기의 성공률 차이 {100*values['rates']['difference']:+.2f}%p "
                  f"(95% 신뢰구간 {interval(values['intervals']['difference'], '%p')}).",
                  f"- 즉시 B만 성공 {counts['D0_only']}회, 5스텝 대기만 성공 {counts['D5_only']}회, "
                  f"둘 다 성공 {counts['both']}회, 둘 다 실패 {counts['neither']}회."]
    if done and primary and primary["intervals"]["D0"]:
        plot(out, primary)
        lines += ["", "[최종 성공률 그림](success_rates.png)", "",
                  "## 단계 3 검토", "",
                  f"즉시 B가 실패하고 5스텝 대기만 성공한 비율은 {percent(primary['rates']['delay_only'])} "
                  f"(95% 신뢰구간 {interval(primary['intervals']['delay_only'], '%')})였습니다. "
                  "이는 두 결과를 모두 알고 고를 때 얻을 수 있는 최대 관측 이득입니다."]
    if clips:
        lines += ["", "## 대표 영상", "", "같은 슬롯에서 해당 평가의 저장 행동과 힘을 적용했습니다."]
        for clip in clips:
            event = "전환·성공·바닥 접촉·낙상 시점 일치" if clip["events_match"] else "기록한 사건 시점에 차이가 있음"
            lines.append(f"- {clip['episode_id']} {clip['arm']}, {event}. [{clip['arm']} 영상]({clip['path']})")
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(out / "REPORT.md")
    atomic_json(out / "summary.json", summary)
    return summary
