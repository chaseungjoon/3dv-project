"""Report paired terminal outcomes and uncertainty across independent simulation seeds."""
from collections import defaultdict
import csv
from statistics import median

import numpy as np

from transfer_config import ARMS, MIN_SIGNAL_SEEDS, atomic_json
from moderate_config import MAX_HARM, MIN_GAIN, MIN_MATCH, MIN_TEST_EACH, MIN_TEST_SIGNAL
from protocol import START_FRAME
from timing_report import paired_rows


COHORTS = {
    "anchor": "기존 시점·기존 방향",
    "new_timing": "새 시점·기존 방향",
    "new_heading": "기존 시점·새 방향",
    "both_new": "새 시점·새 방향",
}


def condition(row, design):
    heading = (round(row["direction_deg"] / design["heading_shift"]) * design["heading_shift"]) % 360
    new_heading = heading not in design["headings"][:4]
    new_timing = row["requested_pulse_frame"] != design["anchor_frame"]
    cohort = {(False, False): "anchor", (True, False): "new_timing",
               (False, True): "new_heading", (True, True): "both_new" }[new_timing, new_heading]
    return cohort, heading


def effect(pairs, left, right, metric="terminal_success"):
    if not pairs:
        return None
    delta_by_seed = defaultdict(list)
    for row in pairs:
        delta_by_seed[row["fix6"]["seed"]].append(int(row[right][metric]) - int(row[left][metric]))
    buckets = list(delta_by_seed.values())
    totals = np.asarray([sum(items) for items in buckets])
    counts = np.asarray([len(items) for items in buckets])
    lower = upper = None
    if len(buckets) >= 2:
        rng = np.random.default_rng(812)
        draws = rng.integers(len(buckets), size=(10000, len(buckets)))
        estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
        lower, upper = map(float, np.quantile(estimates, [0.025, 0.975]))
    return dict(delta=float(totals.sum()/counts.sum()), low=lower, high=upper, seeds=len(buckets),
                gained=sum(delta > 0 for items in buckets for delta in items),
                lost=sum(delta < 0 for items in buckets for delta in items))


def describe(pairs):
    base = [row["fix6"] for row in pairs]
    applied = [row for row in base if row["impulse_step"] is not None]
    signaled = [row for row in pairs if row["fix6"]["first_unstable_step"] is not None]
    eligible = [row for row in pairs if row["fix6"]["first_unstable_step"] is not None or row["fix6"]["wait_step"] is not None]
    matched = [row for row in eligible if all(row[arm]["matched_at_decision"] for arm in ARMS[1:])]
    primary = [row for row in matched if row["fix6"]["first_unstable_step"] is not None]
    regain = sum(row["fix6"]["stable_within_60"] for row in primary)
    frames = [START_FRAME + row["impulse_step"] for row in applied]
    return dict(
        n=len(base), applied=len(applied), eligible=len(eligible), matched=len(matched),
        signals=len(signaled), matched_signals=len(primary), regained=regain, not_regained=len(primary)-regain,
        actual_frames=[min(frames), median(frames), max(frames)] if frames else None,
        success_all={arm: sum(row[arm]["terminal_success"] for row in pairs) for arm in ARMS},
        success_signaled={arm: sum(row[arm]["terminal_success"] for row in primary) for arm in ARMS},
        primary=effect(primary, "wait", "early"),
        early_vs_fix6_signaled=effect(primary, "fix6", "early"),
        early_vs_wait_all=effect(pairs, "wait", "early"),
        sham_vs_fix6_all=effect(pairs, "fix6", "sham"),
        sham_vs_fix6_signaled=effect(primary, "fix6", "sham"),
        guardrails={left: {metric: effect(pairs, left, "early", metric)
                           for metric in ("terminal_success", "hard_within_60_after_push", "hit_floor", "fell")}
                    for left in ("fix6", "wait")},
    )


def decide(plan, complete, primary, overall):
    if not complete:
        return "평가 진행 중"
    if plan["profile"] == "smoke":
        return "축소 실행 완료"
    estimated = primary["primary"]
    if (primary["matched_signals"] < MIN_TEST_SIGNAL or estimated["seeds"] < MIN_SIGNAL_SEEDS
            or min(primary["regained"], primary["not_regained"]) < MIN_TEST_EACH):
        return "새 시점·새 방향에서 회복과 실패를 비교할 사례 부족"
    for group in (primary, overall):
        if (min(group["matched"]/group["eligible"], group["matched_signals"]/group["signals"]) < MIN_MATCH
                or max(abs(group[key]["delta"]) for key in ("sham_vs_fix6_all", "sham_vs_fix6_signaled")) > MAX_HARM):
            return "재생 일치율 또는 sham 대조 기준 미달"
        for metrics in group["guardrails"].values():
            if max(-metrics["terminal_success"]["delta"], *(metrics[key]["delta"]
                   for key in ("hard_within_60_after_push", "hit_floor", "fell"))) > MAX_HARM:
                return "새 조건 또는 전체 평가에서 즉시 B의 손실 기준 초과"
    if estimated["delta"] >= MIN_GAIN and estimated["low"] > 0 and primary["early_vs_fix6_signaled"]["low"] > 0:
        return "새 교란 시점과 방향에서도 즉시 B의 배치 개선 재현"
    if estimated["high"] < MIN_GAIN:
        return "새 교란 시점과 방향에서 개선 폭이 목표보다 작음"
    return "새 교란 시점과 방향에서 즉시 B의 효과가 불확실함"


def interval(result):
    if result is None:
        return "—"
    delta = f"{result['delta']*100:+.1f}%p"
    if result["low"] is not None:
        delta += f" [{result['low']*100:+.1f}, {result['high']*100:+.1f}]"
    return delta


def write_report(out, plan, completed):
    design = plan["transfer_design"]
    arms = paired_rows(plan, completed)
    pairs = [dict(zip(ARMS, rows)) for rows in zip(*(arms[arm] for arm in ARMS))]
    cohorts = {key: [] for key in COHORTS}
    requested_frames = sorted([design["anchor_frame"], *design["new_frames"]])
    families = ("original", "diagonal")
    frames = {(frame, family): [] for frame in requested_frames for family in families}
    headings = {heading: [] for heading in sorted(design["headings"])}
    for row in pairs:
        base = row["fix6"]
        cohort, heading = condition(base, design)
        cohorts[cohort].append(row)
        family = "diagonal" if cohort in ("new_heading", "both_new") else "original"
        frames[base["requested_pulse_frame"], family].append(row)
        headings[heading].append(row)
    stats = {key: describe(data) for key, data in cohorts.items()}
    by_timing_and_direction = {frame: {family: describe(frames[frame, family]) for family in families}
                               for frame in requested_frames}
    by_heading = {key: describe(data) for key, data in headings.items()}
    all_stats = describe(pairs)
    primary = stats["both_new"]
    done, total = len(completed), len(plan["jobs"])
    verdict = decide(plan, done == total, primary, all_stats)
    atomic_json(out / "summary.json", dict(verdict=verdict, stages_done=done, stages_total=total,
                design=design, primary_cohort="both_new", overall=all_stats, cohorts=stats,
                by_timing_and_direction=by_timing_and_direction,
                by_heading=by_heading, stage_seconds={name: item["elapsed_seconds"] for name, item in completed.items()}))
    lines = ["# 새로운 교란 조건에서 B 인계 재검증", "", f"**{verdict}**", "",
             f"완료 배치 {done}/{total}. PPO 업데이트 0회. 기존 책 놓기 시연과 두 체크포인트를 사용했다.",
             f"기존 요청 프레임 {design['anchor_frame']}, 새 요청 프레임 {design['new_frames']}. "
             f"8스텝 힘의 명목 Δv {sorted({dose for _, dose in design['recipes']})}m/s. "
             f"책 운반 방향 기준 각도 {sorted(design['headings'])}°에 ±10° 범위의 변동을 적용했다.",
             f"기존 결과 `{design['source_run']}`.", "",
             "## 조건별 최종 성공", "",
             "| 조건 | 배정 | 실제 교란 | 불안정 일치/전체 | Fix6 | Sham | 안정 후 B | 즉시 B | 즉시 − 안정 후 | 즉시 − Fix6 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, title in COHORTS.items():
        result = stats[key]
        n = result["matched_signals"]
        successes = " | ".join(f"{result['success_signaled'][arm]}/{n}" if n else "—" for arm in ARMS)
        lines.append(f"| {title} | {result['n']} | {result['applied']} | {n}/{result['signals']} | {successes} | "
                     f"{interval(result['primary'])} | {interval(result['early_vs_fix6_signaled'])} |")
    lines += ["", "정책 간 성공률은 불안정 신호가 있고 네 재생 상태가 일치한 회차에서 비교했다. "
              "대괄호는 같은 시드의 슬롯을 함께 뽑은 95% 부트스트랩 신뢰구간이다.", "",
              "## 주요 비교와 전체 성능", "",
              f"- 시점과 방향을 모두 바꾼 조건에서 Fix6가 60스텝 내 안정 복귀한 사례 {primary['regained']}개, "
              f"미복귀 {primary['not_regained']}개. 전체 인계 후보 중 일치 {primary['matched']}/{primary['eligible']}.",
              f"- 주요 조건에서 즉시 B만 성공 {primary['primary']['gained'] if primary['primary'] else 0}회, "
              f"안정 후 B만 성공 {primary['primary']['lost'] if primary['primary'] else 0}회.",
              f"- 전체 {all_stats['n']}회에서 " + ", ".join(f"{arm} {all_stats['success_all'][arm]}회 성공" for arm in ARMS)
              + f". 즉시 − 안정 후 {interval(all_stats['early_vs_wait_all'])}.",
              f"- 전체 sham − Fix6 {interval(all_stats['sham_vs_fix6_all'])}, "
              f"주요 불안정 조건 sham − Fix6 {interval(primary['sham_vs_fix6_signaled'])}.", "",
              "| 범위 | 즉시 B 비교 상대 | 초기 바닥 접촉 또는 낙상 | 전체 바닥 접촉 | 전체 낙상 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for label, result in (("새 시점·새 방향", primary), ("전체", all_stats)):
        for left, metrics in result["guardrails"].items():
            rates = " | ".join(interval(metrics[metric])
                               for metric in ("hard_within_60_after_push", "hit_floor", "fell"))
            lines.append(f"| {label} | {left} | {rates} |")
    lines += ["", "## 실제 교란 시작과 세부 조건", "",
              "안정적으로 책을 드는 조건이 충족된 뒤 힘을 가하므로, 실제 시작 프레임이 요청보다 늦을 수 있다.", "",
              "| 요청 프레임 | 방향 | 적용/배정 | 실제 시작 (최소·중앙·최대) | 불안정 일치/전체 | 즉시 − 안정 후 |",
              "| ---: | --- | ---: | --- | ---: | ---: |"]
    for frame, family in frames:
        result = by_timing_and_direction[frame][family]
        label = "새 대각선" if family == "diagonal" else "기존"
        found = " · ".join(map(str, result["actual_frames"])) if result["actual_frames"] else "—"
        lines.append(f"| {frame} | {label} | {result['applied']}/{result['n']} | {found} | "
                     f"{result['matched_signals']}/{result['signals']} | {interval(result['primary'])} |")
    lines += ["", "| 방향 중심 | 적용/배정 | 불안정 일치/전체 | 즉시 − 안정 후 |",
              "| ---: | ---: | ---: | ---: |"]
    for heading, result in by_heading.items():
        lines.append(f"| {heading}° | {result['applied']}/{result['n']} | {result['matched_signals']}/{result['signals']} | "
                     f"{interval(result['primary'])} |")
    lines += ["", f"주요 조건에서 불안정 일치 사례 {MIN_TEST_SIGNAL}개와 해당 시드 {MIN_SIGNAL_SEEDS}개 이상, "
              f"Fix6의 안정 복귀와 미복귀 각각 {MIN_TEST_EACH}개 이상을 요구한다. "
              f"재생 일치율 하한 {MIN_MATCH:.0%}, sham 차이와 전체 성능 손실 상한 {MAX_HARM*100:g}%p다. "
              f"목표 효과는 즉시 B의 최종 성공률 {MIN_GAIN*100:g}%p 개선이다. 다른 시연은 별도 검증이 필요하다.",
              "최종 배치는 기존과 같이 책을 든 채 목표 위치 10cm, 방향 30° 이내를 10스텝 유지한 경우다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if pairs:
        with (out / "episodes.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(arms["fix6"][0]) + ["condition", "heading_center_deg"])
            writer.writeheader()
            for pair in pairs:
                cohort, heading = condition(pair["fix6"], design)
                writer.writerows(dict(row, condition=cohort, heading_center_deg=heading) for row in pair.values())
