"""Report signal coverage, audited pairing, and final outcomes on the fresh seeds."""
import csv

import numpy as np

from separation_config import ARMS, MAX_HARM, MIN_GAIN, MIN_LATE, MIN_MATCH, atomic_json
from report import paired_difference


METRICS = ("terminal_success", "hit_floor", "floor_within_20", "fell", "fall_before_floor", "stable_within_60")
MIN_CHANGED = 30


def summarize(pairs):
    n = len(pairs["fix6"])
    counts = {arm: {key: sum(row[key] for row in rows) for key in METRICS} for arm, rows in pairs.items()}
    effects = ({key: paired_difference(pairs["immediate"], pairs["separation"], key) for key in METRICS}
               if n else {})
    return dict(n=n, counts=counts, effects=effects)


def decide(plan, complete, support, results):
    if not complete:
        return "실행 중"
    if plan["profile"] == "smoke":
        return "축소 실행 완료"
    if (results["late"]["n"] < MIN_LATE or results["changed"]["n"] < MIN_CHANGED
            or min(support["match_rate"], support["late_match_rate"], support["changed_match_rate"]) < MIN_MATCH):
        return "신호가 바꾼 사례 또는 재생 일치 사례가 부족함"
    full = results["all"]["effects"]
    if max(-full["terminal_success"]["delta"], full["hit_floor"]["delta"], full["fell"]["delta"]) > MAX_HARM:
        return "전체 회차에서 손실 기준 초과"
    success = results["late"]["effects"]["terminal_success"]
    drops = results["changed"]["effects"]["hit_floor"]
    if success["delta"] >= MIN_GAIN and success["low"] > 0:
        return "더 빠른 B 인계가 최종 배치를 개선함. 별도 시연에서 검증"
    if drops["delta"] <= -MIN_GAIN and drops["high"] < 0:
        return "신호가 인계를 바꾼 회차에서 책 낙하 감소. 최종 배치 개선은 아직 미확인"
    if success["high"] < MIN_GAIN and drops["low"] > -MIN_GAIN:
        return "두 개선 목표에 미달. 기존 즉시 B 유지"
    return "더 빠른 B 인계의 효과가 불확실함"


def write_report(out, plan, completed):
    groups = {name: {arm: [] for arm in ARMS} for name in ("all", "late", "changed")}
    counts = dict(eligible=0, matched=0, late_total=0, changed_total=0, earlier=0, new=0, forecast_drops=0)
    leads = []
    by_seed = {}
    schedule = ("env", "seed", "cell", "late_reachable", "baseline_step", "common_step", "alarm_step")
    for job in plan["jobs"]:
        if job["arm"] != "fix6":
            continue
        seed = job["seed"]
        stages = [completed.get(f"test_{seed}_{arm}") for arm in ARMS]
        if not all(stages):
            continue
        source, baseline, alarm = stages
        if (any(stage["source_sha256"] != source["sha256"] for stage in stages[1:])
                or alarm["baseline_sha256"] != baseline["sha256"]):
            raise ValueError(f"Inconsistent replay artifacts for seed {seed}.")
        if any(len(stage["rows"]) != job["groups"] for stage in stages):
            raise ValueError(f"Wrong number of replay rows for seed {seed}.")
        seed_counts = by_seed[seed] = dict(late=0, changed=0, immediate_success=0, separation_success=0)
        for slot, (base, before, after) in enumerate(zip(*(stage["rows"] for stage in stages))):
            if base["env"] != slot or base["seed"] != seed or any(
                    row["arm"] != arm or any(row[key] != base[key] for key in schedule)
                    for row, arm in zip((base, before, after), ARMS)):
                raise ValueError(f"Unpaired rows for seed {seed}, slot {slot}.")
            eligible = base["common_step"] is not None
            matched = eligible and after["matched"]
            late = base["late_reachable"]
            changed = base["alarm_step"] is not None
            counts["eligible"] += eligible
            counts["matched"] += matched
            counts["late_total"] += late
            counts["changed_total"] += changed
            if changed:
                original = base["baseline_step"]
                counts["forecast_drops"] += base["floor_within_20"]
                if original is None:
                    counts["new"] += 1
                else:
                    counts["earlier"] += 1
                    leads.append(original - base["alarm_step"])
            if matched and late:
                seed_counts["late"] += 1
                seed_counts["immediate_success"] += before["terminal_success"]
                seed_counts["separation_success"] += after["terminal_success"]
            seed_counts["changed"] += matched and changed
            for arm, row in zip(ARMS, (base, before, after)):
                groups["all"][arm].append(row)
                if matched and late:
                    groups["late"][arm].append(row)
                if matched and changed:
                    groups["changed"][arm].append(row)

    results = {name: summarize(pairs) for name, pairs in groups.items()}
    total = len(plan["jobs"])
    done = len(completed)
    support = dict(counts, median_advance=float(np.median(leads)) if leads else None,
                   match_rate=counts["matched"] / counts["eligible"] if counts["eligible"] else 0.0,
                   late_match_rate=results["late"]["n"] / counts["late_total"] if counts["late_total"] else 0.0,
                   changed_match_rate=results["changed"]["n"] / counts["changed_total"] if counts["changed_total"] else 0.0)
    verdict = decide(plan, done == total, support, results)
    design = plan["design"]
    atomic_json(out / "summary.json", dict(verdict=verdict, stages_done=done, stages_total=total, support=support,
                results=results, design=design, by_seed=by_seed,
                stage_seconds={name: data["elapsed_seconds"] for name, data in completed.items()}))
    chosen = design["selected"]
    rule = chosen["rule"]
    lines = ["# 책과 손목 거리를 이용한 조기 B 인계", "", f"**{verdict}**", "",
             f"완료 배치 {done}/{total}. PPO 업데이트 0회.", "",
             f"개발 {design['development_episodes']}회에서 정한 신호는 {rule['window']}스텝 연속으로 거리가 늘고, "
             f"증가량이 {rule['gain_m']*100:g}cm 이상이며, 현재 거리가 {rule['distance_m']*100:g}cm 이상일 때 켜진다. "
             f"개발에서 바뀐 인계 {chosen['triggered']}건 중 {chosen['drops']}건은 Fix6에서 20스텝 내 바닥 접촉이 있었다.",
             f"새 평가에서 인계 시점이 앞당겨진 사례 {counts['earlier']}개, 기존에는 인계가 없던 사례 {counts['new']}개. "
             f"그중 Fix6에서 20스텝 내 바닥 접촉 {counts['forecast_drops']}개.",
             f"인계 직전 상태 일치 {counts['matched']}/{counts['eligible']}. "
             f"늦은 사례 일치 {results['late']['n']}/{counts['late_total']}. "
             f"인계가 바뀐 사례 일치 {results['changed']['n']}/{counts['changed_total']}.", ""]
    if leads:
        lines += [f"기존 규칙으로도 인계하는 회차에서 새 규칙은 중앙값 {support['median_advance']:g}스텝 앞섰다.", ""]
    titles = {"all": "새 시드 전체", "late": "기존 기준에서 안정화가 늦고 재생이 일치한 사례",
              "changed": "새 신호가 인계를 바꿨고 재생이 일치한 사례"}
    for name, result in results.items():
        n = result["n"]
        lines += [f"## {titles[name]}", "",
                  "| 정책 | 최종 성공 | 책 바닥 접촉 | 공통 시점 후 20스텝 내 접촉 | 낙상 | 바닥 전 낙상 | 60스텝 내 안정 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, stats in result["counts"].items():
            values = [f"{stats[key]}/{n} ({stats[key]/n:.1%})" if n else "—" for key in METRICS]
            lines.append(f"| {arm} | " + " | ".join(values) + " |")
        lines.append("")
        for key, label in (("terminal_success", "최종 성공"), ("hit_floor", "책 바닥 접촉"),
                           ("floor_within_20", "20스텝 내 바닥 접촉"), ("fell", "낙상")):
            if n:
                effect = result["effects"][key]
                lines.append(f"- 새 신호 − 기존 즉시 B {label} {effect['delta']*100:+.1f}%p "
                             f"(짝지은 슬롯 95% CI {effect['low']*100:+.1f}~{effect['high']*100:+.1f}%p).")
        lines.append("")
    lines += ["두 인계 방식 중 더 이른 시점에서 재생 상태를 비교했다. 20스텝 내 바닥 접촉도 이 공통 시점부터 센다. "
              "인계 시점이 없는 회차는 전체 분모에 들어간다.",
              f"판정 기준은 기존 기준에서 늦은 일치 사례 {MIN_LATE}개와 새 신호가 바꾼 일치 사례 {MIN_CHANGED}개 이상, "
              f"상태 일치율 {MIN_MATCH:.0%} 이상이다. 최종 성공 개선과 책 바닥 접촉 감소 기준은 각각 {MIN_GAIN*100:g}%p다. "
              "이 비교는 동일 시연에서 수행했다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if results["all"]["n"]:
        with (out / "episodes.csv").open("w", newline="") as stream:
            rows = [row for arm in ARMS for row in groups["all"][arm]]
            writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
