"""Summarize the calibration and paired timing effects across the chosen doses."""
import csv

from moderate_config import (ARMS, EARLY_HORIZON, MAX_DEV_HARD_RATE, MAX_HARM, MIN_DEV_APPLIED_PER_DOSE, MIN_DEV_EACH,
                             MIN_DEV_SIGNAL, MIN_GAIN, MIN_MATCH, MIN_TEST_EACH, MIN_TEST_SIGNAL, atomic_json,
                             select_band)
from timing_report import paired_rows, subset
from report import pair_key, paired_difference


METRICS = ("terminal_success", "stable_within_60", "hard_within_60_after_push", "hit_floor", "fell")
COMPARISONS = dict(early_vs_wait=("wait", "early"), early_vs_fix6=("fix6", "early"),
                   wait_vs_fix6=("fix6", "wait"), sham_vs_fix6=("fix6", "sham"))


def summarize(pairs):
    n = len(pairs["fix6"])
    counts = {arm: {key: sum(row[key] for row in rows) for key in METRICS} for arm, rows in pairs.items()}
    switched = {arm: sum(row["switch_step"] is not None for row in rows) for arm, rows in pairs.items()}
    effects = {name: {key: paired_difference(pairs[left], pairs[right], key) for key in METRICS}
               for name, (left, right) in COMPARISONS.items()} if n else {}
    return dict(n=n, counts=counts, switched=switched, effects=effects)


def decide(profile, complete, design, support, results):
    if not complete:
        return "실행 중"
    if profile == "smoke":
        return "축소 실행 완료"
    if not design["selected"]["supported"]:
        return "개발에서 회복과 실패가 함께 나타나는 교란 구간의 기준을 충족하지 못함"
    if support["matched_signaled"] < MIN_TEST_SIGNAL or min(support["regained"], support["not_regained"]) < MIN_TEST_EACH:
        return "새 시드에서 회복 여부를 비교할 불안정 사례 부족"
    if (min(support["switch_match_rate"], support["signal_match_rate"]) < MIN_MATCH
            or any(abs(results[group]["effects"]["sham_vs_fix6"]["terminal_success"]["delta"]) > MAX_HARM
                   for group in ("all", "signaled"))):
        return "재생 일치율 또는 sham 대조 기준 미달"
    primary = results["signaled"]["effects"]["early_vs_wait"]["terminal_success"]
    early_vs_fix6 = results["signaled"]["effects"]["early_vs_fix6"]["terminal_success"]
    overall = results["all"]["effects"]
    guards = [overall[name] for name in ("early_vs_wait", "early_vs_fix6")]
    loss = max(max(-result["terminal_success"]["delta"], result["hit_floor"]["delta"], result["fell"]["delta"])
               for result in guards)
    if loss > MAX_HARM:
        return "전체 평가에서 즉시 B의 손실 기준 초과"
    if primary["delta"] >= MIN_GAIN and primary["low"] > 0 and early_vs_fix6["low"] > 0:
        return "중간 교란의 불안정 사례에서 즉시 B가 최종 배치를 개선함"
    if primary["high"] < MIN_GAIN:
        return "불안정 사례에서 즉시 B의 추가 개선은 목표 폭보다 작음"
    return "중간 교란에서 즉시 B의 추가 효과가 불확실함"


def write_report(out, manifest, completed):
    dev_rows = [row for item in completed.values() if item["job"]["split"] == "dev" for row in item["rows"]]
    design = select_band(dev_rows)
    paired = paired_rows(manifest, completed)
    source = paired["fix6"]
    signaled, late, applied = set(), set(), set()
    eligible = matched = signals = regained = 0
    for base, *branches in zip(*(paired[arm] for arm in ARMS)):
        signal = base["first_unstable_step"] is not None
        candidate = signal or base["wait_step"] is not None
        match = candidate and all(row["matched_at_decision"] for row in branches)
        eligible += candidate
        matched += match
        signals += signal
        key = pair_key(base)
        if base["impulse_step"] is not None:
            applied.add(key)
        if signal and match:
            signaled.add(key)
            regained += base["stable_within_60"]
            if base["late_reachable"]:
                late.add(key)
    support = dict(eligible=eligible, matched=matched, signaled=signals, matched_signaled=len(signaled),
                   regained=regained, not_regained=len(signaled)-regained,
                   switch_match_rate=matched/eligible if eligible else 0.0,
                   signal_match_rate=len(signaled)/signals if signals else 0.0)
    groups = dict(all=paired, applied=subset(paired, applied), signaled=subset(paired, signaled), late=subset(paired, late))
    results = {name: summarize(pairs) for name, pairs in groups.items()}
    by_dose = {}
    for frame, dose in design["recipes"]:
        assigned = {pair_key(row) for row in source if (row["requested_pulse_frame"], row["delta_v"]) == (frame, dose)}
        by_dose[str(dose)] = dict(assigned=summarize(subset(paired, assigned)),
                                  signaled=summarize(subset(paired, assigned & signaled)))
    done, total = len(completed), len(manifest["jobs"])
    verdict = decide(manifest["profile"], done == total, design, support, results)
    atomic_json(out / "summary.json", dict(verdict=verdict, stages_done=done, stages_total=total, design=design,
                support=support, results=results, by_dose=by_dose, design_frozen=(out / "design.json").is_file(),
                stage_seconds={name: item["elapsed_seconds"] for name, item in completed.items()}))

    band = design["selected"]
    lines = ["# 중간 세기의 교란에서 B 인계 비교", "", f"**{verdict}**", "",
             f"완료 배치 {done}/{total}. PPO 업데이트 0회.",
             f"개발 {len(dev_rows)}회. {'고정된' if (out / 'design.json').is_file() else '현재 개발 후보'} 조건 {band['recipes']}. "
             "Δv는 접촉 저항이 없을 때 같은 수평 힘이 만들 속도 변화다.",
             f"선택 구간에서 교란 적용 {band['applied']}회, 불안정 신호 {band['signaled']}회, "
             f"그중 60스텝 내 안정 복귀 {band['regained']}회. "
             f"적용 회차 중 교란 시작부터 종료 {EARLY_HORIZON}스텝 뒤까지 바닥 접촉 또는 낙상 {band['hard']}회.",
             f"새 시드에서 전체 인계 가능 상태 일치 {matched}/{eligible}, 불안정 사례 일치 {len(signaled)}/{signals}. "
             f"일치한 불안정 사례에서 Fix6 안정 복귀 {regained}회, 미복귀 {support['not_regained']}회.", "",
             "## 개발에서 비교한 교란 조건", "",
             "| 프레임 | Δv (m/s) | 배정 | 교란 적용 | 불안정 신호 | 신호 후 안정 복귀 | 초기 바닥 접촉 또는 낙상 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cell in design["calibration"]:
        lines.append("| {frame} | {delta_v:g} | {assigned} | {applied} | {signaled} | {regained} | {hard} |".format(**cell))
    titles = dict(all="새 시드 전체", applied="교란이 실제로 적용된 회차", signaled="불안정 신호가 있고 재생이 일치한 사례",
                  late="안정 복귀가 12스텝 넘게 늦어진 일치 사례")
    for name, result in results.items():
        n = result["n"]
        lines += ["", f"## {titles[name]}", "",
                  "| 정책 | B 또는 sham 전환 | 최종 성공 | 60스텝 내 안정 | 초기 바닥 접촉 또는 낙상 | 기간 전체 책 바닥 접촉 | 전체 낙상 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, counts in result["counts"].items():
            stats = [result["switched"][arm]] + [counts[key] for key in METRICS]
            values = [f"{v}/{n} ({v/n:.1%})" if n else "—" for v in stats]
            lines.append(f"| {arm} | " + " | ".join(values) + " |")
        lines.append("")
        for comparison, metrics in result["effects"].items():
            effect = metrics["terminal_success"]
            lines.append(f"- {comparison} 최종 성공률 {effect['delta']*100:+.1f}%p "
                         f"(짝지은 슬롯 95% CI {effect['low']*100:+.1f}~{effect['high']*100:+.1f}%p).")
    lines += ["", "## 세기별 배치 성공", "",
              "| Δv (m/s) | 배정 | Fix6 | 안정 후 B | 즉시 B | 일치 불안정 | 즉시 B − 안정 후 B (일치 불안정) |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for dose, groups_by_dose in by_dose.items():
        assigned, affected = groups_by_dose["assigned"], groups_by_dose["signaled"]
        successes = [assigned["counts"][arm]["terminal_success"] for arm in ("fix6", "wait", "early")]
        effect = affected["effects"].get("early_vs_wait", {}).get("terminal_success")
        delta = f"{effect['delta']*100:+.1f}%p" if effect else "—"
        lines.append(f"| {float(dose):g} | {assigned['n']} | " + " | ".join(map(str, successes))
                     + f" | {affected['n']} | {delta} |")
    lines += ["", f"개발 구간 기준은 세기당 실제 교란 {MIN_DEV_APPLIED_PER_DOSE}회 이상, "
              f"불안정 신호 {MIN_DEV_SIGNAL}회 이상, 신호 후 안정 복귀와 미복귀 각각 {MIN_DEV_EACH}회 이상, "
              f"초기 바닥 접촉 또는 낙상 {MAX_DEV_HARD_RATE:.0%} 이하다.",
              f"최종 판단은 재생 일치한 불안정 사례 {MIN_TEST_SIGNAL}개 이상, 그중 Fix6 안정 복귀와 미복귀 각각 "
              f"{MIN_TEST_EACH}개 이상, 상태 일치율 {MIN_MATCH:.0%} 이상을 요구한다. "
              f"관심 효과는 즉시 B의 최종 성공률 {MIN_GAIN*100:g}%p 개선이다. 세기별 결과는 탐색적이며 같은 시연에 조건부다.",
              "불안정 신호는 기존 인계 규칙과 동일하다. 안정 상태가 먼저 오면 두 B 정책 모두 그때 인계한다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if completed:
        rows = [row for item in completed.values() for row in item["rows"]]
        with (out / "episodes.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
