"""Report paired placement outcomes and the order of floor contact and falls."""
import csv

from short_config import BASELINES, DELAYS, MAX_HARM, MIN_GAIN, MIN_LATE, MIN_MATCH, atomic_json, baseline_receipt
from report import paired_difference


ARMS = tuple(DELAYS)
METRICS = ("terminal_success", "stable_within_60", "hit_floor", "fell",
           "fall_before_floor", "fall_after_floor", "fall_with_floor")
BASELINE_METRICS = ("terminal_success", "hit_floor", "fell")


def summarize(rows):
    n = len(rows["b0"])
    counts = {arm: {key: sum(row[key] for row in rows[arm]) for key in METRICS} for arm in ARMS}
    handed_off = {arm: sum(row["alive_at_b"] is True for row in rows[arm]) for arm in ARMS}
    effects = {arm: {key: paired_difference(rows["b0"], rows[arm], key) for key in METRICS}
               for arm in ARMS[1:]} if n else {}
    return dict(n=n, counts=counts, alive_at_b=handed_off, effects=effects)


def decide(plan, complete, support, overall, late, replay):
    if not complete:
        return "실행 중"
    if plan["profile"] == "smoke":
        return "축소 실행 완료"
    if (late["n"] < MIN_LATE or min(support["decision_match_rate"], support["late_match_rate"]) < MIN_MATCH
            or any(abs(effect["delta"]) > MAX_HARM for group in replay.values() for effect in group.values())):
        return "재생 상태 또는 즉시 B 대조 결과 불일치. 재생 검사부터 확인"
    candidates = []
    for arm in ARMS[1:]:
        effect = late["effects"][arm]["terminal_success"]
        safety = overall["effects"][arm]
        if (effect["delta"] >= MIN_GAIN and effect["low"] > 0
                and max(-safety["terminal_success"]["delta"], safety["hit_floor"]["delta"],
                        safety["fell"]["delta"], safety["fall_before_floor"]["delta"]) <= MAX_HARM):
            candidates.append(arm)
    if candidates:
        return f"{', '.join(candidates)}에서 배치 성공 증가. 선택한 규칙을 독립 시드·시연에서 검증"
    if all(late["effects"][arm]["terminal_success"]["high"] < MIN_GAIN for arm in ARMS[1:]):
        return "두 복구 길이 모두 목표 개선 폭에 미달. 즉시 B가 다음 비교 기준"
    return "짧은 복구의 최종 배치 효과가 불확실하거나 전체 손실 기준을 초과"


def write_report(out, plan, completed):
    groups = {group: {arm: [] for arm in (*ARMS, "old_b0")} for group in ("all", "late")}
    eligible = matched = late_total = 0
    by_seed = {}
    for job in plan["jobs"]:
        if job["arm"] != "b0":
            continue
        seed = job["seed"]
        stages = [completed.get(f"test_{seed}_{arm}") for arm in ARMS]
        if not all(stages):
            continue
        old = {arm: baseline_receipt(plan, seed, arm)["rows"] for arm in BASELINES}
        current = {arm: stage["rows"] for arm, stage in zip(ARMS, stages)}
        for arm, data in {**old, **current}.items():
            if len(data) != job["groups"] or any(r["env"] != i or r["seed"] != seed or r["arm"] != arm
                                                  for i, r in enumerate(data)):
                raise ValueError(f"Invalid pairing for {seed}, {arm}.")
        by_seed[seed] = dict(late=0, **dict.fromkeys(ARMS, 0))
        for i, base in enumerate(old["fix6"]):
            rows = {arm: current[arm][i] for arm in ARMS}
            rows["old_b0"] = old["early"][i]
            for arm, row in rows.items():
                groups["all"][arm].append(row)
            candidate = base["first_unstable_step"] is not None or base["wait_step"] is not None
            usable = candidate and all(stage[i]["matched_at_decision"] for stage in (*current.values(), *old.values()))
            eligible += candidate
            matched += usable
            late_total += base["late_reachable"]
            if usable and base["late_reachable"]:
                by_seed[seed]["late"] += 1
                for arm, row in rows.items():
                    groups["late"][arm].append(row)
                    if arm in ARMS:
                        by_seed[seed][arm] += row["terminal_success"]

    results = {name: summarize(rows) for name, rows in groups.items()}
    all_results, late = results["all"], results["late"]
    support = dict(eligible=eligible, matched=matched, late_total=late_total,
                   decision_match_rate=matched / eligible if eligible else 0.0,
                   late_match_rate=late["n"] / late_total if late_total else 0.0)
    replay = {name: {key: paired_difference(rows["old_b0"], rows["b0"], key) for key in BASELINE_METRICS}
              for name, rows in groups.items() if rows["b0"]}
    verdict = decide(plan, len(completed) == len(plan["jobs"]), support, all_results, late, replay)
    atomic_json(out / "summary.json", dict(verdict=verdict, stages_done=len(completed), stages_total=len(plan["jobs"]),
                support=support, results=results, replay=replay, by_seed=by_seed, recovery_epoch=plan["recovery_epoch"],
                stage_seconds={name: data["elapsed_seconds"] for name, data in completed.items()}))

    lines = ["# 즉시 B와 5·10스텝 복구 후 B 비교", "", f"**{verdict}**", "",
             f"완료 배치 {len(completed)}/{len(plan['jobs'])}. PPO 업데이트 0회. 복구 체크포인트 epoch {plan['recovery_epoch']}.",
             f"인계 전 상태 일치 {matched}/{eligible}회. 늦은 사례 일치 {late['n']}/{late_total}회.",
             "책이 바닥에 닿거나 로봇이 넘어진 뒤에는 배치 성공을 새로 인정하지 않는다. "
             "세 조건 모두 예정된 인계 시점부터 B가 실제 관측을 사용해 움직인다.", ""]
    for name, title in (("all", "홀드아웃 전체"), ("late", "안정화가 늦고 재생이 일치한 사례")):
        result = results[name]
        lines += [f"## {title}", "",
                  "| 정책 | 최종 성공 | 60스텝 내 안정 | 책 바닥 접촉 | 전체 낙상 | 바닥 전 낙상 | 바닥 후 낙상 | 동시 | 유효한 B 인계 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        n = result["n"]
        for arm in ARMS:
            counts = result["counts"][arm]
            values = [counts[key] for key in METRICS] + [result["alive_at_b"][arm]]
            lines.append(f"| {arm} | " + " | ".join(f"{value}/{n} ({value/n:.1%})" if n else "—"
                                                     for value in values) + " |")
        lines.append("")
        for arm, metrics in result["effects"].items():
            for key, label in (("terminal_success", "최종 성공"), ("fall_before_floor", "바닥 전 낙상"),
                               ("fall_after_floor", "바닥 후 낙상")):
                effect = metrics[key]
                lines.append(f"- {arm} − b0 {label} {effect['delta']*100:+.1f}%p "
                             f"(짝지은 슬롯 95% CI {effect['low']*100:+.1f}~{effect['high']*100:+.1f}%p).")
        if n:
            delta = replay[name]["terminal_success"]["delta"]
            lines.append(f"- 새 즉시 B와 이전 즉시 B의 최종 성공률 차이 {delta*100:+.1f}%p.")
        lines.append("")
    lines += ["## 판정 기준", "",
              f"재생이 일치한 늦은 사례 {MIN_LATE}개 이상과 일치율 {MIN_MATCH:.0%} 이상을 요구한다. "
              f"최종 성공률이 즉시 B보다 {MIN_GAIN*100:.0f}%p 이상 높고 신뢰구간 하한이 0을 넘는지 확인한다. "
              f"전체에서 성공률 하락이나 낙상·책 바닥 접촉 증가는 {MAX_HARM*100:.0f}%p까지 허용한다. "
              "시드와 시연을 재사용했으므로 선택한 규칙의 독립 검증이 필요하다.",
              "바닥 전 낙상에는 책의 바닥 접촉이 끝까지 없었던 회차가 포함된다. "
              "책이 들린 뒤 책 높이가 15cm보다 낮아진 첫 스텝을 바닥 접촉으로 기록한다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if all_results["n"]:
        with (out / "episodes.csv").open("w", newline="") as stream:
            rows = [row for arm in ARMS for row in groups["all"][arm]]
            writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
