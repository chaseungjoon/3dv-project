"""Pair the pilot against the frozen timing baseline and its same-budget control."""
import csv

from pilot_config import BASELINES, MAX_HARM, MIN_GAIN, MIN_LATE, MIN_MATCH, TRAIN_ARMS, atomic_json, baseline_receipt
from report import pair_key, paired_difference


ARMS = BASELINES + TRAIN_ARMS
METRICS = ("terminal_success", "stable_within_60", "position_reached", "fell", "hit_floor")
COMPARISONS = (("early", "recovery"), ("control", "recovery"), ("early", "control"))


def group_results(pairs):
    counts = {arm: {key: sum(row[key] for row in rows) for key in METRICS} for arm, rows in pairs.items()}
    effects = {f"{right}_vs_{left}": {
        key: paired_difference(pairs[left], pairs[right], key) for key in METRICS
    } for left, right in COMPARISONS} if pairs["fix6"] else {}
    return dict(n=len(pairs["fix6"]), counts=counts, effects=effects)


def decide(profile, complete, support, all_results, late):
    if not complete:
        return "실행 중"
    if profile == "smoke":
        return "축소 실행 완료"
    if min(support["match_rate"], support["late_match_rate"]) < MIN_MATCH or late["n"] < MIN_LATE:
        return "평가 사례 또는 재생 일치율 부족"
    primary = late["effects"]["recovery_vs_early"]["terminal_success"]
    control = late["effects"]["recovery_vs_control"]["terminal_success"]
    safety = all_results["effects"]["recovery_vs_early"]
    if max(safety["fell"]["delta"], safety["hit_floor"]["delta"], -safety["terminal_success"]["delta"]) > MAX_HARM:
        return "전체 조건에서 손실 기준 초과. 실패 원인 확인"
    if primary["delta"] >= MIN_GAIN and primary["low"] > 0 and control["low"] > 0:
        return "복구 PPO가 최종 배치를 개선함. 다른 학습 시드와 시연에서 반복"
    if primary["high"] < MIN_GAIN:
        return "이 복구 정책의 최종 배치 개선은 목표보다 작음. 복구와 인계 단계 점검"
    return "복구 PPO의 최종 배치 개선이 불확실함"


def write_report(out, manifest, completed):
    pairs = {arm: [] for arm in ARMS}
    for job in manifest["jobs"]:
        if job["kind"] != "evaluate" or job["arm"] != "control":
            continue
        seed = job["seed"]
        stages = [completed.get(f"eval_{seed}_{arm}") for arm in TRAIN_ARMS]
        if not all(stages):
            continue
        entries = [baseline_receipt(manifest, seed, arm) for arm in BASELINES] + stages
        for arm, stage in zip(ARMS, entries):
            rows = stage["rows"]
            if len(rows) != job["groups"] or any(
                    row["env"] != i or row["seed"] != seed or row["arm"] != arm for i, row in enumerate(rows)):
                raise ValueError(f"Invalid paired rows for seed {seed} and arm {arm}.")
            pairs[arm].extend(rows)

    eligible, matched, late_total, late_keys = 0, 0, 0, set()
    for base, *branches in zip(*(pairs[arm] for arm in ARMS)):
        candidate = base["first_unstable_step"] is not None or base["wait_step"] is not None
        match = candidate and all(row["matched_at_decision"] for row in branches)
        eligible += candidate
        matched += match
        late_total += base["late_reachable"]
        if base["late_reachable"] and match:
            late_keys.add(pair_key(base))
    late_pairs = {arm: [row for row in rows if pair_key(row) in late_keys] for arm, rows in pairs.items()}
    support = dict(matched=matched, eligible=eligible, late_total=late_total,
                   match_rate=matched / eligible if eligible else 0.0,
                   late_match_rate=len(late_keys) / late_total if late_total else 0.0)
    all_results, late = group_results(pairs), group_results(late_pairs)
    train = {arm: completed.get("train_" + arm) for arm in TRAIN_ARMS}
    bank = completed.get("train_bank")
    done = len(completed)
    total = len(manifest["jobs"])
    verdict = decide(manifest["profile"], done == total, support, all_results, late)
    summary = dict(verdict=verdict, stages_done=done, stages_total=total, all=all_results, late=late, support=support,
                   bank=bank, training=train, timing_run=manifest["timing_run"],
                   stage_seconds={name: data["elapsed_seconds"] for name, data in completed.items()})
    atomic_json(out / "summary.json", summary)

    lines = ["# 책 운반 복구 PPO 파일럿", "", f"**{verdict}**", "",
             f"완료 배치 {done}/{total}. 평가 원본 `{manifest['timing_run']}`.", "",
             "두 학습군은 같은 Fix6 초기 체크포인트, 학습 시작 상태, PPO 예산을 사용했다. "
             "control은 기존 보상, recovery는 책의 현재 시연 경로와 손 위치 및 안정 복귀에 대한 추가 보상을 썼다. "
             "두 학습군은 불안정 신호 후 최대 60스텝 동안 학습한 정책으로 움직인 뒤 같은 B로 인계했다.", ""]
    if bank:
        lines += [f"- 학습용 상태 {bank['late']}개와 안정 상태 {bank['stable']}개. 수집 시드 {bank['seeds']}."]
    for arm, stage in train.items():
        if stage:
            lines += [f"- {arm} epoch {stage['epoch']}, 학습 전이 {stage['transitions']:,}개, 리셋 {stage['resets']:,}회."]
    lines += [f"- 인계 전 상태 일치 {matched}/{eligible}, 늦은 사례 중 일치 {len(late_keys)}/{late_total}.", ""]
    for title, group in (("홀드아웃 전체", all_results), ("안정화가 늦고 재생이 일치한 사례", late)):
        n = group["n"]
        lines += [f"## {title}", "",
                  "| 정책 | 최종 성공 | 60스텝 내 안정 | 목표 10cm 도달 | 낙상 | 책 바닥 접촉 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for arm, counts in group["counts"].items():
            values = [f"{counts[key]}/{n} ({counts[key]/n:.1%})" if n else "—" for key in METRICS]
            lines.append(f"| {arm} | " + " | ".join(values) + " |")
        lines.append("")
        for comparison, by_metric in group["effects"].items():
            effect = by_metric["terminal_success"]
            lines.append(f"- {comparison} 최종 성공률 {effect['delta']*100:+.1f}%p "
                         f"(짝지은 슬롯 95% CI {effect['low']*100:+.1f}~{effect['high']*100:+.1f}%p).")
        lines.append("")
    if late_keys:
        for arm in TRAIN_ARMS:
            rows = late_pairs[arm]
            recovered = sum(row["controller_recovered"] for row in rows)
            timed_out = sum(row["b_handoff_step"] is not None and not row["controller_recovered"] for row in rows)
            lines.append(f"- {arm}의 늦은 사례 중 안정 상태에서 B 인계 {recovered}회, "
                         f"시간 한도에서 B 인계 {timed_out}회.")
        lines.append("")
    lines += [f"판정에는 일치한 늦은 사례 {MIN_LATE}개 이상과 상태 일치율 {MIN_MATCH:.0%} 이상이 필요하다. "
              f"일치 집단에서 조기 B 대비 최종 성공률 {MIN_GAIN*100:.0f}%p 이상 개선, "
              "그리고 조기 B와 동일 예산 대조군 각각 대비 신뢰구간 하한이 0을 넘어야 한다. "
              f"전체에서 조기 B 대비 성공률 하락과 낙상·책 낙하 증가는 {MAX_HARM*100:.0f}%p까지 허용한다. "
              "평가는 같은 시연에 조건부다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if pairs["fix6"]:
        with (out / "episodes.csv").open("w", newline="") as stream:
            rows = [row for arm in ARMS for row in pairs[arm]]
            columns = sorted({key for row in rows for key in row})
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
