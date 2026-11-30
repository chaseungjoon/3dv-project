"""Report held-out paired outcomes and the decision about recovery training."""
import csv
import json

import numpy as np

from timing_protocol import (ARMS, MIN_CASES, MIN_EFFECT, MIN_STABILITY_RETURNS, PUSH_STEPS, atomic_json,
                             select_recipes)
from report import pair_key, paired_difference, percent


METRICS = ("terminal_success", "stable_within_60", "position_reached", "hit_floor", "fell")
GUARDRAIL = 0.05
MATCH_RATE_MIN = 0.90


def mean(values):
    return float(np.mean(values)) if values else None


def paired_rows(manifest, completed):
    ids = [job for job in manifest["jobs"] if job["split"] == "test" and job["arm"] == "fix6"]
    pairs = {arm: [] for arm in ARMS}
    for job in ids:
        base = f"test_{job['seed']}"
        batch = {arm: completed.get(base + "_" + arm) for arm in ARMS}
        if all(batch.values()):
            for arm in ARMS:
                pairs[arm].extend(batch[arm]["rows"])
    return pairs


def matched_late_cases(pairs):
    return {pair_key(base) for base, *arms in zip(*(pairs[arm] for arm in ARMS))
            if base["late_reachable"] and all(row["matched_at_decision"] for row in arms)}


def subset(pairs, keys):
    return {arm: [row for row in pairs[arm] if pair_key(row) in keys] for arm in ARMS}


def summarize(pairs):
    arms = {}
    for arm, rows in pairs.items():
        latency = [row["steps_to_stability"] for row in rows if row["steps_to_stability"] is not None]
        arms[arm] = dict(n=len(rows), switched=sum(row["switch_step"] is not None for row in rows),
                         median_steps_to_stability=float(np.median(latency)) if latency else None,
                         early_grip_loss=mean([row["early_grip_loss"] for row in rows
                                               if row["early_grip_loss"] is not None]),
                         early_fall=mean([row["early_fall"] for row in rows if row["early_fall"] is not None]),
                         **{metric: mean([row[metric] for row in rows]) for metric in METRICS})
    return arms


def terminal_effects(pairs):
    if not pairs["fix6"]:
        return {}
    comparisons = {"early_vs_wait": ("wait", "early"), "early_vs_fix6": ("fix6", "early"),
                   "wait_vs_fix6": ("fix6", "wait"), "sham_vs_fix6": ("fix6", "sham"),
                   "early_vs_sham": ("sham", "early")}
    return {name: {metric: paired_difference(pairs[left], pairs[right], metric) for metric in METRICS}
            for name, (left, right) in comparisons.items()}


def decide(profile, complete, support, effects):
    if not complete:
        return "평가 진행 중"
    if profile == "smoke":
        return "축소 실행 검증 완료"
    if support["dev_late"] < MIN_CASES or support["heldout_late"] < MIN_CASES:
        return "안정화가 늦은 사례 부족. 먼저 교란 조건을 보강"
    if (support["late_match_rate"] < MATCH_RATE_MIN or support["switch_match_rate"] < MATCH_RATE_MIN
            or any(abs(effects[group]["sham_vs_fix6"]["terminal_success"]["delta"]) > GUARDRAIL
                   for group in ("all", "late"))):
        return "재생 대조군 차이 또는 상태 오차가 큼. 재현성부터 확인"
    primary = effects["late"]["early_vs_wait"]["terminal_success"]
    guard = [effects["all"][name] for name in ("early_vs_wait", "early_vs_fix6")]
    if (primary["delta"] >= MIN_EFFECT and primary["low"] > 0
            and effects["late"]["early_vs_fix6"]["terminal_success"]["delta"] > 0
            and all(result["terminal_success"]["delta"] >= -GUARDRAIL
                    and max(result[k]["delta"] for k in ("hit_floor", "fell")) <= GUARDRAIL for result in guard)):
        return "조기 인계가 개선됨. 고정 인계 규칙을 별도 시연에서 검증"
    if primary["high"] < MIN_EFFECT:
        if support["unresolved_late"] >= MIN_CASES and support["unresolved_returns"] >= MIN_STABILITY_RETURNS:
            return "기존 규칙이 끝내지 못한 사례에서 재안정화 가능성이 확인됨. 소규모 복구 PPO 비교"
        return "미해결 상태의 재안정화 근거가 부족함. 남은 실패와 교란 조건을 확인"
    return "조기 인계 효과가 불확실함. 사례 또는 시드를 추가해 재평가"


def write_report(out, manifest, completed):
    dev_rows = [row for result in completed.values() if result["job"]["split"] == "dev" for row in result["rows"]]
    design_path = out / "design.json"
    design = json.loads(design_path.read_text()) if design_path.is_file() else select_recipes(dev_rows)
    pairs = paired_rows(manifest, completed)
    base = pairs["fix6"]
    matched = matched_late_cases(pairs)
    late = subset(pairs, matched)
    unresolved = [branches for branches in zip(late["fix6"], late["wait"], late["early"])
                  if not any(row["terminal_success"] for row in branches)]
    candidate = sum(row["late_reachable"] for row in base)
    candidates_at_switch = sum(row["first_unstable_step"] is not None or row["wait_step"] is not None for row in base)
    paired_at_switch = sum((ref["first_unstable_step"] is not None or ref["wait_step"] is not None)
                           and all(branch["matched_at_decision"] for branch in arms)
                           for ref, *arms in zip(*(pairs[arm] for arm in ARMS)))
    support = dict(dev_late=design["dev_late"], heldout_total=len(base), heldout_late_raw=candidate,
                   heldout_late=len(matched), late_match_rate=len(matched)/candidate if candidate else None,
                   switches_eligible=candidates_at_switch, switches_matched=paired_at_switch,
                   switch_match_rate=paired_at_switch/candidates_at_switch if candidates_at_switch else None,
                   impulses_applied=sum(row["impulse_step"] is not None for row in base),
                   late_returns=len({pair_key(row) for arm in ("fix6", "wait", "early")
                                     for row in late[arm] if row["stable_within_60"]}),
                   unresolved_late=len(unresolved),
                   unresolved_returns=sum(any(row["stable_within_60"] for row in branches) for branches in unresolved))
    groups = {"all": pairs, "late": late}
    stats = {name: summarize(rows) for name, rows in groups.items()}
    effects = {name: terminal_effects(rows) for name, rows in groups.items()}
    complete = len(completed) == len(manifest["jobs"])
    verdict = decide(manifest["profile"], complete, support, effects)
    replication = manifest.get("replication")
    atomic_json(out / "summary.json", dict(
        verdict=verdict, profile=manifest["profile"], stages_done=len(completed), stages_total=len(manifest["jobs"]),
        support=support, metrics=stats, effects=effects, design_frozen=design_path.is_file(), design=design,
        replication={key: replication[key] for key in ("source_run", "source_design_sha256")} if replication else None,
        stage_seconds={name: item["elapsed_seconds"] for name, item in completed.items()}))
    lines = ["# 책 운반 중 조기 인계와 안정 후 인계", "", f"**{verdict}**", "",
             f"완료 배치 {len(completed)}/{len(manifest['jobs'])}. PPO 업데이트 0회.", ""]
    if replication:
        jobs = [job for job in manifest["jobs"] if job["arm"] == "fix6"]
        total = sum(job["groups"] for job in jobs)
        lines += [f"기존 실험에서 고정한 프레임·힘 조합과 체크포인트를 사용했다. "
                  f"새 시드 {len(jobs)}개의 {total}회 평가를 계획했으며, 아래 정책 비교는 새 회차에서 계산했다.",
                  f"교란 조건 원본 `{replication['source_run']}`.", ""]
        calibration = f"원본 개발 시드에서 늦은 안정화 {support['dev_late']}개"
    else:
        lines.append("개발 시드에서는 Fix6으로만 교란을 가해 조건을 골랐다.")
        calibration = f"개발 {len(dev_rows)}회 중 늦은 안정화 사례 {support['dev_late']}개"
    lines += [f"책에 {PUSH_STEPS}스텝 동안 수평 힘을 "
             "가했고, Δv는 접촉 저항이 없을 때 같은 힘이 만들 속도 변화다. 홀드아웃에서는 같은 슬롯과 교란을 "
             "Fix6 유지, Fix6 재호출(sham), 안정 후 B 인계, 조기 B 인계의 네 정책에서 재생했다. "
             "조기 규칙보다 안정 조건이 먼저 오면 두 B 정책이 같은 시점에서 전환한다.", "",
             "## 교란과 재생 검사", "",
             f"- {calibration}. "
             f"선택된 프레임과 Δv 조합 {design['recipes'] if design_path.is_file() else '선택 대기 중'}.",
             f"- 홀드아웃 {len(base)}회 중 충격 적용 {support['impulses_applied']}회. "
             f"늦은 안정화 {candidate}개 중 재생 상태가 일치한 사례 {len(matched)}개.",
             f"- 전체 인계 가능 사례 {candidates_at_switch}개 중 모든 재생의 인계 상태가 일치한 사례 "
             f"{paired_at_switch}개.",
             f"- 늦은 사례 중 60스텝 내 안정 복귀 {support['late_returns']}개. Fix6 유지와 두 B 규칙 모두에서 "
             f"최종 실패한 {support['unresolved_late']}개 중 안정 복귀 {support['unresolved_returns']}개.", "",
             "아래 교란 조건 표는 개발 시드의 결과다.", "",
             "| 요청 프레임 | Δv (m/s) | 배정 | 충격 적용 | 늦은 안정화 | 신호 전 바닥 접촉 또는 낙상 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cell in design["calibration"]:
        lines.append("| {frame} | {delta_v} | {starts} | {applied} | {late} | {hard} |".format(**cell))
    for group, title in (("all", "홀드아웃 전체"), ("late", "늦은 안정화 및 재생 일치")):
        lines += ["", f"## {title}", "",
                  "| 정책 | 회차 | 전환 | 최종 성공 | 60스텝 내 안정 | 10cm 도달 | 바닥 접촉 | 낙상 | 안정까지 중앙값 | 인계 직후 보유 상실 | 인계 직후 낙상 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm in ARMS:
            row = stats[group][arm]
            values = " | ".join(percent(row[metric]) for metric in METRICS)
            latency = row["median_steps_to_stability"]
            steps = "—" if latency is None else f"{latency:g}"
            lines.append(f"| {arm} | {row['n']} | {row['switched']} | {values} | {steps} | "
                         f"{percent(row['early_grip_loss'])} | {percent(row['early_fall'])} |")
        for name, label in (("early_vs_wait", "조기 − 안정 후"), ("early_vs_fix6", "조기 − Fix6"),
                            ("early_vs_sham", "조기 − sham"),
                            ("sham_vs_fix6", "sham − Fix6")):
            if name in effects[group]:
                result = effects[group][name]["terminal_success"]
                lines.append(f"- {label} 최종 성공률 {result['delta']*100:+.1f}%p "
                             f"(짝지은 슬롯 부트스트랩 95% CI {result['low']*100:+.1f}~{result['high']*100:+.1f}%p).")
        if replication and "early_vs_wait" in effects[group]:
            for metric, label in (("stable_within_60", "60스텝 내 안정 복귀"), ("fell", "낙상")):
                result = effects[group]["early_vs_wait"][metric]
                lines.append(f"- 조기 − 안정 후 {label} {result['delta']*100:+.1f}%p "
                             f"(짝지은 슬롯 부트스트랩 95% CI {result['low']*100:+.1f}~{result['high']*100:+.1f}%p).")
    if base:
        lines += ["", "## 홀드아웃 시드별 확인", "",
                  "| 시드 | 늦은 일치 사례 | 안정 후 성공 | 조기 성공 |",
                  "| ---: | ---: | ---: | ---: |"]
        for seed in sorted({row["seed"] for row in base}):
            wait = [row for row in late["wait"] if row["seed"] == seed]
            early = [row for row in late["early"] if row["seed"] == seed]
            lines.append(f"| {seed} | {len(wait)} | {sum(row['terminal_success'] for row in wait)} "
                         f"| {sum(row['terminal_success'] for row in early)} |")
    lines += ["", "늦은 사례는 책이 손 근처에 있으나 불안정한 상태가 연속 3스텝 관측되어 "
              "교란 종료 이후 조기 인계 신호가 켜지고, 그 뒤 12스텝 안에 안정되지 않은 Fix6 회차로 정했다. "
              "안정 복귀는 같은 안정 상태 기준을 사용하며 신호부터 60스텝 동안 관측했다. "
              "신호가 없는 경우 힘 적용이 끝난 뒤부터 계산했다. 인계 직후 지표는 전환한 회차의 첫 20스텝을 쓴다. "
              "최종 성공은 책을 든 채 위치 오차 10cm, 방향 오차 30° "
              "이내를 10스텝 연속 유지한 경우다.", "",
              f"훈련 판단에는 개발 및 홀드아웃 일치 사례 각각 {MIN_CASES}개 이상, 전체 및 늦은 인계의 "
              f"재생 일치율 {MATCH_RATE_MIN:.0%} 이상, sham 성공률 차이 {GUARDRAIL*100:.0f}%p 이내를 요구했다. "
              f"복구 PPO 판단에는 모든 규칙에서 실패한 사례 {MIN_CASES}개 이상과 "
              f"그중 안정으로 복귀한 사례 {MIN_STABILITY_RETURNS}개 이상을 요구했다. "
              "신뢰구간은 이번 시드와 시연에 조건부이며 다른 시연으로의 일반화는 별도 실험이 필요하다."]
    if replication:
        lines += ["", f"조기 인계의 최소 관심 효과는 최종 성공률 {MIN_EFFECT*100:+.0f}%p다. "
                  "재생 검사와 실패 사례 기준을 통과하고 이 효과를 신뢰구간 상한으로 배제할 수 있으면 "
                  "소규모 복구 PPO 비교로 진행한다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if completed:
        rows = [row for item in completed.values() for row in item["rows"]]
        with (out / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
