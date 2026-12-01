"""Check equivalence with the transfer evaluation and report paired delay outcomes."""
from collections import Counter, defaultdict
from statistics import median

from delay_config import ARMS, CONTROLS, DELAYS, LEGACY_D0, atomic_json, load_source, schedule
from delay_sim import compare_prefix, score_rows
from smoke_report import write_csv
from transfer_report import effect, interval


EVENTS = ("grip_loss", "floor", "fall")
PARITY_FIELDS = ("planned_switch_step", "handoff_step", "terminal_success", "success_step")


def saved_controls(plan):
    by_seed = defaultdict(list)
    for case in plan["cases"]:
        by_seed[case["seed"]].append(case)
    for seed, cases in by_seed.items():
        base_receipt, reference = load_source(plan, seed, "fix6")
        for arm, name in CONTROLS.items():
            receipt, arrays = (base_receipt, reference) if arm == "F" else load_source(plan, seed, name)
            rows = score_rows(cases, arm, plan["geometry"], arrays, rng_offset=plan["rng_offset"])
            compare_prefix(plan, reference, arrays, rows)
            for row, source in zip(rows, receipt["rows"]):
                if (row["terminal_success"] != source["terminal_success"]
                        or row["planned_switch_step"] != source["switch_step"]):
                    raise ValueError(f"The source result for {row['episode_id']} {arm} contradicts its trace.")
                row["reused_transfer_control"] = True
            yield (seed, arm), rows


def summarize(pairs):
    normalized = [dict(pair, fix6=pair["F"]) for pair in pairs]
    return dict(n=len(pairs), recovered=sum(pair["F"]["stable_within_60"] for pair in pairs),
                arms={arm: dict(success=sum(pair[arm]["terminal_success"] for pair in pairs),
                                handoffs=sum(pair[arm]["handoff_step"] is not None for pair in pairs),
                                failed_before_switch=sum(pair[arm]["failed_before_switch"] for pair in pairs),
                                phases={event: dict(Counter(pair[arm][f"{event}_phase"] for pair in pairs
                                                            if pair[arm][f"{event}_phase"] is not None))
                                        for event in EVENTS}) for arm in ARMS},
                comparisons={arm: effect(normalized, "D0", arm) for arm in (*DELAYS, "W", "F", "S") if arm != "D0"})


def write_report(out, plan, completed):
    smoke = plan["profile"] == "smoke"
    controls = dict(saved_controls(plan))
    reports = {(job["seed"], job["arm"]): completed[job["name"]]["rows"]
               for job in plan["jobs"] if job["name"] in completed}
    legacy = {key: rows for key, rows in reports.items() if key[1] == LEGACY_D0}
    rows_by_arm = ({key: rows for key, rows in reports.items() if key[1] in ARMS} if smoke else {**controls, **reports})
    rows = []
    by_id = defaultdict(dict)
    parity = Counter()
    legacy_parity = Counter()
    for (seed, arm), group in sorted(rows_by_arm.items()):
        for row in group:
            if (smoke and arm in CONTROLS) or (arm == "D0" and (seed, arm) in reports):
                old = controls[seed, arm][row["env"]]
                counts = (parity, legacy_parity) if arm == "D0" and (seed, LEGACY_D0) in legacy else (parity,)
                references = (old, legacy[seed, LEGACY_D0][row["env"]]) if len(counts) == 2 else (old,)
                for comparison, reference in zip(counts, references):
                    for field in PARITY_FIELDS:
                        comparison[f"{arm}_{field}"] += row[field] != reference[field]
                        if row["decision_kind"] == "signal":
                            comparison[f"{arm}_{field}_signal"] += row[field] != reference[field]
            if row["arm"] in by_id[row["episode_id"]]:
                raise ValueError(f"Duplicate result for {row['episode_id']} {arm}.")
            by_id[row["episode_id"]][arm] = row
            rows.append(row)

    finished = len(completed) == len(plan["jobs"])
    all_pairs = [arms for arms in by_id.values() if set(arms) == set(ARMS)]
    signals = [pair for pair in all_pairs if pair["F"]["decision_kind"] == "signal"]
    eligible = [pair for pair in signals if not pair["F"]["transfer_unmatched"]
                and all(row["matched_at_decision"] for row in pair.values())]
    selected = [pair for pair in eligible if pair["F"]["selected"]]
    warnings = []
    if finished and len(all_pairs) != len(plan["cases"]):
        warnings.append("완료 기록에 빠진 회차가 있습니다.")
    if smoke and finished:
        if any(count for key, count in parity.items() if "switch_step" in key or "handoff_step" in key):
            warnings.append("재생한 비교군에서 기존 실행과 다른 전환 시점이 있습니다.")
        if legacy_parity["D0_handoff_step"] or legacy_parity["D0_terminal_success_signal"]:
            warnings.append("즉시 B가 같은 시드에서 기존 코드와 신호 사례의 전환 또는 성공이 다릅니다.")
        if len(eligible) != len(signals):
            warnings.append("불안정 신호 시점이 일치하지 않은 사례가 있습니다.")
        if any(row["first_prefix_difference_step"] is not None for row in rows if row["arm"] == "F"):
            warnings.append("Fix6 고정 입력 재생에서 궤적 차이가 있습니다.")
        if not any(row["failed_before_switch"] for row in rows if row["arm"] in DELAYS):
            warnings.append("전환 전 종료 처리 검증에 쓸 사례가 없습니다.")
        if any(pair[arm]["handoff_step"] != pair["D0"]["handoff_step"]
               for pair in all_pairs if pair["F"]["decision_kind"] != "signal" for arm in DELAYS):
            warnings.append("신호가 없는 회차에서 지연군이 기존 공통 전환 규칙과 다릅니다.")
        if any(row["handoff_step"] is not None and row["handoff_step"] != schedule(row, row["arm"]) for row in rows):
            warnings.append("계획과 다른 스텝에 전환한 회차가 있습니다.")

    historical_repeat = {}
    for label, group in (("natural", eligible), ("selected", selected)):
        pairs = [dict(fix6=pair["F"], fresh=pair["D0"], archived=controls[pair["D0"]["seed"], "D0"][pair["D0"]["env"]])
                 for pair in group]
        historical_repeat[label] = effect(pairs, "archived", "fresh")
    summary = dict(finished=finished, completed_batches=len(completed), expected_batches=len(plan["jobs"]),
                   comparisons_against_transfer=dict(parity), comparisons_against_legacy_rerun=dict(legacy_parity),
                   d0_repeat=historical_repeat, all_starts=len(all_pairs), signal_cases=len(signals),
                   historical_mismatches=sum(bool(pair["F"]["transfer_unmatched"]) for pair in signals),
                   new_mismatches=sum(not all(row["matched_at_decision"] for row in pair.values()) for pair in signals
                                      if not pair["F"]["transfer_unmatched"]),
                   prefix_differences={arm: sum(row["first_prefix_difference_step"] is not None for row in rows
                                                 if row["arm"] == arm) for arm in ARMS},
                   branches=dict(Counter(pair["F"]["decision_kind"] for pair in all_pairs)), warnings=warnings,
                   natural=summarize(eligible), selected=summarize(selected))
    write_csv(out / "episodes.csv", rows, ["episode_id", "arm", "terminal_success"])
    atomic_json(out / "summary.json", summary)

    title = "소규모 검증" if smoke else "개발 평가"
    lines = [f"# 2단계 전환 지연 실험 · {title}", "",
             f"- 완료 배치 {len(completed)}/{len(plan['jobs'])}, 모든 비교군이 있는 시작 상태 {len(all_pairs)}개.",
             f"- 불안정 신호 {len(signals)}개, 상태 일치 {len(eligible)}개 "
             f"(기존 불일치 {summary['historical_mismatches']}개, 이번 재생 불일치 {summary['new_mismatches']}개).",
             f"- 안정 인계가 먼저인 회차 {summary['branches'].get('stable_first', 0)}개, "
             f"전환 조건이 없었던 회차 {summary['branches'].get('no_decision', 0)}개.",
             "- 요청 프레임과 실제 충격 프레임, 전환 전후 사건과 상태 불일치 사유는 `episodes.csv`에 기록했습니다."]
    if smoke:
        if legacy:
            lines.append("- 기존 평가 코드를 다시 실행해 같은 기록에 두 성공 판정을 적용했고, 전체 일치를 확인했습니다.")
            lines.append(f"- 기존 코드 재실행 대비 D0의 전환 시점 차이는 {legacy_parity['D0_handoff_step']}개, "
                         f"신호 사례의 성공 차이는 {legacy_parity['D0_terminal_success_signal']}개, "
                         f"전체 성공 차이는 {legacy_parity['D0_terminal_success']}개.")
        if any(arm == "D0" for _, arm in reports):
            lines.append(f"- 저장된 기존 평가 대비 D0의 전환 시점 차이는 {parity['D0_handoff_step']}개, "
                         f"신호 사례의 성공 차이는 {parity['D0_terminal_success_signal']}개, "
                         f"전체 성공 차이는 {parity['D0_terminal_success']}개.")
    else:
        lines += ["- Fix6, Sham과 안정 후 B의 기존 궤적을 같은 슬롯에서 재사용하고, 즉시 B는 이번에 다시 실행했습니다.",
                  "- 같은 스텝·슬롯에는 같은 난수를 사용했습니다. 후속 난수는 시작 상태마다 한 번 평가했습니다.",
                  "- 구간은 평가 시드 단위로 재표집한 95% 부트스트랩 신뢰구간입니다."]
        repeat = historical_repeat["selected"]
        if repeat is not None:
            lines.append(f"- 선택 사례에서 즉시 B를 다시 실행했을 때 새 실행만 성공 {repeat['gained']}회, "
                         f"기존 실행만 성공 {repeat['lost']}회, 차이 {interval(repeat)}.")
    lines.extend(f"- 확인 필요 · {warning}" for warning in warnings)
    for label, group, values in (("개발용으로 뽑은 사례", selected, summary["selected"]),
                                 ("상태가 일치한 모든 신호 사례", eligible, summary["natural"])):
        if not group or (smoke and label == "개발용으로 뽑은 사례"):
            continue
        n, recovered = values["n"], values["recovered"]
        lines += ["", f"## {label} {n}개", "", f"Fix6가 60스텝 안에 안정을 되찾은 사례 {recovered}개, "
                  f"그렇지 않은 사례 {n - recovered}개.", "",
                  "| 비교군 | 최종 성공 | 전환 전 종료 | 즉시 B만 성공 | 이 비교군만 성공 | 둘 다 성공 | 둘 다 실패 | 즉시 B 대비 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm in ARMS:
            arm_stats = values["arms"][arm]
            paired = values["comparisons"].get(arm)
            gains, losses = (paired["gained"], paired["lost"]) if paired else (0, 0)
            both = arm_stats["success"] - gains
            neither = n - both - gains - losses
            lines.append(f"| {arm} | {arm_stats['success']}/{n} ({arm_stats['success']/n:.1%}) | "
                         f"{arm_stats['failed_before_switch']} | {losses} | {gains} | {both} | {neither} | {interval(paired)} |")
        lines += ["", "| 비교군 | 전환 대기 중 놓침 / 바닥 접촉 / 낙상 | 전환 후 놓침 / 바닥 접촉 / 낙상 |",
                  "| --- | ---: | ---: |"]
        for arm in ARMS:
            phases = values["arms"][arm]["phases"]
            waiting, after = (" / ".join(str(phases[event].get(phase, 0)) for event in EVENTS)
                              for phase in ("while_waiting", "after_switch"))
            lines.append(f"| {arm} | {waiting} | {after} |")

    if eligible:
        lines += ["", "## 요청 프레임과 실제 충격", "",
                  "| 요청 | 선택 사례 | 전체 일치 사례 | 실제 최소 / 중앙값 / 최대 | 대각선 D0 / D10 성공 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for frame in sorted({row["F"]["requested_pulse_frame"] for row in eligible}):
            group = [row for row in eligible if row["F"]["requested_pulse_frame"] == frame]
            actual = [row["F"]["applied_frame"] for row in group]
            diagonal = [row for row in group if row["F"]["heading_center_deg"] % 90 == 45]
            diagonal_success = " / ".join(f"{sum(row[arm]['terminal_success'] for row in diagonal)}/{len(diagonal)}"
                                          for arm in ("D0", "D10"))
            lines.append(f"| {frame} | {sum(row['F']['selected'] for row in group)} | {len(group)} | "
                         f"{min(actual)} / {median(actual):g} / {max(actual)} | {diagonal_success} |")
    if not smoke:
        lines.extend(["", "시점·방향과 여러 지연의 비교는 개발용 탐색 결과입니다."])
    temporary = out / "REPORT.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(out / "REPORT.md")
    return summary
