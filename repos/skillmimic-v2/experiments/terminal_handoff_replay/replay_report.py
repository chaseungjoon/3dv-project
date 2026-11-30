"""All-start and pre-switch-matched effects for the same-slot evaluation."""
import csv
import io

import numpy as np

from replay_config import ARMS, CELLS, MATCH_LIMITS, atomic_json, stem
from summarize import atomic_text, contrasts, pct, rate, summarize_cell


def batches(manifest, completed):
    """Track arm completions separately and only compare full triplets."""
    result = {cell: [] for cell in CELLS}
    for job in manifest["jobs"]:
        if job["arm"] != "fix6":
            continue
        key = stem(job)
        names = [f"{key}_{arm}" for arm in ARMS]
        if all(name in completed for name in names):
            group = [completed[name] for name in names]
            result[job["cell"]].append(dict(
                rows=[row for arm in group for row in arm["rows"]],
                sham_action_max_difference=group[1]["sham_action_max_difference"],
            ))
    return result


def check_matched(data):
    rows = [row for triplet in data for row in triplet["rows"]]
    arm = {name: [row for row in rows if row["arm"] == name] for name in ARMS}
    eligible = {(row["seed"], row["env"]) for row in arm["fix6"] if row["switch_step"] is not None}
    match = eligible.copy()
    for name in ("sham", "handoff"):
        match &= {(row["seed"], row["env"]) for row in arm[name] if row["matched_pre_switch"]}
    subsets = {name: [row for row in records if (row["seed"], row["env"]) in match]
               for name, records in arm.items()}
    drifts = {}
    for name in ("sham", "handoff"):
        values = [row for row in arm[name] if row["switch_step"] is not None]
        drifts[name] = {
            field: float(np.percentile([row[field] for row in values], 95)) if values else None
            for field in ("book_drift", "root_drift", "book_angle_drift", "dof_drift", "history_drift",
                          "book_speed_drift", "phase_drift")
        }
    return dict(eligible=len(eligible), matched_n=len(match), matched_share=len(match) / len(eligible) if eligible else 0,
                drift_p95_by_arm=drifts,
                max_initial_book_drift=max(row["initial_book_drift"] for row in rows),
                max_initial_root_drift=max(row["initial_root_drift"] for row in rows),
                rates={name: rate(values, "terminal_success") for name, values in subsets.items()},
                contrasts=contrasts(subsets, "terminal_success") if match else {})


def verdict(profile, complete):
    if not complete:
        return "평가 진행 중"
    if profile == "smoke":
        return "동일 슬롯 재생 실행 검증 완료"
    return "동일 슬롯 재생 평가 완료"


def write_report(out, manifest, completed):
    grouped = batches(manifest, completed)
    summary = {}
    for cell, data in grouped.items():
        if data:
            full = summarize_cell(data)
            # The shared paired-environment reporter measures drift on the source row only.
            # Same-slot drift comes from each replay and is reported under matching instead.
            del full["coverage"]["paired_drift_p95"]
            summary[cell] = dict(all=full, matching=check_matched(data))
    complete = len(completed) == len(manifest["jobs"])
    heading = verdict(manifest["profile"], complete)
    atomic_json(out / "summary.json", dict(
        decision=heading, stages_done=len(completed), stages_total=len(manifest["jobs"]), metrics=summary,
        stage_seconds={name: item["elapsed_seconds"] for name, item in completed.items()}))
    lines = [
        "# 같은 시뮬레이터 슬롯에서 정책 인계 검증", "", f"**{heading}**", "",
        f"완료 {len(completed)}/{len(manifest['jobs'])}개 정책·시드 실행.", "",
        "각 시드에서 원본 Fix6의 행동과 충격을 기록했다. 두 비교군은 별도 시뮬레이터 프로세스에서 같은 슬롯으로 "
        "시작해 인계 직전까지 그 행동과 충격을 재생했다. 인계 때 정책과 관측 정규화만 교체했다.",
    ]
    titles = {"clean": "정상 시작", "impulse": "집기 이후 충격"}
    for cell in CELLS:
        lines += ["", f"## {titles[cell]}", ""]
        if cell not in summary:
            lines.append("세 정책을 모두 완료한 시드가 아직 없다.")
            continue
        result = summary[cell]
        full, quality = result["all"], result["matching"]
        c = full["coverage"]
        lines += [
            f"전체 시작은 정책당 {c['episodes']}회. 인계 직전까지 기준에 맞게 일치한 상태는 "
            f"인계 예정 {quality['eligible']}회 중 {quality['matched_n']}회({pct(quality['matched_share'])}).",
            f"같은 관측을 넣은 Fix6↔Fix6 행동 최대 차이 {c['sham_action_max_difference']:.2g}.",
            "",
            "| 정책 | 전체 최종 성공 | 인계 상태 일치 회차의 최종 성공 | 목표 10cm 도달 | 인계 직후 보유 상실 | 인계 직후 낙상 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, stats in full["arms"].items():
            values = (stats["terminal_success"], quality["rates"][arm], stats["position_reached"],
                      stats["early_grip_loss"], stats["early_fall"])
            lines.append(f"| {arm} | " + " | ".join(pct(x) for x in values) + " |")
        lines += ["", "| 짝지은 비교 | 전체 차이 (95% 신뢰구간) | 상태 일치 회차 차이 (95% 신뢰구간) |",
                  "| --- | ---: | ---: |"]
        for key, diff in full["contrasts"].items():
            def interval(d):
                return "—" if d is None else f"{d['delta']*100:+.1f}%p [{d['low']*100:+.1f}, {d['high']*100:+.1f}]"
            lines.append(f"| {key.replace('_minus_', ' − ')} | {interval(diff)} | {interval(quality['contrasts'].get(key))} |")
        if quality["eligible"]:
            for arm, drift in quality["drift_p95_by_arm"].items():
                lines += ["", f"{arm}의 인계 직전 차이 95백분위는 책 {100*drift['book_drift']:.2f}cm, "
                          f"몸 {100*drift['root_drift']:.2f}cm, 관측 이력 RMS {drift['history_drift']:.4f}."]
        if full.get("disrupted"):
            sub = full["disrupted"]
            rates = sub["rates"]
            lines += ["", f"충격 후 원본 Fix6에서 이탈·보유 상실을 관측한 {sub['n']}회에 한해 최종 성공률은 "
                      f"원본 {pct(rates['fix6'])}, 같은 정책 인계 {pct(rates['sham'])}, 새 정책 인계 {pct(rates['handoff'])}."]
    lines += [
        "", "## 해석 기준", "",
        "- 전체 성공률은 인계 조건에 도달하지 않은 경우까지 포함한다.",
        "- 상태 일치 비교는 두 재생 모두에서 인계 전에 살아 있고, 책·몸 위치 2.5cm 이내, "
        "책 속도 차 0.30m/s 이내, 회전 12° 이내, 관절 위치 RMS 0.04rad 및 history RMS 0.06 이내이며 "
        "시연 위상 차이가 0.00001 이하인 경우다.",
        "- 최종 성공은 책을 든 채 목표 위치 10cm와 방향 30° 이내를 10스텝 연속 유지한 경우다.",
        "- 낙상이나 보유 상실은 인계 직후 20스텝에서 집계했다. 새로운 시드의 전체 결과와 상태가 일치한 "
        "회차 결과를 함께 보고, 같은 Fix6 인계 대조군의 차이를 확인한다.",
    ]
    atomic_text(out / "REPORT.md", "\n".join(lines) + "\n")
    rows = [row for stage in completed.values() for row in stage["rows"]]
    if rows:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(out / "episodes.csv", output.getvalue())
