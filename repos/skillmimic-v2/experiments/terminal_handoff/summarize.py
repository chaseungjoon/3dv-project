"""Paired end-to-end outcomes and diagnostics for live policy handoffs."""
import csv
import io
import json
import os

import numpy as np

from protocol import ARMS, CELLS, atomic_json
from report import paired_difference


METRICS = ("terminal_success", "lift", "carry", "position_reached")
AFTER_METRICS = ("post_switch_success", "early_grip_loss", "early_fall")


def atomic_text(path, contents):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(contents)
    temp.replace(path)


def rate(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return sum(values) / len(values) if values else None


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def contrasts(by_arm, field):
    return {f"{b}_minus_{a}": paired_difference(by_arm[a], by_arm[b], field)
            for a, b in (("fix6", "sham"), ("fix6", "handoff"), ("sham", "handoff"))}


def summarize_cell(data):
    rows = [row for item in data for row in item["rows"]]
    by_arm = {arm: [row for row in rows if row["arm"] == arm] for arm in ARMS}
    if not rows:
        return None
    source = by_arm["fix6"]
    common = {
        "episodes": len(source),
        "handoffs": sum(row["switch_step"] is not None for row in source),
        "impulses": sum(row["impulse_step"] is not None for row in source),
        "disrupted": sum(row["disrupted"] for row in source),
        "sham_action_max_difference": max(item["sham_action_max_difference"] for item in data),
    }
    counts = [row["switch_step"] for row in source if row["switch_step"] is not None]
    common["median_switch_step"] = float(np.median(counts)) if counts else None
    p95 = {}
    for name in ("book_drift", "root_drift", "book_angle_drift", "dof_drift", "history_drift"):
        values = [row[name] for row in source if row[name] is not None]
        p95[name] = float(np.percentile(values, 95)) if values else None
    common["paired_drift_p95"] = p95
    result = dict(coverage=common, arms={}, contrasts=contrasts(by_arm, "terminal_success"))
    for arm, group in by_arm.items():
        result["arms"][arm] = {key: rate(group, key) for key in (*METRICS, *AFTER_METRICS)}
    for name, field in (("switches", "switch_step"), ("impulses", "impulse_step"), ("disrupted", "disrupted")):
        # Cohorts are defined using the source branch and chosen prior to the policy comparison.
        selected = ({(row["seed"], row["env"]) for row in source if row[field] is not None}
                    if field != "disrupted" else {(row["seed"], row["env"]) for row in source if row[field]})
        if selected:
            sub = {arm: [row for row in group if (row["seed"], row["env"]) in selected]
                   for arm, group in by_arm.items()}
            result[name] = dict(n=len(selected), rates={arm: rate(group, "terminal_success")
                                                       for arm, group in sub.items()},
                                contrasts=contrasts(sub, "terminal_success"))
    return result


def verdict(profile, complete, metrics):
    if not complete:
        return "평가 진행 중"
    if profile == "smoke":
        return "축소 실행 검증 완료"
    clean = metrics["clean"]
    if not clean["coverage"]["handoffs"]:
        return "정상 조건에서 인계 기준을 충족한 회차 없음"
    comp = clean["contrasts"]
    direct = comp["handoff_minus_fix6"]
    via_sham = comp["handoff_minus_sham"]
    if abs(comp["sham_minus_fix6"]["delta"]) > 0.05:
        return "같은 Fix6 인계 대조에서 차이가 커 재현성 확인 필요"
    if direct["delta"] >= 0.10 and direct["low"] > 0 and via_sham["low"] > 0:
        return "인계로 정상 전체 과제 성공률 개선"
    if direct["high"] < 0.10:
        return "이번 인계 규칙에서 정상 전체 성공률 +10%p 개선 근거 부족"
    return "정상 전체 성공률 개선 판단 보류"


def write_report(out, manifest, completed):
    metrics = {cell: summarize_cell([value for value in completed.values() if value["job"]["cell"] == cell])
               for cell in CELLS}
    decision = verdict(manifest["profile"], len(completed) == len(manifest["jobs"]), metrics)
    result = dict(decision=decision, stages_done=len(completed), stages_total=len(manifest["jobs"]), metrics=metrics,
                  stage_seconds={name: item["elapsed_seconds"] for name, item in completed.items()})
    atomic_json(out / "summary.json", result)
    lines = [
        "# Fix6에서 마지막 구간 정책으로 인계", "", f"**{decision}**", "",
        f"완료 배치 {len(completed)}/{len(manifest['jobs'])}. 각 회차는 시연 프레임 2에서 시작한다.", "",
        "Fix6 그대로 진행, 같은 Fix6로 인계, 마지막 구간 정책으로 인계를 같은 시드와 공통 행동 잡음에서 비교했다. "
        "인계 때는 시뮬레이터 상태와 관측 이력이 이어진다. 인계하지 못한 회차도 전체 성공률에 포함했다.",
    ]
    for cell, title in (("clean", "정상 시작"), ("impulse", "집기 이후 충격")):
        lines += ["", f"## {title}", ""]
        score = metrics[cell]
        if score is None:
            lines.append("완료된 배치가 아직 없다.")
            continue
        cov = score["coverage"]
        lines.append(f"정책당 {cov['episodes']}회, 인계 {cov['handoffs']}회, "
                     f"충격 적용 {cov['impulses']}회, 충격 뒤 이탈·보유 상실 관측 {cov['disrupted']}회.")
        lines += ["", "| 정책 | 최종 성공 | 들기 | 운반 | 목표 10cm 도달 | 인계 직후 보유 상실 | 인계 직후 낙상 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, stats in score["arms"].items():
            values = [pct(stats[key]) for key in (*METRICS, "early_grip_loss", "early_fall")]
            lines.append(f"| {arm} | " + " | ".join(values) + " |")
        lines += ["", "| 전체 성공률 차이 | 차이 | 짝지은 95% 신뢰구간 |", "| --- | ---: | ---: |"]
        for name, diff in score["contrasts"].items():
            lines.append(f"| {name.replace('_minus_', ' − ')} | {diff['delta']*100:+.1f}%p | "
                         f"[{diff['low']*100:+.1f}, {diff['high']*100:+.1f}]%p |")
        for label, key in (("인계 가능한 회차", "switches"), ("충격을 실제 가한 회차", "impulses"),
                           ("충격 후 이탈·보유 상실을 관측한 회차", "disrupted")):
            group = score.get(key)
            if group:
                r = group["rates"]
                lines += ["", f"{label} {group['n']}개에서 최종 성공률은 Fix6 {pct(r['fix6'])}, "
                          f"같은 Fix6 인계 {pct(r['sham'])}, 새 정책 인계 {pct(r['handoff'])}."]
        if cov["handoffs"]:
            drift = cov["paired_drift_p95"]
            lines += ["", f"인계 스텝 중앙값 {cov['median_switch_step']:.0f}. "
                      f"인계 직전 복제 환경 간 차이의 95백분위는 책 {100*drift['book_drift']:.2f}cm, "
                      f"몸 {100*drift['root_drift']:.2f}cm. "
                      f"같은 관측을 넣은 Fix6↔Fix6 행동 오차 최대 {cov['sham_action_max_difference']:.2g}."]
    lines += [
        "", "## 판정 기준", "",
        "- 최종 성공은 책을 든 채 목표 위치 10cm·방향 30° 이내를 10스텝 연속 유지하는 것이다.",
        "- 인계 직후 지표는 인계 이후 20스텝을 본다. 보유 상실은 책 높이 또는 손목 거리 기준을 3스텝 연속 벗어났을 때다.",
        "- 충격 뒤 이탈·보유 상실은 충격 이후 20스텝에 10cm 추적 오차 또는 보유 기준 위반이 3스텝 연속 관측된 경우다.",
        "- 정상 전체 성공률의 초기 판단 기준은 원본 대비 +10%p이며, 원본과 같은 정책 인계 대조를 상대로 신뢰구간 하한이 0을 넘어야 한다.",
        "- 이번 평가는 기존 Fix6와 마지막 구간 체크포인트를 사용하며, 신뢰구간은 짝지은 평가 회차를 기준으로 한다.",
    ]
    atomic_text(out / "REPORT.md", "\n".join(lines) + "\n")
    rows = [row for job in completed.values() for row in job["rows"]]
    if rows:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(out / "episodes.csv", output.getvalue())
