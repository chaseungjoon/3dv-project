"""Summarize the paired A/B and the full-episode guardrails on CPU."""
import csv
import json

import numpy as np

from core import ARMS, atomic_json


CELLS = ("post_grasp", "full_clean", "full_perturbed")
METRICS = ("terminal_success", "carry", "position_reached", "fell", "lift", "v1_strict")


def pair_key(row):
    if row["cell"] == "post_grasp":
        return row["snapshot_seed"], row["snapshot_env"], row["seed"]
    return row["seed"], row["env"]


def paired_difference(control, terminal, metric):
    left = {pair_key(row): row[metric] for row in control if metric in row}
    right = {pair_key(row): row[metric] for row in terminal if metric in row}
    if not left or len(left) != len(control) or len(right) != len(terminal) or left.keys() != right.keys():
        raise ValueError(f"Evaluation rows do not contain identical paired keys for {metric}.")
    groups = {}
    for key, value in left.items():
        groups.setdefault(key[:2], []).append(int(right[key]) - int(value))
    diffs = np.array([np.mean(group) for group in groups.values()])
    rng = np.random.default_rng(812)
    draws = rng.choice(diffs, size=(4000, len(diffs)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(delta=float(diffs.mean()), low=float(low), high=float(high), n_clusters=len(diffs))


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def decide(profile, complete, effects):
    if not complete:
        return "평가 진행 중"
    if profile == "smoke":
        return "실행 검증 완료"
    primary = effects["post_grasp"]["terminal_success"]
    clean = effects["full_clean"]
    if primary["delta"] >= 0.10 and primary["low"] > 0:
        if min(clean[metric]["delta"] for metric in ("lift", "carry", "terminal_success")) < -0.05:
            return "마지막 구간 개선, 전체 과제 성능 하락 점검 필요"
        return "마지막 구간 보상에서 유의미한 개선 관찰"
    if primary["high"] < 0.10:
        return "이번 학습량과 보상에서 +10%p 개선 근거 부족"
    return "결과 보류, 반복 평가 필요"


def write_report(out):
    manifest = json.loads((out / "manifest.json").read_text())
    stages = {}
    for job in manifest["jobs"]:
        path = out / (job["name"] + ".json")
        if path.is_file():
            stages[job["name"]] = json.loads(path.read_text())
    banks = {name: stages.get(f"capture_{name}") for name in ("train", "test")}
    train = {arm: stages.get(f"train_{arm}") for arm in ("control", "terminal")}
    if all(train.values()) and len({(item["added_transitions"], item["bank_sha256"]) for item in train.values()}) != 1:
        raise ValueError("The two training branches used different rollout budgets or starting banks.")
    rows = {arm: {cell: [] for cell in CELLS} for arm in ARMS}
    metrics, effects = {}, {}
    for data in stages.values():
        if data["job"]["kind"] == "evaluate":
            if data["job"]["condition"] == "post_grasp" and data["bank_sha256"] != banks["test"]["sha256"]:
                raise ValueError("The post-grasp evaluation did not use the frozen held-out snapshot bank.")
            for row in data["rows"]:
                rows[data["arm"]][row["cell"]].append(row)
    for cell in CELLS:
        metrics[cell] = {}
        for arm in ARMS:
            sample = rows[arm][cell]
            if not sample:
                continue
            stats = {key: np.mean([row[key] for row in sample]).item() for key in METRICS if key in sample[0]}
            metrics[cell][arm] = dict(n=len(sample), **stats)
        control, terminal = rows["control"][cell], rows["terminal"][cell]
        if control and terminal:
            effects[cell] = {key: paired_difference(control, terminal, key) for key in METRICS if key in control[0]}
    verdict = decide(manifest["profile"], len(stages) == len(manifest["jobs"]), effects)
    short = dict(verdict=verdict, stages_done=len(stages), stages_total=len(manifest["jobs"]),
                 metrics=metrics, effects=effects, snapshots=banks, training=train,
                 stage_seconds={name: data["total_seconds"] for name, data in stages.items()})
    atomic_json(out / "summary.json", short)
    lines = ["# 책 운반 마지막 구간 학습", "", f"**{verdict}**", "",
             f"완료 단계 {len(stages)}/{len(manifest['jobs'])}. 학습 시드 {manifest['train_seed']} 1개.", "",
             "두 학습 조건은 같은 Fix6 체크포인트, 실제 집기 상태 목록과 PPO 학습량을 사용했다. "
             "A는 기존 모방 보상을 쓰고 B는 최종 위치·방향·유지 보상을 추가했다. "
             "세 정책은 시연 마지막 자세를 유지하는 동일한 평가 환경에서 실행했다.", ""]
    for split, data in banks.items():
        if data:
            lines.append(f"- {split} 상태 {data['count']}개 (시드 {', '.join(map(str, data['seeds']))}).")
    for arm, data in train.items():
        if data:
            lines.append(f"- {arm} 학습 {data['added_transitions']:,} 스텝. "
                         f"이번 구간 {data['segment_epochs']} epoch에 {data['elapsed_seconds'] / 60:.1f}분.")
    names = {"post_grasp": "실제 집기 이후 시작", "full_clean": "처음부터 시작", "full_perturbed": "책 초기 자세 교란"}
    for cell in CELLS:
        lines += ["", f"## {names[cell]}", "",
                  "| 정책 | 회차 | 최종 성공 | 운반 | 10cm 도달 | 들기 | 낙상 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, stats in metrics[cell].items():
            cells = [percent(stats.get(k)) for k in ("terminal_success", "carry", "position_reached", "lift", "fell")]
            lines.append(f"| {arm} | {stats['n']} | " + " | ".join(cells) + " |")
        if cell in effects:
            item = effects[cell]["terminal_success"]
            lines += ["", f"최종 성공률 B−A는 {item['delta']*100:+.1f}%p. "
                      f"95% 신뢰구간 {item['low']*100:+.1f}~{item['high']*100:+.1f}%p."]
    lines += ["", "최종 성공은 책을 든 채 위치 10cm와 방향 30° 이내를 연속 10스텝 유지한 경우다. "
              "실제 집기 이후 비교는 원본 상태 단위로 묶어 신뢰구간을 계산했다. "
              "실물 접촉 대신 책 높이와 손목 거리를 확인했다."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if any(rows["fix6"].values()) or any(rows["control"].values()) or any(rows["terminal"].values()):
        fields = ["arm", "cell", "seed", "env", "snapshot_seed", "snapshot_env", "snapshot_phase",
                  "terminal_success", "carry", "position_reached", "fell", "best_distance", "lift", "v1_strict"]
        with (out / "episodes.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fields)
            writer.writeheader()
            for arm in ARMS:
                for cell in CELLS:
                    writer.writerows(dict(arm=arm, **row) for row in rows[arm][cell])
    return short
