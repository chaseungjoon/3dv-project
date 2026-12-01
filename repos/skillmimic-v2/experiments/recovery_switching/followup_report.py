"""Describe where D0 and D5 both failed and count independent reruns of the D5-only cases."""
from collections import Counter, defaultdict
from math import cos, radians

import numpy as np

from confirm_config import PRIMARY_ARMS, atomic_json
from smoke_report import write_csv
from timing_sim import goal_masks


CATEGORIES = {
    "floor": "책이 바닥에 닿아 종료",
    "fall": "로봇이 넘어져 종료",
    "floor_and_fall": "바닥 접촉과 낙상이 같은 스텝에 발생",
    "unheld": "마지막 스텝에 책 보유 기준 미달",
    "position": "책을 든 상태에서 목표 위치 미달",
    "rotation": "책을 든 상태에서 목표 방향 미달",
    "neither": "책을 든 상태에서 목표 위치와 방향 모두 미달",
    "separate": "위치와 방향을 서로 다른 때에만 충족",
    "short_hold": "목표 자세를 맞췄으나 10스텝 연속 유지 실패",
}
GRIP_RELATED = {"floor", "floor_and_fall", "unheld"}


def classify(arrays, row, geometry):
    slot = row["env"]
    begin = row["first_unstable_step"]
    end = row["episode_end_step"]
    stop = len(arrays["alive"]) if end is None else end + 1
    book, rotation, wrist, alive = (arrays[key][begin:stop, slot] for key in ("book", "rot", "wrist_d", "alive"))
    held = alive & (wrist <= .30) & (book[:, 2] >= geometry["desk_top"] + .05)
    goal, _, _ = goal_masks(book, rotation, wrist, alive, geometry)
    position = np.linalg.norm(book - geometry["endpoint"], axis=-1) <= .10
    dot = np.maximum(np.abs(rotation @ geometry["endpoint_rotation"]),
                     np.abs(rotation @ geometry["endpoint_rotation_symmetric"]))
    orientation = dot >= cos(radians(15))
    floor, fall = (end is not None and row[event] == end for event in ("first_floor_step", "first_fall_step"))
    if end is not None and not (floor or fall):
        raise ValueError(f"Terminal reason is missing for {row['episode_id']} {row['arm']}.")
    achievements = bool((held & position).any()), bool((held & orientation).any())
    if floor and fall:
        category = "floor_and_fall"
    elif floor:
        category = "floor"
    elif fall:
        category = "fall"
    elif not held[-1]:
        category = "unheld"
    elif goal.any():
        category = "short_hold"
    else:
        category = {(False, True): "position", (True, False): "rotation", (False, False): "neither",
                    (True, True): "separate"}[achievements]
    return dict(episode_id=row["episode_id"], arm=row["arm"], category=category,
                held_at_end=bool(held[-1]), hit_position_while_held=achievements[0],
                hit_orientation_while_held=achievements[1], hit_both_while_held=bool(goal.any()),
                first_grip_loss_step=row["first_grip_loss_step"], first_floor_step=row["first_floor_step"],
                first_fall_step=row["first_fall_step"], episode_end_step=end)


def failures(out, source, plan, pairs, completed):
    by_batch = defaultdict(list)
    for pair in pairs:
        for arm in PRIMARY_ARMS:
            row = pair[arm]
            by_batch[f"seed_{row['seed']}_{arm}"].append(row)
    rows = []
    for batch, group in sorted(by_batch.items()):
        with np.load(source / completed[batch]["trace"], allow_pickle=False) as trace:
            arrays = {key: trace[key] for key in ("book", "rot", "wrist_d", "alive")}
        rows.extend(classify(arrays, row, plan["geometry"]) for row in group)
    expected_keys = {(pair["F"]["episode_id"], arm) for pair in pairs for arm in PRIMARY_ARMS}
    if len(rows) != len(expected_keys) or {(row["episode_id"], row["arm"]) for row in rows} != expected_keys:
        raise ValueError("Failure categories do not cover the original pairs exactly once.")
    counts = {arm: dict(Counter(row["category"] for row in rows if row["arm"] == arm)) for arm in PRIMARY_ARMS}
    categories = defaultdict(dict)
    for row in rows:
        categories[row["episode_id"]][row["arm"]] = row["category"]
    same = Counter(values["D0"] for values in categories.values() if values["D0"] == values["D5"])
    grip_both = sum(all(values[arm] in GRIP_RELATED for arm in PRIMARY_ARMS) for values in categories.values())
    data = dict(pairs=len(pairs), counts=counts, same_category=dict(same), grip_related_both=grip_both)
    write_csv(out / "failure_episodes.csv", rows, ["episode_id", "arm", "category"])
    atomic_json(out / "failure_summary.json", data)
    return data


def outcome_name(a, b):
    return {(True, False): "d0_only", (False, True): "d5_only", (True, True): "both", (False, False): "neither"}[a, b]


def write_report(out, plan, diagnosis, results):
    repetitions = defaultdict(dict)
    flat = []
    for job in plan["jobs"]:
        if job["name"] in results:
            for row in results[job["name"]]["rows"]:
                group = repetitions[row["episode_id"], row["repeat"]]
                if row["arm"] in group:
                    raise ValueError(f"Duplicate repeat result for {row['episode_id']}.")
                group[row["arm"]] = row
                flat.append(row)
    counts = Counter()
    per_episode = defaultdict(Counter)
    packed = 0
    for (episode_id, _), group in repetitions.items():
        if set(group) != set(PRIMARY_ARMS):
            continue
        packed += 1
        if all(group[arm]["matched_at_decision"] for arm in PRIMARY_ARMS):
            name = outcome_name(*(group[arm]["terminal_success"] for arm in PRIMARY_ARMS))
        else:
            name = "unmatched"
        counts[name] += 1
        per_episode[episode_id][name] += 1
    write_csv(out / "repeats.csv", flat, ["episode_id", "arm", "repeat"])
    cases = {case["episode_id"]: dict(per_episode[case["episode_id"]]) for case in plan["cases"]}
    summary = dict(failure=diagnosis, repeat=dict(targets=len(cases), paired=packed, outcomes=dict(counts),
                                                  by_episode=cases, completed_batches=len(results),
                                                  total_batches=len(plan["jobs"])))
    atomic_json(out / "summary.json", summary)
    lines = ["# 3단계 · 실패 원인과 5스텝 대기 재검사", "", "## 두 방식이 모두 실패한 회차", "",
             f"{diagnosis['pairs']}개 시작 상태를 방식별로 한 번씩 집계했습니다. 먼저 기록된 종료 사건을 확인하고, "
             "300스텝을 채운 회차는 마지막 책 보유 여부와 목표의 위치·방향·유지 기준으로 나눴습니다.", "",
             "| 실패 때 기록된 상태 | 즉시 B | 5스텝 대기 | 두 방식이 같은 경우 |",
             "| --- | ---: | ---: | ---: |"]
    for category, label in CATEGORIES.items():
        a, b = (diagnosis["counts"][arm].get(category, 0) for arm in PRIMARY_ARMS)
        lines.append(f"| {label} | {a} | {b} | {diagnosis['same_category'].get(category, 0)} |")
    lines += ["", f"두 방식 모두 바닥 접촉 또는 마지막 책 보유 기준 미달로 끝난 상태는 "
              f"{diagnosis['grip_related_both']}/{diagnosis['pairs']}개입니다. 회차에서 관측한 종료 상태를 집계했습니다.",
              "", "## 5스텝 대기에서만 성공했던 회차의 재검사", "",
              f"원래 5스텝 대기에서만 성공했던 {len(cases)}개 상태를 세 번씩 다시 평가합니다. "
              "즉시 B와 대기 B에 같은 스텝별 행동 난수를 적용했습니다. 선택한 상태 밖의 슬롯은 기록된 Fix6 행동을 적용했습니다.",
              f"- 완료 배치 {len(results)}/{len(plan['jobs'])}, 짝지은 반복 {packed}회.",
              f"- 즉시 B만 성공 {counts['d0_only']}회, 대기만 성공 {counts['d5_only']}회, "
              f"둘 다 성공 {counts['both']}회, 둘 다 실패 {counts['neither']}회, 상태 불일치 {counts['unmatched']}회.",
              "", "| 원본 회차 | 즉시 B만 | 대기만 | 둘 다 성공 | 둘 다 실패 | 상태 불일치 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for episode_id, totals in cases.items():
        nums = " | ".join(str(totals.get(key, 0)) for key in ("d0_only", "d5_only", "both", "neither", "unmatched"))
        lines.append(f"| {episode_id} | {nums} |")
    lines += ["", "이 반복은 기존에 대기만 성공한 상태의 재현성을 확인합니다. 전체 신호 상태에서 예상하는 개선 폭은 별도 표본이 필요합니다."]
    tmp = out / "REPORT.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "REPORT.md")
