"""Korean report and episode tables for the B switching-interface check."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from interface_config import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CAPTURE_STAGE, FIXED_STAGES, SHAM_ATOL, STAGES,
                              START_FRAME)

ARM_NAMES = dict(F="Fix6 유지", S="Sham(Fix6 사본)", B="B")
BANK_NAMES = dict(fix6="Fix6", B="B")
PATH_NAMES = dict(rollout="원래 평가 경로", policy="전환 런타임 경로")
EXACT = 0.0
RESTORE_LIMIT = 1e-4


def pct(k, n):
    return "–" if not n else f"{100 * k / n:.1f}% ({k}/{n})"


def num(value, digits=3):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, float) and value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e4):
        return f"{value:.2e}"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def nanmedian(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(np.median(values)) if len(values) else None


def bootstrap_difference(per_seed):
    """per_seed: (successes_a, n_a, successes_b, n_b). Point and percentile CI of pooled rate b - a over seeds."""
    per_seed = [item for item in per_seed if item[1] and item[3]]
    if not per_seed:
        return None, None, None
    values = np.asarray(per_seed, dtype=float)
    rate = lambda v: v[..., 2].sum(-1) / v[..., 3].sum(-1) - v[..., 0].sum(-1) / v[..., 1].sum(-1)
    point = float(rate(values))
    if len(values) < 2:
        return point, None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = values[rng.integers(0, len(values), (BOOTSTRAP_DRAWS, len(values)))]
    low, high = np.percentile(rate(draws), [2.5, 97.5])
    return point, float(low), float(high)


def signed(value):
    return "–" if value is None else f"{100 * value:+.1f}%p"


def bank_section(plan, completed):
    lines = ["## A. 사후 파지 bank 재평가", "",
             f"B의 held-out bank `{Path(plan['bank']).name}` ({plan['protocol']['post_grasp']['states']}개 상태)를 "
             f"seed {plan['protocol']['post_grasp']['seeds']}로 {plan['protocol']['post_grasp']['steps']} step씩 "
             "다시 돌렸습니다. 원래 평가 경로는 B 학습 때 평가기와 같고(player에 해당 checkpoint 적재), "
             "전환 런타임 경로는 Fix6를 player에 둔 채 B를 사본 Policy로 실행합니다(전환 실험과 같은 코드).", ""]
    donors = {}
    for arm, key in (("fix6", "fix6"), ("B", "terminal")):
        rows = json.loads(Path(plan["donor_eval"][key]["path"]).read_text())["rows"]
        donors[arm] = {(row["seed"], row["env"]): row for row in rows}
    body, summary = [], {}
    for arm in ("fix6", "B"):
        for path in ("rollout", "policy"):
            data = completed.get(f"bank_{path}_{arm}")
            if data is None:
                body.append([BANK_NAMES[arm], PATH_NAMES[path], "미실행", "", "", "", "", ""])
                continue
            rows = data["rows"]
            donor = donors[arm]
            matched = [donor[(row["seed"], row["env"])] for row in rows]
            original = sum(row["terminal_success"] for row in matched)
            same = sum(row["terminal_success"] == ref["terminal_success"] and row["fell"] == ref["fell"]
                       for row, ref in zip(rows, matched))
            n = len(rows)
            success = sum(row["terminal_success"] for row in rows)
            summary[(arm, path)] = (success, n, original)
            body.append([BANK_NAMES[arm], PATH_NAMES[path], pct(success, n),
                         pct(sum(row["fell"] for row in rows), n), pct(sum(row["carry"] for row in rows), n),
                         pct(sum(row["position_reached"] for row in rows), n), pct(original, n), pct(same, n)])
    lines += table(["정책", "경로", "성공", "낙하", "carry", "위치 도달", "원래 평가 성공(같은 행)",
                    "원래와 성공·낙하 일치"], body)
    lines += ["", "원래 평가 경로는 같은 seed·같은 env 수지만 접촉력 관측의 run 간 차이로 일부 행의 결과가 바뀝니다. "
              "전환 런타임 경로는 행동 noise를 별도 generator로 뽑으므로 행 단위 일치는 기대하지 않습니다. "
              "두 경로 모두 비율로 비교합니다.", ""]
    return lines, summary


def all_checks(plan, completed):
    """(항목, 값, 기준, 통과 여부)"""
    checks = []
    bank = [completed[name] for name in completed if name.startswith("bank_")]
    runtime = [completed[name] for name in completed if not name.startswith("bank_")]
    branches = [data for data in runtime if data["job"]["kind"] == "branch"]

    def add(name, value, rule, ok):
        checks.append((name, value, rule, ok))

    if bank:
        restore = max(max(v for v in check["restore_error"].values()) for data in bank
                      for check in data["restore_checks"])
        add("bank 상태 복원 오차(최대)", num(restore), f"≤ {RESTORE_LIMIT:g}", restore <= RESTORE_LIMIT)
        policy = [data for data in bank if data["job"]["path"] == "policy"]
        if policy:
            obs = max(data["interface"]["restored_obs_max_error"] for data in policy)
            add("복원 직후 관측 = bank 관측(최대 차이)", num(obs), f"≤ {RESTORE_LIMIT:g}", obs <= RESTORE_LIMIT)
            phase = max(data["interface"]["phase_max_error"] for data in policy)
            add("bank 위상 관측 = frame/150(최대 차이)", num(phase), "≤ 1e-6", phase <= 1e-6)
            unchanged = all(data["interface"]["normalizer_count_unchanged"] for data in policy)
            add("평가 중 정규화기 갱신 없음", "예" if unchanged else "아니오", "갱신 없음", unchanged)
        steps = all(data["interface"]["simulator_steps"] == len(data["job"]["seeds"]) * 112 for data in bank)
        add("bank 시뮬레이터 step 수", "seed당 112" if steps else "불일치", "seed당 112", steps)
    every = bank + runtime
    if every:
        used = max(metric(data, "used_equals_clamped_passed_max") for data in every)
        add("PD 목표에 쓰인 행동 = clamp(전달 행동)", num(used), "= 0", used == EXACT)
        over = max(metric(data, "passed_over_env_clip_fraction") for data in every)
        add("전달 행동이 env clip을 넘는 비율", num(over), "정보", None)
        settings = [data["interface"]["settings"] for data in every]
        same = all(item == settings[0] for item in settings)
        add("모든 job의 관측·행동·제어 설정 동일", "예" if same else "아니오", "동일", same)
    if runtime:
        steps = all(metric(data, "simulator_steps") == 300 for data in runtime)
        add("런타임 시뮬레이터 step 수", "300" if steps else "불일치", "= 300", steps)
        fifo = max(metric(data, "history_fifo_max_error") for data in runtime)
        add("history FIFO 이동 오차(최대)", num(fifo), "= 0", fifo == EXACT)
        chosen = max(metric(data, "applied_equals_chosen_max_difference") for data in runtime)
        add("PD에 적용된 행동 = 그 step에 고른 정책의 행동", num(chosen), "= 0", chosen == EXACT)
        calls = all(metric(data, "policy_calls_match_applied_steps") for data in runtime)
        add("정책별 호출 수 = 적용 step 수(제어 1회/시뮬 1 step)", "예" if calls else "아니오",
            "Fix6 = 교체 step, 새 정책 = 300 − 교체 step", calls)
    if branches:
        window = all(metric(data, "next_policy_only_after_switch") for data in branches)
        add("새 정책은 교체 step부터만 사용", "예" if window else "아니오", "예", window)
        phase_error = 0.0
        for data in branches:
            for row, value in zip(data["rows"], data["interface"]["per_slot"]["switch_phase"]):
                if row["switch_step"] is not None:
                    phase_error = max(phase_error, abs(value - min(row["switch_frame"], 149) / 150))
        add("교체 순간 위상 관측 = min(frame,149)/150", num(phase_error), "≤ 1e-6", phase_error <= 1e-6)
        sham = [data for data in branches if data["job"]["arm"] == "S"]
        if sham:
            diff = max(metric(data, "sham_max_difference") for data in sham)
            add("Sham 사본 행동 = Fix6 행동(교체 순간 같은 관측·noise)", num(diff), f"≤ {SHAM_ATOL:g}",
                diff <= SHAM_ATOL)
        rows = [row for data in branches for row in data["rows"]]
        same = sum(row["initial_state_identical"] for row in rows)
        add("시작 상태·관측 = F run(비트 단위)", f"{same}/{len(rows)}", "전부", same == len(rows))
    return checks


def metric(data, key):
    found = data["interface"].get(key, data["interface"].get("checks", {}).get(key))
    if found is None:
        raise KeyError(f"{data['job']['name']} has no {key}.")
    return found


def stage_rows(completed, seeds, stage, arm):
    rows = []
    for seed in seeds:
        data = completed.get(f"seed_{seed}_{arm}")
        if data is not None:
            rows.extend(row for row in data["rows"] if row["stage"] == stage)
    return rows


def stage_label(stage, rows):
    if stage != CAPTURE_STAGE:
        step = FIXED_STAGES[stage]
        return f"{stage} (step {step}, frame {START_FRAME + step - 1})"
    steps = [row["switch_step"] for row in rows if row["switch_step"] is not None]
    if not steps:
        return "capture"
    return f"capture (step 중앙 {int(np.median(steps))}, {min(steps)}–{max(steps)})"


def runtime_section(plan, completed):
    seeds = plan["protocol"]["runtime"]["seeds"]
    lines = ["## B. 정상 Fix6 운반 중 교체", "",
             f"seed {seeds}에서 Fix6를 정상 시작(frame {START_FRAME})부터 교란 없이 closed loop로 돌리고, "
             "정해진 step에서 그대로 두거나(F) 따로 적재한 Fix6 사본(Sham) 또는 B로 바꿉니다. 세 arm은 같은 seed와 "
             "같은 행동 noise를 쓰지만 접촉력 관측이 run마다 달라 비트 단위로 짝지어지지 않으므로, 주 비교는 같은 교체 "
             "경로를 거친 B−Sham입니다. 슬롯은 seed마다 단계에 무작위로 배정했고, capture 단계는 각 arm 자기 궤적에서 "
             "B bank 규칙을 처음 만족한 step에 바꿉니다. 성공률은 교체 순간 살아 있던 슬롯에서 교체 이후 시작된 "
             "10-step 목표 유지로 셉니다. 95% 구간은 평가 seed 단위 bootstrap입니다.", ""]
    body = []
    for stage in STAGES:
        source = stage_rows(completed, seeds, stage, "F")
        if not source:
            continue
        branch = stage_rows(completed, seeds, stage, "B")
        alive = [row for row in source if row["alive_at_switch"]]
        cells = [stage_label(stage, branch or source), len(source), pct(len(alive), len(source)),
                 pct(sum(bool(row["held_at_switch"]) for row in alive), len(alive))]
        for arm in ("F", "S", "B"):
            rows = [row for row in stage_rows(completed, seeds, stage, arm) if row["alive_at_switch"]]
            cells.append(pct(sum(row["success_after_switch"] for row in rows), len(rows)) if rows else "–")
        for base, arm in (("F", "S"), ("S", "B"), ("F", "B")):
            per_seed = []
            for seed in seeds:
                pair = [completed.get(f"seed_{seed}_{name}") for name in (base, arm)]
                if None in pair:
                    continue
                a, b = ([row for row in data["rows"] if row["stage"] == stage and row["alive_at_switch"]]
                        for data in pair)
                per_seed.append((sum(r["success_after_switch"] for r in a), len(a),
                                 sum(r["success_after_switch"] for r in b), len(b)))
            point, low, high = bootstrap_difference(per_seed)
            cells.append(signed(point) + ("" if low is None else f" [{signed(low)}, {signed(high)}]"))
        body.append(cells)
    lines += table(["단계", "슬롯", "F 교체 시 생존", "F 교체 시 파지", "F 성공", "Sham 성공", "B 성공",
                    "Sham−F [95%]", "B−Sham [95%]", "B−F [95%]"], body)
    missing = []
    for arm in ("F", "S", "B"):
        capture = stage_rows(completed, seeds, CAPTURE_STAGE, arm)
        if capture:
            missing.append(f"{ARM_NAMES[arm]} {sum(row['switch_step'] is None for row in capture)}/{len(capture)}")
    if missing:
        lines += ["", "capture 단계에서 B bank 규칙(안정 파지 3 step, 뽑은 frame 이후)을 만족하지 못해 교체 시점이 "
                  "없던 슬롯: " + ", ".join(missing) + ". 이 슬롯은 성공률 분모에서 빠집니다."]
    lines += ["", "### 교체 이후 결과", ""]
    body = []
    for stage in STAGES:
        for arm in ("F", "S", "B"):
            rows = [row for row in stage_rows(completed, seeds, stage, arm) if row["alive_at_switch"]]
            if not rows:
                continue
            n = len(rows)
            body.append([stage, ARM_NAMES[arm], pct(sum(r["success_within_112"] for r in rows), n),
                         pct(sum(r["success_before_switch"] for r in rows), n),
                         pct(sum(r["fall_after_switch"] for r in rows), n),
                         pct(sum(r["floor_after_switch"] for r in rows), n),
                         pct(sum(r["grip_loss_after_switch"] for r in rows), n),
                         pct(sum(r["carry_after_switch"] for r in rows), n),
                         pct(sum(r["reached_after_switch"] for r in rows), n),
                         num(float(np.median([r["steps_alive_after_switch"] for r in rows])), 0)])
    lines += table(["단계", "정책", "112 step 안 성공", "교체 전 이미 성공", "낙하", "바닥", "파지 손실", "carry",
                    "위치 도달", "교체 후 생존 step(중앙)"], body)
    return lines + [""]


def pairing_section(plan, completed):
    seeds = plan["protocol"]["runtime"]["seeds"]
    branches = [completed[f"seed_{seed}_{arm}"] for seed in seeds for arm in ("S", "B")
                if f"seed_{seed}_{arm}" in completed]
    if not branches:
        return []
    rows = [row for data in branches for row in data["rows"]]
    lines = ["## 같은 seed run 사이 비결정성", "",
             "같은 seed·같은 noise로 Fix6를 다시 돌리면 몸·책 상태가 비트 단위로 같아도 관측의 접촉력 값이 run마다 "
             "달라, 정책 행동과 이후 궤적이 갈라집니다(단계 0에서 처음부터 다시 실행한 Fix6가 상태 검사 40건에서 "
             "불일치한 것과 같은 현상). 이 점검의 첫 구현에서 기록 행동을 재생했을 때도 궤적이 갈라졌지만, 기존 고정 "
             "입력 재생은 48/48개를 그대로 재현했으므로 원인은 이 구현 쪽으로 보고 확인하지 않았습니다. "
             "Part B는 모든 arm이 Fix6를 closed loop로 돌리며, F와의 일치는 진단으로만 "
             f"봅니다. 일치 기준은 교체 실험의 matching limit({', '.join(f'{k} {v:g}' for k, v in plan['matching_limits'].items())})입니다.",
             ""]
    first = [row["first_difference_from_reference"] for row in rows]
    never = sum(step is None for step in first)
    diverged = [step for step in first if step is not None]
    lines.append(f"- F와 궤적(책·손목·생존 등)이 처음 달라진 step: 중앙 {num(nanmedian(diverged), 0)}, "
                 f"끝까지 같음 {never}/{len(rows)}.")
    exact = [row["pairing_at_switch"] for row in rows if row["pairing_at_switch"]
             and row["pairing_at_switch"]["physics_identical"]]
    if exact:
        group = {key[4:-4]: max(item[key] for item in exact) for key in exact[0]
                 if key.startswith("obs_") and key.endswith("_max")}
        lines.append(f"- 교체 순간 물리 상태가 F와 비트 단위로 같았던 슬롯 {len(exact)}개에서 관측 그룹별 최대 차이: "
                     + ", ".join(f"{name} {num(value)}" for name, value in group.items()) + ".")
    lines += [""]
    body = []
    for stage in STAGES:
        cells = [stage]
        for arm in ("S", "B"):
            items = [row for data in branches if data["job"]["arm"] == arm for row in data["rows"]
                     if row["stage"] == stage and row["matched_reference_at_switch"] is not None]
            matched = sum(row["matched_reference_at_switch"] for row in items)
            book = nanmedian([row["pairing_at_switch"]["book_m"] for row in items])
            cells += [pct(matched, len(items)), num(book)]
        body.append(cells)
    lines += table(["단계", "Sham: F와 일치", "Sham: 책 위치 차 중앙(m)", "B: F와 일치", "B: 책 위치 차 중앙(m)"], body)
    return lines + [""]


PROBE_COLUMNS = (("z_mean_state", "상태 z 평균"), ("z_max_state", "상태 z 최대"),
                 ("z_over5_state", "상태 |z|>5"), ("z_max_history", "history z 최대"),
                 ("z_max_phase", "위상 z 최대"), ("mu_over1", "|μ|>1"), ("sample_over1", "샘플 |a|>1"))


def probe_section(plan, completed):
    seeds = plan["protocol"]["runtime"]["seeds"]
    lines = ["## 교체 순간 입력 분포와 행동 포화", "",
             "각 정책 자신의 정규화기로 본 관측 z값(슬롯 중앙값)입니다. 기준 행은 B 학습 분포인 bank 시작 상태입니다. "
             "rl_games 정규화기는 z를 ±5로 자르므로 |z|>5 비율은 잘린 입력 비율입니다.", ""]
    reference = completed.get("bank_policy_B") or completed.get("bank_policy_fix6")
    for name, prefix, ref_key in (("B", "next", "terminal"), ("Fix6", "fix6", "fix6")):
        body = []
        if reference is not None:
            probe = reference["interface"]["bank_probe"][ref_key]
            body.append(["bank 시작(기준)"] + [num(nanmedian(probe[key])) for key, _ in PROBE_COLUMNS] + ["–"])
        for stage in STAGES:
            values = {key: [] for key, _ in PROBE_COLUMNS}
            jumps = []
            for seed in seeds:
                data = completed.get(f"seed_{seed}_B")
                if data is None:
                    continue
                slots = data["interface"]["per_slot"]
                for i, row in enumerate(data["rows"]):
                    if row["stage"] == stage and row["switch_step"] is not None:
                        for key in values:
                            values[key].append(slots["probes"][f"{prefix}_{key}"][i])
                        jumps.append(slots["action_jump"][i])
            if jumps:
                body.append([stage] + [num(nanmedian(values[key])) for key, _ in PROBE_COLUMNS]
                            + [num(nanmedian(jumps)) if name == "B" else "–"])
        lines += [f"### {name}", ""]
        lines += table(["상태"] + [label for _, label in PROBE_COLUMNS] + ["교체 행동 점프 |B−Fix6|"], body)
        lines.append("")
    return lines


def normalizer_section(completed):
    source = next((data["interface"]["normalizer"] for data in completed.values()
                   if "normalizer" in data["interface"]), None)
    if source is None:
        return []
    shift, ratio = source["mean_shift_in_fix6_sd"], source["sd_ratio_terminal_over_fix6"]
    lines = ["## 정규화기 비교 (B 대 Fix6)", ""]
    lines += table(["항목", "값"], [
        ["Fix6 표본 수", num(source["fix6_count"], 0)], ["B 표본 수", num(source["terminal_count"], 0)],
        ["평균 이동(Fix6 sd 단위) 중앙/최대", f"{num(shift['median'])} / {num(shift['max'])}"],
        ["sd 비(B/Fix6) 최소/중앙/최대", f"{num(ratio['min'])} / {num(ratio['median'])} / {num(ratio['max'])}"]])
    return lines + [""]


def settings_section(completed):
    data = next(iter(completed.values()), None)
    if data is None:
        return []
    settings = data["interface"]["settings"]
    lines = ["## 인터페이스 설정", ""]
    lines += table(["항목", "값"], [[key, value] for key, value in settings.items()])
    return lines + [""]


def flatten(row):
    out = {}
    for key, value in row.items():
        if isinstance(value, dict):
            out.update({f"{key}.{name}": item for name, item in value.items()})
        else:
            out[key] = value
    return out


def write_csv(path, rows):
    if not rows:
        return
    rows = [flatten(row) for row in rows]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_report(out, plan, completed):
    out = Path(out)
    lines = [f"# B 교체 인터페이스 점검 ({plan['profile']})", "",
             f"완료 job: {len(completed)}/{len(plan['jobs'])}. 개발 seed만 사용했고 checkpoint와 환경 설정은 "
             "manifest에 hash로 고정했습니다. 교체 실험의 확증 결론에는 쓰지 않습니다.", ""]
    checks = all_checks(plan, completed)
    failed = [name for name, _, _, ok in checks if ok is False]
    bank_lines, bank = bank_section(plan, completed)
    lines += ["## 요약", ""]
    for arm in ("B", "fix6"):
        parts = [f"{PATH_NAMES[path]} {pct(*bank[(arm, path)][:2])}" for path in ("rollout", "policy")
                 if (arm, path) in bank]
        if parts:
            original = next(value[2] / value[1] for key, value in bank.items() if key[0] == arm)
            lines.append(f"- bank에서 {BANK_NAMES[arm]}: " + ", ".join(parts) + f" (원래 평가 {100 * original:.1f}%).")
    if checks:
        lines.append("- 인터페이스 점검: " + ("모두 통과." if not failed else "실패 " + ", ".join(failed) + "."))
    lines += [""] + bank_lines + ["## 인터페이스 점검", ""]
    lines += table(["항목", "값", "기준", "판정"],
                   [[name, value, rule, "정보" if ok is None else ("통과" if ok else "실패")]
                    for name, value, rule, ok in checks])
    lines.append("")
    lines += runtime_section(plan, completed)
    lines += pairing_section(plan, completed)
    lines += probe_section(plan, completed)
    lines += normalizer_section(completed)
    lines += settings_section(completed)
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(out / "REPORT.md")
    write_csv(out / "episodes.csv", [row for name, data in completed.items() if not name.startswith("bank_")
                                     for row in data["rows"]])
    write_csv(out / "bank_rows.csv", [dict(row, job=name) for name, data in completed.items()
                                      if name.startswith("bank_") for row in data["rows"]])
