"""Korean REPORT.md and episodes.csv for the T_loss early-switch pilot."""
from collections import Counter, defaultdict

import numpy as np

from loss_lead_config import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, KEPT_WINDOW, LEADS
from smoke_report import write_csv


PHASES = ("before", "during", "after")
PHASE_NAMES = dict(before="교란 전", during="교란 중", after="교란 후")
ARM_NAMES = dict(F="F (Fix6 유지)", D0="D0 (기존 신호 즉시 B)", **{f"L{k}": f"L{k} (T_loss−{k})" for k in LEADS})


def pct(value):
    return "—" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"


def pp(value):
    return f"{100 * value:+.1f}%p"


def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None
    draws = values[rng.integers(0, len(values), (BOOTSTRAP_DRAWS, len(values)))].mean(1)
    return float(values.mean()), *np.percentile(draws, (2.5, 97.5))


def ci_text(result):
    if result is None:
        return "—"
    mean, lo, hi = result
    return f"{pp(mean)} [{pp(lo)}, {pp(hi)}]"


def median(values):
    values = [v for v in values if v is not None]
    return "—" if not values else f"{np.median(values) + 0:.1f}"


def diverged_early(row):
    """Physics left the original before this slot's own switch while the episode was still running."""
    found = row["prefix_first_difference_step"]
    if found is None:
        return False
    end = 300 if row["end_step"] is None else row["end_step"] + 1
    return found < (end if row["switch_step"] is None else min(end, row["switch_step"]))


def write_report(out, plan, results):
    rows = [row for data in results.values() for row in data["rows"]]
    write_csv(out / "episodes.csv", rows, ["episode_id", "arm", "repeat"])
    jobs, arms = plan["jobs"], plan["arms"]
    states = plan["states"]
    ids = [state["episode_id"] for state in states]
    by = defaultdict(dict)
    for row in rows:
        by[(row["arm"], row["episode_id"])][row["repeat"]] = row
    repeats = sorted({job["repeat"] for job in jobs if job["arm"] != "F"})
    complete = {arm: all(len(by[(arm, i)]) == (1 if arm == "F" else len(repeats)) for i in ids) for arm in arms}

    def prob(arm, key="terminal_success"):
        return {i: np.mean([bool(r[key]) for r in by[(arm, i)].values()]) for i in ids if by[(arm, i)]}

    lines = ["# T_loss 조기 전환 파일럿", "",
             f"- 프로필: `{plan['profile']}` · 완료 배치 {len(results)}/{len(jobs)}"
             f" · 원본: `{plan['source']}`",
             f"- 질문: {plan['protocol']['question']}",
             f"- 전환 규칙: {plan['protocol']['switch']}",
             f"- T_loss: {plan['protocol']['t_loss']}",
             "- 같은 반복 번호의 B 조건들은 같은 행동 난수를 공유합니다. 3번 반복해도 독립 원본 상태는 늘지 않습니다.",
             f"- 신뢰구간: 원본 상태 단위 부트스트랩 {BOOTSTRAP_DRAWS}회(seed {BOOTSTRAP_SEED}). 시드 수가 적어 시드 군집 "
             "불확실성은 반영하지 않습니다. 개발 단계 진단입니다.", ""]

    lines += ["## 1. 표본", "",
              f"- 시드 순서 규칙: `{plan['protocol']['selection']}`",
              f"- 선택 시드: {', '.join(map(str, plan['seeds']))} · 원본 실패 상태 {len(states)}개",
              f"- 같은 시드의 교란 회차 중 제외 {len(plan['excluded'])}개: "
              + (", ".join(f"{k} {v}" for k, v in Counter(r for e in plan['excluded'] for r in e['reasons']).items())
                 or "없음"), ""]
    if states:
        loss = np.array([s["loss_step"] for s in states])
        gap = loss - np.array([s["pulse_step"] for s in states])
        d0 = [s["loss_step"] - s["d0_step"] for s in states if s["d0_step"] is not None]
        kinds = Counter(s["decision_kind"] for s in states)
        lines += [f"- T_loss 스텝 {loss.min()}–{loss.max()} (중앙값 {np.median(loss):.0f}), 교란 시작→T_loss 중앙값 "
                  f"{np.median(gap):.0f}스텝",
                  f"- 기존 판단 종류: {dict(kinds)}. D0 전환이 있는 상태 {len(d0)}개, D0의 T_loss 대비 선행 중앙값 "
                  f"{median(d0)}스텝(범위 {min(d0) if d0 else '—'}–{max(d0) if d0 else '—'})", "",
                  "| 조건 | " + " | ".join(PHASE_NAMES[p] for p in PHASES) + " | 전환 없음 |", "|---|---|---|---|---|"]
        for arm in arms[1:]:
            counts = Counter("none" if s["switch_steps"][arm] is None else
                             "before" if s["switch_steps"][arm] < s["pulse_step"] else
                             "during" if s["switch_steps"][arm] < s["pulse_step"] + 8 else "after" for s in states)
            lines.append(f"| {ARM_NAMES[arm]} | " + " | ".join(str(counts[p]) for p in (*PHASES, "none")) + " |")
        lines.append("")

    checks = [data["checks"] for data in results.values()]
    f_checks = [data["checks"] for data in results.values() if data["job"]["arm"] == "F"]
    switched = [r for r in rows if r["switch_step"] is not None]
    obs_keys = sorted({k for r in switched for k in r if k.startswith(("obs_diff_", "obs_zdiff_"))})
    lines += ["## 2. 실행 점검", "", "| 점검 | 결과 |", "|---|---|",
              f"| F 재생 전체 궤적이 원본과 다른 슬롯(72슬롯 × 배치) | "
              f"{sum(c['full_trace_differing_slots'] for c in f_checks)} / {72 * len(f_checks)} |",
              f"| 전환 전 기록 행동, 전환 후 B 출력과 실제 적용 행동 일치 | "
              f"{sum(r['actions_match'] for r in rows)} / {len(rows)} |",
              f"| 전환 전 궤적이 원본과 비트 단위 동일(종료 이후 포함) | "
              f"{sum(r['prefix_first_difference_step'] is None for r in rows)} / {len(rows)} |",
              f"| 자기 전환 전·종료 전에 원본과 갈라진 실행 | {sum(map(diverged_early, rows))} / {len(rows)} |",
              f"| 힘 적용 스텝·값이 원본 기록과 일치 | "
              f"{sum(c['force_steps_match'] and c['force_values_match'] for c in checks)} / {len(checks)} |",
              f"| 선택 외 슬롯 전환 | {sum(c['outside_cohort_switches'] for c in checks)} |",
              f"| B 입력과 task.obs_buf 최대 차이 | "
              f"{max([c['policy_input_is_obs_buf_max_diff'] for c in checks], default=0):.3g} |",
              f"| 전환 전에 종료돼 전환 못 함 | {sum(r['failed_before_switch'] for r in rows)} |"]
    for key in obs_keys:
        values = [r[key] for r in switched if key in r]
        unit = "B 정규화 z" if key.startswith("obs_z") else "원값"
        lines.append(f"| 전환 시 관측 차이 vs F 재생 `{key.split('_', 2)[2]}` {unit} (최대 / 0이 아닌 비율) | "
                     f"{max(values):.3g} / {pct(np.mean(np.array(values) > 0))} |")
    if switched and "history_diff" in switched[0]:
        values = [r["history_diff"] for r in switched if "history_diff" in r]
        lines.append(f"| 전환 시 이력 버퍼 차이 vs F 재생 (최대 / 0이 아닌 비율) | "
                     f"{max(values):.3g} / {pct(np.mean(np.array(values) > 0))} |")
    lines.append("")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    p_d0 = prob("D0") if "D0" in arms else {}
    lines += ["## 3. 최종 성공", "",
              "상태별 성공 확률(반복 평균)의 평균입니다. F는 원본 실패만 골랐으므로 재생이 맞으면 0입니다.", "",
              "| 조건 | 완료 | 상태 평균 성공 | F 대비 [95% CI] | D0 대비 [95% CI] | 2/3 이상 성공 상태 | 1번 이상 성공 상태 |",
              "|---|---|---|---|---|---|---|"]
    probs = {}
    for arm in arms:
        p = prob(arm)
        probs[arm] = p
        if not p:
            lines.append(f"| {ARM_NAMES[arm]} | 0/{len(ids)} | — | — | — | — | — |")
            continue
        p_f = probs.get("F", {})
        vs_f = bootstrap([p[i] - p_f[i] for i in p if i in p_f], rng) if arm != "F" else None
        vs_d0 = bootstrap([p[i] - p_d0[i] for i in p if i in p_d0], rng) if arm not in ("F", "D0") else None
        lines.append(f"| {ARM_NAMES[arm]} | {len(p)}/{len(ids)}{'' if complete[arm] else ' (진행 중)'} | "
                     f"{pct(np.mean(list(p.values())))} | {ci_text(vs_f)} | {ci_text(vs_d0)} | "
                     f"{sum(v >= 2 / 3 - 1e-9 for v in p.values())} | {sum(v > 0 for v in p.values())} |")
    lines += ["", "### 반복별 성공률", "", "| 조건 | " + " | ".join(f"반복 {r}" for r in repeats) + " |",
              "|---|" + "---|" * len(repeats)]
    for arm in arms[1:]:
        cells = []
        for repeat in repeats:
            values = [by[(arm, i)][repeat]["terminal_success"] for i in ids if repeat in by[(arm, i)]]
            cells.append(f"{sum(values)}/{len(values)}" if values else "—")
        lines.append(f"| {ARM_NAMES[arm]} | " + " | ".join(cells) + " |")

    lines += ["", "### 전환 전 분기 실행을 뺀 민감도", "",
              "같은 배치의 다른 슬롯이 먼저 B로 바뀌면, 아직 바뀌지 않은 슬롯의 물리도 원본과 갈라질 수 있습니다(2절). "
              "그런 실행을 빼고 실행 단위로 다시 셉니다. 상태 구성이 조건마다 조금 달라 짝 비교는 하지 않습니다.", "",
              "| 조건 | 남은 실행 | 최종 성공 | 보유 유지 | 목표 0.10 m 접근 |", "|---|---|---|---|---|"]
    for arm in arms:
        kept = [r for r in rows if r["arm"] == arm and not diverged_early(r)]
        if kept:
            lines.append(f"| {ARM_NAMES[arm]} | {len(kept)}/{sum(r['arm'] == arm for r in rows)} | "
                         f"{sum(r['terminal_success'] for r in kept)} ({pct(np.mean([r['terminal_success'] for r in kept]))}) | "
                         f"{pct(np.mean([r['kept_hold'] for r in kept]))} | {pct(np.mean([r['reached_endpoint'] for r in kept]))} |")
    lines += ["", "## 4. 교란 구간별 최종 성공", "",
              "같은 조건 안에서 전환 시점이 교란 시작 전·중·후 어디였는지로 나눕니다. 구간마다 상태 구성이 다르므로 "
              "구간끼리 직접 비교하지 않습니다. D0 대비는 같은 상태의 짝 차이입니다.", "",
              "| 조건 | 구간 | 상태 | 성공 | D0 대비 [95% CI] |", "|---|---|---|---|---|"]
    for arm in arms[1:]:
        p = probs.get(arm, {})
        for tag in PHASES:
            chosen = [s["episode_id"] for s in states if s["switch_steps"][arm] is not None
                      and s["episode_id"] in p and (("before" if s["switch_steps"][arm] < s["pulse_step"] else
                      "during" if s["switch_steps"][arm] < s["pulse_step"] + 8 else "after") == tag)]
            if not chosen:
                continue
            vs = bootstrap([p[i] - p_d0[i] for i in chosen if i in p_d0], rng) if arm != "D0" else None
            lines.append(f"| {ARM_NAMES[arm]} | {PHASE_NAMES[tag]} | {len(chosen)} | "
                         f"{pct(np.mean([p[i] for i in chosen]))} | {ci_text(vs)} |")

    lines += ["", "## 5. 층별 결과", "",
              f"종료 + 1 스텝 이전만 셉니다. 측정 구간은 min(교란 시작, T_loss − {max(LEADS)})부터입니다. 비율은 실행"
              f"(상태 × 반복) 단위입니다. ‘보유 유지’는 교란 시작 이후 첫 보유 상실이 없거나 T_loss + {KEPT_WINDOW} "
              "이후라는 뜻입니다.", "",
              "| 조건 | 실행 | 창 안 보유 상실 | 보유 유지 | 상실 지연 중앙값 | 바닥 | 낙상 | 목표 0.10 m 접근 | "
              "목표 판정 1스텝 이상 | 운반 스텝 평균 | 최종 성공 | B 실행 스텝 중앙값 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        chosen = [r for r in rows if r["arm"] == arm]
        if not chosen:
            continue
        rate = lambda key: pct(np.mean([bool(r[key]) for r in chosen]))  # noqa: E731
        lines.append(f"| {ARM_NAMES[arm]} | {len(chosen)} | "
                     f"{pct(np.mean([r['loss_in_window_step'] is not None for r in chosen]))} | {rate('kept_hold')} | "
                     f"{median([r['loss_delay'] for r in chosen])} | {rate('floor')} | {rate('fall')} | "
                     f"{rate('reached_endpoint')} | {pct(np.mean([r['goal_steps'] > 0 for r in chosen]))} | "
                     f"{np.mean([r['carry_steps'] for r in chosen]):.1f} | {rate('terminal_success')} | "
                     f"{median([r['b_steps'] for r in chosen])} |")

    lines += ["", "## 6. 시드별 최종 성공(상태 평균)", "", "| 시드 | 상태 | " + " | ".join(arms[1:]) + " |",
              "|---|---|" + "---|" * (len(arms) - 1)]
    for seed in plan["seeds"]:
        chosen = [s["episode_id"] for s in states if s["seed"] == seed]
        cells = [pct(np.mean([probs[a][i] for i in chosen if i in probs.get(a, {})]))
                 if any(i in probs.get(a, {}) for i in chosen) else "—" for a in arms[1:]]
        lines.append(f"| {seed} | {len(chosen)} | " + " | ".join(cells) + " |")

    lines += ["", "## 7. 해석 범위", "",
              "- 원본 실패 상태만 고른 진단입니다. 전체 시작 분포의 효과나 운용 가능한 전환 규칙이 아닙니다.",
              "- 조기 전환 차이는 ‘그 시점에 전환하는 전략’의 총효과입니다. 반응 시간뿐 아니라 B 실행 기간, 교란 중 "
              "자세·접촉 이력도 함께 달라집니다.",
              "- 교란 전 전환의 개선은 예방, 교란 후 전환의 개선은 복구로 구분해 읽습니다.",
              "- 이미 여러 번 분석한 시드라 개발용입니다. 간격 선택 후 새 시드 확인 평가가 필요합니다.",
              "- 한 배치(72슬롯)에서 슬롯마다 전환 시점이 다르면, 먼저 바뀐 슬롯의 행동 변화가 다른 슬롯의 GPU 물리 결과를 "
              "수치적으로 바꿀 수 있습니다. 전환 시점의 상태가 원본과 완전히 같다는 보장은 2절의 ‘자기 전환 전 분기’가 없는 "
              "실행에만 성립합니다.",
              "- 전환 전 물리 상태가 같아도 접촉력 관측은 실행마다 달라질 수 있습니다(2절). 같은 배치를 다시 돌리면 "
              "전환 이후 궤적이 비트 단위로 재현되지 않으므로 반복 간 차이에는 이 변동도 섞여 있습니다.",
              "- 출력: `episodes.csv`(배치 행), `seed_*_F_snapshot.npz`(F 재생의 전환 시점 관측·이력)."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
