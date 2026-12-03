"""CPU report for step 4: the 2x2 (start bank x reward), whole-task comparison with and without a push, and the
behaviour check of the slow test C dropped."""
import json
import math
import sys

import numpy as np

import rf_config as C
sys.path.insert(0, str(C.HERE.parent / "terminal_diagnosis"))
from diag_analysis import channels, episode, has_run  # noqa: E402

HOLD = 10
COUNTS = ("start", "pick", "position", "success", "slow", "floor", "fall", "goal_steps", "slow_steps")
# Rates over starts, except the slow share, which is over goal steps after the handoff.
RATIO = dict(slow_share=("slow_steps", "goal_steps"))
GROUPS = ("switch", "terminal", "reward", C.NEW_ARM)
LETTER = dict(switch="A", terminal="B", reward="C", switch_reward="D")


def pct(value):
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"


def pp(value):
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:+.1f}%p"


def num(value, digits=2):
    return "–" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def name(policy):
    if policy in C.ARM_NAMES:
        return C.ARM_NAMES[policy]
    arm, seed = policy.rsplit("_s", 1)
    return f"{C.ARM_NAMES[arm]} {seed}"


def receipt_file(out, condition, policy, seed):
    if condition == "moderate" and C.arm_of(policy) in ("switch", "terminal", "reward", "B0"):
        return C.SOURCE / f"d0_{policy}_{seed}.json"
    return out / f"{condition}_{policy}_{seed}.json"


def motion(book, rotation, dt):
    """Book speed and spin over the previous control step (NaN on step 0)."""
    speed = np.full(book.shape[:2], np.nan)
    spin = np.full(book.shape[:2], np.nan)
    speed[1:] = np.linalg.norm(np.diff(book, axis=0), axis=-1) / dt
    dot = np.abs(np.sum(rotation[1:] * rotation[:-1], axis=-1)).clip(0, 1)
    spin[1:] = 2 * np.arccos(dot) / dt
    return speed, spin


def first_window_end(mask, start):
    """Last step of the first run of HOLD True values at or after start, else None."""
    run = 0
    for step in range(start, len(mask)):
        run = run + 1 if mask[step] else 0
        if run >= HOLD:
            return step
    return None


def behaviour(item, ch, slot, speed, spin, row):
    goal = ch["goal"][:, slot]
    slow = (speed[:, slot] <= C.SLOW_SPEED) & (spin[:, slot] <= C.SLOW_SPIN)
    h = item["handoff_step"]
    result = dict(slow=False, window_speed=None, window_spin=None, window_direction=None, window_distance=None,
                  after_share=None, goal_steps=0, slow_steps=0)
    if not item["stage_handoff"]:
        return result
    result["slow"] = bool(has_run((goal & slow)[h:], HOLD))
    result.update(goal_steps=int(goal[h:].sum()), slow_steps=int((goal & slow)[h:].sum()))
    end = first_window_end(goal, h)
    if end is not None:
        window = slice(end - HOLD + 1, end + 1)
        result.update(window_speed=float(np.median(speed[window, slot])), window_spin=float(np.median(spin[window, slot])),
                      window_direction=float(np.median(ch["direction_deg"][window, slot])),
                      window_distance=float(np.median(ch["distance"][window, slot])))
        last = len(goal) - 1 if row["episode_end_step"] is None else row["episode_end_step"]
        if last > end:
            result["after_share"] = float(goal[end + 1: last + 1].mean())
    return result


def load(out, plan, condition, policy, seeds, dt, check):
    """Episodes of one policy over every seed of one condition, or None if any is missing."""
    episodes = []
    for seed in seeds:
        path = receipt_file(out, condition, policy, seed)
        if not path.is_file():
            return None
        receipt = json.loads(path.read_text())
        trace = path.parent / receipt["trace"]
        if C.checksum(trace) != receipt["trace_sha256"]:
            raise ValueError(f"{trace} changed.")
        with np.load(trace, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        ch = channels(arrays, plan["geometry"])
        speed, spin = motion(arrays["book"], arrays["rot"], dt)
        if "book_velocity" in arrays:
            if not math.isclose(receipt["dt"], dt, rel_tol=1e-6):
                raise ValueError("Control step differs between runs.")
            true_speed = np.linalg.norm(arrays["book_velocity"][..., :3], axis=-1)
            true_spin = np.linalg.norm(arrays["book_velocity"][..., 3:], axis=-1)
            mask = ch["goal"].copy()
            mask[0] = False
            check["speed"].append(np.abs(speed - true_speed)[mask])
            check["spin"].append(np.abs(spin - true_spin)[mask])
            check["agree"].append(((speed <= C.SLOW_SPEED) & (spin <= C.SLOW_SPIN))[mask]
                                  == ((true_speed <= C.SLOW_SPEED) & (true_spin <= C.SLOW_SPIN))[mask])
        for row in receipt["rows"]:
            item = episode(ch, row, row["env"])
            item.update(floor=row["floor"], fall=row["fall"], seed=seed,
                        **behaviour(item, ch, row["env"], speed, spin, row))
            episodes.append(item)
    return episodes


def control_step(out, plan):
    for job in plan["jobs"]:
        path = out / f"{job['name']}.json"
        if job["kind"] == "eval" and path.is_file():
            return json.loads(path.read_text())["dt"]
    return None


def counts(episodes, seeds):
    """Per evaluation seed: starts, stage counts, slow successes, floor and fall."""
    index = {seed: i for i, seed in enumerate(seeds)}
    table = {key: np.zeros(len(seeds)) for key in COUNTS}
    for item in episodes:
        i = index[item["seed"]]
        table["start"][i] += 1
        for key, stage in (("pick", "stage_pick"), ("position", "stage_position"), ("success", "stage_success"),
                           ("slow", "slow"), ("floor", "floor"), ("fall", "fall"), ("goal_steps", "goal_steps"),
                           ("slow_steps", "slow_steps")):
            table[key][i] += item[stage]
    return table


def rate(table, key, weights=None):
    top, bottom = RATIO.get(key, (key, "start"))
    w = np.ones_like(table["start"]) if weights is None else weights
    return float(table[top] @ w / (table[bottom] @ w)) if table[bottom] @ w else np.nan


def bootstrap(terms, seeds_t, n_eval, draws, seed, key):
    """Two-level bootstrap of sum(sign * mean-over-training-seeds rate) for terms [(sign, tables)].

    tables: list over training seeds (paired across terms: the same resampled seeds) or a single table (one policy,
    only evaluation seeds resampled). Evaluation seeds are shared by every term."""
    rng = np.random.default_rng(seed)
    k = len(seeds_t)
    picks = rng.integers(0, k, (draws, k))
    weights = np.stack([np.bincount(row, minlength=n_eval) for row in rng.integers(0, n_eval, (draws, n_eval))]).astype(float)
    total = np.zeros(draws)
    for sign, tables in terms:
        group = tables if isinstance(tables, list) else [tables]
        top_key, bottom_key = RATIO.get(key, (key, "start"))
        top = np.stack([t[top_key] for t in group]) @ weights.T          # (seeds, draws)
        bottom = np.stack([t[bottom_key] for t in group]) @ weights.T
        with np.errstate(invalid="ignore", divide="ignore"):
            rates = top / bottom
        if isinstance(tables, list):
            total += sign * np.take_along_axis(rates.T, picks, axis=1).mean(axis=1)
        else:
            total += sign * rates[0]
    total = total[np.isfinite(total)]
    return [float(np.percentile(total, 2.5)), float(np.percentile(total, 97.5))] if total.size else [np.nan, np.nan]


def compare(terms, seeds_t, n_eval, protocol, keys=("success", "pick", "position", "slow", "slow_share")):
    """Paired difference per training seed, its mean, the two-level interval and the seed count above zero."""
    per_seed = {}
    for key in keys:
        values = []
        for i in range(len(seeds_t)):
            values.append(sum(sign * rate(tables[i] if isinstance(tables, list) else tables, key)
                              for sign, tables in terms))
        per_seed[key] = values
    draws = protocol["bootstrap_draws"] if len(seeds_t) > 1 else 200
    return dict(per_seed=per_seed, mean={k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                                         for k, v in per_seed.items()},
                interval={k: bootstrap(terms, seeds_t, n_eval, draws, protocol["bootstrap_seed"], k) for k in keys},
                improved=int(sum(v > 0 for v in per_seed["success"])), seeds=len(seeds_t))


def verdict(result, key="success", guard=True):
    low, high = result["interval"][key]
    improved, k = (result["improved"], result["seeds"]) if key == "success" else (
        int(sum(v > 0 for v in result["per_seed"][key])), result["seeds"])
    guarded = not guard or (result["mean"]["pick"] >= -C.T.GUARD_PICK and result["mean"]["position"] >= -C.T.GUARD_POSITION)
    if low > 0 and improved >= C.T.MIN_IMPROVED_SEEDS:
        return ("효과 있음" if guarded else "효과는 있으나 집기·위치 보호 기준 위반"), guarded
    if high < 0:
        return "악화", False
    if low > 0:
        return f"불확실 (구간 > 0, 개선 시드 {improved}/{k})", False
    return f"불확실 (구간이 0 포함, 개선 시드 {improved}/{k})", False


def row_of(result, label, key="success"):
    low, high = result["interval"][key]
    seeds = ", ".join(f"{100 * v:+.1f}" for v in result["per_seed"][key])
    return f"| {label} | {pp(result['mean'][key])} | {pp(low)} ~ {pp(high)} | {seeds} |"


def summary_stats(episodes):
    succeeded = [e for e in episodes if e["window_speed"] is not None]
    after = [e["after_share"] for e in succeeded if e["after_share"] is not None]
    return dict(n=len(episodes), success=np.mean([e["stage_success"] for e in episodes]),
                pick=np.mean([e["stage_pick"] for e in episodes]),
                position=np.mean([e["stage_position"] for e in episodes]),
                slow=np.mean([e["slow"] for e in episodes]),
                slow_share=(sum(e["slow_steps"] for e in episodes) / sum(e["goal_steps"] for e in episodes)
                            if sum(e["goal_steps"] for e in episodes) else None),
                floor=np.mean([e["floor"] for e in episodes]), fall=np.mean([e["fall"] for e in episodes]),
                window_speed=float(np.median([e["window_speed"] for e in succeeded])) if succeeded else None,
                window_spin=float(np.median([e["window_spin"] for e in succeeded])) if succeeded else None,
                window_direction=float(np.median([e["window_direction"] for e in succeeded])) if succeeded else None,
                window_distance=float(np.median([e["window_distance"] for e in succeeded])) if succeeded else None,
                near_direction_limit=float(np.mean([e["window_direction"] > 25 for e in succeeded])) if succeeded else None,
                slow_given_success=float(np.mean([e["slow"] for e in succeeded])) if succeeded else None,
                window_speeds=[e["window_speed"] for e in succeeded],
                after_share=float(np.median(after)) if after else None)


def figures(out, condition_stats, train_seeds, behaviour_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["NanumSquare_ac", "DejaVu Sans"], "axes.unicode_minus": False})
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(condition_stats), figsize=(5.5 * len(condition_stats), 4), squeeze=False)
    for ax, (condition, stats) in zip(axes[0], condition_stats.items()):
        for x, arm in enumerate(GROUPS):
            values = [100 * stats[f"{arm}_s{t}"]["success"] for t in train_seeds if f"{arm}_s{t}" in stats]
            if values:
                ax.bar(x, np.mean(values), color="#9ab", width=0.6)
                ax.scatter(np.full(len(values), x) + np.linspace(-0.15, 0.15, len(values)), values, color="#235", s=14,
                           zorder=3)
        for policy, style in (("B0", "--"), ("F", ":")):
            if policy in stats:
                ax.axhline(100 * stats[policy]["success"], color="gray", ls=style, lw=1.2, label=C.ARM_NAMES[policy])
        ax.set_xticks(range(len(GROUPS)), [C.ARM_NAMES[arm] for arm in GROUPS], fontsize=8)
        ax.set_title(f"최종 성공 · {C.CONDITION_NAMES[condition]}")
        ax.set_ylabel("%")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "success_by_condition.png", dpi=130)
    plt.close(fig)
    behaviour_rows = [(label, speeds) for label, speeds in behaviour_rows if speeds]
    if behaviour_rows:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        labels, data = zip(*behaviour_rows)
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
        ax.axhline(C.SLOW_SPEED, color="crimson", ls="--", lw=1, label=f"느림 기준 {C.SLOW_SPEED} m/s")
        ax.set_ylabel("첫 성공 구간 책 속도 중앙값 (m/s)")
        ax.set_title("성공 순간의 책 속도 (중간 세기 교란)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / "success_window_speed.png", dpi=130)
        plt.close(fig)


def write_report(out, plan):
    protocol = plan["protocol"]
    train_seeds = protocol["train_seeds"]
    seeds = dict(moderate=protocol["moderate_seeds"], normal=protocol["normal_seeds"])
    dt = control_step(out, plan)
    lines = [f"# 4단계: 보상 변경의 효과 범위 ({plan['profile']})", "", f"질문: {protocol['question']}", "",
             "주 지표는 72개 시작 × 평가 시드의 **최종 성공**(인계 후 10 cm·30°·10스텝 연속)이다. "
             "A·B·C는 2·3단계 학습 정책, D는 이번에 A와 같은 시드·예산으로 보상만 C 것으로 바꿔 새로 학습했다.", ""]
    summary = dict(dt=dt, conditions={}, comparisons={})
    if dt is None:
        lines += ["아직 완료된 평가가 없습니다.", ""]
        (out / "REPORT.md").write_text("\n".join(lines) + "\n")
        C.atomic_json(out / "summary.json", summary)
        return

    check = {key: [] for key in ("speed", "spin", "agree")}
    # Smoke also evaluates reused policies outside its own training seeds.
    report_policies = list(plan["policies"]) + sorted({job["policy"] for job in plan["jobs"] if job["kind"] == "eval"}
                                                      - set(plan["policies"]))
    episodes, tables = {}, {}
    for condition in C.CONDITIONS:
        episodes[condition], tables[condition] = {}, {}
        for policy in report_policies:
            items = load(out, plan, condition, policy, seeds[condition], dt, check)
            if items is not None:
                episodes[condition][policy] = items
                tables[condition][policy] = counts(items, seeds[condition])

    # Training receipts and the post-grasp normal test bank.
    training, post = {}, {}
    for policy in plan["policies"][2:]:
        folder = C.train_dir(out, policy)
        if (folder / "train_terminal.json").is_file():
            data = json.loads((folder / "train_terminal.json").read_text())
            budget = json.loads((folder / "manifest.json").read_text())
            per = budget["train_envs"] * 32 * budget["extra_epochs"]
            training[policy] = dict(active=data["bonus_samples"] / per, minutes=data["elapsed_seconds"] / 60)
        if (folder / "eval_terminal_post.json").is_file():
            data = json.loads((folder / "eval_terminal_post.json").read_text())
            post[policy] = float(np.mean([r["terminal_success"] for r in data["rows"]]))

    def complete(condition, arms):
        return [t for t in train_seeds if all(f"{arm}_s{t}" in tables[condition] for arm in arms)]

    # Arm summary per condition.
    stats = {c: {p: summary_stats(items) for p, items in episodes[c].items()} for c in C.CONDITIONS}
    lines += ["## 군별 결과", "",
              "| 조건 | 정책 | 학습 시드 | 집기 | 위치 | **최종 성공** | 시드별 | 느린 성공 | 바닥 | 낙상 |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for condition in C.CONDITIONS:
        for group in ("F", "B0") + GROUPS:
            members = [group] if group in ("F", "B0") else [f"{group}_s{t}" for t in train_seeds]
            members = [p for p in members if p in stats[condition]]
            if not members:
                continue
            mean = lambda key: float(np.mean([stats[condition][p][key] for p in members]))
            per = ", ".join(f"{100 * stats[condition][p]['success']:.1f}" for p in members) if len(members) > 1 else ""
            lines.append(f"| {C.CONDITION_NAMES[condition]} | {C.ARM_NAMES[group]} | "
                         f"{len(members) if group not in ('F', 'B0') else '–'} | {pct(mean('pick'))} | "
                         f"{pct(mean('position'))} | **{pct(mean('success'))}** | {per} | {pct(mean('slow'))} | "
                         f"{pct(mean('floor'))} | {pct(mean('fall'))} |")
    lines += ["", "느린 성공: 성공 조건 10스텝 연속 동안 책 속도 ≤ "
              f"{C.SLOW_SPEED} m/s, 각속도 ≤ {C.SLOW_SPIN} rad/s도 함께 만족(B의 옛 학습 보상 조건). 시드별은 학습 시드 "
              f"{', '.join(map(str, train_seeds))} 순.", ""]
    summary["conditions"] = {c: {p: {k: v for k, v in s.items() if k != "window_speeds"} for p, s in st.items()}
                             for c, st in stats.items()}

    if training or post:
        lines += ["## 학습 확인", "", "| 군 | 학습 시간(분, 평균) | 종단 보상 활성 비율 | 집기 후 정상 성공 |",
                  "|---|---:|---:|---:|"]
        for arm in GROUPS:
            members = [f"{arm}_s{t}" for t in train_seeds]
            minutes = [training[p]["minutes"] for p in members if p in training]
            active = [training[p]["active"] for p in members if p in training]
            normal = [post[p] for p in members if p in post]
            if minutes or normal:
                lines.append(f"| {C.ARM_NAMES[arm]} | {num(np.mean(minutes), 1) if minutes else '–'} | "
                             f"{pct(np.mean(active)) if active else '–'} | {pct(np.mean(normal)) if normal else '–'} |")
        lines += ["", "집기 후 정상 성공: 교란 없는 기존 B 시험 상태 233개 × 시드 4개. 종단 보상 활성: 학습 표본 중 종단 보상이 켜진 비율.",
                  ""]
        summary["training"], summary["post"] = training, post

    # Q1: the 2x2 in the moderate condition.
    n_mod = len(seeds["moderate"])
    paired = complete("moderate", GROUPS)
    tabs = {arm: [tables["moderate"][f"{arm}_s{t}"] for t in paired] for arm in GROUPS}
    if paired:
        hold = len(paired) < len(train_seeds)
        q1 = compare([(1, tabs[C.NEW_ARM]), (-1, tabs["switch"])], paired, n_mod, protocol)
        q1["verdict"], q1["effect"] = verdict(q1)
        if hold:
            q1["verdict"], q1["effect"] = f"판정 보류 (학습 시드 {len(paired)}/{len(train_seeds)}개, 중간 추정)", False
        cd = compare([(1, tabs["reward"]), (-1, tabs[C.NEW_ARM])], paired, n_mod, protocol)
        inter = compare([(1, tabs["reward"]), (-1, tabs[C.NEW_ARM]), (-1, tabs["terminal"]), (1, tabs["switch"])],
                        paired, n_mod, protocol)
        summary["comparisons"].update({"D-A": q1, "C-D": cd, "interaction": inter})
        lines += ["## Q1. 보상만 바꾸면 오르나 (중간 세기 교란, 2×2)", "",
                  f"판정 (D − A, 사전 주 지표): **{q1['verdict']}** (최종 성공이 오른 학습 시드 {q1['improved']}/{len(paired)})",
                  "", "| 비교 | 평균 차이 | 95% 구간 (학습+평가 시드) | 학습 시드별 |", "|---|---:|---|---|",
                  row_of(q1, "**D − A** 보상만 (전환 상태 시작)"),
                  row_of(q1, "D − A 집기", "pick"), row_of(q1, "D − A 위치", "position"),
                  row_of(cd, "C − D 목표 근처 시작 (새 보상 아래)"),
                  row_of(inter, "상호작용 (C − D) − (B − A)"), ""]
        means = {arm: float(np.mean([rate(t, "success") for t in tabs[arm]])) for arm in GROUPS}
        lines += ["| 시작 상태 \\ 보상 | b (느림 조건 포함) | no_slow (느림 조건 제거) |", "|---|---:|---:|",
                  f"| 전환 상태 | A {pct(means['switch'])} | D {pct(means[C.NEW_ARM])} |",
                  f"| 목표 근처 상태 | B {pct(means['terminal'])} | C {pct(means['reward'])} |", ""]

    # Q3: against B0 and F in each condition.
    lines += ["## Q3. 전체 과제 비교 (기존 B·Fix6 단독 대비)", "",
              "학습 시드를 재표집하고 평가 시드는 공유한다. 기준 정책(B0·F)은 하나라 평가 시드만 재표집된다. "
              "'시드'는 기준보다 높은 학습 시드 수.", "",
              "| 조건 | 비교 | 평균 차이 | 95% 구간 | 시드 | 판정 |", "|---|---|---:|---|---:|---|"]
    for condition in C.CONDITIONS:
        n_eval = len(seeds[condition])
        for arm in ("reward", C.NEW_ARM):
            have = complete(condition, (arm,))
            for reference in ("B0", "F"):
                if not have or reference not in tables[condition]:
                    continue
                result = compare([(1, [tables[condition][f"{arm}_s{t}"] for t in have]),
                                  (-1, tables[condition][reference])], have, n_eval, protocol)
                result["verdict"], result["effect"] = verdict(result, guard=False)
                if len(have) < len(train_seeds):
                    result["verdict"], result["effect"] = f"보류 ({len(have)}/{len(train_seeds)})", False
                summary["comparisons"][f"{condition}:{arm}-{reference}"] = result
                low, high = result["interval"]["success"]
                lines.append(f"| {C.CONDITION_NAMES[condition]} | {LETTER[arm]} − {C.ARM_NAMES[reference]} | "
                             f"{pp(result['mean']['success'])} | {pp(low)} ~ {pp(high)} | "
                             f"{result['improved']}/{len(have)} | {result['verdict']} |")
    lines.append("")

    # Q2: behaviour.
    behaviour_rows = []
    lines += ["## Q2. C는 여전히 책을 멈춰 두나", "",
              f"추적 기록의 책 위치·자세를 한 제어 스텝(dt = {dt:.4f} s)으로 차분해 속도와 각속도를 구했다. "
              "'성공 구간 속도'는 첫 성공 10스텝 동안의 속도 중앙값을, 성공 에피소드에 걸쳐 다시 중앙값을 낸 값이다. "
              "'성공 후 유지'는 첫 성공 뒤 에피소드 끝까지 목표 조건을 만족한 스텝 비율의 중앙값이다.", "",
              "'느린 스텝 비율'은 인계 뒤 목표 조건 스텝 중 느림 조건도 만족한 비율이다.", "",
              "성공 구간 방향·거리는 첫 성공 10스텝의 중앙값(성공 기준 30°·10 cm), '25° 초과'는 그 방향 오차가 25°를 넘는 성공의 비율이다.", "",
              "| 조건 | 정책 | 최종 성공 | 느린 스텝 비율 | 느린 성공 | 성공 구간 속도 (m/s) | 성공 구간 각속도 (rad/s) | "
              "성공 구간 방향 (°) | 25° 초과 | 성공 구간 거리 (cm) | 성공 후 유지 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in C.CONDITIONS:
        for group in ("F", "B0") + GROUPS:
            members = [group] if group in ("F", "B0") else [f"{group}_s{t}" for t in train_seeds]
            pooled = [e for p in members if p in episodes[condition] for e in episodes[condition][p]]
            if not pooled:
                continue
            s = summary_stats(pooled)
            if condition == "moderate":
                behaviour_rows.append((C.ARM_NAMES[group], s["window_speeds"]))
            lines.append(f"| {C.CONDITION_NAMES[condition]} | {C.ARM_NAMES[group]} | {pct(s['success'])} | "
                         f"{pct(s['slow_share'])} | {pct(s['slow'])} | {num(s['window_speed'])} | "
                         f"{num(s['window_spin'])} | {num(s['window_direction'], 1)} | {pct(s['near_direction_limit'])} | "
                         f"{num(None if s['window_distance'] is None else 100 * s['window_distance'], 1)} | "
                         f"{pct(s['after_share'])} |")
    lines.append("")
    if paired:
        q2 = compare([(1, tabs["reward"]), (-1, tabs["terminal"])], paired, n_mod, protocol)
        pooled = [e for t in paired for e in episodes["moderate"][f"reward_s{t}"]]
        c_speed = summary_stats(pooled)["window_speed"]
        low, high = q2["interval"]["slow_share"]
        passed = c_speed is not None and c_speed <= C.SLOW_SPEED and low > -C.SLOW_SHARE_MARGIN
        q2.update(c_window_speed=c_speed, passed=passed)
        summary["comparisons"]["Q2 C-B slow"] = q2
        text = "통과" if passed else "미통과"
        if len(paired) < len(train_seeds):
            text, q2["passed"] = "판정 보류", None
        lines += [f"판정: **{text}** — C 성공 구간 속도 중앙값 {num(c_speed)} m/s (기준 ≤ {C.SLOW_SPEED}), "
                  f"C − B 느린 스텝 비율 {pp(q2['mean']['slow_share'])} [{pp(low)} ~ {pp(high)}] "
                  f"(기준: 구간 하한 > −{100 * C.SLOW_SHARE_MARGIN:.0f}%p, 즉 B보다 덜 멈추지 않음). "
                  f"참고 C − B 느린 성공 {pp(q2['mean']['slow'])}.", ""]
    if check["speed"] and np.concatenate(check["speed"]).size:
        speed_err = np.concatenate(check["speed"])
        spin_err = np.concatenate(check["spin"])
        agree = np.concatenate(check["agree"])
        summary["finite_difference_check"] = dict(steps=int(agree.size), speed_median=float(np.median(speed_err)),
                                                  speed_p90=float(np.percentile(speed_err, 90)),
                                                  spin_median=float(np.median(spin_err)),
                                                  spin_p90=float(np.percentile(spin_err, 90)),
                                                  slow_agreement=float(agree.mean()))
        lines += [f"차분 검증 (새 실행의 목표 조건 스텝 {agree.size:,}개, 시뮬레이터 속도와 비교): 속도 오차 중앙값 "
                  f"{np.median(speed_err):.3f} m/s (90% {np.percentile(speed_err, 90):.3f}), 각속도 오차 중앙값 "
                  f"{np.median(spin_err):.2f} rad/s (90% {np.percentile(spin_err, 90):.2f}), 느림 판정 일치 "
                  f"{pct(agree.mean())}.", ""]

    videos = [job for job in plan["jobs"] if job["kind"] == "video" and (out / f"{job['name']}.json").is_file()]
    if videos:
        lines += ["## 영상", "", "| 영상 | 슬롯 | 인계 | 성공 스텝 | 결과 | 성공 구간 속도 (m/s) | 장면 |", "|---|---:|---:|---:|---|---:|---|"]
        for job in videos:
            data = json.loads((out / f"{job['name']}.json").read_text())
            for clip in data["clips"]:
                outcome = "성공" if clip["terminal_success"] else ("낙상" if clip["fall"] else ("바닥" if clip["floor"] else "실패"))
                window = "–" if clip["success_window_speed"] is None else f"{np.median(clip['success_window_speed']):.2f}"
                lines.append(f"| [{job['condition']} {name(job['policy'])}]({clip['clip']}) | {clip['slot']} | "
                             f"{'–' if clip['handoff_step'] is None else clip['handoff_step']} | {'–' if clip['success_step'] is None else clip['success_step']} | {outcome} | {window} | "
                             f"[사진]({clip['sheet']}) |")
        lines += ["", "영상 상단: 정책 · 현재 제어기(Fix6/B) · 스텝 · 목표까지 거리 · 방향 오차 · 책 속도(시뮬레이터 값).", ""]

    figures(out, {c: stats[c] for c in C.CONDITIONS if stats[c]}, train_seeds, behaviour_rows)
    lines += ["![조건별 최종 성공](figures/success_by_condition.png)", ""]
    if any(speeds for _, speeds in behaviour_rows):
        lines += ["![성공 구간 책 속도](figures/success_window_speed.png)", ""]
    lines += ["## 사전 규칙", "", f"- 군: " + "; ".join(protocol["arms"].values()),
              f"- 조건: 중간 세기 = {protocol['conditions']['moderate']}; 교란 없음 = {protocol['conditions']['normal']}",
              f"- 주 지표: {protocol['primary']}", f"- 판정: {protocol['decision']}",
              "- 보조: " + "; ".join(protocol["secondary"]), f"- 행동 확인: {protocol['behaviour']}", ""]
    finished = sum(1 for job in plan["jobs"] if C.receipt_path(out, job).is_file())
    lines.append(f"진행: 작업 {finished}/{len(plan['jobs'])} 완료.")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    C.atomic_json(out / "summary.json", clean(summary))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value
