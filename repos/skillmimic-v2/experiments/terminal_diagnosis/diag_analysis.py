"""Step-1 analysis: split D0 closed-loop failures into held -> position -> direction -> 10-step hold.

Saved retraining traces give the funnel, the longest goal streak and its first broken condition. The
replicate traces (same protocol, independent sample) add book velocity and root state at the first
position entry and the per-term activity of B's terminal reward. Checkpoint counters give the share of
training samples in which that reward was active.
"""
import csv
import json
import math
from collections import Counter

import numpy as np

import diag_config as C
import retrain_config as R
from core import HOLD_STEPS, MAIN_ADDITION, PPO_HORIZON, REWARD_START, START_MAX, TRAIN_HORIZON

START_FRAME = 2
DIRECTION_LIMIT = 30
THRESHOLDS = (20, 25, 30, 35, 40)
NEAR_BOUNDARY = (30, 40)
TRAIN_LAST_FRAME = START_MAX + TRAIN_HORIZON
BOOT_DRAWS, BOOT_SEED = 2000, 77001
STAGES = ("start", "pick", "handoff", "held", "position", "posdir", "success")
STAGE_NAMES = dict(start="전체 시작", pick="실제 책 집기", handoff="D0 인계", held="인계 후 10스텝 보유",
                   position="위치 10 cm 진입", posdir="위치·방향 30° 동시", success="10스텝 연속 유지")
OUTCOMES = ("no_pick", "no_handoff", "not_held", "no_position_ended", "no_position_survived",
            "no_direction", "no_hold", "success")
OUTCOME_NAMES = dict(no_pick="집기 실패", no_handoff="인계 없음", not_held="인계 후 보유 실패",
                     no_position_ended="위치 전 낙상·바닥", no_position_survived="위치 미도달(생존)",
                     no_direction="위치 도달 후 방향 미충족", no_hold="동시 충족 후 유지 실패", success="최종 성공")
BREAK_NAMES = dict(position="위치", direction="방향", grip="책 보유", fall="낙상", floor="바닥 접촉",
                   budget="시간 한도")
DECOMPOSITION = (("position", "위치 도달"), ("posdir_given_position", "방향 | 위치"),
                 ("success_given_posdir", "유지 | 위치·방향"))


def label(policy):
    if policy in R.ARM_NAMES:
        return R.ARM_NAMES[policy]
    arm, seed = policy.split("_s")
    return f"{R.ARM_NAMES[arm]} {seed}"


def pct(value):
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"


def ratio(k, n):
    return k / n if n else float("nan")


def first(mask):
    index = np.flatnonzero(mask)
    return int(index[0]) if len(index) else None


def streaks(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def has_run(mask, length):
    return any(stop - start >= length for start, stop in streaks(mask))


def channels(trace, geometry):
    book, rotation, wrist, alive = trace["book"], trace["rot"], trace["wrist_d"], trace["alive"]
    alignment = np.maximum(np.abs(rotation @ geometry["endpoint_rotation"]),
                           np.abs(rotation @ geometry["endpoint_rotation_symmetric"])).clip(0, 1)
    held = alive & (wrist <= 0.30) & (book[..., 2] >= geometry["desk_top"] + 0.05)
    distance = np.linalg.norm(book - np.asarray(geometry["endpoint"]), axis=-1)
    position = distance <= 0.10
    direction = alignment >= math.cos(math.radians(DIRECTION_LIMIT) / 2)
    return dict(alive=alive, held=held, distance=distance, position=position, direction=direction,
                direction_deg=2 * np.rad2deg(np.arccos(alignment)), alignment=alignment,
                goal=held & position & direction, fell=trace["fell"], floor=trace["floor"])


def reference_step(row):
    """D0 handoff step; for Fix6 the step at which D0 would have handed over."""
    if row["arm"] != "F":
        return row["handoff_step"]
    step = row["wait_step"] if row["decision_kind"] == "stable_first" else row["first_unstable_step"]
    death = row["episode_end_step"]
    return None if step is None or (death is not None and death < step) else step


def break_reason(ch, slot, stop):
    if stop >= ch["alive"].shape[0]:
        return "budget"
    if not ch["alive"][stop, slot]:
        return "fall" if ch["fell"][stop, slot] else "floor"
    reasons = [key for key, mask in (("grip", ch["held"]), ("position", ch["position"]),
                                     ("direction", ch["direction"])) if not mask[stop, slot]]
    if not reasons:
        raise ValueError("A goal streak ended while every condition still held.")
    return "grip" if "grip" in reasons else "+".join(reasons)


def episode(ch, row, slot):
    h = reference_step(row)
    held = ch["held"][:, slot]
    result = dict(policy=row["policy"], seed=row["seed"], env=slot, decision_kind=row["decision_kind"],
                  handoff_step=h, terminal_success=row["terminal_success"])
    stage = dict(start=True, pick=bool(held.any()))
    stage["handoff"] = stage["pick"] and h is not None
    after = slice(h, None) if stage["handoff"] else slice(0, 0)
    stage["held"] = stage["handoff"] and has_run(held[after], HOLD_STEPS)
    in_position = held & ch["position"][:, slot]
    goal = ch["goal"][:, slot]
    stage["position"] = stage["held"] and bool(in_position[after].any())
    stage["posdir"] = stage["position"] and bool(goal[after].any())
    stage["success"] = stage["posdir"] and has_run(goal[after], HOLD_STEPS)
    if stage["handoff"] and stage["success"] != row["terminal_success"]:
        raise ValueError(f"Rescored success differs for {row['episode_id']} {row['policy']}.")
    result.update({f"stage_{key}": value for key, value in stage.items()})
    death = first(~ch["alive"][:, slot])
    if not stage["pick"]:
        outcome = "no_pick"
    elif not stage["handoff"]:
        outcome = "no_handoff"
    elif not stage["held"]:
        outcome = "not_held"
    elif not stage["position"]:
        outcome = "no_position_survived" if death is None else "no_position_ended"
    elif not stage["posdir"]:
        outcome = "no_direction"
    elif not stage["success"]:
        outcome = "no_hold"
    else:
        outcome = "success"
    result["outcome"] = outcome
    if stage["handoff"]:
        reachable = held[after] & ch["alive"][after, slot]
        result["closest_held_distance_cm"] = (float(100 * ch["distance"][after, slot][reachable].min())
                                              if reachable.any() else None)
    if stage["position"]:
        entry = h + first(in_position[h:])
        inside = in_position.copy()
        inside[:h] = False
        degrees = ch["direction_deg"][:, slot]
        result.update(entry_step=entry, entry_after_handoff=entry - h, entry_frame=START_FRAME + entry,
                      entry_direction_deg=float(degrees[entry]),
                      inside_min_direction_deg=float(degrees[inside].min()),
                      inside_steps=int(inside.sum()),
                      inside_direction_share=float(goal[inside].mean()))
        runs = [(start + h, stop + h) for start, stop in streaks(goal[h:])]
        if runs:
            start, stop = max(runs, key=lambda item: item[1] - item[0])
            result.update(first_goal_after_entry=runs[0][0] - entry, longest_streak=stop - start,
                          longest_start_frame=START_FRAME + start)
            if not stage["success"]:
                reason = break_reason(ch, slot, stop)
                result.update(break_reason=reason, break_frame=START_FRAME + stop,
                              break_after_handoff=stop - h,
                              break_direction_deg=float(degrees[stop]) if stop < len(degrees) else None)
        else:
            result.update(longest_streak=0)
    return result


def success_at(ch, slot, h, limit):
    if h is None:
        return False
    goal = ch["held"][:, slot] & ch["position"][:, slot] & (ch["direction_deg"][:, slot] <= limit)
    return has_run(goal[h:], HOLD_STEPS)


def load_saved(plan, geometry):
    source = json.loads((C.SOURCE / "manifest.json").read_text())
    episodes, sensitivity = [], []
    for policy in ("F",) + C.STATE_POLICIES:
        for seed in source["protocol"]["eval_seeds"]:
            receipt = json.loads(C.source_receipt(policy, seed).read_text())
            path = C.SOURCE / receipt["trace"]
            if C.checksum(path) != receipt["trace_sha256"]:
                raise ValueError(f"Saved trace {path.name} changed.")
            with np.load(path, allow_pickle=False) as trace:
                ch = channels(trace, geometry)
            for row in receipt["rows"]:
                item = episode(ch, row, row["env"])
                episodes.append(item)
                h = item["handoff_step"] if item["stage_handoff"] else None
                sensitivity.append(dict(policy=policy, seed=seed, position=item["stage_position"],
                                        **{str(t): success_at(ch, row["env"], h, t) for t in THRESHOLDS}))
    return episodes, sensitivity


def quat_tilt_deg(quat):
    """Angle between the root's local z axis and the world z axis (quaternion xyzw)."""
    x, y = quat[..., 0], quat[..., 1]
    return np.rad2deg(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def replicate_episodes(out, plan, geometry):
    """Funnel and first-entry body state on the replicate traces; reward-term activity under B."""
    episodes, activity = [], {}
    for job in plan["jobs"]:
        path = C.receipt_path(out, job)
        if not path.is_file():
            continue
        receipt = json.loads(path.read_text())
        with np.load(out / receipt["trace"], allow_pickle=False) as trace:
            arrays = {key: trace[key] for key in trace.files}
        ch = channels(arrays, geometry)
        book, root = arrays["book_state"], arrays["root_state"]
        book_speed = np.linalg.norm(book[..., 7:10], axis=-1)
        book_spin = np.linalg.norm(book[..., 10:13], axis=-1)
        root_speed = np.linalg.norm(root[..., 7:10], axis=-1)
        root_spin = np.linalg.norm(root[..., 10:13], axis=-1)
        tilt = quat_tilt_deg(root[..., 3:7])
        counts = activity.setdefault(job["policy"], Counter())
        steps = np.arange(ch["alive"].shape[0])
        for row in receipt["rows"]:
            slot = row["env"]
            item = episode(ch, row, slot)
            item["replicate"] = True
            if item["stage_position"]:
                t = item["entry_step"]
                item.update(entry_book_speed=float(book_speed[t, slot]), entry_book_spin=float(book_spin[t, slot]),
                            entry_root_height=float(root[t, slot, 2]), entry_root_tilt_deg=float(tilt[t, slot]),
                            entry_root_speed=float(root_speed[t, slot]), entry_root_spin=float(root_spin[t, slot]))
            episodes.append(item)
            h = row["handoff_step"]
            if h is None:
                continue
            # B's terminal reward on the B-controlled part of the episode (core.terminal_bonus semantics).
            controlled = (steps >= h) & ch["alive"][:, slot]
            active = (controlled & ch["held"][:, slot] & (root[:, slot, 2] >= 0.50)
                      & (START_FRAME + steps >= REWARD_START))
            close = ch["position"][:, slot] & ch["direction"][:, slot]
            slow = (book_speed[:, slot] <= 0.20) & (book_spin[:, slot] <= 1.2)
            settled = active & close & slow
            streak = np.zeros(len(steps), dtype=int)
            for t in range(len(steps)):
                streak[t] = min(streak[t - 1] + 1, HOLD_STEPS) if settled[t] and t else int(settled[t])
            proximity = np.exp(-ch["distance"][:, slot] ** 2 / 0.30 ** 2)
            alignment = np.exp(-np.deg2rad(ch["direction_deg"][:, slot]) ** 2 / np.deg2rad(55) ** 2)
            counts.update(controlled=int(controlled.sum()), active=int(active.sum()),
                          near=int((active & (ch["distance"][:, slot] <= 0.25)).sum()),
                          close=int((active & close).sum()), settled=int(settled.sum()),
                          full_streak=int((active & (streak == HOLD_STEPS)).sum()),
                          close_fast_linear=int((active & close & (book_speed[:, slot] > 0.20)).sum()),
                          close_fast_angular=int((active & close & (book_spin[:, slot] > 1.2)).sum()),
                          goal_steps=int((controlled & ch["goal"][:, slot]).sum()),
                          goal_not_slow=int((controlled & ch["goal"][:, slot] & ~slow).sum()))
            for name, value in (("proximity", 0.55 * proximity), ("alignment", 0.20 * proximity * alignment),
                                ("hold", 0.25 * streak / HOLD_STEPS)):
                counts[f"sum_{name}"] += float(value[active].sum())
    return episodes, activity


def training_activity(out, policies):
    """Per 10-epoch share of training samples with B's reward active, read from checkpoint counters."""
    path = out / "training_activity.json"
    cached = json.loads(path.read_text()) if path.is_file() else {}
    source = json.loads((C.SOURCE / "manifest.json").read_text())
    per_interval = source["budget"]["train_envs"] * PPO_HORIZON * 10
    missing = [policy for policy in policies if policy not in cached]
    if missing:
        import torch
        for policy in missing:
            folder = (R.TERMINAL_AB / "training/terminal/nn" if policy == "B0"
                      else R.train_dir(C.SOURCE, policy) / "training/terminal/nn")
            points = []
            for file in sorted(folder.glob("terminal_000*.pth")):
                state = torch.load(str(file), map_location="cpu", weights_only=False)
                env_state = state["env_state"]
                points.append(dict(epoch=int(state["epoch"]), samples=int(env_state["terminal_ab_bonus_samples"]),
                                   bonus=float(env_state["terminal_ab_bonus_sum"])))
                del state
            cached[policy] = points
        C.atomic_json(path, cached)
    result = {}
    for policy in policies:
        previous = dict(samples=0, bonus=0.0)
        rows = []
        for point in cached[policy]:
            samples = point["samples"] - previous["samples"]
            rows.append(dict(epoch=point["epoch"], active_share=samples / per_interval,
                             mean_bonus=(point["bonus"] - previous["bonus"]) / samples / MAIN_ADDITION
                             if samples else float("nan")))
            previous = point
        result[policy] = rows
    return result


def funnel(rows):
    counts = {stage: sum(row[f"stage_{stage}"] for row in rows) for stage in STAGES}
    rates = dict(counts=counts, n=len(rows),
                 position=ratio(counts["position"], counts["start"]),
                 posdir_given_position=ratio(counts["posdir"], counts["position"]),
                 success_given_posdir=ratio(counts["success"], counts["posdir"]),
                 success_given_position=ratio(counts["success"], counts["position"]),
                 success=ratio(counts["success"], counts["start"]))
    rates["outcomes"] = Counter(row["outcome"] for row in rows)
    rates["success_all"] = ratio(sum(row["terminal_success"] for row in rows), len(rows))
    return rates


def smoothed_log(k, n):
    return np.log((k + 0.5) / (n + 1.0))


def decomposition(groups):
    """Share of the cross-policy variance of log final success carried by each stage factor.

    log S = log P(position) + log P(posdir | position) + log P(success | posdir); each share is
    Cov(factor, log S) / Var(log S), so the three shares sum to 1. Rates use +0.5/+1 smoothing.
    """
    factors = {key: [] for key, _ in DECOMPOSITION}
    for counts in groups:
        factors["position"].append(smoothed_log(counts["position"], counts["start"]))
        factors["posdir_given_position"].append(smoothed_log(counts["posdir"], counts["position"]))
        factors["success_given_posdir"].append(smoothed_log(counts["success"], counts["posdir"]))
    total = sum(np.asarray(values) for values in factors.values())
    variance = total.var()
    return {key: float(np.cov(values, total, bias=True)[0, 1] / variance) for key, values in factors.items()}


def leave_one_out(groups):
    """Range of each share when one policy is dropped, to show how much a single policy drives it."""
    shares = [decomposition(groups[:i] + groups[i + 1:]) for i in range(len(groups))]
    return {key: [min(s[key] for s in shares), max(s[key] for s in shares)] for key, _ in DECOMPOSITION}


def spearman(a, b):
    rank = lambda values: np.argsort(np.argsort(values)).astype(float)
    return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])


def seed_counts(rows, policies, seeds):
    table = {(p, s): Counter() for p in policies for s in seeds}
    for row in rows:
        key = (row["policy"], row["seed"])
        if key in table:
            for stage in STAGES:
                table[key][stage] += row[f"stage_{stage}"]
    return table


def bootstrap(rows, policies, seeds):
    """Evaluation-seed bootstrap (same draw for every policy) of the decomposition and conditional rates."""
    table = seed_counts(rows, policies, seeds)
    rng = np.random.default_rng(BOOT_SEED)
    shares, conditional = [], {p: [] for p in policies}
    for _ in range(BOOT_DRAWS):
        draw = rng.choice(seeds, size=len(seeds))
        groups = []
        for policy in policies:
            counts = Counter()
            for seed in draw:
                counts.update(table[policy, seed])
            groups.append(counts)
            conditional[policy].append(ratio(counts["success"], counts["position"]))
        shares.append(decomposition(groups))
    interval = lambda values: [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]
    return ({key: interval([share[key] for share in shares]) for key, _ in DECOMPOSITION},
            {policy: interval(values) for policy, values in conditional.items()})


def median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None


def quantiles(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return [float(q) for q in np.percentile(values, (25, 50, 75))] if values else None


def figures(out, policies, saved, by_policy, sensitivity, training, replicate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["NanumSquare_ac", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    colors = dict(F="0.6", B0="black", control="tab:blue", noise="tab:orange", real="tab:green")
    color = lambda p: colors.get(p.split("_s")[0], "0.3")
    names = []

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for policy in policies:
        counts = by_policy[policy]["counts"]
        ax.plot(range(len(STAGES)), [100 * counts[s] / counts["start"] for s in STAGES], marker="o",
                color=color(policy), alpha=0.9 if policy in ("F", "B0") else 0.6,
                lw=2 if policy in ("F", "B0") else 1, label=label(policy))
    ax.set_xticks(range(len(STAGES)), [STAGE_NAMES[s] for s in STAGES], rotation=25, ha="right")
    ax.set_ylabel("전체 시작 대비 %")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "funnel.png", dpi=130)
    plt.close(fig)
    names.append(("funnel.png", "정책별 단계 통과율(전체 시작 1,728회 대비)"))

    retrained = [p for p in policies if "_s" in p]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (key, title) in zip(axes, DECOMPOSITION):
        for policy in retrained + ["B0"]:
            stats = by_policy[policy]
            ax.scatter(100 * stats[key], 100 * stats["success"], color=color(policy), s=40)
            ax.annotate(policy.split("_s")[-1][-2:] if "_s" in policy else "B0",
                        (100 * stats[key], 100 * stats["success"]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
        ax.set_xlabel(f"{title} (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("최종 성공 (%)")
    fig.tight_layout()
    fig.savefig(folder / "success_vs_stage.png", dpi=130)
    plt.close(fig)
    names.append(("success_vs_stage.png", "최종 성공과 각 단계 비율(파랑 대조, 주황 속도 잡음, 초록 실제 전환, 검정 기존 B)"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    data = [[row["entry_direction_deg"] for row in saved if row["policy"] == p and row["stage_position"]]
            for p in policies[1:]]
    axes[0].boxplot(data, labels=[label(p) for p in policies[1:]], showfliers=False)
    axes[0].axhline(DIRECTION_LIMIT, color="red", ls="--", lw=1)
    axes[0].set_ylabel("첫 위치 진입 시 방향 오차 (°)")
    axes[0].tick_params(axis="x", rotation=60, labelsize=7)
    data = [[row["inside_min_direction_deg"] for row in saved if row["policy"] == p and row["stage_position"]]
            for p in policies[1:]]
    axes[1].boxplot(data, labels=[label(p) for p in policies[1:]], showfliers=False)
    axes[1].axhline(DIRECTION_LIMIT, color="red", ls="--", lw=1)
    axes[1].set_ylabel("위치 안에서 최소 방향 오차 (°)")
    axes[1].tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout()
    fig.savefig(folder / "direction_at_position.png", dpi=130)
    plt.close(fig)
    names.append(("direction_at_position.png", "위치 10 cm 진입 시점과 위치 안 최소 방향 오차(빨간 선 30°)"))

    fig, ax = plt.subplots(figsize=(8, 4))
    for policy in policies[1:]:
        rows = [row for row in sensitivity if row["policy"] == policy]
        ax.plot(THRESHOLDS, [100 * np.mean([row[str(t)] for row in rows]) for t in THRESHOLDS], marker="o",
                color=color(policy), lw=2 if policy == "B0" else 1, label=label(policy))
    ax.axvline(DIRECTION_LIMIT, color="red", ls="--", lw=1)
    ax.set_xlabel("방향 기준 (°)")
    ax.set_ylabel("최종 성공 (%)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "threshold_sensitivity.png", dpi=130)
    plt.close(fig)
    names.append(("threshold_sensitivity.png", "방향 기준 20°~40°에서의 최종 성공(보조 분석)"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for policy, rows in training.items():
        epochs = [row["epoch"] for row in rows]
        axes[0].plot(epochs, [100 * row["active_share"] for row in rows], color=color(policy), alpha=0.8)
        axes[1].plot(epochs, [row["mean_bonus"] for row in rows], color=color(policy), alpha=0.8)
    axes[0].set_ylabel("보상 활성 표본 비율 (%)")
    axes[1].set_ylabel("활성 표본당 평균 보상 (가중치 0.60 제외)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "training_activity.png", dpi=130)
    plt.close(fig)
    names.append(("training_activity.png", "학습 중 추가 보상 활성 비율과 활성 표본당 평균 보상(10 epoch 구간)"))

    entries = [row for row in replicate if row["stage_position"]]
    if entries:
        keys = (("entry_book_speed", "책 선속도 (m/s)"), ("entry_book_spin", "책 각속도 (rad/s)"),
                ("entry_root_tilt_deg", "몸통 기울기 (°)"), ("entry_direction_deg", "방향 오차 (°)"))
        fig, axes = plt.subplots(1, len(keys), figsize=(14, 3.6))
        for ax, (key, title) in zip(axes, keys):
            ax.hist([[row[key] for row in entries if row["stage_success"]],
                     [row[key] for row in entries if not row["stage_success"]]],
                    bins=30, label=["성공", "실패"], density=True, alpha=0.7)
            ax.set_xlabel(title)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / "entry_state.png", dpi=130)
        plt.close(fig)
        names.append(("entry_state.png", "반복 실행에서 첫 위치 진입 시점의 책·몸 상태(성공/실패 회차, 13개 정책 합산)"))
    return names


def write_csv(path, rows):
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, plan):
    source = json.loads((C.SOURCE / "manifest.json").read_text())
    geometry, seeds = source["geometry"], source["protocol"]["eval_seeds"]
    policies = ["F", *C.STATE_POLICIES]
    retrained = [p for p in policies if "_s" in p]
    saved, sensitivity = load_saved(plan, geometry)
    by_policy = {p: funnel([row for row in saved if row["policy"] == p]) for p in policies}
    shares = decomposition([by_policy[p]["counts"] for p in retrained])
    loo = leave_one_out([by_policy[p]["counts"] for p in retrained])
    correlation = {key: spearman([by_policy[p][key] for p in retrained], [by_policy[p]["success"] for p in retrained])
                   for key, _ in DECOMPOSITION}
    outcome_spread = {}
    for outcome in OUTCOMES[2:]:
        values = [ratio(by_policy[p]["outcomes"].get(outcome, 0), by_policy[p]["counts"]["handoff"]) for p in retrained]
        outcome_spread[outcome] = dict(mean=float(np.mean(values)), low=float(min(values)), high=float(max(values)),
                                       sd=float(np.std(values)))
    share_ci, conditional_ci = bootstrap(saved, retrained + ["B0"], seeds)
    replicate, activity = replicate_episodes(out, plan, geometry)
    rep_policy = {p: funnel([row for row in replicate if row["policy"] == p]) for p in C.STATE_POLICIES}
    training = training_activity(out, list(C.STATE_POLICIES))
    figure_names = figures(out, policies, saved, by_policy, sensitivity, training, replicate)
    write_csv(out / "episodes.csv", saved)
    if replicate:
        write_csv(out / "replicate_episodes.csv", replicate)

    jobs_done = sum(C.receipt_path(out, job).is_file() for job in plan["jobs"])
    b_rows = [row for row in saved if row["policy"] != "F"]
    handed = [row for row in b_rows if row["stage_handoff"]]
    outcome_all = Counter(row["outcome"] for row in handed)
    failures = {key: value for key, value in outcome_all.items() if key != "success"}
    before = failures.get("not_held", 0) + failures.get("no_position_ended", 0) + failures.get("no_position_survived", 0)
    direction_fail = failures.get("no_direction", 0)
    hold_fail = failures.get("no_hold", 0)
    largest = max((("before_position", before), ("direction", direction_fail), ("hold", hold_fail)),
                  key=lambda item: item[1])[0]
    post_share = shares["posdir_given_position"] + shares["success_given_posdir"]
    h1 = ("지지" if post_share > 0.5 and shares["position"] < 0.5 else
          "반박" if shares["position"] > 0.5 else "판단 보류")
    breaks = Counter(row.get("break_reason") for row in b_rows if row["outcome"] == "no_hold")
    retrained_rows = [row for row in saved if row["policy"] in retrained]
    position_rows = [row for row in retrained_rows if row["stage_position"]]
    hold_rows = [row for row in retrained_rows if row["outcome"] == "no_hold"]
    hold_direction = [row for row in hold_rows if "direction" in row["break_reason"]]
    hold_direction_near = [row for row in hold_direction if row["break_direction_deg"] is not None
                           and row["break_direction_deg"] <= NEAR_BOUNDARY[1]]
    near_boundary = [row for row in position_rows if row["outcome"] == "no_direction"
                     and NEAR_BOUNDARY[0] < row["inside_min_direction_deg"] <= NEAR_BOUNDARY[1]]
    late_break = [row for row in b_rows if row.get("break_frame") is not None and row["break_frame"] > TRAIN_LAST_FRAME]
    breaks_total = [row for row in b_rows if row.get("break_frame") is not None]

    lines = [
        "# 1단계 · 종단 배치 실패 분해 (새 학습 없음)",
        "",
        f"[NEW_PLAN.md 4절](../../../../../../NEW_PLAN.md#4-1단계-새-학습-없이-기존-정책의-실패를-분해)을 "
        "실행한 결과다. 기존 B(B0)와 재학습 12개 정책(대조·속도 잡음·실제 전환 × 학습 seed 51001–51004)을 "
        "같은 D0 즉시 전환 평가(seed 75001–75024 × 72 시작 상태 = 정책당 1,728회)에서 단계별로 나눴다. "
        "Fix6 유지(F)는 D0가 인계했을 시점을 기준으로 같은 단계를 셌다.",
        "",
        f"- 원자료: `{plan['source']}`의 저장 궤적(보고된 수치와 같은 실행)",
        f"- 반복 실행: {jobs_done}/{len(plan['jobs'])} job 완료. closed loop는 같은 seed·코드에서도 비트 단위로 "
        "재현되지 않는다(저장 궤적끼리도 인계 전 7스텝 안팎에서 갈라짐). 그래서 반복 실행은 같은 절차의 "
        "독립 표본으로 쓰고, 저장 궤적에 없는 책 속도·몸 상태만 여기서 읽는다.",
        "- 단계 정의: 집기 = 책을 든 상태(손목 ≤ 0.30 m, 책 ≥ 책상 + 0.05 m)가 한 번 이상, 보유 = 인계 후 10스텝 "
        "연속 보유, 위치 = 인계 후 보유 중 목표 0.10 m 이내, 방향 = 같은 스텝에 30° 이내, 유지 = 위치·방향·보유 "
        "10스텝 연속(최종 성공과 같은 판정).",
        "",
        "## 결론",
        "",
        f"- **H1 판정: {h1}.** 재학습 12개 정책의 최종 성공 차이(log 척도 분산)를 단계별로 나누면 위치 도달 "
        f"{100 * shares['position']:.0f}% [{100 * share_ci['position'][0]:.0f}, {100 * share_ci['position'][1]:.0f}], "
        f"방향 | 위치 {100 * shares['posdir_given_position']:.0f}% "
        f"[{100 * share_ci['posdir_given_position'][0]:.0f}, {100 * share_ci['posdir_given_position'][1]:.0f}], "
        f"유지 | 위치·방향 {100 * shares['success_given_posdir']:.0f}% "
        f"[{100 * share_ci['success_given_posdir'][0]:.0f}, {100 * share_ci['success_given_posdir'][1]:.0f}]였다"
        "(괄호는 평가 seed bootstrap 95% 구간). 사전 규칙: 위치 이후 두 단계의 합이 50%를 넘고 위치 단계가 "
        "50% 미만이면 지지, 위치 단계가 50%를 넘으면 반박. 한 정책씩 빼고 다시 계산하면 위치 도달 "
        f"{100 * loo['position'][0]:.0f}~{100 * loo['position'][1]:.0f}%, 방향 | 위치 "
        f"{100 * loo['posdir_given_position'][0]:.0f}~{100 * loo['posdir_given_position'][1]:.0f}%, 유지 | 위치·방향 "
        f"{100 * loo['success_given_posdir'][0]:.0f}~{100 * loo['success_given_posdir'][1]:.0f}%였다. 12개 정책에서 최종 "
        "성공과의 순위 상관은 " + ", ".join(f"{name} {correlation[key]:+.2f}" for key, name in DECOMPOSITION) + ".",
        f"- **가장 많은 실패(4.3 판정 경로):** B가 인계받은 {len(handed):,}회 중 위치 전 실패 {before:,}회, "
        f"위치 후 방향 미충족 {direction_fail:,}회, 방향까지 맞춘 뒤 유지 실패 {hold_fail:,}회, 성공 "
        f"{outcome_all.get('success', 0):,}회. 횟수로는 **{dict(before_position='목표 위치 자체에 도달하지 못함', direction='위치에는 도착하지만 방향 30°에 진입하지 못함', hold='위치·방향을 맞추지만 10스텝을 유지하지 못함')[largest]}**이 가장 많다.",
        "- **정책 간 차이가 나는 곳:** 재학습 12개 정책에서 인계 대비 비율의 범위(표준편차)는 " + ", ".join(
            f"{OUTCOME_NAMES[o]} {pct(v['low'])}–{pct(v['high'])} ({100 * v['sd']:.1f}%p)" for o, v in outcome_spread.items())
        + ". 위치 전 실패는 자주 일어나지만 학습 seed에 따라 거의 변하지 않는다.",
        f"- 방향까지 맞춘 뒤 10스텝을 채우지 못한 재학습 정책 회차 {len(hold_rows):,}회 중 {len(hold_direction):,}회는 방향 조건이 "
        f"먼저(또는 위치와 함께) 깨졌고, 그중 {len(hold_direction_near):,}회는 깨진 시점 방향 오차가 {NEAR_BOUNDARY[1]}° 이하였다.",
        "- 퍼널의 최종 성공은 B가 인계받은 회차만 센다. 판단 없음(D0 인계 없음) 회차를 Fix6가 끝까지 수행해 성공한 경우는 "
        "아래 표의 '전체 성공'에만 들어간다.",
    ]
    lines += ["", "## 정책별 단계 통과", "",
              "전체 시작 대비 %. 마지막 세 열은 조건부 비율이고, 괄호는 평가 seed bootstrap 95% 구간이다.", "",
              "| 정책 | " + " | ".join(STAGE_NAMES[s] for s in STAGES[1:]) + " | 방향 \\| 위치 | 유지 \\| 위치·방향 | 성공 \\| 위치 | 전체 성공 |",
              "|---|" + "---|" * (len(STAGES) - 1) + "---|---|---|---|"]
    for policy in policies:
        stats = by_policy[policy]
        counts = stats["counts"]
        ci = conditional_ci.get(policy)
        tail = f" [{pct(ci[0])}, {pct(ci[1])}]" if ci else ""
        lines.append(f"| {label(policy)} | " + " | ".join(pct(counts[s] / counts["start"]) for s in STAGES[1:])
                     + f" | {pct(stats['posdir_given_position'])} | {pct(stats['success_given_posdir'])} | "
                       f"{pct(stats['success_given_position'])}{tail} | {pct(stats['success_all'])} |")
    spread = lambda key: (min(by_policy[p][key] for p in retrained), max(by_policy[p][key] for p in retrained))
    lines += ["", "재학습 12개 정책의 범위: " + ", ".join(
        f"{name} {pct(spread(key)[0])}–{pct(spread(key)[1])}" for key, name in
        (("position", "위치 도달"), ("posdir_given_position", "방향 | 위치"),
         ("success_given_posdir", "유지 | 위치·방향"), ("success", "최종 성공")))]

    lines += ["", "## 실패 유형(인계 이후, 회차 단위)", "",
              "| 정책 | " + " | ".join(OUTCOME_NAMES[o] for o in OUTCOMES[2:]) + " |",
              "|---|" + "---|" * len(OUTCOMES[2:])]
    for policy in policies[1:]:
        outcomes = by_policy[policy]["outcomes"]
        handed_n = by_policy[policy]["counts"]["handoff"]
        lines.append(f"| {label(policy)} | " + " | ".join(f"{outcomes.get(o, 0)} ({pct(ratio(outcomes.get(o, 0), handed_n))})"
                                                          for o in OUTCOMES[2:]) + " |")

    lines += ["", "## 위치 도달 이후", "",
              "첫 위치 진입 시점 방향 오차, 위치 안에서 가장 작았던 방향 오차, 위치 안 스텝 중 방향도 맞은 비율, "
              "가장 긴 동시 충족 길이의 중앙값(사분위)이다.", "",
              "| 정책 | 위치 도달 회차 | 진입 시 방향 | 위치 안 최소 방향 | 방향 충족 스텝 비율 | 최장 동시 충족 | 진입까지 스텝 |",
              "|---|---|---|---|---|---|---|"]
    fmt = lambda q, unit="": "–" if q is None else f"{q[1]:.1f}{unit} ({q[0]:.1f}–{q[2]:.1f})"
    for policy in policies[1:]:
        rows = [row for row in saved if row["policy"] == policy and row["stage_position"]]
        lines.append(f"| {label(policy)} | {len(rows)} | {fmt(quantiles([r['entry_direction_deg'] for r in rows]), '°')} | "
                     f"{fmt(quantiles([r['inside_min_direction_deg'] for r in rows]), '°')} | "
                     f"{fmt(quantiles([100 * r['inside_direction_share'] for r in rows]), '%')} | "
                     f"{fmt(quantiles([r['longest_streak'] for r in rows]))} | "
                     f"{fmt(quantiles([r['entry_after_handoff'] for r in rows]))} |")
    lines += ["", f"- 재학습 정책에서 위치에 도달했지만 방향을 한 번도 맞추지 못한 회차 중 위치 안 최소 방향 오차가 "
              f"30°~40°인 경우는 {len(near_boundary)}회(방향 미충족 {sum(r['outcome'] == 'no_direction' for r in position_rows)}회 중)였다."]
    lines += ["", "### 동시 충족이 먼저 깨진 조건", "",
              "방향까지 맞췄지만 10스텝을 채우지 못한 회차에서, 가장 긴 동시 충족 직후 처음 깨진 조건이다.", "",
              "| 정책 | 회차 | " + " | ".join(BREAK_NAMES.values()) + " | 위치+방향 | 최장 길이 중앙값 |",
              "|---|---|" + "---|" * (len(BREAK_NAMES) + 2)]
    for policy in policies[1:]:
        rows = [row for row in saved if row["policy"] == policy and row["outcome"] == "no_hold"]
        reason = Counter(row["break_reason"] for row in rows)
        lines.append(f"| {label(policy)} | {len(rows)} | " + " | ".join(str(reason.get(k, 0)) for k in BREAK_NAMES)
                     + f" | {reason.get('position+direction', 0)} | {median([r['longest_streak'] for r in rows]) or '–'} |")
    lines += ["", f"- 동시 충족이 깨진 시점이 B 학습 episode의 마지막 프레임({TRAIN_LAST_FRAME}, 시작 프레임 최대 "
              f"{START_MAX} + {TRAIN_HORIZON}스텝)보다 뒤인 경우: {len(late_break)}/{len(breaks_total)}회. "
              "평가는 프레임 301까지 진행하므로 B는 학습 때보다 긴 시간을 버텨야 한다."]

    lines += ["", "## 방향 기준 민감도(보조)", "", "주 성공 기준은 30°로 유지한다. 같은 저장 궤적을 다른 방향 기준으로 다시 판정했다.", "",
              "| 정책 | " + " | ".join(f"{t}°" for t in THRESHOLDS) + " |", "|---|" + "---|" * len(THRESHOLDS)]
    for policy in policies[1:]:
        rows = [row for row in sensitivity if row["policy"] == policy]
        lines.append(f"| {label(policy)} | " + " | ".join(pct(np.mean([row[str(t)] for row in rows])) for t in THRESHOLDS) + " |")

    lines += ["", "## 추가 보상 항의 활성", "",
              "추가 보상 = 0.60 × (0.55 × 위치 접근 + 0.20 × 위치 접근 × 방향 정렬 + 0.25 × 안정 유지 길이/10). "
              "책을 들고(손목 ≤ 0.30 m, 책 ≥ 책상 + 0.05 m, 골반 ≥ 0.50 m) 프레임 105 이후일 때만 켜진다. 안정 유지 항은 "
              "위치·방향에 더해 책 선속도 ≤ 0.20 m/s, 각속도 ≤ 1.2 rad/s일 때만 늘어난다.", "",
              "### 학습 중(체크포인트 누적 카운터)", "",
              "학습 로그에는 항별 기록이 없다. 체크포인트에 저장된 누적 활성 표본 수와 보상 합에서 10 epoch 구간마다 "
              "활성 비율(전체 학습 표본 중)과 활성 표본당 평균 보상(0~1, 가중치 0.60 제외)을 계산했다.", "",
              "| 정책 | 활성 비율 처음 → 끝 | 활성 표본당 평균 보상 처음 → 끝 |", "|---|---|---|"]
    for policy in C.STATE_POLICIES:
        rows = training[policy]
        lines.append(f"| {label(policy)} | {pct(rows[0]['active_share'])} → {pct(rows[-1]['active_share'])} | "
                     f"{rows[0]['mean_bonus']:.3f} → {rows[-1]['mean_bonus']:.3f} |")
    if activity:
        lines += ["", "### D0 평가 중(반복 실행, B가 제어한 스텝)", "",
                  "활성 스텝 중 각 조건이 켜진 비율과, 항별 평균 보상(가중치 0.60 제외)이다. '동시 충족 중 빠름'은 "
                  "성공 조건(위치·방향·보유)을 만족했지만 속도 조건 때문에 안정 유지 항이 늘지 않은 스텝의 비율이다.", "",
                  "| 정책 | 활성 스텝 | 0.25 m 이내 | 위치·방향 | 안정(속도 포함) | 유지 10 | 동시 충족 중 빠름 | 위치 접근 | 방향 결합 | 안정 유지 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for policy in C.STATE_POLICIES:
            a = activity.get(policy)
            if not a or not a["active"]:
                continue
            share = lambda key: pct(ratio(a[key], a["active"]))
            lines.append(f"| {label(policy)} | {a['active']:,} | {share('near')} | {share('close')} | {share('settled')} | "
                         f"{share('full_streak')} | {pct(ratio(a['goal_not_slow'], a['goal_steps']))} | "
                         f"{a['sum_proximity'] / a['active']:.3f} | {a['sum_alignment'] / a['active']:.3f} | "
                         f"{a['sum_hold'] / a['active']:.3f} |")

    entries = [row for row in replicate if row["stage_position"]]
    if replicate:
        lines += ["", "## 반복 실행 · 첫 위치 진입 시 책과 몸 상태", "",
                  "저장 궤적에는 속도와 몸 상태가 없어 반복 실행에서 읽었다. 반복 실행의 단계 비율이 저장 궤적과 "
                  "비슷한지 먼저 확인한다.", "",
                  "| 정책 | 위치 도달 저장 / 반복 | 최종 성공 저장 / 반복 |", "|---|---|---|"]
        for policy in C.STATE_POLICIES:
            if rep_policy[policy]["n"]:
                lines.append(f"| {label(policy)} ({rep_policy[policy]['n']}회) | {pct(by_policy[policy]['position'])} / "
                             f"{pct(rep_policy[policy]['position'])} | {pct(by_policy[policy]['success'])} / "
                             f"{pct(rep_policy[policy]['success'])} |")
        keys = (("entry_direction_deg", "방향 오차 (°)"), ("entry_book_speed", "책 선속도 (m/s)"),
                ("entry_book_spin", "책 각속도 (rad/s)"), ("entry_root_height", "골반 높이 (m)"),
                ("entry_root_tilt_deg", "몸통 기울기 (°)"), ("entry_root_speed", "골반 선속도 (m/s)"),
                ("entry_root_spin", "골반 각속도 (rad/s)"))
        lines += ["", "첫 위치 진입 시점 값의 중앙값(사분위), 13개 정책 합산:", "",
                  "| 값 | 최종 성공 회차 | 실패 회차 |", "|---|---|---|"]
        for key, title in keys:
            lines.append(f"| {title} | {fmt(quantiles([r[key] for r in entries if r['stage_success']]))} | "
                         f"{fmt(quantiles([r[key] for r in entries if not r['stage_success']]))} |")
        lines += ["", "| 정책 | 진입 회차 | 책 선속도 | 책 각속도 | 몸통 기울기 |", "|---|---|---|---|---|"]
        for policy in C.STATE_POLICIES:
            rows = [r for r in entries if r["policy"] == policy]
            if rows:
                lines.append(f"| {label(policy)} | {len(rows)} | {fmt(quantiles([r['entry_book_speed'] for r in rows]))} | "
                             f"{fmt(quantiles([r['entry_book_spin'] for r in rows]))} | "
                             f"{fmt(quantiles([r['entry_root_tilt_deg'] for r in rows]), '°')} |")

    lines += ["", "## 그림", ""] + [f"- [{text}](figures/{name})" for name, text in figure_names]
    lines += ["", "## 파일", "", "- `episodes.csv`: 저장 궤적의 회차별 단계·진입·최장 충족·깨진 조건",
              "- `replicate_episodes.csv`: 반복 실행의 같은 항목과 진입 시점 책·몸 상태",
              "- `training_activity.json`: 체크포인트별 누적 보상 활성 카운터", "- `summary.json`: 위 표의 수치"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

    summary = dict(
        jobs_done=jobs_done, jobs=len(plan["jobs"]), h1=h1, variance_share=shares, variance_share_ci=share_ci,
        variance_share_leave_one_out=loo, spearman_with_success=correlation, outcome_spread=outcome_spread,
        hold_failures=len(hold_rows), hold_direction_breaks=len(hold_direction),
        hold_direction_breaks_within_40=len(hold_direction_near),
        largest_failure=largest, handed=len(handed), outcomes_after_handoff=dict(outcome_all),
        policies={p: dict(counts=by_policy[p]["counts"], **{k: by_policy[p][k] for k in
                  ("position", "posdir_given_position", "success_given_posdir", "success_given_position", "success")},
                  outcomes=dict(by_policy[p]["outcomes"]), success_given_position_ci=conditional_ci.get(p))
                  for p in policies},
        hold_break_reasons=dict(breaks), near_boundary_direction_failures=len(near_boundary),
        breaks_after_training_frame=[len(late_break), len(breaks_total)],
        replicate={p: dict(n=rep_policy[p]["n"], position=rep_policy[p]["position"], success=rep_policy[p]["success"])
                   for p in C.STATE_POLICIES if rep_policy[p]["n"]},
        eval_reward_activity={p: dict(a) for p, a in activity.items()},
        threshold_success={p: {str(t): float(np.mean([r[str(t)] for r in sensitivity if r["policy"] == p]))
                               for t in THRESHOLDS} for p in policies})
    C.atomic_json(out / "summary.json", json.loads(json.dumps(summary, default=float).replace("NaN", "null")))
