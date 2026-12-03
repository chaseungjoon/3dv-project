"""CPU report for steps 2 and 3: funnel per policy, paired arm differences and a two-level bootstrap."""
import json
from collections import Counter
import sys

import numpy as np

import ts_config as C
sys.path.insert(0, str(C.HERE.parent / "terminal_diagnosis"))
from diag_analysis import channels, decomposition, episode, funnel  # noqa: E402

COMPARISONS = (("terminal", "switch", "H2: B 종단 상태 − A 전환 상태"),
               ("reward", "terminal", "H3: C 종단+보상 − B 종단 상태"))
METRICS = (("success", "최종 성공"), ("position", "위치 도달"), ("success_given_position", "성공 \\| 위치"),
           ("posdir_given_position", "방향 \\| 위치"), ("pick", "집기"))


def pct(value):
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"


def pp(value):
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:+.1f}%p"


def label(policy):
    if policy in C.ARM_NAMES:
        return C.ARM_NAMES[policy]
    arm, seed = policy.split("_s")
    return f"{C.ARM_NAMES[arm]} {seed}"


def d0_policy(out, plan, policy):
    """Episodes of one policy if every evaluation seed is complete, else None."""
    rows = []
    for seed in plan["protocol"]["eval_seeds"]:
        path = out / f"d0_{policy}_{seed}.json"
        if not path.is_file():
            return None
        receipt = json.loads(path.read_text())
        trace = out / receipt["trace"]
        if C.checksum(trace) != receipt["trace_sha256"]:
            raise ValueError(f"{trace.name} changed.")
        with np.load(trace, allow_pickle=False) as data:
            ch = channels(data, plan["geometry"])
        for row in receipt["rows"]:
            item = episode(ch, row, row["env"])
            item.update(floor=row["floor"], fall=row["fall"], grip_loss=row["grip_loss"])
            rows.append(item)
    return rows


def summarize(rows):
    stats = funnel(rows)
    n = len(rows)
    inside = [row for row in rows if row["stage_position"]]
    stats.update(pick=stats["counts"]["pick"] / n, floor=np.mean([row["floor"] for row in rows]),
                 fall=np.mean([row["fall"] for row in rows]), grip_loss=np.mean([row["grip_loss"] for row in rows]),
                 longest_streak=float(np.median([row["longest_streak"] for row in inside])) if inside else None,
                 inside_direction_share=float(np.mean([row["inside_direction_share"] for row in inside]))
                 if inside else None,
                 inside_min_direction=float(np.median([row["inside_min_direction_deg"] for row in inside]))
                 if inside else None)
    return stats


def seed_table(rows, seeds):
    table = {seed: Counter() for seed in seeds}
    for row in rows:
        counter = table[row["seed"]]
        counter["start"] += 1
        for stage in ("pick", "position", "posdir", "success"):
            counter[stage] += row[f"stage_{stage}"]
    return table


def metric(counts, name):
    """counts: dict of arrays over pooled evaluation seeds. Conditional rates without support are NaN."""
    if name in ("success_given_position", "posdir_given_position"):
        top = counts["success" if name == "success_given_position" else "posdir"]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts["position"] > 0, top / np.where(counts["position"] > 0, counts["position"], 1), np.nan)
    return counts[name] / counts["start"]


def difference(after, before):
    return np.nan if after is None or before is None else after - before


def bootstrap(tables, arm_b, arm_a, train_seeds, eval_seeds, draws, seed):
    """Two-level bootstrap of the paired arm difference: training seeds (paired) and evaluation seeds (shared)."""
    stages = ("start", "pick", "position", "posdir", "success")
    arrays = {arm: {stage: np.array([[tables[f"{arm}_s{t}"][e][stage] for e in eval_seeds] for t in train_seeds],
                                    dtype=float) for stage in stages} for arm in (arm_a, arm_b)}
    rng = np.random.default_rng(seed)
    k, n = len(train_seeds), len(eval_seeds)
    result = {name: {"both": [], "eval": []} for name, _ in METRICS}
    for _ in range(draws):
        t = rng.integers(0, k, k)
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for mode, rows, weights in (("both", t, w), ("eval", np.arange(k), w)):
            pooled = {arm: {stage: arrays[arm][stage][rows] @ weights for stage in stages} for arm in arrays}
            for name, _ in METRICS:
                diff = metric(pooled[arm_b], name) - metric(pooled[arm_a], name)
                result[name][mode].append(float(np.nanmean(diff)) if np.isfinite(diff).any() else np.nan)

    def interval(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else [np.nan, np.nan]
    return {name: {mode: interval(v) for mode, v in modes.items()} for name, modes in result.items()}


def verdict(comparison, plan):
    interval = comparison["interval"]["success"]["both"]
    improved, k = comparison["improved_seeds"], comparison["seeds"]
    guard = (comparison["mean"]["pick"] >= -C.GUARD_PICK and comparison["mean"]["position"] >= -C.GUARD_POSITION)
    effect = interval[0] > 0 and improved >= C.MIN_IMPROVED_SEEDS
    if effect and guard:
        return "효과 있음 (사전 기준 충족)", True
    if effect and not guard:
        return "최종 성공은 늘었지만 집기·위치 보호 기준 위반", False
    if comparison["interval"]["position"]["both"][0] > 0 and interval[0] <= 0:
        return "위치만 개선, 최종 성공은 불확실", False
    if interval[1] < 0:
        return "악화", False
    if interval[0] > 0:
        return f"불확실 (구간은 0보다 크지만 개선 시드 {improved}/{k}, 기준 {C.MIN_IMPROVED_SEEDS}개)", False
    if improved >= 1:
        return f"불확실 ({improved}/{k} 시드에서만 개선, 구간이 0 포함)", False
    return "효과 없음", False


def figures(out, plan, stats, arms_complete):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["NanumSquare_ac", "DejaVu Sans"], "axes.unicode_minus": False})
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    seeds = arms_complete
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, title) in zip(axes, (("success", "최종 성공 (전체 시작)"), ("position", "위치 도달"),
                                       ("success_given_position", "성공 | 위치"))):
        for seed in seeds:
            values = [np.nan if stats[f"{arm}_s{seed}"][key] is None else 100 * stats[f"{arm}_s{seed}"][key] for arm in C.ARMS]
            ax.plot(range(len(C.ARMS)), values, marker="o", alpha=0.7, label=str(seed))
        if "B0" in stats:
            ax.axhline(100 * stats["B0"][key], color="gray", ls="--", lw=1, label="기존 B")
        ax.set_xticks(range(len(C.ARMS)), [C.ARM_NAMES[arm] for arm in C.ARMS])
        ax.set_title(title)
        ax.set_ylabel("%")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(folder / "paired_seeds.png", dpi=130)
    plt.close(fig)


def write_report(out, plan):
    protocol = plan["protocol"]
    eval_seeds, train_seeds = protocol["eval_seeds"], protocol["train_seeds"]
    lines = [f"# 2·3단계: 종단 상태 시작점과 보상 한 항 ({plan['profile']})", "",
             f"질문: {protocol['question']}", "",
             "주 지표는 D0 폐루프 72개 교란 시작 × 평가 시드의 **최종 성공**(인계 후 10 cm·30°·10스텝 연속)이다. "
             "학습 시드가 같은 세 군을 짝지어 비교한다.", ""]

    banks_path = out / "banks.json"
    if banks_path.is_file():
        banks = json.loads(banks_path.read_text())
        near = banks["near_goal"]
        lines += ["## 학습 시작 상태", "",
                  "| 군 | 상태 수 | 집기 후 | D0 전환 | 목표 근처 | 프레임 |", "|---|---:|---:|---:|---:|---|"]
        for arm, info in banks["banks"].items():
            o = info["origins"]
            lines.append(f"| {arm} | {info['count']} | {o['base']} | {o['real']} | {o['terminal']} | "
                         f"{banks['frames'][arm][0]}–{banks['frames'][arm][1]} |")
        lines += ["", f"목표 근처 후보 {banks['pool']}개(정책 13개의 새 시드 폐루프)에서 {protocol['sizes']['terminal']}개를 "
                  f"무작위로 골랐다. 선택된 상태의 10/50/90 분위: 거리 "
                  f"{' / '.join(f'{100 * v:.0f}' for v in near['distance'])} cm, 방향 오차 "
                  f"{' / '.join(f'{v:.0f}' for v in near['direction_deg'])}°, 책 속도 "
                  f"{' / '.join(f'{v:.2f}' for v in near['book_speed'])} m/s, 각속도 "
                  f"{' / '.join(f'{v:.1f}' for v in near['book_spin'])} rad/s. 위치 10 cm 안 "
                  f"{pct(banks['near_goal_inside_position'])}, 마지막 위상(149) {pct(banks['near_goal_late_frame'])}.", ""]

    stats, rows_by_policy = {}, {}
    for policy in plan["policies"]:
        rows = d0_policy(out, plan, policy)
        if rows is not None:
            rows_by_policy[policy] = rows
            stats[policy] = summarize(rows)
    post, training = {}, {}
    for policy in plan["policies"][1:]:
        folder = C.train_dir(out, policy)
        if (folder / "eval_terminal_post.json").is_file():
            data = json.loads((folder / "eval_terminal_post.json").read_text())
            post[policy] = dict(success=np.mean([r["terminal_success"] for r in data["rows"]]),
                                position=np.mean([r["position_reached"] for r in data["rows"]]))
        if (folder / "train_terminal.json").is_file():
            data = json.loads((folder / "train_terminal.json").read_text())
            per = plan["budget"]["train_envs"] * 32 * plan["budget"]["extra_epochs"]
            training[policy] = dict(active=data["bonus_samples"] / per,
                                    mean=data["bonus_sum"] / max(data["bonus_samples"], 1) / plan["budget"]["reward_weight"],
                                    minutes=data["elapsed_seconds"] / 60)

    lines += ["## 정책별 결과", "",
              "| 정책 | 집기 | 위치 | 방향\\|위치 | 성공\\|위치 | **최종 성공** | 최장 유지(중앙) | 바닥 | 낙상 | 놓침 | "
              "집기 후 정상 성공 | 학습 보상 활성 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for policy in plan["policies"]:
        if policy not in stats:
            continue
        s = stats[policy]
        streak = "–" if s["longest_streak"] is None else f"{s['longest_streak']:.0f}"
        lines.append(f"| {label(policy)} | {pct(s['pick'])} | {pct(s['position'])} | {pct(s['posdir_given_position'])} | "
                     f"{pct(s['success_given_position'])} | **{pct(s['success'])}** | {streak} | {pct(s['floor'])} | "
                     f"{pct(s['fall'])} | {pct(s['grip_loss'])} | {pct(post.get(policy, {}).get('success'))} | "
                     f"{pct(training.get(policy, {}).get('active'))} |")
    lines += ["", "집기 후 정상 성공: 교란 없는 기존 B 시험 상태 233개 × 시드 4개(정상 조건). 학습 보상 활성: 학습 표본 중 종단 보상이 "
              "켜진 비율.", ""]

    complete = [t for t in train_seeds if all(f"{arm}_s{t}" in stats for arm in C.ARMS)]
    summary = dict(stats={p: {k: v for k, v in s.items() if k not in ("outcomes", "counts")} for p, s in stats.items()},
                   post=post, training=training, complete_seeds=complete, comparisons={})
    if complete:
        lines += ["## 군별 요약 (학습 시드 평균)", "",
                  "| 군 | 시드 | 최종 성공 평균 | 시드 sd | 최소–최대 | 위치 | 성공\\|위치 | 집기 후 정상 성공 |",
                  "|---|---:|---:|---:|---|---:|---:|---:|"]
        for arm in C.ARMS:
            values = np.array([stats[f"{arm}_s{t}"]["success"] for t in complete])
            position = np.mean([stats[f"{arm}_s{t}"]["position"] for t in complete])
            given = np.mean([stats[f"{arm}_s{t}"]["success_given_position"] for t in complete])
            normal = [post[f"{arm}_s{t}"]["success"] for t in complete if f"{arm}_s{t}" in post]
            lines.append(f"| {C.ARM_NAMES[arm]} | {len(complete)} | **{pct(values.mean())}** | {pp(values.std(ddof=1) if len(values) > 1 else None).lstrip('+')} | "
                         f"{pct(values.min())}–{pct(values.max())} | {pct(position)} | {pct(given)} | "
                         f"{pct(np.mean(normal)) if normal else '–'} |")
            groups = [{stage: sum(r[f"stage_{stage}"] for r in rows_by_policy[f"{arm}_s{t}"])
                       for stage in ("start", "position", "posdir", "success")} for t in complete]
            if len(groups) > 2:
                summary.setdefault("decomposition", {})[arm] = decomposition(groups)
        lines.append("")
        if "decomposition" in summary:
            lines += ["학습 시드 간 log 최종 성공 분산의 단계별 몫(1단계와 같은 분해):", "",
                      "| 군 | 위치 | 방향 \\| 위치 | 유지 \\| 위치·방향 |", "|---|---:|---:|---:|"]
            for arm, share in summary["decomposition"].items():
                lines.append(f"| {C.ARM_NAMES[arm]} | {pct(share['position'])} | {pct(share['posdir_given_position'])} | "
                             f"{pct(share['success_given_posdir'])} |")
            lines.append("")

        tables = {p: seed_table(rows_by_policy[p], eval_seeds) for p in rows_by_policy if p != "B0"}
        for arm_b, arm_a, title in COMPARISONS:
            per_seed = {name: [difference(stats[f"{arm_b}_s{t}"][name], stats[f"{arm_a}_s{t}"][name]) for t in complete]
                        for name, _ in METRICS}
            comparison = dict(seeds=len(complete), mean={k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                                                         for k, v in per_seed.items()},
                              per_seed=per_seed, improved_seeds=int(sum(d > 0 for d in per_seed["success"])))
            comparison["interval"] = bootstrap(tables, arm_b, arm_a, complete, eval_seeds,
                                               protocol["bootstrap_draws"] if len(complete) > 1 else 200,
                                               protocol["bootstrap_seed"])
            comparison["verdict"], comparison["effect"] = verdict(comparison, plan)
            if len(complete) < len(train_seeds):
                comparison["verdict"] = f"판정 보류 (학습 시드 {len(complete)}/{len(train_seeds)}개만 완료, 중간 추정)"
                comparison["effect"] = False
            summary["comparisons"][f"{arm_b}-{arm_a}"] = comparison
            lines += [f"## {title}", "", f"판정: **{comparison['verdict']}** "
                      f"(최종 성공이 오른 학습 시드 {comparison['improved_seeds']}/{len(complete)})", "",
                      "| 지표 | 평균 차이 | 95% 구간 (학습+평가 시드) | 95% 구간 (평가 시드만) | 시드별 |",
                      "|---|---:|---|---|---|"]
            for name, title_name in METRICS:
                both, only = comparison["interval"][name]["both"], comparison["interval"][name]["eval"]
                lines.append(f"| {title_name} | {pp(comparison['mean'][name])} | {pp(both[0])} ~ {pp(both[1])} | "
                             f"{pp(only[0])} ~ {pp(only[1])} | {', '.join(f'{100 * d:+.1f}' for d in per_seed[name])} |")
            lines.append("")
        figures(out, plan, stats, complete)
        lines += ["![학습 시드별 짝 비교](figures/paired_seeds.png)", ""]

    lines += ["## 사전 규칙", "", f"- 시작 상태: {protocol['near_goal_rule']}", f"- 보상 변경: {protocol['reward_change']}",
              f"- 고정: {protocol['fixed']}", f"- 판정: {protocol['decision']}",
              f"- 평가: {protocol['evaluation']}", ""]
    done = sum(1 for job in plan["jobs"] if C.receipt_path(out, job).is_file())
    lines.append(f"진행: 작업 {done}/{len(plan['jobs'])} 완료.")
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
