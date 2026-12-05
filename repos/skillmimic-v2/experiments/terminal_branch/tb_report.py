"""CPU report for the H1 deep study: experiment 0 (2x2), branching diagnostics, experiment 1 arm comparisons and
experiment 2 (unseen perturbations), with the two-level paired bootstrap of terminal_start."""
import json
import sys

import numpy as np

import tb_config as C
import ts_report as R
sys.path.insert(0, str(C.HERE.parent / "terminal_diagnosis"))
from diag_analysis import channels, episode  # noqa: E402

STAGES = ("start", "pick", "position", "posdir", "success")
EXP0 = (({"aprime": 1, "switch": -1}, "A' − A: 전환 상태에서 보상 효과"),
        ({"reward": 1, "aprime": -1}, "C − A': 새 보상에서 시작 상태 효과"),
        ({"terminal": 1, "switch": -1}, "B − A: 옛 보상에서 시작 상태 효과 (기존 H2, 재계산)"),
        ({"reward": 1, "terminal": -1}, "C − B: 종단 상태에서 보상 효과 (기존 H3, 재계산)"),
        ({"reward": 1, "terminal": -1, "aprime": -1, "switch": 1}, "상호작용: (C − B) − (A' − A)"))
EXP1 = (({"branch": 1, "stage": -1}, "주 비교: 분기 u + 단계 − 단계별 실패율"),
        ({"branch": 1, "stagecost": -1}, "비용 맞춤: 분기 u + 단계 − 단계별 실패율(분기 비용만큼 추가 학습)"),
        ({"pooled": 1, "branch": -1}, "단계 분류 제거: 분기 u(묶음) − 분기 u + 단계"),
        ({"stage": 1, "failure": -1}, "단계 배분: 단계별 실패율 − 실패 상태 균등"),
        ({"failure": 1, "near": -1}, "실패 우선: 실패 상태 균등 − 균등 목표 근처"),
        ({"near": 1, "continue": -1}, "목표 근처 시작: 균등 목표 근처 − 계속 학습"),
        ({"branch": 1, "continue": -1}, "분기 u + 단계 − 계속 학습"),
        ({"continue": 1, "aprime": -1}, "추가 학습 자체: 계속 학습 − A'"))
EXP2 = tuple(item for item in EXP1 if set(item[0]) != {"continue", "aprime"}) + (
    ({"continue": 1, "aprime": -1}, "추가 학습 자체: 계속 학습 − A'"),)
pct, pp, clean = R.pct, R.pp, R.clean


def label(policy):
    arm, seed = policy.rsplit("_s", 1)
    return f"{C.ARM_NAMES[arm]} {seed}"


def load(folder, plan, policy, seeds, kind="d0", design_plan=None):
    """Episodes of one policy over all seeds (None if any is missing)."""
    rows = []
    for seed in seeds:
        path = folder / f"{kind}_{policy}_{seed}.json"
        if not path.is_file():
            return None
        receipt = json.loads(path.read_text())
        trace = folder / receipt["trace"]
        if C.checksum(trace) != receipt["trace_sha256"]:
            raise ValueError(f"{trace.name} changed.")
        with np.load(trace, allow_pickle=False) as data:
            ch = channels(data, plan["geometry"])
        for row in receipt["rows"]:
            item = episode(ch, row, row["env"])
            item.update(floor=row["floor"], fall=row["fall"], grip_loss=row["grip_loss"])
            rows.append(item)
    return rows


def contrast_bootstrap(tables, coefs, lineages, seeds, draws, seed):
    """Two-level bootstrap (lineages paired, evaluation seeds shared) of sum_arm coef * metric(arm)."""
    arrays = {arm: {s: np.array([[tables[f"{arm}_s{t}"][e][s] for e in seeds] for t in lineages], dtype=float)
                    for s in STAGES} for arm in coefs}
    rng = np.random.default_rng(seed)
    k, n = len(lineages), len(seeds)
    out = {name: {"both": [], "eval": []} for name, _ in R.METRICS}
    for _ in range(draws):
        t = rng.integers(0, k, k)
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for mode, rows in (("both", t), ("eval", np.arange(k))):
            pooled = {arm: {s: arrays[arm][s][rows] @ w for s in STAGES} for arm in arrays}
            for name, _ in R.METRICS:
                value = sum(c * R.metric(pooled[arm], name) for arm, c in coefs.items())
                out[name][mode].append(float(np.nanmean(value)) if np.isfinite(value).any() else np.nan)

    def interval(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else [None] * 2
    return {name: {mode: interval(v) for mode, v in modes.items()} for name, modes in out.items()}


def compare(stats, tables, coefs, lineages, seeds, protocol, title, full):
    per = {name: [sum(c * (np.nan if stats[f"{a}_s{t}"][name] is None else stats[f"{a}_s{t}"][name])
                      for a, c in coefs.items()) for t in lineages] for name, _ in R.METRICS}
    result = dict(title=title, coefs=coefs, seeds=len(lineages), per_seed=per,
                  mean={k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in per.items()},
                  improved_seeds=int(sum(d > 0 for d in per["success"])))
    draws = protocol["bootstrap_draws"] if len(lineages) > 1 else 200
    result["interval"] = contrast_bootstrap(tables, coefs, lineages, seeds, draws, protocol["bootstrap_seed"])
    if len(coefs) == 2:
        mean = {k: (np.nan if v is None else v) for k, v in result["mean"].items()}
        result["verdict"], result["effect"] = R.verdict(dict(result, mean=mean), None)
    else:
        lo, hi = result["interval"]["success"]["both"]
        result["effect"] = None
        result["verdict"] = ("구간 > 0" if lo is not None and lo > 0 else "구간 < 0" if hi is not None and hi < 0
                             else "구간이 0 포함")
    if not full:
        result["verdict"], result["effect"] = f"판정 보류 (계보 {len(lineages)}개만 완료, 중간 추정)", False
    return result


def comparison_lines(result):
    lines = [f"### {result['title']}", "", f"판정: **{result['verdict']}** (최종 성공이 오른 계보 "
             f"{result['improved_seeds']}/{result['seeds']})", "",
             "| 지표 | 평균 차이 | 95% 구간 (학습+평가 시드) | 95% 구간 (평가 시드만) | 계보별 |", "|---|---:|---|---|---|"]
    for name, title in R.METRICS:
        both, only = result["interval"][name]["both"], result["interval"][name]["eval"]
        lines.append(f"| {title} | {pp(result['mean'][name])} | {pp(both[0])} ~ {pp(both[1])} | "
                     f"{pp(only[0])} ~ {pp(only[1])} | {', '.join(f'{100 * d:+.1f}' for d in result['per_seed'][name])} |")
    return lines + [""]


def arm_table(stats, arms, lineages, post=None):
    lines = ["| 군 | 최종 성공 평균 | 계보 sd | 최소–최대 | 집기 | 위치 | 방향\\|위치 | 성공\\|위치 | 바닥 | 낙상 | 정상 조건 성공 |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        keys = [f"{arm}_s{t}" for t in lineages]
        if not all(k in stats for k in keys):
            continue
        v = np.array([stats[k]["success"] for k in keys])

        def mean(name):
            values = [stats[k][name] for k in keys if stats[k][name] is not None]
            return float(np.mean(values)) if values else None
        normal = [post[k]["success"] for k in keys if post and k in post]
        sd = pp(v.std(ddof=1)).lstrip("+") if len(v) > 1 else "–"
        lines.append(f"| {C.ARM_NAMES[arm]} | **{pct(v.mean())}** | {sd} | {pct(v.min())}–{pct(v.max())} | "
                     f"{pct(mean('pick'))} | {pct(mean('position'))} | {pct(mean('posdir_given_position'))} | "
                     f"{pct(mean('success_given_position'))} | {pct(mean('floor'))} | {pct(mean('fall'))} | "
                     f"{pct(np.mean(normal)) if normal else '–'} |")
    return lines + [""]


def lineage_table(stats, arms, lineages):
    names = [a for a in arms if all(f"{a}_s{t}" in stats for t in lineages)]
    lines = ["| 계보 | " + " | ".join(C.ARM_NAMES[a] for a in names) + " |", "|---" + "|---:" * len(names) + "|"]
    for t in lineages:
        lines.append(f"| {t} | " + " | ".join(pct(stats[f'{a}_s{t}']['success']) for a in names) + " |")
    return lines + [""]


def section(title, folder, plan, arms, lineages, seeds, kind, comparisons, protocol, post=None, extra=None):
    """Load, tabulate and compare one experiment's policies on one seed set."""
    stats, tables = {}, {}
    for arm in arms:
        for t in lineages:
            policy = f"{arm}_s{t}"
            source = extra.get(arm, folder) if extra else folder
            rows = load(source, plan, policy, seeds, kind)
            if rows is not None:
                stats[policy] = R.summarize(rows)
                tables[policy] = R.seed_table(rows, seeds)
    lines = [f"## {title}", ""]
    summary = dict(stats={k: {n: v for n, v in s.items() if n not in ("outcomes", "counts")} for k, s in stats.items()},
                   comparisons={})
    if not stats:
        return lines + ["아직 결과 없음.", ""], summary
    lines += arm_table(stats, arms, lineages, post) + ["계보별 최종 성공:", ""] + lineage_table(stats, arms, lineages)
    for coefs, name in comparisons:
        done = [t for t in lineages if all(f"{a}_s{t}" in stats for a in coefs)]
        if not done:
            continue
        result = compare(stats, tables, coefs, done, seeds, protocol, name, len(done) == len(lineages))
        summary["comparisons"][name] = result
        lines += comparison_lines(result)
    return lines, summary


def branching_lines(out, plan):
    protocol, k = plan["protocol"], plan["protocol"]["k"]
    lines = ["## 분기 검사 (현재 B = A')", "",
             "| 계보 | 수집 에피소드 | 인계 | E1 | E2 | 수집 성공 | 방향 실패율 | 유지 실패율 | 방향 후보 | 유지 후보 | "
             "섞임(0<m<K) | m=0 | m=K | 평균 p: 방향 / 유지 / 성공 E1 | 최대 복원 오차 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    summary, total_steps, failures_total = {}, 0, 0
    for lineage in protocol["lineages"]:
        path = out / f"branch_{lineage}.json"
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        m, lab, p = np.array(r["m"]), np.array(r["label"]), np.array(r["p"])
        fail = lab != 2
        rates = r["rates"]
        mp = [float(p[lab == i].mean()) if (lab == i).any() else None for i in range(3)]
        mixed = float(((m > 0) & (m < k) & fail).sum() / max(fail.sum(), 1))
        hist = np.bincount(m[fail], minlength=k + 1).tolist()
        summary[str(lineage)] = dict(rates=rates, mixed=mixed, mean_p=mp, m_hist_failures=hist,
                                     env_steps=r["env_steps"], failures=int(fail.sum()),
                                     max_restore_error=r["max_restore_error"])
        total_steps += r["env_steps"]
        failures_total += int(fail.sum())
        lines.append(f"| {lineage} | {rates['episodes']} | {rates['handoff']} | {rates['e1']} | {rates['e2']} | "
                     f"{rates['success']} | {pct(rates['direction_rate'])} | {pct(rates['hold_rate'])} | "
                     f"{int((lab == 0).sum())} | {int((lab == 1).sum())} | {pct(mixed)} | {int(((m == 0) & fail).sum())} | "
                     f"{int(((m == k) & fail).sum())} | {' / '.join(pct(x) for x in mp)} | "
                     f"{r['max_restore_error']:.1e} |")
    if not summary:
        return lines + ["아직 결과 없음.", ""], summary
    lines.append("")
    gate_path = out / "gate.json"
    if gate_path.is_file():
        g = json.loads(gate_path.read_text())
        dc = g["det_check"]
        lines += [f"사전 관문: 실패 후보 {g['failures']}개 중 섞임 {g['mixed']}개 ({pct(g['fraction'])}), 기준 "
                  f"{pct(g['threshold'])} → **{'통과' if g['passed'] else '실패'}**. 결정적(평균) 행동 재실행 확인: "
                  f"후보 {dc['candidates']}개 중 섞임 {dc['mixed']}개 ({pct(dc['fraction'])}); 결정적 행동에서도 결과가 "
                  "갈리면 물리·접촉 수준의 분기가 있다는 뜻이다.", ""]
        summary["gate"] = g
    hist = np.sum([v["m_hist_failures"] for k_, v in summary.items() if k_ != "gate"], axis=0)
    lines += ["실패 후보의 m(K=8 중 성공 수) 분포(모든 계보): " + ", ".join(f"{i}:{int(c)}" for i, c in enumerate(hist)), ""]
    train_steps = protocol["ft_epochs"] * plan["budget"]["train_envs"] * 32
    lineages = len([k_ for k_ in summary if k_ != "gate"])
    fail_steps = failures_total * k * protocol["branch_horizon"]
    lines += [f"비용: 분기 시뮬레이션 {total_steps / 1e6:.2f}M 환경 스텝(보정용 성공 상태 포함, 계보 {lineages}개), 그중 실패 후보 "
              f"{fail_steps / 1e6:.2f}M. 한 군의 추가 학습은 계보당 {train_steps / 1e6:.2f}M 스텝이므로, 실패 후보 분기는 "
              f"계보당 학습량의 {pct(fail_steps / max(lineages, 1) / train_steps)}에 해당한다. 비용 맞춤 군은 이만큼 더 학습했다.", ""]
    summary["cost"] = dict(branch_steps=total_steps, failure_branch_steps=fail_steps, train_steps_per_arm=train_steps)
    return lines, summary


def bank_lines(out, plan):
    path = out / "banks.json"
    if not path.is_file():
        return [], {}
    banks = json.loads(path.read_text())
    lines = ["## 실험 1 상태 은행", "",
             f"각 군 = 집기 후 233 + B가 유지한 D0 전환 {plan['protocol']['kept_switch']} + 선택 {plan['protocol']['select']}. "
             "선택 상태의 구성(계보 평균):", "",
             "| 군 | 방향 | 유지 | 고유 상태 | 평균 p | 평균 u | m=0 | m=K |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lineages = list(banks["lineages"].values())
    for arm in ("near", "failure", "stage", "branch", "pooled"):
        rows = [info["arms"][arm] for info in lineages]

        def avg(key):
            values = [r[key] for r in rows if key in r]
            return float(np.mean(values)) if values else None
        fmt = lambda v, f: "–" if v is None else f.format(v)  # noqa: E731
        lines.append(f"| {C.ARM_NAMES[arm]} | {fmt(avg('direction'), '{:.1f}')} | {fmt(avg('hold'), '{:.1f}')} | "
                     f"{fmt(avg('unique'), '{:.1f}')} | {pct(avg('mean_p'))} | {fmt(avg('mean_u'), '{:.3f}')} | "
                     f"{fmt(avg('zero'), '{:.1f}')} | {fmt(avg('all'), '{:.1f}')} |")
    epochs = [banks["files"][str(t)]["stagecost"]["extra_epochs"] for t in plan["protocol"]["lineages"]
              if str(t) in banks["files"]]
    lines += ["", f"균등 목표 근처 군의 E1 후보 수(계보별): {[info['pools']['near'] for info in lineages]}. "
              f"비용 맞춤 군의 추가 epoch(계보별, 기본 {plan['protocol']['ft_epochs']}에 더함): {epochs}.", ""]
    return lines, banks


def training_summary(out, plan):
    post, training = {}, {}
    for policy in plan["policies"]:
        folder = C.train_dir(out, policy)
        if (folder / "eval_terminal_post.json").is_file():
            data = json.loads((folder / "eval_terminal_post.json").read_text())
            post[policy] = dict(success=float(np.mean([r["terminal_success"] for r in data["rows"]])),
                                position=float(np.mean([r["position_reached"] for r in data["rows"]])))
        if (folder / "train_terminal.json").is_file():
            data = json.loads((folder / "train_terminal.json").read_text())
            manifest = json.loads((folder / "manifest.json").read_text())
            samples, total = data["bonus_samples"], data["bonus_sum"]
            if not policy.startswith("aprime"):
                parent = json.loads((C.train_dir(out, C.aprime(manifest["train_seed"])) / "train_terminal.json").read_text())
                samples, total = samples - parent["bonus_samples"], total - parent["bonus_sum"]
            per = manifest["train_envs"] * 32 * manifest["extra_epochs"]
            training[policy] = dict(active=samples / per, epochs=manifest["extra_epochs"],
                                    minutes=data["elapsed_seconds"] / 60)
    return post, training


def ts_post(lineages):
    post = {}
    for arm in ("switch", "terminal", "reward"):
        for t in lineages:
            path = C.TS_OUT / "train" / f"{arm}_s{t}" / "eval_terminal_post.json"
            if path.is_file():
                rows = json.loads(path.read_text())["rows"]
                post[f"{arm}_s{t}"] = dict(success=float(np.mean([r["terminal_success"] for r in rows])))
    return post


def figures(out, plan, sections):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["NanumSquare_ac", "DejaVu Sans"], "axes.unicode_minus": False})
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    made = []
    for key, title, arms in (("exp0", "실험 0: 2×2", ("switch", "aprime", "terminal", "reward")),
                             ("exp1", "실험 1: 새 평가 시드", ("aprime",) + C.ARMS),
                             ("exp2", "실험 2: 보지 않은 교란", ("aprime",) + C.ARMS)):
        stats = sections.get(key, {}).get("stats", {})
        lineages = plan["protocol"]["lineages"]
        names = [a for a in arms if any(f"{a}_s{t}" in stats for t in lineages)]
        if not names:
            continue
        fig, ax = plt.subplots(figsize=(1.3 * len(names) + 3, 4))
        for t in lineages:
            values = [100 * stats[f"{a}_s{t}"]["success"] if f"{a}_s{t}" in stats else np.nan for a in names]
            ax.plot(range(len(names)), values, marker="o", alpha=0.6, label=str(t))
        means = [np.nanmean([100 * stats[f"{a}_s{t}"]["success"] for t in lineages if f"{a}_s{t}" in stats])
                 for a in names]
        ax.plot(range(len(names)), means, color="black", lw=2.5, marker="s", label="평균")
        ax.set_xticks(range(len(names)), [C.ARM_NAMES[a] for a in names], rotation=20, ha="right")
        ax.set_ylabel("최종 성공 %")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(folder / f"{key}.png", dpi=130)
        plt.close(fig)
        made.append(key)
    branch = sections.get("branching", {})
    if any(k_.isdigit() for k_ in branch):
        k = plan["protocol"]["k"]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        hist = np.sum([v["m_hist_failures"] for k_, v in branch.items() if k_.isdigit()], axis=0)
        ax.bar(range(k + 1), hist)
        ax.set_xlabel(f"m (K={k} 분기 중 성공 수)")
        ax.set_ylabel("실패 후보 수")
        ax.set_title("실패 후보의 분기 결과")
        fig.tight_layout()
        fig.savefig(folder / "branch_m.png", dpi=130)
        plt.close(fig)
        made.append("branch_m")
    return made


def headline(sections):
    """Map the results onto the framework's verdict table (H1_deep_framework.md section 6)."""
    c1 = sections.get("exp1", {}).get("comparisons", {})
    c0 = sections.get("exp0", {}).get("comparisons", {})
    main = c1.get(EXP1[0][1])
    cost = c1.get(EXP1[1][1])
    pooled = c1.get(EXP1[2][1])
    lines = ["## 판정표 대응 (H1_deep_framework.md §6)", ""]
    if main is None:
        return lines + ["실험 1 미완료.", ""]
    lines.append(f"- 분기 u + 단계 vs 단계별 실패율: {main['verdict']} ({pp(main['mean']['success'])}).")
    if cost:
        lines.append(f"- 분기 비용까지 맞춘 비교: {cost['verdict']} ({pp(cost['mean']['success'])}).")
    if pooled:
        lines.append(f"- 단계 분류 제거: {pooled['verdict']} ({pp(pooled['mean']['success'])}); 음(−)이어야 단계 구분이 "
                     "필요하다는 근거.")
    reward = c0.get(EXP0[0][1])
    if reward:
        lines.append(f"- 실험 0, 전환 상태에서 보상 효과(A' − A): {reward['verdict']} ({pp(reward['mean']['success'])}).")
    if main["effect"] and cost and cost["effect"]:
        claim = "분기 결과가 병목 기반 재시작보다 유용한 학습 신호라는 방법론적 기여(단일 시연 사례로 한정)."
    elif reward and reward["effect"]:
        claim = "분기 검사의 추가 이득은 확인되지 않음; 개선은 수정 보상에서 온다 → 보상·성공 판정 불일치 결과로 범위를 좁힌다."
    else:
        claim = "분기 검사의 추가 이득 확인 안 됨."
    return lines + ["", f"허용되는 결론: **{claim}**", ""]


def write_report(out, plan):
    protocol = plan["protocol"]
    lineages = protocol["lineages"]
    post, training = training_summary(out, plan)
    post.update(ts_post(lineages))
    sections = {}
    lines = [f"# H1 심화: 분기 결과 기반 종단 재시작 선택 ({plan['profile']})", "", f"질문: {protocol['question']}", "",
             "주 지표는 D0 폐루프 72개 교란 시작 × 평가 시드의 **최종 성공**(인계 후 10 cm·30°·10스텝 연속)이다. "
             "같은 학습 시드(계보)끼리 짝지어 비교하고, 구간은 계보와 평가 시드를 함께 다시 뽑는 2단계 bootstrap이다.", ""]
    body = []
    exp0_plan = dict(plan, protocol=dict(protocol, eval_seeds=protocol["exp0_eval_seeds"]))
    text, sections["exp0"] = section(
        "실험 0: 시작 상태 × 보상 2×2 (평가 시드 = terminal_start)", out, exp0_plan,
        ("switch", "aprime", "terminal", "reward"), lineages, protocol["exp0_eval_seeds"], "d0", EXP0, protocol,
        post, extra={a: C.TS_OUT for a in ("switch", "terminal", "reward")})
    body += text
    text, sections["branching"] = branching_lines(out, plan)
    body += text
    text, banks = bank_lines(out, plan)
    body += text
    text, sections["exp1"] = section("실험 1: 재시작 선택 규칙 비교 (새 평가 시드)", out, plan, ("aprime",) + C.ARMS,
                                     lineages, protocol["eval_seeds"], "d0", EXP1, protocol, post)
    body += text
    text, sections["exp2"] = section("실험 2: 보지 않은 교란 시점·강도·방향", out, plan, ("aprime",) + C.ARMS,
                                     lineages, protocol["unseen_seeds"], "unseen", EXP2, protocol)
    body += text
    if training:
        body += ["## 학습", "", "| 정책 | 추가 epoch | 시간(분) | 종단 보상 활성 비율 |", "|---|---:|---:|---:|"]
        for policy, t in training.items():
            body.append(f"| {label(policy)} | {t['epochs']} | {t['minutes']:.1f} | {pct(t['active'])} |")
        body.append("")
    try:
        made = figures(out, plan, sections)
    except Exception as error:  # noqa: BLE001  (figures are optional)
        made = []
        print(f"[report] figures skipped: {error}", file=sys.stderr)
    lines += headline(sections) + body
    lines += [f"![{name}](figures/{name}.png)" for name in made] + [""]
    lines += ["## 사전 규칙", ""] + [f"- {key}: {protocol[key]}" for key in
                                    ("exp0", "current_b", "candidate_rule", "branching", "gate", "bank", "fixed",
                                     "evaluation", "unseen", "primary", "decision")]
    lines += [f"- arms: " + "; ".join(f"{a} = {d}" for a, d in protocol["arms"].items()), ""]
    done = sum(1 for job in plan["jobs"] if C.receipt_path(out, job).is_file())
    lines.append(f"진행: 작업 {done}/{len(plan['jobs'])} 완료.")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    C.atomic_json(out / "summary.json", clean(dict(sections=sections, post=post, training=training,
                                                   banks=banks.get("lineages") if banks else None)))
