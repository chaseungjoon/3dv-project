"""Write the Korean report and episode table for the B retraining comparison."""
import csv
import json

import numpy as np

import retrain_config as C


COMPARISONS = (("real", "control"), ("noise", "control"), ("real", "noise"))
KINDS = {"signal": "불안정 신호", "stable_first": "안정 복귀", "no_decision": "판단 없음"}


def pct(value):
    return "–" if value is None else f"{100 * value:.1f}%"


def pp(value):
    return "–" if value is None else f"{100 * value:+.1f}%p"


def position_reached(trace, geometry):
    """Same rule as the terminal A/B post-grasp position_reached, applied to the closed-loop trace."""
    book = trace["book"]
    valid = np.logical_and.accumulate(trace["alive"] & (book[..., 2] >= 0.15), axis=0)
    held = (trace["wrist_d"] <= 0.30) & (book[..., 2] >= geometry["desk_top"] + 0.05)
    close = np.linalg.norm(book - np.asarray(geometry["endpoint"]), axis=-1) <= 0.10
    return (held & valid & close).any(axis=0)


def load_d0(out, plan):
    rows = {}
    for job in plan["jobs"]:
        path = C.receipt_path(out, job)
        if job["kind"] == "d0" and path.is_file():
            receipt = json.loads(path.read_text())
            trace = out / receipt["trace"]
            if C.checksum(trace) != receipt["trace_sha256"]:
                raise ValueError(f"Trace changed since {job['name']} completed.")
            reached = position_reached(np.load(trace), plan["geometry"])
            for row in receipt["rows"]:
                row["position_reached"] = bool(reached[row["env"]])
            rows[job["policy"], job["seed"]] = receipt["rows"]
    return rows


def load_post(out, plan):
    keys = ("position_reached", "terminal_success")
    result, reference = {}, {}
    paths = [(policy, C.train_dir(out, policy) / "eval_terminal_post.json") for policy in plan["policies"][2:]]
    paths += [(name, C.TERMINAL_AB / f"eval_{arm}_post.json") for arm, name in (("terminal", "B0"), ("fix6", "F"))]
    for policy, path in paths:
        if path.is_file():
            rows = json.loads(path.read_text())["rows"]
            (reference if policy in ("B0", "F") else result)[policy] = {
                key: float(np.mean([row[key] for row in rows])) for key in keys}
    return result, reference


def seed_rate(d0, policy, seed, key="position_reached"):
    rows = d0.get((policy, seed))
    return None if rows is None else float(np.mean([row[key] for row in rows]))


def comparison(d0, plan, a, b, key="position_reached", train=None):
    seeds = plan["protocol"]["eval_seeds"]
    train = plan["protocol"]["train_seeds"] if train is None else train
    per_train = {}
    matrix = []
    for t in train:
        rates = [(seed_rate(d0, f"{a}_s{t}", s, key), seed_rate(d0, f"{b}_s{t}", s, key)) for s in seeds]
        diffs = [None if x is None or y is None else x - y for x, y in rates]
        if any(d is None for d in diffs):
            return None
        per_train[t] = float(np.mean(diffs))
        matrix.append(diffs)
    by_seed = np.mean(np.array(matrix), axis=0)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    draws = by_seed[rng.integers(0, len(by_seed), size=(C.BOOTSTRAP_DRAWS, len(by_seed)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    # Secondary interval: resample training seeds and evaluation seeds together.
    matrix = np.array(matrix)
    rows = rng.integers(0, len(matrix), size=(C.BOOTSTRAP_DRAWS, len(matrix)))
    cols = rng.integers(0, len(seeds), size=(C.BOOTSTRAP_DRAWS, len(seeds)))
    both = np.array([matrix[r][:, c].mean() for r, c in zip(rows, cols)])
    both_low, both_high = np.percentile(both, [2.5, 97.5])
    return dict(delta=float(by_seed.mean()), low=float(low), high=float(high), per_train=per_train,
                both_low=float(both_low), both_high=float(both_high))


def policy_summary(d0, plan, policy):
    rows = [row for s in plan["protocol"]["eval_seeds"] for row in d0.get((policy, s), [])]
    if not rows:
        return None
    mean = lambda key, subset=rows: float(np.mean([r[key] for r in subset])) if subset else None
    kinds = {kind: [r for r in rows if r["decision_kind"] == kind] for kind in KINDS}
    return dict(n=len(rows), seeds=len({r["seed"] for r in rows}), position=mean("position_reached"),
                success=mean("terminal_success"), floor=mean("floor"), fall=mean("fall"), grip=mean("grip_loss"),
                handoff=float(np.mean([r["handoff_step"] is not None for r in rows])),
                kinds={kind: (len(subset), mean("position_reached", subset)) for kind, subset in kinds.items()})


def label(policy):
    if "_s" in policy:
        arm, seed = policy.split("_s")
        return f"{C.ARM_NAMES[arm]} (학습 시드 {seed})"
    return C.ARM_NAMES[policy]


def decide(plan, primary, post, complete, train):
    if not complete or primary is None:
        return "미완료: 판정하지 않습니다."
    if plan["profile"] != "main":
        return "스모크: 파이프라인 점검용이며 효과를 판정하지 않습니다."
    drops = [post[f"control_s{t}"]["position_reached"] - post[f"real_s{t}"]["position_reached"] for t in train]
    guard = float(np.mean(drops)) <= C.POST_GUARD
    if primary["low"] > 0 and all(v > 0 for v in primary["per_train"].values()) and guard:
        return "효과 있음: 실제 전환 상태 학습이 즉시 전환 체계의 위치 도달을 높였습니다."
    if not guard:
        return "효과 근거 없음: 집기 후 위치 도달 손실이 허용 범위(5%p)를 넘었습니다."
    return "효과 근거 없음: 사전에 정한 기준(95% 구간 > 0, 모든 학습 시드 양수)을 만족하지 않았습니다."


def write_report(out, plan):
    d0 = load_d0(out, plan)
    post, reference = load_post(out, plan)
    proto = plan["protocol"]
    finished = sum(C.receipt_path(out, job).is_file() for job in plan["jobs"])
    captures = [job for job in plan["jobs"] if job["kind"] == "capture"]
    expected = len(plan["jobs"]) - len(captures)
    banks_path = out / "banks.json"
    banks = json.loads(banks_path.read_text()) if banks_path.is_file() else None
    if banks:
        expected += len(banks["capture_seeds"])
    finished_core = finished
    complete = banks is not None and finished_core >= expected
    lines = [f"# B 재학습 비교 ({proto['profile']})", "",
             "보상·구조·학습량은 기존 B와 같고 **학습 시작 상태만** 다릅니다. "
             "평가는 새 시드에서 교란된 Fix6를 closed loop로 실행하고, 각 슬롯의 기존 D0 시점(불안정 신호, 없으면 안정 복귀)에 "
             "평가 정책으로 넘깁니다.", "",
             f"진행: 작업 {finished}/{expected}" + ("" if banks else " (상태 수집 진행 중, 필요한 수집 시드 수는 아직 미정)"), ""]

    lines += ["## 학습 상태 bank", ""]
    if banks:
        lines += [f"새 수집 시드 {banks['capture_seeds'][0]}–{banks['capture_seeds'][-1]} "
                  f"({len(banks['capture_seeds'])}개)에서 전환 상태 {banks['captured_states']}개를 모아 "
                  f"{banks['selected_real']}개를 골랐습니다. 프레임 {banks['real_frames'][0]}–{banks['real_frames'][1]}.", "",
                  "| 군 | 상태 수 | 기존 | 실제 전환 | 속도 잡음 |", "|---|---|---|---|---|"]
        for arm in C.ARMS:
            info = banks["banks"][arm]
            o = info["origins"]
            lines.append(f"| {C.ARM_NAMES[arm]} | {info['count']} | {o['base']} | {o['real']} | {o['noise']} |")
        rms = banks["velocity_rms"]
        lines += ["", f"속도 크기(평균 노름): 기존 {rms['base']:.2f}, 실제 전환 {rms['real']:.2f}, 잡음 추가 {rms['noise']:.2f}. "
                  "잡음 표준편차는 차원별로 √max(실제 분산 − 기존 분산, 0)입니다.", ""]
    else:
        lines += ["아직 만들지 않았습니다.", ""]

    def comparison_table(results):
        rows = ["| 비교 | 차이(학습 시드 평균) | 95% 구간(평가 시드) | 95% 구간(학습·평가 시드) | 학습 시드별 |",
                "|---|---|---|---|---|"]
        for (a, b), result in results.items():
            name = f"{C.ARM_NAMES[a]} − {C.ARM_NAMES[b]}"
            if result is None:
                rows.append(f"| {name} | 미완료 | | | |")
            else:
                seeds = ", ".join(f"{t}: {pp(v)}" for t, v in result["per_train"].items())
                rows.append(f"| {name} | {pp(result['delta'])} | {pp(result['low'])} ~ {pp(result['high'])} | "
                            f"{pp(result['both_low'])} ~ {pp(result['both_high'])} | {seeds} |")
        return rows

    all_train = proto["train_seeds"]
    prereg = proto.get("preregistered_train_seeds", all_train)
    results = {pair: comparison(d0, plan, *pair) for pair in COMPARISONS}
    strict = {pair: comparison(d0, plan, *pair, key="terminal_success") for pair in COMPARISONS}
    first = {pair: comparison(d0, plan, *pair, train=prereg) for pair in COMPARISONS}
    lines += ["## 주 비교: 즉시 전환 체계 위치 도달", "",
              "위치 도달은 책을 든 채(손목 0.30 m 이내, 책 높이 책상 + 0.05 m 이상) 목표 지점 0.10 m 안에 한 번이라도 "
              "들어간 경우입니다. 책 각도는 보지 않습니다. 쓰러지거나 책이 0.15 m 아래로 떨어진 뒤는 세지 않습니다. "
              "판정은 평가 시드 구간으로 합니다. 학습·평가 시드를 함께 다시 뽑은 구간은 학습 변동을 보여 주는 보조 구간입니다.", ""]
    if prereg != all_train:
        lines += [f"### 학습 시드 {len(all_train)}개 ({', '.join(map(str, all_train))})", ""]
    lines += comparison_table(results)
    primary = results[COMPARISONS[0]]
    lines += ["", f"**판정**: {decide(plan, primary, post, complete, all_train)}", ""]
    if prereg != all_train:
        lines += [f"### 처음 판정: 학습 시드 {len(prereg)}개 ({', '.join(map(str, prereg))})", ""]
        lines += comparison_table(first)
        lines += ["", f"**판정**: {decide(plan, first[COMPARISONS[0]], post, True, prereg)}", "",
                  f"학습 시드 {', '.join(map(str, all_train[len(prereg):]))}는 이 판정 뒤에 대조군 변동을 확인하려고 "
                  "더했습니다. 지표·보호 지표·판정 규칙은 그대로입니다.", ""]
    lines += ["### 보조: 최종 성공(10스텝 유지, 0.10 m·30° 이내)", ""] + comparison_table(strict) + [""]
    lines += ["### 주 지표 변경 기록", "",
              "처음 정한 주 지표는 최종 성공이었습니다. 기존 B와 같은 bank·시드·보상·코드로 다시 학습한 대조군(51001)의 "
              "집기 후 최종 성공이 34.7%가 아니라 0.1%였습니다. 위치 도달은 75%로 기존 B(68%)와 비슷했지만, 끝 시점 책 "
              "각도 중앙값이 38°로 기존 B(29.5°)보다 커서 30° 기준을 넘었습니다. 최종 성공은 30° 기준선 근처의 학습 "
              "변동에 크게 흔들리므로, Fix6·기존 B·대조군 51001 결과만 본 시점(다른 군 결과 전)에 주 지표와 보호 지표를 "
              "위치 도달로 바꿨습니다.", ""]

    lines += ["## 정책별 결과", "",
              "| 정책 | 시작 상태 | 위치 도달 | 최종 성공 | 바닥 접촉 | 넘어짐 | 보유 상실 | 전환 비율 | "
              "집기 후 위치 도달 | 집기 후 최종 성공 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for policy in plan["policies"]:
        summary = policy_summary(d0, plan, policy)
        held = post.get(policy, reference.get(policy)) or {}
        tail = f"{pct(held.get('position_reached'))} | {pct(held.get('terminal_success'))} |"
        if summary is None:
            lines.append(f"| {label(policy)} | 미완료 | | | | | | | " + tail)
            continue
        lines.append(f"| {label(policy)} | {summary['n']} | {pct(summary['position'])} | {pct(summary['success'])} | "
                     f"{pct(summary['floor'])} | {pct(summary['fall'])} | {pct(summary['grip'])} | "
                     f"{pct(summary['handoff'])} | " + tail)
    lines += ["", "기존 B와 Fix6의 집기 후 결과는 terminal A/B 실행의 기존 결과입니다.", ""]

    lines += ["## 판단 종류별 위치 도달", "", "| 정책 | " + " | ".join(KINDS.values()) + " |",
              "|---|" + "---|" * len(KINDS)]
    for policy in plan["policies"]:
        summary = policy_summary(d0, plan, policy)
        if summary:
            cells = [f"{pct(rate)} (n={n})" for n, rate in summary["kinds"].values()]
            lines.append(f"| {label(policy)} | " + " | ".join(cells) + " |")
    lines += ["", "판단 종류는 각 실행에서 다시 정합니다. 한 job 안에서 다른 슬롯이 먼저 정책을 바꾸면 GPU 물리가 갈라질 수 "
              "있으므로, 정책마다 구성(n)이 조금 다를 수 있습니다. 그래서 주 비교는 전체 시작 상태로 합니다.", ""]

    lines += ["## 한계", "",
              "- 속도 잡음 상태의 첫 관측과 관측 이력은 잡음 이전 값입니다. 둘째 스텝부터는 실제 물리 상태를 관측합니다.",
              "- 대조군 bank는 233개, 다른 두 군은 466개입니다. 상태 수 차이는 속도 잡음군과의 비교로 함께 봅니다.",
              f"- 학습 시드는 군마다 {len(all_train)}개입니다. 학습·평가 시드를 함께 다시 뽑은 구간도 학습 시드가 적어 "
              "거친 추정입니다.",
              "- 위치 도달은 목표 근처에 한 번 들어가면 성공으로 셉니다. 놓기·정렬·정지는 보조 지표(최종 성공)로만 봅니다.", ""]
    lines += ["## 고정한 설정", "", "```json", json.dumps(dict(protocol=proto, budget=plan["budget"]), indent=2,
                                                       ensure_ascii=False), "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines))

    fields = None
    with (out / "episodes.csv").open("w", newline="") as file:
        for (policy, seed), rows in sorted(d0.items()):
            for row in rows:
                flat = {key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()}
                if fields is None:
                    fields = list(flat)
                    writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
                    writer.writeheader()
                writer.writerow(flat)
    summary = dict(complete=complete, primary_metric="position_reached",
                   preregistered_comparisons={f"{a}-{b}": r for (a, b), r in first.items()},
                   comparisons={f"{a}-{b}": r for (a, b), r in results.items()},
                   strict_comparisons={f"{a}-{b}": r for (a, b), r in strict.items()}, post=post)
    C.atomic_json(out / "summary.json", summary)
