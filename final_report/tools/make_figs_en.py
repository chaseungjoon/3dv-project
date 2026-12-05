"""Figures for the final report, read from the run summaries under repos/skillmimic-v2/experiments/runs.

Usage (repository root): python3 final_report/tools/make_figs_en.py [figure_function ...]
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *  # noqa: E402,F403
from matplotlib.patches import Rectangle, FancyArrowPatch

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../repos/skillmimic-v2/experiments/runs")
TD = json.load(open(f"{R}/fix6_terminal_diagnosis/v1/main/summary.json"))
TS = json.load(open(f"{R}/fix6_terminal_start/v1/main/summary.json"))
TB = json.load(open(f"{R}/fix6_terminal_branch/v1/main/summary.json"))
RF = json.load(open(f"{R}/fix6_reward_followup/v1/main/summary.json"))
SEEDS = ["52001", "52002", "52003", "52004", "52005", "52006"]
H1_POL = [p for p in TD["policies"] if p != "F"]


def seedvals(stats, arm, key="success"):
    return np.array([stats[f"{arm}_s{s}"][key] for s in SEEDS]) * 100


def pname(p, short=False):
    if p == "B0":
        return "B0" if short else "Original B (B0)"
    if p == "F":
        return "F" if short else "Fix6 only (F)"
    g, s = p.split("_s")
    g = {"control": "Control", "noise": "Vel. noise", "real": "Real switch"}[g]
    return f"{g[:4] if short else g} {s[-2:] if short else s}"


GROUP_C = {"control": G2, "noise": "#d6604d", "real": BLUE_D}


def gcol(p):
    return K if p == "B0" else (G3 if p == "F" else GROUP_C[p.split("_s")[0]])


def bar_with_seeds(ax, x, v, arm, w=0.62, label=None, dots=True):
    fc, h = ARM[arm]
    ax.bar(x, np.mean(v), w, color=fc, hatch=h, edgecolor=K, lw=0.6, label=label, zorder=2)
    if dots and len(v) > 1:
        ax.scatter(x + np.linspace(-w * 0.32, w * 0.32, len(v)), v, s=7, color="white", edgecolor=K, lw=0.6, zorder=3)


# ---------------------------------------------------------------- 1. research flow
def fig_flow():
    fig, ax = plt.subplots(figsize=(COL2, 3.5))
    ax.set_xlim(0, 30); ax.set_ylim(0, 15); ax.axis("off")
    bw, bh = 8.6, 6.0
    boxes = [
        (0.2, 8.9, "1. Reproduction and Fix6",
         "Public SkillMimic-V2 config: strict\nsuccess 0% even at 15,260 epochs.\nIterated env fix-1..fix-8; Fix6:\nlift 100%, paper metric 93.8%,\nstrict 1/96."),
        (10.7, 8.9, "2. Hand final placement to B",
         "Fix6 picks and carries; B places.\nPost-pick 176 states: Fix6 19.3%\n$\\rightarrow$ B 34.7%. B alone from start: 0/96.\nSame-slot shock replay:\nB \u2212 Sham = +15.1 pp."),
        (21.2, 8.9, "3. Limits of switching",
         "Immediate/delayed switch, early\nwarning, 5-step recovery, retraining\non switch states (14 experiments).\nMost CIs include 0. Same-reward\nretraining: 0.0-29.0% by seed."),
        (21.2, 0.4, "4. H1 stage decomposition",
         "Stages: position, direction 30\u00b0, hold.\nShare of between-policy log-success\nvariance: direction 74%, hold 27%,\nposition \u22122%. 69-77% of goal steps\nlose the hold reward to 'slow book'."),
        (10.7, 0.4, "5. One reward term (2x2)",
         "Remove only the 'slow book' gate.\nA 5.0% $\\rightarrow$ A\u2032 29.5% (+24.6 pp, 6/6)\nB 14.0% $\\rightarrow$ C 36.9% (+23.0 pp, 6/6)\nSeed SD: B 11.3 pp $\\rightarrow$ C 4.2 pp."),
        (0.2, 0.4, "6. Branch-based selection (null)",
         "8 re-runs from one failure state:\nmixed outcomes 35.0% (501/1,433).\nBranch \u2212 stage-rate selection:\n+0.7 pp [\u22121.4, +2.7];\nunseen perturbations +0.0 pp."),
    ]
    nxt = ["Next: hand the placement to a\nseparate policy?", "Next: when should the switch\nhappen?", "Next: what does B fail to learn?",
           "Next: is the reward gate the cause?", "Next: can better start-state\nselection add more?", ""]
    for (x, y, t, body), q in zip(boxes, nxt):
        if q:
            ax.text(x + 0.3, y + 0.25, q, fontsize=6.2, style="italic", va="bottom", linespacing=1.15)
        ax.add_patch(Rectangle((x, y), bw, bh, fc="white", ec=K, lw=0.8))
        ax.plot([x, x + bw], [y + bh - 1.15] * 2, color=K, lw=0.6)
        ax.text(x + 0.3, y + bh - 0.57, t, fontsize=7.6, fontweight="bold", va="center")
        ax.text(x + 0.3, y + bh - 1.45, body, fontsize=6.7, va="top", linespacing=1.3)
    arr = [((8.8, 11.7), (10.7, 11.7)), ((19.3, 11.7), (21.2, 11.7)), ((25.5, 8.9), (25.5, 6.0)),
           ((21.2, 3.2), (19.3, 3.2)), ((10.7, 3.2), (8.8, 3.2))]
    for a, b in arr:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.8, color=K))
    save(fig, "key1_flow")


# ---------------------------------------------------------------- 2. bottleneck
def cond_rates(p):
    c = TD["policies"][p]["counts"]
    return c["position"] / c["start"], c["posdir"] / max(c["position"], 1), c["success"] / max(c["posdir"], 1), c["success"] / c["start"]


def fig_bottleneck():
    oa = TD["outcomes_after_handoff"]
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.5), gridspec_kw={"width_ratios": [1.25, 1.2, 1.0], "wspace": 0.75})
    ax = axs[0]
    labels = ["Not held after\nhandoff", "Ended before\nposition", "Position not\nreached (alive)", "Direction\n30\u00b0 failed", "10-step hold\nfailed", "Success"]
    keys = ["not_held", "no_position_ended", "no_position_survived", "no_direction", "no_hold", "success"]
    vals = [oa[k] for k in keys]
    cols = [G4, G4, G4, G2, G2, BLUE_D]
    ax.barh(range(6)[::-1], vals, color=cols, edgecolor=K, lw=0.5)
    tot = sum(vals)
    for i, v in enumerate(vals):
        ax.text(v + 80, 5 - i, f"{v:,} ({v / tot * 100:.1f}%)", va="center", fontsize=6.5)
    ax.set_yticks(range(6)[::-1]); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlim(0, 7600); ax.set_xlabel(f"Handoffs (13 policies, n = {tot:,})")
    panel(ax, "a", x=-0.62)
    ax = axs[1]
    rates = np.array([cond_rates(p)[:3] for p in H1_POL]) * 100
    names = ["Position\n| start", "Direction\n| position", "Hold\n| pos.+dir."]
    rng = np.random.default_rng(3)
    for j in range(3):
        x = j + rng.uniform(-0.12, 0.12, len(H1_POL))
        ax.scatter(x, rates[:, j], s=9, facecolor="white", edgecolor=K, lw=0.6, zorder=3)
        bi = H1_POL.index("B0")
        ax.scatter([j], [rates[bi, j]], marker="s", s=14, color=K, zorder=4)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=6.8)
    ax.set_xlim(-0.4, 2.6); ax.set_ylim(0, 100); ax.set_ylabel("Conditional rate per policy (%)")
    panel(ax, "b", x=-0.3)
    ax = axs[2]
    vs, ci = TD["variance_share"], TD["variance_share_ci"]
    ks = ["position", "posdir_given_position", "success_given_posdir"]
    for i, k in enumerate(ks):
        m = vs[k] * 100; lo, hi = ci[k][0] * 100, ci[k][1] * 100
        ax.errorbar(m, 2 - i, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=K, mfc=K, lw=0.8)
        ax.text(m, 2 - i + 0.22, f"{m:.1f}".replace("-", "\u2212"), ha="center", fontsize=6.5)
    ax.axvline(0, color=K, lw=0.5, ls=":")
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["Position", "Direction", "Hold"])
    ax.set_xlim(-30, 120); ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Variance share (%)")
    panel(ax, "c", x=-0.42)
    save(fig, "key2_bottleneck")


# ---------------------------------------------------------------- 3. 2x2
def fig_2x2():
    st = TB["sections"]["exp0"]["stats"]
    arms = {"A": "switch", "Ap": "aprime", "B": "terminal", "C": "reward"}
    v = {k: seedvals(st, a) for k, a in arms.items()}
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.3})
    ax = axs[0]
    pos = {"A": 0, "Ap": 0.7, "B": 1.9, "C": 2.6}
    for k, x in pos.items():
        bar_with_seeds(ax, x, v[k], k, w=0.6)
    ax.set_xticks(list(pos.values())); ax.set_xticklabels([f"{n}\n{v[k].mean():.1f}%" for n, k in zip(["A", "A\u2032", "B", "C"], pos)])
    ax.text(0.35, -11.5, "Switch-state bank", ha="center", fontsize=7)
    ax.text(2.25, -11.5, "Terminal bank", ha="center", fontsize=7)
    ax.set_ylim(0, 45); ax.set_ylabel("Final success (%)")
    axs[1].set_title(" ", fontsize=6)
    ax.bar([0], [0], color=G3, ec=K, label="Original reward")
    ax.bar([0], [0], color=BLUE_D, ec=K, label="Without 'slow book' gate")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.4, handlelength=1.2)
    panel(ax, "a", x=-0.2, y=1.1)
    ax = axs[1]
    order = ["A", "Ap", "B", "C"]
    styles = ["-", "--", ":", "-.", (0, (5, 1)), (0, (1, 1))]
    for i, s in enumerate(SEEDS):
        ys = [v[k][i] for k in order]
        ax.plot(range(4), ys, color=G2, lw=0.7, ls=styles[i], marker="o", ms=2.5, mfc="white", mec=G1, label=s)
    for j, k in enumerate(order):
        ax.plot([j - 0.2, j + 0.2], [v[k].mean()] * 2, color=K, lw=1.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(["A", "A\u2032", "B", "C"])
    ax.set_xlim(-0.3, 3.3); ax.set_ylim(-1, 45); ax.set_ylabel("Final success (%)")
    ax.legend(title="Lineage", loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.3, title_fontsize=6.5, handlelength=2.4)
    panel(ax, "b", x=-0.15)
    save(fig, "key3_2x2")


# ---------------------------------------------------------------- 4. slow-gate block
def fig_slow_block():
    ea = TD["eval_reward_activity"]
    pol = list(ea)
    share = [ea[p]["goal_not_slow"] / ea[p]["goal_steps"] * 100 for p in pol]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.3})
    a1.bar(range(len(pol)), share, color=G3, edgecolor=K, lw=0.5)
    for i, s in enumerate(share):
        a1.text(i, s + 1, f"{s:.1f}", ha="center", fontsize=5.8)
    a1.axhline(min(share), color=K, lw=0.5, ls=":"); a1.axhline(max(share), color=K, lw=0.5, ls=":")
    a1.set_xticks(range(len(pol))); a1.set_xticklabels([pname(p) for p in pol], rotation=50, ha="right", fontsize=6.3)
    a1.set_ylim(0, 100); a1.set_ylabel("Goal steps without hold\nreward ('slow' unmet, %)")
    panel(a1, "a", x=-0.13)
    goal = sum(ea[p]["goal_steps"] for p in pol); ns = sum(ea[p]["goal_not_slow"] for p in pol)
    lin = sum(ea[p]["close_fast_linear"] for p in pol); ang = sum(ea[p]["close_fast_angular"] for p in pol)
    vals = [goal, ns, lin, ang]
    a2.bar(range(4), np.array(vals) / 1000, color=[G4, G2, G3, G3], edgecolor=K, lw=0.5, hatch=["", "", "///", "..."])
    for i, vv in enumerate(vals):
        a2.text(i, vv / 1000 * 1.01, f"{vv:,}", ha="center", fontsize=6.2, va="bottom")
    a2.set_xticks(range(4)); a2.set_xticklabels(["Goal\nsteps", "'Slow'\nunmet", "Lin. speed\n>0.20 m/s", "Ang. speed\n>1.2 rad/s"], fontsize=6.2)
    a2.set_ylabel("Evaluation steps (\u00d710\u00b3)")
    panel(a2, "b", x=-0.22)
    save(fig, "act2_slow_block")


# ---------------------------------------------------------------- 5. threshold sensitivity
def fig_threshold():
    th = TD["threshold_success"]
    xs = [20, 25, 30, 35, 40]
    fig, ax = plt.subplots(figsize=(COL15, 2.6))
    hl = {"B0": (K, "-", "s"), "control_s51001": (G1, "--", "o"), "real_s51002": (BLUE_D, "-", "^"), "control_s51004": (G2, ":", "D")}
    for p, v in th.items():
        y = [v[str(x)] * 100 for x in xs]
        if p in hl:
            c, ls, m = hl[p]
            ax.plot(xs, y, ls=ls, marker=m, color=c, lw=1.1, ms=3.5, mfc="white" if p != "B0" else c, label=pname(p), zorder=3)
        else:
            ax.plot(xs, y, "-", lw=0.6, color=G4, zorder=1)
    ax.axvline(30, color=K, ls=":", lw=0.6)
    ax.set_xticks(xs); ax.set_xlabel("Direction tolerance (\u00b0)"); ax.set_ylabel("Final success (%)")
    ax.plot([], [], color=G4, lw=0.6, label="Other retrained policies")
    ax.legend(loc="upper left")
    save(fig, "h1_threshold")


# ---------------------------------------------------------------- 6. outcome composition
def fig_outcomes():
    pol = list(TD["policies"].keys())
    keys = ["no_pick", "no_handoff", "not_held", "no_position_ended", "no_position_survived", "no_direction", "no_hold", "success"]
    names = ["No pick", "No handoff", "Not held", "Ended before position", "Position not reached", "Direction failed", "Hold failed", "Success"]
    cols = ["0.1", "0.3", "0.55", "0.72", "0.86", "white", BLUE_L, BLUE_D]
    hatch = ["", "", "", "", "", "////", "", ""]
    fig, ax = plt.subplots(figsize=(COL2, 3.0))
    bottom = np.zeros(len(pol))
    for k, n, c, h in zip(keys, names, cols, hatch):
        vals = np.array([TD["policies"][p]["outcomes"].get(k, 0) / TD["policies"][p]["counts"]["start"] * 100 for p in pol])
        ax.bar(range(len(pol)), vals, 0.72, bottom=bottom, color=c, hatch=h, label=n, edgecolor=K, lw=0.4)
        bottom += vals
    ax.set_xticks(range(len(pol))); ax.set_xticklabels([pname(p) for p in pol], rotation=40, ha="right", fontsize=7.2)
    ax.set_ylabel("Share of all starts (%)"); ax.set_ylim(0, 100); ax.set_xlim(-0.6, len(pol) - 0.4)
    ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.4, reverse=True)
    save(fig, "h1_outcomes")


# ---------------------------------------------------------------- 7. decomposition by arm
def fig_decomp():
    d = TS["decomposition"]; vs = TD["variance_share"]
    groups = [("H1: 13 policies", vs), ("A (6 lineages)", d["switch"]), ("B (6 lineages)", d["terminal"]), ("C (6 lineages)", d["reward"])]
    fig, ax = plt.subplots(figsize=(COL15, 2.4))
    x = np.arange(4); w = 0.25
    for j, (k, n, c) in enumerate(zip(["position", "posdir_given_position", "success_given_posdir"], ["Position", "Direction | position", "Hold | pos.+dir."], [G4, G2, BLUE_D])):
        vals = [g[1][k] * 100 for g in groups]
        ax.bar(x + (j - 1) * w, vals, w, color=c, label=n, edgecolor=K, lw=0.5)
        for xi, vv in zip(x, vals):
            ax.text(xi + (j - 1) * w, vv + (1.2 if vv >= 0 else -4.5), f"{vv:.0f}".replace("-", "\u2212"), ha="center", fontsize=6)
    ax.axhline(0, color=K, lw=0.6); ax.set_ylim(-10, 90)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Share of log-success variance (%)"); ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "decomp_arms")


# ---------------------------------------------------------------- 8. forest plots
def ci_of(c, key="success"):
    iv = c["interval"][key]
    iv = iv["both"] if isinstance(iv, dict) else iv
    m = c["mean"][key] if isinstance(c["mean"], dict) else None
    return m, iv


def forest(ax, items, xlim, numx):
    y = 0; yt, yl = [], []
    prev = None
    for g, n, m, lo, hi, imp in items:
        if g != prev:
            y -= 0.4
            ax.text(xlim[0], y, g, fontsize=7, fontweight="bold", va="center", ha="left")
            y -= 0.9; prev = g
        sig = lo > 0 and (imp is None or imp >= 4)
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o" if sig else "o", ms=3.5, color=K,
                    mfc=K if sig else "white", lw=0.8)
        txt = f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]" + (f"   {imp}/6" if imp is not None else "")
        ax.text(numx, y, txt.replace("-", "\u2212"), fontsize=6.5, va="center", family="serif")
        yt.append(y); yl.append(n); y -= 1
    ax.axvline(0, color=K, lw=0.6)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.8)
    ax.set_xlim(*xlim)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)


def fig_forest():
    e0 = TB["sections"]["exp0"]["comparisons"]; e1 = TB["sections"]["exp1"]["comparisons"]; e2 = TB["sections"]["exp2"]["comparisons"]
    names0 = {"A' − A: 전환 상태에서 보상 효과": "A\u2032 \u2212 A (reward, switch bank)",
              "C − B: 종단 상태에서 보상 효과 (기존 H3, 재계산)": "C \u2212 B (reward, terminal bank; H3)",
              "C − A': 새 보상에서 시작 상태 효과": "C \u2212 A\u2032 (start states, new reward)",
              "B − A: 옛 보상에서 시작 상태 효과 (기존 H2, 재계산)": "B \u2212 A (start states, orig. reward; H2)",
              "상호작용: (C − B) − (A' − A)": "Interaction (C\u2212B)\u2212(A\u2032\u2212A)"}
    names1 = {"주 비교: 분기 u + 단계 − 단계별 실패율": "Branch u+stage \u2212 stage rate (primary)",
              "비용 맞춤: 분기 u + 단계 − 단계별 실패율(분기 비용만큼 추가 학습)": "Branch \u2212 stage rate (cost-matched)",
              "단계 분류 제거: 분기 u(묶음) − 분기 u + 단계": "Branch u pooled \u2212 branch u+stage",
              "단계 배분: 단계별 실패율 − 실패 상태 균등": "Stage rate \u2212 uniform failure",
              "실패 우선: 실패 상태 균등 − 균등 목표 근처": "Uniform failure \u2212 uniform near-goal",
              "목표 근처 시작: 균등 목표 근처 − 계속 학습": "Uniform near-goal \u2212 continue",
              "분기 u + 단계 − 계속 학습": "Branch u+stage \u2212 continue",
              "추가 학습 자체: 계속 학습 − A'": "Continue \u2212 A\u2032"}
    items = []
    for sec, names, g in [(e0, names0, "Exp. 0: 2\u00d72"), (e1, names1, "Exp. 1: selection rules"), (e2, names1, "Exp. 2: unseen perturbations")]:
        for k, n in names.items():
            m, iv = ci_of(sec[k])
            items.append((g, n, m * 100, iv[0] * 100, iv[1] * 100, sec[k]["improved_seeds"]))
    fig, ax = plt.subplots(figsize=(COL2, 5.2))
    forest(ax, items, (-28, 62), 36)
    ax.text(36, 0.2, "Mean [95% CI]   improved", fontsize=6.5, fontweight="bold")
    ax.set_xlabel("Difference in final success (pp); two-level bootstrap 95% CI (lineage + eval seed)")
    save(fig, "forest_pr4")


def fig_forest_pr3():
    c = RF["comparisons"]
    rows = [("Q1", "D \u2212 A (new reward, switch bank)", c["D-A"]), ("Q1", "C \u2212 D (terminal start, new reward)", c["C-D"]),
            ("Q1", "Interaction (C\u2212D)\u2212(B\u2212A)", c["interaction"]),
            ("Moderate perturbation", "C \u2212 B0", c["moderate:reward-B0"]), ("Moderate perturbation", "C \u2212 F", c["moderate:reward-F"]),
            ("Moderate perturbation", "D \u2212 B0", c["moderate:switch_reward-B0"]), ("Moderate perturbation", "D \u2212 F", c["moderate:switch_reward-F"]),
            ("No perturbation", "C \u2212 B0", c["normal:reward-B0"]), ("No perturbation", "C \u2212 F", c["normal:reward-F"]),
            ("No perturbation", "D \u2212 B0", c["normal:switch_reward-B0"]), ("No perturbation", "D \u2212 F", c["normal:switch_reward-F"])]
    items = []
    for g, n, cc in rows:
        ps = np.array(cc["per_seed"]["success"]) * 100
        lo, hi = np.array(cc["interval"]["success"]) * 100
        items.append((g, n, ps.mean(), lo, hi, int((ps > 0).sum())))
    fig, ax = plt.subplots(figsize=(COL2, 3.4))
    forest(ax, items, (-45, 75), 48)
    ax.text(48, 0.2, "Mean [95% CI]   improved", fontsize=6.5, fontweight="bold")
    ax.set_xlabel("Difference in final success (pp); 95% CI")
    save(fig, "forest_pr3")


# ---------------------------------------------------------------- 9. Exp1 / Exp2
ARM_EN = [("aprime", "A\u2032\n(start)"), ("continue", "Continue"), ("near", "Uniform\nnear-goal"), ("failure", "Uniform\nfailure"),
          ("stage", "Stage\nrate"), ("branch", "Branch u\n+ stage"), ("pooled", "Branch u\npooled"), ("stagecost", "Stage rate\n+ cost")]


def fig_exp12():
    fig, axs = plt.subplots(2, 1, figsize=(COL2, 4.6), gridspec_kw={"hspace": 0.55})
    for ax, sec, L in [(axs[0], "exp1", "a"), (axs[1], "exp2", "b")]:
        means = []
        st = TB["sections"][sec]["stats"]
        for j, (a, n) in enumerate(ARM_EN):
            v = seedvals(st, a)
            fc = BLUE_L if a == "aprime" else (BLUE_D if a == "branch" else (G2 if a == "continue" else G4))
            ax.bar(j, v.mean(), 0.66, color=fc, edgecolor=K, lw=0.5, zorder=2)
            ax.scatter(j + np.linspace(-0.22, 0.22, 6), v, s=6, color="white", edgecolor=K, lw=0.5, zorder=3)
            means.append(v.mean())
        ax.set_xticks(range(len(ARM_EN))); ax.set_xticklabels([f"{n}\n{m:.1f}%" for (_, n), m in zip(ARM_EN, means)], fontsize=6.6)
        ax.set_ylim(0, 45); ax.set_ylabel("Final success (%)")
        ax.set_title("Exp. 1: training perturbations" if sec == "exp1" else "Exp. 2: unseen perturbations", fontsize=7.5, loc="right")
        panel(ax, L, x=-0.07)
    save(fig, "branch_exp12")


def fig_branch_gate():
    br = TB["sections"]["branching"]
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw={"wspace": 0.42})
    m = [905, 138, 110, 81, 57, 47, 34, 34, 27]
    ax = axs[0]
    ax.bar(range(9), m, color=[G4] + [G2] * 7 + [BLUE_D], edgecolor=K, lw=0.5)
    for i, v in enumerate(m):
        ax.text(i, v + 12, str(v), ha="center", fontsize=5.8)
    ax.set_xticks(range(9)); ax.set_xlabel("Successes in 8 re-runs (m)"); ax.set_ylabel("Failure-candidate states")
    panel(ax, "a", x=-0.3)
    ax = axs[1]
    mixed = [br["gate"]["lineages"][s]["fraction"] * 100 for s in SEEDS]
    ax.bar(range(6), mixed, color=G3, edgecolor=K, lw=0.5)
    for i, v in enumerate(mixed):
        f = br["gate"]["lineages"][SEEDS[i]]
        ax.text(i, v + 1, f"{f['mixed']}/{f['failures']}", ha="center", fontsize=5.6)
    ax.axhline(20, color=K, ls="--", lw=0.7)
    ax.set_xticks(range(6)); ax.set_xticklabels(SEEDS, rotation=45, fontsize=6.3); ax.set_ylim(0, 60)
    ax.set_ylabel("Mixed states (%)"); ax.set_xlabel("Lineage")
    panel(ax, "b", x=-0.3)
    ax = axs[2]
    mp = np.array([br[s]["mean_p"] for s in SEEDS]) * 100
    w = 0.27
    for j, (n, c) in enumerate(zip(["Direction failure", "Hold failure", "Success (E1)"], ["white", G3, BLUE_D])):
        ax.bar(np.arange(6) + (j - 1) * w, mp[:, j], w, color=c, label=n, edgecolor=K, lw=0.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(SEEDS, rotation=45, fontsize=6.3)
    ax.set_ylabel("Mean re-run success p (%)"); ax.set_xlabel("Lineage")
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, 1.12)); ax.set_ylim(0, 100)
    panel(ax, "c", x=-0.3)
    save(fig, "branch_gate")


def fig_bank():
    banks = TB["banks"]
    arms = [("near", "Uniform near-goal"), ("failure", "Uniform failure"), ("stage", "Stage rate"), ("branch", "Branch u + stage"), ("pooled", "Branch u pooled")]
    d = np.array([[np.mean([banks[s]["arms"][a]["direction"] for s in SEEDS]), np.mean([banks[s]["arms"][a]["hold"] for s in SEEDS]),
                   np.mean([banks[s]["arms"][a]["unique"] for s in SEEDS])] for a, _ in arms])
    fig, ax = plt.subplots(figsize=(COL15, 1.9))
    y = np.arange(len(arms))[::-1]
    ax.barh(y, d[:, 0], 0.6, color="white", hatch="////", label="Direction-stage states", edgecolor=K, lw=0.5)
    ax.barh(y, d[:, 1], 0.6, left=d[:, 0], color=G3, label="Hold-stage states", edgecolor=K, lw=0.5)
    for yi, r in zip(y, d):
        ax.text(119, yi, f"{r[2]:.1f} unique", va="center", fontsize=6.5)
    ax.set_yticks(y); ax.set_yticklabels([n for _, n in arms]); ax.set_xlim(0, 140)
    ax.set_xlabel("Composition of the 117 selected states (mean over lineages)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2)
    save(fig, "branch_bank")


# ---------------------------------------------------------------- 10. PR #3
def fig_pr3():
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.4), sharey=True, gridspec_kw={"wspace": 0.08})
    pols = [("F", "F"), ("B0", "B0"), ("switch", "A"), ("terminal", "B"), ("switch_reward", "D"), ("reward", "C")]
    for ax, cond, L in [(axs[0], "moderate", "a"), (axs[1], "normal", "b")]:
        cs = RF["conditions"][cond]
        for j, (p, n) in enumerate(pols):
            v = np.array([cs[p]["success"]]) * 100 if p in ("F", "B0") else np.array([cs[f"{p}_s{s}"]["success"] for s in SEEDS]) * 100
            bar_with_seeds(ax, j, v, n)
            ax.set_xticks(range(len(pols)))
        ms = [(np.array([cs[p]["success"]]) * 100 if p in ("F", "B0") else np.array([cs[f"{p}_s{s}"]["success"] for s in SEEDS]) * 100).mean() for p, _ in pols]
        ax.set_xticklabels([f"{n}\n{m:.1f}%" for (_, n), m in zip(pols, ms)])
        ax.set_title("Moderate perturbation" if cond == "moderate" else "No perturbation", fontsize=7.5, loc="right")
        panel(ax, L, x=-0.1 if L == "a" else -0.03)
    axs[0].set_ylabel("Final success (%)"); axs[0].set_ylim(0, 75)
    save(fig, "pr3_conditions")


def fig_d_vs_ap():
    ap = seedvals(TB["sections"]["exp0"]["stats"], "aprime")
    d = np.array([RF["conditions"]["moderate"][f"switch_reward_s{s}"]["success"] for s in SEEDS]) * 100
    fig, ax = plt.subplots(figsize=(COL15, 2.2))
    x = np.arange(6); w = 0.36
    ax.bar(x - w / 2, ap, w, color=BLUE_L, edgecolor=K, lw=0.5, label=f"A\u2032 (PR #4, merged), mean {ap.mean():.1f}%")
    ax.bar(x + w / 2, d, w, color="white", hatch="////", edgecolor=K, lw=0.5, label=f"D (PR #3, unmerged), mean {d.mean():.1f}%")
    for i in range(6):
        ax.text(i - w / 2, ap[i] + 0.6, f"{ap[i]:.1f}", ha="center", fontsize=5.8)
        ax.text(i + w / 2, d[i] + 0.6, f"{d[i]:.1f}", ha="center", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(SEEDS); ax.set_xlabel("Training lineage (seed)")
    ax.set_ylabel("Final success (%)"); ax.set_ylim(0, 52); ax.legend(loc="upper left", ncol=2, fontsize=6.5)
    save(fig, "pr3_d_vs_aprime")


def fig_pr3_behaviour():
    cs = RF["conditions"]["moderate"]
    pols = [("F", "F"), ("B0", "B0"), ("terminal", "B"), ("switch_reward", "D"), ("reward", "C")]
    metrics = [("window_speed", "Book speed in first\nsuccess window (m/s)", 1, 0.2), ("window_direction", "Direction error in\nsuccess window (\u00b0)", 1, 30),
               ("slow_share", "Goal steps meeting\n'slow' after handoff (%)", 100, None), ("after_share", "Goal kept after first\nsuccess to end (%)", 100, None),
               ("near_direction_limit", "Successes with direction\nerror > 25\u00b0 (%)", 100, None), ("slow_given_success", "Successes also meeting\nold 'slow' gate (%)", 100, None)]
    fig, axs = plt.subplots(2, 3, figsize=(COL2, 4.0), gridspec_kw={"hspace": 0.45, "wspace": 0.45})
    for i, (ax, (k, t, sc, ref)) in enumerate(zip(axs.flat, metrics)):
        for j, (p, n) in enumerate(pols):
            v = np.array([cs[p][k]]) * sc if p in ("F", "B0") else np.array([cs[f"{p}_s{s}"][k] for s in SEEDS]) * sc
            bar_with_seeds(ax, j, v, n)
        if ref:
            ax.axhline(ref, color=K, ls="--", lw=0.6)
        ax.set_xticks(range(len(pols))); ax.set_xticklabels([n for _, n in pols]); ax.set_ylabel(t, fontsize=7)
        panel(ax, "abcdef"[i], x=-0.32)
    save(fig, "pr3_behaviour")


# ---------------------------------------------------------------- 11. Act 1
def fig_act1():
    rows = [
        ("Same-slot replay, light shock: stable B \u2212 Sham", 15.1, 5.2, 24.5),
        ("Same-slot replay, normal: stable B \u2212 Sham", 6.7, -2.6, 16.1),
        ("Strong shock re-test: immediate B \u2212 stable B (n = 141)", 2.8, 0.0, 6.4),
        ("Moderate: immediate B \u2212 stable B (137 signals)", 6.6, 2.9, 10.9),
        ("New timing/direction: immediate \u2212 stable B (n = 102)", 2.9, 0.0, 6.2),
        ("Delay confirm: D0 \u2212 D5 (state-matched, n = 416)", 1.2, -1.3, 3.8),
        ("Delay confirm: D0 \u2212 D5 (all, n = 1,728)", 0.75, -0.5, 2.0),
        ("5-step recovery: R5 \u2212 D0 (n = 416)", 1.7, -0.2, 3.7),
        ("Hand-warning replay: warning switch \u2212 D0", -0.3, -1.3, 0.6),
    ]
    items = [("", n, m, lo, hi, None) for n, m, lo, hi in rows]
    fig, ax = plt.subplots(figsize=(COL2, 2.7))
    forest(ax, items, (-6, 38), 27)
    ax.set_ylim(-len(rows) - 1.0, -0.6)
    ax.text(27, -0.9, "Mean [95% CI]", fontsize=6.5, fontweight="bold")
    ax.set_xlabel("Difference in final success (pp); 95% CI over evaluation seeds")
    save(fig, "act1_switching_forest")


def fig_delay():
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw={"wspace": 0.42})
    ax = axs[0]
    lab = ["D0", "D3", "D5", "D10", "D20"]; v = [15, 10, 11, 8, 0]; ended = [0, 0, 0, 13, 86]
    ax.bar(range(5), v, 0.62, color=BLUE_D, edgecolor=K, lw=0.5, label="Final success")
    ax.bar(range(5), ended, 0.62, bottom=v, color=G4, edgecolor=K, lw=0.5, label="Ended before switch")
    for i in range(5):
        ax.text(i, v[i] + ended[i] + 1.5, f"{v[i]}", ha="center", fontsize=6.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab); ax.set_ylim(0, 110); ax.legend(fontsize=6.2, loc="upper left")
    ax.set_ylabel("Episodes (of 200)"); ax.set_xlabel("Switch delay (steps)")
    panel(ax, "a", x=-0.3)
    ax = axs[1]
    lab = ["F", "D0", "L2", "L5", "L10", "L15"]; v = [0, 1.3, 0, 1.3, 0.4, 1.3]
    ax.bar(range(6), v, 0.62, color=G3, edgecolor=K, lw=0.5)
    for i in range(6):
        ax.text(i, v[i] + 0.1, f"{v[i]:.1f}", ha="center", fontsize=6.3)
    ax.set_xticks(range(6)); ax.set_xticklabels(lab); ax.set_ylim(0, 5); ax.set_ylabel("Mean final success (%)")
    ax.set_xlabel("Switch lead before T_loss")
    panel(ax, "b", x=-0.3)
    ax = axs[2]
    lab = ["S40", "S70", "S95", "S115", "S140", "S165", "Capt."]; v = [-16.7, -20.0, 33.3, 10.2, -5.3, 42.2, 31.5]
    ax.bar(range(7), v, 0.62, color=[G2 if x < 0 else BLUE_D for x in v], edgecolor=K, lw=0.5)
    for i in range(7):
        ax.text(i, v[i] + (1.5 if v[i] >= 0 else -6), f"{v[i]:+.1f}".replace("-", "\u2212"), ha="center", fontsize=5.8)
    ax.axhline(0, color=K, lw=0.6); ax.set_ylim(-28, 50)
    ax.set_xticks(range(7)); ax.set_xticklabels(lab, rotation=40, fontsize=6.3); ax.set_ylabel("B \u2212 Sham (pp)")
    ax.set_xlabel("Handoff point")
    panel(ax, "c", x=-0.3)
    save(fig, "act1_timing")


def fig_retrain():
    d = {"Control": [49.1, 29.9, 39.8, 48.5], "Vel. noise": [46.6, 41.0, 52.0, 42.2], "Real switch": [50.1, 51.0, 45.7, 45.6]}
    fs = {p: TD["policies"][p]["success"] * 100 for p in TD["policies"]}
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.4), gridspec_kw={"wspace": 0.3})
    ax = axs[0]
    for j, (k, v) in enumerate(d.items()):
        ax.bar(j, np.mean(v), 0.55, color=[G4, G3, BLUE_L][j], edgecolor=K, lw=0.5)
        ax.scatter([j] * 4, v, s=10, color="white", edgecolor=K, lw=0.6, zorder=3)
        last = -99
        for s, vv in sorted(zip(["51001", "51002", "51003", "51004"], v), key=lambda t: t[1]):
            yy = max(vv, last + 3.2); last = yy
            ax.text(j + 0.1, yy, s, fontsize=5.6, va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(list(d.keys())); ax.set_ylim(0, 65); ax.set_ylabel("Position reached, D0 (%)")
    panel(ax, "a", x=-0.2)
    ax = axs[1]
    for j, k in enumerate(["control", "noise", "real"]):
        v = [fs[f"{k}_s{s}"] for s in ["51001", "51002", "51003", "51004"]]
        ax.scatter([j] * 4, v, s=14, facecolor=[G4, G3, BLUE_L][j], edgecolor=K, lw=0.6, zorder=3)
        last = -99
        for s, vv in sorted(zip(["51001", "51002", "51003", "51004"], v), key=lambda t: t[1]):
            yy = max(vv, last + 1.8); last = yy
            ax.text(j + 0.1, yy, f"{s} ({vv:.1f})", fontsize=5.6, va="center", bbox=dict(fc="white", ec="none", pad=0.3), zorder=4)
    ax.axhline(fs["B0"], color=K, ls="--", lw=0.7, zorder=1, label=f"Original B (B0) {fs['B0']:.1f}%")
    ax.axhline(fs["F"], color=K, ls=":", lw=0.7, zorder=1, label=f"Fix6 only (F) {fs['F']:.1f}%")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(d.keys())); ax.set_ylabel("Final success, D0 (%)"); ax.set_ylim(-1, 33); ax.set_xlim(-0.4, 3.0)
    panel(ax, "b", x=-0.2)
    save(fig, "act1_retrain")


def fig_mvp_ab():
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.4), gridspec_kw={"wspace": 0.38, "width_ratios": [1.1, 0.9, 1.2]})
    ax = axs[0]
    g = ["Normal pick\n(n = 80)", "Perturbed\npick (n = 36)", "Failure states\n(n = 153)"]; carry = [96.2, 77.8, 96.4]; fin = [17.5, 8.3, 14.5]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, carry, w, color=G4, label="Carry succeeded / resumed", edgecolor=K, lw=0.5)
    ax.bar(x + w / 2, fin, w, color=BLUE_D, label="Final success", edgecolor=K, lw=0.5)
    for i in range(3):
        ax.text(i - w / 2, carry[i] + 1, f"{carry[i]}", ha="center", fontsize=5.8)
        ax.text(i + w / 2, fin[i] + 1, f"{fin[i]}", ha="center", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(g, fontsize=6.3); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
    ax.legend(fontsize=6, loc="upper left", ncol=1); ax.set_ylabel("Rate (%)")
    panel(ax, "a", x=-0.28)
    ax = axs[1]
    v = [19.3, 0.1, 34.7]
    ax.bar(range(3), v, 0.6, color=["white", G3, BLUE_D], edgecolor=K, lw=0.5)
    for i in range(3):
        ax.text(i, v[i] + 0.8, f"{v[i]}", ha="center", fontsize=6.3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Fix6", "A: orig.\nreward", "B: pos./dir./\nhold reward"], fontsize=6.3); ax.set_ylim(0, 42)
    ax.set_ylabel("Final success (%)")
    panel(ax, "b", x=-0.32)
    ax = axs[2]
    lab = ["Fix6 only", "Sham", "Stable B"]; nrm = [15.6, 22.9, 31.8]; shk = [19.8, 20.3, 31.2]; rep = [18.2, 19.8, 34.9]
    x = np.arange(3); w = 0.26
    for j, (vals, n, c, h) in enumerate([(nrm, "Parallel slots, normal", "white", ""), (shk, "Parallel slots, shock", G3, ""), (rep, "Same-slot replay, shock", BLUE_D, "")]):
        ax.bar(x + (j - 1) * w, vals, w, color=c, hatch=h, label=n, edgecolor=K, lw=0.5)
        for xi, vv in zip(x, vals):
            ax.text(xi + (j - 1) * w, vv + 0.6, f"{vv}", ha="center", fontsize=5.2)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 50); ax.legend(fontsize=6, loc="upper left")
    ax.set_ylabel("Final success (%)")
    panel(ax, "c", x=-0.25)
    save(fig, "act1_mvp_ab")


def fig_paper_fix():
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.4), gridspec_kw={"wspace": 0.28})
    ax = axs[0]
    lab = ["Task\nsuccess", "Progress", "Book\nlifted", "Lifted\n(perturbed)", "Progress\n(perturbed)"]
    p = [0, 36.7, 0, 0, 32.8]; f = [0, 45.6, 90.6, 55.2, 41.6]
    x = np.arange(5); w = 0.36
    ax.bar(x - w / 2, p, w, color=G3, label="PAPER (public code)", edgecolor=K, lw=0.5)
    ax.bar(x + w / 2, f, w, color=BLUE_D, label="FIX (rebuilt env.)", edgecolor=K, lw=0.5)
    for i in range(5):
        ax.text(i - w / 2, p[i] + 1, f"{p[i]:g}", ha="center", fontsize=5.8)
        ax.text(i + w / 2, f[i] + 1, f"{f[i]:g}", ha="center", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.5); ax.set_ylim(0, 105); ax.set_ylabel("Rate (%)"); ax.legend(loc="upper left")
    panel(ax, "a", x=-0.16)
    ax = axs[1]
    fr = [0, 60, 70, 80, 90, 100, 140]
    ax.plot(fr, [0.74, 0.80, 0.99, 1.20, 1.02, 0.97, 0.97], "--", color=K, lw=1.0, label="Reference (demo)")
    ax.plot(fr, [0.78] * 7, "-s", color=G2, lw=1.0, ms=3, label="PAPER")
    ax.plot(fr, [0.74, 0.79, 0.97, 1.01, 0.66, 0.18, 0.03], "-o", color=BLUE_D, lw=1.0, ms=3, label="FIX")
    ax.set_xlabel("Demo frame"); ax.set_ylabel("Median book height (m)"); ax.legend(loc="lower left")
    panel(ax, "b", x=-0.16)
    save(fig, "act1_paper_fix")


def fig_iterations():
    it = ["fix-1", "fix-2", "fix-3", "fix-4", "fix-5", "fix-6", "fix-7", "fix-8"]
    task = [0, 0, 0, 0, 0, 1, 0, 0]
    paper = [0, None, None, 8, 20, 94, 16, 6]
    lift = [47, 0, 0, 100, 97, 100, 77, 91]
    fell = [96, None, 11.5, 0, 58, 10, 94, 99]
    fig, ax = plt.subplots(figsize=(COL2, 2.4))
    x = np.arange(len(it)); w = 0.2
    for j, (vals, n, c, h) in enumerate([(task, "Strict task success", K, ""), (paper, "Paper-style success", BLUE_D, ""),
                                         (lift, "Lift success", G3, ""), (fell, "Fell during demo", "white", "////")]):
        vv = [np.nan if v is None else v for v in vals]
        ax.bar(x + (j - 1.5) * w, vv, w, color=c, hatch=h, label=n, edgecolor=K, lw=0.5)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 1.5) * w, (v if v is not None else 0) + 1.5, "n/a" if v is None else f"{v:g}", ha="center", fontsize=5, rotation=90 if v is None else 0)
    ax.set_xticks(x); ax.set_xticklabels(it); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Rate (%), 96 normal-start episodes")
    ax.legend(ncol=4, loc="upper left", fontsize=6.5)
    save(fig, "act1_iterations")


def fig_seed_sd():
    st0 = TB["sections"]["exp0"]["stats"]; st1 = TB["sections"]["exp1"]["stats"]
    items = [("A", seedvals(st0, "switch"), G3), ("A\u2032", seedvals(st0, "aprime"), BLUE_L), ("B", seedvals(st0, "terminal"), G2),
             ("C", seedvals(st0, "reward"), BLUE_D), ("Continue\n(Exp. 1)", seedvals(st1, "continue"), "white"),
             ("Stage rate\n(Exp. 1)", seedvals(st1, "stage"), "white"), ("Branch\n(Exp. 1)", seedvals(st1, "branch"), "white")]
    fig, ax = plt.subplots(figsize=(COL15, 2.2))
    sds = [v.std(ddof=1) for _, v, _ in items]
    ax.bar(range(len(items)), sds, 0.6, color=[c for *_, c in items], edgecolor=K, lw=0.5)
    for i, s in enumerate(sds):
        ax.text(i, s + 0.3, f"{s:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([n for n, *_ in items], fontsize=6.8)
    ax.set_ylabel("SD across lineages (pp)")
    save(fig, "seed_sd")


def fig_ts_extra():
    st = TB["sections"]["exp0"]["stats"]
    arms = [("switch", "A"), ("aprime", "Ap"), ("terminal", "B"), ("reward", "C")]
    mets = [("position", "Position reached (%)"), ("posdir_given_position", "Direction | position (%)"), ("success_given_position", "Success | position (%)"),
            ("floor", "Book on floor (%)"), ("fall", "Character fell (%)"), ("longest_streak", "Longest goal streak\n(median steps)")]
    fig, axs = plt.subplots(2, 3, figsize=(COL2, 3.8), gridspec_kw={"hspace": 0.4, "wspace": 0.4})
    for i, (ax, (k, t)) in enumerate(zip(axs.flat, mets)):
        sc = 1 if k == "longest_streak" else 100
        for j, (a, n) in enumerate(arms):
            v = np.array([st[f"{a}_s{s}"][k] for s in SEEDS]) * sc
            bar_with_seeds(ax, j, v, n)
        ax.set_xticks(range(4)); ax.set_xticklabels(["A", "A\u2032", "B", "C"]); ax.set_ylabel(t, fontsize=7)
        panel(ax, "abcdef"[i], x=-0.3)
    save(fig, "ts_extra")


def fig_post():
    st = TS["post"]
    arms = [("switch", "A"), ("terminal", "B"), ("reward", "C")]
    fig, ax = plt.subplots(figsize=(COL1, 2.1))
    for j, (a, n) in enumerate(arms):
        v = np.array([st[f"{a}_s{s}"]["success"] for s in SEEDS]) * 100
        bar_with_seeds(ax, j, v, n)
        ax.text(j + 0.36, v.mean(), f"{v.mean():.1f}", fontsize=6.5, va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in arms]); ax.set_ylabel("Post-pick test success (%)")
    ax.set_ylim(0, 60)
    save(fig, "ts_post")


def fig_funnel_heat():
    """Grayscale heat table of per-policy stage rates (kept for screenshots; same numbers as the HTML table)."""
    pol = list(TD["policies"].keys())
    rows = []
    for p in pol:
        c = TD["policies"][p]["counts"]
        rows.append([c["handoff"] / c["start"], c["held"] / c["start"], c["position"] / c["start"],
                     c["posdir"] / max(c["position"], 1), c["success"] / max(c["posdir"], 1), c["success"] / c["start"]])
    M = np.array(rows) * 100
    cols = ["Handoff\n/ start", "Held\n/ start", "Position\n/ start", "Direction\n| position", "Hold\n| pos.+dir.", "Success\n/ start"]
    fig, ax = plt.subplots(figsize=(COL15, 3.6))
    ax.imshow(M, cmap="Greys", vmin=0, vmax=160, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(cols, fontsize=6.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(pol))); ax.set_yticklabels([pname(p) for p in pol], fontsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.axvline(2.5, color=K, lw=0.6); ax.axvline(4.5, color=K, lw=0.6)
    save(fig, "h1_funnel_table")


def fig_2x2_col():
    """Single-column version: bars = lineage mean, thin lines join the same training lineage across arms."""
    st = TB["sections"]["exp0"]["stats"]
    arms = {"A": "switch", "Ap": "aprime", "B": "terminal", "C": "reward"}
    v = {k: seedvals(st, a) for k, a in arms.items()}
    fig, ax = plt.subplots(figsize=(COL1, 1.95))
    pos = {"A": 0, "Ap": 1, "B": 2.4, "C": 3.4}
    for k, x in pos.items():
        bar_with_seeds(ax, x, v[k], k, w=0.62, dots=False)
    xs = list(pos.values())
    for i in range(len(SEEDS)):
        ax.plot(xs[:2], [v["A"][i], v["Ap"][i]], color=G1, lw=0.5, marker="o", ms=2.2, mfc="white", mec=K, mew=0.5, zorder=4)
        ax.plot(xs[2:], [v["B"][i], v["C"][i]], color=G1, lw=0.5, marker="o", ms=2.2, mfc="white", mec=K, mew=0.5, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}  {v[k].mean():.1f}%" for n, k in zip(["A", "A\u2032", "B", "C"], pos)], fontsize=7)
    ax.text(0.5, -10.5, "switch bank", ha="center", fontsize=7)
    ax.text(2.9, -10.5, "terminal bank", ha="center", fontsize=7)
    ax.set_ylim(0, 45); ax.set_ylabel("Final success (%)")
    ax.bar([0], [0], color=G3, ec=K, label="original hold reward")
    ax.bar([0], [0], color=BLUE_D, ec=K, label="gate-free hold reward")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.2, ncol=1)
    save(fig, "key3_2x2_col")


REPORT_FIGS = [fig_flow, fig_bottleneck, fig_2x2, fig_2x2_col, fig_slow_block, fig_threshold, fig_forest, fig_exp12, fig_act1, fig_seed_sd, fig_post]

if __name__ == "__main__":
    chosen = [globals()[n] for n in sys.argv[1:]] or REPORT_FIGS
    for fn in chosen:
        fn()
    _ALL = [fig_flow, fig_bottleneck, fig_2x2, fig_funnel_heat, fig_slow_block, fig_threshold, fig_outcomes, fig_decomp,
               fig_forest, fig_forest_pr3, fig_exp12, fig_branch_gate, fig_bank, fig_pr3, fig_d_vs_ap, fig_pr3_behaviour,
               fig_act1, fig_delay, fig_retrain, fig_mvp_ab, fig_paper_fix, fig_iterations, fig_seed_sd, fig_ts_extra, fig_post]
