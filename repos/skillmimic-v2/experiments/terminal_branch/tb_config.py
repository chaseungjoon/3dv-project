"""Freeze the H1 deep study (H1_deep_framework.md): experiment 0 (the missing switch-start + new-reward cell),
experiment 1 (one round of restart selection from same-state branching), experiment 2 (unseen perturbations)."""
import glob
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "terminal_start"))
import ts_config as TS  # noqa: E402  (also puts recovery_retrain, recovery_switching and terminal_ab on the path)
from ts_config import REPO, atomic_json, checksum  # noqa: E402,F401

RUNS = REPO / "experiments/runs"
TS_OUT = TS.DEFAULT_OUT / "main"
DEFAULT_OUT = RUNS / "fix6_terminal_branch/v1"
TRAIN_WRAPPER = HERE / "tb_train.py"

# Experiment 0 reuses the terminal-start seeds so A' pairs with that study's A, B and C.
LINEAGES = TS.TRAIN_SEEDS
EXP0_EVAL_SEEDS = TS.EVAL_SEEDS
POST_SEEDS = TS.POST_SEEDS
# New seeds for experiments 1 and 2.
COLLECT_PER_LINEAGE = 16
COLLECT_SEEDS = {lineage: tuple(range(80001 + COLLECT_PER_LINEAGE * i, 80001 + COLLECT_PER_LINEAGE * (i + 1)))
                 for i, lineage in enumerate(LINEAGES)}
BRANCH_SEED0 = 80501
EVAL_SEEDS = tuple(range(81001, 81013))
UNSEEN_SEEDS = tuple(range(82001, 82009))
SELECT_SEED, BOOTSTRAP_SEED = 80901, 80903
BOOTSTRAP_DRAWS = 10_000
SMOKE = dict(lineage=53900, collect=(80900,), eval=(81900,), post=(81901,), unseen=(82900,), branch=80950)

ARMS = ("continue", "near", "failure", "stage", "branch", "pooled", "stagecost")
ARM_NAMES = {"aprime": "A' 전환+새 보상", "continue": "계속 학습", "near": "균등 목표 근처", "failure": "실패 상태 균등",
             "stage": "단계별 실패율", "branch": "분기 u + 단계", "pooled": "분기 u, 단계 없음", "stagecost": "단계별 실패율 + 분기 비용만큼 학습",
             "switch": "A 전환", "terminal": "B 종단", "reward": "C 종단+보상"}
ORIGIN = {"base": 0, "real": 1, "terminal": 3, "e1": 4, "e2": 5}

# Candidate rule, fixed before any branching: E1 = first step after the D0 handoff with the book carried
# (wrist <= 0.30 m, book >= desk + 0.05 m, alive), pelvis >= 0.50 m and the book within 10 cm;
# E2 = first such step that also meets the 30 deg direction test.
POSITION_M, DIRECTION_DEG, ROOT_MIN = 0.10, 30.0, 0.50
K = 8
BRANCH_HORIZON = 112
BRANCH_CHUNK = 1024
CALIBRATION_SUCCESS = 64
DET_CHECK = 64
GATE_MIXED = 0.20
SELECT = 117
FT_EPOCHS = 100
LATE_MAX = TS.LATE_MAX

# Experiment 2: none of these frames, doses or headings was used to train or select anything.
UNSEEN_RECIPES = [[frame, dose] for frame in (84, 94, 101) for dose in (7.0, 11.0, 14.0)]
UNSEEN_EXTRA_HEADING = 22.5

FROZEN = ("tb_config.py", "tb_sim.py", "tb_branch.py", "tb_bank.py", "tb_train.py")
UPSTREAM = ("terminal_start/ts_config.py", "terminal_start/ts_sim.py", "terminal_start/ts_train.py",
            "terminal_start/ts_bank.py", "recovery_retrain/retrain_config.py", "recovery_retrain/retrain_sim.py",
            "terminal_ab/core.py", "terminal_ab/task.py", "terminal_ab/worker.py",
            "recovery_transfer/transfer_sim.py", "recovery_timing/timing_sim.py")
MIN_IMPROVED_SEEDS = 4
GUARD_PICK, GUARD_POSITION = 0.02, 0.05


def used_seeds(active):
    """Seeds named in every manifest outside this experiment's own output."""
    seeds = set()

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if "seed" in key.lower():
                    if isinstance(item, int):
                        seeds.add(item)
                    elif isinstance(item, list):
                        seeds.update(x for x in item if isinstance(x, int))
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    own = [str(DEFAULT_OUT.parent) + "/", str(Path(active).resolve()) + "/"]
    for path in glob.glob(str(REPO / "experiments/runs*/**/manifest.json"), recursive=True):
        if not any(str(Path(path).resolve()).startswith(prefix) for prefix in own):
            try:
                walk(json.loads(Path(path).read_text()))
            except (OSError, ValueError):
                continue
    return seeds


def aprime(lineage):
    return f"aprime_s{lineage}"


def finetuned(arm, lineage):
    return f"{arm}_s{lineage}"


def unseen_design():
    return dict(anchor_frame=94, heading_shift=45, headings=[0, 90, 180, 270, 45, 135, 225, 315],
                new_frames=[84, 101], recipes=UNSEEN_RECIPES, extra_heading_deg=UNSEEN_EXTRA_HEADING,
                source_design_sha256=None, source_run="terminal_branch unseen design")


def build_plan(smoke, out):
    ts = json.loads((TS_OUT / "manifest.json").read_text())
    ts_banks = json.loads((TS_OUT / "banks.json").read_text())
    if ts["profile"] != "main":
        raise ValueError("Use the completed main terminal-start run.")
    for arm in ("switch", "terminal"):
        if checksum(TS_OUT / ts_banks["banks"][arm]["file"]) != ts_banks["banks"][arm]["sha256"]:
            raise ValueError(f"The terminal-start {arm} bank changed.")
    protocol_ts = ts["protocol"]
    if (tuple(protocol_ts["train_seeds"]) != LINEAGES or tuple(protocol_ts["eval_seeds"]) != EXP0_EVAL_SEEDS
            or tuple(protocol_ts["post_seeds"]) != POST_SEEDS):
        raise ValueError("Experiment 0 must reuse the terminal-start seeds exactly.")
    if smoke:
        lineages, exp0_eval = (SMOKE["lineage"],), SMOKE["eval"]
        collect = {SMOKE["lineage"]: SMOKE["collect"]}
        evaluation, post, unseen = SMOKE["eval"], SMOKE["post"], SMOKE["unseen"]
        fresh = [SMOKE["lineage"], *SMOKE["collect"], *SMOKE["eval"], *SMOKE["post"], *SMOKE["unseen"],
                 SMOKE["branch"], SMOKE["branch"] + 1]
    else:
        lineages, exp0_eval, collect = LINEAGES, EXP0_EVAL_SEEDS, COLLECT_SEEDS
        evaluation, post, unseen = EVAL_SEEDS, POST_SEEDS, UNSEEN_SEEDS
        fresh = [s for seeds in COLLECT_SEEDS.values() for s in seeds] + list(EVAL_SEEDS) + list(UNSEEN_SEEDS)
        fresh += [BRANCH_SEED0 + i for i in range(len(LINEAGES) + 1)] + [SELECT_SEED, BOOTSTRAP_SEED]
    if len(set(fresh)) != len(fresh):
        raise ValueError("New seeds must be distinct.")
    clash = set(fresh) & used_seeds(out)
    if clash:
        raise ValueError(f"Seeds already used elsewhere: {sorted(clash)}")

    groups = protocol_ts["starts_per_seed"]
    budget = dict(ts["budget"])
    if smoke:
        budget.update(train_envs=128, extra_epochs=2, minibatch=4096)
    ft_epochs = 2 if smoke else FT_EPOCHS
    select = 2 if smoke else SELECT
    kept = 2 if smoke else len(ts_banks["kept_real_rows"])
    branch_seed = SMOKE["branch"] if smoke else BRANCH_SEED0

    jobs = []
    for lineage in lineages:
        policy = aprime(lineage)
        jobs += [dict(name=f"train_{policy}", kind="train", arm="aprime", train_seed=lineage, policy=policy, exp=0),
                 dict(name=f"post_{policy}", kind="post", arm="aprime", train_seed=lineage, policy=policy, exp=0)]
        jobs += [dict(name=f"d0_{policy}_{s}", kind="d0", policy=policy, seed=s, groups=groups, exp=0)
                 for s in exp0_eval]
    for lineage in lineages:
        jobs += [dict(name=f"d0_{aprime(lineage)}_{s}", kind="d0", policy=aprime(lineage), seed=s, groups=groups,
                      exp=1) for s in evaluation if s not in exp0_eval]
        jobs += [dict(name=f"collect_{lineage}_{s}", kind="collect", policy=aprime(lineage), lineage=lineage,
                      seed=s, groups=groups, exp=1) for s in collect[lineage]]
    for i, lineage in enumerate(lineages):
        jobs.append(dict(name=f"branch_{lineage}", kind="branch", lineage=lineage, policy=aprime(lineage),
                         seed=branch_seed + i, mode="stoch", exp=1))
    jobs.append(dict(name=f"detcheck_{lineages[0]}", kind="branch", lineage=lineages[0], policy=aprime(lineages[0]),
                     seed=branch_seed + len(lineages), mode="det", exp=1))
    jobs.append(dict(name="gate", kind="gate", exp=1))
    jobs.append(dict(name="banks", kind="bank", exp=1))
    for lineage in lineages:
        for arm in ARMS:
            policy = finetuned(arm, lineage)
            jobs += [dict(name=f"train_{policy}", kind="train", arm=arm, train_seed=lineage, policy=policy, exp=1),
                     dict(name=f"post_{policy}", kind="post", arm=arm, train_seed=lineage, policy=policy, exp=1)]
            jobs += [dict(name=f"d0_{policy}_{s}", kind="d0", policy=policy, seed=s, groups=groups, exp=1)
                     for s in evaluation]
    for lineage in lineages:
        for policy in [aprime(lineage)] + [finetuned(arm, lineage) for arm in ARMS]:
            jobs += [dict(name=f"unseen_{policy}_{s}", kind="unseen", policy=policy, seed=s, groups=groups, exp=2)
                     for s in unseen]

    files = [HERE / name for name in FROZEN] + [HERE.parent / name for name in UPSTREAM]
    protocol = dict(
        profile="smoke" if smoke else "main",
        question="Exp 0: separate the start-state and reward effects (2x2 with terminal_start A/B/C). "
                 "Exp 1: after one round of collection, does restart selection by same-state branching outcomes "
                 "beat uniform, failure-uniform and stage-failure-rate selection? Exp 2: do the gains hold under "
                 "unseen perturbation frames, doses and headings?",
        exp0=dict(arm="A': switch bank of terminal_start A (233 post-grasp + 233 D0 switch states) with C's reward "
                      "(no slow-book test in the streak term); same training/eval/post seeds as A, B, C",
                  cells={"A": "switch, old reward", "B": "terminal, old reward", "C": "terminal, new reward",
                         "A'": "switch, new reward"}),
        current_b="A' of the same lineage (epoch 3000 + extra_epochs); every experiment-1 arm continues it",
        candidate_rule=f"closed loop Fix6 -> A' at D0 on new collection seeds ({len(next(iter(collect.values())))} per "
                       f"lineage x {groups} starts); E1 = first step after the handoff with the book carried, pelvis >= "
                       f"{ROOT_MIN} m, book within {100 * POSITION_M:.0f} cm; E2 = first such step within "
                       f"{DIRECTION_DEG:.0f} deg; both after the push ended. Direction failure: E1, no E2, no success "
                       f"-> E1 state. Hold failure: E2, no success -> E2 state. Bank frame = observation phase",
        branching=f"each failure candidate (and up to {CALIBRATION_SUCCESS} E1 states of successful episodes for "
                  f"calibration) restored in {K} env slots; the current B acts with fresh action noise "
                  f"(stochastic policy, the training mode); success = goal held 10 consecutive steps within "
                  f"min({BRANCH_HORIZON}, steps left in the 300-step episode); valid only while alive and the book "
                  f"stays above 0.15 m; p = m/{K}, u = p(1-p). Physics check: the first {DET_CHECK} failure "
                  f"candidates of lineage {lineages[0]} rerun with the deterministic (mean) action",
        gate=f"continue only if at least {GATE_MIXED:.0%} of failure candidates (all lineages) are mixed (0 < m < {K})",
        arms={"continue": "A' bank unchanged (control for extra training)",
              "near": "uniform over all E1 states (success and failure episodes)",
              "failure": "uniform over failure candidates",
              "stage": "stage share proportional to collection failure rates (direction: #dir fail / #E1, "
                       "hold: #hold fail / #E2), uniform within stage (Empirical Reset Pose Curriculum baseline)",
              "branch": "stage share proportional to failure rate x mean u of the stage, within stage proportional "
                        "to u (weighted, without replacement)",
              "pooled": "direction and hold candidates pooled, proportional to u",
              "stagecost": "the stage bank, trained for extra epochs equal to the branching cost of the lineage's "
                           "failure candidates (failures x K x horizon env steps / (envs x 32), rounded up): the "
                           "total-env-step-matched baseline"},
        bank=f"base 233 + the same {kept} switch rows as terminal_start B + {select} selected states; selection "
             f"without replacement (with replacement only if a pool is too small); seed {SELECT_SEED}",
        fixed=f"every experiment-1 arm continues A' for {ft_epochs} PPO epochs with the new reward, 1024 envs, "
              f"112-step episodes, the same training seed per lineage, the last checkpoint",
        evaluation="closed-loop Fix6 with the stage-2 perturbation design (72 starts per seed) on new eval seeds; "
                   "post-grasp normal-condition test (B's 233 held-out states x 4 seeds)",
        unseen=f"Exp 2: frames {sorted({r[0] for r in UNSEEN_RECIPES})}, doses "
               f"{sorted({r[1] for r in UNSEEN_RECIPES})} m/s, headings rotated by {UNSEEN_EXTRA_HEADING} deg from "
               f"every trained heading; new seeds",
        primary="all-start final success; branch - stage (method), pooled - branch (stage split), "
                "each arm - continue; paired by lineage",
        decision=f"effect if the two-level 95% bootstrap interval is above 0 and at least {MIN_IMPROVED_SEEDS} of "
                 f"{len(lineages)} lineages improve; guard: pick drop <= {GUARD_PICK:.2f}, position drop <= "
                 f"{GUARD_POSITION:.2f}",
        lineages=list(lineages), exp0_eval_seeds=list(exp0_eval), eval_seeds=list(evaluation),
        post_seeds=list(post), unseen_seeds=list(unseen),
        collect_seeds={str(k): list(v) for k, v in collect.items()},
        starts_per_seed=groups, k=K, branch_horizon=BRANCH_HORIZON, select=select, kept_switch=kept,
        ft_epochs=ft_epochs, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED, select_seed=SELECT_SEED)
    policies = [aprime(l) for l in lineages] + [finetuned(a, l) for l in lineages for a in ARMS]
    return dict(profile=protocol["profile"], protocol=protocol, jobs=jobs, policies=policies,
                inputs={str(path.relative_to(REPO)): checksum(path) for path in files}, budget=budget,
                unseen_design=unseen_design(),
                terminal_start=dict(path=str(TS_OUT), manifest_sha256=checksum(TS_OUT / "manifest.json"),
                                    banks={arm: ts_banks["banks"][arm] for arm in ("switch", "terminal")},
                                    kept_real_rows=ts_banks["kept_real_rows"]),
                **{key: ts[key] for key in ("banks", "b0", "checkpoints", "checkpoint_sha256", "design", "geometry",
                                            "env_sha256", "train_seed", "rng_offset", "matching_limits")})


def freeze(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved != plan:
            changed = sorted(key for key in plan.keys() | saved.keys() if saved.get(key) != plan.get(key))
            raise ValueError(f"Frozen inputs changed ({', '.join(changed)}). Restore them or use a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory.")
    else:
        atomic_json(path, plan)


def train_dir(out, policy):
    return out / "train" / policy


def receipt_path(out, job):
    if job["kind"] == "train":
        return train_dir(out, job["policy"]) / "train_terminal.json"
    if job["kind"] == "post":
        return train_dir(out, job["policy"]) / "eval_terminal_post.json"
    return out / f"{job['name']}.json"


def policy_checkpoint(out, policy):
    audit = json.loads((train_dir(out, policy) / "train_terminal.json").read_text())
    if checksum(audit["checkpoint"]) != audit["sha256"]:
        raise ValueError(f"The {policy} checkpoint changed.")
    return audit["checkpoint"]
