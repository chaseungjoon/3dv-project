"""Freeze steps 2 and 3 of NEW_PLAN.md: does B learn the final placement better from near-goal start states
(H2), and does one reward change on top of those starts help further (H3)?"""
import glob
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery_retrain"))
import retrain_config as R  # noqa: E402  (also puts recovery_switching and terminal_ab on the path)
from retrain_config import REPO, atomic_json, checksum  # noqa: E402,F401

RUNS = REPO / "experiments/runs"
RETRAIN = R.DEFAULT_OUT / "main"
DEFAULT_OUT = RUNS / "fix6_terminal_start/v1"
TRAIN_WRAPPER = HERE / "ts_train.py"

# A = the retraining "real" bank unchanged; B swaps half of its switch states for near-goal states;
# C trains from B's bank with the one reward change in ts_train.py.
ARMS = ("switch", "terminal", "reward")
ARM_NAMES = {"switch": "A 전환 상태", "terminal": "B 종단 상태", "reward": "C 종단+보상", "B0": "기존 B"}
ARM_BANK = {"switch": "switch", "terminal": "terminal", "reward": "terminal"}
ARM_REWARD = {"switch": "b", "terminal": "b", "reward": "no_slow"}
TRAIN_SEEDS = (52001, 52002, 52003, 52004, 52005, 52006)
EVAL_SEEDS = tuple(range(79001, 79025))
POST_SEEDS = (79101, 79102, 79103, 79104)
# One closed-loop capture job per earlier policy (Fix6 -> policy at D0), each on its own new seed.
CAPTURE_POLICIES = ("B0",) + tuple(f"{arm}_s{seed}" for seed in R.TRAIN_SEEDS for arm in R.ARMS)
CAPTURE_SEEDS = tuple(range(78001, 78001 + len(CAPTURE_POLICIES)))
SMOKE = dict(capture=(("B0", 78900),), eval=(79900,), train=(52900,), post=(79901,))
SELECT_SEED, BOOTSTRAP_SEED = 78501, 78503
BOOTSTRAP_DRAWS = 10_000
ORIGIN = {"base": 0, "real": 1, "terminal": 3}
# Near-goal state rule, fixed before any policy of this experiment was trained.
NEAR_GOAL_M = 0.30
# Latest bank frame: the policy phase clamps at the clip's last frame (length 150).
LATE_MAX = 149
FLOOR = 0.15
FROZEN = ("ts_config.py", "ts_bank.py", "ts_sim.py", "ts_train.py")
UPSTREAM = ("recovery_retrain/retrain_config.py", "recovery_retrain/retrain_sim.py", "terminal_ab/core.py",
            "terminal_ab/task.py", "terminal_ab/worker.py")
# Decision thresholds (pre-registered).
MIN_IMPROVED_SEEDS = 4
GUARD_PICK, GUARD_POSITION = 0.02, 0.05


def used_seeds(active=None):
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

    own = [str(DEFAULT_OUT.parent) + "/"] + ([str(Path(active).resolve()) + "/"] if active else [])
    for path in glob.glob(str(REPO / "experiments/runs*/**/manifest.json"), recursive=True):
        if not any(str(Path(path).resolve()).startswith(prefix) for prefix in own):
            try:
                walk(json.loads(Path(path).read_text()))
            except (OSError, ValueError):
                continue
    return seeds


def policies(train_seeds):
    return ["B0"] + [f"{arm}_s{seed}" for seed in train_seeds for arm in ARMS]


def build_plan(smoke, out=None):
    retrain = json.loads((RETRAIN / "manifest.json").read_text())
    banks = json.loads((RETRAIN / "banks.json").read_text())["banks"]
    if retrain["profile"] != "main":
        raise ValueError("Use the completed main retraining run.")
    for arm in ("control", "real"):
        if checksum(RETRAIN / banks[arm]["file"]) != banks[arm]["sha256"]:
            raise ValueError(f"The retraining {arm} bank changed.")
    capture = SMOKE["capture"] if smoke else tuple(zip(CAPTURE_POLICIES, CAPTURE_SEEDS))
    evaluation = SMOKE["eval"] if smoke else EVAL_SEEDS
    train_seeds = SMOKE["train"] if smoke else TRAIN_SEEDS
    post = SMOKE["post"] if smoke else POST_SEEDS
    fresh = [seed for _, seed in capture] + list(evaluation) + list(train_seeds) + list(post)
    if len(set(fresh)) != len(fresh):
        raise ValueError("Capture, evaluation, training and post seeds must be distinct.")
    clash = set(fresh) & used_seeds(out)
    if clash:
        raise ValueError(f"Seeds already used elsewhere: {sorted(clash)}")
    groups = retrain["protocol"]["starts_per_seed"]
    budget = dict(retrain["budget"])
    if smoke:
        budget.update(train_envs=128, extra_epochs=2, minibatch=4096)
    sizes = dict(base=4, switch=4, terminal=2) if smoke else dict(base=233, switch=233, terminal=117)
    sizes["real_in_terminal"] = sizes["switch"] - sizes["terminal"]

    jobs = [dict(name=f"capture_{policy}_{seed}", kind="capture", policy=policy, seed=seed, groups=groups)
            for policy, seed in capture]
    jobs.append(dict(name="banks", kind="bank"))
    jobs += [dict(name=f"d0_B0_{seed}", kind="d0", policy="B0", seed=seed, groups=groups) for seed in evaluation]
    for seed in train_seeds:
        for arm in ARMS:
            policy = f"{arm}_s{seed}"
            jobs.append(dict(name=f"train_{policy}", kind="train", arm=arm, train_seed=seed, policy=policy))
            jobs.append(dict(name=f"post_{policy}", kind="post", arm=arm, train_seed=seed, policy=policy))
            jobs += [dict(name=f"d0_{policy}_{s}", kind="d0", policy=policy, seed=s, groups=groups)
                     for s in evaluation]

    files = [HERE / name for name in FROZEN] + [HERE.parent / name for name in UPSTREAM]
    protocol = dict(
        profile="smoke" if smoke else "main",
        question="H2: do near-goal start states improve B's final placement after the D0 handoff? "
                 "H3: on top of those starts, does one reward change help further?",
        arms={"switch": "A: B post-grasp states 233 + real D0 switch states 233 (the retraining real bank)",
              "terminal": "B: the same 233 post-grasp states + 116 of the 233 switch states + 117 near-goal states",
              "reward": "C: B's bank; the terminal reward's 10-step streak no longer requires a slow book"},
        fixed="Fix6 epoch 3000 start, PPO 200 epochs, 1024 envs, 112-step episodes, minibatch 16384, reward "
              "weight 0.60, the last checkpoint (no checkpoint selection), same training seeds for every arm",
        reward_change="C only: settled = active & close (B: active & close & |v| <= 0.20 m/s & |w| <= 1.2 rad/s). "
                      "Chosen from step 1: under B0, 75% of evaluation steps that met the success conditions "
                      "failed the slow test, so the 0.25 streak term (the only term with a sharp 30 deg / 10 cm "
                      "edge) was almost never paid, while the success rule itself has no speed test.",
        near_goal_rule=f"closed loop Fix6 -> capture policy at D0 on a new seed; after the handoff, the book held "
                       f"(wrist <= 0.30 m, book >= desk + 0.05 m, root >= 0.50 m), episode alive, book within "
                       f"{NEAR_GOAL_M:.2f} m of the endpoint, and no 10-step success yet; one uniformly random "
                       f"eligible step per episode (reservoir sampling with the capture seed); bank frame = the "
                       f"observation phase (clamped at {LATE_MAX}); all capture jobs run, then "
                       f"{sizes['terminal']} states are drawn at random with select_seed",
        sizes=sizes, capture_policies=[policy for policy, _ in capture],
        evaluation="closed-loop Fix6 with the stage-2 perturbation design (72 perturbed starts per seed); each "
                   "slot hands to the policy at its own D0 step; plus the unperturbed post-grasp held-out B test "
                   "bank (normal condition)",
        primary="all-start final success (10 cm, 30 deg, 10 consecutive held steps after the handoff); "
                "terminal - switch (H2) and reward - terminal (H3), mean over training seeds",
        secondary=["position", "success | position", "direction | position", "longest goal streak", "floor",
                   "fall", "pick", "post-grasp success (normal condition)", "spread across training seeds"],
        decision=f"effect if the 95% bootstrap interval over training and evaluation seeds is above 0 and at least "
                 f"{MIN_IMPROVED_SEEDS} of {len(train_seeds)} training seeds improve; guard: mean pick drop <= "
                 f"{GUARD_PICK:.2f} and mean position drop <= {GUARD_POSITION:.2f}",
        capture_seeds=[seed for _, seed in capture], eval_seeds=list(evaluation), train_seeds=list(train_seeds),
        post_seeds=list(post), starts_per_seed=groups, bootstrap_draws=BOOTSTRAP_DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED, select_seed=SELECT_SEED)
    return dict(profile=protocol["profile"], protocol=protocol, jobs=jobs, policies=policies(train_seeds),
                inputs={str(path.relative_to(REPO)): checksum(path) for path in files}, budget=budget,
                retrain=dict(path=str(RETRAIN), manifest_sha256=checksum(RETRAIN / "manifest.json"),
                             banks={arm: banks[arm] for arm in ("control", "real")}),
                **{key: retrain[key] for key in ("banks", "b0", "checkpoints", "checkpoint_sha256", "design",
                                                  "geometry", "env_sha256", "train_seed", "rng_offset",
                                                  "matching_limits")})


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
    return R.train_dir(out, policy)


def receipt_path(out, job):
    return R.receipt_path(out, job)


def capture_checkpoint(policy):
    """Checkpoint of an earlier policy that generates near-goal states."""
    retrain = json.loads((RETRAIN / "manifest.json").read_text())
    return R.policy_checkpoint(RETRAIN, retrain, policy)
