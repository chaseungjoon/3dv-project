"""Freeze step 4: is C's gain the reward change alone, does C still hold the book still, and how do the
policies compare on the whole task with and without a perturbation?"""
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "terminal_start"))
import ts_config as T  # noqa: E402  (also puts recovery_retrain, recovery_switching and terminal_ab on the path)
from ts_config import REPO, atomic_json, checksum  # noqa: E402,F401

SOURCE = T.DEFAULT_OUT / "main"
DEFAULT_OUT = T.RUNS / "fix6_reward_followup/v1"

# D completes the 2x2: start bank (switch / terminal) x terminal reward (b / no_slow).
NEW_ARM = "switch_reward"
ARMS = T.ARMS + (NEW_ARM,)
ARM_NAMES = dict(T.ARM_NAMES, switch_reward="D 전환+보상", F="Fix6 단독")
ARM_REWARD = dict(T.ARM_REWARD, switch_reward="no_slow")
CONDITIONS = ("moderate", "normal")
CONDITION_NAMES = dict(moderate="중간 세기 교란", normal="교란 없음")
# Reused on purpose so D pairs with A, B and C on the same training and evaluation seeds.
TRAIN_SEEDS = T.TRAIN_SEEDS
MODERATE_SEEDS = T.EVAL_SEEDS
POST_SEEDS = T.POST_SEEDS
# New seeds.
NORMAL_SEEDS = tuple(range(79201, 79213))
VIDEO_SEEDS = dict(moderate=79301, normal=79302)
VIDEO_POLICIES = ("reward_s52001", "B0")
VIDEO_SLOTS = tuple(range(12))
BOOTSTRAP_SEED = 79503
SMOKE = dict(train=(52950,), moderate=(79950,), normal=(79951,), post=(79952,),
             video=dict(moderate=79953, normal=79954), video_slots=(0, 1))
# Behaviour check: the slow test C dropped from its training reward.
SLOW_SPEED, SLOW_SPIN = 0.20, 1.2
# Smoke: under finite differences about half of the goal steps pass the slow test, but ten in a row almost never do
# (B0 included), so Q2 compares the per-step share. C must not be slower-share-worse than B by more than this margin.
SLOW_SHARE_MARGIN = 0.05
FROZEN = ("rf_config.py", "rf_sim.py")
UPSTREAM = ("terminal_start/ts_config.py", "terminal_start/ts_train.py", "recovery_retrain/retrain_sim.py",
            "terminal_ab/core.py", "terminal_ab/task.py", "terminal_ab/worker.py")


def policies(train_seeds):
    return ["F", "B0"] + [f"{arm}_s{seed}" for seed in train_seeds for arm in ARMS]


def arm_of(policy):
    return policy if policy in ("F", "B0") else policy.rsplit("_s", 1)[0]


def is_new(policy):
    return arm_of(policy) == NEW_ARM


def train_dir(out, policy):
    return T.R.train_dir(out if is_new(policy) else SOURCE, policy)


def receipt_path(out, job):
    if job["kind"] in ("train", "post"):
        return T.R.receipt_path(out, job)
    return out / f"{job['name']}.json"


def checkpoint(out, plan, policy):
    if policy == "F":
        return None
    if policy == "B0":
        path, digest = plan["b0"]["path"], plan["b0"]["sha256"]
    else:
        audit = json.loads((train_dir(out, policy) / "train_terminal.json").read_text())
        path, digest = audit["checkpoint"], audit["sha256"]
    if checksum(path) != digest:
        raise ValueError(f"The {policy} checkpoint changed.")
    return path


def build_plan(smoke, out=None):
    source = json.loads((SOURCE / "manifest.json").read_text())
    if source["profile"] != "main":
        raise ValueError("Use the completed main step 2/3 run.")
    missing = [job["name"] for job in source["jobs"] if not T.receipt_path(SOURCE, job).is_file()]
    if missing:
        raise ValueError(f"The step 2/3 run is incomplete ({len(missing)} jobs missing).")
    if (source["protocol"]["train_seeds"] != list(TRAIN_SEEDS) or source["protocol"]["eval_seeds"] != list(MODERATE_SEEDS)
            or source["protocol"]["post_seeds"] != list(POST_SEEDS)):
        raise ValueError("The reused seeds differ from the step 2/3 run.")
    banks = json.loads((SOURCE / "banks.json").read_text())["banks"]
    train_seeds = SMOKE["train"] if smoke else TRAIN_SEEDS
    moderate = SMOKE["moderate"] if smoke else MODERATE_SEEDS
    normal = SMOKE["normal"] if smoke else NORMAL_SEEDS
    post = SMOKE["post"] if smoke else POST_SEEDS
    video = SMOKE["video"] if smoke else VIDEO_SEEDS
    slots = SMOKE["video_slots"] if smoke else VIDEO_SLOTS
    fresh = list(normal) + list(video.values()) + ([*train_seeds, *moderate, *post] if smoke else [])
    if len(set(fresh)) != len(fresh):
        raise ValueError("New seeds must be distinct.")
    clash = set(fresh) & T.used_seeds(out)
    if clash:
        raise ValueError(f"Seeds already used elsewhere: {sorted(clash)}")
    groups = source["protocol"]["starts_per_seed"]
    budget = dict(source["budget"])
    if smoke:
        budget.update(train_envs=128, extra_epochs=2, minibatch=4096)
    every = policies(train_seeds)

    jobs = []
    for seed in train_seeds:
        policy = f"{NEW_ARM}_s{seed}"
        jobs.append(dict(name=f"train_{policy}", kind="train", arm=NEW_ARM, train_seed=seed, policy=policy))
        jobs.append(dict(name=f"post_{policy}", kind="post", arm=NEW_ARM, train_seed=seed, policy=policy))
    for condition in CONDITIONS:
        for policy in VIDEO_POLICIES[:1] if smoke else VIDEO_POLICIES:
            jobs.append(dict(name=f"video_{condition}_{policy}", kind="video", condition=condition, policy=policy,
                             seed=video[condition], groups=groups, slots=list(slots)))
    # Moderate: only the new policies; A, B, C and B0 are read from the step 2/3 run.
    for policy in ["F"] + [f"{NEW_ARM}_s{seed}" for seed in train_seeds]:
        jobs += [dict(name=f"moderate_{policy}_{seed}", kind="eval", condition="moderate", policy=policy, seed=seed,
                      groups=groups) for seed in moderate]
    normal_policies = (["F", "B0", f"reward_s{TRAIN_SEEDS[0]}"] + [f"{NEW_ARM}_s{seed}" for seed in train_seeds]
                       if smoke else every)
    for policy in normal_policies:
        jobs += [dict(name=f"normal_{policy}_{seed}", kind="eval", condition="normal", policy=policy, seed=seed,
                      groups=groups) for seed in normal]

    files = [HERE / name for name in FROZEN] + [HERE.parent / name for name in UPSTREAM]
    protocol = dict(
        profile="smoke" if smoke else "main",
        question="Q1: does the reward change alone (switch bank) raise final success? "
                 "Q2: does C still stop the book at the goal without the slow test? "
                 "Q3: how do Fix6 alone, B0 and the four retrained arms compare on the whole task with a moderate "
                 "perturbation and without any perturbation?",
        arms={"switch": "A: switch bank, reward b (step 2/3)", "terminal": "B: near-goal bank, reward b (step 2/3)",
              "reward": "C: near-goal bank, reward without the slow test (step 2/3)",
              NEW_ARM: "D: A's switch bank with C's reward (new; same training seeds, budget and code as A-C)"},
        conditions={"moderate": "the step 2/3 D0 evaluation (Fix6 from frame 2, Δv 8/10/12 m/s at frames 87/92/97, "
                                "8 headings; hand over at the unstable signal or at the stable wait step); A, B, C "
                                "and B0 episodes are reused, F and D are new on the same seeds",
                    "normal": "the same closed loop with the push force set to zero: Fix6 from frame 2 hands over "
                              "at the first stable wait step after frames 87-97 (or an unstable signal)"},
        primary="Q1: D - A final success in the moderate condition, paired by training seed",
        decision=f"effect if the two-level 95% bootstrap interval (training seeds paired, evaluation seeds shared) "
                 f"is above 0 and at least {T.MIN_IMPROVED_SEEDS} of {len(train_seeds)} training seeds improve; "
                 f"guard: mean pick drop <= {T.GUARD_PICK:.2f}, position drop <= {T.GUARD_POSITION:.2f}",
        secondary=["Q1: C - D (near-goal starts under the new reward) and the interaction (C - D) - (B - A)",
                   "Q3: C and D against B0 and against F in each condition (training seeds resampled, evaluation "
                   "seeds shared); same effect rule against the single B0 / F policy; floor and fall reported",
                   "post-grasp normal test bank success of D (A-C values from step 2/3)"],
        behaviour=f"Q2 on every evaluated episode from the trace: book speed and spin by finite differences of "
                  f"position and orientation over one control step; slow success = 10 consecutive goal steps that "
                  f"also have speed <= {SLOW_SPEED} m/s and spin <= {SLOW_SPIN} rad/s (B's old training test, descriptive); "
                  f"slow share = goal steps after the handoff that pass the slow test / goal steps after the handoff; "
                  f"median speed in the first success window; share of goal steps after the first success until the "
                  f"end of the episode. New runs also log the simulator velocity to check the finite differences. "
                  f"Pass if C's median success-window speed is <= {SLOW_SPEED} m/s and the 95% interval of C - B slow "
                  f"share is above -{SLOW_SHARE_MARGIN:.2f} (not less still than B). Camera clips of {VIDEO_POLICIES[0]} (fixed before any result) and B0 in "
                  f"both conditions on slots {list(slots)}.",
        moderate_seeds=list(moderate), normal_seeds=list(normal), train_seeds=list(train_seeds), post_seeds=list(post),
        video_seeds=dict(video), starts_per_seed=groups, bootstrap_draws=T.BOOTSTRAP_DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED, slow_speed=SLOW_SPEED, slow_spin=SLOW_SPIN)
    return dict(profile=protocol["profile"], protocol=protocol, jobs=jobs, policies=every,
                inputs={str(path.relative_to(REPO)): checksum(path) for path in files}, budget=budget,
                source=dict(path=str(SOURCE), manifest_sha256=checksum(SOURCE / "manifest.json"),
                            bank=banks["switch"]),
                **{key: source[key] for key in ("banks", "b0", "checkpoints", "checkpoint_sha256", "design",
                                                "geometry", "env_sha256", "train_seed", "rng_offset",
                                                "matching_limits")})


def freeze(out, plan):
    T.freeze(out, plan)


def prepare_training(out, plan, job):
    """A one-arm terminal A/B folder for ts_train.py: A's switch bank and C's reward."""
    folder = train_dir(out, job["policy"])
    folder.mkdir(parents=True, exist_ok=True)
    info = plan["source"]["bank"]
    source = SOURCE / info["file"]
    if checksum(source) != info["sha256"]:
        raise ValueError("The step 2/3 switch bank changed.")
    geometry = json.loads((T.R.TERMINAL_AB / "capture_train.json").read_text())["geometry"]
    for split, bank_path, meta in (("train", source, dict(sha256=info["sha256"], seeds=info["seeds"])),
                                   ("test", plan["banks"]["test"]["path"], plan["banks"]["test"])):
        target = folder / f"capture_{split}.npz"
        if not target.is_file() or checksum(target) != meta["sha256"]:
            shutil.copyfile(bank_path, target)
        atomic_json(folder / f"capture_{split}.json",
                    dict(sha256=meta["sha256"], seeds=meta["seeds"], geometry=geometry, path=str(target)))
    manifest = dict(profile=plan["profile"], train_seed=job["train_seed"], reward=ARM_REWARD[job["arm"]],
                    late_max=T.LATE_MAX, **plan["budget"], jobs=[
                        dict(name="train_terminal", kind="train", arm="terminal"),
                        dict(name="eval_terminal_post", kind="evaluate", arm="terminal", condition="post_grasp",
                             seeds=plan["protocol"]["post_seeds"])])
    if plan["profile"] == "main":
        # D must differ from A (same seed, step 2/3) only in the reward.
        reference = json.loads((train_dir(out, f"switch_s{job['train_seed']}") / "manifest.json").read_text())
        strip = lambda value: {k: v for k, v in value.items() if k != "reward"}
        if strip(reference) != strip(manifest) or reference["reward"] != "b":
            raise ValueError("D's training settings differ from A's in more than the reward.")
    path = folder / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Training settings changed in {folder}.")
    atomic_json(path, manifest)
    return folder
