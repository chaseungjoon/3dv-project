"""Freeze the B retraining comparison: start states change, reward and PPO budget stay fixed."""
import glob
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery_switching"))
from confirm_config import REPO, atomic_json, checksum  # noqa: E402
sys.path.insert(0, str(HERE.parent / "terminal_ab"))


RUNS = REPO / "experiments/runs"
DEFAULT_OUT = RUNS / "fix6_recovery_retrain/v1"
CONFIRM = RUNS / "fix6_recovery_switching/stage2_confirm_v1/main"
TERMINAL_AB = RUNS / "fix6_terminal_ab/terminal_ab_20261130_031138_560836"
TERMINAL_WORKER = HERE.parent / "terminal_ab/worker.py"

ARMS = ("control", "noise", "real")
ARM_NAMES = {"control": "대조", "noise": "속도 잡음", "real": "실제 전환", "F": "Fix6 유지", "B0": "기존 B"}
TRAIN_SEEDS = (51001, 51002, 51003, 51004)
# The first two seeds carry the original verdict; 51003 and 51004 were added after it.
PREREG_TRAIN_SEEDS = (51001, 51002)
CAPTURE_SEEDS = tuple(range(74001, 74041))
EVAL_SEEDS = tuple(range(75001, 75025))
SMOKE_CAPTURE, SMOKE_EVAL = (74900,), (75900,)
POST_SEEDS = (42011, 42012, 42013, 42014)
SELECT_SEED = 76001
NOISE_SEED = 76002
NOISE_ENV_OFFSET = 1_000_000
ORIGIN = {"base": 0, "real": 1, "noise": 2}
# Root linear/angular, book linear/angular and joint velocities receive the variance-matched noise.
VELOCITY_FIELDS = (("root", slice(7, 13)), ("book", slice(7, 13)), ("dof_vel", slice(None)))
FROZEN = ("retrain_config.py", "retrain_bank.py", "retrain_sim.py")
TERMINAL_FILES = ("core.py", "task.py", "worker.py")
POST_GUARD = 0.05
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10_000, 76003


def used_seeds():
    """Seeds named in every earlier manifest. The retraining output itself is excluded."""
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

    own = str(DEFAULT_OUT.parent)
    for path in glob.glob(str(REPO / "experiments/runs*/**/manifest.json"), recursive=True):
        if not path.startswith(own):
            try:
                walk(json.loads(Path(path).read_text()))
            except (OSError, ValueError):
                continue
    return seeds


def build_plan(smoke):
    confirm = json.loads((CONFIRM / "manifest.json").read_text())
    terminal = json.loads((TERMINAL_AB / "manifest.json").read_text())
    if confirm["profile"] != "confirm" or terminal["profile"] != "main":
        raise ValueError("Use the completed stage-2 confirmation and the main terminal A/B run.")
    for name, path in confirm["checkpoints"].items():
        if checksum(path) != confirm["checkpoint_sha256"][name]:
            raise ValueError(f"The {name} checkpoint changed.")
    if terminal["checkpoint"] != confirm["checkpoints"]["fix6"]:
        raise ValueError("B and the evaluation source must start from the same Fix6 checkpoint.")
    banks = {}
    for split in ("train", "test"):
        meta = json.loads((TERMINAL_AB / f"capture_{split}.json").read_text())
        path = TERMINAL_AB / f"capture_{split}.npz"
        if checksum(path) != meta["sha256"]:
            raise ValueError(f"The terminal A/B {split} bank changed.")
        banks[split] = dict(path=str(path), sha256=meta["sha256"], seeds=meta["seeds"], count=meta["count"])

    capture, evaluation = (SMOKE_CAPTURE, SMOKE_EVAL) if smoke else (CAPTURE_SEEDS, EVAL_SEEDS)
    taken = used_seeds() | set(banks["train"]["seeds"]) | set(banks["test"]["seeds"]) | set(POST_SEEDS)
    if set(capture) & set(evaluation) or (set(capture) | set(evaluation)) & taken:
        raise ValueError("Capture and evaluation seeds must be new and disjoint.")
    train_seeds = TRAIN_SEEDS[:1] if smoke else TRAIN_SEEDS
    groups = len(confirm["design"]["recipes"]) * len(confirm["design"]["headings"])
    budget = dict(train_envs=128, extra_epochs=2) if smoke else {
        key: terminal[key] for key in ("train_envs", "extra_epochs")}
    budget.update(minibatch=min(16384, budget["train_envs"] * 32), reward_weight=terminal["reward_weight"],
                  checkpoint=terminal["checkpoint"], source_epoch=terminal["source_epoch"])
    if not smoke and budget["minibatch"] != terminal["minibatch"]:
        raise ValueError("The PPO minibatch differs from B.")

    jobs = [dict(name=f"capture_{seed}", kind="capture", seed=seed, groups=groups) for seed in capture]
    jobs.append(dict(name="banks", kind="bank"))
    policies = ["F", "B0"] + [f"{arm}_s{seed}" for seed in train_seeds for arm in ARMS]
    for policy in policies[:2]:
        jobs += [dict(name=f"d0_{policy}_{seed}", kind="d0", policy=policy, seed=seed, groups=groups)
                 for seed in evaluation]
    for seed in train_seeds:
        for arm in ARMS:
            policy = f"{arm}_s{seed}"
            jobs.append(dict(name=f"train_{policy}", kind="train", arm=arm, train_seed=seed, policy=policy))
            jobs.append(dict(name=f"post_{policy}", kind="post", arm=arm, train_seed=seed, policy=policy))
            jobs += [dict(name=f"d0_{policy}_{s}", kind="d0", policy=policy, seed=s, groups=groups)
                     for s in evaluation]

    files = [HERE / name for name in FROZEN] + [HERE.parent / "terminal_ab" / name for name in TERMINAL_FILES]
    inputs = {**confirm["inputs"], **{str(path.relative_to(REPO)): checksum(path) for path in files}}
    size = 8 if smoke else banks["train"]["count"]
    protocol = dict(
        profile="smoke" if smoke else "main",
        question="Does B trained from real D0 switch states handle the immediate-switch system better?",
        arms={"control": "B training states", "noise": "B states + the same states with variance-matched "
              "velocity noise (50:50)", "real": "B states + real D0 switch states from new Fix6 rollouts (50:50)"},
        fixed="Fix6 epoch 3000 start, B reward weight 0.60, PPO epochs/envs/horizon/minibatch",
        base_states=size, new_states=size,
        capture_rule="new capture seeds in order until enough signal-first D0 switch states; "
                     "select at random with SELECT_SEED",
        noise_rule="per-dimension std = sqrt(max(var_real - var_base, 0)) over root/book/joint velocities; "
                   "positions, saved observation and history are unchanged",
        evaluation="closed-loop Fix6 with the stage-2 perturbation design; each slot hands to the policy at "
                   "its own D0 step (signal, else stable wait)",
        primary="real minus control, all-start position reached, mean of training seeds",
        position_rule="some step with the book held (wrist <= 0.30 m, book >= desk_top + 0.05 m), the episode "
                      "still valid (alive and book >= 0.15 m so far) and the book within 0.10 m of the endpoint; "
                      "orientation is ignored",
        secondary=["noise minus control", "real minus noise", "strict final success (10-step hold within "
                   "0.10 m and 30 deg)", "by decision kind", "floor contact", "grip loss"],
        guard=f"post-grasp held-out position-reached drop versus control at most {POST_GUARD:.2f}",
        decision="effect if the primary 95% eval-seed bootstrap interval is above 0, every training "
                 "seed is positive and the guard holds",
        amendment="2026-12-01: primary and guard changed from strict final success to position reached. "
                  "control_s51001 matched B0's training (same bank, seed, reward, code) but scored 0.1% vs 34.7% "
                  "strict post-grasp success; its median final book angle was 38 deg vs 29.5 deg for B0, at the "
                  "30 deg limit. Changed after F, B0 and control_s51001 results only, before any noise or real "
                  "result.",
        extension="2026-12-01: training seeds 51003 and 51004 added to every arm after the 2-seed verdict "
                  "(real - control +11.1%p; per seed +1.0 and +21.1%p; control varied 49.1% vs 29.9%). "
                  "The 2-seed verdict stays as reported. The 4-seed result uses the same metric, guard and "
                  "decision rule over all four seeds; a bootstrap over training and evaluation seeds is "
                  "reported as a secondary interval.",
        preregistered_train_seeds=[seed for seed in PREREG_TRAIN_SEEDS if seed in train_seeds],
        capture_seeds=list(capture), eval_seeds=list(evaluation), train_seeds=list(train_seeds),
        post_seeds=list(POST_SEEDS[:1] if smoke else POST_SEEDS), starts_per_seed=groups,
        bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED)
    return dict(profile=protocol["profile"], protocol=protocol, jobs=jobs, policies=policies, inputs=inputs,
                budget=budget, banks=banks,
                b0=dict(path=confirm["checkpoints"]["terminal"], sha256=confirm["checkpoint_sha256"]["terminal"]),
                **{key: confirm[key] for key in ("checkpoints", "checkpoint_sha256", "design", "geometry",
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


def policy_checkpoint(out, plan, policy):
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
