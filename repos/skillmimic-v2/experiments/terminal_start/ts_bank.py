"""Build the two frozen training banks on CPU and write one terminal A/B folder per trained policy."""
import json
import shutil

import numpy as np

import ts_config as C
import core
from core import SNAPSHOT_KEYS, atomic_npz


def load_late(path):
    """core.load_bank with the late-frame limit used by every training process of this experiment."""
    previous, core.START_MAX = core.START_MAX, C.LATE_MAX
    try:
        return core.load_bank(path)
    finally:
        core.START_MAX = previous


def read(path, sha256):
    if C.checksum(path) != sha256:
        raise ValueError(f"{path} changed.")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def captured(out, plan):
    pieces, names = [], []
    for job in plan["jobs"]:
        if job["kind"] != "capture":
            continue
        meta = json.loads(C.receipt_path(out, job).read_text())
        pieces.append(read(out / meta["file"], meta["sha256"]))
        names.append(job["policy"])
    policy = np.concatenate([np.full(len(piece["frame"]), i, dtype=np.int64) for i, piece in enumerate(pieces)])
    pool = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    pool["capture_policy"] = policy
    return pool, names


def take(bank, rows, origin):
    part = {key: bank[key][rows] for key in SNAPSHOT_KEYS}
    part["origin"] = np.full(len(rows), C.ORIGIN[origin], dtype=np.int64)
    return part


def combine(*banks):
    return {key: np.concatenate([bank[key] for bank in banks]) for key in banks[0]}


def build(out, plan):
    sizes = plan["protocol"]["sizes"]
    source = {arm: read(C.RETRAIN / info["file"], info["sha256"]) for arm, info in plan["retrain"]["banks"].items()}
    real = source["real"]
    base_rows = np.flatnonzero(real["origin"] == C.ORIGIN["base"])
    real_rows = np.flatnonzero(real["origin"] == C.ORIGIN["real"])
    rng = np.random.default_rng(C.SELECT_SEED)
    if plan["profile"] == "smoke":
        base_rows = np.sort(rng.choice(base_rows, sizes["base"], replace=False))
        real_rows = np.sort(rng.choice(real_rows, sizes["switch"], replace=False))
    if len(base_rows) != sizes["base"] or len(real_rows) != sizes["switch"]:
        raise ValueError("The retraining real bank does not have the frozen sizes.")
    if plan["profile"] != "smoke":
        control = source["control"]
        if any(not np.array_equal(control[key], real[key][base_rows]) for key in SNAPSHOT_KEYS):
            raise ValueError("The base half of the real bank differs from the control bank.")
    pool, names = captured(out, plan)
    if len(pool["frame"]) < sizes["terminal"]:
        raise RuntimeError(f"Only {len(pool['frame'])} near-goal states; {sizes['terminal']} are needed. "
                           "Redesign both arms with a smaller equal size before training.")
    kept_real = np.sort(rng.choice(real_rows, sizes["real_in_terminal"], replace=False))
    near = np.sort(rng.choice(len(pool["frame"]), sizes["terminal"], replace=False))

    base, switch = take(real, base_rows, "base"), take(real, real_rows, "real")
    banks = dict(switch=combine(base, switch),
                 terminal=combine(base, take(real, kept_real, "real"), take(pool, near, "terminal")))
    folder = out / "banks"
    folder.mkdir(exist_ok=True)
    quantile = lambda values: [float(q) for q in np.percentile(values, (10, 50, 90))]
    summary = dict(job=dict(name="banks", kind="bank"), pool=int(len(pool["frame"])),
                   pool_by_policy={name: int((pool["capture_policy"] == i).sum()) for i, name in enumerate(names)},
                   selected_by_policy={name: int((pool["capture_policy"][near] == i).sum())
                                       for i, name in enumerate(names)},
                   kept_real_rows=kept_real.tolist(), near_rows=near.tolist(), banks={},
                   near_goal={key: quantile(pool[f"meta_{key}"][near]) for key in
                              ("distance", "direction_deg", "book_speed", "book_spin", "step")},
                   near_goal_inside_position=float((pool["meta_distance"][near] <= 0.10).mean()),
                   near_goal_late_frame=float((pool["frame"][near] == C.LATE_MAX).mean()),
                   frames={arm: [int(bank["frame"].min()), int(bank["frame"].max())] for arm, bank in banks.items()})
    for arm, bank in banks.items():
        path = folder / f"{arm}.npz"
        atomic_npz(path, bank)
        load_late(path)
        summary["banks"][arm] = dict(file=str(path.relative_to(out)), sha256=C.checksum(path),
                                     count=int(len(bank["frame"])),
                                     origins={k: int((bank["origin"] == v).sum()) for k, v in C.ORIGIN.items()},
                                     seeds=sorted(int(s) for s in np.unique(bank["seed"])))
    counts = {arm: info["count"] for arm, info in summary["banks"].items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"The arms must have the same number of start states: {counts}")
    C.atomic_json(out / "banks.json", summary)


def prepare_training(out, plan, job):
    """Write a one-arm terminal A/B folder for the unchanged worker; ts_train.py reads the reward choice."""
    folder = C.train_dir(out, job["policy"])
    folder.mkdir(parents=True, exist_ok=True)
    info = json.loads((out / "banks.json").read_text())["banks"][C.ARM_BANK[job["arm"]]]
    source = out / info["file"]
    if C.checksum(source) != info["sha256"]:
        raise ValueError(f"The {job['arm']} bank changed.")
    geometry = json.loads((C.R.TERMINAL_AB / "capture_train.json").read_text())["geometry"]
    for split, bank_path, meta in (("train", source, dict(sha256=info["sha256"], seeds=info["seeds"])),
                                   ("test", plan["banks"]["test"]["path"], plan["banks"]["test"])):
        target = folder / f"capture_{split}.npz"
        if not target.is_file() or C.checksum(target) != meta["sha256"]:
            shutil.copyfile(bank_path, target)
        C.atomic_json(folder / f"capture_{split}.json",
                      dict(sha256=meta["sha256"], seeds=meta["seeds"], geometry=geometry, path=str(target)))
    manifest = dict(profile=plan["profile"], train_seed=job["train_seed"], reward=C.ARM_REWARD[job["arm"]],
                    late_max=C.LATE_MAX, **plan["budget"], jobs=[
                        dict(name="train_terminal", kind="train", arm="terminal"),
                        dict(name="eval_terminal_post", kind="evaluate", arm="terminal", condition="post_grasp",
                             seeds=plan["protocol"]["post_seeds"])])
    path = folder / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Training settings changed in {folder}.")
    C.atomic_json(path, manifest)
    return folder
