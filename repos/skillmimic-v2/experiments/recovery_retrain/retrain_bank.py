"""Build the three frozen training banks on CPU from the B bank and the captured D0 switch states."""
import json
import shutil

import numpy as np

import retrain_config as C
from core import SNAPSHOT_KEYS, atomic_npz, load_bank


def captured(out, plan, need):
    """Use completed capture seeds in their frozen order until enough switch states exist."""
    pieces, used = [], []
    for job in plan["jobs"]:
        if job["kind"] != "capture":
            continue
        if sum(len(piece["frame"]) for piece in pieces) >= need:
            break
        path = C.receipt_path(out, job)
        if not path.is_file():
            return None, used
        meta = json.loads(path.read_text())
        npz = out / meta["file"]
        if C.checksum(npz) != meta["sha256"]:
            raise ValueError(f"Capture changed: {npz}")
        with np.load(npz, allow_pickle=False) as data:
            pieces.append({key: data[key] for key in data.files})
        used.append(job["seed"])
    total = sum(len(piece["frame"]) for piece in pieces)
    if total < need:
        raise RuntimeError(f"All capture seeds give {total} switch states; {need} are needed.")
    return {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}, used


def needed_captures(out, plan):
    """Return the next capture job to run, or None once the frozen rule is satisfied."""
    need = plan["protocol"]["new_states"]
    total = 0
    for job in plan["jobs"]:
        if job["kind"] != "capture":
            continue
        if total >= need:
            return None
        path = C.receipt_path(out, job)
        if not path.is_file():
            return job
        total += json.loads(path.read_text())["states"]
    return None


def velocity(bank):
    return np.concatenate([bank[key][:, part] for key, part in C.VELOCITY_FIELDS], axis=1)


def with_velocity(bank, values):
    result = {key: value.copy() for key, value in bank.items()}
    start = 0
    for key, part in C.VELOCITY_FIELDS:
        width = result[key][:, part].shape[1]
        result[key][:, part] = values[:, start:start + width]
        start += width
    return result


def combine(*banks):
    return {key: np.concatenate([bank[key] for bank in banks]) for key in banks[0]}


def build(out, plan):
    size = plan["protocol"]["new_states"]
    source = load_bank(plan["banks"]["train"]["path"])
    rng = np.random.default_rng(C.SELECT_SEED)
    base_rows = np.sort(rng.permutation(len(source["frame"]))[:plan["protocol"]["base_states"]])
    base = {key: source[key][base_rows] for key in SNAPSHOT_KEYS}
    base["origin"] = np.full(len(base_rows), C.ORIGIN["base"], dtype=np.int64)

    states, seeds = captured(out, plan, size)
    rows = np.sort(rng.choice(len(states["frame"]), size=size, replace=False))
    real = {key: states[key][rows] for key in SNAPSHOT_KEYS}
    real["origin"] = np.full(size, C.ORIGIN["real"], dtype=np.int64)

    base_v, real_v = velocity(base), velocity(real)
    std = np.sqrt(np.maximum(real_v.var(axis=0) - base_v.var(axis=0), 0))
    noise_rng = np.random.default_rng(C.NOISE_SEED)
    noisy = with_velocity(base, base_v + noise_rng.standard_normal(base_v.shape) * std)
    noisy["env_id"] = noisy["env_id"] + C.NOISE_ENV_OFFSET
    noisy["origin"] = np.full(len(base_rows), C.ORIGIN["noise"], dtype=np.int64)

    folder = out / "banks"
    folder.mkdir(exist_ok=True)
    banks = dict(control=base, noise=combine(base, noisy), real=combine(base, real))
    summary = dict(capture_seeds=seeds, captured_states=int(len(states["frame"])), selected_real=int(size),
                   base_rows=base_rows.tolist(), real_rows=[[int(s), int(e)] for s, e in
                                                           zip(real["seed"], real["env_id"])],
                   noise_std_mean=dict(), banks={})
    start = 0
    for key, part in C.VELOCITY_FIELDS:
        width = base[key][:, part].shape[1]
        summary["noise_std_mean"][key] = float(std[start:start + width].mean())
        start += width
    summary["velocity_rms"] = {name: float(np.sqrt((v ** 2).sum(axis=1)).mean()) for name, v in
                               (("base", base_v), ("real", real_v), ("noise", velocity(noisy)))}
    summary["real_frames"] = [int(real["frame"].min()), int(real["frame"].max())]
    for arm, bank in banks.items():
        path = folder / f"{arm}.npz"
        atomic_npz(path, bank)
        load_bank(path)
        summary["banks"][arm] = dict(file=str(path.relative_to(out)), sha256=C.checksum(path),
                                     count=int(len(bank["frame"])),
                                     origins={k: int((bank["origin"] == v).sum()) for k, v in C.ORIGIN.items()},
                                     seeds=sorted(int(s) for s in np.unique(bank["seed"])))
    C.atomic_json(out / "banks.json", dict(job=dict(name="banks", kind="bank"), **summary))


def prepare_training(out, plan, job):
    """Write a one-arm terminal A/B folder so that its unchanged worker trains and evaluates the arm."""
    folder = C.train_dir(out, job["policy"])
    folder.mkdir(parents=True, exist_ok=True)
    banks = json.loads((out / "banks.json").read_text())["banks"]
    info = banks[job["arm"]]
    source = out / info["file"]
    if C.checksum(source) != info["sha256"]:
        raise ValueError(f"The {job['arm']} bank changed.")
    geometry = json.loads((C.TERMINAL_AB / "capture_train.json").read_text())["geometry"]
    for split, bank_path, meta in (("train", source, dict(sha256=info["sha256"], seeds=info["seeds"])),
                                   ("test", plan["banks"]["test"]["path"], plan["banks"]["test"])):
        target = folder / f"capture_{split}.npz"
        if not target.is_file() or C.checksum(target) != meta["sha256"]:
            shutil.copyfile(bank_path, target)
        C.atomic_json(folder / f"capture_{split}.json",
                      dict(sha256=meta["sha256"], seeds=meta["seeds"], geometry=geometry, path=str(target)))
    budget = plan["budget"]
    manifest = dict(profile=plan["profile"], train_seed=job["train_seed"], **budget, jobs=[
        dict(name="train_terminal", kind="train", arm="terminal"),
        dict(name="eval_terminal_post", kind="evaluate", arm="terminal", condition="post_grasp",
             seeds=plan["protocol"]["post_seeds"])])
    path = folder / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Training settings changed in {folder}.")
    C.atomic_json(path, manifest)
    return folder
