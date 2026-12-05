"""Same-state branching: restore each restart candidate in K env slots and roll the current B out from it.

CPU side (called by tb_run.py): prepare() pools the collection states of one lineage, labels them and writes
chunk banks; finish() turns the chunk receipts into m, p = m/K and u = p(1-p) per candidate.
GPU side (subprocess): tb_branch.py <out> <job name> <chunk> runs one chunk in the terminal A/B test task.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import tb_config as C
import core
from core import SNAPSHOT_KEYS, atomic_npz

CANDIDATE_KEYS = ("root", "book", "dof_pos", "dof_vel", "obs", "history", "frame")
META_KEYS = ("step", "distance", "direction_deg", "book_speed", "book_spin", "root_z")
LABELS = ("direction_fail", "hold_fail", "success_e1")


def folder(out, job):
    return out / job["name"]


def read_states(out, job):
    receipt = json.loads(C.receipt_path(out, job).read_text())
    path = out / receipt["states"]
    if C.checksum(path) != receipt["states_sha256"]:
        raise ValueError(f"{path} changed.")
    with np.load(path, allow_pickle=False) as data:
        states = {key: data[key] for key in data.files}
    return receipt, states


def push_end(row):
    """score_rows drops impulse_end_step; the push lasts PUSH_STEPS steps from impulse_step."""
    from timing_protocol import PUSH_STEPS
    return None if row["impulse_step"] is None else row["impulse_step"] + PUSH_STEPS


def episodes(out, plan, lineage):
    """All collection episodes of one lineage with their E1/E2 states (if any) and outcome."""
    result = []
    for job in plan["jobs"]:
        if job["kind"] != "collect" or job["lineage"] != lineage:
            continue
        receipt, states = read_states(out, job)
        index = {stage: {int(e): i for i, e in enumerate(states[f"{stage}_env_id"])} for stage in ("e1", "e2")}
        for row in receipt["rows"]:
            item = dict(seed=job["seed"], env=row["env"], success=bool(row["terminal_success"]),
                        handoff=row["handoff_step"] is not None, push_end=push_end(row))
            for stage in ("e1", "e2"):
                i = index[stage].get(row["env"])
                item[stage] = None if i is None else (job["name"], i)
                if i is not None:
                    step = int(states[f"{stage}_meta_step"][i])
                    item[f"{stage}_step"] = step
                    item[f"{stage}_frame"] = int(states[f"{stage}_frame"][i])
            result.append(item)
    return result


def eligible(item, stage):
    if item[stage] is None:
        return False
    after_push = item["push_end"] is None or item[f"{stage}_step"] >= item["push_end"]
    return after_push and core.START_MIN <= item[f"{stage}_frame"] <= C.LATE_MAX


def label(item):
    """Failure stage of one episode and the state that represents it (None if not a candidate)."""
    if item["success"]:
        return ("success_e1", "e1") if eligible(item, "e1") else (None, None)
    if eligible(item, "e2"):
        return "hold_fail", "e2"
    if item["e2"] is None and eligible(item, "e1"):
        return "direction_fail", "e1"
    return None, None


def stage_rates(items):
    """Collection failure rates per stage: direction = no E2 among E1 episodes, hold = no success among E2."""
    e1 = [i for i in items if i["e1"] is not None]
    e2 = [i for i in items if i["e2"] is not None]
    direction = sum(not i["success"] and i["e2"] is None for i in e1)
    hold = sum(not i["success"] for i in e2)
    return dict(episodes=len(items), handoff=sum(i["handoff"] for i in items), e1=len(e1), e2=len(e2),
                success=sum(i["success"] for i in items), direction_fail=direction, hold_fail=hold,
                direction_rate=direction / len(e1) if e1 else 0.0, hold_rate=hold / len(e2) if e2 else 0.0)


def gather(out, plan, lineage, rng):
    """Candidate pool of one lineage: every failure candidate plus a calibration sample of successful E1 states."""
    items = episodes(out, plan, lineage)
    cache, pool, labels = {}, [], []
    for item in items:
        name, stage = label(item)
        if name is None:
            continue
        pool.append((item, stage))
        labels.append(name)
    labels = np.array(labels)
    success = np.flatnonzero(labels == "success_e1")
    calibration = min(C.CALIBRATION_SUCCESS, len(success))
    keep = np.sort(np.concatenate([np.flatnonzero(labels != "success_e1"),
                                   rng.choice(success, calibration, replace=False)]).astype(int))
    data = {key: [] for key in CANDIDATE_KEYS + tuple(f"meta_{k}" for k in META_KEYS)}
    meta = dict(label=[], source_seed=[], source_env=[], remaining=[], stage=[])
    for i in keep:
        item, stage = pool[i]
        name, index = item[stage]
        if name not in cache:
            cache[name] = read_states(out, next(j for j in plan["jobs"] if j["name"] == name))[1]
        states = cache[name]
        for key in data:
            data[key].append(states[f"{stage}_{key}"][index])
        meta["label"].append(LABELS.index(labels[i]))
        meta["stage"].append(1 if stage == "e1" else 2)
        meta["source_seed"].append(item["seed"])
        meta["source_env"].append(item["env"])
        meta["remaining"].append(core.FULL_HORIZON - 1 - item[f"{stage}_step"])
    arrays = {key: np.stack(values) if values else np.zeros(0) for key, values in data.items()}
    arrays.update({key: np.asarray(values, dtype=np.int64) for key, values in meta.items()})
    arrays["frame"] = arrays["frame"].astype(np.int64)
    return arrays, stage_rates(items), items


def chunk_bank(candidates, ids, k):
    """K copies of each candidate; (seed, env_id) = (candidate index, copy) keeps the bank keys unique."""
    rows = np.repeat(ids, k)
    bank = {key: candidates[key][rows] for key in ("root", "book", "dof_pos", "dof_vel", "obs", "history", "frame")}
    bank.update(seed=rows.astype(np.int64), env_id=np.tile(np.arange(k), len(ids)).astype(np.int64))
    return bank


def prepare(out, plan, job):
    """Write the candidate file and chunk banks of one branch job (idempotent)."""
    path = folder(out, job)
    path.mkdir(exist_ok=True)
    info_path = path / "chunks.json"
    if info_path.is_file():
        return json.loads(info_path.read_text())
    k = plan["protocol"]["k"]
    if job["mode"] == "det":
        source = json.loads((out / f"branch_{job['lineage']}" / "chunks.json").read_text())
        with np.load(out / f"branch_{job['lineage']}" / source["candidates"], allow_pickle=False) as data:
            candidates = {key: data[key] for key in data.files}
        failures = np.flatnonzero(candidates["label"] != LABELS.index("success_e1"))[:C.DET_CHECK]
        candidates = {key: value[failures] for key, value in candidates.items()}
        rates = source["rates"]
    else:
        rng = np.random.default_rng(job["seed"])
        candidates, rates, _ = gather(out, plan, job["lineage"], rng)
    atomic_npz(path / "candidates.npz", candidates)
    per_chunk = C.BRANCH_CHUNK // k
    ids = np.arange(len(candidates["frame"]))
    chunks = []
    for i, start in enumerate(range(0, len(ids), per_chunk)):
        bank = chunk_bank(candidates, ids[start:start + per_chunk], k)
        file = path / f"chunk_{i:02}.npz"
        atomic_npz(file, bank)
        previous, core.START_MAX = core.START_MAX, C.LATE_MAX
        try:
            core.load_bank(file)
        finally:
            core.START_MAX = previous
        chunks.append(dict(index=i, file=file.name, sha256=C.checksum(file), envs=int(len(bank["frame"]))))
    info = dict(candidates="candidates.npz", candidates_sha256=C.checksum(path / "candidates.npz"),
                count=int(len(ids)), chunks=chunks, rates=rates,
                labels={name: int((candidates["label"] == i).sum()) for i, name in enumerate(LABELS)})
    C.atomic_json(info_path, info)
    return info


def chunk_receipt(out, job, index):
    return folder(out, job) / f"chunk_{index:02}.json"


def finish(out, plan, job):
    path = folder(out, job)
    info = json.loads((path / "chunks.json").read_text())
    k = plan["protocol"]["k"]
    with np.load(path / info["candidates"], allow_pickle=False) as data:
        candidates = {key: data[key] for key in data.files}
    m = np.full(info["count"], -1, dtype=np.int64)
    restore, steps = [], 0
    for chunk in info["chunks"]:
        receipt = json.loads(chunk_receipt(out, job, chunk["index"]).read_text())
        success = np.asarray(receipt["success"], dtype=bool).reshape(-1, k)
        ids = np.asarray(receipt["candidates"])
        m[ids] = success.sum(axis=1)
        restore.append(receipt["restore_error"])
        steps += receipt["env_steps"]
    if (m < 0).any():
        raise RuntimeError("A branch chunk is missing.")
    p = m / k
    result = dict(job=job, count=info["count"], m=m.tolist(), p=p.tolist(), u=(p * (1 - p)).tolist(),
                  label=candidates["label"].tolist(), stage=candidates["stage"].tolist(),
                  remaining=candidates["remaining"].tolist(), rates=info["rates"], labels=info["labels"],
                  env_steps=steps, max_restore_error=max(max(r.values()) for r in restore) if restore else None,
                  candidates_sha256=info["candidates_sha256"])
    C.atomic_json(C.receipt_path(out, job), result)


def run_chunk(out, plan, job, index):
    """GPU: one chunk of K-copy restores in the terminal A/B test task, policy = the lineage's current B."""
    core.START_MAX = C.LATE_MAX
    sys.path.insert(0, str(C.HERE.parent / "terminal_ab"))
    import worker
    from simulation import end_streak, goal_masks
    path = folder(out, job)
    info = json.loads((path / "chunks.json").read_text())
    chunk = info["chunks"][index]
    bank = path / chunk["file"]
    if C.checksum(bank) != chunk["sha256"]:
        raise ValueError(f"{bank} changed.")
    with np.load(path / info["candidates"], allow_pickle=False) as data:
        remaining = data["remaining"]
    with np.load(bank, allow_pickle=False) as data:
        rows = data["seed"]
    checkpoint = C.policy_checkpoint(out, job["policy"])
    geometry = json.loads((C.TS.R.TERMINAL_AB / "capture_train.json").read_text())["geometry"]
    it = worker.L.load("fix-6")
    worker.install_task(it)
    stub = dict(name=f"chunk_{index:02}")
    cfg = worker.make_env_config(path, stub, dict(train_seed=job["seed"]), it, bank, geometry, weight=0.0)
    horizon = plan["protocol"]["branch_horizon"]
    env = worker.RO.Env("fix-6", chunk["envs"], mode=job["mode"], horizon=horizon, start_frame=2, seed=job["seed"],
                        first_checkpoint=checkpoint, overrides=dict(task=worker.TASK_NAME, cfg_env=str(cfg)))
    trace, _ = env.rollout(checkpoint, job["seed"] + index, perturb=False)
    restored = env.task._last_restore
    if not restored:
        raise RuntimeError("The branch rollout did not restore its candidate states.")
    valid = np.logical_and.accumulate(trace["alive"] & (trace["obj"][..., 2] >= 0.15), axis=0)
    functional, _, _ = goal_masks(trace["obj"], trace["obj_rot"], trace["wrist_d"], valid, geometry)
    windows = np.minimum(horizon, remaining[rows])
    success = np.array([bool(end_streak(functional[:w, e:e + 1], core.HOLD_STEPS)[0])
                        for e, w in enumerate(windows)])
    alive_end = valid[-1]
    C.atomic_json(chunk_receipt(out, job, index), dict(
        chunk=index, candidates=sorted(set(int(r) for r in rows)), success=success.tolist(),
        alive_end=alive_end.tolist(), restore_error=restored, env_steps=int(chunk["envs"] * horizon),
        scored_steps=int(windows.sum()),
        policy=checkpoint, mode=job["mode"]))
    print(f"[branch] {job['name']} chunk {index}: {success.sum()}/{len(success)} branch successes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    parser.add_argument("chunk", type=int)
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    run_chunk(args.out, plan, job, args.chunk)


if __name__ == "__main__":
    main()
