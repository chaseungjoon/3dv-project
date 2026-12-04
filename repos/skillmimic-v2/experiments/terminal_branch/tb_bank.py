"""CPU: experiment-0 bank, branching gate, the six experiment-1 banks per lineage, and one training folder per
policy for the unchanged terminal A/B worker."""
import json
import shutil

import numpy as np

import tb_config as C
import tb_branch as B
import core
from core import SNAPSHOT_KEYS, atomic_npz


def read(path, sha256):
    if C.checksum(path) != sha256:
        raise ValueError(f"{path} changed.")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_late(path):
    previous, core.START_MAX = core.START_MAX, C.LATE_MAX
    try:
        return core.load_bank(path)
    finally:
        core.START_MAX = previous


def ts_bank(plan, arm):
    info = plan["terminal_start"]["banks"][arm]
    return read(C.TS_OUT / info["file"], info["sha256"])


def aprime_bank(out, plan):
    """Experiment 0: terminal_start A's switch bank (in smoke, 4 base + 4 switch rows of it)."""
    path = out / "banks" / "aprime.npz"
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True)
    bank = ts_bank(plan, "switch")
    if plan["profile"] == "smoke":
        rng = np.random.default_rng(C.SELECT_SEED)
        rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(bank["origin"] == C.ORIGIN[o]), 4, replace=False)
                                       for o in ("base", "real")]))
        bank = {key: value[rows] for key, value in bank.items()}
        atomic_npz(path, bank)
    else:
        shutil.copyfile(C.TS_OUT / plan["terminal_start"]["banks"]["switch"]["file"], path)
    load_late(path)
    return path


def common_rows(plan):
    """Post-grasp base rows and the switch rows terminal_start B kept; identical in every experiment-1 bank."""
    bank = ts_bank(plan, "terminal")
    base = np.flatnonzero(bank["origin"] == C.ORIGIN["base"])
    real = np.flatnonzero(bank["origin"] == C.ORIGIN["real"])
    if plan["profile"] == "smoke":
        rng = np.random.default_rng(C.SELECT_SEED)
        base = np.sort(rng.choice(base, 4, replace=False))
        real = np.sort(rng.choice(real, plan["protocol"]["kept_switch"], replace=False))
    if len(real) != plan["protocol"]["kept_switch"]:
        raise ValueError("terminal_start B does not keep the frozen number of switch rows.")
    rows = np.concatenate([base, real])
    return {key: bank[key][rows] for key in (*SNAPSHOT_KEYS, "origin")}


def branch_result(out, lineage):
    return json.loads((out / f"branch_{lineage}.json").read_text())


def gate(out, plan):
    k = plan["protocol"]["k"]
    lineages, rows = {}, []
    for lineage in plan["protocol"]["lineages"]:
        result = branch_result(out, lineage)
        m, label = np.array(result["m"]), np.array(result["label"])
        failure = label != B.LABELS.index("success_e1")
        mixed = (m > 0) & (m < k)
        lineages[str(lineage)] = dict(failures=int(failure.sum()), mixed=int((mixed & failure).sum()),
                                      zero=int(((m == 0) & failure).sum()), all=int(((m == k) & failure).sum()),
                                      fraction=float((mixed & failure).sum() / max(failure.sum(), 1)))
        rows.append((failure.sum(), (mixed & failure).sum()))
    total, mixed = (int(sum(r[i] for r in rows)) for i in (0, 1))
    fraction = mixed / max(total, 1)
    det = json.loads((out / f"detcheck_{plan['protocol']['lineages'][0]}.json").read_text())
    dm = np.array(det["m"])
    passed = fraction >= C.GATE_MIXED or plan["profile"] == "smoke"
    result = dict(job=dict(name="gate", kind="gate", exp=1), failures=total, mixed=mixed, fraction=fraction,
                  threshold=C.GATE_MIXED, passed=passed, lineages=lineages,
                  det_check=dict(candidates=int(len(dm)), mixed=int(((dm > 0) & (dm < k)).sum()),
                                 fraction=float(((dm > 0) & (dm < k)).mean()) if len(dm) else None))
    C.atomic_json(out / "gate.json", result)
    return result


def weighted_pick(ids, weights, n, rng):
    """n of ids with probability proportional to weights, without replacement while enough have weight > 0."""
    ids, weights = np.asarray(ids), np.asarray(weights, dtype=float)
    if n == 0:
        return np.zeros(0, dtype=int), False
    positive = weights > 0
    if not positive.any():
        return rng.choice(ids, n, replace=len(ids) < n), True
    ids, weights = ids[positive], weights[positive]
    p = weights / weights.sum()
    if len(ids) >= n:
        return rng.choice(ids, n, replace=False, p=p), False
    return np.concatenate([ids, rng.choice(ids, n - len(ids), replace=True, p=p)]), True


def uniform_pick(ids, n, rng):
    ids = np.asarray(ids)
    if len(ids) >= n:
        return rng.choice(ids, n, replace=False), False
    return np.concatenate([ids, rng.choice(ids, n - len(ids), replace=True)]), True


def split(total, weights):
    """Integer shares of total proportional to weights (largest remainder)."""
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    exact = total * weights / weights.sum()
    counts = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - counts))[:total - counts.sum()]:
        counts[i] += 1
    return counts


def e1_states(out, plan, lineage):
    """Every eligible E1 state of the lineage's collection episodes (for the uniform near-goal arm)."""
    data = {key: [] for key in (*B.CANDIDATE_KEYS, "seed", "env")}
    for job in plan["jobs"]:
        if job["kind"] != "collect" or job["lineage"] != lineage:
            continue
        receipt, states = B.read_states(out, job)
        push = {row["env"]: B.push_end(row) for row in receipt["rows"]}
        for i, env in enumerate(states["e1_env_id"]):
            item = dict(e1=True, e1_step=int(states["e1_meta_step"][i]), e1_frame=int(states["e1_frame"][i]),
                        push_end=push[int(env)])
            if not B.eligible(item, "e1"):
                continue
            for key in B.CANDIDATE_KEYS:
                data[key].append(states[f"e1_{key}"][i])
            data["seed"].append(job["seed"])
            data["env"].append(int(env))
    return {key: np.stack(values) if key not in ("seed", "env") else np.asarray(values, dtype=np.int64)
            for key, values in data.items()}


def selected_part(source, ids, stages, seed_key, env_key):
    """Selected rows; repeated picks get distinct env ids so the bank keys (seed, env_id) stay unique."""
    part = {key: source[key][ids] for key in B.CANDIDATE_KEYS}
    seen, env_id = {}, []
    for i, stage in zip(ids, stages):
        key = (int(source[seed_key][i]), int(source[env_key][i]), int(stage))
        env_id.append(key[1] + 1000 * key[2] + 10000 * seen.get(key, 0))
        seen[key] = seen.get(key, 0) + 1
    part.update(seed=source[seed_key][ids].astype(np.int64), env_id=np.asarray(env_id, dtype=np.int64),
                origin=np.where(np.asarray(stages) == 1, C.ORIGIN["e1"], C.ORIGIN["e2"]).astype(np.int64))
    return part


def lineage_banks(out, plan, lineage, base, rng):
    size = plan["protocol"]["select"]
    result = branch_result(out, lineage)
    info = json.loads((out / f"branch_{lineage}" / "chunks.json").read_text())
    with np.load(out / f"branch_{lineage}" / info["candidates"], allow_pickle=False) as data:
        cand = {key: data[key] for key in data.files}
    if C.checksum(out / f"branch_{lineage}" / info["candidates"]) != result["candidates_sha256"]:
        raise ValueError("Branch candidates changed.")
    u, label = np.array(result["u"]), np.array(result["label"])
    direction = np.flatnonzero(label == B.LABELS.index("direction_fail"))
    hold = np.flatnonzero(label == B.LABELS.index("hold_fail"))
    failure = np.concatenate([direction, hold])
    rates = result["rates"]
    mean_u = [float(u[ids].mean()) if len(ids) else 0.0 for ids in (direction, hold)]
    picks, notes = {}, {}

    near_pool = e1_states(out, plan, lineage)
    near_ids, notes["near"] = uniform_pick(np.arange(len(near_pool["frame"])), size, rng)
    picks["failure"], notes["failure"] = uniform_pick(failure, size, rng)
    shares = split(size, [rates["direction_rate"] * (len(direction) > 0), rates["hold_rate"] * (len(hold) > 0)])
    parts = [uniform_pick(ids, n, rng) for ids, n in zip((direction, hold), shares)]
    picks["stage"], notes["stage"] = np.concatenate([p[0] for p in parts]), any(p[1] for p in parts)
    branch_shares = split(size, [rates["direction_rate"] * mean_u[0], rates["hold_rate"] * mean_u[1]])
    parts = [weighted_pick(ids, u[ids], n, rng) for ids, n in zip((direction, hold), branch_shares)]
    picks["branch"], notes["branch"] = np.concatenate([p[0] for p in parts]).astype(int), any(p[1] for p in parts)
    picks["pooled"], notes["pooled"] = weighted_pick(failure, u[failure], size, rng)

    banks = {"near": _combine(base, selected_part(near_pool, near_ids, np.ones(len(near_ids)), "seed", "env"))}
    for arm, ids in picks.items():
        ids = np.asarray(ids, dtype=int)
        banks[arm] = _combine(base, selected_part(cand, ids, cand["stage"][ids], "source_seed", "source_env"))
    summary = dict(rates=rates, mean_u=dict(direction=mean_u[0], hold=mean_u[1]),
                   pools=dict(near=int(len(near_pool["frame"])), direction=int(len(direction)), hold=int(len(hold))),
                   shares=dict(stage=shares.tolist(), branch=branch_shares.tolist()), replacement=notes, arms={})
    for arm, ids in picks.items():
        ids = np.asarray(ids, dtype=int)
        summary["arms"][arm] = dict(direction=int(np.isin(ids, direction).sum()), hold=int(np.isin(ids, hold).sum()),
                                    unique=int(len(np.unique(ids))), mean_p=float(np.mean(np.array(result["p"])[ids])),
                                    mean_u=float(u[ids].mean()),
                                    zero=int((np.array(result["m"])[ids] == 0).sum()),
                                    all=int((np.array(result["m"])[ids] == plan["protocol"]["k"]).sum()))
    summary["arms"]["near"] = dict(direction=size, hold=0, unique=int(len(np.unique(near_ids))))
    return banks, summary


def _combine(base, part):
    return {key: np.concatenate([base[key], part[key]]) for key in base}


def build(out, plan):
    base = common_rows(plan)
    rng = np.random.default_rng(C.SELECT_SEED)
    folder = out / "banks"
    folder.mkdir(exist_ok=True)
    summary = dict(job=dict(name="banks", kind="bank", exp=1), lineages={}, files={})
    aprime = aprime_bank(out, plan)
    for lineage in plan["protocol"]["lineages"]:
        banks, info = lineage_banks(out, plan, lineage, base, rng)
        summary["lineages"][str(lineage)] = info
        files = {"continue": dict(file=str(aprime.relative_to(out)), sha256=C.checksum(aprime))}
        for arm, bank in banks.items():
            path = folder / f"{arm}_s{lineage}.npz"
            atomic_npz(path, bank)
            load_late(path)
            files[arm] = dict(file=str(path.relative_to(out)), sha256=C.checksum(path), count=int(len(bank["frame"])),
                              origins={k: int((bank["origin"] == v).sum()) for k, v in C.ORIGIN.items()})
        files["stagecost"] = dict(files["stage"], extra_epochs=cost_epochs(out, plan, lineage))
        counts = {arm: f.get("count") for arm, f in files.items() if f.get("count")}
        if len(set(counts.values())) != 1:
            raise ValueError(f"Arms differ in bank size: {counts}")
        summary["files"][str(lineage)] = files
    C.atomic_json(out / "banks.json", summary)


def cost_epochs(out, plan, lineage):
    """PPO epochs with as many env steps as branching the lineage's failure candidates took."""
    result = branch_result(out, lineage)
    failures = sum(1 for x in result["label"] if x != B.LABELS.index("success_e1"))
    steps = failures * plan["protocol"]["k"] * plan["protocol"]["branch_horizon"]
    return int(-(-steps // (plan["budget"]["train_envs"] * 32)))


def bank_for(out, plan, job):
    if job["arm"] == "aprime":
        path = aprime_bank(out, plan)
        return path, C.checksum(path)
    info = json.loads((out / "banks.json").read_text())["files"][str(job["train_seed"])][job["arm"]]
    return out / info["file"], info["sha256"]


def prepare_training(out, plan, job):
    folder = C.train_dir(out, job["policy"])
    folder.mkdir(parents=True, exist_ok=True)
    source, sha = bank_for(out, plan, job)
    if C.checksum(source) != sha:
        raise ValueError(f"The {job['policy']} bank changed.")
    geometry = json.loads((C.TS.R.TERMINAL_AB / "capture_train.json").read_text())["geometry"]
    seeds = sorted(int(s) for s in np.unique(load_late(source)["seed"]))
    for split_name, bank_path, meta in (("train", source, dict(sha256=sha, seeds=seeds)),
                                        ("test", plan["banks"]["test"]["path"], plan["banks"]["test"])):
        target = folder / f"capture_{split_name}.npz"
        if not target.is_file() or C.checksum(target) != meta["sha256"]:
            shutil.copyfile(bank_path, target)
        C.atomic_json(folder / f"capture_{split_name}.json",
                      dict(sha256=meta["sha256"], seeds=meta["seeds"], geometry=geometry, path=str(target)))
    budget = dict(plan["budget"])
    if job["arm"] != "aprime":
        parent = C.policy_checkpoint(out, C.aprime(job["train_seed"]))
        extra = plan["protocol"]["ft_epochs"]
        if job["arm"] == "stagecost":
            extra += json.loads((out / "banks.json").read_text())["files"][str(job["train_seed"])]["stagecost"][
                "extra_epochs"]
        budget.update(checkpoint=parent, source_epoch=budget["source_epoch"] + budget["extra_epochs"],
                      extra_epochs=extra)
    manifest = dict(profile=plan["profile"], train_seed=job["train_seed"], reward="no_slow", late_max=C.LATE_MAX,
                    **budget, jobs=[
                        dict(name="train_terminal", kind="train", arm="terminal"),
                        dict(name="eval_terminal_post", kind="evaluate", arm="terminal", condition="post_grasp",
                             seeds=plan["protocol"]["post_seeds"])])
    path = folder / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Training settings changed in {folder}.")
    C.atomic_json(path, manifest)
    return folder
