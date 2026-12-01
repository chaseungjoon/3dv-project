"""Freeze stage-1 receipts and select the development cases without using success outcomes."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from smoke_config import ACTION_SEED_OFFSET, FULL_HORIZON, HERE, REPO, START_FRAME, atomic_json, checksum
from timing_runner import read_completed
from transfer_config import ARMS as SOURCE_ARMS, DEFAULT_SOURCE as MODERATE_SOURCE
from transfer_report import condition


DEFAULT_SOURCE = (REPO / "experiments/runs/fix6_recovery_transfer" / MODERATE_SOURCE.parent.parent.name / "v1/main")
DEFAULT_OUT = REPO / "experiments/runs/fix6_recovery_switching/stage2_delay_v2"
CONTROLS = {"F": "fix6", "S": "sham", "W": "wait", "D0": "early"}
DELAYS = {"D0": 0, "D3": 3, "D5": 5, "D10": 10, "D20": 20}
ARMS = (*CONTROLS, *(arm for arm in DELAYS if arm != "D0"))
LEGACY_D0 = "legacy_D0"
SAMPLE_SEED = 72202
DEVELOPMENT_N = 200


def decision_kind(row):
    signal, wait = row["first_unstable_step"], row["wait_step"]
    if wait is not None and (signal is None or wait < signal):
        return "stable_first"
    return "signal" if signal is not None else "no_decision"


def schedule(row, arm):
    if arm == "F":
        return None
    wait = row["wait_step"]
    if arm == "W" or decision_kind(row) == "stable_first":
        return wait
    signal = row["first_unstable_step"]
    return None if signal is None else signal + DELAYS.get(arm, 0)


def select_development(cases):
    # Keep at least 50 from either recovery group when available, then fill the remaining quota.
    rng = np.random.default_rng(SAMPLE_SEED)
    groups = [rng.permutation([i for i, row in enumerate(cases) if row["stable_within_60"] == recovered]).tolist()
              for recovered in (True, False)]
    # When one group is rare, keep all of it. Otherwise retain at least a quarter from each group.
    groups.sort(key=len)
    total = min(DEVELOPMENT_N, len(cases))
    rare_n = min(len(groups[0]), max((total + 3) // 4, total - len(groups[1]),
                                    round(total * len(groups[0]) / len(cases))))
    if len(groups[0]) <= 60:
        rare_n = min(len(groups[0]), total)
    return set(groups[0][:rare_n] + groups[1][:total - rare_n])


def build_plan(source, smoke):
    source_manifest = source / "manifest.json"
    prior = json.loads(source_manifest.read_text())
    design = prior["transfer_design"]
    if prior["profile"] != "main" or json.loads((source / "design.json").read_text()) != design:
        raise ValueError("Select a completed full transfer run with its original design.")
    completed = read_completed(source, prior)
    if len(completed) != len(prior["jobs"]):
        raise ValueError("The transfer run is incomplete.")
    for name, path in prior["checkpoints"].items():
        if checksum(path) != prior["checkpoint_sha256"][name]:
            raise ValueError(f"The original {name} checkpoint changed.")

    baselines = defaultdict(dict)
    rows = []
    for result in completed.values():
        job = result["job"]
        baselines[job["seed"]][job["arm"]] = dict(receipt_sha256=checksum(source / f"{job['name']}.json"),
                                                 name=job["name"], trace_sha256=result["trace_sha256"])
        if job["arm"] != "fix6":
            continue
        for row in result["rows"]:
            seed, slot = row["seed"], row["env"]
            controls = [completed[f"{job['split']}_{seed}_{arm}"]["rows"][slot] for arm in SOURCE_ARMS[1:]]
            kind = decision_kind(row)
            misses = [control["arm"] for control in controls if control["matched_at_decision"] is not True]
            cohort, heading = condition(row, design)
            fields = ("seed", "env", "requested_pulse_frame", "impulse_step", "first_unstable_step", "wait_step",
                      "stable_within_60", "direction_deg", "delta_v")
            rows.append(dict({key: row[key] for key in fields}, episode_id=f"{seed}:{slot:03}",
                             decision_kind=kind, condition=cohort, heading_center_deg=heading,
                             applied_frame=None if row["impulse_step"] is None else START_FRAME + row["impulse_step"],
                             transfer_unmatched=misses if kind == "signal" else []))
    eligible = [row for row in rows if row["decision_kind"] == "signal" and not row["transfer_unmatched"]]
    if not eligible:
        raise ValueError("The transfer run has no matched signal cases.")
    chosen = select_development(eligible)
    selected = {row["episode_id"] for i, row in enumerate(eligible) if i in chosen}
    for row in rows:
        row["selected"] = row["episode_id"] in selected
    seeds = sorted(baselines)
    if smoke:
        seeds = [next(seed for seed in seeds if {row["decision_kind"] for row in rows if row["seed"] == seed}
                      == {"signal", "stable_first", "no_decision"})]
    expected_arms = (*ARMS, LEGACY_D0) if smoke else tuple(DELAYS)
    jobs = [dict(seed=seed, arm=arm, name=f"seed_{seed}_{arm}",
                 groups=len(completed[baselines[seed]["fix6"]["name"]]["rows"]))
            for seed in seeds for arm in expected_arms]
    return dict(profile="smoke" if smoke else "development", source=str(source),
                source_sha256=checksum(source_manifest), matching_limits=prior["matching_limits"],
                start_frame=START_FRAME, horizon=FULL_HORIZON, rng_offset=ACTION_SEED_OFFSET,
                sampling_seed=SAMPLE_SEED, design=design, checkpoint_sha256=prior["checkpoint_sha256"],
                checkpoints=prior["checkpoints"], geometry=prior["geometry"], train_seed=prior["train_seed"],
                baselines={str(seed): baselines[seed] for seed in seeds},
                env_sha256={str(seed): checksum(source / f"{baselines[seed]['fix6']['name']}_env.yaml") for seed in seeds},
                cases=[row for row in rows if row["seed"] in seeds], jobs=jobs,
                inputs={str(path.relative_to(REPO)): checksum(path) for path in sorted(HERE.glob("delay_*.py"))})


def load_source(plan, seed, arm):
    from smoke_sim import load_trace

    source = Path(plan["source"])
    expected = plan["baselines"][str(seed)][arm]
    path = source / f"{expected['name']}.json"
    if checksum(path) != expected["receipt_sha256"]:
        raise ValueError(f"Source receipt changed: {path}.")
    receipt = json.loads(path.read_text())
    if receipt["trace_sha256"] != expected["trace_sha256"]:
        raise ValueError(f"Source trace changed: {path}.")
    return receipt, load_trace(source, receipt)
