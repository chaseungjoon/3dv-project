"""Freeze the comparison and sample size before running a new evaluation seed."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import nct, t

from delay_config import DEFAULT_OUT, FULL_HORIZON, HERE, REPO, START_FRAME, atomic_json, checksum, decision_kind
from smoke_config import EXTRA_MATCH_LIMITS, PUSH_STEPS
from transfer_report import condition


ARMS = ("F", "D0", "D5")
SEEDS = tuple(range(72301, 72325))
DEFAULT_CONFIRM_OUT = DEFAULT_OUT.parent / "stage2_confirm_v1"
DEFAULT_DEVELOPMENT = DEFAULT_OUT / "development"
PRIMARY_ARMS = ARMS[1:]
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 82431


def power_estimate(development):
    with (development / "episodes.csv").open(newline="") as file:
        outcomes = {arm: {} for arm in PRIMARY_ARMS}
        for row in csv.DictReader(file):
            if (row["arm"] in PRIMARY_ARMS and row["decision_kind"] == "signal"
                    and row["transfer_unmatched"] == "[]" and row["matched_at_decision"] == "True"):
                outcomes[row["arm"]][int(row["seed"]), int(row["env"])] = row["terminal_success"] == "True"
    immediate, delay = (outcomes[arm] for arm in PRIMARY_ARMS)
    if immediate.keys() != delay.keys():
        raise ValueError("Development pairs are incomplete.")
    groups = {}
    for (seed, slot), value in immediate.items():
        groups.setdefault(seed, []).append(int(value) - int(delay[seed, slot]))
    totals = np.array([sum(values) for values in groups.values()])
    counts = np.array([len(values) for values in groups.values()])
    effect = totals.sum() / counts.sum()
    between_seed = (totals - counts * effect).std(ddof=1) / counts.mean()
    critical = t.ppf(.975, len(SEEDS) - 1)
    noncentrality = np.sqrt(len(SEEDS)) * abs(effect) / between_seed
    power = nct.sf(critical, len(SEEDS) - 1, noncentrality) + nct.cdf(-critical, len(SEEDS) - 1, noncentrality)
    return dict(development_pairs=int(counts.sum()), d0_minus_d5=float(effect), cluster_sd=float(between_seed),
                projection=float(power), expected_signals=round(counts.mean() * len(SEEDS)))


def build_plan(development, smoke):
    manifest = development / "manifest.json"
    dev = json.loads(manifest.read_text())
    dev_summary = json.loads((development / "summary.json").read_text())
    if dev["profile"] != "development" or not dev_summary["finished"] or dev_summary["warnings"]:
        raise ValueError("Select a completed stage-2 development run.")
    if set(SEEDS).intersection({row["seed"] for row in dev["cases"]} | {dev["train_seed"]}):
        raise ValueError("Confirmation seeds overlap development or training.")
    original_manifest = Path(dev["source"]) / "manifest.json"
    if checksum(original_manifest) != dev["source_sha256"]:
        raise ValueError("The original transfer manifest changed.")
    original = json.loads(original_manifest.read_text())
    inputs = {**original["inputs"], **dev["inputs"]}
    for path, digest in inputs.items():
        if checksum(REPO / path) != digest:
            raise ValueError(f"Simulator or development implementation changed: {path}.")
    for name, path in dev["checkpoints"].items():
        if checksum(path) != dev["checkpoint_sha256"][name]:
            raise ValueError(f"The {name} checkpoint changed.")
    local_inputs = [*HERE.glob("confirm_*.py"), HERE / "smoke_video.py", HERE / "smoke_sim.py",
                    HERE / "smoke_config.py", HERE / "smoke_report.py"]
    inputs.update({str(file.relative_to(REPO)): checksum(file) for file in local_inputs})
    design = dev["design"]
    groups = len(design["recipes"]) * len(design["headings"])
    seeds = (72300,) if smoke else SEEDS
    jobs = [dict(seed=seed, arm=arm, name=f"seed_{seed}_{arm}", groups=groups, split="confirm", cell="transfer")
            for seed in seeds for arm in ARMS]
    protocol = dict(profile="smoke" if smoke else "confirm", primary="D0 minus D5 terminal success",
                    primary_population="all paired source-signal cases passing replay", frames=START_FRAME,
                    steps=FULL_HORIZON, pulse_steps=PUSH_STEPS, action_seed_offset=dev["rng_offset"],
                    seeds=list(seeds), starts=len(seeds)*groups, starts_per_seed=groups, alpha=0.05,
                    power=power_estimate(development), bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
                    rule="fixed sample; two-sided seed-bootstrap 95% interval; require no unresolved signal mismatch",
                    retry="one retry per arm with a signal mismatch; keep the run with fewer mismatches",
                    video_selection="first by seed and slot in each of D0-only, D5-only, both-success and both-fail; up to two pairs")
    return dict(profile=protocol["profile"], protocol=protocol, jobs=jobs, design=design, inputs=inputs,
                matching_limits={**dev["matching_limits"], **EXTRA_MATCH_LIMITS},
                env_sha256=sorted(set(dev["env_sha256"].values())),
                development_hashes={file: checksum(development / file) for file in ("manifest.json", "episodes.csv", "summary.json")},
                **{key: dev[key] for key in ("checkpoints", "checkpoint_sha256", "train_seed", "geometry", "rng_offset")})


def cases_from_source(plan, rows):
    cases = []
    for row in rows:
        seed, slot = row["seed"], row["env"]
        cohort, heading = condition(row, plan["design"])
        fields = ("seed", "env", "requested_pulse_frame", "impulse_step", "first_unstable_step", "wait_step",
                  "stable_within_60", "direction_deg", "delta_v")
        cases.append(dict({key: row[key] for key in fields}, episode_id=f"{seed}:{slot:03}",
                          decision_kind=decision_kind(row), condition=cohort, heading_center_deg=heading,
                          applied_frame=None if row["impulse_step"] is None else START_FRAME + row["impulse_step"]))
    return cases
