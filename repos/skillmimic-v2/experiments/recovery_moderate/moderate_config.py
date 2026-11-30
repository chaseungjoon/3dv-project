"""Select an intermediate perturbation band without looking at final outcomes."""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE.parent / "recovery_timing"))
from timing_protocol import ARMS, DIRECTIONS, DONOR_NAME, FRAMES, atomic_json, atomic_npz, checksum, reference_name
from timing_runner import build_manifest


SPEEDS = (6.0, 8.0, 10.0, 12.0, 14.0)
DEV_GRID = tuple(product(FRAMES, SPEEDS))
EARLY_HORIZON = 60
MAX_DEV_HARD_RATE = 0.45
MIN_DEV_SIGNAL = 15
MIN_DEV_EACH = 5
MIN_DEV_APPLIED_PER_DOSE = 20
MIN_TEST_SIGNAL = 45
MIN_TEST_EACH = 10
MIN_MATCH = 0.90
MIN_GAIN = 0.05
MAX_HARM = 0.05


def select_band(rows):
    cells = {key: dict(frame=key[0], delta_v=key[1], assigned=0, applied=0, signaled=0, regained=0, hard=0)
             for key in DEV_GRID}
    for row in rows:
        cell = cells[row["requested_pulse_frame"], row["delta_v"]]
        cell["assigned"] += 1
        if row["impulse_step"] is None:
            continue
        cell["applied"] += 1
        cell["hard"] += row["hard_within_60_after_push"]
        if row["first_unstable_step"] is not None:
            cell["signaled"] += 1
            cell["regained"] += row["stable_within_60"]
    options = []
    for frame, start in product(FRAMES, range(len(SPEEDS) - 2)):
        doses = SPEEDS[start:start+3]
        batch = [cells[frame, dose] for dose in doses]
        applied, signaled, regained, hard = (sum(c[key] for c in batch)
                                             for key in ("applied", "signaled", "regained", "hard"))
        nonreturns = signaled - regained
        hard_fraction = hard / applied if applied else 1.0
        supported = (min(c["applied"] for c in batch) >= MIN_DEV_APPLIED_PER_DOSE
                     and signaled >= MIN_DEV_SIGNAL and min(regained, nonreturns) >= MIN_DEV_EACH
                     and hard_fraction <= MAX_DEV_HARD_RATE)
        options.append(dict(recipes=[[frame, dose] for dose in doses], supported=supported,
                            applied=applied, signaled=signaled, regained=regained, nonreturns=nonreturns,
                            hard=hard, hard_fraction=hard_fraction))
    band = max(options, key=lambda b: (
        b["supported"], min(b["regained"], b["nonreturns"]) / max(b["applied"], 1),
        b["regained"] / max(b["applied"], 1), -b["hard_fraction"], b["signaled"]))
    return dict(recipes=band["recipes"], selected=band, candidates=options, calibration=list(cells.values()))


def build_plan(donor, smoke):
    manifest = build_manifest(donor, smoke)
    dev = (70601,) if smoke else range(70501, 70509)
    test = (71101,) if smoke else range(71001, 71017)
    train = manifest["train_seed"]
    if set(dev).intersection(test) or train in (*dev, *test):
        raise ValueError("Development, evaluation and training seeds must be distinct.")
    manifest["jobs"] = [
        dict(name=f"dev_{seed}_fix6", seed=seed, groups=len(DEV_GRID)*len(DIRECTIONS),
             split="dev", cell="moderate", arm="fix6") for seed in dev
    ] + [
        dict(name=f"test_{seed}_{arm}", seed=seed, groups=36, split="test", cell="moderate", arm=arm)
        for seed in test for arm in ARMS
    ]
    manifest["inputs"].update({str(path.relative_to(REPO)): checksum(path) for path in HERE.glob("moderate_*.py")})
    return manifest
