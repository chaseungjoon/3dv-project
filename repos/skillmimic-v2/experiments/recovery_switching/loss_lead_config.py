"""Freeze the loss-lead pilot from original Fix6 records only, before any B rollout."""
import csv
import json

import numpy as np

from confirm_config import DEFAULT_CONFIRM_OUT, HERE, REPO, atomic_json, checksum
from delay_config import schedule
from smoke_sim import first_event, load_trace
from timing_protocol import FULL_HORIZON, PUSH_STEPS, READY_STEPS
from grip_warning_analysis import DEFAULT_OUT as WARNING_OUT, WINDOW


SOURCE = DEFAULT_CONFIRM_OUT / "main"
DEFAULT_OUT = DEFAULT_CONFIRM_OUT.parent / "stage4_loss_lead_v1"
LEADS = (2, 5, 10, 15)
LEAD_ARMS = tuple(f"L{lead}" for lead in LEADS)
B_ARMS = ("D0", *LEAD_ARMS)
ARMS = ("F", *B_ARMS)
REPEATS = (1, 2, 3)
SEED_ORDER_SEED = 72601
MIN_STATES = 60
MAX_STATES = 100
SMOKE_STATES = 4
SMOKE_ARMS = ("F", "D0", "L2", "L15")
# Post-switch action noise only; the replayed prefix ignores the actor's random draws.
NOISE_REPEAT_BASE = 10
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 82601
KEPT_WINDOW = 30
FROZEN_INPUTS = ("loss_lead_config.py", "loss_lead_sim.py")
PLAN_FIELDS = ("checkpoints", "checkpoint_sha256", "geometry", "design", "rng_offset", "train_seed", "env_sha256",
               "matching_limits")


def raw_held(trace, slot, desk_top):
    return (trace["wrist_d"][:, slot] <= .30) & (trace["book"][:, slot, 2] >= desk_top + .05)


def loss_onset(held, start, end, deadline=None):
    """First step at or after start that begins READY_STEPS consecutive steps outside the hold criterion."""
    interrupted = ~held[start:end]
    if len(interrupted) < READY_STEPS:
        return None
    found = first_event(np.lib.stride_tricks.sliding_window_view(interrupted, READY_STEPS).all(axis=-1))
    if found is None or (deadline is not None and start + found >= deadline):
        return None
    return int(start + found)


def source_states(receipt, trace, desk_top):
    """Original-only eligibility. The loss onset follows grip_warning_analysis.warning_rows."""
    states, excluded = [], []
    for case, row in zip(receipt["cases"], receipt["rows"]):
        slot = case["env"]
        pulse = int(trace["pulse_steps"][slot])
        if pulse < 0:
            continue
        death = first_event(~trace["alive"][:, slot])
        end = FULL_HORIZON if death is None else death + 1
        held = raw_held(trace, slot, desk_top)
        loss = loss_onset(held, pulse, end, min(pulse + PUSH_STEPS + WINDOW, FULL_HORIZON))
        reasons = []
        if loss is None:
            reasons.append("no_loss_in_window")
        if row["terminal_success"]:
            reasons.append("original_success")
        if loss is not None:
            for lead in LEADS:
                step = loss - lead
                if step < 1 or not held[step - 1] or not trace["alive"][step - 1, slot]:
                    reasons.append(f"L{lead}_not_held_or_alive")
        info = dict(episode_id=case["episode_id"], seed=case["seed"], env=slot, pulse_step=pulse, loss_step=loss)
        if reasons:
            excluded.append(dict(info, reasons=reasons))
            continue
        d0 = schedule(case, "D0")
        states.append(dict(info, condition=case["condition"], delta_v=case["delta_v"],
                           direction_deg=case["direction_deg"], requested_pulse_frame=case["requested_pulse_frame"],
                           decision_kind=case["decision_kind"], original_signal_step=case["first_unstable_step"],
                           original_wait_step=case["wait_step"], d0_step=d0,
                           original_end_step=death, original_floor_step=row["first_floor_step"],
                           original_fall_step=row["first_fall_step"],
                           switch_steps={"D0": d0, **{f"L{lead}": loss - lead for lead in LEADS}}))
    return states, excluded


def check_warning_table(states, excluded, seeds):
    """The recomputed onset must equal the saved alarm analysis for every forced slot of the selected seeds."""
    with (WARNING_OUT / "episodes.csv").open(newline="") as stream:
        saved = {row["episode_id"]: row for row in csv.DictReader(stream)
                 if row["split"] == "comparison" and int(row["seed"]) in seeds}
    mine = {row["episode_id"]: row["loss_step"] for row in (*states, *excluded)}
    if set(mine) != set(saved):
        raise ValueError("The forced cohort differs from the saved alarm analysis.")
    for key, loss in mine.items():
        expected = int(saved[key]["loss"]) if saved[key]["loss"] else None
        if loss != expected:
            raise ValueError(f"Loss onset differs from the saved alarm analysis for {key}.")


def action_seed(seed, repeat, offset):
    return seed + (NOISE_REPEAT_BASE + repeat) * offset


def build_plan(smoke):
    base = json.loads((SOURCE / "manifest.json").read_text())
    if base["profile"] != "confirm":
        raise ValueError("Select the complete held-out Fix6 comparison as the source.")
    for path, digest in base["inputs"].items():
        if checksum(REPO / path) != digest:
            raise ValueError(f"A source simulator input changed: {path}.")
    for name, path in base["checkpoints"].items():
        if checksum(path) != base["checkpoint_sha256"][name]:
            raise ValueError(f"The {name} checkpoint changed.")
    originals = sorted((job for job in base["jobs"] if job["arm"] == "F"), key=lambda job: job["seed"])
    order = np.random.default_rng(SEED_ORDER_SEED).permutation(len(originals)).tolist()
    desk = base["geometry"]["desk_top"]
    receipts, chosen, cohort, excluded = {}, [], [], []
    for index in order:
        job = originals[index]
        receipt = json.loads((SOURCE / f"{job['name']}.json").read_text())
        states, dropped = source_states(receipt, load_trace(SOURCE, receipt), desk)
        receipts[job["seed"]] = dict(job=job, receipt_sha256=checksum(SOURCE / f"{job['name']}.json"),
                                     trace_sha256=receipt["trace_sha256"], states=states, excluded=dropped)
        if len(cohort) < MIN_STATES:
            chosen.append(job["seed"])
            cohort.extend(states)
            excluded.extend(dropped)
    if len(cohort) > MAX_STATES:
        raise ValueError("The seed rule selected more states than the pilot budget.")
    check_warning_table(cohort, excluded, set(chosen))
    if smoke:
        seed = next(job["seed"] for job in (originals[i] for i in order) if job["seed"] not in chosen)
        check_warning_table(receipts[seed]["states"], receipts[seed]["excluded"], {seed})
        chosen, cohort = [seed], receipts[seed]["states"][:SMOKE_STATES]
        excluded = []
    arms, repeats = (SMOKE_ARMS, REPEATS[:1]) if smoke else (ARMS, REPEATS)
    jobs = []
    for seed in chosen:
        source = receipts[seed]
        slots = sorted(state["env"] for state in cohort if state["seed"] == seed)
        common = dict(seed=seed, groups=source["job"]["groups"], slots=slots, source_sha256=source["trace_sha256"])
        jobs.append(dict(common, name=f"seed_{seed}_F", arm="F", repeat=0,
                         action_seed=action_seed(seed, 0, base["rng_offset"])))
    for repeat in repeats:
        for seed in chosen:
            source = receipts[seed]
            slots = sorted(state["env"] for state in cohort if state["seed"] == seed)
            for arm in arms[1:]:
                jobs.append(dict(seed=seed, groups=source["job"]["groups"], slots=slots,
                                 source_sha256=source["trace_sha256"], name=f"seed_{seed}_r{repeat}_{arm}", arm=arm,
                                 repeat=repeat, action_seed=action_seed(seed, repeat, base["rng_offset"])))
    protocol = dict(
        question="Does the same B finish original Fix6 failures when it takes over 2/5/10/15 steps before the "
                 "original hold-loss onset T_loss?",
        t_loss="First step at or after the recorded force start that begins READY_STEPS consecutive steps with "
               "wrist distance > 0.30 m or book height < desk + 0.05 m, within force + PUSH_STEPS + WINDOW "
               "(grip_warning_analysis.warning_rows).",
        switch="The action at switch step s is B's. Steps before s apply the recorded Fix6 actions; the force "
               "keeps its recorded start, duration, magnitude and target (book body, env-space xy).",
        arms=dict(F="recorded Fix6 inputs for all 300 steps", D0="existing signal, immediate B (original schedule)",
                  **{f"L{lead}": f"B from T_loss - {lead}" for lead in LEADS}),
        selection=f"seed order from default_rng({SEED_ORDER_SEED}); add seeds until at least {MIN_STATES} "
                  "eligible original failures; all leads must leave the book held and the humanoid alive at s - 1",
        phases="before: s < force start; during: start <= s < start + PUSH_STEPS; after: s >= start + PUSH_STEPS",
        repeats=list(repeats), noise=f"action_seed = seed + ({NOISE_REPEAT_BASE} + repeat) * rng_offset",
        horizon=FULL_HORIZON, push_steps=PUSH_STEPS, ready_steps=READY_STEPS, window=WINDOW,
        kept_window=KEPT_WINDOW, bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit="original state"))
    return dict(profile="smoke" if smoke else "main", source=str(SOURCE),
                source_manifest_sha256=checksum(SOURCE / "manifest.json"),
                source_receipts={str(seed): receipts[seed]["receipt_sha256"] for seed in chosen},
                seed_order=[originals[i]["seed"] for i in order], seeds=chosen, states=cohort, excluded=excluded,
                leads=list(LEADS), arms=list(arms), jobs=jobs, protocol=protocol,
                inputs={name: checksum(HERE / name) for name in FROZEN_INPUTS},
                **{key: base[key] for key in PLAN_FIELDS})


def freeze(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Pilot inputs changed. Use the original inputs or a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory.")
    else:
        atomic_json(manifest, plan)
