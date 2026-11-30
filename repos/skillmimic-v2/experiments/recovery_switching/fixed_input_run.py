"""Verify, replay, and report the completed stage-0 Fix6 input sequence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from smoke_config import DEFAULT_OUT, FULL_HORIZON, HERE, PUSH_STEPS, REPO, START_FRAME, atomic_json, checksum
from smoke_report import write_csv
from smoke_sim import first_event, load_receipt, load_trace, snapshot_errors
from timing_runner import run_identity, stop


TRACE_CHANNELS = ("book", "rot", "wrist_d", "tracking_error", "stable", "reachable", "lift", "alive", "floor", "fell")
EVENT_STEPS = ("success_step", "first_floor_step", "first_fall_step")
BOOK_DRIFT_M = 1e-5


def build_plan(source_dir):
    path = source_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    if (manifest["profile"] != "stage0" or manifest["protocol"]["start_frame"] != START_FRAME
            or manifest["protocol"]["horizon"] != FULL_HORIZON or manifest["protocol"]["pulse_steps"] != PUSH_STEPS):
        raise ValueError("Select the stage-0 output with the original fixed-horizon Fix6 rollout.")
    receipt = load_receipt(source_dir, "fix6")
    job = next(item for item in manifest["jobs"] if item["arm"] == "fix6")
    if (receipt["job"] != job or receipt["trace"] != "fix6.npz"
            or [row["env"] for row in receipt["rows"]] != list(range(job["groups"]))):
        raise ValueError("The source Fix6 receipt is incomplete.")
    trace = load_trace(source_dir, receipt)
    starts = job["groups"]
    actions, pulses, forces = (trace[key] for key in ("actions", "pulse_steps", "force"))
    if (actions.ndim != 3 or actions.shape[:2] != (FULL_HORIZON, starts) or actions.dtype != np.float32
            or pulses.shape != (starts,) or not np.issubdtype(pulses.dtype, np.integer)
            or np.any((pulses < -1) | (pulses > FULL_HORIZON - PUSH_STEPS))
            or forces.shape != (starts, 2) or forces.dtype != np.float32
            or not np.isfinite(actions).all() or not np.isfinite(forces).all()):
        raise ValueError("The source action or force recording has an invalid shape or value.")
    for path, digest in manifest["inputs"].items():
        if checksum(REPO / path) != digest:
            raise ValueError(f"The source experiment used a different version of {path}.")
    fix6 = manifest["checkpoints"]["fix6"]
    if checksum(fix6) != manifest["checkpoint_sha256"]["fix6"]:
        raise ValueError("The Fix6 checkpoint differs from the source experiment.")
    return dict(profile="stage0_fixed_input", job=dict(job, name="playback", arm="playback"),
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                source_dir=str(source_dir), source_manifest_sha256=checksum(source_dir / "manifest.json"),
                source_receipt_sha256=checksum(source_dir / "fix6.json"),
                source_trace={key: receipt[key] for key in ("trace", "trace_sha256")},
                source_env_sha256=checksum(source_dir / "fix6_env.yaml"), control_dt_s=receipt["control_dt_s"],
                checkpoints=dict(fix6=fix6), checkpoint_sha256=manifest["checkpoint_sha256"]["fix6"],
                train_seed=manifest["train_seed"],
                geometry=manifest["geometry"], protocol=manifest["protocol"],
                matching_limits={**manifest["matching_limits"], **manifest["protocol"]["extra_match_limits"]},
                book_drift_m=BOOK_DRIFT_M,
                inputs={path.name: checksum(path) for path in sorted(HERE.glob("fixed_input_*.py"))})


def compare(plan, source, replay, base_rows, replay_rows):
    shape = (FULL_HORIZON, plan["job"]["groups"])
    different = np.zeros(shape, dtype=bool)
    for key in TRACE_CHANNELS:
        if source[key].shape != replay[key].shape or replay[key].shape[:2] != shape:
            raise ValueError(f"Unexpected trace shape for {key}.")
        if not np.isfinite(source[key]).all() or not np.isfinite(replay[key]).all():
            raise ValueError(f"Non-finite trace values for {key}.")
        mismatch = source[key] != replay[key]
        different |= mismatch.reshape(*shape, -1).any(axis=-1)
    book_distance = np.linalg.norm(source["book"] - replay["book"], axis=-1)
    initial = snapshot_errors(source, replay, "initial")
    decision = snapshot_errors(source, replay, "early")
    initial_equal = np.ones(shape[1], dtype=bool)
    for key in source:
        if key.startswith("initial_"):
            initial_equal &= (source[key] == replay[key]).reshape(shape[1], -1).all(axis=-1)
    nominal_bound = plan["matching_limits"]["book_m"]
    rows = []
    for slot, (base, observed) in enumerate(zip(base_rows, replay_rows)):
        local_book_drift = book_distance[:, slot]
        first_book = first_event(local_book_drift > plan["book_drift_m"])
        impulse_step = base["impulse_step"]
        first_phase = None
        if first_book is not None:
            first_phase = ("no_impulse" if impulse_step is None else
                           "before_impulse" if first_book < impulse_step else "at_or_after_impulse")
        has_decision = base["first_unstable_step"] is not None or base["wait_step"] is not None
        initial_match = all(np.isfinite(values[slot]) and values[slot] <= plan["matching_limits"][key]
                            for key, values in initial.items())
        decision_match = None
        if has_decision:
            decision_match = bool(source["early_alive"][slot] and replay["early_alive"][slot]) and all(
                np.isfinite(values[slot]) and values[slot] <= plan["matching_limits"][key]
                for key, values in decision.items())
        row = dict(episode_id=base["episode_id"], env=slot, impulse_step=impulse_step,
                   source_signal_step=base["first_unstable_step"], initial_match=initial_match,
                   initial_values_equal=bool(initial_equal[slot]),
                   first_decision_match=decision_match, first_trace_difference_step=first_event(different[:, slot]),
                   first_book_drift_step=first_book, book_drift_phase=first_phase,
                   first_book_drift_over_match_limit_step=first_event(local_book_drift > nominal_bound),
                   max_book_drift_m=float(local_book_drift.max()))
        for key in EVENT_STEPS:
            row[f"original_{key}"] = base[key]
            row[f"replay_{key}"] = observed[key]
        rows.append(row)
    return rows


def write_report(out, plan):
    source_dir = Path(plan["source_dir"])
    for name, key in (("fix6.json", "source_receipt_sha256"), ("manifest.json", "source_manifest_sha256")):
        if checksum(source_dir / name) != plan[key]:
            raise ValueError(f"Source {name} changed after the replay was configured.")
    base = load_receipt(source_dir, "fix6")
    replay = load_receipt(out, "playback")
    n = plan["job"]["groups"]
    if (replay["reference_sha256"] != plan["source_trace"]["trace_sha256"]
            or replay["action_steps_checked"] != FULL_HORIZON or replay["control_dt_s"] != plan["control_dt_s"]
            or [row["env"] for row in replay["rows"]] != list(range(n))
            or [row["episode_id"] for row in replay["rows"]] != [row["episode_id"] for row in base["rows"]]
            or any(row["handoff_step"] is not None for row in replay["rows"])):
        raise ValueError("The replay receipt does not match the source, action count, or expected slots.")
    source = load_trace(source_dir, plan["source_trace"])
    rows = compare(plan, source, load_trace(out, replay), base["rows"], replay["rows"])
    write_csv(out / "episodes.csv", rows, [])
    changed = sum(row["first_trace_difference_step"] is not None for row in rows)
    book_drift = sum(row["first_book_drift_step"] is not None for row in rows)
    before_impulse = sum(row["book_drift_phase"] == "before_impulse" for row in rows)
    no_impulse = sum(row["book_drift_phase"] == "no_impulse" for row in rows)
    over_limit = sum(row["first_book_drift_over_match_limit_step"] is not None for row in rows)
    initial_mismatch = sum(not row["initial_match"] for row in rows)
    initial_values_differ = sum(not row["initial_values_equal"] for row in rows)
    decision_mismatch = sum(row["first_decision_match"] is False for row in rows)
    decisions = sum(row["first_decision_match"] is not None for row in rows)
    events = {key: dict(original=sum(row[f"original_{key}"] is not None for row in rows),
                        replay=sum(row[f"replay_{key}"] is not None for row in rows),
                        different_step=sum(row[f"original_{key}"] != row[f"replay_{key}"] for row in rows))
              for key in EVENT_STEPS}
    summary = dict(starts=n, action_steps_verified=FULL_HORIZON, trace_changed=changed, book_drift=book_drift,
                   before_impulse=before_impulse, no_impulse=no_impulse, over_book_match_limit=over_limit,
                   initial_mismatch=initial_mismatch, initial_values_differ=initial_values_differ,
                   first_decisions=decisions,
                   first_decision_mismatch=decision_mismatch, events=events, control_dt_s=plan["control_dt_s"])
    atomic_json(out / "summary.json", summary)
    differs = changed or any(event["different_step"] for event in events.values())
    title = ("기록된 입력이 같아도 결과 차이가 관찰됨" if differs else "기록된 궤적과 사건이 모두 일치함")
    if initial_mismatch:
        title += " · 초기 상태 불일치 확인 필요"
    lines = ["# Fix6 고정 입력 재생", "", f"**{title}**", "",
             f"- 원본 {n}개 시작 상태에서 {FULL_HORIZON}스텝의 행동과 힘 적용을 검증했습니다.",
             f"- 시작 상태 일치 {n - initial_mismatch}/{n}개, 첫 판단 시점 상태 일치 "
             f"{decisions - decision_mismatch}/{decisions}개.",
             f"- 시작 상태의 기록 값까지 모두 같은 경우 {n - initial_values_differ}/{n}개.",
             f"- 기록된 궤적 값이 달라진 상태 {changed}/{n}개.",
             f"- 책 위치가 {plan['book_drift_m']:g}m보다 달라진 상태 {book_drift}개 "
             f"(교란 전에 {before_impulse}개, 교란이 없는 회차에서 {no_impulse}개).",
             f"- 책 위치가 기존 상태 일치 허용 폭 {plan['matching_limits']['book_m']:g}m를 넘은 상태 {over_limit}개.",
             "", "| 사건 | 원본 회차 수 | 재생 회차 수 | 발생 여부 또는 시점 차이 |", "| --- | ---: | ---: | ---: |"]
    for key, label in zip(EVENT_STEPS, ("최종 성공", "책 바닥 접촉", "낙상")):
        event = events[key]
        lines.append(f"| {label} | {event['original']} | {event['replay']} | {event['different_step']} |")
    lines.extend(["", "첫 차이와 회차별 사건 시점은 `episodes.csv`에 기록했습니다."])
    temp = out / "REPORT.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(out / "REPORT.md")


def run_worker(out):
    argv = [sys.executable, str(HERE / "fixed_input_sim.py"), str(out)]
    with (out / "playback.log").open("a") as log:
        worker = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return worker.wait()
        except BaseException:
            stop(worker)
            raise


def execute(out, plan, worker=run_worker):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        frozen = json.loads(path.read_text())
        if run_identity(frozen) != run_identity(plan):
            raise ValueError("Replay inputs changed. Use a new --out.")
        plan = frozen
    elif any(out.iterdir()):
        raise ValueError("Use an empty --out for a new replay.")
    else:
        atomic_json(path, plan)
    print(f"[fixed input] Output: {out}", flush=True)
    if not (out / "playback.json").is_file():
        print(f"[fixed input] Replaying {plan['job']['groups']} slots for {FULL_HORIZON} steps", flush=True)
        try:
            code = worker(out)
        except KeyboardInterrupt:
            code = 130
        if code:
            print(f"[fixed input] Interrupted or failed. Run the same command to retry. Log: {out / 'playback.log'}",
                  file=sys.stderr, flush=True)
            return 128 - code if code < 0 else code
    else:
        print("[fixed input] Reusing the completed replay", flush=True)
    write_report(out, plan)
    print(f"[fixed input] Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, help="stage-0 output containing the original Fix6 recording")
    parser.add_argument("--out", type=Path, help="override the stable output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate the saved inputs without using the GPU")
    mode.add_argument("--report-only", action="store_true", help="rebuild the report from saved results on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    source = (caller / args.source_run if args.source_run else DEFAULT_OUT).resolve()
    default = source.with_name(f"{source.name}_fixed_input_v1")
    out = (caller / args.out if args.out else default).resolve()
    if args.report_only:
        plan = json.loads((out / "manifest.json").read_text())
        if plan["profile"] != "stage0_fixed_input":
            parser.error("--report-only requires a fixed-input replay output directory")
        write_report(out, plan)
        print(out / "REPORT.md")
        return 0
    plan = build_plan(source)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
