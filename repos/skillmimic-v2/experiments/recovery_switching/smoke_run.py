"""Run the stage-0 replay checks and regenerate their report on resume."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml

from smoke_config import DEFAULT_OUT, DEFAULT_SOURCE, EVENT_FIELDS, HERE, OUTCOME_FIELDS, REPO, atomic_json, build_plan, checksum
from smoke_report import write_report
from timing_runner import run_identity, stop


def read_completed(out, plan):
    completed = {}
    for job in plan["jobs"]:
        arm = job["arm"]
        path = out / f"{arm}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        rows = data["rows"]
        slots = list(range(job["groups"]))
        trace = out / f"{arm}.npz"
        base = completed.get("fix6")
        expected_sha = None if base is None else base["trace_sha256"]
        valid = (data["job"] == job and data["trace"] == trace.name and trace.is_file()
                 and data["trace_sha256"] == checksum(trace) and data["reference_sha256"] == expected_sha
                 and [row["env"] for row in rows] == slots
                 and all(row["episode_id"] == f"{job['seed']}:{slot:03}" and row["arm"] == arm
                         and row["seed"] == job["seed"] and all(type(row[k]) is bool for k in OUTCOME_FIELDS)
                         and row["terminal_success"] == (row["success_step"] is not None)
                         for slot, row in enumerate(rows))
                 and math.isfinite(data["control_dt_s"]) and data["control_dt_s"] > 0
                 and math.isfinite(data["sham_action_max_difference"]))
        expected_checks = set()
        if arm != "fix6":
            if base is None or len(base["rows"]) != len(rows):
                raise ValueError(f"Missing complete source batch for {path}.")
            for a, b in zip(base["rows"], rows):
                slot = a["env"]
                expected_checks.add((slot, "initial"))
                if a["first_unstable_step"] is not None or a["wait_step"] is not None:
                    expected_checks.add((slot, "early"))
                if arm in ("repeat", "wait") and a["wait_step"] is not None:
                    expected_checks.add((slot, "wait"))
                if arm != "repeat":
                    valid &= all(a[key] == b[key] for key in EVENT_FIELDS)
        checks = data["state_matches"]
        valid &= (len(checks) == len(expected_checks)
                  and {(row["env"], row["snapshot"]) for row in checks} == expected_checks
                  and all(row["arm"] == arm and row["episode_id"] == f"{job['seed']}:{row['env']:03}"
                          and type(row["matched"]) is bool and row["matched"] == (not row["reason"])
                          for row in checks))
        if not valid:
            raise ValueError(f"Invalid or incomplete receipt in {path}. Check that output directory before resuming.")
        completed[arm] = data
    return completed


def read_video(out, completed):
    path = out / "video_receipt.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    early = completed.get("early")
    if (early is None or data["headless_trace_sha256"] != early["trace_sha256"] or not data["clips"]
            or any(not (out / clip["path"]).is_file() or checksum(out / clip["path"]) != clip["sha256"]
                   for clip in data["clips"])):
        return None
    return data


def freeze(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text())
        if run_identity(saved) != run_identity(plan):
            raise ValueError("Inputs or settings changed. Use a new --out for that version.")
        plan = saved
    elif any(out.iterdir()):
        raise ValueError("Use an empty output folder for a new run.")
    else:
        atomic_json(manifest, plan)
    settings = dict(plan["protocol"], code_commit=plan["git_commit"], checkpoints=plan["checkpoints"],
                    checkpoint_sha256=plan["checkpoint_sha256"], existing_match_limits=plan["matching_limits"])
    path = out / "protocol.yaml"
    if path.is_file() and yaml.safe_load(path.read_text()) != settings:
        raise ValueError(f"Frozen settings changed in {path}.")
    temp = path.with_suffix(".tmp")
    temp.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True))
    temp.replace(path)
    return plan


def run_worker(out, name):
    entry = "smoke_video.py" if name == "videos" else "smoke_sim.py"
    argv = [sys.executable, str(HERE / entry), "--out", str(out)]
    if name != "videos":
        argv.extend(["--job", name])
    with (out / f"{name}.log").open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(out, plan, no_video=False, worker=run_worker):
    plan = freeze(out, plan)
    print(f"[stage 0] Output: {out}", flush=True)
    completed = read_completed(out, plan)
    try:
        for job in plan["jobs"]:
            name = job["name"]
            if name in completed:
                print(f"[stage 0] Reusing {name}", flush=True)
                continue
            print(f"[stage 0] Running {name} ({len(completed) + 1}/{len(plan['jobs'])})", flush=True)
            worker(out, name)
            completed = read_completed(out, plan)
            if name not in completed:
                raise RuntimeError(f"Worker exited without a completion receipt for {name}.")
            write_report(out, plan, completed)
        video = read_video(out, completed)
        if video is None and not no_video:
            name = "videos"
            print("[stage 0] Rendering selected episodes in a separate replay", flush=True)
            worker(out, name)
            video = read_video(out, completed)
            if video is None:
                raise RuntimeError("Camera replay exited without a valid video receipt.")
    except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
        completed = read_completed(out, plan)
        write_report(out, plan, completed, read_video(out, completed))
        print(f"[stage 0] Stopped at {name}. Run the same command to resume. Log: {out / (name + '.log')}",
              file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    status = write_report(out, plan, completed, video)
    print(f"[stage 0] {status}\n[stage 0] Report: {out / 'smoke_report.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override the stable result directory")
    parser.add_argument("--source-run", type=Path, help="completed original moderate-perturbation run")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="verify inputs and print the frozen plan on CPU")
    modes.add_argument("--report-only", action="store_true", help="rebuild a report from saved results on CPU")
    parser.add_argument("--no-video", action="store_true", help="skip the camera replay for this invocation")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_OUT).resolve()
    if args.report_only:
        plan = json.loads((out / "manifest.json").read_text())
        if plan["profile"] != "stage0":
            parser.error("--report-only requires a stage-0 output directory")
        completed = read_completed(out, plan)
        write_report(out, plan, completed, read_video(out, completed))
        print(out / "smoke_report.md")
        return 0
    source = (caller / args.source_run if args.source_run else DEFAULT_SOURCE).resolve()
    plan = build_plan(source)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    return execute(out, plan, no_video=args.no_video)


if __name__ == "__main__":
    sys.exit(main())
