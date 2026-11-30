"""Run fixed-length recovery handoffs with resumable per-seed batches."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from short_config import DEFAULT_PILOT, DONOR_NAME, HERE, REPO, atomic_json, build_plan, read_json
from short_report import write_report
from pilot import load_completed
from runner import stop


def run_worker(out, job):
    name = job["name"]
    args = [sys.executable, str(HERE / "short_sim.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as log:
        process = subprocess.Popen(args, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, args)


def execute(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        if read_json(path) != plan:
            raise ValueError("Run inputs changed. Resume with the original inputs or choose a new --out folder.")
    elif any(out.iterdir()):
        raise ValueError("Select a new output folder or a matching run manifest.")
    else:
        atomic_json(path, plan)
    print(f"[short-handoff] Output: {out}", flush=True)
    completed = load_completed(out, plan)
    for job in plan["jobs"]:
        name = job["name"]
        if name in completed:
            print(f"[short-handoff] Reusing {name}", flush=True)
            continue
        print(f"[short-handoff] Running {name} ({len(completed)+1}/{len(plan['jobs'])})", flush=True)
        try:
            run_worker(out, job)
            completed = load_completed(out, plan)
            if name not in completed:
                raise RuntimeError(f"{name} completed without a result receipt.")
            if job["arm"] == "ppo10":
                write_report(out, plan, completed)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, plan, load_completed(out, plan))
            print(f"[short-handoff] Stopped at {name}. Run the same command to continue. "
                  f"Log: {out / (name + '.log')}", file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed)
    print(f"[short-handoff] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-run", type=Path, help="completed main PPO pilot run")
    parser.add_argument("--out", type=Path, help="override the stable output folder")
    parser.add_argument("--smoke", action="store_true", help="one seed in a separate folder")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs and print the plan on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("SHORT_HANDOFF_CALLER", os.getcwd()))
    pilot = (caller / args.pilot_run if args.pilot_run else DEFAULT_PILOT).resolve()
    default = REPO / "experiments/runs/fix6_recovery_short_handoff" / DONOR_NAME / "v1" / ("smoke" if args.smoke else "main")
    out = (caller / args.out if args.out else default).resolve()
    if args.report_only:
        plan = read_json(out / "manifest.json")
        write_report(out, plan, load_completed(out, plan))
        print(out / "REPORT.md")
        return 0
    plan = build_plan(pilot, args.smoke)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
