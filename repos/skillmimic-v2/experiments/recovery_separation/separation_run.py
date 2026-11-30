"""Calibrate, replay and report the separation alarm with one resumable command."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from separation_config import DEFAULT_TIMING, DONOR_NAME, HERE, REPO, atomic_json, build_plan, read_json
from separation_report import write_report
from pilot import load_completed
from runner import stop


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "separation_sim.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait()
        except BaseException:
            stop(process)
            raise


def execute(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        if read_json(path) != plan:
            raise ValueError("Run inputs changed. Resume with the original inputs or choose a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory or a matching manifest.")
    else:
        atomic_json(path, plan)
    print(f"[separation] Output: {out}", flush=True)
    print(f"[separation] Frozen rule: {plan['design']['selected']['rule']}", flush=True)
    completed = load_completed(out, plan)
    for job in plan["jobs"]:
        name = job["name"]
        if name in completed:
            print(f"[separation] Reusing {name}", flush=True)
            continue
        print(f"[separation] Running {name} ({len(completed)+1}/{len(plan['jobs'])})", flush=True)
        try:
            code = run_worker(out, name)
            completed = load_completed(out, plan)
            if code or name not in completed:
                raise subprocess.CalledProcessError(code or 1, name)
            if job["arm"] == "separation":
                write_report(out, plan, completed)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, plan, load_completed(out, plan))
            print(f"[separation] Stopped at {name}. Run the same command to continue. "
                  f"Log: {out / (name + '.log')}", file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed)
    print(f"[separation] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-run", type=Path, help="completed recovery-timing replication")
    parser.add_argument("--out", type=Path, help="override the stable output directory")
    parser.add_argument("--smoke", action="store_true", help="one fresh seed in a separate folder")
    parser.add_argument("--dry-run", action="store_true", help="calibrate and print the plan on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild reports on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SEPARATION_CALLER", os.getcwd()))
    development = (caller / args.development_run if args.development_run else DEFAULT_TIMING).resolve()
    default = REPO / "experiments/runs/fix6_recovery_separation" / DONOR_NAME / "v1" / ("smoke" if args.smoke else "main")
    out = (caller / args.out if args.out else default).resolve()
    if args.report_only:
        plan = read_json(out / "manifest.json")
        write_report(out, plan, load_completed(out, plan))
        print(out / "REPORT.md")
        return 0
    plan = build_plan(development, args.smoke)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
