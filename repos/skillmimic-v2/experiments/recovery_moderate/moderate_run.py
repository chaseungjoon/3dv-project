"""Calibrate an intermediate perturbation band and replay it on fresh seeds."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from moderate_config import DONOR_NAME, HERE, REPO, atomic_json, build_plan, select_band
from moderate_report import write_report
from timing_runner import freeze_design, read_completed, run_identity, stop


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "moderate_sim.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        if run_identity(json.loads(path.read_text())) != run_identity(plan):
            raise ValueError("Run inputs changed. Resume with the original inputs or choose a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory or a matching manifest.")
    else:
        atomic_json(path, plan)
    print(f"[moderate] Output: {out}", flush=True)
    completed = read_completed(out, plan)
    frozen = False
    for job in plan["jobs"]:
        name = job["name"]
        try:
            if job["split"] == "test" and not frozen:
                batches = [completed[entry["name"]] for entry in plan["jobs"] if entry["split"] == "dev"]
                design = select_band([row for batch in batches for row in batch["rows"]])
                design["development_batches"] = {batch["job"]["name"]: batch["trace_sha256"] for batch in batches}
                freeze_design(out, design)
                frozen = True
            if name in completed:
                print(f"[moderate] Reusing {name}", flush=True)
                continue
            print(f"[moderate] Running {name} ({len(completed)+1}/{len(plan['jobs'])})", flush=True)
            run_worker(out, name)
            completed = read_completed(out, plan)
            if name not in completed:
                raise RuntimeError(f"{name} completed without a result receipt.")
            if job["split"] == "dev" or job["arm"] == "early":
                write_report(out, plan, completed)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, plan, read_completed(out, plan))
            print(f"[moderate] Stopped at {name}. Run the same command to continue. "
                  f"Log: {out / (name + '.log')}", file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed)
    print(f"[moderate] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, help="completed terminal A/B run")
    parser.add_argument("--out", type=Path, help="override the stable output directory")
    parser.add_argument("--smoke", action="store_true", help="one calibration batch and one evaluation seed")
    parser.add_argument("--dry-run", action="store_true", help="print the frozen input manifest on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from saved results on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_MODERATE_CALLER", os.getcwd()))
    default_donor = REPO / "experiments/runs/fix6_terminal_ab" / DONOR_NAME
    donor = (caller / args.training_run if args.training_run else default_donor).resolve()
    default = REPO / "experiments/runs/fix6_recovery_moderate" / donor.name / "v1" / ("smoke" if args.smoke else "main")
    out = (caller / args.out if args.out else default).resolve()
    if args.report_only:
        plan = json.loads((out / "manifest.json").read_text())
        write_report(out, plan, read_completed(out, plan))
        print(out / "REPORT.md")
        return 0
    plan = build_plan(donor, args.smoke)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
