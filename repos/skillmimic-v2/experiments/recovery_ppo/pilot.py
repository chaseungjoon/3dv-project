"""Collect matched failures, run both PPO arms, and evaluate from one resumable command."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from pilot_config import (DEFAULT_TIMING, DONOR_NAME, HERE, PPO_HORIZON, REPO, atomic_json, completed_job, make_plan,
                          read_json)
from pilot_report import write_report
from runner import stop


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "pilot_worker.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def load_completed(out, plan):
    return {job["name"]: data for job in plan["jobs"] if (data := completed_job(out, job)) is not None}


def execute(out, plan, worker=run_worker):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        saved = read_json(path)
        if plan != saved:
            raise ValueError("Run inputs or settings changed. Resume with the original inputs or use a fresh --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output folder or a matching run manifest.")
    else:
        atomic_json(path, plan)
    print(f"[recovery-ppo] Output: {out}", flush=True)
    completed = load_completed(out, plan)
    for job in plan["jobs"]:
        name = job["name"]
        if name in completed:
            print(f"[recovery-ppo] Reusing {name}", flush=True)
            continue
        print(f"[recovery-ppo] Running {name} ({len(completed)+1}/{len(plan['jobs'])})", flush=True)
        try:
            worker(out, name)
            result = completed_job(out, job)
            if result is None:
                raise RuntimeError(f"{name} finished without its receipt.")
            completed[name] = result
            if job["kind"] != "evaluate" or job["arm"] == "recovery":
                write_report(out, plan, completed)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, plan, load_completed(out, plan))
            print(f"[recovery-ppo] Stopped at {name}. Run the same command to continue. Log: {out / (name + '.log')}",
                  file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed)
    print(f"[recovery-ppo] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="short run in a separate output folder")
    parser.add_argument("--epochs", type=int, help="added PPO epochs per arm, default 200")
    parser.add_argument("--train-envs", type=int, help="parallel training environments, default 1024")
    parser.add_argument("--timing-run", type=Path, help="completed recovery-timing replication folder")
    parser.add_argument("--out", type=Path, help="override the stable output folder")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs and print the plan on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from saved stages on CPU")
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else 200)
    envs = args.train_envs if args.train_envs is not None else (64 if args.smoke else 1024)
    if epochs < 1 or not 1 <= envs <= 2048 or (envs * PPO_HORIZON) % min(16384, envs * PPO_HORIZON):
        parser.error("Choose positive epochs and a training batch divisible by its PPO minibatch.")
    caller = Path(os.environ.get("RECOVERY_PPO_CALLER", os.getcwd()))
    timing = (caller / args.timing_run if args.timing_run else DEFAULT_TIMING).resolve()
    default = REPO / "experiments/runs/fix6_recovery_ppo" / DONOR_NAME / "v1" / ("smoke" if args.smoke else "main")
    out = (caller / args.out if args.out else default).resolve()
    if args.report_only:
        plan = read_json(out / "manifest.json")
        write_report(out, plan, load_completed(out, plan))
        print(out / "REPORT.md")
        return 0
    plan = make_plan(timing, args.smoke, epochs, envs)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
