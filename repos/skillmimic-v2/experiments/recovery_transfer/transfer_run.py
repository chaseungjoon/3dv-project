"""Run and resume the transfer evaluation with one fresh process per seed and policy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from transfer_config import DEFAULT_SOURCE, HERE, REPO, atomic_json, build_plan
from transfer_report import write_report
from timing_runner import freeze_design, read_completed, run_identity, stop


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "transfer_sim.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(out, plan, worker=run_worker):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if run_identity(saved) != run_identity(plan):
            raise ValueError("Inputs or settings changed. Resume with the original inputs or use a new --out.")
        plan = saved
    elif any(out.iterdir()):
        raise ValueError("Use an empty output folder or a matching manifest.")
    else:
        atomic_json(path, plan)
    freeze_design(out, plan["transfer_design"])
    print(f"[transfer] Output: {out}", flush=True)
    completed = read_completed(out, plan)
    for job in plan["jobs"]:
        name = job["name"]
        if name in completed:
            print(f"[transfer] Reusing {name}", flush=True)
            continue
        print(f"[transfer] Running {name} ({len(completed)+1}/{len(plan['jobs'])})", flush=True)
        try:
            worker(out, name)
            completed = read_completed(out, plan)
            if name not in completed:
                raise RuntimeError(f"No completion receipt for {name}.")
            if job["arm"] == "early":
                write_report(out, plan, completed)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, plan, read_completed(out, plan))
            print(f"[transfer] Stopped at {name}. Run the same command to continue. Log: {out / (name + '.log')}",
                  file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed)
    print(f"[transfer] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, help="completed original moderate-perturbation run")
    parser.add_argument("--out", type=Path, help="override the stable output folder")
    parser.add_argument("--smoke", action="store_true", help="run one evaluation seed in a separate output folder")
    parser.add_argument("--dry-run", action="store_true", help="print the frozen evaluation plan on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from saved results on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_TRANSFER_CALLER", os.getcwd()))
    source = (caller / args.source_run if args.source_run else DEFAULT_SOURCE).resolve()
    source_id = str(source.parent.parent.name) if source == DEFAULT_SOURCE else source.name
    default = REPO / "experiments/runs/fix6_recovery_transfer" / source_id / "v1" / ("smoke" if args.smoke else "main")
    out = (caller / args.out if args.out else default).resolve()
    if args.report_only:
        saved = json.loads((out / "manifest.json").read_text())
        write_report(out, saved, read_completed(out, saved))
        print(out / "REPORT.md")
        return 0
    plan = build_plan(source, args.smoke)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
