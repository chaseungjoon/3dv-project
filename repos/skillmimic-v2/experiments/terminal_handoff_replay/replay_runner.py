"""Resumable same-slot evaluation with a fresh Isaac Gym process per policy arm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from replay_config import DONOR_NAME, HERE, MATCH_LIMITS, REPO, atomic_json, checksum, checkpoint_path, jobs, stem
from replay_report import write_report
from runner import build_manifest as build_handoff_manifest, run_identity, stop


def build_manifest(donor, smoke):
    manifest = build_handoff_manifest(donor, smoke)
    manifest["jobs"] = jobs(smoke)
    manifest["matching_limits"] = MATCH_LIMITS
    manifest["inputs"].update({str(file.relative_to(REPO)): checksum(file) for file in HERE.glob("replay_*.py")})
    return manifest


def read_completed(out, manifest):
    completed = {}
    for job in manifest["jobs"]:
        path = checkpoint_path(out, job)
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        rows = data["rows"]
        validity = data["job"] == job and (out / data["trace"]).is_file()
        validity &= [row["env"] for row in rows] == list(range(job["groups"]))
        validity &= all((row["seed"], row["cell"], row["arm"]) == (job["seed"], job["cell"], job["arm"])
                        for row in rows)
        if job["arm"] != "fix6":
            source = completed.get(stem(job) + "_fix6")
            validity &= source is not None and data["prefix_sha256"] == source["trace_sha256"]
            if source is not None:
                validity &= all((row["switch_step"], row["impulse_step"])
                                == (base["switch_step"], base["impulse_step"])
                                for row, base in zip(rows, source["rows"]))
        if not validity:
            raise ValueError(f"Invalid or unmatched completed result in {path}.")
        completed[job["name"]] = data
    return completed


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "replay_sim.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(out, manifest, worker=run_worker):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if run_identity(saved) != run_identity(manifest):
            raise ValueError("Run inputs or settings changed. Use a new --out for a different experiment.")
        manifest = saved
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory for a new experiment.")
    else:
        atomic_json(path, manifest)
    print(f"[same-slot] Output: {out}", flush=True)
    completed = read_completed(out, manifest)
    for job in manifest["jobs"]:
        name = job["name"]
        if name in completed:
            print(f"[same-slot] Reusing {name}", flush=True)
            continue
        print(f"[same-slot] Running {name} ({len(completed)+1}/{len(manifest['jobs'])})", flush=True)
        try:
            worker(out, name)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, manifest, read_completed(out, manifest))
            print(f"[same-slot] Stopped at {name}. Run the same command to continue. "
                  f"Log: {out / (name + '.log')}", file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
        completed = read_completed(out, manifest)
        if name not in completed:
            raise RuntimeError(f"Worker finished without a completion record for {name}.")
        write_report(out, manifest, completed)
    write_report(out, manifest, completed)
    print(f"[same-slot] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="result folder with automatic resume")
    parser.add_argument("--training-run", type=Path, help="completed terminal A/B training run")
    parser.add_argument("--smoke", action="store_true", help="one seed per condition in a separate directory")
    parser.add_argument("--dry-run", action="store_true", help="print the frozen execution plan on CPU")
    parser.add_argument("--cpu-check", action="store_true", help="test matching, output validation, and resume on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from completed jobs")
    args = parser.parse_args()
    caller = Path(os.environ.get("TERMINAL_REPLAY_CALLER", os.getcwd()))
    donor = (caller / args.training_run if args.training_run else
             REPO / "experiments/runs/fix6_terminal_ab" / DONOR_NAME).resolve()
    default = (REPO / "experiments/runs/fix6_terminal_handoff_replay" / donor.name / "v1"
               / ("smoke" if args.smoke else "main"))
    out = (caller / args.out if args.out else default).resolve()
    if args.cpu_check:
        return subprocess.run([sys.executable, "-m", "unittest", "test_cpu"], cwd=HERE).returncode
    if args.report_only:
        old = json.loads((out / "manifest.json").read_text())
        write_report(out, old, read_completed(out, old))
        print(out / "REPORT.md")
        return 0
    manifest = build_manifest(donor, args.smoke)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    return execute(out, manifest)


if __name__ == "__main__":
    sys.exit(main())
