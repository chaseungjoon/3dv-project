"""Run calibration, held-out replay, and reporting with one resumable command."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from timing_protocol import (ARMS, DONOR_NAME, HERE, MATCH_LIMITS, REPO, atomic_json, checksum, jobs, reference_name,
                             select_recipes)
from timing_report import write_report
from replay_runner import build_manifest as build_replay_manifest
from runner import run_identity, stop


REPORTING_INPUTS = {str((HERE / name).relative_to(REPO)) for name in ("timing_runner.py", "timing_report.py")}


def build_manifest(donor, smoke):
    manifest = build_replay_manifest(donor, smoke)
    manifest.update(jobs=jobs(smoke), matching_limits=MATCH_LIMITS)
    manifest["inputs"].update({str(file.relative_to(REPO)): checksum(file) for file in HERE.glob("timing_*.py")})
    return manifest


def read_completed(out, manifest):
    completed = {}
    design_path = out / "design.json"
    design_sha = checksum(design_path) if design_path.is_file() else None
    schedule = ("requested_pulse_frame", "impulse_step", "impulse_end_step", "first_unstable_step", "wait_step",
                "delta_v", "direction_deg", "late_reachable")
    for job in manifest["jobs"]:
        name = job["name"]
        path = out / (name + ".json")
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        rows = data["rows"]
        trace = name + ".npz"
        valid = (data["job"] == job and data["trace"] == trace and (out / trace).is_file()
                 and [row["env"] for row in rows] == list(range(job["groups"]))
                 and all(all(row[k] == job[k] for k in ("seed", "cell", "arm", "split")) for row in rows))
        if job["split"] == "test":
            valid &= design_sha is not None and data["design_sha256"] == design_sha
        if job["arm"] != "fix6":
            source = completed.get(reference_name(job))
            valid &= source is not None and data["prefix_sha256"] == source["trace_sha256"]
            if source is not None:
                valid &= all(all(row[k] == base[k] for k in schedule) for row, base in zip(rows, source["rows"]))
        if not valid:
            raise ValueError(f"Inconsistent result in {path}.")
        completed[name] = data
    return completed


def calibrated_design(manifest, completed):
    dev = [completed[job["name"]] for job in manifest["jobs"] if job["split"] == "dev"]
    design = select_recipes([row for result in dev for row in result["rows"]])
    design["development_batches"] = {item["job"]["name"]: item["trace_sha256"] for item in dev}
    return design


def build_replication(source, smoke):
    previous = json.loads((source / "manifest.json").read_text())
    if previous["profile"] != "main" or "replication" in previous:
        raise ValueError("Select the original main recovery-timing run.")
    completed = read_completed(source, previous)
    if len(completed) != len(previous["jobs"]):
        raise ValueError("The original recovery-timing run must be complete.")
    design = json.loads((source / "design.json").read_text())
    if design != calibrated_design(previous, completed):
        raise ValueError("Source design does not match the original calibration.")
    manifest = build_manifest(Path(previous["training_run"]), smoke)
    for key in ("geometry", "checkpoint_sha256", "matching_limits"):
        if previous[key] != manifest[key]:
            raise ValueError(f"Replication does not match the source {key}.")
    if simulation_inputs(previous) != simulation_inputs(manifest):
        raise ValueError("Simulator or input files changed since the original recovery-timing run.")
    seeds = (67101,) if smoke else range(67001, 67025)
    if set(seeds).intersection(job["seed"] for job in previous["jobs"]):
        raise ValueError("Replication seeds overlap the original experiment.")
    manifest["jobs"] = [
        dict(name=f"test_{seed}_{arm}", split="test", cell="stress", seed=seed, groups=32, arm=arm)
        for seed in seeds for arm in ARMS
    ]
    manifest["replication"] = dict(source_run=str(source), source_design_sha256=checksum(source / "design.json"),
                                   design=design)
    return manifest


def simulation_inputs(manifest):
    return {key: value for key, value in manifest["inputs"].items() if key not in REPORTING_INPUTS}


def timing_identity(manifest):
    identity = run_identity(manifest)
    if "replication" not in manifest:
        # Old runs keep their recorded provenance and remain resumable after report/CLI changes.
        identity["inputs"] = simulation_inputs(manifest)
    return identity


def freeze_design(out, design):
    path = out / "design.json"
    if path.is_file():
        if json.loads(path.read_text()) != design:
            raise ValueError(f"Expected recipes differ from the frozen design in {path}.")
    else:
        atomic_json(path, design)
        print(f"[timing] Frozen recipes (frame, delta-v): {design['recipes']}", flush=True)


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "timing_sim.py"), "--out", str(out), "--job", name]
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
        if timing_identity(saved) != timing_identity(manifest):
            raise ValueError("Run inputs or settings changed. Choose a new --out for that version.")
        manifest = saved
    elif any(out.iterdir()):
        raise ValueError("Use an empty output folder for a new run.")
    else:
        atomic_json(path, manifest)
    print(f"[timing] Output: {out}", flush=True)
    replication = manifest.get("replication")
    if replication:
        freeze_design(out, replication["design"])
    completed = read_completed(out, manifest)
    frozen = bool(replication)
    try:
        for job in manifest["jobs"]:
            name = job["name"]
            if job["split"] == "test" and not frozen:
                freeze_design(out, calibrated_design(manifest, completed))
                frozen = True
            if name in completed:
                print(f"[timing] Reusing {name}", flush=True)
                continue
            print(f"[timing] Running {name} ({len(completed)+1}/{len(manifest['jobs'])})", flush=True)
            worker(out, name)
            completed = read_completed(out, manifest)
            if name not in completed:
                raise RuntimeError(f"Worker exited without a result for {name}.")
            write_report(out, manifest, completed)
    except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
        write_report(out, manifest, read_completed(out, manifest))
        print(f"[timing] Stopped at {name}. Run the same command to continue. Log: {out / (name + '.log')}",
              file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, manifest, completed)
    print(f"[timing] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override the stable output folder")
    parser.add_argument("--training-run", type=Path, help="completed terminal A/B run")
    parser.add_argument("--replicate", action="store_true", help="replay the original recipes on fresh holdout seeds")
    parser.add_argument("--source-run", type=Path, help="completed original recovery-timing run for --replicate")
    parser.add_argument("--smoke", action="store_true", help="one holdout seed in a separate output folder")
    parser.add_argument("--dry-run", action="store_true", help="print the input manifest on CPU")
    parser.add_argument("--cpu-check", action="store_true", help="test the event logic and resumption on CPU")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report on CPU")
    args = parser.parse_args()
    if args.source_run and not args.replicate:
        parser.error("--source-run requires --replicate")
    if args.replicate and args.training_run:
        parser.error("--replicate takes its checkpoints from --source-run")
    caller = Path(os.environ.get("RECOVERY_TIMING_CALLER", os.getcwd()))
    default_donor = REPO / "experiments/runs/fix6_terminal_ab" / DONOR_NAME
    donor = (caller / args.training_run if args.training_run else default_donor).resolve()
    original = REPO / "experiments/runs/fix6_recovery_timing" / donor.name / "v1"
    source = (caller / args.source_run if args.source_run else original / "main").resolve()
    mode = "smoke" if args.smoke else "main"
    replication_name = "replication" if source.name == "main" else f"{source.name}_replication"
    default = source.with_name(replication_name) / mode if args.replicate else original / mode
    out = (caller / args.out if args.out else default).resolve()
    if args.cpu_check:
        return subprocess.run([sys.executable, "-m", "unittest", "test_cpu"], cwd=HERE).returncode
    if args.report_only:
        old = json.loads((out / "manifest.json").read_text())
        if args.replicate != ("replication" in old):
            parser.error("--replicate must match the run being summarized")
        if "replication" in old:
            freeze_design(out, old["replication"]["design"])
        write_report(out, old, read_completed(out, old))
        print(out / "REPORT.md")
        return 0
    manifest = build_replication(source, args.smoke) if args.replicate else build_manifest(donor, args.smoke)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    return execute(out, manifest)


if __name__ == "__main__":
    sys.exit(main())
