"""Evaluate the terminal handoff, automatically reusing complete seed batches."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from protocol import ARMS, DONOR_NAME, HERE, REPO, atomic_json, checksum, jobs
from summarize import write_report

sys.path.insert(0, str(REPO / "environment_iteration/src"))
import iterlib as L


def build_manifest(training_run, smoke):
    origin = json.loads((training_run / "manifest.json").read_text())
    audit = json.loads((training_run / "train_terminal.json").read_text())
    evaluation = json.loads((training_run / "summary.json").read_text())
    if origin["profile"] != "main" or evaluation["stages_done"] != evaluation["stages_total"]:
        raise ValueError("Select a completed main terminal A/B run.")
    baseline = L.checkpoint_at(L.paths("fix-6")["run_dir"], origin["source_epoch"])
    if baseline is None:
        raise FileNotFoundError("Original Fix6 checkpoint was not found.")
    terminal = training_run / "training/terminal/nn" / Path(audit["checkpoint"]).name
    checkpoints = {"fix6": str(baseline), "terminal": str(terminal)}
    sha = {arm: checksum(path) for arm, path in checkpoints.items()}
    expected = origin["inputs"][L.rel(origin["checkpoint"])]
    if sha["fix6"] != expected or sha["terminal"] != audit["sha256"]:
        raise ValueError("An input checkpoint does not match the finished A/B run.")
    geometry = json.loads((training_run / "capture_test.json").read_text())["geometry"]
    # Freeze the actual simulator, model and evaluator content. Git-only changes are provenance.
    inputs = [REPO / name for name in origin["inputs"]
              if name not in (L.rel(origin["checkpoint"]), "experiments/terminal_ab/run.py",
                              "experiments/terminal_ab/test_cpu.py")]
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "skillmimic", "environment_iteration/src"], cwd=REPO)
    inputs.extend(REPO / os.fsdecode(name) for name in paths.split(b"\0")
                  if name.endswith((b".py", b".xml", b".urdf", b".obj", b".yaml")))
    inputs.extend(p for p in HERE.glob("*.py") if p.name != "test_cpu.py")
    return dict(profile="smoke" if smoke else "main", training_run=str(training_run), checkpoints=checkpoints,
                checkpoint_sha256=sha, geometry=geometry, train_seed=origin["train_seed"],
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                inputs={L.rel(str(path)): checksum(path) for path in sorted(set(inputs))}, jobs=jobs(smoke))


def run_identity(manifest):
    return {key: value for key, value in manifest.items() if key != "git_commit"}


def read_completed(out, manifest):
    completed = {}
    for job in manifest["jobs"]:
        file = out / (job["name"] + ".json")
        if not file.is_file():
            continue
        data = json.loads(file.read_text())
        keys = {(row["env"], row["arm"]) for row in data["rows"]}
        expected = {(env, arm) for env in range(job["groups"]) for arm in ARMS}
        if (data["job"] != job or not (out / data["trace"]).is_file()
                or keys != expected or len(keys) != len(data["rows"])
                or any(row["seed"] != job["seed"] or row["cell"] != job["cell"] for row in data["rows"])):
            raise ValueError(f"Incomplete or inconsistent result in {file}.")
        completed[job["name"]] = data
    return completed


def stop(process):
    for member, grace in ((signal.SIGINT, 5), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, member)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def run_worker(out, name):
    argv = [sys.executable, str(HERE / "simulate.py"), "--out", str(out), "--job", name]
    with (out / (name + ".log")).open("a") as stream:
        process = subprocess.Popen(argv, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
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
        existing = json.loads(path.read_text())
        if run_identity(existing) != run_identity(manifest):
            changed = sorted(key for key in run_identity(existing).keys() | run_identity(manifest).keys()
                             if key != "git_commit" and existing.get(key) != manifest.get(key))
            raise ValueError(f"Run inputs changed ({', '.join(changed)}). Use a fresh --out for new conditions.")
        manifest = existing
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory for a new evaluation.")
    else:
        atomic_json(path, manifest)
    print(f"[handoff] Output: {out}", flush=True)
    completed = read_completed(out, manifest)
    for job in manifest["jobs"]:
        name = job["name"]
        if name in completed:
            print(f"[handoff] Reusing {name}", flush=True)
            continue
        print(f"[handoff] Running {name} ({len(completed)+1}/{len(manifest['jobs'])})", flush=True)
        try:
            worker(out, name)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, manifest, read_completed(out, manifest))
            print(f"[handoff] Stopped at {name}. Run the same command to continue. See {out / (name + '.log')}.",
                  file=sys.stderr, flush=True)
            return 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
        completed = read_completed(out, manifest)
        if name not in completed:
            raise RuntimeError(f"Worker exited without a result for {name}.")
        write_report(out, manifest, completed)
    write_report(out, manifest, completed)
    print(f"[handoff] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="result folder, default is stable across reruns")
    parser.add_argument("--training-run", type=Path, help="completed terminal A/B output (defaults to the reviewed run)")
    parser.add_argument("--smoke", action="store_true", help="one seed per condition, separate resumable folder")
    parser.add_argument("--dry-run", action="store_true", help="print the frozen batch plan on CPU")
    parser.add_argument("--cpu-check", action="store_true", help="check handoff gating, reporting, and resume without GPUs")
    parser.add_argument("--report-only", action="store_true", help="regenerate the report from completed batches")
    args = parser.parse_args()
    caller = Path(os.environ.get("TERMINAL_HANDOFF_CALLER", os.getcwd()))
    default_donor = REPO / "experiments/runs/fix6_terminal_ab" / DONOR_NAME
    donor = (caller / args.training_run if args.training_run else default_donor).resolve()
    default_out = REPO / "experiments/runs/fix6_terminal_handoff" / donor.name / "v1" / ("smoke" if args.smoke else "main")
    out = (caller / args.out if args.out else default_out).resolve()
    if args.cpu_check:
        return subprocess.run([sys.executable, "-m", "unittest", "test_cpu"], cwd=HERE).returncode
    if args.report_only:
        manifest = json.loads((out / "manifest.json").read_text())
        write_report(out, manifest, read_completed(out, manifest))
        print(out / "REPORT.md")
        return 0
    manifest = build_manifest(donor, args.smoke)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    return execute(out, manifest)


if __name__ == "__main__":
    sys.exit(main())
