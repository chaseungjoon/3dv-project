"""Run or resume the one-day Fix6 recovery pilot. Each worker owns one Isaac Gym instance."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "environment_iteration/src"))
import iterlib as L

HORIZON = 300
EPOCH = 3000
ARM_NAMES = ("continue", "current", "earlier", "later", "continue_duplicate")


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def checkpoint():
    path = L.checkpoint_at(L.paths("fix-6")["run_dir"], EPOCH)
    if path is None:
        raise SystemExit("Missing Fix6 training-seed 0 epoch 3000 checkpoint. See BASELINE.md.")
    return Path(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(args, jobs):
    it = L.load("fix-6")
    files = [checkpoint(), Path(it["cfg_env"]), Path(it["cfg_train"]),
             Path(it["common_args"][it["common_args"].index("--hist_ckpt") + 1]),
             Path("environment_iteration/iterations/fix-6/iteration.json"),
             Path("environment_iteration/protocol.json"), Path(it["motion_file"]),
             Path("environment_iteration/src/rollout.py"), Path("environment_iteration/src/metrics.py")]
    files.extend(p for p in sorted(HERE.glob("*.py")))
    inputs = {}
    for path in files:
        if path.is_dir():
            inputs.update({str(child): sha256(child) for child in sorted(path.iterdir()) if child.is_file()})
        else:
            inputs[str(path)] = sha256(path)
    return {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint": str(checkpoint()), "sha256": inputs, "horizon": HORIZON,
        "arms": ARM_NAMES, "profile": "smoke" if args.smoke else "one-day",
        "jobs": jobs,
    }


def jobs_for(args):
    jobs = [dict(name="baseline", kind="baseline", seed=101, groups=8 if args.smoke else 32)]
    for start in (45, 85):
        jobs.append(dict(name=f"reference_{start}", kind="reference", start=start, seed=104,
                         groups=8 if args.smoke else 64))
    # Smoke seeds belong to development. Keep the main test pool out of all smoke jobs.
    split_seeds = (("dev", 7001), ("test", 8001)) if args.smoke else (("dev", 1001), ("test", 42001))
    for split, initial_seed in split_seeds:
        for mode, offset in (("natural", 0), ("impulse", 100)):
            for shard in range(args.shards):
                jobs.append(dict(name=f"{split}_{mode}_{shard:02d}", kind="paired", split=split, mode=mode,
                                 seed=initial_seed + offset + shard, groups=args.groups, trials=args.trials,
                                 initial_perturb=(mode == "natural" and
                                                  (shard % 3 == 2 or (args.smoke and split == "dev")))))
    return jobs


def run_suite(args, out):
    from report import write_report

    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(args)
    definition = manifest(args, jobs)
    existing = out / "manifest.json"
    if existing.exists():
        recorded = json.loads(existing.read_text())
        if recorded != json.loads(json.dumps(definition)):
            raise SystemExit("Run configuration or input hashes have changed. Choose a new --out.")
    else:
        if any(out.iterdir()):
            raise SystemExit("Output folder already contains files without a run manifest. Choose a new --out.")
        atomic_json(existing, definition)
    deadline = time.monotonic() + args.budget_hours * 3600
    print(f"[mvp] Output: {out}", flush=True)
    state = "complete"
    try:
        for job in jobs:
            name = job["name"]
            if (out / f"{name}.json").is_file():
                print(f"[mvp] Reusing {name}", flush=True)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                state = "time budget reached"
                break
            print(f"[mvp] Running {name} (log: {name}.log)", flush=True)
            output_log = out / f"{name}.log"
            try:
                with output_log.open("a") as log:
                    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", name,
                                    "--out", str(out)], cwd=REPO, check=True, timeout=remaining,
                                   stdout=log, stderr=subprocess.STDOUT)
            except subprocess.TimeoutExpired:
                state = f"time budget reached during {name}"
                break
            if not (out / f"{name}.json").is_file():
                raise RuntimeError(f"{name} exited without a result. See {output_log}.")
            if name == "reference_85":
                write_report(out, "nominal evaluation complete")
    except KeyboardInterrupt:
        state = "interrupted"
    except subprocess.CalledProcessError as error:
        state = f"worker failed ({name}, exit {error.returncode})"
        print(f"[mvp] {state}. See {out / (name + '.log')}", file=sys.stderr)
    except BaseException:
        write_report(out, "failed")
        raise
    write_report(out, state)
    print(f"[mvp] {state}. Report: {out / 'REPORT.md'}", flush=True)
    return 0 if state == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="small GPU pipeline check, no research verdict")
    parser.add_argument("--out", type=Path, help="output directory, reuse with the same configuration to resume")
    parser.add_argument("--budget-hours", type=float, default=23.0, help="per-invocation wall-clock cap (default 23)")
    parser.add_argument("--groups", type=int, help="independent rollout prefixes per paired worker (default 24)")
    parser.add_argument("--trials", type=int, help="stochastic continuations per prefix/candidate (default 8)")
    parser.add_argument("--shards", type=int, help="batches per split and perturbation condition (default 6)")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report on CPU from --out")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.out is None and (args.worker or args.report_only):
        parser.error("--out is required for this mode")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    default = REPO / "experiments/runs/fix6_recoverability" / f"mvp_{stamp}"
    invocation_dir = Path(os.environ.get("RECOVERABILITY_RUN_CWD", os.getcwd()))
    out = (invocation_dir / args.out if args.out is not None else default).resolve()
    if args.worker:
        from simulation import run_worker
        definition = json.loads((out / "manifest.json").read_text())
        job = next(job for job in definition["jobs"] if job["name"] == args.worker)
        run_worker(Path(definition["checkpoint"]), out, job, definition["profile"] == "smoke")
        return 0
    if args.report_only:
        from report import write_report
        write_report(out)
        print(out / "REPORT.md")
        return 0
    args.groups = args.groups if args.groups is not None else (3 if args.smoke else 24)
    args.trials = args.trials if args.trials is not None else (2 if args.smoke else 8)
    args.shards = args.shards if args.shards is not None else (1 if args.smoke else 6)
    if not (0 < args.budget_hours <= 24 and args.groups >= 2 and args.trials >= 2 and 1 <= args.shards <= 90):
        parser.error("use 0 < budget-hours <= 24, groups >= 2, trials >= 2 and 1 <= shards <= 90")
    if args.groups * args.trials * len(ARM_NAMES) > 2048:
        parser.error("groups × trials × arms exceeds the existing Fix6 2048-environment budget")
    return run_suite(args, out)


if __name__ == "__main__":
    sys.exit(main())
