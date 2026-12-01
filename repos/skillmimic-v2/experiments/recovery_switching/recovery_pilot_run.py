"""Freeze and resume the existing-checkpoint recovery pilot on the moderate-transfer starts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from confirm_config import DEFAULT_CONFIRM_OUT, FULL_HORIZON, HERE, REPO, atomic_json, checksum
from confirm_report import collect
from confirm_run import collect_batches, freeze, receipt
from recovery_pilot_report import write_report
from timing_runner import stop


DEFAULT_SOURCE = DEFAULT_CONFIRM_OUT / "main"
DEFAULT_OUT = DEFAULT_CONFIRM_OUT.parent / "stage3_recovery_pilot_v1"
RECOVERY_STEPS = 5
EARLY_STEPS = 30


def prepare(source, smoke):
    path = source / "manifest.json"
    original = json.loads(path.read_text())
    if original["profile"] != "confirm":
        raise ValueError("Select the full moderate-transfer confirmation evaluation.")
    completed = {}
    collect_batches(source, original, completed, execute=False)
    if len(completed) != len(original["jobs"]):
        raise ValueError("The source evaluation is incomplete.")
    _, pairs, _, eligible = collect(original, completed)
    if len(pairs) != original["protocol"]["starts"]:
        raise ValueError("The source evaluation is missing episodes.")
    donor = Path(original["checkpoints"]["terminal"]).parents[3].name
    prior = REPO / "experiments/runs/fix6_recovery_short_handoff" / donor / "v1/main/manifest.json"
    old = json.loads(prior.read_text())
    checkpoints = dict(original["checkpoints"], recovery=old["checkpoints"]["recovery"])
    digests = dict(original["checkpoint_sha256"], recovery=old["checkpoint_sha256"]["recovery"])
    for name, point in checkpoints.items():
        if checksum(point) != digests[name]:
            raise ValueError(f"The {name} checkpoint changed.")
    inputs = dict(original["inputs"])
    for file in ("recovery_short_handoff/short_sim.py", "recovery_ppo/pilot_worker.py"):
        key = f"experiments/{file}"
        inputs[key] = old["inputs"][key]
    for file, digest in inputs.items():
        if checksum(REPO / file) != digest:
            raise ValueError(f"Source code or simulator input changed: {file}.")
    inputs.update({str(file.relative_to(REPO)): checksum(file) for file in HERE.glob("recovery_pilot_*.py")})
    sources = [job for job in original["jobs"] if job["arm"] == "F"]
    if smoke:
        sources = sources[:1]
    seeds = {job["seed"] for job in sources}
    jobs = [dict(job, name=f"seed_{job['seed']}_R5", arm="R5") for job in sources]
    originals = {f"seed_{job['seed']}_R5": completed[job["name"]] for job in sources}
    pairs = [pair for pair in pairs if pair["F"]["seed"] in seeds]
    eligible_ids = sorted(pair["F"]["episode_id"] for pair in eligible if pair["F"]["seed"] in seeds)
    protocol = dict(seeds=sorted(seeds), starts=len(pairs), recovery_steps=RECOVERY_STEPS, horizon=FULL_HORIZON,
                    early_steps=EARLY_STEPS, signal_population="original Fix6 signal; all three states match",
                    comparisons=["R5 minus D0", "R5 minus D5"], main_metrics=["floor_early", "terminal_success"],
                    retry="once per recovery batch with a new signal mismatch; keep the fewer unmatched cases",
                    evaluation="exploratory use of existing source episodes and checkpoint")
    core = {key: original[key] for key in ("geometry", "design", "rng_offset", "train_seed", "env_sha256", "matching_limits")}
    plan = dict(profile="smoke" if smoke else "pilot", protocol=protocol, source=str(source),
                source_manifest_sha256=checksum(path), prior_recovery_manifest_sha256=checksum(prior),
                inputs=inputs, checkpoints=checkpoints, checkpoint_sha256=digests, jobs=jobs,
                source_receipts={data["job"]["name"]: checksum(source / f"{data['job']['name']}.json")
                                 for data in completed.values() if data["job"]["seed"] in seeds},
                references={name: data["trace_sha256"] for name, data in originals.items()},
                eligible_signal_ids=eligible_ids, **core)
    return plan, pairs, originals


def worker(out, job, retry=False):
    name = job["name"]
    argv = [sys.executable, str(HERE / "recovery_pilot_sim.py"), str(out), name]
    if retry:
        argv.append("--retry")
        name += "_retry"
    with (out / f"{name}.log").open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(out, plan, pairs, originals, report_only):
    results = {}
    eligible = set(plan["eligible_signal_ids"])

    def misses(result):
        return sum(row["episode_id"] in eligible and not row["matched_at_decision"] for row in result["rows"])

    code = 0
    for i, job in enumerate(plan["jobs"], 1):
        name = job["name"]
        original = originals[name]
        data = receipt(out, job, original)
        try:
            if data is None and not report_only:
                print(f"[5스텝 복구] 실행 {name} ({i}/{len(plan['jobs'])})", flush=True)
                worker(out, job)
                data = receipt(out, job, original)
                if data is None:
                    raise RuntimeError(f"No receipt for {name}.")
            elif data is not None and not report_only:
                print(f"[5스텝 복구] 재사용 {name}", flush=True)
            if data is None:
                continue
            results[name] = data
            if misses(data):
                retry_job = dict(job, name=f"{name}_retry")
                retry = receipt(out, retry_job, original)
                if retry is None and not report_only:
                    print(f"[5스텝 복구] 상태 일치 재확인 {name}", flush=True)
                    worker(out, job, retry=True)
                    retry = receipt(out, retry_job, original)
                    if retry is None:
                        raise RuntimeError(f"No retry receipt for {name}.")
                if retry is not None and misses(retry) < misses(data):
                    results[name] = retry
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            print(f"[5스텝 복구] 중단. 같은 명령으로 재개할 수 있습니다. {error}", file=sys.stderr, flush=True)
            code = 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
            break
    write_report(out, plan, pairs, results)
    print(out / "REPORT.md")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_OUT / ("smoke" if args.smoke else "main")).resolve()
    manifest = out / "manifest.json"
    saved = json.loads(manifest.read_text()) if args.report_only else None
    source = (caller / args.source_run if args.source_run else Path(saved["source"]) if saved else DEFAULT_SOURCE).resolve()
    plan, pairs, originals = prepare(source, saved["profile"] == "smoke" if saved else args.smoke)
    if args.dry_run:
        print(yaml.safe_dump(plan["protocol"], sort_keys=False))
        return 0
    if saved is None:
        freeze(out, plan)
    elif saved != plan:
        raise ValueError("Pilot inputs changed since the results were written.")
    return execute(out, plan, pairs, originals, args.report_only)


if __name__ == "__main__":
    sys.exit(main())
