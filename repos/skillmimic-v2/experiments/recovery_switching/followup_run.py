"""Run the failure diagnosis and resume three post-handoff repetitions per selected state."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

from confirm_config import DEFAULT_CONFIRM_OUT, HERE, PRIMARY_ARMS, REPO, atomic_json, checksum
from confirm_report import collect
from confirm_run import collect_batches
from followup_report import failures, write_report
from timing_runner import stop


DEFAULT_SOURCE = DEFAULT_CONFIRM_OUT / "main"
DEFAULT_OUT = DEFAULT_CONFIRM_OUT.parent / "stage3_followup_v1"
REPEATS = (1, 2, 3)


def prepare(source):
    original = json.loads((source / "manifest.json").read_text())
    if original["profile"] != "confirm":
        raise ValueError("Select the full held-out comparison as the source.")
    for path, digest in original["inputs"].items():
        if checksum(REPO / path) != digest:
            raise ValueError(f"Source code or simulator input changed: {path}.")
    for name, path in original["checkpoints"].items():
        if checksum(path) != original["checkpoint_sha256"][name]:
            raise ValueError(f"The {name} checkpoint changed.")
    completed = {}
    collect_batches(source, original, completed, execute=False)
    if len(completed) != len(original["jobs"]):
        raise ValueError("The source comparison is incomplete.")
    _, all_pairs, _, matched = collect(original, completed)
    if len(all_pairs) != original["protocol"]["starts"]:
        raise ValueError("The source comparison is missing paired starts.")
    both_failed = []
    cases = []
    slots = defaultdict(list)
    for pair in matched:
        d0, d5 = (pair[arm]["terminal_success"] for arm in PRIMARY_ARMS)
        if not (d0 or d5):
            both_failed.append(pair)
        if d5 and not d0:
            row = pair["F"]
            keys = ("episode_id", "seed", "env", "first_unstable_step", "requested_pulse_frame", "condition")
            cases.append({key: row[key] for key in keys})
            slots[row["seed"]].append(row["env"])
    sources = {value["job"]["name"]: checksum(source / f"{value['job']['name']}.json") for value in completed.values()}
    jobs = []
    for seed, chosen in sorted(slots.items()):
        receipt = completed[f"seed_{seed}_F"]
        for repeat in REPEATS:
            # Retain the original simulation seed; change only the actor's post-handoff random draws.
            action_seed = seed + (repeat + 1) * original["rng_offset"]
            jobs.extend(dict(name=f"seed_{seed}_r{repeat}_{arm}", seed=seed, repeat=repeat, arm=arm,
                             action_seed=action_seed, groups=receipt["job"]["groups"], slots=sorted(chosen),
                             source_sha256=receipt["trace_sha256"]) for arm in PRIMARY_ARMS)
    fields = ("checkpoints", "checkpoint_sha256", "geometry", "design", "rng_offset", "train_seed", "env_sha256", "matching_limits")
    plan = dict(source=str(source), source_manifest_sha256=checksum(source / "manifest.json"),
                source_receipts=sources, cases=cases, jobs=jobs, double_failures=len(both_failed),
                original_matched=len(matched), repeats=list(REPEATS), **{key: original[key] for key in fields},
                inputs={file.name: checksum(file) for file in sorted(HERE.glob("followup_*.py"))})
    return plan, both_failed, completed


def read_receipt(out, job):
    path = out / f"{job['name']}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if (data["job"] != job or data["trace"] != f"{job['name']}.npz"
            or data["trace_sha256"] != checksum(out / data["trace"])
            or [row["env"] for row in data["rows"]] != job["slots"]
            or any(row["seed"] != job["seed"] or row["arm"] != job["arm"] or row["repeat"] != job["repeat"]
                   or row["action_seed"] != job["action_seed"] for row in data["rows"])):
        raise ValueError(f"Invalid repeat receipt {path}.")
    return data


def run_worker(out, job):
    command = [sys.executable, str(HERE / "followup_sim.py"), str(out), job["name"]]
    with (out / f"{job['name']}.log").open("a") as log:
        process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--failure-only", action="store_true")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_OUT).resolve()
    existing = out / "manifest.json"
    if args.report_only and not args.source_run:
        source = Path(json.loads(existing.read_text())["source"])
    else:
        source = (caller / args.source_run if args.source_run else DEFAULT_SOURCE).resolve()
    plan, both_failed, baseline = prepare(source)
    if args.dry_run:
        print(json.dumps(dict(failed_pairs=len(both_failed), selected_states=len(plan["cases"]),
                              batches=len(plan["jobs"]), repeats=plan["repeats"], source=str(source),
                              out=str(out)), indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    if existing.is_file():
        if json.loads(existing.read_text()) != plan:
            raise ValueError("Inputs changed. Use a new follow-up output directory.")
    elif any(out.iterdir()):
        raise ValueError("The output directory must be empty for a new follow-up.")
    else:
        atomic_json(existing, plan)
    diagnosis = failures(out, source, plan, both_failed, baseline)
    results = {job["name"]: data for job in plan["jobs"] if (data := read_receipt(out, job)) is not None}
    write_report(out, plan, diagnosis, results)
    if args.failure_only or args.report_only:
        print(out / "REPORT.md")
        return 0
    code = 0
    for i, job in enumerate(plan["jobs"], 1):
        name = job["name"]
        if name in results:
            print(f"[실패 분석] 완료 배치 재사용 {name}", flush=True)
            continue
        print(f"[실패 분석] 반복 실행 {name} ({i}/{len(plan['jobs'])})", flush=True)
        try:
            run_worker(out, job)
            data = read_receipt(out, job)
            if data is None:
                raise RuntimeError(f"No completion receipt for {name}.")
            results[name] = data
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            print(f"[실패 분석] 중단됐습니다. 같은 명령으로 재개할 수 있습니다. {error}", file=sys.stderr)
            code = 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
            break
    write_report(out, plan, diagnosis, results)
    print(out / "REPORT.md")
    return code


if __name__ == "__main__":
    sys.exit(main())
