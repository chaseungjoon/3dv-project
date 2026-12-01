"""Prepare, resume, and report the paired intervention using a locked distance alarm."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import yaml

from confirm_config import HERE, REPO, checksum
from confirm_run import freeze, receipt
from grip_warning_analysis import DEFAULT_CHECK, DEFAULT_OUT as WARNING_OUT
from recovery_trace_analysis import read_json
from timing_runner import stop
from warning_replay_report import write_report


DEFAULT_OUT = WARNING_OUT.parent / "stage3_grip_warning_replay_v1"


def prepare(source, warnings, smoke):
    base = read_json(source / "manifest.json")
    frozen_path = warnings / "manifest.json"
    frozen = read_json(frozen_path)
    if base["profile"] != "confirm" or frozen["selected"] is None:
        raise ValueError("Select a complete Fix6 source and a frozen warning rule.")
    rule = frozen["selected"]["rule"]
    if rule["descent_m_s"] is not None:
        raise ValueError("This replay requires the frozen wrist distance rule.")
    if checksum(HERE / "grip_warning_analysis.py") != frozen["script_sha256"]:
        raise ValueError("The alarm implementation changed since its threshold was selected.")
    originals = [job for job in base["jobs"] if job["arm"] == "F"]
    if sorted(job["seed"] for job in originals) != frozen["comparison_seeds"]:
        raise ValueError("The replay does not use the alarm evaluation's seeds.")
    if smoke:
        originals = originals[:1]
    with (warnings / "episodes.csv").open(newline="") as stream:
        saved_alarms = {row["episode_id"]: row for row in csv.DictReader(stream) if row["split"] == "comparison"}
    references, eligible = {}, {}
    fixed_sources = {}
    for job in originals:
        result = receipt(source, job)
        if result is None or frozen["sources"][str(source / result["trace"])] != result["trace_sha256"]:
            raise ValueError(f"The original Fix6 input differs for {job['name']}.")
        seed = str(job["seed"])
        references[seed] = result["trace_sha256"]
        expected = []
        for row in result["rows"]:
            audit = saved_alarms.get(row["episode_id"])
            if bool(audit) != (row["impulse_step"] is not None):
                raise ValueError("The recorded force cohort differs from the alarm evaluation.")
            step = int(audit["new_warning"]) if audit and audit["new_warning"] else -1
            expected.append(step)
        eligible[seed] = expected
        fixed_sources[seed] = result
    jobs = [dict(job, arm=arm, name=f"seed_{job['seed']}_{arm}") for job in originals for arm in ("D0","alarm")]
    for relpath, digest in base["inputs"].items():
        if checksum(REPO / relpath) != digest:
            raise ValueError(f"A required simulator input changed: {relpath}.")
    for name, path in base["checkpoints"].items():
        if checksum(path) != base["checkpoint_sha256"][name]:
            raise ValueError(f"The {name} checkpoint changed.")
    parameters = dict(rule=rule, starts=sum(job["groups"] for job in originals), seeds=sorted(int(seed) for seed in references),
                      reference_alarm_count=sum(step>=0 for steps in eligible.values() for step in steps),
                      control_dt_s=frozen["control_dt_s"], comparison="original D0 versus D0 plus earlier frozen alarm",
                      retry="one retry of alert arm if any originally alerted episode fails the state check")
    fields = ("checkpoints","checkpoint_sha256","geometry","env_sha256","train_seed","design","matching_limits","rng_offset")
    plan = dict(profile="smoke" if smoke else "warning_replay", protocol=parameters, source=str(source), warning=str(warnings),
                warning_manifest_sha256=checksum(frozen_path), warning_episodes_sha256=checksum(warnings / "episodes.csv"),
                source_manifest_sha256=checksum(source / "manifest.json"), references=references, expected_warnings=eligible,
                jobs=jobs, inputs={file.name:checksum(file) for file in sorted(HERE.glob("warning_replay_*.py"))},
                **{key:base[key] for key in fields})
    return plan, fixed_sources


def run_worker(out, job, retry=False):
    name = job["name"]
    command = [sys.executable, str(HERE / "warning_replay_sim.py"), str(out), name]
    if retry:
        command.append("--retry")
        name += "_retry"
    with (out / f"{name}.log").open("a") as log:
        process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def execute(out, plan, fixed_sources, report_only):
    results = {}

    def mismatch_count(result):
        return sum(row["alarm_step"] is not None and not row["matched_at_decision"] for row in result["rows"])

    code = 0
    for i, job in enumerate(plan["jobs"], 1):
        name, seed = job["name"], job["seed"]
        original = fixed_sources[str(seed)]
        compare = job["arm"] == "alarm"
        try:
            entry = receipt(out, job, original)
            if entry is None and not report_only:
                print(f"[조기 전환 재생] 실행 {name} ({i}/{len(plan['jobs'])})", flush=True)
                run_worker(out, job)
                entry = receipt(out, job, original)
                if entry is None:
                    raise RuntimeError(f"No receipt for {name}.")
            elif entry is not None and not report_only:
                print(f"[조기 전환 재생] 재사용 {name}", flush=True)
            if entry is None:
                continue
            if compare:
                baseline = results[f"seed_{seed}_D0"]["trace_sha256"]
                if baseline != entry["baseline_sha256"]:
                    raise ValueError("The replay audit used a different baseline trace.")
                if mismatch_count(entry):
                    retry_job = dict(job, name=f"{name}_retry")
                    retry = receipt(out, retry_job, original)
                    if retry is None and not report_only:
                        print(f"[조기 전환 재생] 상태 일치 재확인 {name}", flush=True)
                        run_worker(out, job, retry=True)
                        retry = receipt(out, retry_job, original)
                        if retry is None:
                            raise RuntimeError(f"No receipt for {retry_job['name']}.")
                    if retry is not None:
                        if retry["baseline_sha256"] != baseline:
                            raise ValueError("The retried audit used a different baseline trace.")
                        if mismatch_count(retry) < mismatch_count(entry):
                            entry = retry
            results[name] = entry
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            print(f"[조기 전환 재생] 중단. 같은 명령으로 재개할 수 있습니다. {error}", file=sys.stderr, flush=True)
            code = 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
            break
    write_report(out, plan, results)
    print(out / "REPORT.md")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--warning-run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_OUT / ("smoke" if args.smoke else "main")).resolve()
    saved = read_json(out / "manifest.json") if args.report_only else None
    source = (caller / args.source_run if args.source_run else Path(saved["source"]) if saved else DEFAULT_CHECK).resolve()
    warning = (caller / args.warning_run if args.warning_run else Path(saved["warning"]) if saved else WARNING_OUT).resolve()
    plan, fixed_sources = prepare(source, warning, saved["profile"] == "smoke" if saved else args.smoke)
    if args.dry_run:
        print(yaml.safe_dump(plan["protocol"], sort_keys=False))
        return 0
    if saved is None:
        freeze(out, plan)
    elif saved != plan:
        raise ValueError("Replay inputs changed since the results were written.")
    return execute(out, plan, fixed_sources, args.report_only)


if __name__ == "__main__":
    sys.exit(main())
