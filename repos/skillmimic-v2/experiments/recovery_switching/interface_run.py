"""Freeze, execute, and resume the switching-interface check of the existing B."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from interface_config import DEFAULT_OUT, HERE, REPO, atomic_json, build_plan, checksum
from interface_report import write_report
from timing_runner import stop


def freeze(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Interface-check inputs changed. Use the original inputs or a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory.")
    else:
        atomic_json(manifest, plan)
    path = out / "protocol.yaml"
    protocol = dict(plan["protocol"], checkpoint_sha256=plan["checkpoint_sha256"], layouts=plan["layouts"])
    if path.is_file() and yaml.safe_load(path.read_text()) != protocol:
        raise ValueError("Frozen interface protocol changed.")
    temp = out / "protocol.tmp"
    temp.write_text(yaml.safe_dump(protocol, sort_keys=False))
    temp.replace(path)


def check_env_configs(plan):
    """Rebuild every environment file on CPU and compare it with the original runs."""
    from simulate import L, make_env_config

    iteration = L.load("fix-6")
    with tempfile.TemporaryDirectory() as temp:
        for job in plan["jobs"]:
            bank = job["kind"] == "bank"
            cfg = make_env_config(Path(temp), job, plan, iteration, plan["bank"] if bank else None,
                                  plan["bank_geometry"] if bank else plan["geometry"], 0.0)
            digest = checksum(cfg)
            if (digest != plan["donor_bank_env_sha256"]) if bank else (digest not in plan["env_sha256"]):
                raise ValueError(f"{job['name']}: environment settings differ from the original runs.")


def receipt(out, plan, job, source=None):
    path = out / f"{job['name']}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if job["kind"] == "bank":
        states = plan["protocol"]["post_grasp"]["states"]
        expected = [(seed, env) for seed in job["seeds"] for env in range(states)]
        valid = data["job"] == job and [(row["seed"], row["env"]) for row in data["rows"]] == expected
    else:
        valid = (data["job"] == job and data["trace"] == f"{job['name']}.npz"
                 and data["trace_sha256"] == checksum(out / data["trace"])
                 and [row["env"] for row in data["rows"]] == list(range(job["groups"]))
                 and all(row["arm"] == job["arm"] and row["seed"] == job["seed"] for row in data["rows"]))
    if not valid:
        raise ValueError(f"Invalid receipt {path}.")
    if source is not None and data["source_sha256"] != source["trace_sha256"]:
        raise ValueError(f"Receipt does not pair with the recorded Fix6 run: {path}.")
    return data


def run_worker(out, name):
    command = [sys.executable, str(HERE / "interface_sim.py"), str(out), name]
    with (out / f"{name}.log").open("a") as log:
        worker = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = worker.wait()
        except BaseException:
            stop(worker)
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def execute(out, plan, report_only=False):
    completed = {}
    code = 0
    try:
        for i, job in enumerate(plan["jobs"], 1):
            name = job["name"]
            source = completed.get(f"seed_{job['seed']}_F") if job["kind"] == "branch" else None
            if job["kind"] == "branch" and source is None:
                continue
            data = receipt(out, plan, job, source)
            if data is None and not report_only:
                print(f"[인터페이스 점검] 실행 {name} ({i}/{len(plan['jobs'])})", flush=True)
                run_worker(out, name)
                data = receipt(out, plan, job, source)
                if data is None:
                    raise RuntimeError(f"Missing receipt for {name}.")
            elif data is not None and not report_only:
                print(f"[인터페이스 점검] 재사용 {name}", flush=True)
            if data is not None:
                completed[name] = data
    except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
        print(f"[인터페이스 점검] 중단. 같은 명령으로 재개할 수 있습니다. {error}", file=sys.stderr, flush=True)
        code = 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed)
    print(out / "REPORT.md", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override output directory")
    parser.add_argument("--smoke", action="store_true", help="check the pipeline on one separate seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the frozen protocol on CPU")
    mode.add_argument("--report-only", action="store_true", help="rebuild the saved report on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_OUT / ("smoke" if args.smoke else "main")).resolve()
    if args.report_only:
        return execute(out, json.loads((out / "manifest.json").read_text()), report_only=True)
    plan = build_plan(args.smoke)
    check_env_configs(plan)
    if args.dry_run:
        print(yaml.safe_dump(plan["protocol"], sort_keys=False))
        print(f"jobs: {len(plan['jobs'])}, out: {out}")
        return 0
    freeze(out, plan)
    return execute(out, plan)


if __name__ == "__main__":
    sys.exit(main())
