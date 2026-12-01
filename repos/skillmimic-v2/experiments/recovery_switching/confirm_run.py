"""Freeze, execute, and resume the held-out D0 versus D5 comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from confirm_config import DEFAULT_CONFIRM_OUT, DEFAULT_DEVELOPMENT, HERE, REPO, atomic_json, build_plan, checksum
from confirm_report import collect, video_plan, write_report
from timing_runner import stop


def freeze(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Confirmation inputs changed. Use the original inputs or a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty confirmation output directory.")
    else:
        atomic_json(manifest, plan)
    path = out / "protocol.yaml"
    protocol = dict(plan["protocol"], checkpoint_sha256=plan["checkpoint_sha256"],
                    matching_limits=plan["matching_limits"], design=plan["design"])
    if path.is_file() and yaml.safe_load(path.read_text()) != protocol:
        raise ValueError("Frozen confirmation protocol changed.")
    temp = out / "protocol.tmp"
    temp.write_text(yaml.safe_dump(protocol, sort_keys=False))
    temp.replace(path)


def receipt(out, job, source=None):
    path = out / f"{job['name']}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    expected_ids = [f"{job['seed']}:{slot:03}" for slot in range(job["groups"])]
    if (data["job"] != job or data["trace"] != f"{job['name']}.npz"
            or data["trace_sha256"] != checksum(out / data["trace"])
            or [row["episode_id"] for row in data["rows"]] != expected_ids
            or [case["episode_id"] for case in data["cases"]] != expected_ids
            or any(row["arm"] != job["arm"] for row in data["rows"])):
        raise ValueError(f"Invalid receipt {path}.")
    if source is not None and (data["source_sha256"] != source["trace_sha256"] or data["cases"] != source["cases"]):
        raise ValueError(f"Receipt does not pair with the source: {path}.")
    return data


def run_worker(out, name, mode=None):
    command = [sys.executable, str(HERE / "confirm_sim.py"), str(out), name]
    if mode:
        command.append(f"--{mode}")
    log_name = f"{name}_retry" if mode == "retry" else name
    with (out / f"{log_name}.log").open("a") as log:
        worker = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = worker.wait()
        except BaseException:
            stop(worker)
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def mismatch_count(receipt_data):
    return sum(row["decision_kind"] == "signal" and not row["matched_at_decision"] for row in receipt_data["rows"])


def collect_batches(out, plan, completed, execute):
    for i, job in enumerate(plan["jobs"], 1):
        name = job["name"]
        source = None if job["arm"] == "F" else completed.get(f"seed_{job['seed']}_F")
        if job["arm"] != "F" and source is None:
            continue
        data = receipt(out, job, source)
        if data is None and execute:
            print(f"[확증 평가] 실행 {name} ({i}/{len(plan['jobs'])})", flush=True)
            run_worker(out, name)
            data = receipt(out, job, source)
            if data is None:
                raise RuntimeError(f"Missing receipt for {name}.")
        elif data is not None and execute:
            print(f"[확증 평가] 재사용 {name}", flush=True)
        if data is None:
            continue
        completed[name] = data
        if source is not None and mismatch_count(data):
            retry_job = dict(job, name=f"{name}_retry")
            retry = receipt(out, retry_job, source)
            if retry is None and execute:
                print(f"[확증 평가] 상태가 달라 다시 실행 {name}", flush=True)
                run_worker(out, name, "retry")
                retry = receipt(out, retry_job, source)
                if retry is None:
                    raise RuntimeError(f"Missing receipt for retry {name}.")
            if retry is not None and mismatch_count(retry) < mismatch_count(data):
                completed[name] = retry


def collect_videos(out, plan, completed, execute):
    _, _, _, matched = collect(plan, completed)
    specs = video_plan(matched, completed)
    path = out / "video_plan.json"
    if execute:
        atomic_json(path, specs)
    clips = []
    for name, spec in specs.items():
        receipt_path = out / f"{name}.json"
        if not receipt_path.is_file() and execute:
            print(f"[확증 평가] 영상 {name}", flush=True)
            run_worker(out, name, "video")
        if not receipt_path.is_file():
            continue
        data = json.loads(receipt_path.read_text())
        original = json.loads((out / f"{spec['receipt']}.json").read_text())
        if (data["spec"] != spec or data["headless_sha256"] != original["trace_sha256"]
                or len(data["clips"]) != len(spec["slots"])
                or any(checksum(out / clip["path"]) != clip["sha256"] for clip in data["clips"])):
            raise ValueError(f"Video receipt does not match the current selection: {name}.")
        clips.extend(data["clips"])
    return clips


def execute(out, plan, report_only=False, no_video=False):
    completed = {}
    clips = []
    code = 0
    try:
        collect_batches(out, plan, completed, execute=not report_only)
        if len(completed) == len(plan["jobs"]) and plan["profile"] == "confirm":
            clips = collect_videos(out, plan, completed, execute=not (report_only or no_video))
    except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
        print(f"[확증 평가] 중단. 같은 명령으로 재개할 수 있습니다. {error}", file=sys.stderr, flush=True)
        code = 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
    write_report(out, plan, completed, clips)
    print(out / "REPORT.md", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, help="completed development output")
    parser.add_argument("--out", type=Path, help="override output directory")
    parser.add_argument("--smoke", action="store_true", help="check the confirmation pipeline on a separate seed")
    parser.add_argument("--no-video", action="store_true", help="generate the numerical report without camera capture")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the frozen protocol on CPU")
    mode.add_argument("--report-only", action="store_true", help="rebuild the saved report on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else DEFAULT_CONFIRM_OUT / ("smoke" if args.smoke else "main")).resolve()
    if args.report_only:
        plan = json.loads((out / "manifest.json").read_text())
        return execute(out, plan, report_only=True)
    development = (caller / args.development if args.development else DEFAULT_DEVELOPMENT).resolve()
    plan = build_plan(development, args.smoke)
    if args.dry_run:
        print(yaml.safe_dump(plan["protocol"], sort_keys=False))
        return 0
    freeze(out, plan)
    return execute(out, plan, no_video=args.no_video)


if __name__ == "__main__":
    sys.exit(main())
