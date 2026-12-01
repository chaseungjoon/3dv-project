"""Prepare, verify, run, and resume the stage-2 development evaluation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from delay_config import DEFAULT_OUT, DEFAULT_SOURCE, HERE, REPO, atomic_json, build_plan, checksum
from delay_report import write_report
from timing_runner import stop


def read_receipt(out, plan, job):
    path = out / f"{job['name']}.json"
    if not path.is_file():
        return None
    receipt = json.loads(path.read_text())
    expected = [case["episode_id"] for case in plan["cases"] if case["seed"] == job["seed"]]
    if (receipt["job"] != job or [row["episode_id"] for row in receipt["rows"]] != expected
            or any(row["arm"] != job["arm"] for row in receipt["rows"])
            or receipt["source_sha256"] != plan["baselines"][str(job["seed"])]["fix6"]["trace_sha256"]
            or receipt["trace_sha256"] != checksum(out / f"{job['name']}.npz")):
        raise ValueError(f"Invalid completion receipt: {path}.")
    return receipt


def run_worker(out, job):
    name = job["name"]
    argv = [sys.executable, str(HERE / "delay_sim.py"), str(out), name]
    with (out / f"{name}.log").open("a") as log:
        process = subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
        except BaseException:
            stop(process)
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(out, plan, reuse=None):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Inputs or settings changed. Use the original inputs or a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory for a new run.")
    else:
        atomic_json(path, plan)

    completed = {}
    print(f"[지연 실험] 출력: {out}", flush=True)
    for job in plan["jobs"]:
        name = job["name"]
        try:
            receipt = read_receipt(out, plan, job)
            if receipt is not None:
                print(f"[지연 실험] 완료 배치 재사용 {name}", flush=True)
            else:
                smoke_dir, smoke_completed = reuse if reuse else (None, {})
                if name in smoke_completed:
                    print(f"[지연 실험] 소규모 검증 배치 재사용 {name}", flush=True)
                    trace = out / f"{name}.npz"
                    temporary = out / f".{name}.copy.npz"
                    shutil.copyfile(smoke_dir / trace.name, temporary)
                    temporary.replace(trace)
                    atomic_json(out / f"{name}.json", smoke_completed[name])
                else:
                    print(f"[지연 실험] 실행 {name} ({len(completed) + 1}/{len(plan['jobs'])})", flush=True)
                    run_worker(out, job)
                receipt = read_receipt(out, plan, job)
                if receipt is None:
                    raise RuntimeError(f"No completion receipt for {name}.")
            completed[name] = receipt
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write_report(out, plan, completed)
            print(f"[지연 실험] {name}에서 중단됐습니다. 같은 명령으로 재개할 수 있습니다. 로그: {out / (name + '.log')}",
                  file=sys.stderr, flush=True)
            return (130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)), completed

    report = write_report(out, plan, completed)
    print(f"[지연 실험] 보고서: {out / 'REPORT.md'}", flush=True)
    return (2 if report["warnings"] else 0), completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, help="completed stage-1 transfer evaluation")
    parser.add_argument("--out", type=Path, help="override the stable output folder")
    parser.add_argument("--smoke", action="store_true", help="verify one seed and all eight arms")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the plan summary on CPU")
    mode.add_argument("--report-only", action="store_true", help="rebuild saved reports on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    source = (caller / args.source_run if args.source_run else DEFAULT_SOURCE).resolve()
    out = (caller / args.out if args.out else DEFAULT_OUT / ("smoke" if args.smoke else "development")).resolve()
    if args.report_only:
        plan = json.loads((out / "manifest.json").read_text())
        completed = {job["name"]: receipt for job in plan["jobs"] if (receipt := read_receipt(out, plan, job))}
        report = write_report(out, plan, completed)
        print(out / "REPORT.md")
        return 2 if report["warnings"] else 0

    plan = build_plan(source, args.smoke)
    if args.dry_run:
        selected = [case for case in plan["cases"] if case["selected"]]
        print(json.dumps(dict(profile=plan["profile"], source=str(source), output=str(out),
                              batches=len(plan["jobs"]), seeds=sorted(plan["baselines"]),
                              selected=len(selected), recovered=sum(row["stable_within_60"] for row in selected),
                              requested_frames=sorted({row["requested_pulse_frame"] for row in selected})), indent=2))
        return 0
    if args.smoke:
        return execute(out, plan)[0]

    smoke_dir = out.with_name(f"{out.name}_smoke") if args.out else DEFAULT_OUT / "smoke"
    smoke_plan = build_plan(source, smoke=True)
    status, completed = execute(smoke_dir, smoke_plan)
    if status:
        return status
    return execute(out, plan, reuse=(smoke_dir, completed))[0]


if __name__ == "__main__":
    sys.exit(main())
