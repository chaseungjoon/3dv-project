"""Run the step-1 terminal diagnosis: GPU replicate jobs (resumable), then the CPU analysis and report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import diag_config as C

JOB_MINUTES = 0.45
BUDGET_STOP = 75


def done(out, job):
    path = C.receipt_path(out, job)
    if not path.is_file():
        return False
    receipt = json.loads(path.read_text())
    if receipt["job"] != job or C.checksum(out / receipt["trace"]) != receipt["trace_sha256"]:
        raise ValueError(f"Invalid receipt {path}. Delete it and its trace to rerun the job.")
    return True


def run_job(out, job):
    log = out / "logs" / f"{job['name']}.log"
    log.parent.mkdir(exist_ok=True)
    command = [sys.executable, str(C.HERE / "diag_sim.py"), str(out), job["name"]]
    with log.open("a") as stream:
        worker = subprocess.Popen(command, cwd=C.REPO, stdout=stream, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            status = worker.wait()
        except BaseException:
            worker.terminate()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)
    if not C.receipt_path(out, job).is_file():
        raise RuntimeError(f"{job['name']} exited without a receipt. See {log}.")


def write_report(out, plan):
    # Imported late so a long GPU run uses the analysis code present when it finishes.
    from diag_analysis import write_report as write
    write(out, plan)


def execute(out, plan, budget_min):
    began = time.monotonic()
    pending = [job for job in plan["jobs"] if not done(out, job)]
    code = 0
    try:
        for i, job in enumerate(pending, 1):
            elapsed = (time.monotonic() - began) / 60
            if i > 1 and budget_min and elapsed + JOB_MINUTES > budget_min:
                print(f"[진단] {elapsed:.0f}분 사용. 시간 한도로 멈춥니다. 같은 명령으로 이어서 실행하세요.", flush=True)
                code = BUDGET_STOP
                break
            print(f"[진단] {job['name']} ({i}/{len(pending)} 남음, {elapsed:.1f}분)", flush=True)
            run_job(out, job)
    except (KeyboardInterrupt, subprocess.CalledProcessError, RuntimeError) as error:
        print(f"[진단] 중단: {error}. 같은 명령으로 재개할 수 있습니다.", file=sys.stderr, flush=True)
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
    write_report(out, plan)
    print(out / "REPORT.md", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override the output directory")
    parser.add_argument("--smoke", action="store_true", help="two replicate jobs on one evaluation seed")
    parser.add_argument("--budget-minutes", type=float, default=0.0,
                        help="stop before a job that would exceed this many minutes (0 = no limit)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="check inputs and print the job count on CPU")
    mode.add_argument("--report-only", action="store_true", help="rebuild the analysis and REPORT.md on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else C.DEFAULT_OUT / ("smoke" if args.smoke else "main")).resolve()
    if args.report_only:
        write_report(out, json.loads((out / "manifest.json").read_text()))
        print(out / "REPORT.md")
        return 0
    plan = C.build_plan(args.smoke)
    if args.dry_run:
        print(json.dumps(dict(question=plan["question"], rules=plan["rules"], jobs=len(plan["jobs"]),
                              estimate_minutes=round(len(plan["jobs"]) * JOB_MINUTES)), indent=2, ensure_ascii=False))
        if (out / "manifest.json").is_file():
            C.freeze(out, plan)
            print(f"[진단] 기존 출력과 설정 일치: {out}", file=sys.stderr)
        return 0
    C.freeze(out, plan)
    return execute(out, plan, args.budget_minutes)


if __name__ == "__main__":
    sys.exit(main())
