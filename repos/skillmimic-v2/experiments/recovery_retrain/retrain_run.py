"""Run the B retraining comparison in resumable, time-limited segments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import retrain_config as C
from retrain_bank import build, needed_captures, prepare_training
from retrain_report import write_report


ESTIMATE_MIN = {"main": dict(capture=0.6, bank=0.2, d0=0.5, train=16.0, post=1.0),
                "smoke": dict(capture=0.6, bank=0.2, d0=0.5, train=2.0, post=1.0)}
BUDGET_STOP = 75


def done(out, job):
    path = C.receipt_path(out, job)
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    if job["kind"] == "d0" and (data["job"] != job or C.checksum(out / data["trace"]) != data["trace_sha256"]):
        raise ValueError(f"Invalid receipt {path}.")
    return True


def skipped(out, plan, job):
    """Capture seeds after the frozen stopping point are never run."""
    if job["kind"] != "capture" or done(out, job):
        return False
    following = needed_captures(out, plan)
    return following is None or following["name"] != job["name"]


def subprocess_job(out, job):
    if job["kind"] in ("train", "post"):
        folder = C.train_dir(out, job["policy"])
        name = "train_terminal" if job["kind"] == "train" else "eval_terminal_post"
        command = [sys.executable, str(C.TERMINAL_WORKER), "--out", str(folder), "--job", name]
        log = folder / f"{name}.log"
    else:
        command = [sys.executable, str(C.HERE / "retrain_sim.py"), str(out), job["name"]]
        log = out / "logs" / f"{job['name']}.log"
        log.parent.mkdir(exist_ok=True)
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


def execute(out, plan, budget_min):
    began = time.monotonic()
    estimates = ESTIMATE_MIN[plan["profile"]]
    ran, code = 0, 0
    try:
        for i, job in enumerate(plan["jobs"], 1):
            if done(out, job) or skipped(out, plan, job):
                continue
            elapsed = (time.monotonic() - began) / 60
            if ran and budget_min and elapsed + estimates[job["kind"]] > budget_min:
                print(f"[재학습] {elapsed:.0f}분 사용. 시간 한도로 멈춥니다. 같은 명령으로 이어서 실행하세요.", flush=True)
                code = BUDGET_STOP
                break
            print(f"[재학습] {job['name']} ({i}/{len(plan['jobs'])}, {elapsed:.1f}분)", flush=True)
            if job["kind"] == "bank":
                build(out, plan)
            else:
                if job["kind"] == "train":
                    prepare_training(out, plan, job)
                subprocess_job(out, job)
            ran += 1
    except (KeyboardInterrupt, subprocess.CalledProcessError, RuntimeError) as error:
        print(f"[재학습] 중단: {error}. 같은 명령으로 재개할 수 있습니다.", file=sys.stderr, flush=True)
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
    write_report(out, plan)
    print(out / "REPORT.md", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override the output directory")
    parser.add_argument("--smoke", action="store_true", help="1 capture seed, 8+8 states, 2 PPO epochs, 1 eval seed")
    parser.add_argument("--budget-minutes", type=float, default=30.0,
                        help="stop before a job that would exceed this many minutes (0 = no limit)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the frozen protocol and job counts on CPU")
    mode.add_argument("--report-only", action="store_true", help="rebuild REPORT.md on CPU")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    out = (caller / args.out if args.out else C.DEFAULT_OUT / ("smoke" if args.smoke else "main")).resolve()
    if args.report_only:
        write_report(out, json.loads((out / "manifest.json").read_text()))
        print(out / "REPORT.md")
        return 0
    plan = C.build_plan(args.smoke)
    if args.dry_run:
        counts = {}
        for job in plan["jobs"]:
            counts[job["kind"]] = counts.get(job["kind"], 0) + 1
        print(json.dumps(dict(protocol=plan["protocol"], budget=plan["budget"], jobs=counts,
                              policies=plan["policies"]), indent=2, ensure_ascii=False))
        if (out / "manifest.json").is_file():
            C.freeze(out, plan)
            print(f"[재학습] 기존 출력과 설정 일치: {out}", file=sys.stderr)
        return 0
    C.freeze(out, plan)
    return execute(out, plan, args.budget_minutes)


if __name__ == "__main__":
    sys.exit(main())
