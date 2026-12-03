"""Run steps 2 and 3 (near-goal start states, then one reward change) in resumable, time-limited segments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import ts_config as C

ESTIMATE_MIN = {"main": dict(capture=0.5, bank=0.2, d0=0.4, train=16.0, post=1.0),
                "smoke": dict(capture=0.5, bank=0.2, d0=0.4, train=2.0, post=1.0)}
BUDGET_STOP = 75


def done(out, job):
    path = C.receipt_path(out, job)
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    if job["kind"] == "d0" and (data["job"] != job or C.checksum(out / data["trace"]) != data["trace_sha256"]):
        raise ValueError(f"Invalid receipt {path}.")
    if job["kind"] == "capture" and (data["job"] != job or C.checksum(out / data["file"]) != data["sha256"]):
        raise ValueError(f"Invalid receipt {path}.")
    return True


def subprocess_job(out, job):
    if job["kind"] in ("train", "post"):
        folder = C.train_dir(out, job["policy"])
        name = "train_terminal" if job["kind"] == "train" else "eval_terminal_post"
        command = [sys.executable, str(C.TRAIN_WRAPPER), "--out", str(folder), "--job", name]
        log = folder / f"{name}.log"
    else:
        command = [sys.executable, str(C.HERE / "ts_sim.py"), str(out), job["name"]]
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


def write_report(out, plan):
    # Imported late so a long GPU run uses the report code present when it finishes.
    from ts_report import write_report as write
    write(out, plan)


def execute(out, plan, budget_min):
    from ts_bank import build, prepare_training
    began = time.monotonic()
    estimates = ESTIMATE_MIN[plan["profile"]]
    ran, code = 0, 0
    try:
        for i, job in enumerate(plan["jobs"], 1):
            if done(out, job):
                continue
            elapsed = (time.monotonic() - began) / 60
            if ran and budget_min and elapsed + estimates[job["kind"]] > budget_min:
                print(f"[종단 시작] {elapsed:.0f}분 사용. 시간 한도로 멈춥니다. 같은 명령으로 이어서 실행하세요.", flush=True)
                code = BUDGET_STOP
                break
            print(f"[종단 시작] {job['name']} ({i}/{len(plan['jobs'])}, {elapsed:.1f}분)", flush=True)
            if job["kind"] == "bank":
                build(out, plan)
            else:
                if job["kind"] == "train":
                    prepare_training(out, plan, job)
                subprocess_job(out, job)
            ran += 1
    except (KeyboardInterrupt, subprocess.CalledProcessError, RuntimeError) as error:
        print(f"[종단 시작] 중단: {error}. 같은 명령으로 재개할 수 있습니다.", file=sys.stderr, flush=True)
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
    write_report(out, plan)
    print(out / "REPORT.md", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override the output directory")
    parser.add_argument("--smoke", action="store_true",
                        help="1 capture job, 8-state banks, 2 PPO epochs, 1 training and 1 evaluation seed")
    parser.add_argument("--budget-minutes", type=float, default=0.0,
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
    plan = C.build_plan(args.smoke, out)
    if args.dry_run:
        counts, minutes = {}, 0.0
        for job in plan["jobs"]:
            counts[job["kind"]] = counts.get(job["kind"], 0) + 1
            minutes += ESTIMATE_MIN[plan["profile"]][job["kind"]]
        print(json.dumps(dict(protocol=plan["protocol"], budget=plan["budget"], jobs=counts,
                              estimate_hours=round(minutes / 60, 1), policies=plan["policies"]),
                         indent=2, ensure_ascii=False))
        if (out / "manifest.json").is_file():
            C.freeze(out, plan)
            print(f"[종단 시작] 기존 출력과 설정 일치: {out}", file=sys.stderr)
        return 0
    C.freeze(out, plan)
    return execute(out, plan, args.budget_minutes)


if __name__ == "__main__":
    sys.exit(main())
