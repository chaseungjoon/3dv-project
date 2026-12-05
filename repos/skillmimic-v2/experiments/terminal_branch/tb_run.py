"""Run experiments 0, 1 and 2 of the H1 deep study in resumable, time-limited segments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import tb_config as C

ESTIMATE_MIN = {"main": dict(train=16.0, ft=8.5, post=1.0, d0=0.4, collect=0.45, branch=5.0, gate=0.1, bank=0.5,
                             unseen=0.4),
                "smoke": dict(train=2.0, ft=2.0, post=1.0, d0=0.4, collect=0.45, branch=1.5, gate=0.1, bank=0.2,
                              unseen=0.4)}
BUDGET_STOP = 75
TAG = "[분기 재시작]"


def estimate(plan, job):
    kind = "ft" if job["kind"] == "train" and job["arm"] != "aprime" else job["kind"]
    return ESTIMATE_MIN[plan["profile"]][kind]


def done(out, job):
    path = C.receipt_path(out, job)
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    if job["kind"] in ("d0", "collect", "unseen") and (
            data["job"] != job or C.checksum(out / data["trace"]) != data["trace_sha256"]):
        raise ValueError(f"Invalid receipt {path}.")
    return True


def gated_out(out, job):
    """Experiment-1 training and everything built on it stop if the pre-registered gate failed."""
    path = out / "gate.json"
    if not path.is_file() or json.loads(path.read_text())["passed"]:
        return False
    policy = job.get("policy", "")
    return job["kind"] == "bank" or (job["exp"] >= 1 and job["kind"] in ("train", "post", "d0", "unseen")
                                     and not policy.startswith("aprime"))


def run(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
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


def subprocess_job(out, plan, job):
    import tb_bank
    import tb_branch
    if job["kind"] in ("train", "post"):
        if job["kind"] == "train":
            tb_bank.prepare_training(out, plan, job)
        folder = C.train_dir(out, job["policy"])
        name = "train_terminal" if job["kind"] == "train" else "eval_terminal_post"
        command = [sys.executable, str(C.TRAIN_WRAPPER), "--out", str(folder), "--job", name]
        run(command, folder / f"{name}.log")
    elif job["kind"] == "branch":
        info = tb_branch.prepare(out, plan, job)
        for chunk in info["chunks"]:
            if not tb_branch.chunk_receipt(out, job, chunk["index"]).is_file():
                command = [sys.executable, str(C.HERE / "tb_branch.py"), str(out), job["name"], str(chunk["index"])]
                run(command, out / "logs" / f"{job['name']}_{chunk['index']:02}.log")
        tb_branch.finish(out, plan, job)
    elif job["kind"] == "gate":
        result = tb_bank.gate(out, plan)
        verdict = "통과" if result["passed"] else "실패: 실험 1 학습을 건너뜁니다"
        print(f"{TAG} 섞인 후보 {result['mixed']}/{result['failures']} ({result['fraction']:.1%}) → {verdict}",
              flush=True)
    elif job["kind"] == "bank":
        tb_bank.build(out, plan)
    else:
        command = [sys.executable, str(C.HERE / "tb_sim.py"), str(out), job["name"]]
        run(command, out / "logs" / f"{job['name']}.log")
    if not C.receipt_path(out, job).is_file():
        raise RuntimeError(f"{job['name']} exited without a receipt.")


def write_report(out, plan):
    # Imported late so a long GPU run uses the report code present when it finishes.
    try:
        from tb_report import write_report as write
    except ImportError as error:
        print(f"{TAG} 보고서 모듈 없음: {error}", file=sys.stderr)
        return
    write(out, plan)


def execute(out, plan, budget_min, stop_after):
    began = time.monotonic()
    ran, code = 0, 0
    try:
        for i, job in enumerate(plan["jobs"], 1):
            if stop_after is not None and job["exp"] > stop_after:
                print(f"{TAG} 실험 {stop_after}까지 끝냈습니다.", flush=True)
                break
            if done(out, job) or gated_out(out, job):
                continue
            elapsed = (time.monotonic() - began) / 60
            if ran and budget_min and elapsed + estimate(plan, job) > budget_min:
                print(f"{TAG} {elapsed:.0f}분 사용. 시간 한도로 멈춥니다. 같은 명령으로 이어서 실행하세요.", flush=True)
                code = BUDGET_STOP
                break
            print(f"{TAG} {job['name']} ({i}/{len(plan['jobs'])}, {elapsed:.1f}분)", flush=True)
            subprocess_job(out, plan, job)
            ran += 1
    except (KeyboardInterrupt, subprocess.CalledProcessError, RuntimeError) as error:
        print(f"{TAG} 중단: {error}. 같은 명령으로 재개할 수 있습니다.", file=sys.stderr, flush=True)
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
    write_report(out, plan)
    print(out / "REPORT.md", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="override the output directory")
    parser.add_argument("--smoke", action="store_true",
                        help="1 lineage, 8-state banks, 2 PPO epochs, 1 seed per evaluation")
    parser.add_argument("--budget-minutes", type=float, default=0.0,
                        help="stop before a job that would exceed this many minutes (0 = no limit)")
    parser.add_argument("--through", type=int, choices=(0, 1, 2), help="stop after this experiment")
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
            key = f"exp{job['exp']}_{job['kind']}"
            counts[key] = counts.get(key, 0) + 1
            minutes += estimate(plan, job)
        print(json.dumps(dict(protocol=plan["protocol"], budget=plan["budget"], jobs=counts,
                              estimate_hours=round(minutes / 60, 1), policies=len(plan["policies"])),
                         indent=2, ensure_ascii=False))
        if (out / "manifest.json").is_file():
            C.freeze(out, plan)
            print(f"{TAG} 기존 출력과 설정 일치: {out}", file=sys.stderr)
        return 0
    C.freeze(out, plan)
    return execute(out, plan, args.budget_minutes, args.through)


if __name__ == "__main__":
    sys.exit(main())
