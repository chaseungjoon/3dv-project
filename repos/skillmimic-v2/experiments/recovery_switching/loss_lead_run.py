"""Run the T_loss early-switch pilot: freeze, resume each 72-slot batch, and always rebuild the report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from loss_lead_config import DEFAULT_OUT, HERE, REPO, build_plan, checksum, freeze
from loss_lead_report import write_report
from timing_runner import stop


def read_receipt(out, job):
    path = out / f"{job['name']}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    valid = (data["job"] == job and data["trace"] == f"{job['name']}.npz"
             and data["trace_sha256"] == checksum(out / data["trace"])
             and [row["env"] for row in data["rows"]] == job["slots"]
             and all(row["arm"] == job["arm"] and row["repeat"] == job["repeat"] for row in data["rows"]))
    if job["arm"] == "F":
        snapshot = out / data.get("snapshot", "")
        valid &= snapshot.is_file() and checksum(snapshot) == data["snapshot_sha256"]
    if not valid:
        raise ValueError(f"Invalid batch receipt {path}.")
    return data


def run_worker(out, job):
    command = [sys.executable, str(HERE / "loss_lead_sim.py"), str(out), job["name"]]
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
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="one unselected seed, four states, four arms")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    caller = Path(os.environ.get("RECOVERY_SWITCHING_CALLER", os.getcwd()))
    profile = "smoke" if args.smoke else "main"
    out = (caller / args.out if args.out else DEFAULT_OUT / profile).resolve()
    plan = build_plan(args.smoke)
    if args.dry_run:
        phases = {}
        for state in plan["states"]:
            for arm, step in state["switch_steps"].items():
                tag = "none" if step is None else ("before" if step < state["pulse_step"] else
                                                   "during" if step < state["pulse_step"] + 8 else "after")
                phases.setdefault(arm, {}).setdefault(tag, 0)
                phases[arm][tag] += 1
        print(json.dumps(dict(profile=plan["profile"], seeds=plan["seeds"], states=len(plan["states"]),
                              excluded_forced_slots=len(plan["excluded"]), batches=len(plan["jobs"]),
                              arms=plan["arms"], switch_phases=phases, out=str(out)), indent=2))
        return 0
    freeze(out, plan)
    results = {job["name"]: data for job in plan["jobs"] if (data := read_receipt(out, job)) is not None}
    write_report(out, plan, results)
    if args.report_only:
        print(out / "REPORT.md")
        return 0
    code = 0
    for i, job in enumerate(plan["jobs"], 1):
        name = job["name"]
        if name in results:
            print(f"[T_loss 파일럿] 완료 배치 재사용 {name}", flush=True)
            continue
        if job["arm"] != "F" and f"seed_{job['seed']}_F" not in results:
            raise RuntimeError(f"{name} needs the F snapshot of seed {job['seed']}.")
        print(f"[T_loss 파일럿] 실행 {name} ({i}/{len(plan['jobs'])})", flush=True)
        try:
            run_worker(out, job)
            data = read_receipt(out, job)
            if data is None:
                raise RuntimeError(f"No completion receipt for {name}.")
            results[name] = data
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            print(f"[T_loss 파일럿] 중단됐습니다. 같은 명령으로 재개할 수 있습니다. {error}", file=sys.stderr)
            code = 130 if isinstance(error, KeyboardInterrupt) else max(1, error.returncode)
            break
    write_report(out, plan, results)
    print(out / "REPORT.md")
    return code


if __name__ == "__main__":
    sys.exit(main())
