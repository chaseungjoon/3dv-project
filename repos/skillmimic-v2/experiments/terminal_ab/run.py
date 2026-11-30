"""Run the Fix6 terminal-stage A/B or perform offline checks."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from core import ARMS, HERE, MAIN_ADDITION, PPO_HORIZON, REPO, SOURCE_EPOCH, atomic_json, checksum
from report import write_report

sys.path.insert(0, str(REPO / "environment_iteration/src"))
import iterlib as L


# The original launcher treated a Git commit as part of the immutable run settings.
# Its only compatibility change was the resume check below.
LEGACY_RUNNER_SHA = "5bbfb16eb76aff60767e6753b979299f8cd46b715b3e56f54520ac5ce3fe84ef"


def job_plan(smoke):
    if smoke:
        train_capture, test_capture, anchored, full = [7301], [7401], [7501, 7502], [7601]
        capture_envs, eval_envs, minimum = 16, 8, 4
    else:
        train_capture = [31001, 31002, 31003, 31004]
        test_capture = [41001, 41002, 41003]
        anchored, full = [42011, 42012, 42013, 42014], [44011, 44012, 44013]
        capture_envs, eval_envs, minimum = 64, 32, 48
    stages = [dict(name=f"capture_{split}", kind="capture", seeds=seeds, envs=capture_envs, minimum=minimum)
              for split, seeds in (("train", train_capture), ("test", test_capture))]
    stages.extend(dict(name=f"train_{arm}", kind="train", arm=arm) for arm in ("control", "terminal"))
    for arm in ARMS:
        stages.extend([
            dict(name=f"eval_{arm}_post", kind="evaluate", arm=arm, condition="post_grasp", seeds=anchored),
            dict(name=f"eval_{arm}_full", kind="evaluate", arm=arm, condition="full_clean",
                 seeds=full, envs=eval_envs),
        ])
    return stages


def create_manifest(args):
    it = L.load("fix-6")
    ckpt = L.checkpoint_at(L.paths("fix-6")["run_dir"], SOURCE_EPOCH)
    if ckpt is None:
        raise FileNotFoundError("The Fix6 epoch-3000 checkpoint is missing.")
    assets = REPO / "skillmimic/data/assets"
    hist = it["common_args"][it["common_args"].index("--hist_ckpt") + 1]
    files = [Path(ckpt), REPO / it["cfg_env"], REPO / it["cfg_train"], REPO / hist,
             assets / it["asset"], assets / "obj/book_fix.urdf", assets / "obj/book_fix/box.obj"]
    files.extend((REPO / it["motion_file"]).glob("*.pt"))
    files.extend(sorted(HERE.glob("*.py")))
    files.extend((HERE.parent / "recoverability" / name for name in ("simulation.py", "mvp.py")))
    for name in ("protocol.json", "iterations/fix-6/iteration.json", "src/launch.py", "src/rollout.py",
                 "src/evaluate.py", "src/metrics.py", "src/tasks/own_start.py", "src/tasks/ats.py"):
        files.append(REPO / "environment_iteration" / name)
    return dict(
        profile="smoke" if args.smoke else "main", checkpoint=ckpt, source_epoch=SOURCE_EPOCH,
        train_envs=args.train_envs, train_seed=args.seed, extra_epochs=args.epochs,
        minibatch=min(16384, args.train_envs * PPO_HORIZON), reward_weight=MAIN_ADDITION,
        transitions_per_arm=args.train_envs * PPO_HORIZON * args.epochs,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        inputs={L.rel(str(path)): checksum(path) for path in files},
        jobs=job_plan(args.smoke),
    )


def check_resume(saved, current):
    settings = lambda manifest: {key: value for key, value in manifest.items() if key not in ("git_commit", "inputs")}
    if settings(saved) != settings(current):
        raise RuntimeError("Run settings changed. Use the original options or choose a new --out folder.")

    saved_inputs = dict(saved["inputs"])
    runner = L.rel(str(HERE / "run.py"))
    if saved_inputs.get(runner) == LEGACY_RUNNER_SHA and runner in current["inputs"]:
        saved_inputs[runner] = current["inputs"][runner]
    changed = [name for name in sorted(saved_inputs.keys() | current["inputs"].keys())
               if saved_inputs.get(name) != current["inputs"].get(name)]
    if changed:
        raise RuntimeError("Run input fingerprints changed: " + ", ".join(changed))

    if saved["git_commit"] != current["git_commit"]:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "--relative", "-z",
             saved["git_commit"], current["git_commit"], "--", "."], cwd=REPO, text=True)
        unpinned_changes = sorted(name for name in diff.split("\0")
                                  if name and name not in saved_inputs and not name.lower().endswith(".md"))
        if unpinned_changes:
            raise RuntimeError("Tracked files outside the run fingerprints changed: " + ", ".join(unpinned_changes))


def execute(out, definition):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        check_resume(json.loads(path.read_text()), definition)
    elif any(out.iterdir()):
        raise RuntimeError("Choose an empty output folder or reuse a folder with a matching manifest.")
    else:
        atomic_json(path, definition)
    print(f"[terminal-ab] Output: {out}", flush=True)
    for job in definition["jobs"]:
        name = job["name"]
        if (out / (name + ".json")).is_file():
            print(f"[terminal-ab] Reusing {name}", flush=True)
            continue
        log = out / (name + ".log")
        print(f"[terminal-ab] Running {name} (log: {log.name})", flush=True)
        try:
            with log.open("a") as stream:
                subprocess.run([sys.executable, str(HERE / "worker.py"), "--job", name, "--out", str(out)],
                               cwd=REPO, check=True, stdout=stream, stderr=subprocess.STDOUT)
            if not (out / (name + ".json")).is_file():
                raise RuntimeError(f"Worker exited without its completion record. See {log}.")
            write_report(out)
        except (subprocess.CalledProcessError, KeyboardInterrupt) as error:
            write_report(out)
            print(f"[terminal-ab] Stopped at {name}. See {log}.", file=sys.stderr)
            return 130 if isinstance(error, KeyboardInterrupt) else error.returncode
    print(f"[terminal-ab] Complete. Report: {out / 'REPORT.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="small GPU pipeline validation")
    parser.add_argument("--cpu-check", action="store_true", help="test reward, paired reporting and input configuration")
    parser.add_argument("--dry-run", action="store_true", help="print the manifest and stage plan without launching workers")
    parser.add_argument("--report-only", action="store_true", help="regenerate the report from saved stages")
    parser.add_argument("--epochs", type=int, help="additional epochs per branch (default 200, smoke 2)")
    parser.add_argument("--train-envs", type=int, help="parallel training environments (default 1024, smoke 128)")
    parser.add_argument("--seed", type=int, default=51001, help="same PPO training seed for the two arms")
    parser.add_argument("--out", type=Path, help="existing folder to resume or new output path")
    args = parser.parse_args()
    args.epochs = args.epochs if args.epochs is not None else (2 if args.smoke else 200)
    args.train_envs = args.train_envs if args.train_envs is not None else (128 if args.smoke else 1024)
    batch = args.train_envs * PPO_HORIZON
    if args.epochs <= 0 or not 0 < args.train_envs <= 2048 or batch % min(16384, batch) or not 0 <= args.seed < 2**32:
        parser.error("Use positive epochs, a valid seed and a training batch divisible by the minibatch size.")
    folder = datetime.datetime.now().strftime("terminal_ab_%Y%m%d_%H%M%S_%f")
    default = REPO / "experiments/runs/fix6_terminal_ab" / folder
    caller = Path(os.environ.get("TERMINAL_AB_CALLER", os.getcwd()))
    out = (caller / args.out if args.out is not None else default).resolve()
    if args.report_only:
        if args.out is None:
            parser.error("--report-only requires --out")
        write_report(out)
        print(out / "REPORT.md")
        return 0
    definition = create_manifest(args)
    if args.dry_run:
        existing = out / "manifest.json"
        if args.out is not None and existing.is_file():
            check_resume(json.loads(existing.read_text()), definition)
            print(f"[terminal-ab] Resume settings verified for {out}", file=sys.stderr)
        print(json.dumps(definition, indent=2))
        return 0
    if args.cpu_check:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        code = subprocess.run([sys.executable, "-m", "unittest", "test_cpu"], cwd=HERE, env=env).returncode
        if code == 0:
            print(f"CPU checks passed. {len(definition['jobs'])} stages and {len(definition['inputs'])} inputs verified.")
        return code
    return execute(out, definition)


if __name__ == "__main__":
    sys.exit(main())
