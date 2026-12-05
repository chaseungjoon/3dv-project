"""Run the unchanged terminal A/B worker with late bank frames, the new (no slow-book) reward and, for
experiment-1 arms, A' as the source checkpoint.

Usage (called by tb_run.py): tb_train.py --out <train/policy folder> --job train_terminal|eval_terminal_post
"""
import argparse
import json
from pathlib import Path
import sys

import tb_config as C
import core
import ts_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    manifest = json.loads((args.out / "manifest.json").read_text())
    if manifest["late_max"] != C.LATE_MAX or manifest["reward"] != "no_slow":
        raise ValueError("The training folder was written for different settings.")
    # worker.py and task.py import these names from core after this point.
    core.START_MAX = C.LATE_MAX
    core.SOURCE_EPOCH = manifest["source_epoch"]
    core.terminal_bonus = ts_train.announced(manifest["reward"])
    sys.argv = [str(C.HERE.parent / "terminal_ab/worker.py")] + sys.argv[1:]
    import worker
    worker.main()


if __name__ == "__main__":
    main()
