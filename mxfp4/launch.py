"""Run the original rotfull worker on one host with torchrun."""
import argparse
import json
import os
from pathlib import Path
import shutil

import worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=(10, 100, 1000), default=1000)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    if (int(os.environ["WORLD_SIZE"]) != worker.WORLD
            or int(os.environ["LOCAL_WORLD_SIZE"]) != worker.WORLD
            or int(os.environ["LOCAL_RANK"]) != rank):
        parser.error("Use torchrun with eight local processes on one host")

    # The worker reads ./variant.json and rank zero writes ../board.json.
    folder = args.output.resolve() / f"rank-{rank}"
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("variant.json"), folder / "variant.json")
    os.chdir(folder)
    result = worker.main({
        "rank": rank, "local_rank": rank, "device": rank, "world_size": worker.WORLD,
        "input": {"rank": rank, "split": "train"}, "phase": "train", "gate": "L4",
        "workload": {
            "sequence_length": worker.SEQ, "global_batch_size": worker.ROWS * worker.WORLD,
            "steps": args.steps, "warmup": worker.WARMUP,
        },
    })
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    if rank == 0:
        print(f"BF16-equivalent MFU (steps 5-10): {result['artifacts']['mfu']:.2%}")


if __name__ == "__main__":
    main()
