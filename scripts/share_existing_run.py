"""Share metrics from an already-running experiment without restarting training."""
import argparse
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zodiac.common import read_json
from zodiac.tracking import create_tracker


def completed_epochs(directory):
    """Only accept fully written, newline-terminated CSV records."""
    history = Path(directory) / "history.csv"
    if not history.exists():
        return []
    with history.open(encoding="utf-8-sig", newline="") as f:
        contents = f.read()
    if not contents.endswith(("\n", "\r")):
        contents = contents[:contents.rfind("\n") + 1]
    rows = []
    for record in csv.DictReader(contents.splitlines()):
        try:
            parsed = {key: float(record[key]) for key in (
                "epoch", "train_loss", "train_accuracy", "valid_loss",
                "valid_accuracy", "valid_macro_f1", "elapsed_seconds")}
        except (TypeError, ValueError, KeyError):
            continue
        parsed["epoch"] = int(parsed["epoch"])
        rows.append(parsed)
    return rows


def main():
    parser = argparse.ArgumentParser(description="共享已有训练目录；另开终端运行，不影响原训练")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--project", default="chinese-zodiac-classification")
    parser.add_argument("--entity", "--workspace", dest="entity")
    parser.add_argument("--provider", choices=["wandb", "swanlab"], default="wandb")
    parser.add_argument("--mode", choices=["online", "offline"], default="online")
    parser.add_argument("--follow", action="store_true", help="持续读取每轮结果；Ctrl+C仅停止同步")
    parser.add_argument("--poll-seconds", type=int, default=10)
    args = parser.parse_args()
    if args.poll_seconds < 2:
        parser.error("poll-seconds must be at least 2")
    run_dir = Path(args.run_dir).resolve()
    meta = read_json(run_dir / "metadata.json")
    # Separate sidecar output so no tracking status is written over a live trainer.
    sidecar = run_dir / "shared_metrics"
    options = {"project":args.project, "entity":args.entity, "mode":args.mode,
               "name":run_dir.name + "-shared", "provider":args.provider}
    with create_tracker(options, meta["config"], sidecar) as tracker:
        tracker.summary({"smoke_only":meta["smoke_only"],
                         "data_fingerprint":meta["data_fingerprint"],
                         "source":"existing_local_history", "granularity":"completed_epochs"})
        last = 0
        try:
            while True:
                for record in completed_epochs(run_dir):
                    if record["epoch"] <= last:
                        continue
                    tracker.log({"epoch":record["epoch"], **{f"epoch/{k}":v for k,v in record.items() if k != "epoch"}})
                    last = record["epoch"]
                    print(f"Shared completed epoch {last}", flush=True)
                # Atomic metadata read is not guaranteed during its replacement; retry next poll.
                try:
                    current = read_json(run_dir / "metadata.json")
                except (ValueError, OSError):
                    current = {}
                if "training_seconds" in current:
                    tracker.summary({k:current[k] for k in ("training_seconds", "best_epoch", "best_valid_accuracy", "best_valid_macro_f1")})
                    break
                if not args.follow:
                    break
                time.sleep(args.poll_seconds)
        except KeyboardInterrupt:
            print("Stopped sharing; the original training process is unchanged.", flush=True)


if __name__ == "__main__":
    main()
