"""Generate/run 12 predeclared configurations. Never select by test accuracy."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zodiac.common import read_json, write_json, write_csv


def main():
    parser = argparse.ArgumentParser(description="生成12组实验配置；默认只生成，不启动训练")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", default="runs/experiments")
    parser.add_argument("--device", choices=["cpu", "gpu:0"], default="cpu")
    parser.add_argument("--epochs", type=int, help="每组最大轮数，默认使用基础配置")
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", help="跳过配置和数据版本相同的已完成实验；不覆盖中断实验")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("epochs must be positive")
    if args.early_stopping_patience < 0 or not 0 <= args.early_stopping_min_delta < float("inf"):
        parser.error("early-stopping settings must be finite and nonnegative")
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cases = {
        "A":{}, "B":{"learning_rate":0.0003}, "C":{"learning_rate":0.00003},
        "D":{"optimizer":"sgd", "learning_rate":0.001},
        "E":{"augmentation":"none"}, "F":{"augmentation":"strong"}}
    rows = []
    jobs = []
    for model in ["resnet18", "vgg16"]:
        for code, changes in cases.items():
            name = f"{model}_{code}"
            config = {**read_json(ROOT/f"configs/{model}.json"), **changes, "device":args.device}
            config.update(early_stopping_patience=args.early_stopping_patience,
                          early_stopping_min_delta=args.early_stopping_min_delta)
            if args.epochs is not None:
                config["epochs"] = args.epochs
            config_path = output_root / "configs" / f"{name}.json"
            run = output_root / name
            metadata = None
            if run.exists() and any(run.iterdir()):
                if not args.resume or not (run / "metadata.json").exists():
                    parser.error(f"Refusing to overwrite existing run: {run}")
                metadata = read_json(run / "metadata.json")
                if metadata.get("config") != config or "training_seconds" not in metadata or not (run / "best.pdparams").is_file():
                    parser.error(f"Run is incomplete or uses different settings; keep it and choose a new output-root: {run}")
            row = {"experiment":name, "model":model,"optimizer":config["optimizer"],"learning_rate":config["learning_rate"],"augmentation":config["augmentation"],"status":"planned", "best_valid_accuracy":"", "best_valid_macro_f1":"", "seconds":"", "completed_epochs":"", "best_epoch":"", "stop_reason":"", "log":str(run / "train.log")}
            rows.append(row)
            jobs.append((row, config, config_path, run, metadata))
    # Preflight every run before modifying any saved configuration or table.
    if any(job[4] is not None for job in jobs):
        from zodiac.common import load_classes
        from zodiac.data import fingerprint
        data_hash = fingerprint(args.data_root, load_classes(args.data_root))
        if any(job[4] is not None and job[4].get("data_fingerprint") != data_hash for job in jobs):
            parser.error("Data changed since completed runs; choose a new output-root")
    for _, config, config_path, _, _ in jobs:
        write_json(config_path, config)

    def save_status(current=None, error=None):
        write_csv(output_root / "experiment_table.csv", rows, list(rows[0]))
        write_json(output_root / "queue_status.json", {
            "updated_at":datetime.now().astimezone().isoformat(),
            "status":"failed" if error else ("running" if current else ("complete" if args.run else "planned")),
            "current":current, "completed":sum(r["status"] == "complete" for r in rows),
            "total":len(rows), "error":error, "test_evaluated":False})

    save_status("preparing" if args.run else None)
    for row, config, config_path, run, metadata in jobs:
        if not args.run:
            continue
        if metadata is None:
            row["status"] = "running"
            row["log"] = str(output_root / f"{row['experiment']}.log")
            save_status(row["experiment"])
            print(f"Starting {row['experiment']}; log={row['log']}", flush=True)
            # The trainer refuses nonempty run folders; keep the live log outside
            # that folder until training has successfully returned.
            live_log = output_root / f"{row['experiment']}.log"
            try:
                with live_log.open("w", encoding="utf-8") as log:
                    subprocess.run([sys.executable,"-u","-m","zodiac","train","--data-root",str(Path(args.data_root).resolve()),"--config",str(config_path),"--output",str(run)],cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
                metadata = read_json(run / "metadata.json")
                live_log.replace(run / "train.log")
                row["log"] = str(run / "train.log")
            except (Exception, KeyboardInterrupt) as exc:
                row["status"] = "failed"
                row["log"] = str(live_log)
                save_status(row["experiment"], f"{type(exc).__name__}: {exc}")
                raise
        row.update(status="complete", best_valid_accuracy=metadata["best_valid_accuracy"],best_valid_macro_f1=metadata["best_valid_macro_f1"],seconds=metadata["training_seconds"],
                   completed_epochs=metadata.get("completed_epochs", config["epochs"]),
                   best_epoch=metadata["best_epoch"], stop_reason=metadata.get("stop_reason", "max_epochs"))
        save_status(row["experiment"])
        print(f"Completed {row['experiment']}: epochs={row['completed_epochs']} best_valid_accuracy={row['best_valid_accuracy']:.4f}", flush=True)
    save_status()
    print(f"{'Completed' if args.run else 'Generated'} 12 experiments: {output_root}")


if __name__ == "__main__":
    main()

