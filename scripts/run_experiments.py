"""Generate/run 12 predeclared configurations. Never select by test accuracy."""
import argparse
import csv
import json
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
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cases = {
        "A":{}, "B":{"learning_rate":0.0003}, "C":{"learning_rate":0.00003},
        "D":{"optimizer":"sgd", "learning_rate":0.001},
        "E":{"augmentation":"none"}, "F":{"augmentation":"strong"}}
    rows = []
    for model in ["resnet18", "vgg16"]:
        for code, changes in cases.items():
            name = f"{model}_{code}"
            config = {**read_json(ROOT/f"configs/{model}.json"), **changes, "device":args.device}
            config_path = output_root / "configs" / f"{name}.json"
            write_json(config_path, config)
            run = output_root / name
            row = {"experiment":name, "model":model,"optimizer":config["optimizer"],"learning_rate":config["learning_rate"],"augmentation":config["augmentation"],"status":"planned", "best_valid_accuracy":"", "best_valid_macro_f1":"", "seconds":""}
            if args.run:
                subprocess.run([sys.executable,"-m","zodiac","train","--data-root",str(Path(args.data_root).resolve()),"--config",str(config_path),"--output",str(run)],cwd=ROOT,check=True)
                metadata = read_json(run/"metadata.json")
                row.update(status="complete", best_valid_accuracy=metadata["best_valid_accuracy"],best_valid_macro_f1=metadata["best_valid_macro_f1"],seconds=metadata["training_seconds"])
            rows.append(row)
            write_csv(output_root/"experiment_table.csv",rows,list(row))
    print(f"{'Completed' if args.run else 'Generated'} 12 experiments: {output_root}")


if __name__ == "__main__":
    main()

