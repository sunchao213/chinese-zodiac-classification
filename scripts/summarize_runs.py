import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from zodiac.common import read_json, write_csv


def main():
    parser=argparse.ArgumentParser(description="汇总已完成实验的验证指标，不读取测试成绩")
    parser.add_argument("--runs",default="runs")
    parser.add_argument("--output",default="runs/comparison.csv")
    args=parser.parse_args()
    rows=[]
    for path in sorted(Path(args.runs).rglob("metadata.json")):
        data=read_json(path)
        if data.get("smoke_only") or "training_seconds" not in data:
            continue
        config=data["config"]
        rows.append({"run":str(path.parent),"model":data["model"],"optimizer":config["optimizer"],"learning_rate":config["learning_rate"],"augmentation":config["augmentation"],"seed":config["seed"],"pretrained":config["pretrained"],"best_epoch":data["best_epoch"],"validation_accuracy":data["best_valid_accuracy"],"validation_macro_f1":data["best_valid_macro_f1"],"seconds":data["training_seconds"],"parameters":data["parameter_count"],"data_fingerprint":data["data_fingerprint"]})
    if not rows:
        raise SystemExit("No completed full-data experiments yet; smoke runs are excluded.")
    write_csv(args.output,rows,list(rows[0]))
    print(f"Saved {len(rows)} runs to {args.output}. Compare only matching data versions/pretraining settings.")


if __name__=="__main__":
    main()

