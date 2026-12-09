import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .common import PROJECT_ROOT, load_classes, read_json, write_json
from .data import read_records, open_rgb


def check_dataset(root, output, check_images=False):
    classes = load_classes(root)
    counts, hashes, failures = {}, defaultdict(list), []
    for split in ("train", "valid", "test"):
        records = read_records(root, split, classes)
        counts[split] = dict(Counter(classes[label]["folder"] for _, label in records))
        for path, _ in records:
            full = Path(root) / path
            hashes[hashlib.sha256(full.read_bytes()).hexdigest()].append(path)
            if check_images:
                try:
                    open_rgb(full)
                except Exception as exc:
                    failures.append({"path":path,"error":str(exc)})
    cross = [group for group in hashes.values() if len({p.split('/')[0] for p in group}) > 1]
    result = {"root":str(Path(root).resolve()),"counts":counts,"total":sum(sum(v.values()) for v in counts.values()),"cross_split_exact_duplicates":cross,"decode_failures":failures,"image_decode_checked":check_images}
    write_json(output, result)
    print(f"Dataset: {result['total']} images; cross-split duplicate groups={len(cross)}; decode failures={len(failures)}")
    if cross or failures:
        raise SystemExit("Dataset check failed. See the saved report.")


def main():
    parser = argparse.ArgumentParser(description="十二生肖分类实验工具")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-data", help="核对12类标签、文件和跨集合精确重复")
    check.add_argument("--data-root", required=True)
    check.add_argument("--output", default="runs/data_check.json")
    check.add_argument("--check-images", action="store_true")
    train = commands.add_parser("train", help="只使用train和valid训练，不读取test")
    train.add_argument("--data-root", required=True)
    train.add_argument("--config", default=str(PROJECT_ROOT / "configs/resnet18.json"))
    train.add_argument("--output", required=True)
    train.add_argument("--device", choices=["cpu", "gpu:0"])
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--image-size", type=int)
    train.add_argument("--early-stopping-patience", type=int, help="验证准确率连续若干轮未明显提升时停止；0禁用")
    train.add_argument("--early-stopping-min-delta", type=float, help="重置早停计数所需的最小验证准确率提升")
    train.add_argument("--no-pretrained", action="store_true")
    train.add_argument("--limit-per-class", type=int, help="仅检查流程，限制train/valid每类样本，结果标为smoke")
    sharing = train.add_mutually_exclusive_group()
    sharing.add_argument("--wandb", action="store_true", help="同步训练指标到W&B，需提前登录")
    sharing.add_argument("--swanlab", action="store_true", help="同步训练指标到SwanLab，需提前登录")
    train.add_argument("--wandb-project", default="chinese-zodiac-classification")
    train.add_argument("--wandb-entity", help="W&B用户名或团队标识，不是GitHub用户名")
    train.add_argument("--wandb-name", help="云端实验名称，默认使用输出目录名")
    train.add_argument("--wandb-mode", choices=["online", "offline"], default="online")
    train.add_argument("--swanlab-project", default="chinese-zodiac-classification")
    train.add_argument("--swanlab-workspace", help="SwanLab个人或团队空间标识")
    train.add_argument("--swanlab-name", help="云端实验名称，默认使用输出目录名")
    train.add_argument("--swanlab-mode", choices=["online", "offline"], default="online")
    evaluation = commands.add_parser("evaluate", help="选定最终配置后再评估test")
    evaluation.add_argument("--data-root", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--split", choices=["valid", "test"], default="valid")
    evaluation.add_argument("--device", default="cpu", choices=["cpu", "gpu:0"])
    evaluation.add_argument("--allow-smoke-test", action="store_true")
    predict = commands.add_parser("predict", help="加载模型和其中保存的标签与预处理设置")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--image", required=True)
    predict.add_argument("--top-k", type=int, default=3)
    predict.add_argument("--device", default="cpu", choices=["cpu", "gpu:0"])
    args = parser.parse_args()
    if args.command == "check-data":
        check_dataset(args.data_root, args.output, args.check_images)
    elif args.command == "train":
        from .engine import train as run_train
        config = read_json(args.config)
        for key in ["device", "epochs", "batch_size", "image_size", "early_stopping_patience", "early_stopping_min_delta"]:
            if getattr(args,key) is not None:
                config[key] = getattr(args,key)
        if args.no_pretrained:
            config["pretrained"] = False
        tracking = ({"project":args.wandb_project, "entity":args.wandb_entity,
                     "name":args.wandb_name, "mode":args.wandb_mode} if args.wandb else None)
        if args.swanlab:
            tracking = {"provider":"swanlab", "project":args.swanlab_project,
                        "entity":args.swanlab_workspace, "name":args.swanlab_name,
                        "mode":args.swanlab_mode}
        run_train(config,args.data_root,args.output,args.limit_per_class,tracking=tracking)
    elif args.command == "evaluate":
        from .engine import evaluate
        evaluate(args.checkpoint,args.data_root,args.split,args.device,args.allow_smoke_test)
    elif args.command == "predict":
        from .inference import Predictor
        import json
        predictor = Predictor(args.checkpoint,args.device)
        if predictor.metadata["smoke_only"]:
            print("注意：这是流程检查模型，预测结果不代表正式识别能力。")
        print(json.dumps(predictor.predict(args.image,args.top_k),ensure_ascii=False,indent=2))

