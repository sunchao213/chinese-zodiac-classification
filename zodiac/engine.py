import csv
import math
import random
import time
from pathlib import Path

from .common import write_json, write_csv, load_classes, read_json
from .data import ImageDataset, MEAN, STD, fingerprint
from .metrics import classification_metrics, save_metrics
from .models import build_model, load_checkpoint
import numpy as np
import paddle
from paddle import nn


DEFAULTS = {"model":"resnet18", "pretrained":True, "epochs":20, "batch_size":16,
            "learning_rate":0.0001, "optimizer":"adam", "momentum":0.9,
            "weight_decay":0.0, "augmentation":"basic", "image_size":224, "seed":42,
            "device":"cpu", "early_stopping_patience":0, "early_stopping_min_delta":0.0}


def validate_config(config):
    if config["model"] not in ("resnet18", "vgg16") or config["optimizer"] not in ("adam", "sgd"):
        raise ValueError("Unknown model or optimizer")
    if config["augmentation"] not in ("none", "basic", "strong"):
        raise ValueError("Unknown augmentation")
    if config["epochs"] < 1 or config["batch_size"] < 2 or config["image_size"] < 32:
        raise ValueError("epochs >= 1, batch_size >= 2, image_size >= 32 required")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid learning rate or weight decay")
    patience = config.get("early_stopping_patience", 0)
    delta = config.get("early_stopping_min_delta", 0.0)
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ValueError("early_stopping_patience must be a nonnegative integer")
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("early_stopping_min_delta must be finite and nonnegative")


class PaddleDataset(paddle.io.Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


def make_loader(dataset, batch_size, train=False):
    # A one-image remainder with a 32px smoke input breaks batch normalization.
    drop_last = train and len(dataset) % batch_size == 1
    return paddle.io.DataLoader(PaddleDataset(dataset), batch_size=batch_size, shuffle=train, drop_last=drop_last,
                                num_workers=0, return_list=True)


def evaluate_model(model, loader, classes):
    model.eval()
    truth, predicted, scores = [], [], []
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with paddle.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += float(criterion(logits, labels)) * int(labels.shape[0])
            probabilities = nn.functional.softmax(logits, axis=1).numpy()
            truth.extend(labels.numpy().reshape(-1).tolist())
            predicted.extend(probabilities.argmax(axis=1).tolist())
            scores.extend(probabilities.max(axis=1).tolist())
    metrics = classification_metrics(truth, predicted, classes)
    metrics["loss"] = loss_sum / len(truth)
    return metrics, truth, predicted, scores


def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Train")
    axes[0].plot(epochs, [r["valid_loss"] for r in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross entropy", title="Loss")
    axes[1].plot(epochs, [r["train_accuracy"] for r in history], label="Train")
    axes[1].plot(epochs, [r["valid_accuracy"] for r in history], label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy", ylim=(0,1))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def train(config, data_root, output, limit_per_class=None, tracking=None):
    config = {**DEFAULTS, **config}
    validate_config(config)
    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty run: {output}")
    from .tracking import create_tracker
    with create_tracker(tracking, config, output) as tracker:
        return _train(config, data_root, output, limit_per_class, tracker)


def _train(config, data_root, output, limit_per_class, tracker):
    paddle.set_device(config["device"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    paddle.seed(config["seed"])
    classes = load_classes(data_root)
    trainset = ImageDataset(data_root, "train", classes, config["image_size"], config["augmentation"], limit_per_class)
    validset = ImageDataset(data_root, "valid", classes, config["image_size"], "none", limit_per_class)
    trainloader = make_loader(trainset, config["batch_size"], True)
    validloader = make_loader(validset, config["batch_size"])
    # Fail loudly if pretrained download is unavailable; never silently change experiment.
    model = build_model(config["model"], config["pretrained"])
    output.mkdir(parents=True, exist_ok=True)
    parameters = sum(int(np.prod(p.shape)) for p in model.parameters())
    train_data_hash = fingerprint(data_root, classes)
    metadata = {"schema_version":1, "model":config["model"], "classes":classes,
                "preprocess":{"image_size":config["image_size"], "mean":MEAN, "std":STD, "resize":"letterbox_white"},
                "config":config, "parameter_count":parameters, "paddle_version":paddle.__version__,
                "data_fingerprint":train_data_hash, "limit_per_class":limit_per_class,
                "smoke_only":limit_per_class is not None,
                "training_samples":len(trainset), "validation_samples":len(validset),
                "architecture_note":"VGG16: 13 original convolutions, global average pooling, 512-128-12 head" if config["model"]=="vgg16" else "ResNet18: original backbone, 12-class output"}
    write_json(output / "config.json", config)
    write_json(output / "metadata.json", metadata)
    tracker.summary({"smoke_only":metadata["smoke_only"], "training_samples":len(trainset),
                     "validation_samples":len(validset), "parameter_count":parameters,
                     "data_fingerprint":train_data_hash})
    kwargs = {"learning_rate":config["learning_rate"], "parameters":model.parameters(), "weight_decay":config["weight_decay"]}
    optimizer = (paddle.optimizer.Adam(**kwargs) if config["optimizer"]=="adam" else
                 paddle.optimizer.Momentum(momentum=config["momentum"], **kwargs))
    criterion = nn.CrossEntropyLoss()
    best, history, started = -1.0, [], time.perf_counter()
    stopping_best, stale_epochs = -1.0, 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss, correct, count = 0.0, 0, 0
        for step, (images, labels) in enumerate(trainloader, 1):
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            batch_n = int(labels.shape[0])
            train_loss += float(loss) * batch_n
            correct += int((logits.argmax(axis=1) == labels).astype("int64").sum())
            count += batch_n
            if step % 20 == 0:
                print(f"epoch={epoch} step={step}/{len(trainloader)} train_loss={train_loss/count:.4f}", flush=True)
            if step == 1 or step % 20 == 0 or step == len(trainloader):
                tracker.log({"batch/global_step":(epoch-1)*len(trainloader)+step,
                             "batch/epoch":epoch, "batch/step":step, "batch/steps_per_epoch":len(trainloader),
                             "batch/train_loss":train_loss/count, "batch/train_accuracy":correct/count})
        metrics, _, _, _ = evaluate_model(model, validloader, classes)
        record = {"epoch":epoch,"train_loss":train_loss/count,"train_accuracy":correct/count,
                  "valid_loss":metrics["loss"],"valid_accuracy":metrics["accuracy"],
                  "valid_macro_f1":metrics["macro_f1"],"elapsed_seconds":time.perf_counter()-started}
        history.append(record)
        write_csv(output / "history.csv", history, list(record))
        tracker.log({"epoch":epoch, **{f"epoch/{key}":value for key,value in record.items() if key != "epoch"}})
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            paddle.save(model.state_dict(), str(output / "best.pdparams"))
            metadata.update(best_epoch=epoch, best_valid_accuracy=best, best_valid_macro_f1=metrics["macro_f1"])
            write_json(output / "metadata.json", metadata)
            save_metrics(output / "best_validation", metrics, classes)
            tracker.summary({"best_epoch":epoch, "best_valid_accuracy":best,
                             "best_valid_macro_f1":metrics["macro_f1"]})
        print(f"epoch={epoch} train_acc={correct/count:.4f} valid_acc={metrics['accuracy']:.4f} valid_f1={metrics['macro_f1']:.4f}", flush=True)
        # Keep the checkpoint with the highest accuracy, even if its improvement
        # is too small to reset the separate early-stopping patience counter.
        if metrics["accuracy"] > stopping_best + config["early_stopping_min_delta"]:
            stopping_best, stale_epochs = metrics["accuracy"], 0
        else:
            stale_epochs += 1
        if config["early_stopping_patience"] and stale_epochs >= config["early_stopping_patience"]:
            print(f"Early stopping at epoch={epoch}: validation accuracy did not improve by more than "
                  f"{config['early_stopping_min_delta']} for {stale_epochs} epochs; best checkpoint retained", flush=True)
            break
    metadata.update(completed_epochs=len(history),
                    stopped_early=len(history) < config["epochs"],
                    stopping_metric="valid_accuracy",
                    stop_reason="early_stopping" if len(history) < config["epochs"] else "max_epochs")
    metadata["training_seconds"] = time.perf_counter() - started
    write_json(output / "metadata.json", metadata)
    plot_history(history, output / "learning_curves.png")
    tracker.summary({"training_seconds":metadata["training_seconds"]})
    print(f"Saved best checkpoint: {output}; test set was not evaluated", flush=True)
    return metadata


def evaluate(checkpoint, data_root, split="valid", device="cpu", allow_smoke_test=False):
    checkpoint = Path(checkpoint).resolve()
    if split not in ("valid", "test"):
        raise ValueError("Evaluation split must be valid or test")
    model, meta = load_checkpoint(checkpoint, device)
    classes = load_classes(data_root)
    if classes != meta["classes"]:
        raise ValueError("Dataset classes differ from the checkpoint; do not reorder labels")
    if fingerprint(data_root, classes) != meta["data_fingerprint"]:
        raise ValueError("Training/validation data changed after this checkpoint was created")
    if split == "test" and meta["smoke_only"] and not allow_smoke_test:
        raise ValueError("A smoke checkpoint is not a final model. Use validation or explicitly pass --allow-smoke-test for pipeline checks only")
    prep = meta["preprocess"]
    dataset = ImageDataset(data_root, split, classes, prep["image_size"])
    metrics, truth, predicted, scores = evaluate_model(model, make_loader(dataset, meta["config"]["batch_size"]), classes)
    destination = checkpoint / f"evaluation_{split}"
    metrics.update(split=split, smoke_only=meta["smoke_only"])
    save_metrics(destination, metrics, classes)
    records = [{"path":r[0],"true_id":a,"true_name":classes[a]["name_zh"],"predicted_id":b,"predicted_name":classes[b]["name_zh"],"score":s,"correct":a==b} for r,a,b,s in zip(dataset.records,truth,predicted,scores)]
    write_csv(destination / "predictions.csv", records, list(records[0]))
    write_csv(destination / "errors.csv", [r for r in records if not r["correct"]], list(records[0]))
    print(f"{split}: accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, samples={len(truth)}", flush=True)
    return metrics

