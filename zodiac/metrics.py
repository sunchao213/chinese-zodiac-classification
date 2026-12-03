import numpy as np

from .common import write_csv, write_json


def classification_metrics(truth, predictions, classes):
    truth = np.asarray(truth, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    n = len(classes)
    if truth.shape != predictions.shape or truth.ndim != 1 or len(truth) == 0:
        raise ValueError("Expected equally sized, nonempty label vectors")
    if np.any(truth < 0) or np.any(truth >= n) or np.any(predictions < 0) or np.any(predictions >= n):
        raise ValueError("Label outside class mapping")
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (truth, predictions), 1)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(n, dtype=float), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(n, dtype=float), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n, dtype=float), where=(precision + recall) != 0)
    per_class = [{"id":c["id"], "class":c["folder"], "name_zh":c["name_zh"], "precision":float(precision[i]), "recall":float(recall[i]), "f1":float(f1[i]), "support":int(support[i])} for i,c in enumerate(classes)]
    return {"accuracy":float(tp.sum()/len(truth)), "macro_precision":float(precision.mean()), "macro_recall":float(recall.mean()), "macro_f1":float(f1.mean()), "samples":len(truth), "per_class":per_class, "confusion_matrix":cm.tolist()}


def save_metrics(directory, metrics, classes):
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "metrics.json", metrics)
    write_csv(directory / "per_class.csv", metrics["per_class"], list(metrics["per_class"][0]))
    names = [c["folder"] for c in classes]
    write_csv(directory / "confusion_matrix.csv", [{"true_class":names[i], **dict(zip(names, row))} for i,row in enumerate(metrics["confusion_matrix"])], ["true_class"]+names)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    cm = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(10, 9))
    graph = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names, xlabel="Predicted class", ylabel="True class", title="Confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(graph, ax=ax)
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrix.png", dpi=160)
    plt.close(fig)

