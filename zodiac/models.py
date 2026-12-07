from . import common  # configure model cache before importing Paddle
import paddle
from paddle import nn
from paddle.vision import models


class VGG16Classifier(nn.Layer):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = models.vgg16(pretrained=pretrained)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2D((1, 1))
        self.classifier = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 12))

    def forward(self, images):
        features = self.pool(self.features(images))
        return self.classifier(paddle.flatten(features, start_axis=1))


def build_model(name, pretrained=False):
    # Paddle vision's download helper uses this directory for official weights.
    from paddle.utils import download
    weights = common.PROJECT_ROOT / ".cache" / "paddle" / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    download.WEIGHTS_HOME = str(weights)
    if name == "resnet18":
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.weight.shape[0], 12)
    elif name == "vgg16":
        # Lightweight head keeps 13 VGG16 convolutions, while fitting student hardware.
        # This is intentionally a modified VGG16, documented in the report.
        model = VGG16Classifier(pretrained=pretrained)
    else:
        raise ValueError("Supported models: resnet18, vgg16")
    return model


def load_checkpoint(directory, device="cpu"):
    from pathlib import Path
    path = Path(directory)
    meta = common.read_json(path / "metadata.json")
    if meta.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint metadata version")
    # A web worker may start in static mode; checkpoint parameters must be eager.
    with paddle.base.dygraph.guard(device):
        model = build_model(meta["model"], pretrained=False)
        model.set_state_dict(paddle.load(str(path / "best.pdparams")))
        model.eval()
    return model, meta

