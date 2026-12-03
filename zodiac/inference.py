from .data import open_rgb, preprocess
from .models import load_checkpoint
import paddle


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        self.model, self.metadata = load_checkpoint(checkpoint, device)

    def predict(self, source, top_k=3):
        if not 1 <= top_k <= 12:
            raise ValueError("top_k must be 1..12")
        prep = self.metadata["preprocess"]
        image = preprocess(open_rgb(source), prep["image_size"], "none", prep["mean"], prep["std"])
        with paddle.no_grad():
            scores = paddle.nn.functional.softmax(self.model(paddle.to_tensor(image[None])), axis=1).numpy()[0]
        indices = scores.argsort()[::-1][:top_k]
        return [{"id":int(i), "class":self.metadata["classes"][i]["folder"], "name_zh":self.metadata["classes"][i]["name_zh"], "score":float(scores[i])} for i in indices]

