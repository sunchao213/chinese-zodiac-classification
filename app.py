import hashlib
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from zodiac.common import PROJECT_ROOT, read_json
from zodiac.inference import Predictor
from zodiac.web import SIMPLE_STYLES


st.set_page_config(page_title="十二生肖识别", page_icon="🐯", layout="wide")
st.markdown(SIMPLE_STYLES, unsafe_allow_html=True)


def read_metadata(directory):
    try:
        metadata = read_json(directory / "metadata.json")
        return metadata if isinstance(metadata, dict) else {}
    except (OSError, ValueError):
        return {}


@st.cache_resource
def get_predictor(path, weights_modified, metadata_modified):
    return Predictor(path, "cpu")


paths = list((PROJECT_ROOT / "runs").glob("*/metadata.json"))
paths += list((PROJECT_ROOT / "runs/experiments_gpu_20261208").glob("*/metadata.json"))
models = {}
for path in sorted(paths):
    if (path.parent / "best.pdparams").is_file():
        models[str(path.parent.relative_to(PROJECT_ROOT))] = read_metadata(path.parent)

st.title("十二生肖识别")
st.write("上传一张图片，同时查看两个模型的识别结果。")

checkpoints = {}
missing = []
for name, label in (("resnet18_D", "ResNet18-D"), ("vgg16_C", "VGG16-C")):
    match = next((key for key, metadata in models.items()
                  if Path(key).name == name and metadata.get("smoke_only") is False), None)
    if match:
        directory = PROJECT_ROOT / match
        checkpoints[label] = (str(directory),
                              (directory / "best.pdparams").stat().st_mtime_ns,
                              (directory / "metadata.json").stat().st_mtime_ns)
    else:
        missing.append(label)
if missing:
    st.warning("缺少正式模型：" + "、".join(missing) + "。请准备完整权重和metadata.json。")

left, resnet_column, vgg_column = st.columns([1.15, 1, 1], gap="large")
raw, request_key = None, None
with left:
    st.markdown('<h2 class="panel-heading">上传图片</h2>', unsafe_allow_html=True)
    uploaded = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="collapsed")
    if uploaded is not None:
        try:
            raw = uploaded.getvalue()
            with Image.open(BytesIO(raw)) as image:
                preview = image.copy()
            preview.thumbnail((700, 460))
            st.image(preview, width=min(preview.width, 520))
            request_key = (tuple(checkpoints.items()), hashlib.sha256(raw).hexdigest())
        except Exception:
            st.error("图片无法读取，请重新选择JPG或PNG。")
            raw = None
    else:
        st.markdown('<div class="empty-panel">请选择一张图片</div>', unsafe_allow_html=True)

    if st.button("开始识别", type="primary", width="stretch", disabled=raw is None or bool(missing)):
        results, errors = {}, {}
        for label, checkpoint in checkpoints.items():
            try:
                with st.spinner(f"{label} 正在识别…"):
                    predictor = get_predictor(*checkpoint)
                    results[label] = predictor.predict(BytesIO(raw))
            except Exception as error:
                errors[label] = f"识别失败：{error}"
        st.session_state["dual_prediction_result"] = {"key": request_key, "results": results, "errors": errors}

saved = st.session_state.get("dual_prediction_result", {})
current = saved if request_key is not None and saved.get("key") == request_key else {}
for column, label in ((resnet_column, "ResNet18-D"), (vgg_column, "VGG16-C")):
    with column:
        st.markdown(f'<h2 class="panel-heading">{label}</h2>', unsafe_allow_html=True)
        rows = current.get("results", {}).get(label)
        if current.get("errors", {}).get(label):
            st.error(current["errors"][label])
        elif rows:
            st.subheader(rows[0]["name_zh"])
            st.markdown(f'<div class="prediction-score">{rows[0]["score"]:.1%}</div>', unsafe_allow_html=True)
            st.markdown('<div class="candidate-title">前三候选</div>', unsafe_allow_html=True)
            for index, row in enumerate(rows, 1):
                st.markdown(
                    '<div class="candidate-row">'
                    f'<span>{index}. {escape(row["name_zh"])}</span>'
                    f'<strong>{row["score"]:.1%}</strong></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-panel">等待识别</div>', unsafe_allow_html=True)

st.caption("支持十二生肖；候选分数不是校准后的正确概率。图片仅在本机处理。")
