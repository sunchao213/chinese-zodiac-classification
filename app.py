import hashlib
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from zodiac.common import PROJECT_ROOT, read_json
from zodiac.inference import Predictor
from zodiac.web import STYLES, ranking, section, zodiac_strip


st.set_page_config(page_title="十二生肖 · 图像识别", page_icon="🐯", layout="wide")
st.markdown(STYLES, unsafe_allow_html=True)


def read_metadata(directory):
    try:
        meta = read_json(directory / "metadata.json")
        return meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        return {}


def model_label(meta):
    if meta.get("smoke_only") is True:
        return "流程检查模型"
    if meta.get("smoke_only") is False:
        return "正式训练模型"
    return "模型状态未知"


@st.cache_resource
def get_predictor(path, weights_modified, metadata_modified):
    return Predictor(path, "cpu")


metadata_paths = list((PROJECT_ROOT / 'runs').glob('*/metadata.json'))
metadata_paths += list((PROJECT_ROOT / 'runs/experiments_gpu_20261208').glob('*/metadata.json'))
all_runs = {
    str(path.parent.relative_to(PROJECT_ROOT)): read_metadata(path.parent)
    for path in sorted(metadata_paths)
}
available = [name for name in all_runs if (PROJECT_ROOT / name / "best.pdparams").is_file()]
available.sort(key=lambda name: (Path(name).name not in ('resnet18_D', 'vgg16_C'), model_label(all_runs[name]) != "正式训练模型", name))
trained = [name for name in available if model_label(all_runs[name]) == "正式训练模型"]
final_models = [name for name in trained if Path(name).name in ('resnet18_D', 'vgg16_C')]

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">肖</div><div>'
        '<div class="brand-name">十二生肖识别</div>'
        '<div class="brand-small">ZODIAC VISION LAB</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-label">MODEL / 选择识别模型</div>', unsafe_allow_html=True)
    show_checks = st.toggle("显示其他实验模型", value=False, help="默认使用两个最终模型；其他训练及流程检查模型仅供查看。")
    choices = available if show_checks else (final_models or trained or available)
    if choices:
        selected = st.selectbox(
            "选择模型", choices,
            format_func=lambda name: f"{Path(name).name}（{model_label(all_runs[name])}）",
            key="prediction_model",
        )
        directory = PROJECT_ROOT / selected
        meta = all_runs[selected]
        model_name = {"resnet18": "ResNet18", "vgg16": "VGG16"}.get(meta.get("model"), "图像分类模型")
        st.markdown(f'<div class="model-name">{escape(model_name)}</div>', unsafe_allow_html=True)
        if model_label(meta) == "正式训练模型":
            status = "训练已完成" if "training_seconds" in meta else "已保存阶段权重"
            st.markdown(f'<div class="status-pill"><span class="status-dot"></span>{status}</div>', unsafe_allow_html=True)
        else:
            st.warning("当前为流程检查模型，结果不代表正式识别能力。请优先使用正式训练模型。")
        st.markdown("---")
        st.markdown(
            '<div class="model-detail">识别范围　12 个生肖类别<br>上传图片后点击“开始识别”</div>',
            unsafe_allow_html=True,
        )
    else:
        selected, meta = None, {}
        st.info("尚无可用模型。请先准备好训练权重和配套配置。")
    st.markdown("---")
    st.markdown('<div class="sidebar-label">ABOUT / 识别说明</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-note">支持动物照片、插画与生肖形象<br>推荐单个主体、背景简洁的图片</div>', unsafe_allow_html=True)
    st.caption("图片在本机处理，不会上传到第三方服务。")

st.markdown(
    '<div class="topline"><span>计算机视觉 / 课程实践</span>'
    '<span class="local-badge">● 本地图片识别</span></div>'
    '<div class="hero"><div><div class="eyebrow">TWELVE SIGNS · ONE IMAGE</div>'
    '<h1>十二生肖，<span>一眼识别。</span></h1>'
    '<p>从一张图片出发，探索动物形象与生肖的联系。<br>上传、识别，查看模型给出的三个候选结果。</p></div>'
    '<div class="seal" aria-hidden="true"><div class="seal-inner">十二<br>生肖</div></div></div>',
    unsafe_allow_html=True,
)

with st.container():
    raw, request_key = None, None
    if selected:
        weights_modified = (directory / "best.pdparams").stat().st_mtime_ns
        metadata_modified = (directory / "metadata.json").stat().st_mtime_ns
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(section("01", "上传一张图片", "选择主体清晰的动物照片、插画或生肖形象。"), unsafe_allow_html=True)
            uploaded = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="collapsed")
            if uploaded is not None:
                try:
                    raw = uploaded.getvalue()
                    with Image.open(BytesIO(raw)) as source:
                        image = source.copy()
                    request_key = (selected, weights_modified, metadata_modified, hashlib.sha256(raw).hexdigest()) if selected else None
                    st.markdown(
                        f'<div class="preview-label"><span>图片预览</span><span>{image.width} × {image.height}</span></div>',
                        unsafe_allow_html=True,
                    )
                    # Limit very tall previews; prediction still uses the full image.
                    preview = image.copy()
                    preview.thumbnail((760, 440))
                    st.image(preview, width=min(preview.width, 460))
                except Exception:
                    st.error("这张图片无法读取，请重新选择 JPG 或 PNG 图片。")
                    raw = None
            else:
                st.markdown(
                    '<div class="empty-upload"><div class="upload-art">'
                    '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">'
                    '<rect x="5" y="6" width="26" height="24" rx="5" stroke="currentColor" stroke-width="1.5"/>'
                    '<circle cx="12.5" cy="13.5" r="2.5" stroke="currentColor" stroke-width="1.5"/>'
                    '<path d="M6 25l8-8 5 5 5-6 7 8" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'
                    '</svg></div><div class="empty-title">让一张图片开启识别</div>'
                    '<div class="empty-desc">支持 JPG、PNG、WEBP 等格式<br>单个主体、背景简洁的图片效果更好</div></div>',
                    unsafe_allow_html=True,
                )
            clicked = st.button("开始识别 →", type="primary", width="stretch", disabled=raw is None or selected is None)
            if clicked:
                try:
                    with st.spinner("正在观察图片中的生肖形象…"):
                        predictor = get_predictor(str(directory), weights_modified, metadata_modified)
                        rows = predictor.predict(BytesIO(raw))
                    st.session_state["prediction_result"] = {"key": request_key, "rows": rows}
                except Exception as exc:
                    st.session_state.pop("prediction_result", None)
                    st.error(f"暂时无法识别，请检查所选模型：{exc}")

    # Keep results on reruns, but never reuse them for a different image or model version.
    saved = st.session_state.get("prediction_result", {})
    rows = saved.get("rows") if request_key is not None and saved.get("key") == request_key else None
    with right:
        with st.container(border=True):
            st.markdown(section("02", "查看识别结果", "对十二个类别进行比较，展示分数最高的三个候选。"), unsafe_allow_html=True)
            if rows:
                top = rows[0]
                st.markdown('<div class="result-overline">模型首选 / TOP PREDICTION</div>', unsafe_allow_html=True)
                animal, score = st.columns([1, 1])
                with animal:
                    st.markdown(f'<div class="animal-en">{escape(top["class"])}</div>', unsafe_allow_html=True)
                    st.subheader(top["name_zh"])
                with score:
                    st.markdown(
                        f'<div class="result-score" style="text-align:right">{top["score"]:.1%}</div>'
                        '<div class="score-label">模型分数</div>', unsafe_allow_html=True,
                    )
                st.markdown(zodiac_strip(top["name_zh"]), unsafe_allow_html=True)
                st.markdown(ranking(rows), unsafe_allow_html=True)
                if top["score"] < .5:
                    st.info("候选分数较分散，可以试试主体更清晰、背景更简洁的图片。")
                st.caption("模型分数反映相对置信程度，不是经过校准的正确概率；最终以实际图片内容为准。")
                if meta.get("smoke_only") is True:
                    st.warning("流程检查模型的预测不能用于评估正式识别能力。")
            else:
                st.markdown(
                    '<div class="result-empty"><div class="result-symbol">肖</div>'
                    '<div class="empty-title">等待一位生肖朋友</div>'
                    '<div class="result-hint">在左侧上传图片，点击“开始识别”<br>类别与候选分数将在这里呈现</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(zodiac_strip(), unsafe_allow_html=True)
        st.markdown(
            '<div class="tip-card">识别小贴士 · 尽量保留完整主体，避免多个动物同时入镜。'
            '截图中的文字、边框和复杂背景可能影响模型判断。</div>', unsafe_allow_html=True,
        )

st.markdown(
    '<div class="footer"><span>十二生肖图像识别 · ZODIAC VISION LAB</span>'
    '<span>基于 PaddlePaddle · 课程实践作品</span></div>', unsafe_allow_html=True,
)

