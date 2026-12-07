from pathlib import Path
from io import BytesIO
from zodiac.common import PROJECT_ROOT, read_json
import streamlit as st
from PIL import Image
from zodiac.inference import Predictor

st.set_page_config(page_title="十二生肖识别", page_icon="🐯")
st.title("十二生肖图像识别")
st.caption("上传单个主体的生肖相关图片，查看预测类别和模型分数。")
run_dirs = sorted(str(p.parent.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "runs").glob("*/best.pdparams"))
if not run_dirs:
    st.info("请先完成一次模型训练，再打开预测页面。")
    st.stop()
model_status = {}
for directory in run_dirs:
    try:
        smoke_only = read_json(PROJECT_ROOT / directory / "metadata.json").get("smoke_only")
        model_status[directory] = (
            "流程检查模型" if smoke_only is True else
            "正式训练模型" if smoke_only is False else "模型状态未知"
        )
    except (OSError, ValueError):
        model_status[directory] = "模型状态未知"
# Prefer trained weights over the alphabetically first environment-check run.
run_dirs.sort(key=lambda path: (model_status[path] != "正式训练模型", path))
selected = st.selectbox(
    "选择模型", run_dirs,
    format_func=lambda path: f"{Path(path).name}（{model_status[path]}）",
    key="prediction_model",
)
if model_status[selected] == "流程检查模型":
    st.warning("当前为流程检查模型，结果不代表正式识别能力。请选择标注为“正式训练模型”的选项。")
else:
    st.caption(f"当前模型：{Path(selected).name}（{model_status[selected]}）")
uploaded = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "bmp", "webp"])


@st.cache_resource
def get_predictor(path, modified):
    return Predictor(path, "cpu")


if uploaded is not None:
    try:
        raw = uploaded.getvalue()
        st.image(Image.open(BytesIO(raw)), width=360)
        if st.button("识别", type="primary"):
            directory = PROJECT_ROOT / selected
            predictor = get_predictor(str(directory), (directory / "best.pdparams").stat().st_mtime_ns)
            result = predictor.predict(BytesIO(raw))
            st.subheader(result[0]["name_zh"])
            for row in result:
                st.write(f"{row['name_zh']}：{row['score']:.1%}")
            st.caption("分数表示模型对当前类别的相对置信程度，不是经过校准的正确概率。")
    except Exception as exc:
        st.error(f"暂时无法识别，请检查图片或所选模型：{exc}")

