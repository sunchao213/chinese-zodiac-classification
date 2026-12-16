"""Presentation helpers for the local demo; no training state lives here."""
from html import escape

ZODIAC = ["鼠", "牛", "虎", "兔", "龙", "蛇", "马", "羊", "猴", "鸡", "狗", "猪"]

SIMPLE_STYLES = """
<style>
.stApp, [data-testid="stHeader"] { background:#fff; color:#000; }
html, body, .stApp { font-family:"Microsoft YaHei","Segoe UI",sans-serif; }
.block-container { max-width:1400px; padding:1.8rem 3rem 2rem; }
h1 { color:#000 !important; font-size:clamp(38px,4vw,54px) !important; font-weight:800 !important; }
h2.panel-heading { color:#000; font-size:30px; font-weight:750; padding:18px 0 12px; border-top:2px solid #000; }
.stApp p, .stApp label, .stApp li { color:#000; font-size:22px; line-height:1.65; }
[data-testid="stRadio"] label p { font-size:26px; font-weight:750; }
[data-testid="stRadio"] [role="radiogroup"] { gap:2.5rem; margin:10px 0 24px; }
[data-testid="stRadio"] [role="radiogroup"] label { padding:12px 20px; border:2px solid #000; border-radius:6px; }
[data-testid="stRadio"] input { accent-color:#000; }
[data-testid="stFileUploaderDropzone"] { background:#fff; border:2px dashed #777; }
.stButton > button { background:#000 !important; border:2px solid #000 !important; color:#fff !important; min-height:64px; border-radius:6px; }
.stButton > button p { color:#fff !important; font-size:26px; font-weight:750; }
.stButton > button:disabled { background:#eee !important; border-color:#ccc !important; }
.stButton > button:disabled p { color:#666 !important; }
[data-testid="stFileUploader"] button { background:#fff; color:#000; border:2px solid #000; font-size:20px; }
.empty-panel { min-height:200px; display:flex; align-items:center; justify-content:center; border:1px solid #ddd; color:#444; font-size:24px; padding:24px; text-align:center; }
[data-testid="stSubheader"] h3 { font-size:72px !important; font-weight:800 !important; color:#000 !important; }
.prediction-score { font-size:44px; font-weight:750; color:#000; line-height:1.2; margin:0 0 22px; }
.candidate-title { color:#000; font-size:24px; font-weight:700; margin-bottom:8px; }
.candidate-row { display:flex; justify-content:space-between; font-size:26px; color:#000; border-bottom:1px solid #ddd; padding:12px 0; }
[data-testid="stCaptionContainer"] p { font-size:18px; color:#444; }
[data-testid="stImage"] img { max-height:460px; object-fit:contain; }
@media(max-width:800px) { .block-container { padding:1.2rem 1rem; } .stApp p {font-size:20px;} [data-testid="stRadio"] [role="radiogroup"] {gap:.5rem;} }
</style>
"""

STYLES = """
<style>
:root { --ink:#233b36; --muted:#73817b; --accent:#bc543c; --line:#e6e5dc; }
.stApp { background:#f7f7f2; color:var(--ink); }
[data-testid="stHeader"] { background:rgba(247,247,242,.92); }
.block-container { max-width:1250px; padding:2.1rem 2.8rem 2rem; }
html, body, .stApp { font-family:"Segoe UI","Microsoft YaHei",sans-serif; }
h1,h2,h3,p { color:var(--ink); }
[data-testid="stSidebar"] { background:#eeefe7; border-right:1px solid #e0e3d8; }
[data-testid="stSidebar"] > div:first-child { padding-top:1.5rem; }
[data-testid="stSidebar"] .stSelectbox label { font-size:.82rem; color:#53655d; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#fafbf7; border-color:#d9dfd3; border-radius:10px; }
[data-testid="stSidebar"] hr { border-color:#d9dfd3; margin:1.5rem 0; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius:16px !important; border-color:var(--line) !important; background:#fffefa; }
[data-testid="stFileUploader"] { margin-top:.4rem; }
[data-testid="stFileUploaderDropzone"] { background:#f4f5ef; border:1px dashed #c5cec0; border-radius:12px; }
[data-testid="stFileUploaderDropzone"] button { border-radius:8px; background:#fffefa; border-color:#d4dcd0; }
.stButton > button { min-height:46px; border-radius:10px; font-weight:600; letter-spacing:.04em; }
.stButton > button[kind="primary"] { background:#bc543c; border-color:#bc543c; color:white; }
.stButton > button[kind="primary"] p { color:white; }
.stButton > button[kind="primary"]:hover { background:#a8442f; border-color:#a8442f; }
[data-testid="stDownloadButton"] > button, [data-testid="stLinkButton"] > a { border-radius:9px; }
[data-testid="stTabs"] [role="tablist"] { gap:2rem; border-bottom:1px solid var(--line); margin-bottom:1.2rem; }
[data-testid="stTabs"] [role="tab"] { height:3.1rem; padding:0 .15rem; color:#718079; font-size:.92rem; }
[data-testid="stTabs"] [aria-selected="true"] { color:var(--ink); font-weight:650; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:#bc543c; height:3px; }
[data-testid="stImage"] img { border-radius:10px; }
[data-testid="stMetricValue"] { font-size:1.75rem; color:var(--ink); }
[data-testid="stMetricLabel"] { color:#73817b; font-size:.8rem; }
[data-testid="stCaptionContainer"] p { font-size:.78rem; line-height:1.7; color:#73817b; }
.brand { display:flex; align-items:center; gap:11px; margin:0 0 27px; }
.brand-mark { display:grid; place-items:center; width:38px; height:38px; border-radius:11px; background:#bc543c; color:#fff8ef; font:24px "STKaiti","KaiTi",serif; }
.brand-name { font-size:.92rem; font-weight:700; letter-spacing:.1em; }
.brand-small { font-size:.57rem; color:#77847b; letter-spacing:.21em; margin-top:3px; }
.sidebar-label { color:#7d897d; letter-spacing:.14em; font-size:.67rem; margin:1.2rem 0 .55rem; }
.model-name { font-size:1.28rem; font-weight:650; margin:12px 0 3px; }
.model-detail { color:#728176; font-size:.78rem; line-height:1.8; }
.status-pill { display:inline-flex; align-items:center; gap:6px; padding:5px 9px; font-size:.68rem; border:1px solid #cfdbcb; background:#e7eee1; color:#4a6549; border-radius:20px; margin-top:12px; }
.status-dot { height:5px; width:5px; border-radius:50%; background:#67805a; }
.side-note { font-size:.75rem; color:#6e7c71; line-height:1.8; margin-top:8px; }
.topline { display:flex; justify-content:space-between; align-items:center; color:#7c887e; font-size:.65rem; letter-spacing:.13em; }
.local-badge { border:1px solid #dfe5d8; border-radius:20px; padding:5px 10px; font-size:.67rem; letter-spacing:.02em; }
.hero { display:flex; align-items:center; justify-content:space-between; gap:20px; padding:28px 0 18px; }
.eyebrow { font-size:.68rem; color:#b25a43; letter-spacing:.16em; margin-bottom:12px; }
.hero h1 { font-family:"Noto Serif CJK SC","Songti SC","SimSun",serif; font-size:clamp(2rem,3.5vw,3rem); line-height:1.3; font-weight:600; margin:0 0 13px; letter-spacing:.02em; padding:0; }
.hero h1 span { color:#bc543c; }
.hero p { color:#7b857c; font-size:.85rem; line-height:1.9; margin:0; }
.seal { flex-shrink:0; width:118px; height:118px; border:1px solid #c07962; border-radius:50%; display:grid; place-content:center; transform:rotate(7deg); margin:5px 20px; box-shadow:inset 0 0 0 7px #f7f7f2,inset 0 0 0 8px #e1c1ae; color:#ba7159; }
.seal-inner { width:58px; font:26px/1.25 "STKaiti","KaiTi",serif; letter-spacing:3px; text-align:center; }
.zodiac-strip { display:grid; grid-template-columns:repeat(12,1fr); gap:6px; margin:6px 0 22px; }
.zodiac-token { text-align:center; font-family:"STKaiti","KaiTi",serif; font-size:1rem; color:#899386; padding:9px 0; border-radius:8px; border:1px solid #e5e7dd; background:#f2f3ec; }
.zodiac-token.active { background:#bc543c; color:#fff8ef; border-color:#bc543c; }
.section-kicker { display:flex; align-items:center; gap:8px; font-size:.82rem; font-weight:600; color:#53654c; margin:1px 0 9px; }
.step { display:inline-grid; place-items:center; width:21px; height:21px; border-radius:6px; background:#edf0e5; color:#698064; font-size:.65rem; }
.section-title { font-size:1.08rem; font-weight:650; color:#2f433b; margin:0 0 6px; }
.section-desc { font-size:.78rem; line-height:1.7; color:#7e897e; margin-bottom:14px; }
.empty-upload { padding:32px 12px 27px; text-align:center; }
.upload-art { width:75px; height:75px; display:grid; place-items:center; margin:0 auto 17px; background:#ecf0e4; border-radius:24px; color:#84957a; }
.empty-title { font-size:.93rem; color:#52674d; margin-bottom:7px; }
.empty-desc { font-size:.75rem; color:#91a087; line-height:1.9; }
.preview-label { display:flex; justify-content:space-between; font-size:.7rem; color:#829078; margin:5px 0 10px; }
.result-empty { min-height:270px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; }
.result-symbol { width:90px; height:90px; display:grid; place-items:center; background:#f5efe4; border-radius:50%; color:#c6b58f; font:46px "STKaiti","KaiTi",serif; margin-bottom:18px; border:1px solid #eee5d4; }
.result-hint { color:#87917f; font-size:.8rem; line-height:1.9; }
.result-overline { font-size:.68rem; letter-spacing:.12em; color:#9b8a6f; margin:5px 0 15px; }
.animal-en { color:#9a9e8e; font-size:.65rem; letter-spacing:.12em; text-transform:uppercase; }
.result-score { color:#bc543c; font-size:2rem; font-weight:600; letter-spacing:-.03em; }
.score-label { font-size:.65rem; color:#969582; text-align:right; margin-top:0; }
.ranking { padding:2px 0 10px; }
.ranking-label { display:flex; align-items:center; justify-content:space-between; font-size:.8rem; margin-bottom:7px; }
.rank-id { display:inline-block; color:#a1a98f; font-size:.66rem; width:24px; }
.ranking-track { height:6px; border-radius:5px; background:#f0f1e9; overflow:hidden; margin-left:24px; }
.ranking-fill { height:100%; border-radius:5px; background:#99aa87; }
.tip-card { padding:16px 18px; border:1px solid #e3e7d9; border-radius:12px; background:#f1f3e9; color:#6e8062; font-size:.77rem; line-height:1.9; margin-top:14px; }
.comparison-wrap { overflow-x:auto; border:1px solid #e3e6da; border-radius:12px; }
.comparison-table { width:100%; border-collapse:collapse; white-space:nowrap; font-size:.8rem; }
.comparison-table th { background:#edf0e5; color:#63775a; font-weight:600; text-align:left; }
.comparison-table th, .comparison-table td { padding:15px 17px; border-bottom:1px solid #e6e9de; }
.comparison-table td { background:#fffefa; color:#52644b; }
.comparison-table tr:last-child td { border-bottom:0; }
.footer { margin:25px 0 0; padding-top:16px; border-top:1px solid #e5e7dd; display:flex; justify-content:space-between; color:#929b8b; font-size:.65rem; letter-spacing:.03em; }
@media (max-width:800px) {
 .block-container { padding:1.3rem 1rem 2rem; }
 .hero { padding-top:24px; } .hero h1 { font-size:2rem; }
 .seal { width:83px; height:83px; margin-right:0; } .seal-inner { font-size:21px; width:49px; }
 .topline { font-size:.57rem; } .zodiac-strip { gap:3px; } .zodiac-token { font-size:.85rem; }
 [data-testid="stTabs"] [role="tablist"] { gap:1.2rem; }
 .footer { gap:12px; } .result-score { font-size:1.7rem; }
}
</style>
"""


def section(number, title, description):
    return (f'<div class="section-kicker"><span class="step">{escape(number)}</span> '
            f'{escape(title)}</div><div class="section-desc">{escape(description)}</div>')


def zodiac_strip(active=None):
    return '<div class="zodiac-strip">' + ''.join(
        f'<div class="zodiac-token{" active" if name == active else ""}">{name}</div>'
        for name in ZODIAC
    ) + '</div>'


def ranking(rows):
    return ''.join(
        '<div class="ranking"><div class="ranking-label">'
        f'<span><span class="rank-id">0{index}</span>{escape(row["name_zh"])}</span>'
        f'<span>{row["score"]:.1%}</span></div><div class="ranking-track">'
        f'<div class="ranking-fill" style="width:{max(0, min(100, row["score"] * 100)):.2f}%;'
        f'background:{"#bc543c" if index == 1 else "#99aa87"}"></div></div></div>'
        for index, row in enumerate(rows, 1)
    )


def comparison_table(records):
    columns = ["实验名称", "模型", "状态", "最佳轮次", "验证准确率", "验证 Macro F1"]
    headings = ''.join(f'<th>{name}</th>' for name in columns)
    body = []
    for record in records:
        cells = []
        for name in columns:
            value = record.get(name)
            if value is None:
                value = "—"
            elif name == "验证准确率":
                value = f"{value:.2%}"
            elif name == "验证 Macro F1":
                value = f"{value:.4f}"
            cells.append(f'<td>{escape(str(value))}</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    return ('<div class="comparison-wrap"><table class="comparison-table">'
            f'<thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
