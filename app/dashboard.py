"""VoC Insight dashboard (Streamlit).

Run locally:  streamlit run app/dashboard.py
Model: VOC_MODEL_DIR (default models/phobert-onnx) or, if absent, the Hugging Face repo in the
VOC_MODEL_REPO secret/env var. Data: UIT-ViSFD + cached predictions (reports/dataset_predictions.csv.gz).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from voc.analytics import (  # noqa: E402
    aspect_sentiment_counts, negative_share, spike_alerts, weekly_counts, weekly_volume)
from voc.preprocess import ASPECTS  # noqa: E402

DB_PATH = Path(os.environ.get("VOC_DB", "data/voc.db"))
MODEL_FILES = ["voc_config.json", "tokenizer_config.json", "vocab.txt", "bpe.codes",
               "special_tokens_map.json", "added_tokens.json", "tokenizer.json"]
COLORS = {"Positive": "#2a9d8f", "Negative": "#e76f51", "Neutral": "#adb5bd"}
ASPECT_VI = {
    "BATTERY": "Pin", "CAMERA": "Camera", "DESIGN": "Thiết kế", "FEATURES": "Tính năng", "GENERAL": "Chung",
    "PERFORMANCE": "Hiệu năng", "PRICE": "Giá", "SCREEN": "Màn hình", "SER&ACC": "Dịch vụ & phụ kiện",
    "STORAGE": "Bộ nhớ",
}
SENT_VI = {"Positive": "Tích cực", "Negative": "Tiêu cực", "Neutral": "Trung tính"}

st.set_page_config(page_title="VoC Insight", page_icon="📱", layout="wide")


def _secret(name: str) -> str | None:
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:  # no secrets.toml
        return os.environ.get(name)


@st.cache_resource(show_spinner="Đang tải mô hình…")
def load_model():
    from voc.serving import OnnxABSA

    from voc.serving import ONNX_FILE

    local = Path(os.environ.get("VOC_MODEL_DIR", "models/phobert-onnx"))
    if (local / ONNX_FILE).exists():
        return OnnxABSA(local)
    repo = _secret("VOC_MODEL_REPO")
    if not repo:
        return None
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, allow_patterns=[*MODEL_FILES, ONNX_FILE], token=_secret("HF_TOKEN"))
    return OnnxABSA(path)


@st.cache_data(show_spinner="Đang chuẩn bị dữ liệu…")
def load_mentions() -> tuple[pd.DataFrame, pd.DataFrame]:
    from voc.demo_db import build_demo_db
    from voc.store import connect, mentions

    build_demo_db(DB_PATH)
    conn = connect(DB_PATH)
    comments = pd.read_sql_query("SELECT id, text, n_star, created FROM comments", conn,
                                 parse_dates=["created"])
    m = mentions(conn)
    conn.close()
    return m, comments


def chips(preds) -> str:
    if not preds:
        return "_Không nhận ra khía cạnh nào về điện thoại._"
    return "  ".join(
        f"<span style='background:{COLORS[p.sentiment]};color:white;padding:4px 10px;border-radius:12px;"
        f"margin:2px;display:inline-block'>{ASPECT_VI[p.aspect]} · {SENT_VI[p.sentiment]} · {p.confidence:.0%}</span>"
        for p in preds)


st.title("📱 VoC Insight")
st.caption("Phân tích cảm xúc theo khía cạnh cho bình luận tiếng Việt về điện thoại · "
           "PhoBERT fine-tuned (ONNX Runtime) · dữ liệu UIT-ViSFD (11.122 bình luận)")

tab_try, tab_overview, tab_trend, tab_neg = st.tabs(
    ["🔍 Thử một bình luận", "📊 Tổng quan", "📈 Xu hướng & cảnh báo", "⚠️ Bình luận tiêu cực"])

with tab_try:
    examples = [
        "Pin trâu, chụp ảnh đẹp nhưng máy hay bị nóng khi chơi game. Nhân viên tư vấn nhiệt tình.",
        "Mới mua được 1 tuần đã bị lỗi màn hình, gọi bảo hành mãi không ai nghe. Thất vọng.",
        "Giá 5 triệu, thiết kế đẹp, cầm chắc tay, vân tay nhạy.",
    ]
    choice = st.selectbox("Ví dụ", ["(tự nhập)"] + examples)
    text = st.text_area("Bình luận", value="" if choice == "(tự nhập)" else choice, height=110,
                        placeholder="Nhập bình luận về điện thoại…")
    if st.button("Phân tích", type="primary", disabled=not text.strip()):
        model = load_model()
        if model is None:
            st.warning("Chưa có mô hình: đặt models/phobert-onnx hoặc secret VOC_MODEL_REPO.")
        else:
            (preds,) = model.analyze([text])
            st.markdown(chips(preds), unsafe_allow_html=True)
            if preds:
                st.dataframe(pd.DataFrame([{"Khía cạnh": ASPECT_VI[p.aspect], "Mã": p.aspect,
                                            "Cảm xúc": SENT_VI[p.sentiment], "Độ tin cậy": p.confidence}
                                           for p in preds]), hide_index=True, width="stretch")

m_all, comments_all = load_mentions()

with st.sidebar:
    st.header("Bộ lọc")
    dmin, dmax = comments_all["created"].min().date(), comments_all["created"].max().date()
    start, end = st.date_input("Khoảng thời gian", value=(pd.Timestamp("2019-07-01").date(), dmax),
                               min_value=dmin, max_value=dmax)
    stars = st.multiselect("Số sao", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    st.caption("Ngày dạng '2 tuần trước' được quy về mốc thu thập 18/08/2020.")

in_range = lambda d: (d["created"] >= pd.Timestamp(start)) & (d["created"] <= pd.Timestamp(end))  # noqa: E731
m = m_all[in_range(m_all) & m_all["n_star"].isin(stars)]
comments = comments_all[in_range(comments_all) & comments_all["n_star"].isin(stars)]

with tab_overview:
    n_neg = (m["sentiment"] == "Negative").sum()
    top_neg = m[m["sentiment"] == "Negative"]["aspect"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bình luận", f"{len(comments):,}".replace(",", "."))
    c2.metric("Lượt nhắc khía cạnh", f"{len(m):,}".replace(",", "."))
    c3.metric("Tỉ lệ tiêu cực", f"{n_neg / max(len(m), 1):.1%}")
    c4.metric("Bị chê nhiều nhất", ASPECT_VI[top_neg.index[0]] if len(top_neg) else "—")

    tab = aspect_sentiment_counts(m) if len(m) else pd.DataFrame()
    if len(tab):
        long = tab.reset_index().melt(id_vars="aspect", var_name="sentiment", value_name="count")
        long["Khía cạnh"] = long["aspect"].map(ASPECT_VI)
        long["Cảm xúc"] = long["sentiment"].map(SENT_VI)
        order = tab.sum(axis=1).sort_values(ascending=True).index.map(ASPECT_VI).tolist()
        fig = px.bar(long, y="Khía cạnh", x="count", color="Cảm xúc", orientation="h",
                     color_discrete_map={SENT_VI[s]: c for s, c in COLORS.items()},
                     category_orders={"Khía cạnh": order[::-1]}, labels={"count": "Số lượt nhắc"},
                     title="Khía cạnh × cảm xúc")
        st.plotly_chart(fig, width="stretch")
        share = (tab.T / tab.sum(axis=1).clip(lower=1)).T
        share.index = share.index.map(ASPECT_VI)
        share.columns = share.columns.map(SENT_VI)
        st.plotly_chart(px.imshow(share.round(2), text_auto=".0%", color_continuous_scale="Blues",
                                  labels={"x": "Cảm xúc", "y": "Khía cạnh", "color": "Tỉ trọng"},
                                  aspect="auto", title="Tỉ trọng cảm xúc theo khía cạnh"), width="stretch")

with tab_trend:
    pick = st.multiselect("Khía cạnh", list(ASPECTS), default=["BATTERY", "PERFORMANCE", "FEATURES", "SER&ACC"],
                          format_func=ASPECT_VI.get)
    # Relative dates ('2 tuần trước') are only known to the week and would pile up just before the crawl
    # date, creating fake spikes, so trends use exact dates only.
    m_exact = m[m["date_approx"] == 0]
    st.caption(f"Xu hướng chỉ dùng {m_exact['comment_id'].nunique():,} bình luận có ngày chính xác "
               "(bỏ các bình luận ghi '… trước').".replace(",", "."))
    share = negative_share(m_exact)
    if len(share):
        share = share[pick].loc["2019-01-01":]
        share.columns = share.columns.map(ASPECT_VI)
        fig = px.line(share, markers=True, labels={"value": "Tỉ lệ tiêu cực", "created": "Tháng",
                                                   "variable": "Khía cạnh"},
                      title="Tỉ lệ lượt nhắc tiêu cực theo tháng")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(legend_title_text="Khía cạnh")
        st.plotly_chart(fig, width="stretch")

    weekly = weekly_counts(m_exact)
    if len(weekly):  # drop the last week if it is not complete
        last_day = m_exact["created"].max()
        weekly = weekly[weekly.index + pd.Timedelta(days=6) <= last_day]
    alerts = spike_alerts(weekly, volume=weekly_volume(m_exact, weekly.index)) if len(weekly) else spike_alerts(weekly)
    st.subheader("Cảnh báo phàn nàn tăng đột biến")
    st.caption("Tỉ lệ phàn nàn = số lượt tiêu cực về một khía cạnh / số bình luận trong tuần (để không nhầm "
               "lượng bình luận tăng với phàn nàn tăng). Một tuần bị cảnh báo khi tỉ lệ này vượt trung bình + 3 độ "
               "lệch chuẩn của 8 tuần trước đó và có ít nhất 5 lượt tiêu cực.")
    if len(weekly):
        w = weekly[pick].loc["2019-01-01":]
        w.columns = w.columns.map(ASPECT_VI)
        fig = px.line(w, labels={"value": "Lượt tiêu cực / tuần", "created": "Tuần", "variable": "Khía cạnh"})
        fig.update_layout(legend_title_text="Khía cạnh")
        a = alerts[alerts["aspect"].isin(pick)]
        if len(a):
            fig.add_scatter(x=a["week"], y=a["count"], mode="markers", name="Cảnh báo",
                            marker=dict(color="red", size=11, symbol="x"))
        st.plotly_chart(fig, width="stretch")
    if len(alerts):
        show = alerts.sort_values("week", ascending=False).assign(
            aspect=lambda d: d["aspect"].map(ASPECT_VI), week=lambda d: d["week"].dt.date)
        for col in ("value", "baseline", "threshold"):
            show[col] = (show[col] * 100).round(1)
        st.dataframe(show.rename(columns={"week": "Tuần", "aspect": "Khía cạnh", "count": "Lượt tiêu cực",
                                          "value": "Tỉ lệ phàn nàn (%)", "baseline": "Trung bình 8 tuần (%)",
                                          "threshold": "Ngưỡng (%)"}),
                     hide_index=True, width="stretch")
    else:
        st.info("Không có cảnh báo trong khoảng thời gian đã chọn.")

with tab_neg:
    aspect = st.selectbox("Khía cạnh", list(ASPECTS), index=list(ASPECTS).index("PERFORMANCE"),
                          format_func=ASPECT_VI.get)
    neg = (m[(m["aspect"] == aspect) & (m["sentiment"] == "Negative")]
           .sort_values(["confidence", "created"], ascending=False).head(50))
    st.caption(f"{len(m[(m['aspect'] == aspect) & (m['sentiment'] == 'Negative')])} lượt tiêu cực; "
               "hiển thị 50 bình luận mô hình chắc chắn nhất.")
    st.dataframe(neg[["created", "n_star", "confidence", "text"]].rename(
        columns={"created": "Ngày", "n_star": "Sao", "confidence": "Độ tin cậy", "text": "Bình luận"}),
        hide_index=True, width="stretch",
        column_config={"Ngày": st.column_config.DateColumn(format="DD/MM/YYYY"),
                       "Độ tin cậy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

st.divider()
st.caption("Dữ liệu: UIT-ViSFD (Phan et al., 2021, arXiv:2105.15079), chỉ dùng cho nghiên cứu. "
           "Mô hình: vinai/phobert-base-v2 (AGPL-3.0), fine-tune trên tập train.")
