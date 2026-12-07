import html
import os
from pathlib import Path

import httpx
import streamlit as st

from review_csv import TEXT_ERRORS, InputError, prepare_text, preview_columns
from review_export import export_confirmed

API_BASE = os.environ.get("REVIEW_API_BASE", "http://127.0.0.1:8000/api/v1").rstrip("/")
SAMPLE = Path(__file__).resolve().parent / "samples" / "reviews.csv"
MODEL_LABELS = {"positive": "正向", "review": "待复核", "suspected_negative": "疑似差评", "invalid": "无效"}
HUMAN_LABELS = {None: "未复核", "negative": "确认差评", "positive": "确认正向"}
ROW_ERRORS = {"EMPTY_TEXT": "评论为空", "TEXT_TOO_LONG": "超过 2,000 字符"}


class ServiceError(Exception):
    pass


def predict(path: str, **request_body) -> dict:
    try:
        response = httpx.post(
            f"{API_BASE}/{path}", timeout=httpx.Timeout(60.0, connect=3.0), trust_env=False, **request_body,
        )
    except httpx.TimeoutException as exc:
        raise ServiceError("接口处理超时，请稍后重试。") from exc
    except httpx.RequestError as exc:
        raise ServiceError("连接接口服务失败，请检查 FastAPI 是否已启动。") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ServiceError("接口未返回可读取的结果，请检查服务后重试。") from exc
    if response.is_error:
        raise ServiceError(payload.get("error", {}).get("message", "处理失败，请稍后重试。"))
    return payload


def show_upload() -> None:
    upload_col, sample_col = st.columns([3, 2], gap="medium")
    with upload_col, st.container(border=True, key="import_panel"):
        st.subheader("导入评论")
        uploaded = st.file_uploader("上传 CSV 文件", type=["csv"])
        st.caption("UTF-8 / UTF-8 BOM · 最多 2 MiB · 1,000 条记录")
        if uploaded is not None:
            process_upload(uploaded)

    with sample_col, st.container(border=True, key="sample_panel"):
        st.subheader("样例 CSV")
        st.write("样例包含正向评论、疑似差评、待复核和无效记录，可用于演示完整流程。")
        st.download_button(
            "下载样例", data=SAMPLE.read_bytes(), file_name=SAMPLE.name, mime="text/csv",
            on_click="ignore", icon=":material/download:",
        )
        st.caption("刷新页面会结束当前复核会话。")


def process_upload(uploaded) -> None:
    data = uploaded.getvalue()
    try:
        columns = preview_columns(uploaded.name, data)
    except InputError as exc:
        st.error(exc.message)
        return
    column = st.selectbox(
        "评论所在列", columns, index=columns.index("review") if "review" in columns else 0,
    )
    if not st.button("开始筛查", type="primary", icon=":material/search:"):
        return
    with st.spinner("正在逐条校验并预测…"):
        try:
            result = predict(
                "batch-predictions",
                files={"file": (uploaded.name, data, "text/csv")},
                data={"text_column": column},
            )
        except ServiceError as exc:
            st.error(str(exc))
            return
    st.session_state.batch = {"result": result, "labels": {}, "filename": uploaded.name}
    st.session_state.batch_revision = st.session_state.get("batch_revision", 0) + 1


def set_label(labels: dict[int, str], row_number: int, label: str | None) -> None:
    if label is None:
        labels.pop(row_number, None)
    else:
        labels[row_number] = label


def show_record(item: dict, labels: dict[int, str]) -> None:
    number = item["row_number"]
    status = item["model_status"]
    label = labels.get(number)
    with st.container(border=True, key="record_panel"):
        st.markdown(f"**第 {number} 条评论**")
        st.html(f'<div class="original-review">{html.escape(item["text"]) or "（空评论）"}</div>')
        if status == "invalid":
            st.warning(TEXT_ERRORS[item["error_code"]])
            return
        st.caption(f"模型判定 {MODEL_LABELS[status]}　·　差评评分 {item['negative_score']:.3f}　·　{HUMAN_LABELS[label]}")
        negative, positive, undo = st.columns(3)
        for area, action, name in (
            (negative, "negative", "确认差评"), (positive, "positive", "确认正向"), (undo, None, "撤销复核"),
        ):
            area.button(
                name, key=f"review_{action}", width="stretch", disabled=label == action,
                on_click=set_label, args=(labels, number, action),
            )


def show_batch() -> None:
    current = st.session_state.get("batch")
    if current is None:
        return
    batch, labels = current["result"], current["labels"]
    revision = st.session_state.batch_revision
    st.subheader("筛查结果")
    st.caption(f"{current['filename']} · {batch['total_rows']} 条记录 · 模型 {batch['model_version']}")

    for area, (status, label) in zip(st.columns(4), MODEL_LABELS.items()):
        with area, st.container(border=True, key=f"metric_{status}"):
            st.metric(label, batch["counts"][status])

    filter_model, filter_human, export_column = st.columns([2, 2, 3], vertical_alignment="bottom")
    with filter_model:
        models = st.multiselect(
            "模型状态", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
            placeholder="全部模型状态", key=f"models_{revision}",
        )
    with filter_human:
        human = st.selectbox("人工复核状态", ["全部", *HUMAN_LABELS.values()], key=f"human_{revision}")
    with export_column:
        count, output = export_confirmed(batch, labels)
        st.download_button(
            f"下载已确认差评（{count}）", data=output, file_name="confirmed_negative_reviews.csv",
            mime="text/csv", disabled=count == 0, on_click="ignore", icon=":material/download:",
            width="stretch",
        )

    items = {
        item["row_number"]: item for item in batch["items"]
        if (not models or item["model_status"] in models)
        and (human == "全部" or HUMAN_LABELS[labels.get(item["row_number"])] == human)
    }
    st.caption(f"显示 {len(items)} / {batch['total_rows']} 条记录 · 下载包含当前批次的全部已确认差评")
    if not items:
        st.info("没有符合当前筛选条件的记录。")
        return

    rows = [{
        "序号": number,
        "评论原文": item["text"],
        "模型状态": MODEL_LABELS[item["model_status"]],
        "差评评分": item["negative_score"],
        "人工复核": "—" if item["model_status"] == "invalid" else HUMAN_LABELS[labels.get(number)],
        "无效原因": ROW_ERRORS.get(item["error_code"], ""),
    } for number, item in items.items()]
    st.dataframe(
        rows, hide_index=True, width="stretch",
        column_config={
            "序号": st.column_config.NumberColumn(width="small"),
            "评论原文": st.column_config.TextColumn(width="large"),
            "差评评分": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    selected = st.selectbox(
        "查看原文并复核", list(items), index=None, placeholder="选择记录序号",
        format_func=lambda number: f"第 {number} 条 · {MODEL_LABELS[items[number]['model_status']]}",
        key=f"record_{revision}",
    )
    if selected is not None:
        show_record(items[selected], labels)


def show_single() -> None:
    with st.container(border=True, key="single_panel"):
        st.subheader("单条预测")
        with st.form("single_prediction", border=False):
            text = st.text_area("评论内容", placeholder="输入一条中文外卖评论", height=150)
            st.caption("去除首尾空白后，允许 1–2,000 个字符。")
            submitted = st.form_submit_button("预测差评评分", type="primary", icon=":material/search:")
        if submitted:
            st.session_state.pop("single_result", None)
            _, error = prepare_text(text)
            if error:
                st.error(TEXT_ERRORS[error])
            else:
                with st.spinner("正在预测…"):
                    try:
                        st.session_state.single_result = predict("predictions", json={"text": text})
                    except ServiceError as exc:
                        st.error(str(exc))

        result = st.session_state.get("single_result")
        if result:
            decision, score = st.columns(2)
            decision.metric("模型判定", MODEL_LABELS[result["model_status"]])
            score.metric("差评评分", f"{result['negative_score']:.3f}")
            st.caption(f"模型版本 {result['model_version']}")


def main() -> None:
    st.set_page_config(page_title="外卖差评筛查", layout="wide")
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] {max-width: 1120px; padding-top: 3rem; padding-bottom: 4rem;}
        [data-testid="stCaptionContainer"] p {color: #6d6055;}
        [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {min-height: 44px;}
        .st-key-page_header {padding-bottom: 1rem; border-bottom: 1px solid #e8ded3; margin-bottom: .25rem;}
        .st-key-page_header h1 {font-weight: 760; letter-spacing: -.04em;}
        .st-key-import_panel, .st-key-sample_panel, .st-key-single_panel, .st-key-record_panel {
            background: #fffefa; border-radius: .875rem;
        }
        .st-key-sample_panel {background: #fff2e4;}
        [class*="st-key-metric_"] [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums; font-weight: 680;
        }
        .st-key-metric_positive {background: #eef6ef;}
        .st-key-metric_review {background: #fff4df;}
        .st-key-metric_suspected_negative {background: #fff0ec;}
        .st-key-metric_invalid {background: #f1efec;}
        .original-review {white-space: pre-wrap; overflow-wrap: anywhere; font-size: 1rem; line-height: 1.65;}
        @media(max-width: 600px) {
            [data-testid="stMainBlockContainer"] {padding-top: 2rem;}
        }
        </style>
    """)
    with st.container(key="page_header"):
        st.title("外卖差评筛查")
        st.caption("按模型评分定位需要人工确认的中文外卖评论。")
    batch_tab, single_tab = st.tabs(["批量筛查", "单条预测"])
    with batch_tab:
        show_upload()
        show_batch()
    with single_tab:
        show_single()


if __name__ == "__main__":
    main()
