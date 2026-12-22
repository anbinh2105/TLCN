"""Wide historical-replay UI; all model inference remains delegated to FastAPI."""
from __future__ import annotations

import math
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from ml.inference_v1 import streamlit_client as client

BUSINESS_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
LOCATION = "CAN_THO_URBAN_CENTER"
MODEL_NAMES = {"xgboost": "XGBoost / Core", "svr": "SVR / Core"}
ALARM_THRESHOLDS = (1.8, 1.9, 2.0)
ALARM_SOURCE = "https://vksndtc.gov.vn/KND/TT/Lists/TinTuc/Attachments/7541/VanBanGoc_05_signed.pdf"
ALARM_LABELS = (
    "Dưới báo động I", "Báo động I", "Báo động II", "Báo động III trở lên"
)
ALARM_COLORS = ("#16A34A", "#EAB308", "#F97316", "#DC2626")


def finite_value(value):
    """Keep missing/non-finite readings distinct from real water levels."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def reference_alarm_level(value: float) -> str:
    number = finite_value(value)
    if number is None:
        return "Không xác định"
    return ALARM_LABELS[sum(number >= threshold for threshold in ALARM_THRESHOLDS)]


def reference_alarm_color(value: float) -> str:
    number = finite_value(value)
    if number is None:
        return "#64748B"
    return ALARM_COLORS[sum(number >= threshold for threshold in ALARM_THRESHOLDS)]


def local_time(value) -> str:
    """Display ISO timestamps in Vietnam time without altering API inputs."""
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        if stamp.tzinfo is None:
            # Do not silently assign a timezone to an undocumented naive value.
            return str(value)
        return stamp.astimezone(BUSINESS_TZ).strftime("%d/%m/%Y · %H:%M")
    except (TypeError, ValueError):
        return str(value) if value is not None else "—"


def render_error(st, error) -> None:
    category, message = error
    messages = {
        "timeout": "FastAPI quá thời gian chờ. Kiểm tra server trước khi gửi lại để tránh request chồng nhau.",
        "connection": "Không kết nối được FastAPI. Hãy kiểm tra API đang chạy tại URL cấu hình.",
        "insufficient_memory": "Inference bị chặn do thiếu RAM. Giải phóng RAM rồi kiểm tra log FastAPI.",
        "insufficient_history": "Không đủ lịch sử để tạo feature. Chọn origin có tối thiểu 7 ngày dữ liệu trước đó.",
    }
    if category in messages:
        st.error(messages[category])
    elif category in ("invalid_request", "out_of_range"):
        st.error(message)
    else:
        st.error(f"Không thể tạo dự báo: {message}. Kiểm tra log FastAPI.")


def render_alarm_legend(st) -> None:
    a, b, c = ALARM_THRESHOLDS
    ranges = (f"H < {a:.1f} m", f"{a:.1f} ≤ H < {b:.1f} m",
              f"{b:.1f} ≤ H < {c:.1f} m", f"H ≥ {c:.1f} m")
    cols = st.columns(4, gap="small")
    for col, label, interval, color in zip(cols, ALARM_LABELS, ranges, ALARM_COLORS):
        col.markdown(
            f'<div class="tlcn-alarm-key" style="border-left:4px solid {color}">'
            f'<strong style="color:{color}">{label}</strong><br>'
            f'<span>{interval.replace("<", "&lt;")}</span></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        f"Ngưỡng tham chiếu tại trạm Cần Thơ – sông Hậu · "
        f"[Quyết định 05/2020/QĐ-TTg]({ALARM_SOURCE}). "
        "Chưa xác minh hệ cao độ chuẩn; không phải cảnh báo lũ chính thức "
        "hay kết luận về độ sâu ngập đô thị."
    )


def chart_y_axis(values, show_thresholds: bool):
    """Include every finite reading, zero and any visible reference thresholds."""
    levels = [v for value in values if (v := finite_value(value)) is not None]
    levels.append(0.0)
    if show_thresholds:
        levels.extend(ALARM_THRESHOLDS)
    low, high = min(levels), max(levels)
    span = max(high - low, 0.1)
    raw_step = span / 6
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(f * magnitude for f in (1, 2, 2.5, 5, 10) if f * magnitude >= raw_step)
    first = math.floor(low / step)
    last = max(first + 1, math.ceil(high / step))
    ticks = [round(i * step, 10) for i in range(first, last + 1)]
    padding = step * 0.08
    return [min(low, ticks[0]) - padding, max(high, ticks[-1]) + padding], ticks


def main() -> None:
    import altair as alt
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="Dự báo mực nước Cần Thơ", page_icon="🌊", layout="wide"
    )
    st.markdown("""
<style>
[data-testid="stMainBlockContainer"], .main .block-container {
    max-width: 100%;
    padding: 2.6rem clamp(1rem, 3vw, 3rem) 2rem;
}
[data-testid="stVerticalBlock"] { gap: 0.9rem; }
[data-testid="stMetricValue"] { font-size: clamp(1.75rem, 2.6vw, 2.75rem); }
[data-testid="stMetricLabel"] { font-size: 1rem; }
.tlcn-alarm-key {
    padding: .55rem .7rem;
    border-radius: 6px;
    background: rgba(127,127,127,.065);
    font-size: .9rem;
    line-height: 1.55;
}
.tlcn-alarm-pill {
    display: inline-block;
    font-size: .95rem;
    font-weight: 650;
    border: 1px solid currentColor;
    border-radius: 6px;
    padding: .25rem .55rem;
    line-height: 1.4;
}
</style>
""", unsafe_allow_html=True)

    st.title("Dự báo mực nước Cần Thơ")
    st.caption("Khu vực trung tâm Cần Thơ | Dự báo trên dữ liệu lịch sử | Múi giờ Việt Nam (UTC+7)")

    base_url = client.api_base_url()
    try:
        health = client.get_health(base_url=base_url)
        if not (health.get("status") == "ok" and health.get("source_available")):
            st.warning("FastAPI đã phản hồi nhưng nguồn dữ liệu Gold chưa sẵn sàng.")
    except client.ApiClientError as exc:
        st.error(str(exc))

    # Desktop layout: compact controls at left, large result cards at right.
    # Tables and chart remain outside these columns to use the full page width.
    left, right = st.columns([1, 3], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Thời điểm dự báo")
            with st.form("prediction_form"):
                location = st.selectbox(
                    "Địa điểm", [LOCATION], index=0,
                    format_func=lambda _: "Trung tâm Cần Thơ",
                )
                selected_date = st.date_input(
                    "Ngày", value=date(2021, 2, 27),
                    min_value=client.REPLAY_START, max_value=client.REPLAY_END,
                    format="YYYY-MM-DD",
                )
                hour = st.selectbox(
                    "Giờ dự báo (UTC+7)", list(range(24)), index=11,
                    format_func=lambda value: f"{value:02d}:00",
                )
                submitted = st.form_submit_button(
                    "Dự báo mực nước", type="primary", width="stretch"
                )
            st.caption("Dự báo tại 3 mốc: +1 giờ, +3 giờ và +6 giờ.")

    with right:
        st.subheader("Kết quả dự báo")
        if submitted:
            origin = datetime.combine(selected_date, time(hour=hour), tzinfo=BUSINESS_TZ)
            try:
                client.validate_replay_origin(origin)
                with st.spinner("Đang dự báo mực nước và tải dữ liệu quan trắc..."):
                    st.session_state["predictions"] = client.post_predict(
                        location, origin, base_url=base_url
                    )
                    st.session_state["prediction_origin"] = origin.isoformat()
                    try:
                        st.session_state["observations"] = client.post_observations(
                            location, origin, base_url=base_url
                        )
                        st.session_state.pop("observation_error", None)
                    except client.ApiClientError as exc:
                        st.session_state["observations"] = None
                        st.session_state["observation_error"] = str(exc)
                st.session_state.pop("prediction_error", None)
            except client.ApiClientError as exc:
                # Never show previous observations alongside a failed new request.
                for key in ("predictions", "prediction_origin", "observations", "observation_error"):
                    st.session_state.pop(key, None)
                st.session_state["prediction_error"] = (exc.category, str(exc))

        error = st.session_state.get("prediction_error")
        if error:
            render_error(st, error)

        predictions = sorted(
            st.session_state.get("predictions") or [], key=lambda row: row.horizon_hours
        )
        if predictions:
            st.caption(f"Thời điểm bắt đầu: {local_time(st.session_state.get('prediction_origin'))} (UTC+7)")
            cols = st.columns(3, gap="medium")
            for column, row in zip(cols, predictions):
                with column:
                    with st.container(border=True):
                        predicted = finite_value(row.prediction)
                        value = f"{predicted:.4f} m" if predicted is not None else "—"
                        st.metric(f"Sau {row.horizon_hours} giờ", value)
                        st.caption(MODEL_NAMES.get(row.algorithm, row.algorithm))
                        st.caption(f"Mục tiêu: {local_time(row.target_time)}")
                        color = reference_alarm_color(predicted)
                        label = reference_alarm_level(predicted)
                        st.markdown(
                            f'<span class="tlcn-alarm-pill" style="color:{color}">{label}</span>',
                            unsafe_allow_html=True,
                        )
            st.caption("Phân loại theo ngưỡng báo động tham chiếu, dựa trên giá trị dự báo chưa làm tròn.")
        elif not error:
            with st.container(border=True):
                st.info("Chọn ngày và giờ ở bên trái, sau đó bấm Dự báo mực nước để xem kết quả.")

        st.markdown("**Mức báo động tham chiếu**")
        render_alarm_legend(st)

    if predictions:
        st.divider()
        observations = st.session_state.get("observations")
        observation_by_horizon = {row.horizon_hours: row for row in observations or []}
        comparison_rows = []
        chart_rows = []
        for row in predictions:
            observation = observation_by_horizon.get(row.horizon_hours)
            actual = finite_value(observation.observed_water_level_m) if observation else None
            predicted = finite_value(row.prediction)
            comparison_rows.append({
                "Horizon": f"+{row.horizon_hours}h",
                "Thời điểm mục tiêu (UTC+7)": local_time(row.target_time),
                "Mực nước dự báo (m)": predicted,
                "Mức báo động tham chiếu": reference_alarm_level(predicted),
                "Quan trắc thực tế (m)": actual,
                "Sai số tuyệt đối (m)": abs(predicted - actual)
                    if predicted is not None and actual is not None else None,
            })
            chart_rows.append({
                "horizon": row.horizon_hours,
                "target": local_time(row.target_time),
                "forecast": predicted,
                "observed": actual,
            })

        st.subheader("Đối chiếu với quan trắc thực tế")
        if st.session_state.get("observation_error"):
            st.warning("Chưa có dữ liệu quan trắc để đối chiếu; dự báo vẫn được giữ nguyên.")
        comparison_frame = pd.DataFrame(comparison_rows)
        for name in ("Mực nước dự báo (m)", "Quan trắc thực tế (m)", "Sai số tuyệt đối (m)"):
            comparison_frame[name] = pd.to_numeric(comparison_frame[name], errors="coerce").astype(float)
        st.dataframe(
            comparison_frame, hide_index=True, width="stretch",
            column_config={
                "Mực nước dự báo (m)": st.column_config.NumberColumn(format="%.4f"),
                "Quan trắc thực tế (m)": st.column_config.NumberColumn(format="%.4f"),
                "Sai số tuyệt đối (m)": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        st.caption("Ô trống trong cột quan trắc hoặc sai số nghĩa là không có giá trị hợp lệ để đối chiếu.")

        st.subheader("Diễn biến mực nước theo thời hạn dự báo")
        show_thresholds = st.checkbox("Hiển thị 3 đường ngưỡng báo động tham chiếu", value=True)
        # Numeric horizons retain the true 1/3/6-hour spacing. Explicit local-time
        # strings in tooltips avoid browser-timezone-dependent axis formatting.
        # Split both series at missing values, so no line bridges a missing point.
        series_rows = []
        for field, name in (("forecast", "Dự báo"), ("observed", "Quan trắc thực tế")):
            segment = 0
            starts_segment = True
            for row in chart_rows:
                value = row[field]
                if value is None:
                    starts_segment = True
                    continue
                if starts_segment:
                    segment += 1
                    starts_segment = False
                series_rows.append({
                    "horizon": row["horizon"], "target": row["target"],
                    "value": value, "series": name, "segment": f"{field}-{segment}",
                })
        if series_rows:
            data = pd.DataFrame(series_rows)
            # Keep the same Y domain when toggling the reference rules.
            # The domain still adapts to every new prediction, including negatives.
            y_domain, y_ticks = chart_y_axis(data["value"], True)
            y_scale = alt.Scale(domain=y_domain, zero=False, nice=False)
            base = alt.Chart(data).encode(
                x=alt.X("horizon:Q", title="Thời hạn dự báo (giờ)",
                        scale=alt.Scale(domain=[0.7, 6.3], zero=False, nice=False),
                        axis=alt.Axis(values=list(range(1, 7)), labelAngle=0,
                                      labelOverlap=False, labelExpr="'+' + datum.value + 'h'")),
                y=alt.Y("value:Q", title="Mực nước (m)", scale=y_scale,
                        axis=alt.Axis(values=y_ticks)),
                color=alt.Color("series:N", scale=alt.Scale(
                    domain=["Dự báo", "Quan trắc thực tế"], range=["#2563EB", "#F4A6C1"]),
                    legend=alt.Legend(title=None, orient="top")),
                tooltip=[alt.Tooltip("target:N", title="Mục tiêu (UTC+7)"),
                         alt.Tooltip("series:N", title="Chuỗi"),
                         alt.Tooltip("value:Q", title="Mực nước (m)", format=".4f")],
            )
            forecast_chart = base.transform_filter(alt.datum.series == "Dự báo").mark_line(
                point=alt.OverlayMarkDef(filled=True, size=85), strokeWidth=3
            ).encode(detail="segment:N", order="horizon:Q")
            observed_chart = base.transform_filter(alt.datum.series == "Quan trắc thực tế").mark_line(
                point=alt.OverlayMarkDef(filled=True, size=110), strokeWidth=2.5,
                strokeDash=[5, 3],
            ).encode(detail="segment:N", order="horizon:Q")
            # Use the same layer structure and legend space in both checkbox states.
            threshold_data = pd.DataFrame({
                "value": list(ALARM_THRESHOLDS),
                "level": ["Báo động I", "Báo động II", "Báo động III"],
            })
            rules = alt.Chart(threshold_data).mark_rule(
                strokeDash=[6, 5], strokeWidth=1.5,
            ).encode(
                y=alt.Y("value:Q", title="Mực nước (m)", scale=y_scale,
                        axis=alt.Axis(values=y_ticks)),
                color=alt.Color("level:N", scale=alt.Scale(
                    domain=["Báo động I", "Báo động II", "Báo động III"],
                    range=list(ALARM_COLORS[1:])), legend=None),
                tooltip=[alt.Tooltip("level:N", title="Cấp báo động"),
                         alt.Tooltip("value:Q", title="Ngưỡng (m)", format=".2f")],
            )
            if not show_thresholds:
                # No rule marks or hover targets when hidden; no layout change.
                rules = rules.transform_filter("false")
            figure = alt.layer(
                rules, alt.layer(forecast_chart, observed_chart)
            ).resolve_scale(color="independent").properties(height=380)
            _, chart_col, _ = st.columns([1, 8, 1], gap="small")
            with chart_col:
                st.altair_chart(figure, width="stretch")
                # The legend is outside the plotting canvas and always occupies
                # the same space, so showing thresholds cannot compress it.
                legend = "&nbsp;&nbsp;&nbsp;".join(
                    f'<span style="white-space:nowrap; color:{color}">'
                    f'<span style="display:inline-block;width:18px;'
                    f'border-top:2px dashed currentColor;vertical-align:middle;'
                    f'margin-right:5px"></span>{label}: {threshold:.1f} m</span>'
                    for label, threshold, color in zip(
                        ("Báo động I", "Báo động II", "Báo động III"),
                        ALARM_THRESHOLDS, ALARM_COLORS[1:],
                    )
                )
                st.markdown(
                    '<div style="font-size:.85rem;text-align:center;line-height:1.8">'
                    'Ngưỡng tham chiếu: &nbsp;' + legend + '</div>',
                    unsafe_allow_html=True,
                )
                st.caption("Trục thời gian hiển thị từ +1h đến +6h. Hiện chỉ có kết quả tại +1h, +3h và +6h; các mốc còn lại chỉ là nhãn thời gian để dễ theo dõi.")
        else:
            st.info("Chưa có giá trị hợp lệ để vẽ biểu đồ.")

    try:
        model_rows = client.get_models(base_url=base_url)
        with st.expander("Ba mô hình được phục vụ", expanded=False):
            for row in model_rows:
                st.write(f"+{row['horizon_hours']}h — {MODEL_NAMES.get(row['algorithm'], row['algorithm'])}")
    except client.ApiClientError as exc:
        st.warning(f"Chưa xác minh được danh sách mô hình: {exc}")


if __name__ == "__main__":
    main()
