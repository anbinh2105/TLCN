"""Historical Replay UI. All model inference is delegated to FastAPI."""
from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from ml.inference_v1 import streamlit_client as client

BUSINESS_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
LOCATION = "CAN_THO_URBAN_CENTER"
MODEL_NAMES = {"xgboost": "XGBoost / Core", "svr": "SVR / Core"}


def main() -> None:
    import altair as alt
    import streamlit as st
    import pandas as pd

    st.set_page_config(page_title="Dự báo mực nước Cần Thơ", page_icon="🌊", layout="centered")
    st.title("Dự báo mực nước Cần Thơ")
    st.caption("Dự báo trên dữ liệu lịch sử")

    base_url = client.api_base_url()
    try:
        health = client.get_health(base_url=base_url)
        if not (health.get("status") == "ok" and health.get("source_available")):
            st.warning("FastAPI đã phản hồi nhưng nguồn Gold Parquet chưa sẵn sàng.")
    except client.ApiClientError as exc:
        st.error(exc.args[0])

    try:
        model_rows = client.get_models(base_url=base_url)
        with st.expander("Ba mô hình được phục vụ", expanded=False):
            for row in model_rows:
                st.write(f"+{row['horizon_hours']}h — {MODEL_NAMES[row['algorithm']]}")
    except client.ApiClientError as exc:
        st.warning(f"Chưa xác minh được danh sách mô hình: {exc}")

    try:
        test_metrics = client.get_test_metrics(base_url=base_url)
        st.subheader("Đánh giá Test 2025 đã lưu")
        st.caption("Metrics được đọc từ kết quả Test đã lưu; ứng dụng không chạy lại Test.")
        test_frame = pd.DataFrame([{
            "Horizon": f"+{row.horizon_hours}h",
            "Mô hình": MODEL_NAMES[row.algorithm],
            "MAE (m)": row.mae,
            "RMSE (m)": row.rmse,
            "R²": row.r2,
            "Số mẫu": row.n_samples,
        } for row in test_metrics])
        st.dataframe(test_frame, hide_index=True, width="stretch")
    except client.ApiClientError as exc:
        st.info(f"Chưa tải được metrics Test 2025 đã lưu: {exc}")

    st.subheader("Chọn thời điểm phát lại")
    with st.form("prediction_form"):
        location = st.selectbox("Địa điểm", [LOCATION], index=0)
        selected_date = st.date_input("Ngày", value=date(2021, 2, 27),
            min_value=client.REPLAY_START, max_value=client.REPLAY_END, format="YYYY-MM-DD")
        hour = st.selectbox("Giờ forecast origin (giờ Việt Nam)", list(range(24)), index=11,
                            format_func=lambda value: f"{value:02d}:00")
        submitted = st.form_submit_button("Dự báo mực nước", type="primary", width="stretch")

    if submitted:
        origin = datetime.combine(selected_date, time(hour=hour), tzinfo=BUSINESS_TZ)
        try:
            client.validate_replay_origin(origin)
            st.session_state["predictions"] = client.post_predict(location, origin, base_url=base_url)
            st.session_state["prediction_origin"] = origin.isoformat()
            try:
                st.session_state["observations"] = client.post_observations(
                    location, origin, base_url=base_url)
                st.session_state.pop("observation_error", None)
            except client.ApiClientError as exc:
                st.session_state["observations"] = None
                st.session_state["observation_error"] = str(exc)
            st.session_state.pop("prediction_error", None)
        except client.ApiClientError as exc:
            st.session_state.pop("predictions", None)
            st.session_state["prediction_error"] = (exc.category, str(exc))

    error = st.session_state.get("prediction_error")
    if error:
        category, message = error
        if category == "timeout":
            st.error("FastAPI quá thời gian chờ. Kiểm tra server trước khi gửi lại để tránh request chồng nhau.")
        elif category == "connection":
            st.error("Không kết nối được FastAPI. Hãy kiểm tra API đang chạy tại URL cấu hình.")
        elif category == "insufficient_memory":
            st.error("Inference bị chặn do thiếu RAM. Giải phóng RAM rồi kiểm tra log FastAPI.")
        elif category == "insufficient_history":
            st.error("Không đủ lịch sử để tạo feature. Chọn origin có tối thiểu 7 ngày dữ liệu trước đó.")
        elif category == "invalid_request" or category == "out_of_range":
            st.error(message)
        else:
            st.error(f"Không thể tạo dự báo: {message}. Nguyên nhân có thể là thiếu RAM hoặc thiếu lịch sử feature; kiểm tra log FastAPI.")

    predictions = st.session_state.get("predictions")
    if predictions:
        st.subheader("Kết quả dự báo")
        st.caption(f"Forecast origin: {st.session_state.get('prediction_origin')}")
        cols = st.columns(3)
        for column, row in zip(cols, predictions):
            column.metric(f"+{row.horizon_hours} giờ", f"{row.prediction:.4f} m")
            column.caption(MODEL_NAMES[row.algorithm])
            column.caption(f"Target time: {row.target_time}")
        observations = st.session_state.get("observations")
        observation_by_horizon = {row.horizon_hours: row for row in observations or []}
        comparison_rows = []
        chart_rows = []
        for row in predictions:
            observation = observation_by_horizon.get(row.horizon_hours)
            actual = observation.observed_water_level_m if observation else None
            comparison_rows.append({
                "Horizon": f"+{row.horizon_hours}h",
                "Thời điểm dự báo": row.target_time,
                "Mực nước dự báo (m)": row.prediction,
                "Mực nước quan trắc thực tế (m)": (
                    f"{actual:.4f}" if actual is not None else "Chưa có dữ liệu quan trắc"),
                "Sai số tuyệt đối (m)": (
                    f"{abs(row.prediction - actual):.4f}" if actual is not None
                    else "Chưa có dữ liệu quan trắc"),
            })
            chart_rows.append({
                "Thời điểm mục tiêu": pd.to_datetime(row.target_time),
                "Dự báo (m)": row.prediction,
                "Quan trắc thực tế (m)": actual if actual is not None else float("nan"),
            })
        st.subheader("Đối chiếu với quan trắc thực tế")
        observation_error = st.session_state.get("observation_error")
        if observation_error:
            st.warning("Chưa có dữ liệu quan trắc để đối chiếu; dự báo vẫn được giữ nguyên.")
        st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, width="stretch")
        chart = pd.DataFrame({
            "Thời điểm mục tiêu": [row["Thời điểm mục tiêu"] for row in chart_rows],
            "Dự báo (m)": [row["Dự báo (m)"] for row in chart_rows],
            "Quan trắc thực tế (m)": [row["Quan trắc thực tế (m)"] for row in chart_rows],
        }).sort_values("Thời điểm mục tiêu")

        forecast_data = chart[["Thời điểm mục tiêu", "Dự báo (m)"]].rename(
            columns={"Thời điểm mục tiêu": "time", "Dự báo (m)": "value"}
        )
        forecast_data["series"] = "Dự báo (m)"
        forecast_data["segment"] = "forecast"

        # Split observed points into contiguous runs so a missing horizon
        # cannot cause a line to bridge across the gap.
        observed_data = []
        segment = 0
        starts_segment = True
        for row in chart.itertuples(index=False):
            if pd.isna(row[2]):
                starts_segment = True
                continue
            if starts_segment:
                segment += 1
                starts_segment = False
            observed_data.append({
                "time": row[0],
                "value": row[2],
                "series": "Quan trắc thực tế (m)",
                "segment": f"observed-{segment}",
            })
        chart_data = pd.concat(
            [forecast_data, pd.DataFrame(observed_data)], ignore_index=True
        )

        color = alt.Color(
            "series:N",
            scale=alt.Scale(
                domain=["Dự báo (m)", "Quan trắc thực tế (m)"],
                range=["#0B3D91", "#16803C"],
            ),
            legend=alt.Legend(title=None),
        )
        base = alt.Chart(chart_data).encode(
            x=alt.X("time:T", title="Thời điểm mục tiêu"),
            y=alt.Y("value:Q", title="Mực nước (m)"),
            color=color,
            tooltip=[
                alt.Tooltip("time:T", title="Thời điểm"),
                alt.Tooltip("series:N", title="Chuỗi"),
                alt.Tooltip("value:Q", title="Mực nước (m)", format=".4f"),
            ],
        )
        forecast_chart = (
            base.transform_filter(alt.datum.series == "Dự báo (m)")
            .mark_line(point=alt.OverlayMarkDef(filled=True, size=45), strokeWidth=2)
            .encode(detail="segment:N")
        )
        observed_chart = (
            base.transform_filter(alt.datum.series == "Quan trắc thực tế (m)")
            .mark_line(point=alt.OverlayMarkDef(filled=True, size=130), strokeWidth=2)
            .encode(detail="segment:N")
        )
        st.altair_chart(forecast_chart + observed_chart, width="stretch")


if __name__ == "__main__":
    main()
