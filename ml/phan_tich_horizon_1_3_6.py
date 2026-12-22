r"""Phan tich bang chung chon horizon +1h, +3h, +6h cho TLCN ML Final V1.

Chay read-only mac dinh, KHONG train model, KHONG goi Docker/FastAPI/Airflow.
Nguon Gold: hour_start UTC-naive, doi sang Asia/Ho_Chi_Minh.
Thong tin tai origin t: chi duoc su dung quan sat tai t-1h tro ve truoc.
Baseline persistence: y_hat(t+h | t) = y(t-1h).

PowerShell:
  .\.venv\Scripts\python.exe -B .\ml\phan_tich_horizon_1_3_6.py
  .\.venv\Scripts\python.exe -B .\ml\phan_tich_horizon_1_3_6.py --out .\ml\reports\horizon_evidence

Can: pandas, numpy, pyarrow (matplotlib chi can neu xuat bieu do).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Asia/Ho_Chi_Minh"
SELECTED_HORIZONS = (1, 3, 6)
REQUIRED_COLUMNS = ["hour_start", "location_id", "water_level_mean", "water_level_usable"]


def parse_args():
    parser = argparse.ArgumentParser(description="Bang chung lua chon horizon +1h, +3h, +6h (Gold Parquet).")
    parser.add_argument(
        "--data", type=Path,
        default=Path(r"D:\TLCN\ml\data\gold\ml_hourly_parquet"),
        help="Thu muc/file Gold Parquet (mac dinh theo du an D:\\TLCN).",
    )
    parser.add_argument("--location", default="CAN_THO_URBAN_CENTER")
    parser.add_argument("--max-horizon", type=int, default=12, help="Khao sat tu +1h toi +Nh; toi thieu 6")
    parser.add_argument("--out", type=Path, default=None,
                        help="Chi ghi CSV, TXT va PNG khi chi dinh --out; mac dinh chi in ra console")
    return parser.parse_args()


def read_gold(path: Path, location: str) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(f"Khong thay duong dan Gold: {path}")
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files or any(f.suffix.lower() != ".parquet" or not f.is_file() for f in files):
        raise ValueError("Gold khong co file .parquet hop le")
    # Chi doc 4 cot; KHONG nap mo hinh va KHONG ghi file Gold.
    parts = [pd.read_parquet(f, columns=REQUIRED_COLUMNS) for f in files]
    data = pd.concat(parts, ignore_index=True)
    data = data.loc[data["location_id"].eq(location)].copy()
    if data.empty:
        raise ValueError(f"Khong co location_id={location} trong Gold")

    stamp = pd.to_datetime(data["hour_start"], errors="coerce")
    if stamp.isna().any():
        raise ValueError("hour_start co gia tri NULL / khong doc duoc")
    if isinstance(stamp.dtype, pd.DatetimeTZDtype):
        # Defensive: neu file da co timezone thi chuyen ve timezone local.
        local_time = stamp.dt.tz_convert(TZ)
    else:
        # Theo hop dong Gold da cong bo: UTC-naive.
        local_time = stamp.dt.tz_localize("UTC").dt.tz_convert(TZ)

    if local_time.duplicated().any():
        samples = local_time.loc[local_time.duplicated()].head(3).astype(str).tolist()
        raise ValueError(f"Trung hour_start tai location; can kiem tra nguon: {samples}")

    raw_values = pd.to_numeric(data["water_level_mean"], errors="coerce")
    # Yeu cau co water_level_usable. Chi dung gia tri True (bo null/khong hop le).
    try:
        usable = data["water_level_usable"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    except (TypeError, ValueError) as exc:
        raise ValueError("Cot water_level_usable khong phai boolean/0/1; khong duoc doan") from exc

    values = raw_values.to_numpy(dtype=float)
    clean_values = np.where(usable & np.isfinite(values), values, np.nan)
    result = pd.Series(clean_values, index=pd.DatetimeIndex(local_time), name="water_level_mean_m")
    return result.sort_index()


def analyze_split(series: pd.Series, start_year: int, end_year: int, max_horizon: int, split: str):
    """Danh gia chi so theo origin hour trong cung split, KHONG su dung target ngoai split."""
    start = pd.Timestamp(f"{start_year}-01-01 00:00", tz=TZ)
    end = pd.Timestamp(f"{end_year}-12-31 23:00", tz=TZ)
    origins = pd.date_range(start=start, end=end, freq="h")
    # Cache y(t-1) cho tat ca horizon; origin la thoi diem dua ra du bao.
    cutoff_time = origins - pd.Timedelta(hours=1)
    baseline = series.reindex(cutoff_time).to_numpy(dtype=float)

    rows = []
    for horizon in range(1, max_horizon + 1):
        target_time = origins + pd.Timedelta(hours=horizon)
        target = series.reindex(target_time).to_numpy(dtype=float)
        # Loai nhung origin ma y(t-1) hoac y(t+h) nam ngoai split.
        within_period = (cutoff_time >= start) & (target_time <= end)
        valid = np.asarray(within_period) & np.isfinite(baseline) & np.isfinite(target)
        n = int(valid.sum())
        n_candidates = int(np.asarray(within_period).sum())
        if n:
            b, y = baseline[valid], target[valid]
            delta = y - b
            abs_delta = np.abs(delta)
            mae = float(abs_delta.mean())
            rmse = float(np.sqrt(np.mean(delta ** 2)))
            p50 = float(np.quantile(abs_delta, 0.5))
            p90 = float(np.quantile(abs_delta, 0.9))
            corr = float(np.corrcoef(b, y)[0, 1]) if n > 2 and np.std(b) > 0 and np.std(y) > 0 else float("nan")
        else:
            mae = rmse = p50 = p90 = corr = float("nan")
        rows.append({
            "split": split,
            "horizon_hours": horizon,
            "n_pairs": n,
            "eligible_origins": n_candidates,
            "pair_coverage_pct": 100.0 * n / n_candidates if n_candidates else float("nan"),
            "corr_cutoff_to_target": corr,
            "persistence_mae_m": mae,
            "persistence_rmse_m": rmse,
            "median_abs_change_m": p50,
            "p90_abs_change_m": p90,
        })
    return pd.DataFrame(rows)


def table_text(df: pd.DataFrame) -> str:
    show = df[["horizon_hours", "n_pairs", "pair_coverage_pct", "corr_cutoff_to_target",
               "persistence_mae_m", "persistence_rmse_m", "p90_abs_change_m"]].copy()
    return show.to_string(index=False, na_rep="NA", formatters={
        "pair_coverage_pct": "{:,.1f}".format,
        "corr_cutoff_to_target": "{:.3f}".format,
        "persistence_mae_m": "{:.3f}".format,
        "persistence_rmse_m": "{:.3f}".format,
        "p90_abs_change_m": "{:.3f}".format,
    })


def save_charts(dev: pd.DataFrame, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("CANH_BAO: Chua co matplotlib, da xuat CSV/TXT nhung bo qua PNG.")
        return
    configs = [
        ("persistence_mae_m", "Persistence baseline MAE (m)", "horizon_persistence_mae.png"),
        ("corr_cutoff_to_target", "Correlation: level at t-1h vs target at t+h", "horizon_correlations.png"),
        ("p90_abs_change_m", "90th percentile |target - level at t-1h| (m)", "horizon_p90_change.png"),
    ]
    for col, ylabel, filename in configs:
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.plot(dev["horizon_hours"], dev[col], marker="o", linewidth=1.6)
        selected = dev.loc[dev["horizon_hours"].isin(SELECTED_HORIZONS)]
        ax.scatter(selected["horizon_hours"], selected[col], s=85, zorder=3)
        for _, row in selected.iterrows():
            ax.annotate(f"+{int(row['horizon_hours'])}h", (row["horizon_hours"], row[col]),
                        xytext=(3, 9), textcoords="offset points")
        ax.set_xlabel("Forecast horizon (hours)")
        ax.set_ylabel(ylabel)
        ax.set_title("Development 2021-2024 (NOT Test 2025)")
        ax.set_xticks(dev["horizon_hours"])
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=170)
        plt.close(fig)


def main():
    args = parse_args()
    if args.max_horizon < 6 or args.max_horizon > 48:
        raise ValueError("--max-horizon phai trong khoang 6..48")
    series = read_gold(args.data, args.location)
    dev = analyze_split(series, 2021, 2024, args.max_horizon, "development_2021_2024")
    test = analyze_split(series, 2025, 2025, args.max_horizon, "test_2025_descriptive_only")
    chosen = dev.loc[dev["horizon_hours"].isin(SELECTED_HORIZONS)]
    if (chosen["n_pairs"] == 0).any():
        raise ValueError("Thieu cap quan sat hop le trong development cho 1/3/6h; khong du co so ket luan")

    lines = [
        "=== HORIZON EVIDENCE / TLCN ML Final V1 ===",
        f"GOLD_SOURCE: {args.data}",
        f"LOCATION_ID: {args.location}",
        f"ROWS_ALL_AT_LOCATION: {len(series)}",
        f"ROWS_USABLE: {int(series.notna().sum())}",
        "TIMEZONE: Asia/Ho_Chi_Minh (Gold hour_start UTC-naive -> local)",
        "FORECAST_ORIGIN: t; LAST_ALLOWED_OBSERVATION: t-1h",
        "BASELINE: persistence y_hat(t+h | t) = observed y(t-1h)",
        "DEVELOPMENT 2021-2024: phuc vu ly giai horizon; KHONG dung Test 2025 de chon horizon.",
        table_text(dev),
        "TEST 2025: chi bao cao doi chieu sau khi chot horizon; KHONG dung de chon horizon.",
        table_text(test.loc[test["horizon_hours"].isin(SELECTED_HORIZONS)]),
        "CHOSEN 1h/3h/6h (development only):",
        table_text(chosen),
        "DIEN GIAI: +1h = ngan han; +3h = trung gian; +6h = khoang xa hon. "
        "Cac muc nay bao phu ba do tre phuc vu quyet dinh khac nhau, khong duoc goi la toi uu neu chua "
        "so sanh voi cac horizon va nhu cau nghiep vu.",
        "CANH BAO: MAE/RMSE tren la baseline persistence, KHONG PHAI sai so XGBoost/SVR; "
        "muon ket luan mo hinh co ich can so sanh du bao ML va baseline tren CUNG TAP thoi diem, "
        "voi Test 2025 da khoa.",
        "CANH BAO: Ket qua tu so lieu lich su chi ho tro giai trinh lua chon, khong chung minh ba horizon toi uu duy nhat.",
    ]
    report = "\n".join(lines)
    print(report)
    if args.out is not None:
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        dev.to_csv(out / "horizon_dev_2021_2024.csv", index=False, encoding="utf-8-sig")
        test.to_csv(out / "horizon_test_2025_descriptive.csv", index=False, encoding="utf-8-sig")
        (out / "horizon_summary.txt").write_text(report + "\n", encoding="utf-8")
        save_charts(dev, out)
        print(f"OUTPUT_DIR: {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
