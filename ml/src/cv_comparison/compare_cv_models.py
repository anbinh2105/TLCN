"""Đọc và so sánh Temporal CV; không huấn luyện hoặc ghi checkpoint."""
import argparse
from contextlib import contextmanager
import json
import sqlite3
import sys

# Không tạo __pycache__ khi chỉ xem kết quả.
sys.dont_write_bytecode = True
import cv_runner


@contextmanager
def open_checkpoint(run_id):
    """Dùng cùng chế độ read-only của cv_runner.checkpoint_status()."""
    root = cv_runner.ROOT
    identity, protocol = cv_runner.build_identity(root)
    plan = cv_runner.task_plan(protocol)
    store = cv_runner.Checkpoint(root, run_id, identity, plan)
    path = store.path / "checkpoint.sqlite3"
    if not path.is_file() or path.is_symlink() or path.is_junction():
        raise cv_runner.CheckpointError("Checkpoint không tồn tại hoặc là đường dẫn liên kết.")

    # Không gọi Checkpoint.__enter__(): API đó mở DB read-write và tạo lock.
    try:
        store.db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        store.db.row_factory = sqlite3.Row
        store.db.execute("PRAGMA trusted_schema=OFF")
        store.db.execute("PRAGMA query_only=ON")
        store.db.execute("BEGIN")
        # API chính thức kiểm tra schema, checksums, events, provenance và cohort.
        store.validate()
        yield store, protocol
    finally:
        if store.db is not None:
            store.db.close()


def number(value):
    return f"{value:.6f}"


def compare_horizon(store, protocol, feature_set, horizon):
    """Chỉ tổng hợp metrics đã xác thực; không điền 0 cho kết quả còn thiếu."""
    tasks = [t for t in store.plan
             if t["feature_set"] == feature_set and t["horizon"] == horizon]
    counts = {status: sum(store.state(t["task_id"]) == status for t in tasks)
              for status in ("success", "pending", "running", "failed")}
    result = dict(counts=counts, total=len(tasks), rows=[], ranking=[], selections={},
                  status="INCOMPLETE")
    if counts["success"] == 0 and counts["failed"] == 0:
        return result

    attempts = {a["task_id"]: a for a in store.attempts()}
    folds = [f["id"] for f in protocol["folds"]]
    for algorithm, config in protocol["algorithms"].items():
        # Không tự cài lại tie-break: sử dụng selection hiện hành.
        cell_tasks = [t for t in tasks if t["algorithm"] == algorithm]
        if all(store.state(t["task_id"]) in ("success", "failed") for t in cell_tasks):
            selection = cv_runner.select_cell(store, protocol, algorithm, feature_set, horizon)
        else:
            # Cần bốn terminal records; selector sẽ loại candidate không đủ điều kiện.
            selection = dict(status="incomplete", reason="Cần đủ bốn terminal records (SUCCESS/FAILED).")
        result["selections"][algorithm] = selection
        winner = (selection["selection"]["candidate_id"]
                  if selection["status"] == "selected" else None)

        for candidate in config["candidates"]:
            candidate_id = candidate["id"]
            metrics, states = [], []
            for fold in folds:
                task = next(t for t in tasks if t["algorithm"] == algorithm
                            and t["candidate_id"] == candidate_id and t["fold_id"] == fold)
                attempt = attempts.get(task["task_id"])
                state = attempt["status"] if attempt else "pending"
                label = state.upper()
                if state == "failed":
                    reason = json.loads(attempt["payload"])["error"]["classification"]
                    label += f" ({reason})"
                states.append(label)
                metrics.append(json.loads(attempt["payload"])["metrics"]
                               if state == "success" else None)

            complete = all(m is not None for m in metrics)
            # Hai folds có trọng số bằng nhau; không phải RMSE gộp predictions.
            mean_rmse = sum(m["rmse"] for m in metrics) / len(folds) if complete else None
            mean_mae = sum(m["mae"] for m in metrics) / len(folds) if complete else None
            fold_value = lambda index, key: (number(metrics[index][key])
                                             if metrics[index] is not None else states[index])
            coverage = (number(100 * min(m["coverage"] for m in metrics)) + "%"
                        if complete else "INCOMPLETE")
            mark = ("*" if candidate_id == winner else "-"
                    if winner else selection["status"].upper())
            result["rows"].append([
                algorithm, candidate_id, fold_value(0, "rmse"), fold_value(1, "rmse"),
                fold_value(0, "mae"), fold_value(1, "mae"),
                number(mean_rmse) if complete else "INCOMPLETE",
                number(mean_mae) if complete else "INCOMPLETE", coverage, mark])

        if winner is not None:
            means = selection["selection"]["mean_metrics"][winner]
            result["ranking"].append(dict(algorithm=algorithm, candidate=winner,
                                          rmse=means["rmse"], mae=means["mae"]))

    # Đây chỉ là so sánh khám phá giữa algorithms, không phải chọn model cuối.
    result["ranking"].sort(key=lambda row: row["rmse"])
    if counts["success"] + counts["failed"] == len(tasks):
        result["status"] = ("COMPLETE" if len(result["ranking"]) == len(protocol["algorithms"])
                            else "BLOCKED")
    return result


def print_table(headers, rows):
    widths = [max(len(str(row[i])) for row in [headers, *rows])
              for i in range(len(headers))]
    def line(row):
        return " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(row))
    print(line(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(line(row))


def show_horizon(feature_set, horizon, result):
    counts = result["counts"]
    print(f"\n{feature_set.title()} +{horizon}h — {result['status']}")
    print(f"SUCCESS {counts['success']}/{result['total']} | "
          f"PENDING {counts['pending']} | RUNNING {counts['running']} | FAILED {counts['failed']}")
    if not result["rows"]:
        print("Chưa có fits SUCCESS; chưa có metrics để so sánh.")
        return

    print("\nBảng 1 — Candidate A/B (* = được select_cell chọn)")
    print("Các chỉ số số học thuộc fits SUCCESS; FAILED hiển thị kèm lý do, không có metrics thay thế.")
    print_table(["Algorithm", "Candidate", "RMSE Fold 1", "RMSE Fold 2",
                 "MAE Fold 1", "MAE Fold 2", "Mean RMSE", "Mean MAE", "Coverage", "Selected"],
                result["rows"])
    for algorithm, selection in result["selections"].items():
        if selection["status"] != "selected":
            print(f"{algorithm}: {selection['status'].upper()} — "
                  f"{selection.get('reason', 'Chưa đủ evidence của bốn tasks.')}")

    print("\nBảng 2 — Xếp hạng khám phá giữa thuật toán theo Mean RMSE")
    if not result["ranking"]:
        print("Chưa có cell đủ điều kiện selection; không xếp hạng.")
        return
    rows = [[rank, row["algorithm"], row["candidate"], number(row["rmse"]), number(row["mae"])]
            for rank, row in enumerate(result["ranking"], 1)]
    print_table(["Rank", "Algorithm", "Best Candidate", "Mean RMSE", "Mean MAE"], rows)


def main(feature_set, argv=None):
    # PowerShell hoặc output được capture có thể dùng cp1252: in tiếng Việt bằng UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=f"Xem Temporal CV {feature_set.title()} từ checkpoint read-only.")
    parser.add_argument("--horizon", type=int, choices=(1, 3, 6),
                        help="Chỉ hiện horizon này; mặc định hiện cả 1, 3, 6 giờ.")
    parser.add_argument("--run-id", default="tabular_cv_v1")
    args = parser.parse_args(argv)
    try:
        with open_checkpoint(args.run_id) as (store, protocol):
            if feature_set not in protocol["scope"]["feature_sets"]:
                raise ValueError("Feature set không thuộc protocol.")
            print(f"Experiment: {protocol['experiment_id']} | Run: {args.run_id}")
            print("Checkpoint validation: PASS (read-only; checksum/provenance/cohort)")
            print("Temporal CV trên Train: fit 2021 → tune 2022; fit 2021–2022 → tune 2023.")
            print("Không phải kết quả Validation 2024 hoặc Test 2025.")
            policy = protocol["selection"]
            print("Candidate chính thức: equal mean Fold RMSE; "
                  f"ngưỡng hòa RMSE={policy['rmse_tie_absolute_tolerance']:.6f}; "
                  f"tie-break mean MAE, ngưỡng={policy['mae_tie_absolute_tolerance']:.6f}; "
                  f"tie cuối={policy['final_tie_break']}.")
            print(f"Coverage bắt buộc: {100 * policy['required_coverage']:.6f}%; "
                  "cùng cohort, đủ folds và đạt convergence contract.")
            print("Xếp hạng algorithms chỉ để khám phá; chưa chọn model cuối cho luận văn.")
            print("COMPLETE nghĩa là đủ terminal records và selections hợp lệ, không có nghĩa mọi fit SUCCESS.")
            horizons = [args.horizon] if args.horizon else protocol["scope"]["horizons"]
            for horizon in horizons:
                show_horizon(feature_set, horizon,
                             compare_horizon(store, protocol, feature_set, horizon))
    except (cv_runner.CheckpointError, OSError, ValueError, sqlite3.Error) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    return 0

