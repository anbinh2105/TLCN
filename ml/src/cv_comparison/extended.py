"""Xem kết quả Temporal CV cho feature set extended."""
from pathlib import Path
import sys

# Chạy trực tiếp bằng Python từ PowerShell, không cần chỉnh PYTHONPATH.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv_comparison.compare_cv_models import main

if __name__ == "__main__":
    raise SystemExit(main("extended"))

