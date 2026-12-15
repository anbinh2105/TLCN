from __future__ import annotations

import unittest

from ml.inference_v1.replay_scope import (
    REPLAY_END, REPLAY_START, ReplayScopeError, validate_replay_origin,
    validate_target_time,
)


class HistoricalReplayScopeTests(unittest.TestCase):
    def test_half_open_replay_scope_and_all_horizons(self):
        self.assertEqual(REPLAY_START.isoformat(), "2021-01-01T00:00:00+07:00")
        self.assertEqual(REPLAY_END.isoformat(), "2026-01-01T00:00:00+07:00")
        for year in range(2021, 2026):
            value = f"{year}-06-15T12:00:00+07:00"
            self.assertEqual(validate_replay_origin(value).year, year)
        self.assertEqual(validate_replay_origin("2025-12-31T17:00:00+07:00").hour, 17)

    def test_origin_boundaries_timezone_alignment_and_target_overflow_fail_closed(self):
        for value in (
            "2020-12-31T23:00:00+07:00",
            "2026-01-01T00:00:00+07:00",
            "2025-12-31T18:00:00+07:00",  # +6h equals the exclusive boundary
            "2021-06-15T12:00:00+08:00",
            "2021-06-15T12:30:00+07:00",
            "2021-06-15T12:00:00",
        ):
            with self.subTest(value=value), self.assertRaises(ReplayScopeError):
                validate_replay_origin(value)

    def test_target_timestamp_must_use_business_timezone_and_half_open_range(self):
        self.assertEqual(validate_target_time("2025-12-31T23:00:00+07:00").year, 2025)
        for value in ("2026-01-01T00:00:00+07:00", "2025-12-31T23:00:00+08:00"):
            with self.subTest(value=value), self.assertRaises(ReplayScopeError):
                validate_target_time(value)


if __name__ == "__main__":
    unittest.main()
