from transformation.silver.rainfall_incremental import (
    TEST_TABLE,
    validate_target_table,
    merge_rainfall_incremental,
)


def main():
    production_table = "lakehouse.silver.rainfall"

    assert validate_target_table(TEST_TABLE) == TEST_TABLE
    print("TEST_TABLE_ALLOWED: PASS")

    try:
        validate_target_table(production_table)
    except ValueError as exc:
        print(f"PRODUCTION_TARGET_REJECTED: PASS ({exc})")
    else:
        raise AssertionError("Production target was not rejected")

    try:
        merge_rainfall_incremental(
            None,
            None,
            production_table,
        )
    except ValueError as exc:
        print(f"PRODUCTION_MERGE_BLOCKED: PASS ({exc})")
    else:
        raise AssertionError("Production MERGE was not blocked")

    print("RAINFALL_PRODUCTION_GUARD: PASS")


if __name__ == "__main__":
    main()
