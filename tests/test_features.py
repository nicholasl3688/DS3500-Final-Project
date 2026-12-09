import pandas as pd
import pytest

from src.database import get_connection, initialize_database
from src.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_features,
    latest_row,
    make_features,
    training_rows,
)


def make_frames(months=40, cpi_gap=None):
    """Synthetic monthly data. October-2025-style gap at index 20, and the last
    month has no CPI or industrial production yet (release lag)."""
    index = pd.date_range("2020-01-01", periods=months, freq="MS")
    steps = pd.Series(range(months), index=index, dtype=float)
    bonds = pd.DataFrame(
        {
            "gs10": 4 + 0.1 * steps,
            "gs2": 3 + 0.05 * steps,
            "baa": 6 + 0.02 * steps,
            "aaa": 5 + 0.01 * steps,
            "gs5": 3.5 + 0.08 * steps,
        }
    )
    macro = pd.DataFrame(
        {
            "cpi": 100 + steps,
            "unemployment": 5 + 0.1 * steps,
            "fed_funds": 1 + 0.05 * steps,
            "indpro": 100 + 0.5 * steps,
            "payrolls": 150000 + 100 * steps,
        }
    )
    macro.iloc[20, macro.columns.get_loc("cpi")] = float("nan")
    macro.iloc[20, macro.columns.get_loc("unemployment")] = float("nan")
    if cpi_gap is not None:
        macro.iloc[cpi_gap, macro.columns.get_loc("cpi")] = float("nan")
    macro.iloc[-1, macro.columns.get_loc("cpi")] = float("nan")
    macro.iloc[-1, macro.columns.get_loc("indpro")] = float("nan")
    return bonds, macro


def month(i):
    return str(pd.Period("2020-01") + i)


def test_curve_slope_is_gs10_minus_gs2():
    df = make_features(*make_frames())
    row = df[df["as_of"] == month(30)].iloc[0]
    assert row["curve_slope"] == pytest.approx((4 + 3.0) - (3 + 1.5))


def test_macro_series_use_last_months_value():
    df = make_features(*make_frames())
    row = df[df["as_of"] == month(30)].iloc[0]
    assert row["fed_funds"] == pytest.approx(1 + 0.05 * 29)  # month 29, not 30


def test_target_is_up_when_next_month_yield_is_higher_and_unknown_for_last_month():
    df = make_features(*make_frames())
    assert df[TARGET_COLUMN].iloc[:-1].eq(1.0).all()  # yield rises every month here
    assert pd.isna(df[TARGET_COLUMN].iloc[-1])


def test_training_rows_drop_the_gap_months():
    df = make_features(*make_frames())
    rows = training_rows(df)
    gap_months = {month(21), month(22), month(33)}
    assert gap_months.isdisjoint(set(rows["as_of"]))
    assert len(rows) == 23
    assert rows[FEATURE_COLUMNS + [TARGET_COLUMN]].notna().all().all()


def test_latest_row_fills_missing_features_from_last_known_value():
    df = make_features(*make_frames(cpi_gap=38))
    row, filled = latest_row(df)
    assert set(filled) == {"inflation_yoy", "real_rate"}
    assert row["inflation_yoy"] == pytest.approx(df.iloc[-2]["inflation_yoy"])


def test_latest_row_complete_needs_no_fill():
    df = make_features(*make_frames())
    row, filled = latest_row(df)
    assert filled == []
    assert row["as_of"] == month(39)


def test_other_bond_changes_target_series():
    bonds, macro = make_frames()
    df = make_features(bonds, macro, bond="gs2")
    assert df["bond_yield"].iloc[10] == pytest.approx(bonds["gs2"].iloc[10])
    with pytest.raises(ValueError):
        make_features(bonds, macro, bond="gs30")


def test_build_features_reads_from_sqlite(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)
    bonds, macro = make_frames()
    conn = get_connection(db_path)
    for date, row in bonds.iterrows():
        conn.execute(
            "INSERT INTO bond_yields (obs_date, gs10, gs2, baa, aaa, gs5) VALUES (?, ?, ?, ?, ?, ?)",
            (date.strftime("%Y-%m-%d"), *[float(v) for v in row]),
        )
    for date, row in macro.iterrows():
        conn.execute(
            "INSERT INTO macro_monthly (obs_date, cpi, unemployment, fed_funds, indpro, payrolls) VALUES (?, ?, ?, ?, ?, ?)",
            (date.strftime("%Y-%m-%d"), *[None if pd.isna(v) else float(v) for v in row]),
        )
    conn.commit()
    conn.close()

    df = build_features("gs10", db_path)
    assert set(FEATURE_COLUMNS) <= set(df.columns)
    assert len(training_rows(df)) == 23
