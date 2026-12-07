# makes the features + the target for whichever bond you pick
import logging

import pandas as pd

from src.database import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)

BONDS = ["gs10", "gs2", "baa", "aaa"]

# The model inputs. Edit this one list to add or remove a feature.
FEATURE_COLUMNS = [
    "curve_slope",
    "credit_spread",
    "fed_funds",
    "fed_funds_chg_3m",
    "yield_mom_3m",
    "yield_mom_6m",
    "inflation_yoy",
    "real_rate",
    "unemp_change",
    "indpro_growth",
]
TARGET_COLUMN = "yield_up_next_month"


def load_raw(db_path=DEFAULT_DB_PATH):
    """Read both tables from SQLite. Returns (bonds, macro) indexed by month."""
    conn = get_connection(db_path)
    try:
        bonds = pd.read_sql_query("SELECT * FROM bond_yields", conn, index_col="obs_date")
        macro = pd.read_sql_query("SELECT * FROM macro_monthly", conn, index_col="obs_date")
    finally:
        conn.close()
    bonds.index = pd.to_datetime(bonds.index)
    macro.index = pd.to_datetime(macro.index)
    return bonds, macro


def make_features(bonds, macro, bond="gs10"):
    """Build one row per month: the features, the next-month change and the target.

    Macro series are shifted one month because they are published about a month
    late. Yields are known at month-end, so they are not shifted. Months with
    missing inputs keep their NaN here; training_rows() drops them.
    """
    if bond not in BONDS:
        raise ValueError(f"Unknown bond '{bond}'. Choose one of {BONDS}")

    df = bonds.join(macro, how="outer").sort_index().asfreq("MS")
    y = df[bond]

    cpi = df["cpi"].shift(1)
    unemployment = df["unemployment"].shift(1)
    fed_funds = df["fed_funds"].shift(1)
    indpro = df["indpro"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["bond_yield"] = y
    out["curve_slope"] = df["gs10"] - df["gs2"]
    out["credit_spread"] = df["baa"] - df["aaa"]
    out["fed_funds"] = fed_funds
    out["fed_funds_chg_3m"] = fed_funds - fed_funds.shift(3)
    out["yield_mom_3m"] = y - y.shift(3)
    out["yield_mom_6m"] = y - y.shift(6)
    out["inflation_yoy"] = (cpi / cpi.shift(12) - 1) * 100
    out["real_rate"] = y - out["inflation_yoy"]
    out["unemp_change"] = unemployment - unemployment.shift(1)
    out["indpro_growth"] = (indpro / indpro.shift(12) - 1) * 100

    change = y.shift(-1) - y
    out["next_change"] = change
    out[TARGET_COLUMN] = (change > 0).astype(float).where(change.notna())

    out["as_of"] = out.index.strftime("%Y-%m")
    return out.reset_index(drop=True)


def build_features(bond="gs10", db_path=DEFAULT_DB_PATH):
    bonds, macro = load_raw(db_path)
    return make_features(bonds, macro, bond)


def training_rows(df):
    """Rows with every feature and a known target. Months with gaps are dropped."""
    complete = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    dropped = len(df) - len(complete)
    logger.info(f"training_rows: kept {len(complete)} rows, dropped {dropped}")
    return complete.reset_index(drop=True)


def latest_row(df):
    """The newest month, for a live prediction.

    Its target is unknown. If a feature is missing (for example a gap exactly
    twelve months back), it is filled with the last known value. Returns
    (row, filled) where filled lists the features that were filled in.
    """
    row = df.iloc[-1].copy()
    filled = [col for col in FEATURE_COLUMNS if pd.isna(row[col])]
    if filled:
        last_known = df[FEATURE_COLUMNS].ffill().iloc[-1]
        for col in filled:
            row[col] = last_known[col]
        logger.info(f"latest_row: filled {filled} for {row['as_of']}")
    return row, filled
