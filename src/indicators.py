import pandas as pd

from src.database import DEFAULT_DB_PATH
from src.features import FEATURE_COLUMNS, load_raw, make_features

# Raw series as stored in SQLite: name -> (label, unit)
RAW_INDICATORS = {
    "gs10": ("10-year Treasury yield", "%"),
    "gs2": ("2-year Treasury yield", "%"),
    "baa": ("Baa corporate bond yield", "%"),
    "aaa": ("Aaa corporate bond yield", "%"),
    "cpi": ("Consumer price index", "index"),
    "unemployment": ("Unemployment rate", "%"),
    "fed_funds": ("Fed funds rate", "%"),
    "indpro": ("Industrial production", "index"),
}

# Computed model inputs: name -> (label, unit)
FEATURE_INFO = {
    "curve_slope": ("Yield curve slope (10-year minus 2-year)", "pct. points"),
    "credit_spread": ("Credit spread (Baa minus Aaa)", "pct. points"),
    "fed_funds_chg_3m": ("Fed funds rate, 3-month change", "pct. points"),
    "yield_mom_3m": ("10-year yield, 3-month change", "pct. points"),
    "yield_mom_6m": ("10-year yield, 6-month change", "pct. points"),
    "inflation_yoy": ("Inflation (12-month change in CPI)", "%"),
    "real_rate": ("Real rate (10-year yield minus inflation)", "pct. points"),
    "unemp_change": ("Unemployment rate, monthly change", "pct. points"),
    "indpro_growth": ("Industrial production, 12-month change", "%"),
}

# A feature that is just a raw series (fed_funds) is shown once, as the raw series.
FEATURE_NAMES = [c for c in FEATURE_COLUMNS if c not in RAW_INDICATORS]

INDICATOR_INFO = {
    name: {"label": label, "unit": unit, "kind": "raw"}
    for name, (label, unit) in RAW_INDICATORS.items()
}
INDICATOR_INFO.update(
    {
        name: {
            "label": FEATURE_INFO.get(name, (name, ""))[0],
            "unit": FEATURE_INFO.get(name, (name, ""))[1],
            "kind": "computed",
        }
        for name in FEATURE_NAMES
    }
)


def load_indicator_table(db_path=DEFAULT_DB_PATH):
    """One row per month ('YYYY-MM'), one column per indicator. Empty if no data."""
    bonds, macro = load_raw(db_path)
    if bonds.empty or macro.empty:
        return pd.DataFrame()

    raw = bonds.join(macro, how="outer").sort_index()
    raw.index = raw.index.strftime("%Y-%m")
    computed = make_features(bonds, macro).set_index("as_of")[FEATURE_NAMES]
    return raw[list(RAW_INDICATORS)].join(computed, how="outer")


def indicator_catalog(db_path=DEFAULT_DB_PATH):
    """Every indicator with the first and last month that has data."""
    table = load_indicator_table(db_path)
    catalog = []
    for name, info in INDICATOR_INFO.items():
        first = last = None
        if not table.empty:
            valid = table[name].dropna()
            if not valid.empty:
                first, last = valid.index[0], valid.index[-1]
        catalog.append({"name": name, **info, "first_month": first, "last_month": last})
    return catalog


def indicator_history(name, start=None, end=None, db_path=DEFAULT_DB_PATH):
    """Months and values for one indicator. Months without a value are skipped."""
    table = load_indicator_table(db_path)
    if table.empty:
        return []
    series = table[name].dropna()
    if start:
        series = series[series.index >= start]
    if end:
        series = series[series.index <= end]
    return [{"month": month, "value": round(float(v), 4)} for month, v in series.items()]
