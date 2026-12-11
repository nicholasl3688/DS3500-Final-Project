# scores a saved model's monthly predictions: cards, month-by-month series
import pandas as pd

ROLLING_MONTHS = 12

def _clean(value, digits=4):
    """A rounded float, or None when the value is missing."""
    return None if pd.isna(value) else round(float(value), digits)


def build_track_record(rows):
    """Turn model_predictions rows into cards, and a monthly series.

    rows is a list of dicts with month, prob_up, actual_up and brier (what
    get_predictions returns). A call is "up" when prob_up is 0.5 or more.
    """
    if not rows:
        return {"summary": None, "series": []}

    df = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
    df["correct"] = (df["prob_up"] >= 0.5) == (df["actual_up"] == 1)
    df["rolling_accuracy"] = df["correct"].astype(float).rolling(ROLLING_MONTHS).mean()
    # How far off each month was: 0 = perfect, 1 = completely wrong
    df["error"] = (df["prob_up"] - df["actual_up"]).abs()
    df["rolling_error"] = df["error"].rolling(ROLLING_MONTHS).mean()

    months = len(df)
    hits = int(df["correct"].sum())
    accuracy = hits / months
    up_share = float(df["actual_up"].mean())

    # What you would score by giving the same answer every month
    baseline_accuracy = max(up_share, 1 - up_share)
    baseline_brier = up_share * (1 - up_share)
    brier = float(df["brier"].mean())
    brier_skill = 1 - brier / baseline_brier if baseline_brier > 0 else None

    misses = df[~df["correct"]]
    worst_miss = None
    if not misses.empty:
        worst = misses.loc[misses["brier"].idxmax()]
        worst_miss = {
            "month": worst["month"],
            "prob_up": _clean(worst["prob_up"]),
            "actual_up": int(worst["actual_up"]),
        }

    summary = {
        "months": months,
        "hits": hits,
        "misses": months - hits,
        "accuracy": _clean(accuracy),
        "baseline_accuracy": _clean(baseline_accuracy),
        "accuracy_lift": _clean(accuracy - baseline_accuracy),
        "up_share": _clean(up_share),
        "brier": _clean(brier),
        "baseline_brier": _clean(baseline_brier),
        "brier_skill": _clean(brier_skill),
        "worst_miss": worst_miss,
    }

    series = [
        {
            "month": row["month"],
            "prob_up": _clean(row["prob_up"]),
            "actual_up": int(row["actual_up"]),
            "correct": bool(row["correct"]),
            "rolling_accuracy": _clean(row["rolling_accuracy"]),
            "error": _clean(row["error"]),
            "rolling_error": _clean(row["rolling_error"]),
        }
        for _, row in df.iterrows()
    ]

    return {"summary": summary, "series": series}
