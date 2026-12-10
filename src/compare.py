# lines several saved models up month by month so they can be compared
import pandas as pd


def build_comparison(models, predictions_by_id):
    """models: list of SavedModel dicts. predictions_by_id: {id: rows from get_predictions}.

    Only months that every model predicted are compared, so a model with a
    shorter test window is not judged on easier or harder months.
    """
    frames = []
    for m in models:
        rows = predictions_by_id.get(m["id"], [])
        df = pd.DataFrame(rows, columns=["month", "prob_up", "actual_up", "brier"])
        df = df.set_index("month").add_suffix(f"_{m['id']}")
        frames.append(df)

    if not frames or any(f.empty for f in frames):
        return {"months_compared": 0, "scores": [], "series": [], "best_brier_id": None}

    joined = pd.concat(frames, axis=1, join="inner").sort_index()
    if joined.empty:
        return {"months_compared": 0, "scores": [], "series": [], "best_brier_id": None}

    first_id = models[0]["id"]
    actual = joined[f"actual_up_{first_id}"].astype(int)

    scores = []
    for m in models:
        prob = joined[f"prob_up_{m['id']}"]
        correct = (prob >= 0.5) == (actual == 1)
        scores.append(
            {
                "model_id": m["id"],
                "name": m["name"],
                "accuracy": round(float(correct.mean()), 4),
                "brier": round(float(joined[f"brier_{m['id']}"].mean()), 4),
                "avg_prob_up": round(float(prob.mean()), 4),
            }
        )

    series = []
    for month, row in joined.iterrows():
        series.append(
            {
                "month": month,
                "actual_up": int(row[f"actual_up_{first_id}"]),
                "probs": {str(m["id"]): round(float(row[f"prob_up_{m['id']}"]), 4) for m in models},
            }
        )

    best = min(scores, key=lambda s: s["brier"])
    return {
        "months_compared": int(len(joined)),
        "scores": scores,
        "series": series,
        "best_brier_id": best["model_id"],
    }
