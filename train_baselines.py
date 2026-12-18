import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from data_pipeline import SEED, prepare_data
from metrics_utils import evaluate_model, plot_pr_curves

from data_pipeline import OUT_DIR, SEED, prepare_data


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = prepare_data()
    X_train, y_train = bundle["X_train"], bundle["y_train"]
    X_val, y_val = bundle["X_val"], bundle["y_val"]

    models = {
        "LogisticRegression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    }

    results = {}
    val_probs_store = {"y_val": y_val}
    for name, clf in models.items():
        print(f"\nTraining {name}...")
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1]
        results[name] = evaluate_model(name, y_val, probs)
        val_probs_store[name] = probs

    with open(OUT_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"dataset_stats": bundle["stats"], "metrics": results}, f, indent=2)
    np.savez(OUT_DIR / "baseline_val_probs.npz", **val_probs_store)

    plot_pr_curves(
        y_val,
        {k: val_probs_store[k] for k in models.keys()},
        OUT_DIR / "pr_curves_baselines_val.png",
    )
    print(f"Saved metrics to {OUT_DIR / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()