"""Tune several models with cross-validation, keep the best, and save it for the app."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


def candidates(fast=False):
    models = {
        "Ridge": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeRegressor(random_state=42),
                          {"max_depth": [7, 9, 11], "min_samples_leaf": [1, 5, 20]}),
        "Random Forest": (RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42),
                          {"max_depth": [10, 14]}),
        "Gradient Boosting": (HistGradientBoostingRegressor(random_state=42),
                              {"learning_rate": [0.05, 0.1], "max_iter": [200, 400]}),
    }
    if fast:  # used by the tests
        return {k: models[k] for k in ("Ridge", "Decision Tree")}
    return models


def train(X, y, out_dir="models", fast=False):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, (model, grid) in candidates(fast).items():
        print("Training", name)
        search = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        fitted[name] = search.best_estimator_
        rows.append({"Model": name, "CV RMSE": -search.best_score_,
                     "Test RMSE": root_mean_squared_error(y_test, pred),
                     "Test MAE": mean_absolute_error(y_test, pred),
                     "Test R2": r2_score(y_test, pred)})
    results = pd.DataFrame(rows).sort_values("CV RMSE")  # chosen on CV, not on the test set
    best = results.iloc[0]["Model"]

    # Range for the app: spread of out-of-fold errors on the training data
    bands = {}
    for name, model in fitted.items():
        print("Measuring errors for", name, flush=True)
        errors = y_train - cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=-1)
        bands[name] = [float(q) for q in np.quantile(errors, [0.1, 0.9])]
    low, high = bands[best]
    meta = {"best": best, "low": low, "high": high, "bands": bands, "features": list(X.columns),
            "ranges": {c: [float(X[c].quantile(q)) for q in (0.01, 0.5, 0.99)] for c in X.columns}}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, out / "models.joblib", compress=3)  # every model, for the app
    results.to_csv(out / "results.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return results, meta


if __name__ == "__main__":
    data = fetch_california_housing(as_frame=True)
    results, meta = train(data.data, data.target)
    print(results.round(4).to_string(index=False))
    print("Best model:", meta["best"])
    