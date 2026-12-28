import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import train

COLS = "MedInc HouseAge AveRooms AveBedrms Population AveOccup Latitude Longitude".split()


def test_training_saves_a_working_model(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(1, 10, (300, 8)), columns=COLS)  # dummy data, no download
    y = X["MedInc"] * 0.4 + rng.normal(0, 0.2, 300)
    results, meta = train(X, y, tmp_path, fast=True)
    models = joblib.load(tmp_path / "models.joblib")
    assert set(models) == set(meta["bands"]) == set(results["Model"])
    model = models[meta["best"]]
    assert meta["low"] < meta["high"]
    assert results.iloc[0]["Model"] == meta["best"]
    assert np.isfinite(model.predict(X.head(3))).all()