import math

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .indicators import add_momentum_indicators


def make_samples(bars, horizon):
    """Construct features at the origin and labels at the actual future bar close."""
    if horizon < 1:
        raise ValueError("The forecast horizon must be at least one bar.")
    indicators = add_momentum_indicators(bars[["close"]].copy())
    close = bars["close"]
    features = pd.DataFrame({
        "return_1": close.pct_change(),
        "return_7": close.pct_change(7),
        "return_30": close.pct_change(30),
        "volatility_20": np.log(close).diff().rolling(20).std(),
        "rsi_14": indicators["RSI"].fillna(50),
        "macd_relative": indicators["MACD"] / close,
        "signal_relative": indicators["Signal_Line"] / close,
        "bar_range": (bars["high"] - bars["low"]) / close,
        "bar_return": close / bars["open"] - 1,
        "source_rows": bars["source_rows"],
        "seconds_since_close": bars["date"].diff().dt.total_seconds(),
    })
    future_close = close.shift(-horizon)
    labels = pd.DataFrame({
        "ticker": bars["ticker"], "origin_date": bars["date"],
        "target_date": bars["date"].shift(-horizon),
        "last_close": close, "actual_close": future_close,
        "target_return": np.log(future_close / close),
    })
    valid = features.notna().all(axis=1) & labels["target_return"].notna()
    return features.loc[valid], labels.loc[valid]


def walk_forward(labels, test_fraction, folds):
    if not 0 < test_fraction < 1 or folds < 1:
        raise ValueError("Use a test fraction between 0 and 1 and at least one fold.")
    dates = labels["origin_date"].drop_duplicates().reset_index(drop=True)
    n_test = math.ceil(len(dates) * test_fraction)
    if len(dates) <= n_test or n_test < folds:
        raise ValueError("Too few completed bars after the 30-bar warm-up for this horizon and split.")

    # Split distinct timestamps so trades sharing a timestamp stay on the same side.
    for indices in np.array_split(np.arange(len(dates) - n_test, len(dates)), folds):
        start, end = dates.iloc[indices[0]], dates.iloc[indices[-1]]
        train = labels["target_date"] < start
        test = labels["origin_date"].between(start, end)
        if not train.any():
            raise ValueError("No training targets close before the test period. Shorten the horizon.")
        yield train, test


def backtest(bars, horizon=1, test_fraction=0.2, folds=1):
    features, labels = make_samples(bars, horizon)
    predictions = []
    for fold, (train, test) in enumerate(walk_forward(labels, test_fraction, folds), start=1):
        targets = labels.loc[train, "target_return"]
        result = labels.loc[test].drop(columns="target_return").copy()
        result["fold"] = fold
        result["majority_direction"] = int(np.sign(targets).mode().iloc[0])
        models = {
            "tree_close": DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42),
            "xgboost_close": XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          n_jobs=1, random_state=42, objective="reg:squarederror"),
        }
        x_train = features.loc[train].to_numpy()
        x_test = features.loc[test].to_numpy()
        for name, model in models.items():
            model.fit(x_train, targets.to_numpy())
            returns = model.predict(x_test).astype(float)
            result[name] = result["last_close"] * np.exp(returns)
        predictions.append(result)
    return pd.concat(predictions, ignore_index=True)


def score(predictions):
    actual = predictions["actual_close"]
    last = predictions["last_close"]
    direction = np.sign(actual - last)
    rows = []
    for name, col in [("Last close", "last_close"), ("Shallow tree", "tree_close"),
                      ("XGBoost", "xgboost_close")]:
        forecast = predictions[col]
        error = forecast - actual
        rows.append((name, error.abs().mean(), np.sqrt((error ** 2).mean()),
                     (np.sign(forecast - last) == direction).mean()))
    rows.append(("Training majority", np.nan, np.nan,
                 (predictions["majority_direction"] == direction).mean()))
    return pd.DataFrame(rows, columns=["model", "MAE", "RMSE", "direction_accuracy"]).set_index("model")
