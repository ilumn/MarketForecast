import math

import numpy as np
import pandas as pd


OHLC = ["open", "high", "low", "close"]
TOTALS = ["volume", "dollar_volume", "trade_count"]
BAR_TYPES = ("time", "volume", "dollar", "tick", "range")


def prepare_source(frame, ticker=None):
    """Select one instrument and put its candles or trades in timestamp order."""
    data = frame.rename(columns=lambda name: name.strip().lower())
    if data.columns.has_duplicates:
        raise ValueError("Input column names must be unique.")
    if "ticker" not in data:
        if not ticker:
            raise ValueError("Supply --ticker for a CSV without a ticker column.")
        data["ticker"] = ticker
    data["ticker"] = data["ticker"].astype("string").str.strip().str.upper()
    if ticker:
        data = data.loc[data["ticker"].eq(ticker.strip().upper())].copy()
    if data.empty:
        raise ValueError(f"No observations found for {ticker or 'this input'}.")
    if data["ticker"].isna().any() or data["ticker"].eq("").any() or data["ticker"].nunique() != 1:
        raise ValueError("Select one ticker with --ticker.")

    if "date" not in data and "timestamp" in data:
        data = data.rename(columns={"timestamp": "date"})
    if "date" not in data:
        raise ValueError("Supply a date or timestamp for each observation.")
    data["date"] = pd.to_datetime(data["date"], format="ISO8601", utc=True)
    if data["date"].isna().any():
        raise ValueError("Every observation needs a timestamp.")

    trades = "price" in data and not any(col in data for col in OHLC)
    required = ["price", "size"] if trades else OHLC
    missing = [col for col in required if col not in data]
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(missing))
    for col in required + [c for c in TOTALS + ["vwap"] if c in data]:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(data[col]).all():
            raise ValueError(f"{col} must contain finite numbers.")

    if trades:
        if (data[["price", "size"]] <= 0).any().any():
            raise ValueError("Trade price and size must be positive.")
        for col in OHLC:
            data[col] = data["price"]
        data["volume"] = data["size"]
        data["dollar_volume"] = data["price"] * data["size"].astype(float)
        data["trade_count"] = 1
    else:
        if data["date"].duplicated().any():
            raise ValueError("Candle close timestamps must be unique per ticker.")
        if (data[OHLC] <= 0).any().any():
            raise ValueError("OHLC prices must be positive.")
        outside = (data["low"] > data[["open", "close"]].min(axis=1)) | (
            data["high"] < data[["open", "close"]].max(axis=1)
        )
        if outside.any():
            raise ValueError("Open and close must lie between low and high.")
        if "vwap" in data and "volume" in data and "dollar_volume" not in data:
            data["dollar_volume"] = data["vwap"] * data["volume"].astype(float)

    for col in TOTALS:
        if col in data and ((data[col] < 0).any() or not np.isfinite(data[col]).all()):
            raise ValueError(f"{col} must be finite and nonnegative.")
    if "trade_count" in data and (data["trade_count"] % 1 != 0).any():
        raise ValueError("trade_count must contain whole numbers.")
    # Exchanges can timestamp several trades alike. Preserve their feed order.
    columns = ["ticker", "date", *OHLC, *(col for col in TOTALS if col in data)]
    if trades:
        columns.extend(["price", "size"])
    return data[columns].sort_values("date", kind="stable").reset_index(drop=True)


def _aggregate(rows, groups):
    fields = {
        "ticker": ("ticker", "first"), "start_date": ("date", "first"),
        "date": ("date", "last"), "open": ("open", "first"),
        "high": ("high", "max"), "low": ("low", "min"), "close": ("close", "last"),
        "source_rows": ("date", "size"),
    }
    fields.update({col: (col, "sum") for col in TOTALS if col in rows})
    return rows.groupby(groups, sort=False).agg(**fields)


def _event_ends(rows, kind, threshold):
    """Exclusive row offsets at which a bar first reaches its threshold."""
    ends = []
    if kind == "range":
        first = 0
        opens, highs, lows = (rows[c].to_numpy() for c in ("open", "high", "low"))
        for i in range(len(rows)):
            if i == first:
                high, low = highs[i], lows[i]
            else:
                high, low = max(high, highs[i]), min(low, lows[i])
            width = high - low
            target = opens[first] * (threshold / 100)
            if width >= target or math.isclose(width, target, rel_tol=1e-12):
                first = i + 1
                ends.append(first)
    else:
        field = {"volume": "volume", "dollar": "dollar_volume", "tick": "trade_count"}[kind]
        if field not in rows:
            raise ValueError(f"{kind} bars require {field}. Supply trades or candles with that field.")
        fractional = field != "trade_count" and pd.api.types.is_float_dtype(rows[field])
        total = 0
        for i, value in enumerate(rows[field]):
            total += value
            if total >= threshold or (fractional and math.isclose(total, threshold, rel_tol=1e-15)):
                ends.append(i + 1)
                total = 0
    return ends


def build_bars(rows, kind="time", threshold=None):
    """Aggregate one prepared source. Each triggering observation belongs to the bar it closes."""
    if kind not in BAR_TYPES:
        raise ValueError(f"Unknown bar type: {kind}")
    if kind == "time":
        if threshold is not None:
            raise ValueError("Time bars do not use a threshold.")
        if "size" in rows and "price" in rows:
            # A later trade is evidence that the preceding clock minute has ended.
            minute_end = rows["date"].dt.floor("min") + pd.Timedelta(minutes=1)
            complete = minute_end <= rows["date"].iloc[-1]
            bars = _aggregate(rows.loc[complete], minute_end[complete])
            bars["date"] = bars.index
        else:
            bars = rows[["ticker", "date", *OHLC, *(c for c in TOTALS if c in rows)]].copy()
            bars.insert(1, "start_date", bars["date"])
            bars.insert(bars.columns.get_loc("close") + 1, "source_rows", 1)
    else:
        if threshold is None or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError(f"{kind} bars require a positive finite --threshold.")
        if kind == "tick" and not float(threshold).is_integer():
            raise ValueError("The tick threshold must be a whole number.")
        ends = _event_ends(rows, kind, threshold)
        sizes = np.diff([0, *ends])
        groups = np.repeat(np.arange(len(ends)), sizes)
        bars = _aggregate(rows.iloc[:len(groups)], groups)
    return bars.reset_index(drop=True)


def activity_summary(clock_bars):
    """Compare the volume and absolute open-to-close returns on either side of median volume."""
    if "volume" not in clock_bars:
        raise ValueError("Activity comparison requires source volume or trade sizes.")
    if clock_bars.empty:
        raise ValueError("Activity comparison needs at least one completed clock bar.")
    data = clock_bars[["volume"]].copy()
    data["movement"] = np.log(clock_bars["close"] / clock_bars["open"]).abs()
    group = np.where(data["volume"] <= data["volume"].median(), "quiet", "busy")
    totals = data.groupby(group).agg(bars=("volume", "size"), volume=("volume", "sum"),
                                     movement=("movement", "sum"))
    totals = totals.reindex(["quiet", "busy"], fill_value=0)
    return pd.DataFrame({
        "bars": totals["bars"],
        "volume_share": totals["volume"] / totals["volume"].sum(),
        "movement_share": totals["movement"] / totals["movement"].sum(),
    })
