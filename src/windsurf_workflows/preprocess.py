from __future__ import annotations
import pandas as pd
import numpy as np

def ensure_datetime(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce', utc=True).dt.tz_convert(None)
    return df

def engineer_finance_features(
    df: pd.DataFrame,
    price_col: str = "close",
    groupby: str = "symbol",
    rolling_windows=(5, 10, 21),
    make_target_horizon: int = 1,
    compute_vwap: bool = True,
    add_momentum: bool = True,
    add_volatility: bool = True,
) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values([groupby, "date"]).reset_index(drop=True)
    out = ensure_datetime(out, "date")

    # Basic log returns
    out["log_return"] = out.groupby(groupby)[price_col].transform(lambda s: np.log(s).diff())

    # Forward-looking target (next-day log return for demo)
    out["fwd_log_return"] = out.groupby(groupby)["log_return"].shift(-make_target_horizon)

    if compute_vwap and set(["close","volume","high","low"]).issubset(out.columns):
        typical_price = (out["high"] + out["low"] + out["close"]) / 3.0
        out["vwap"] = (typical_price * out["volume"]).groupby(out[groupby]).cumsum() / out["volume"].groupby(out[groupby]).cumsum()

    for w in rolling_windows:
        grp = out.groupby(groupby)[price_col]
        out[f"roll_mean_{w}"] = grp.transform(lambda s: s.rolling(w, min_periods=1).mean())
        out[f"roll_std_{w}"] = grp.transform(lambda s: s.rolling(w, min_periods=1).std())
        out[f"roll_min_{w}"] = grp.transform(lambda s: s.rolling(w, min_periods=1).min())
        out[f"roll_max_{w}"] = grp.transform(lambda s: s.rolling(w, min_periods=1).max())

    if add_momentum:
        out["momentum_10"] = out.groupby(groupby)[price_col].pct_change(periods=10)
        out["momentum_21"] = out.groupby(groupby)[price_col].pct_change(periods=21)

    if add_volatility:
        out["volatility_10"] = out.groupby(groupby)["log_return"].transform(lambda s: s.rolling(10, min_periods=5).std())
        out["volatility_21"] = out.groupby(groupby)["log_return"].transform(lambda s: s.rolling(21, min_periods=5).std())

    out = out.dropna(subset=["fwd_log_return"]).reset_index(drop=True)
    return out
