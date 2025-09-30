import pandas as pd
import pathlib

def load_table(path: str) -> pd.DataFrame:
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input not found: {p}")
    if p.suffix.lower() in {'.csv'}:
        return pd.read_csv(p)
    if p.suffix.lower() in {'.parquet', '.pq'}:
        return pd.read_parquet(p)
    raise ValueError(f"Unsupported file type: {p.suffix}")

def save_table(df: pd.DataFrame, path: str) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == '.csv' or p.suffix == '':
        df.to_csv(p, index=False)
    elif p.suffix.lower() in {'.parquet', '.pq'}:
        df.to_parquet(p, index=False)
    else:
        raise ValueError(f"Unsupported file type: {p.suffix}")
