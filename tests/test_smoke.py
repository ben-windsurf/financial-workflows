from windsurf_workflows.cleaning import CleaningOptions, clean
import pandas as pd
import numpy as np

def test_clean_smoke():
    df = pd.DataFrame({
        "Symbol": ["A", "A", "B"],
        "Close": [10.0, 10.0, np.nan],
        "Volume": [100, 100, 200],
        "Date": ["2024-01-01", "2024-01-01", "2024-01-02"]
    })
    opts = CleaningOptions()
    out = clean(df, opts)
    assert len(out) >= 2
