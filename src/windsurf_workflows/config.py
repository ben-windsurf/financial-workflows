from pydantic import BaseModel, Field
from typing import Optional, List

class IngestConfig(BaseModel):
    input_path: str
    date_col: str = "date"
    symbol_col: str = "symbol"
    parse_dates: bool = True

class CleaningConfig(BaseModel):
    drop_duplicates: bool = True
    impute_strategy: str = "median"  # or 'mean'
    outlier_z_thresh: float = 5.0
    normalize_columns: bool = True
    lower_snake_case: bool = True

class PreprocessConfig(BaseModel):
    price_col: str = "close"
    groupby: str = "symbol"
    return_horizon: int = 1
    rolling_windows: List[int] = Field(default_factory=lambda: [5, 10, 21])
    compute_vwap: bool = True
    add_momentum: bool = True
    add_volatility: bool = True
    target: str = "fwd_log_return"  # created from price

class EvalConfig(BaseModel):
    task: str = "regression"  # or "classification"
    target_col: str = "fwd_log_return"
    feature_cols: Optional[List[str]] = None
    test_size: float = 0.2
    random_state: int = 42
    classification_threshold: float = 0.0  # sign of return

class ReportConfig(BaseModel):
    title: str = "Model Evaluation Report – Finance Demo"
    author: str = "Windsurf"
    include_plots: bool = True
    output_html: str = "report.html"

class AppConfig(BaseModel):
    ingest: Optional[IngestConfig] = None
    cleaning: Optional[CleaningConfig] = CleaningConfig()
    preprocess: Optional[PreprocessConfig] = PreprocessConfig()
    evaluation: Optional[EvalConfig] = EvalConfig()
    report: Optional[ReportConfig] = ReportConfig()
