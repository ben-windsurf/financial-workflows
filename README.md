# Windsurf Workflows – Finance Demo

This project demonstrates **Windsurf Workflows** for data scientists & ML engineers in a finance/markets setting, featuring two complete automated workflows:

1. **Financial Data Pipeline** (`/financial-data-pipeline`) – Automated data ingestion, cleaning, and feature engineering
2. **Model Evaluation & Reporting** (`/model-evaluation-reporting`) – Automated model training, evaluation, and HTML report generation

Both workflows are production-ready and can be invoked via Windsurf slash commands or executed directly via CLI.

## Quickstart

### Installation

```bash
# Install the package (requires Python 3.9+)
pip3 install -e .

# Verify CLI is available
wswf --help
```

### Running Workflows

**Option 1: Via Windsurf Slash Commands** (Recommended)
```
@/financial-data-pipeline
@/model-evaluation-reporting
```

**Option 2: Via CLI Commands**
```bash
# Full data pipeline
wswf ingest --input data/sample/market_quotes.csv
wswf clean-data --input data/sample/market_quotes.csv --output data/sample/market_quotes_clean.csv
wswf preprocess --input data/sample/market_quotes_clean.csv --output data/sample/features.csv

# Model evaluation and reporting
wswf evaluate --input data/sample/features.csv --task regression --report-dir artifacts
wswf report --input data/sample/features.csv --output-html report.html

# Or run everything end-to-end
wswf demo-eval
```

### Sample Data

A synthetic, market-like dataset lives at `data/sample/market_quotes.csv`. It includes columns such as `symbol`, `date`, `close`, `open`, `high`, `low`, `volume`. You'll also see engineered features after preprocessing (e.g., **log returns**, **rolling volatility**, **momentum**).

## Workflows

### 1. Financial Data Pipeline (`/financial-data-pipeline`)

**Purpose:** Transform raw market data into ML-ready features

**Stages:**
- **Ingest** – Load and validate raw CSV data
- **Clean** – Normalize columns, remove duplicates, impute missing values, eliminate outliers (z-score > 5.0)
- **Preprocess** – Engineer finance features: log returns, VWAP, rolling statistics, momentum, volatility

**Output:** `data/sample/features.csv` with 20+ engineered features

### 2. Model Evaluation & Reporting (`/model-evaluation-reporting`)

**Purpose:** Train models and generate professional evaluation reports

**Stages:**
- **Evaluate** – Train regression/classification models, compute metrics (R², RMSE, MAE, accuracy, etc.)
- **Report** – Generate HTML report with metrics, prediction plots, and distribution charts

**Output:** `report.html` with embedded visualizations and performance metrics

## CLI Commands

The `wswf` CLI provides granular control over each workflow stage:

| Command | Description |
|---------|-------------|
| `ingest` | Load and inspect CSV/Parquet files |
| `clean-data` | Clean data with configurable imputation, outlier removal, and normalization |
| `preprocess` | Engineer finance-specific features (log returns, rolling stats, momentum, VWAP) |
| `evaluate` | Train models (regression/classification) and compute metrics |
| `report` | Generate HTML report with plots and metrics |
| `pipe` | Run ingest→clean→preprocess in one command |
| `demo-eval` | End-to-end demo: clean→preprocess→evaluate→report |
| `scaffold-workflow` | Generate workflow YAML templates |

**Example:**
```bash
wswf clean-data \
  --input data/sample/market_quotes.csv \
  --output cleaned.csv \
  --impute-strategy median \
  --outlier-z 5.0 \
  --normalize-columns \
  --drop-duplicates
```

## Project Structure

```
windsurf_workflows_finance_demo/
├── pyproject.toml              # Package configuration (Python 3.9+)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/
│   └── sample/
│       ├── market_quotes.csv           # Raw market data (OHLCV)
│       ├── market_quotes_clean.csv     # Cleaned data (generated)
│       └── features.csv                # Feature-engineered data (generated)
├── templates/
│   └── report.html.j2          # Jinja2 template for evaluation reports
├── workflows/
│   ├── data_pipeline_workflow.md       # Financial data pipeline workflow
│   ├── evaluation_workflow.md          # Model evaluation workflow
│   ├── windsurf_rules_data_handling.md # Data handling rules
│   ├── cleaning_workflow.yaml.example  # Legacy YAML example
│   └── evaluation_workflow.yaml.example # Legacy YAML example
├── src/
│   └── windsurf_workflows/
│       ├── __init__.py         # Package initialization
│       ├── cli.py              # CLI entry point (typer)
│       ├── config.py           # Configuration models
│       ├── io.py               # Data I/O utilities
│       ├── cleaning.py         # Data cleaning logic
│       ├── preprocess.py       # Feature engineering
│       ├── eval.py             # Model training/evaluation
│       └── reporting.py        # Report generation
├── artifacts/                  # Generated evaluation artifacts
│   ├── metrics.json            # Model performance metrics
│   ├── pred_vs_true.png        # Prediction scatter plot
│   └── target_distribution.png # Target histogram
├── report.html                 # Generated evaluation report
├── tests/
│   └── test_smoke.py           # Basic smoke tests
├── Dockerfile                  # Container definition
└── Makefile                    # Build automation
```

## Features

### Data Quality & Consistency
- **Automated column normalization** to `lower_snake_case`
- **Configurable outlier detection** using z-score thresholds
- **Missing value imputation** with median/mean strategies
- **Duplicate detection and removal**
- **Data validation** with schema inspection

### Finance-Specific Feature Engineering
- **Log returns** – Continuous price changes
- **Rolling statistics** – Mean, std, min, max over 5/10/21-day windows
- **Momentum indicators** – 10-day and 21-day price momentum
- **Volatility measures** – Rolling standard deviation of returns
- **VWAP** – Volume-weighted average price
- **Forward returns** – Target variable for predictive modeling

### Model Evaluation
- **Regression metrics:** R², RMSE, MAE
- **Classification metrics:** Accuracy, Precision, Recall, F1, ROC-AUC
- **Automated train/test splits** (80/20, reproducible seed)
- **Visualization:** Prediction scatter plots, distribution histograms

### Professional Reporting
- **HTML reports** with embedded plots
- **Metrics tables** with formatted precision
- **Dataset metadata** (row/column counts)
- **Shareable artifacts** viewable in any browser

## Data Handling Rules

This project follows strict data handling conventions defined in `.windsurf/workflows/windsurf_rules_data_handling.md`:

- ✅ Column names normalized to `lower_snake_case`
- ✅ Warnings for >20% missing values in numeric columns
- ✅ Automatic summary statistics and plots on ingestion
- ✅ Z-score outlier detection (default threshold: 5.0)
- ✅ Dataset metadata tracking for reproducibility

## Example Output

After running both workflows, you'll have:

1. **Cleaned data** (`data/sample/market_quotes_clean.csv`) – 640 rows
2. **Feature dataset** (`data/sample/features.csv`) – 636 rows × 26 columns
3. **Evaluation metrics** (`artifacts/metrics.json`):
   ```json
   {
     "r2": 0.0680,
     "rmse": 0.0125,
     "mae": 0.0100
   }
   ```
4. **Visualizations** (`artifacts/*.png`) – Prediction plots and distributions
5. **HTML report** (`report.html`) – Professional evaluation summary

## Notes

- **Python 3.9+** required (adjusted from original 3.10+ requirement)
- **Reproducible results** with fixed random seeds
- **Extensible design** – Easy to add new features or models
- **Production-ready** – Follows best practices for data science workflows
