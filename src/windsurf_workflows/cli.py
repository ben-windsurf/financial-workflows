from __future__ import annotations
import typer
from typing import Optional, List
from rich import print as rprint
from rich.table import Table
import pandas as pd
from .io import load_table, save_table
from .cleaning import CleaningOptions, clean
from .preprocess import engineer_finance_features
from .eval import train_evaluate
from .reporting import plot_predictions, plot_distribution, render_report

app = typer.Typer(help="Windsurf Workflows – Finance Demo CLI")


@app.command()
def ingest(input: str = typer.Option(..., help="Input CSV/Parquet")):
    """Quick schema/peek of the dataset."""
    df = load_table(input)
    table = Table(title="Dataset Preview", show_lines=True)
    table.add_column("Column")
    table.add_column("Dtype")
    for c in df.columns:
        table.add_row(c, str(df[c].dtype))
    rprint(table)
    rprint(df.head(10))


@app.command(name="clean-data")
def clean_data(
    input: str = typer.Option(...),
    output: str = typer.Option("cleaned.csv"),
    impute_strategy: str = typer.Option("median"),
    outlier_z: float = typer.Option(5.0),
    normalize_columns: bool = typer.Option(True),
    drop_duplicates: bool = typer.Option(True),
):
    df = load_table(input)
    opts = CleaningOptions(
        drop_duplicates=drop_duplicates,
        impute_strategy=impute_strategy,
        outlier_z_thresh=outlier_z,
        normalize_columns=normalize_columns,
        lower_snake_case=True,
    )
    cleaned = clean(df, opts)
    save_table(cleaned, output)
    rprint(f"Saved cleaned data to [bold]{output}[/bold]. Rows: {len(cleaned)}")


@app.command()
def preprocess(
    input: str = typer.Option(...),
    output: str = typer.Option("features.csv"),
    price_col: str = typer.Option("close"),
    groupby: str = typer.Option("symbol"),
    horizon: int = typer.Option(1, help="Target horizon for fwd return"),
):
    df = load_table(input)
    feats = engineer_finance_features(
        df,
        price_col=price_col,
        groupby=groupby,
        rolling_windows=(5,10,21),
        make_target_horizon=horizon,
        compute_vwap=True,
        add_momentum=True,
        add_volatility=True,
    )
    save_table(feats, output)
    rprint(f"Saved features to [bold]{output}[/bold]. Rows: {len(feats)}")


@app.command()
def evaluate(
    input: str = typer.Option(...),
    task: str = typer.Option("regression", help="regression|classification"),
    target_col: str = typer.Option("fwd_log_return"),
    feature_cols: Optional[List[str]] = typer.Option(None),
    report_dir: str = typer.Option("artifacts"),
):
    df = load_table(input)
    res = train_evaluate(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        task=task,
    )
    rprint("[bold]Metrics[/bold]", res.metrics)
    # Save plots
    pred_plot = f"{report_dir}/pred_vs_true.png"
    plot_predictions(res.y_true, res.y_pred, pred_plot)
    dist_plot = f"{report_dir}/target_distribution.png"
    y_series = pd.Series(res.y_true) if task=="regression" else pd.Series((res.y_true>0).astype(int))
    plot_distribution(y_series, dist_plot, title="Target Distribution")
    # Save metrics json
    import pathlib, json as _json
    pathlib.Path(report_dir).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(report_dir)/"metrics.json").write_text(_json.dumps(res.metrics, indent=2))
    rprint(f"Artifacts saved in [bold]{report_dir}[/bold]")


@app.command()
def report(
    input: str = typer.Option(..., help="Features CSV used to create report context"),
    metrics_json: str = typer.Option("artifacts/metrics.json"),
    pred_plot: str = typer.Option("artifacts/pred_vs_true.png"),
    dist_plot: str = typer.Option("artifacts/target_distribution.png"),
    output_html: str = typer.Option("report.html"),
    title: str = typer.Option("Model Evaluation Report – Finance Demo"),
    author: str = typer.Option("Windsurf"),
):
    import json, pathlib
    df = load_table(input)
    metrics = json.loads(pathlib.Path(metrics_json).read_text()) if pathlib.Path(metrics_json).exists() else {}
    context = {
        "title": title,
        "author": author,
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "metrics": metrics,
        "pred_plot": pred_plot,
        "dist_plot": dist_plot,
        "generated_by": "Windsurf Workflows Finance Demo",
    }
    html_path = render_report(template_dir=str(pathlib.Path(__file__).parent.parent.parent / "templates"),
                              template_name="report.html.j2",
                              context=context,
                              output_html=output_html)
    rprint(f"Report written to [bold]{html_path}[/bold]")


@app.command()
def pipe(
    input: str = typer.Option(...),
    output: str = typer.Option("features.csv"),
):
    clean_data(input=input, output="_clean.csv")
    preprocess(input="_clean.csv", output=output)


@app.command()
def scaffold_workflow(kind: str = typer.Option("cleaning", help="cleaning|evaluation")):
    """Create a starter YAML for a Windsurf Workflow (placeholder)."""
    import pathlib, yaml
    template = {
        "name": f"{kind}-workflow-demo",
        "description": "Placeholder. The actual Windsurf prompts/tasks will be added next turn.",
        "steps": [
            {"run": "wswf clean-data --input data/sample/market_quotes.csv --output _clean.csv"} if kind=="cleaning" else
            {"run": "wswf evaluate --input features.csv --task regression --report-dir artifacts"}
        ]
    }
    out = f"workflows/{kind}_workflow.yaml.example"
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(yaml.safe_dump(template, sort_keys=False))
    rprint(f"Scaffold created at [bold]{out}[/bold]")


@app.command()
def demo_eval():
    """End-to-end tiny demo: preprocess synthetic data then evaluate and report."""
    pipe(input="data/sample/market_quotes.csv", output="features.csv")
    evaluate(input="features.csv", task="regression", target_col="fwd_log_return", report_dir="artifacts")
    report(input="features.csv", metrics_json="artifacts/metrics.json", output_html="report.html")
    rprint("[green]Demo complete. Open report.html.[/green]")


if __name__ == "__main__":
    app()
