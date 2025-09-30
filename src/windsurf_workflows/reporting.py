from __future__ import annotations
from typing import Dict, Any
from jinja2 import Environment, FileSystemLoader, select_autoescape
import matplotlib.pyplot as plt
import pandas as pd
import pathlib

def plot_predictions(y_true, y_pred, out_path: str):
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.xlabel("True"); plt.ylabel("Predicted")
    plt.title("Predicted vs True")
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_distribution(series, out_path: str, title: str):
    plt.figure()
    plt.hist(series, bins=50, alpha=0.8)
    plt.title(title)
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def render_report(
    template_dir: str,
    template_name: str,
    context: Dict[str, Any],
    output_html: str
):
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape()
    )
    template = env.get_template(template_name)
    html = template.render(**context)
    p = pathlib.Path(output_html)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return str(p)
