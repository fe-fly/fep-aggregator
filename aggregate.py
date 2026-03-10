#!/usr/bin/env python
"""FEP results aggregation tool.

Parses OpenFE JSON result files, builds ddG/ddG tables, generates
convergence and correlation plots, and exports a standalone HTML report.

Usage:
    python aggregate.py results/ --experimental expt.csv --output summary/
"""

import argparse
import base64
import glob
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Parsing OpenFE JSON results
# ---------------------------------------------------------------------------

def parse_openfe_json(filepath: str) -> dict:
    """Parse a single OpenFE result JSON and extract key data.

    Expected structure (simplified):
    {
      "estimate": {"magnitude": float, "unit_label": "kcal/mol"},
      "uncertainty": {"magnitude": float, "unit_label": "kcal/mol"},
      "ligand_a": "lig_name_a",
      "ligand_b": "lig_name_b",
      "per_leg": [
          {"name": "complex", "estimate": ..., "uncertainty": ...},
          {"name": "solvent", "estimate": ..., "uncertainty": ...}
      ],
      "partial_estimates": [
          {"fraction": 0.25, "estimate": ..., "uncertainty": ...}, ...
      ]
    }
    """
    with open(filepath) as fh:
        data = json.load(fh)

    def _val(obj):
        """Extract numeric value from an estimate-like dict or bare number."""
        if isinstance(obj, dict):
            return float(obj.get("magnitude", obj.get("value", 0.0)))
        return float(obj)

    result = {
        "file": os.path.basename(filepath),
        "ligand_a": data.get("ligand_a", "unknown_a"),
        "ligand_b": data.get("ligand_b", "unknown_b"),
        "ddG": _val(data.get("estimate", 0.0)),
        "uncertainty": _val(data.get("uncertainty", 0.0)),
        "unit": "kcal/mol",
    }

    # Per-leg breakdown
    per_leg = data.get("per_leg", [])
    result["per_leg"] = []
    for leg in per_leg:
        result["per_leg"].append({
            "name": leg.get("name", "unknown"),
            "estimate": _val(leg.get("estimate", 0.0)),
            "uncertainty": _val(leg.get("uncertainty", 0.0)),
        })

    # Partial (convergence) estimates
    partials = data.get("partial_estimates", [])
    result["partial_estimates"] = []
    for p in partials:
        result["partial_estimates"].append({
            "fraction": float(p.get("fraction", 0.0)),
            "estimate": _val(p.get("estimate", 0.0)),
            "uncertainty": _val(p.get("uncertainty", 0.0)),
        })

    return result


def load_results(results_dir: str) -> list[dict]:
    """Load all OpenFE JSON result files from a directory."""
    pattern = os.path.join(results_dir, "*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No JSON files found in {results_dir}")
    return [parse_openfe_json(f) for f in files]


# ---------------------------------------------------------------------------
# 2. Build DDG table (compound vs reference ligand)
# ---------------------------------------------------------------------------

def build_ddg_table(results: list[dict], reference: str | None = None) -> pd.DataFrame:
    """Build a DDG table from parsed results.

    Each edge gives ddG(A->B).  We pick a reference ligand and compute
    relative binding free energies via shortest-path (here: direct edges only
    for simplicity, assuming star-map topology with reference in ligand_a).

    If *reference* is None, the most-connected ligand_a is chosen.
    """
    rows = []
    for r in results:
        rows.append({
            "ligand_a": r["ligand_a"],
            "ligand_b": r["ligand_b"],
            "ddG": r["ddG"],
            "uncertainty": r["uncertainty"],
        })
    df = pd.DataFrame(rows)

    if reference is None:
        # pick most common ligand_a as reference
        reference = df["ligand_a"].value_counts().idxmax()

    # For edges where ligand_a == reference, ddG(ref->X) is directly the edge value
    # For edges where ligand_b == reference, ddG(ref->X) = -ddG(X->ref)
    ddg_rows = []
    seen = set()
    for _, row in df.iterrows():
        if row["ligand_a"] == reference:
            compound = row["ligand_b"]
            ddg = row["ddG"]
            unc = row["uncertainty"]
        elif row["ligand_b"] == reference:
            compound = row["ligand_a"]
            ddg = -row["ddG"]
            unc = row["uncertainty"]
        else:
            # edge doesn't involve reference — skip for star-map
            continue
        if compound not in seen:
            ddg_rows.append({
                "compound": compound,
                "DDG (kcal/mol)": ddg,
                "uncertainty (kcal/mol)": unc,
            })
            seen.add(compound)

    # If no edges involve the reference, fall back to listing all edges
    if not ddg_rows:
        for _, row in df.iterrows():
            ddg_rows.append({
                "compound": f"{row['ligand_a']}->{row['ligand_b']}",
                "DDG (kcal/mol)": row["ddG"],
                "uncertainty (kcal/mol)": row["uncertainty"],
            })

    ddg_df = pd.DataFrame(ddg_rows).sort_values("DDG (kcal/mol)")
    ddg_df["reference"] = reference
    ddg_df = ddg_df.reset_index(drop=True)
    return ddg_df


# ---------------------------------------------------------------------------
# 3. Convergence plots
# ---------------------------------------------------------------------------

def plot_convergence(results: list[dict], outdir: str) -> list[str]:
    """Create convergence plots (dG vs simulation time fraction) per edge."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for r in results:
        partials = r.get("partial_estimates", [])
        if not partials:
            continue
        fracs = [p["fraction"] for p in partials]
        ests = [p["estimate"] for p in partials]
        uncs = [p["uncertainty"] for p in partials]

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.errorbar(fracs, ests, yerr=uncs, fmt="o-", capsize=3, color="#2c7fb8")
        ax.axhline(r["ddG"], ls="--", color="grey", alpha=0.6, label="final")
        ax.set_xlabel("Fraction of simulation data")
        ax.set_ylabel("dG (kcal/mol)")
        edge_label = f"{r['ligand_a']}_to_{r['ligand_b']}"
        ax.set_title(f"Convergence: {edge_label}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = os.path.join(outdir, f"convergence_{edge_label}.png")
        fig.savefig(fname, dpi=120)
        plt.close(fig)
        paths.append(fname)
    return paths


# ---------------------------------------------------------------------------
# 4. Correlation plot (predicted vs experimental)
# ---------------------------------------------------------------------------

def load_experimental(csv_path: str) -> pd.DataFrame:
    """Load experimental DDG CSV.  Expected columns: compound, exp_ddG."""
    df = pd.read_csv(csv_path)
    # normalise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "compound" not in df.columns:
        raise ValueError("Experimental CSV must have a 'compound' column")
    exp_col = [c for c in df.columns if "exp" in c and "ddg" in c]
    if not exp_col:
        # try any column with 'exp'
        exp_col = [c for c in df.columns if "exp" in c]
    if not exp_col:
        raise ValueError("Experimental CSV must have a column containing 'exp' and 'ddg'")
    df = df.rename(columns={exp_col[0]: "exp_ddG"})
    return df[["compound", "exp_ddG"]]


def plot_correlation(ddg_df: pd.DataFrame, exp_df: pd.DataFrame, outdir: str) -> str:
    """Scatter plot of predicted vs experimental DDG with stats."""
    merged = ddg_df.merge(exp_df, on="compound", how="inner")
    if merged.empty:
        return ""

    pred = merged["DDG (kcal/mol)"].values
    expt = merged["exp_ddG"].values

    # Stats
    ss_res = np.sum((pred - expt) ** 2)
    ss_tot = np.sum((expt - np.mean(expt)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = np.sqrt(np.mean((pred - expt) ** 2))
    mue = np.mean(np.abs(pred - expt))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(expt, pred, s=40, edgecolors="k", linewidths=0.5, zorder=3, color="#41b6c4")
    lo = min(expt.min(), pred.min()) - 0.5
    hi = max(expt.max(), pred.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Experimental DDG (kcal/mol)")
    ax.set_ylabel("Predicted DDG (kcal/mol)")
    ax.set_title("Predicted vs Experimental")
    ax.text(0.05, 0.95, f"R² = {r2:.2f}\nRMSE = {rmse:.2f}\nMUE = {mue:.2f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(outdir, "correlation.png")
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    return fname


# ---------------------------------------------------------------------------
# 5. Bootstrap uncertainty estimation
# ---------------------------------------------------------------------------

def bootstrap_ddg(results: list[dict], n_boot: int = 1000,
                  ci: float = 0.95) -> pd.DataFrame:
    """Resample edge ddG values (with Gaussian noise from reported uncertainty)
    and compute confidence intervals for each edge."""
    rows = []
    for r in results:
        samples = np.random.normal(loc=r["ddG"], scale=max(r["uncertainty"], 1e-6),
                                   size=n_boot)
        lo = np.percentile(samples, 100 * (1 - ci) / 2)
        hi = np.percentile(samples, 100 * (1 + ci) / 2)
        rows.append({
            "edge": f"{r['ligand_a']}->{r['ligand_b']}",
            "ddG": r["ddG"],
            "uncertainty": r["uncertainty"],
            "bootstrap_mean": np.mean(samples),
            "ci_low": lo,
            "ci_high": hi,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Export: CSV, plots, HTML report
# ---------------------------------------------------------------------------

def _img_to_base64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def generate_html_report(ddg_df: pd.DataFrame, bootstrap_df: pd.DataFrame,
                         plot_paths: list[str], outdir: str,
                         stats: dict | None = None) -> str:
    """Generate a standalone HTML report with embedded images and tables."""
    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>FEP Aggregation Report</title>",
        "<style>",
        "body{font-family:sans-serif;margin:2em;max-width:1000px;}",
        "table{border-collapse:collapse;width:100%;margin:1em 0;}",
        "th,td{border:1px solid #ccc;padding:6px 10px;text-align:right;}",
        "th{background:#f5f5f5;} img{max-width:100%;margin:1em 0;}",
        "h1{color:#333;} h2{color:#555;margin-top:2em;}",
        "</style></head><body>",
        "<h1>FEP Results Aggregation Report</h1>",
    ]

    # Stats summary
    if stats:
        html_parts.append("<h2>Correlation Statistics</h2><ul>")
        for k, v in stats.items():
            html_parts.append(f"<li><b>{k}</b>: {v:.3f}</li>")
        html_parts.append("</ul>")

    # DDG table
    html_parts.append("<h2>Relative Binding Free Energies (DDG)</h2>")
    html_parts.append(ddg_df.to_html(index=False, float_format="%.3f"))

    # Bootstrap table
    html_parts.append("<h2>Bootstrap Confidence Intervals</h2>")
    html_parts.append(bootstrap_df.to_html(index=False, float_format="%.3f"))

    # Embedded plots
    html_parts.append("<h2>Plots</h2>")
    for p in plot_paths:
        if p and os.path.isfile(p):
            b64 = _img_to_base64(p)
            label = os.path.basename(p).replace(".png", "").replace("_", " ").title()
            html_parts.append(f"<h3>{label}</h3>")
            html_parts.append(f'<img src="data:image/png;base64,{b64}" />')

    html_parts.append("</body></html>")
    html_path = os.path.join(outdir, "report.html")
    with open(html_path, "w") as fh:
        fh.write("\n".join(html_parts))
    return html_path


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Aggregate FEP (Free Energy Perturbation) results from OpenFE JSON files."
    )
    parser.add_argument("results_dir", help="Directory containing OpenFE result JSON files")
    parser.add_argument("--experimental", "-e", default=None,
                        help="Path to experimental DDG CSV (columns: compound, exp_ddG)")
    parser.add_argument("--output", "-o", default="summary",
                        help="Output directory (default: summary/)")
    parser.add_argument("--reference", "-r", default=None,
                        help="Reference ligand name (auto-detected if omitted)")
    parser.add_argument("--bootstrap-samples", type=int, default=1000,
                        help="Number of bootstrap resamples (default: 1000)")
    args = parser.parse_args(argv)

    output_dir = args.output
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Parse results
    print(f"Loading results from {args.results_dir} ...")
    results = load_results(args.results_dir)
    print(f"  Found {len(results)} result files.")

    # 2. Build DDG table
    ddg_df = build_ddg_table(results, reference=args.reference)
    csv_path = os.path.join(output_dir, "results_table.csv")
    ddg_df.to_csv(csv_path, index=False)
    print(f"  DDG table saved to {csv_path}")

    # 3. Convergence plots
    conv_paths = plot_convergence(results, plots_dir)
    print(f"  Generated {len(conv_paths)} convergence plot(s).")

    # 4. Correlation plot (optional)
    corr_path = ""
    corr_stats = None
    if args.experimental:
        exp_df = load_experimental(args.experimental)
        corr_path = plot_correlation(ddg_df, exp_df, plots_dir)
        if corr_path:
            merged = ddg_df.merge(exp_df, on="compound", how="inner")
            pred = merged["DDG (kcal/mol)"].values
            expt = merged["exp_ddG"].values
            ss_res = np.sum((pred - expt) ** 2)
            ss_tot = np.sum((expt - np.mean(expt)) ** 2)
            corr_stats = {
                "R2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
                "RMSE": float(np.sqrt(np.mean((pred - expt) ** 2))),
                "MUE": float(np.mean(np.abs(pred - expt))),
            }
            print(f"  Correlation plot saved. R²={corr_stats['R2']:.3f}")

    # 5. Bootstrap
    boot_df = bootstrap_ddg(results, n_boot=args.bootstrap_samples)
    print(f"  Bootstrap CI computed ({args.bootstrap_samples} samples).")

    # 6. HTML report
    all_plots = conv_paths + ([corr_path] if corr_path else [])
    html_path = generate_html_report(ddg_df, boot_df, all_plots, output_dir,
                                     stats=corr_stats)
    print(f"  HTML report: {html_path}")
    print("Done.")


if __name__ == "__main__":
    main()
