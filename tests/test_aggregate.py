"""Tests for the FEP results aggregation pipeline."""

import json
import os
import shutil
import tempfile

import pandas as pd
import pytest

# Ensure the project root is importable
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import aggregate


# ---------------------------------------------------------------------------
# Fixtures: mock data
# ---------------------------------------------------------------------------

REFERENCE_LIGAND = "lig_ref"
COMPOUNDS = ["lig_01", "lig_02", "lig_03", "lig_04"]

DDG_VALUES = {
    "lig_01": -1.5,
    "lig_02": -0.3,
    "lig_03": 0.8,
    "lig_04": -2.1,
}

EXP_DDG = {
    "lig_01": -1.2,
    "lig_02": -0.5,
    "lig_03": 1.0,
    "lig_04": -1.8,
}


def _make_openfe_json(ligand_a, ligand_b, ddg, uncertainty=0.3):
    """Create a realistic mock OpenFE result JSON dict."""
    fractions = [0.25, 0.50, 0.75, 1.00]
    return {
        "estimate": {"magnitude": ddg, "unit_label": "kcal/mol"},
        "uncertainty": {"magnitude": uncertainty, "unit_label": "kcal/mol"},
        "ligand_a": ligand_a,
        "ligand_b": ligand_b,
        "per_leg": [
            {
                "name": "complex",
                "estimate": {"magnitude": ddg * 0.6, "unit_label": "kcal/mol"},
                "uncertainty": {"magnitude": uncertainty * 0.7, "unit_label": "kcal/mol"},
            },
            {
                "name": "solvent",
                "estimate": {"magnitude": ddg * 0.4, "unit_label": "kcal/mol"},
                "uncertainty": {"magnitude": uncertainty * 0.5, "unit_label": "kcal/mol"},
            },
        ],
        "partial_estimates": [
            {
                "fraction": f,
                "estimate": {"magnitude": ddg + (1 - f) * 0.2, "unit_label": "kcal/mol"},
                "uncertainty": {"magnitude": uncertainty / f, "unit_label": "kcal/mol"},
            }
            for f in fractions
        ],
    }


@pytest.fixture()
def workspace(tmp_path):
    """Set up mock results dir, experimental CSV, and output dir."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    # Write mock JSON results (star map: ref -> compound)
    for comp in COMPOUNDS:
        data = _make_openfe_json(REFERENCE_LIGAND, comp, DDG_VALUES[comp])
        fpath = results_dir / f"{REFERENCE_LIGAND}_to_{comp}.json"
        fpath.write_text(json.dumps(data, indent=2))

    # Write experimental CSV
    exp_csv = tmp_path / "expt.csv"
    rows = [{"compound": c, "exp_ddG": EXP_DDG[c]} for c in COMPOUNDS]
    pd.DataFrame(rows).to_csv(exp_csv, index=False)

    output_dir = tmp_path / "summary"
    return {
        "results_dir": str(results_dir),
        "exp_csv": str(exp_csv),
        "output_dir": str(output_dir),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseOpenFEJson:
    def test_parse_single(self, workspace):
        files = sorted(os.listdir(workspace["results_dir"]))
        path = os.path.join(workspace["results_dir"], files[0])
        result = aggregate.parse_openfe_json(path)
        assert "ddG" in result
        assert "uncertainty" in result
        assert result["ligand_a"] == REFERENCE_LIGAND
        assert len(result["per_leg"]) == 2
        assert len(result["partial_estimates"]) == 4

    def test_load_results(self, workspace):
        results = aggregate.load_results(workspace["results_dir"])
        assert len(results) == len(COMPOUNDS)


class TestBuildDDGTable:
    def test_table_structure(self, workspace):
        results = aggregate.load_results(workspace["results_dir"])
        df = aggregate.build_ddg_table(results, reference=REFERENCE_LIGAND)
        assert "compound" in df.columns
        assert "DDG (kcal/mol)" in df.columns
        assert "uncertainty (kcal/mol)" in df.columns
        assert "reference" in df.columns
        assert len(df) == len(COMPOUNDS)

    def test_sorted_by_affinity(self, workspace):
        results = aggregate.load_results(workspace["results_dir"])
        df = aggregate.build_ddg_table(results, reference=REFERENCE_LIGAND)
        vals = df["DDG (kcal/mol)"].tolist()
        assert vals == sorted(vals)


class TestConvergencePlots:
    def test_plots_created(self, workspace):
        results = aggregate.load_results(workspace["results_dir"])
        plots_dir = os.path.join(workspace["output_dir"], "plots")
        paths = aggregate.plot_convergence(results, plots_dir)
        assert len(paths) == len(COMPOUNDS)
        for p in paths:
            assert os.path.isfile(p)
            assert p.endswith(".png")


class TestCorrelationPlot:
    def test_correlation(self, workspace):
        results = aggregate.load_results(workspace["results_dir"])
        ddg_df = aggregate.build_ddg_table(results, reference=REFERENCE_LIGAND)
        exp_df = aggregate.load_experimental(workspace["exp_csv"])
        plots_dir = os.path.join(workspace["output_dir"], "plots")
        os.makedirs(plots_dir, exist_ok=True)
        path = aggregate.plot_correlation(ddg_df, exp_df, plots_dir)
        assert os.path.isfile(path)
        assert path.endswith("correlation.png")


class TestBootstrap:
    def test_bootstrap_ci(self, workspace):
        results = aggregate.load_results(workspace["results_dir"])
        df = aggregate.bootstrap_ddg(results, n_boot=500)
        assert "ci_low" in df.columns
        assert "ci_high" in df.columns
        assert len(df) == len(COMPOUNDS)
        # CI should bracket the mean
        for _, row in df.iterrows():
            assert row["ci_low"] <= row["bootstrap_mean"] <= row["ci_high"]


class TestFullPipeline:
    """End-to-end: run the CLI and check all outputs."""

    def test_pipeline(self, workspace):
        argv = [
            workspace["results_dir"],
            "--experimental", workspace["exp_csv"],
            "--output", workspace["output_dir"],
            "--bootstrap-samples", "500",
        ]
        aggregate.main(argv)

        out = workspace["output_dir"]

        # results_table.csv
        csv_path = os.path.join(out, "results_table.csv")
        assert os.path.isfile(csv_path)
        df = pd.read_csv(csv_path)
        assert "compound" in df.columns
        assert "DDG (kcal/mol)" in df.columns
        assert "uncertainty (kcal/mol)" in df.columns
        assert "reference" in df.columns
        assert len(df) == len(COMPOUNDS)

        # plots directory
        plots_dir = os.path.join(out, "plots")
        assert os.path.isdir(plots_dir)
        pngs = [f for f in os.listdir(plots_dir) if f.endswith(".png")]
        # 4 convergence + 1 correlation
        assert len(pngs) >= 5

        # report.html
        html_path = os.path.join(out, "report.html")
        assert os.path.isfile(html_path)
        html = open(html_path).read()
        assert "DDG" in html
        assert "base64" in html  # embedded images
        assert "R" in html  # stats present

    def test_pipeline_no_experimental(self, workspace):
        """Pipeline works without experimental data."""
        argv = [
            workspace["results_dir"],
            "--output", workspace["output_dir"],
        ]
        aggregate.main(argv)

        out = workspace["output_dir"]
        assert os.path.isfile(os.path.join(out, "results_table.csv"))
        assert os.path.isfile(os.path.join(out, "report.html"))
