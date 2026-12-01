from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from VCBench.analysis.benchmarks.cell_eval_adapter import (
    CELL_EVAL_SOURCE_NAMESPACE,
    CellEvalSettings,
    _load_metrics_evaluator,
    evaluate_with_cell_eval,
)


class FakeMetricsEvaluator:
    calls = []
    compute_calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__class__.calls.append(kwargs)

    def compute(self, **kwargs):
        self.__class__.compute_calls.append(kwargs)
        perts = sorted(
            set(self.kwargs["adata_real"].obs[self.kwargs["pert_col"]])
            - {self.kwargs["control_pert"]}
        )
        results = pd.DataFrame(
            {
                "perturbation": perts,
                "pearson_delta": np.linspace(0.7, 0.9, len(perts)),
                "mse": np.linspace(0.2, 0.1, len(perts)),
            }
        )
        aggregate = results.drop(columns="perturbation").describe().reset_index()
        return results, aggregate


def make_pair() -> tuple[ad.AnnData, ad.AnnData]:
    rows = []
    matrices = []
    for context_index, context in enumerate(["A", "B"]):
        for pert_index, perturbation in enumerate(["control", "p1", "p2"]):
            for replicate in range(2):
                rows.append({"condition": perturbation, "dataset": context})
                matrices.append(
                    np.array(
                        [1 + context_index, 2 + pert_index, 3 + replicate],
                        dtype=np.float32,
                    )
                )
    obs = pd.DataFrame(rows, index=[f"cell_{i}" for i in range(len(rows))])
    var = pd.DataFrame(index=["g1", "g2", "g3"])
    real = ad.AnnData(np.vstack(matrices), obs=obs.copy(), var=var.copy())
    pred = real.copy()
    pred.X[2, 0] = -0.5
    return pred, real


class CellEvalAdapterTest(unittest.TestCase):
    def setUp(self):
        FakeMetricsEvaluator.calls = []
        FakeMetricsEvaluator.compute_calls = []

    def test_contexts_are_isolated_and_inputs_are_not_mutated(self):
        pred, real = make_pair()
        with tempfile.TemporaryDirectory() as tmpdir:
            run = evaluate_with_cell_eval(
                pred,
                real,
                pert_col="condition",
                control_pert="control",
                model_name="model",
                output_dir=tmpdir,
                context_cols=["dataset"],
                evaluator_cls=FakeMetricsEvaluator,
            )

            self.assertEqual(len(FakeMetricsEvaluator.calls), 2)
            self.assertEqual(run.context_summary.shape[0], 2)
            self.assertEqual(run.manifest["input"]["negative_prediction_values_clipped"], 1)
            self.assertEqual(float(pred.X[2, 0]), -0.5)
            self.assertAlmostEqual(float(run.summary_metrics.loc["pearson_delta", "model"]), 0.8)
            self.assertTrue((Path(tmpdir) / "manifest.json").is_file())
            self.assertTrue((Path(tmpdir) / "results_by_perturbation.csv").is_file())

    def test_clustering_is_skipped_only_for_undersized_contexts(self):
        pred, real = make_pair()
        extra_rows = []
        extra_matrices = []
        for replicate in range(2):
            extra_rows.append({"condition": "p3", "dataset": "B"})
            extra_matrices.append(np.array([2, 5, 3 + replicate], dtype=np.float32))
        extra_obs = pd.DataFrame(
            extra_rows,
            index=[f"extra_{index}" for index in range(len(extra_rows))],
        )
        extra = ad.AnnData(
            np.vstack(extra_matrices),
            obs=extra_obs,
            var=real.var.copy(),
        )
        real = ad.concat([real, extra])
        pred = ad.concat([pred, extra.copy()])

        with tempfile.TemporaryDirectory() as tmpdir:
            run = evaluate_with_cell_eval(
                pred,
                real,
                pert_col="condition",
                control_pert="control",
                model_name="model",
                output_dir=tmpdir,
                context_cols=["dataset"],
                settings=CellEvalSettings(skip_metrics=("user_skipped",)),
                evaluator_cls=FakeMetricsEvaluator,
            )

        self.assertEqual(
            FakeMetricsEvaluator.compute_calls[0]["skip_metrics"],
            ["clustering_agreement", "user_skipped"],
        )
        self.assertEqual(
            FakeMetricsEvaluator.compute_calls[1]["skip_metrics"], ["user_skipped"]
        )
        self.assertEqual(
            run.manifest["contexts"][0]["adaptive_skipped_metrics"],
            ["clustering_agreement"],
        )
        self.assertEqual(
            run.manifest["contexts"][1]["adaptive_skipped_metrics"], []
        )
        self.assertEqual(
            run.manifest["context_adaptive_skips"],
            [
                {
                    "context_id": "000_dataset=A",
                    "metric": "clustering_agreement",
                    "reason": "requires at least 3 non-control perturbations",
                    "n_perturbations": 2,
                }
            ],
        )

    def test_single_perturbation_skips_comparative_metrics(self):
        pred, real = make_pair()
        keep = (real.obs["dataset"] == "A") & (
            real.obs["condition"].isin(["control", "p1"])
        )
        pred = pred[keep].copy()
        real = real[keep].copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            run = evaluate_with_cell_eval(
                pred,
                real,
                pert_col="condition",
                control_pert="control",
                model_name="model",
                output_dir=tmpdir,
                context_cols=["dataset"],
                evaluator_cls=FakeMetricsEvaluator,
            )

        expected = [
            "clustering_agreement",
            "de_spearman_sig",
            "discrimination_score_cosine",
            "discrimination_score_l1",
            "discrimination_score_l2",
            "pearson_edistance",
        ]
        self.assertEqual(
            FakeMetricsEvaluator.compute_calls[0]["skip_metrics"], expected
        )
        self.assertEqual(
            run.manifest["contexts"][0]["adaptive_skipped_metrics"], expected
        )
        self.assertEqual(
            sorted(
                item["metric"]
                for item in run.manifest["context_adaptive_skips"]
            ),
            expected,
        )

    def test_default_evaluator_comes_from_vcbench_vendor_namespace(self):
        evaluator = _load_metrics_evaluator()
        self.assertEqual(
            evaluator.__module__, "VCBench._vendor.cell_eval._evaluator"
        )
        self.assertTrue(evaluator.__module__.startswith(CELL_EVAL_SOURCE_NAMESPACE))

    def test_vendored_source_has_pinned_provenance_and_no_external_import(self):
        vendor_root = (
            Path(__file__).resolve().parents[1]
            / "src/VCBench/_vendor/cell_eval"
        )
        upstream = json.loads((vendor_root / "UPSTREAM.json").read_text())
        self.assertEqual(upstream["version"], "0.6.6")
        self.assertEqual(upstream["namespace"], CELL_EVAL_SOURCE_NAMESPACE)
        self.assertEqual(
            upstream["source_sha256"],
            "fcf72a07fb08c696695d678b29b027807460bcf91bce831eb055360d997e29d4",
        )

        violations = []
        for source_path in vendor_root.rglob("*.py"):
            tree = ast.parse(source_path.read_text(), filename=str(source_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    violations.extend(
                        f"{source_path}:{alias.name}"
                        for alias in node.names
                        if alias.name == "cell_eval"
                        or alias.name.startswith("cell_eval.")
                    )
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    if node.module == "cell_eval" or (
                        node.module and node.module.startswith("cell_eval.")
                    ):
                        violations.append(f"{source_path}:{node.module}")
        self.assertEqual(violations, [])

    def test_perturbation_mismatch_is_rejected(self):
        pred, real = make_pair()
        pred = pred[pred.obs["condition"] != "p2"].copy()
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "Perturbation mismatch"):
                evaluate_with_cell_eval(
                    pred,
                    real,
                    pert_col="condition",
                    control_pert="control",
                    model_name="model",
                    output_dir=tmpdir,
                    context_cols=["dataset"],
                    evaluator_cls=FakeMetricsEvaluator,
                )


if __name__ == "__main__":
    unittest.main()
