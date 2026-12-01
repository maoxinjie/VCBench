from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from VCBench.analysis.benchmarks.cell_eval_adapter import CellEvalRun
from VCBench.modelcore.models.base import PerturbationModel


def make_pair() -> tuple[ad.AnnData, ad.AnnData]:
    obs = pd.DataFrame(
        {
            "condition": ["control", "p1", "control", "p1"],
            "cell_line": ["A", "A", "A", "A"],
            "dataset": ["d1", "d1", "d2", "d2"],
        },
        index=[f"cell_{index}" for index in range(4)],
    )
    var = pd.DataFrame(index=["g1", "g2"])
    real = ad.AnnData(np.ones((4, 2)), obs=obs.copy(), var=var.copy())
    return real.copy(), real


class CellEvalBaseIntegrationTest(unittest.TestCase):
    def test_global_dispatch_preserves_residual_contexts(self):
        predicted, reference = make_pair()
        model = PerturbationModel()
        model.use_mix_pert = False
        model.pert_key = "condition"
        model.control_val = "control"
        model.cov_keys = ["cell_line", "dataset"]
        model.result_avg_keys = ["cell_line"]
        model.cellclass_mask_dict = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            evaluation_dir = Path(tmpdir) / "evaluation"
            model.evaluation_config = OmegaConf.create(
                {
                    "backend": "cell_eval",
                    "save_dir": str(evaluation_dir),
                    "cell_eval": {
                        "profile": "full",
                    },
                }
            )
            summary = pd.DataFrame({"model": [0.8]}, index=["pearson_delta"])
            summary.index.name = "metric"
            output = evaluation_dir / "cell_eval"
            output.mkdir(parents=True)
            (output / "results_by_perturbation.csv").write_text(
                "perturbation,pearson_delta\np1,0.8\n"
            )
            fake_run = CellEvalRun(
                summary_metrics=summary,
                summary_metrics_dict={
                    "pearson_delta": pd.Series({"model": 0.8})
                },
                perturbation_results=pd.DataFrame(),
                context_summary=pd.DataFrame(),
                manifest={},
                output_dir=output,
            )

            with patch(
                "VCBench.modelcore.models.base.evaluate_with_cell_eval",
                return_value=fake_run,
            ) as evaluate:
                metrics, metric_dict, csv_path = model._run_evaluation_per_cellclass(
                    predicted,
                    reference,
                    "model",
                    tmpdir,
                )

            self.assertEqual(evaluate.call_args.kwargs["context_cols"], ["dataset"])
            self.assertEqual(evaluate.call_args.kwargs["settings"].profile, "full")
            self.assertEqual(float(metrics.loc["pearson_delta", "model"]), 0.8)
            self.assertEqual(metric_dict, {"all": {"pearson_delta": 0.8}})
            self.assertTrue(Path(csv_path).is_file())


if __name__ == "__main__":
    unittest.main()
