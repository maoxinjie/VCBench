"""Adapter from VCBench AnnData outputs to the vendored cell-eval source."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse


CELL_EVAL_VERSION = "0.6.6"
CELL_EVAL_SOURCE_NAMESPACE = "VCBench._vendor.cell_eval"
CELL_EVAL_SOURCE_ARTIFACT_SHA256 = (
    "fcf72a07fb08c696695d678b29b027807460bcf91bce831eb055360d997e29d4"
)
CELL_EVAL_PROFILES = {"full", "minimal", "vcc", "de", "anndata", "pds"}
CLUSTERING_METRIC = "clustering_agreement"
MIN_CLUSTERING_PERTURBATIONS = 3
MIN_COMPARATIVE_PERTURBATIONS = 2
COMPARATIVE_METRICS = (
    "de_spearman_sig",
    "discrimination_score_cosine",
    "discrimination_score_l1",
    "discrimination_score_l2",
    "pearson_edistance",
)


@dataclass(frozen=True)
class CellEvalSettings:
    """Runtime settings whose values are persisted in every result manifest."""

    profile: str = "full"
    de_method: str = "wilcoxon"
    num_threads: int = 8
    batch_size: int = 100
    allow_discrete: bool = False
    clip_negative_predictions: bool = True
    break_on_error: bool = True
    skip_metrics: tuple[str, ...] = ()
    metric_configs: Mapping[str, Mapping[str, Any]] | None = None
    pdex_kwargs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.profile not in CELL_EVAL_PROFILES:
            raise ValueError(
                f"Unsupported cell-eval profile {self.profile!r}; "
                f"choose from {sorted(CELL_EVAL_PROFILES)}"
            )
        if self.num_threads < 1:
            raise ValueError("cell-eval num_threads must be at least 1")
        if self.batch_size < 1:
            raise ValueError("cell-eval batch_size must be at least 1")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "CellEvalSettings":
        if values is None:
            return cls()
        data = dict(values)
        data["skip_metrics"] = tuple(data.get("skip_metrics") or ())
        return cls(**data)


@dataclass
class CellEvalRun:
    """Normalized outputs returned to the VCBench model evaluation pipeline."""

    summary_metrics: pd.DataFrame
    summary_metrics_dict: dict[str, pd.Series]
    perturbation_results: pd.DataFrame
    context_summary: pd.DataFrame
    manifest: dict[str, Any]
    output_dir: Path


def _load_metrics_evaluator():
    from VCBench._vendor.cell_eval import MetricsEvaluator

    return MetricsEvaluator


def _to_pandas(frame: Any) -> pd.DataFrame:
    if isinstance(frame, pd.DataFrame):
        return frame.copy()
    if hasattr(frame, "to_pandas"):
        return frame.to_pandas()
    return pd.DataFrame(frame)


def _matrix_data(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix.data)
    return np.asarray(matrix)


def _validate_finite(adata: Any, label: str) -> None:
    values = _matrix_data(adata.X)
    if not np.isfinite(values).all():
        count = int((~np.isfinite(values)).sum())
        raise ValueError(f"{label} expression contains {count} non-finite values")


def _negative_count(adata: Any) -> int:
    return int((_matrix_data(adata.X) < 0).sum())


def _clip_negative_inplace(adata: Any) -> None:
    if sparse.issparse(adata.X):
        adata.X.data = np.maximum(adata.X.data, 0)
        adata.X.eliminate_zeros()
    else:
        adata.X = np.maximum(np.asarray(adata.X), 0)


def _prepare_pair(
    predicted_adata: Any,
    reference_adata: Any,
    *,
    features: Sequence[str] | None,
    settings: CellEvalSettings,
) -> tuple[Any, Any, dict[str, int]]:
    if features is None:
        features = list(map(str, reference_adata.var_names))
    else:
        features = list(map(str, features))

    missing_pred = sorted(set(features) - set(map(str, predicted_adata.var_names)))
    missing_ref = sorted(set(features) - set(map(str, reference_adata.var_names)))
    if missing_pred or missing_ref:
        raise ValueError(
            "cell-eval feature mismatch: "
            f"missing from prediction={missing_pred[:10]}, "
            f"missing from reference={missing_ref[:10]}"
        )

    pred = predicted_adata[:, features].copy()
    real = reference_adata[:, features].copy()
    _validate_finite(pred, "Predicted")
    _validate_finite(real, "Reference")

    reference_negative = _negative_count(real)
    if reference_negative:
        raise ValueError(
            f"Reference expression contains {reference_negative} negative values; "
            "cell-eval requires non-negative counts or normalized expression."
        )

    clipped = _negative_count(pred)
    if clipped and not settings.clip_negative_predictions:
        raise ValueError(
            f"Predicted expression contains {clipped} negative values and "
            "clip_negative_predictions is disabled."
        )
    if clipped:
        _clip_negative_inplace(pred)

    return pred, real, {
        "negative_prediction_values_clipped": clipped,
        "negative_reference_values": reference_negative,
    }


def _context_records(adata: Any, context_cols: Sequence[str]) -> list[tuple[str, ...]]:
    if not context_cols:
        return [()]
    missing = [column for column in context_cols if column not in adata.obs]
    if missing:
        raise ValueError(f"Missing cell-eval context columns: {missing}")
    records = adata.obs.loc[:, list(context_cols)].astype(str).drop_duplicates()
    return sorted(tuple(row) for row in records.itertuples(index=False, name=None))


def _context_mask(adata: Any, context_cols: Sequence[str], values: Sequence[str]):
    mask = np.ones(adata.n_obs, dtype=bool)
    for column, value in zip(context_cols, values):
        mask &= adata.obs[column].astype(str).to_numpy() == value
    return mask


def _context_name(context_cols: Sequence[str], values: Sequence[str], index: int) -> str:
    if not context_cols:
        return "all"
    raw = "__".join(f"{column}={value}" for column, value in zip(context_cols, values))
    safe = re.sub(r"[^A-Za-z0-9_.=-]+", "-", raw).strip("-")
    return f"{index:03d}_{safe[:160]}"


def _perturbations(adata: Any, pert_col: str) -> set[str]:
    if pert_col not in adata.obs:
        raise ValueError(f"Perturbation column {pert_col!r} is missing from AnnData.obs")
    return set(adata.obs[pert_col].astype(str))


def evaluate_with_cell_eval(
    predicted_adata: Any,
    reference_adata: Any,
    *,
    pert_col: str,
    control_pert: str,
    model_name: str,
    output_dir: str | Path,
    features: Sequence[str] | None = None,
    context_cols: Sequence[str] = (),
    settings: CellEvalSettings | Mapping[str, Any] | None = None,
    evaluator_cls: Any | None = None,
) -> CellEvalRun:
    """Run cell-eval independently in each biological covariate context."""

    if not isinstance(settings, CellEvalSettings):
        settings = CellEvalSettings.from_mapping(settings)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred, real, preprocessing = _prepare_pair(
        predicted_adata,
        reference_adata,
        features=features,
        settings=settings,
    )
    context_cols = tuple(context_cols)
    pred_contexts = _context_records(pred, context_cols)
    real_contexts = _context_records(real, context_cols)
    if pred_contexts != real_contexts:
        raise ValueError(
            "Prediction/reference context mismatch: "
            f"prediction={pred_contexts}, reference={real_contexts}"
        )

    using_test_double = evaluator_cls is not None
    if evaluator_cls is None:
        evaluator_cls = _load_metrics_evaluator()
    evaluator_module = evaluator_cls.__module__
    evaluator_module_file = getattr(sys.modules.get(evaluator_module), "__file__", None)

    result_frames: list[pd.DataFrame] = []
    context_rows: list[dict[str, Any]] = []
    context_manifests: list[dict[str, Any]] = []
    skipped_contexts: list[dict[str, Any]] = []
    context_adaptive_skips: list[dict[str, Any]] = []

    for index, values in enumerate(real_contexts):
        context_id = _context_name(context_cols, values, index)
        pred_sub = pred[_context_mask(pred, context_cols, values)].copy()
        real_sub = real[_context_mask(real, context_cols, values)].copy()
        pred_perts = _perturbations(pred_sub, pert_col)
        real_perts = _perturbations(real_sub, pert_col)
        if pred_perts != real_perts:
            raise ValueError(
                f"Perturbation mismatch in context {context_id}: "
                f"prediction={sorted(pred_perts)}, reference={sorted(real_perts)}"
            )
        if control_pert not in real_perts:
            raise ValueError(f"Control {control_pert!r} is missing in context {context_id}")
        non_control = sorted(real_perts - {control_pert})
        if not non_control:
            skipped_contexts.append(
                {"context_id": context_id, "reason": "control-only context"}
            )
            continue

        context_dir = output_dir / "contexts" / context_id
        context_dir.mkdir(parents=True, exist_ok=True)
        context_skip_metrics = set(settings.skip_metrics)
        if len(non_control) < MIN_COMPARATIVE_PERTURBATIONS:
            context_skip_metrics.update(COMPARATIVE_METRICS)
            for metric in COMPARATIVE_METRICS:
                context_adaptive_skips.append(
                    {
                        "context_id": context_id,
                        "metric": metric,
                        "reason": (
                            "requires at least "
                            f"{MIN_COMPARATIVE_PERTURBATIONS} non-control "
                            "perturbations for a non-degenerate comparison"
                        ),
                        "n_perturbations": len(non_control),
                    }
                )
        if len(non_control) < MIN_CLUSTERING_PERTURBATIONS:
            context_skip_metrics.add(CLUSTERING_METRIC)
            context_adaptive_skips.append(
                {
                    "context_id": context_id,
                    "metric": CLUSTERING_METRIC,
                    "reason": (
                        "requires at least "
                        f"{MIN_CLUSTERING_PERTURBATIONS} non-control perturbations"
                    ),
                    "n_perturbations": len(non_control),
                }
            )
        evaluator = evaluator_cls(
            adata_pred=pred_sub,
            adata_real=real_sub,
            control_pert=control_pert,
            pert_col=pert_col,
            de_method=settings.de_method,
            num_threads=settings.num_threads,
            batch_size=settings.batch_size,
            outdir=str(context_dir),
            allow_discrete=settings.allow_discrete,
            pdex_kwargs=dict(settings.pdex_kwargs or {}),
            skip_de=settings.profile in {"anndata", "pds"},
        )
        results, agg_results = evaluator.compute(
            profile=settings.profile,
            metric_configs=dict(settings.metric_configs or {}),
            skip_metrics=sorted(context_skip_metrics) or None,
            basename="results.csv",
            write_csv=True,
            break_on_error=settings.break_on_error,
        )
        results_df = _to_pandas(results)
        agg_df = _to_pandas(agg_results)
        if "perturbation" not in results_df:
            raise ValueError(
                f"cell-eval results for context {context_id} lack 'perturbation'"
            )

        results_df.insert(0, "context_id", context_id)
        for column, value in reversed(list(zip(context_cols, values))):
            results_df.insert(1, column, value)
        result_frames.append(results_df)

        metric_columns = [
            column
            for column in results_df.columns
            if column not in {"context_id", "perturbation", *context_cols}
            and pd.api.types.is_numeric_dtype(results_df[column])
        ]
        row: dict[str, Any] = {
            "context_id": context_id,
            **dict(zip(context_cols, values)),
            "n_pred_cells": int(pred_sub.n_obs),
            "n_real_cells": int(real_sub.n_obs),
            "n_perturbations": len(non_control),
        }
        row.update({column: float(results_df[column].mean()) for column in metric_columns})
        context_rows.append(row)
        context_manifests.append(
            {
                "context_id": context_id,
                "values": dict(zip(context_cols, values)),
                "n_pred_cells": int(pred_sub.n_obs),
                "n_real_cells": int(real_sub.n_obs),
                "n_perturbations": len(non_control),
                "adaptive_skipped_metrics": sorted(
                    context_skip_metrics - set(settings.skip_metrics)
                ),
                "metrics": metric_columns,
                "native_results": str(context_dir / "results.csv"),
                "native_aggregate_results": str(context_dir / "agg_results.csv"),
                "aggregate_schema": list(agg_df.columns),
            }
        )

    if not result_frames:
        raise ValueError("No evaluable context contains both control and perturbation cells")

    perturbation_results = pd.concat(result_frames, ignore_index=True, sort=False)
    context_summary = pd.DataFrame(context_rows)
    metadata_columns = {
        "context_id",
        "n_pred_cells",
        "n_real_cells",
        "n_perturbations",
        *context_cols,
    }
    metric_columns = [
        column
        for column in context_summary.columns
        if column not in metadata_columns
        and pd.api.types.is_numeric_dtype(context_summary[column])
    ]
    metric_means = context_summary[metric_columns].mean(axis=0, skipna=True)
    summary_metrics = metric_means.to_frame(name=model_name)
    summary_metrics.index.name = "metric"
    summary_metrics_dict = {
        metric: pd.Series({model_name: float(value)})
        for metric, value in metric_means.items()
    }

    perturbation_path = output_dir / "results_by_perturbation.csv"
    context_path = output_dir / "summary_by_context.csv"
    summary_path = output_dir / "summary.csv"
    perturbation_results.to_csv(perturbation_path, index=False)
    context_summary.to_csv(context_path, index=False)
    summary_metrics.to_csv(summary_path, index_label="metric")

    manifest = {
        "backend": "vcbench_vendored_cell_eval",
        "cell_eval_version": CELL_EVAL_VERSION,
        "cell_eval_source_namespace": (
            "test-double" if using_test_double else CELL_EVAL_SOURCE_NAMESPACE
        ),
        "cell_eval_source_artifact_sha256": CELL_EVAL_SOURCE_ARTIFACT_SHA256,
        "metrics_evaluator_module": evaluator_module,
        "metrics_evaluator_file": (
            str(Path(evaluator_module_file).resolve()) if evaluator_module_file else None
        ),
        "external_cell_eval_distribution_used": False,
        "model_name": model_name,
        "perturbation_column": pert_col,
        "control_perturbation": control_pert,
        "context_columns": list(context_cols),
        "settings": asdict(settings),
        "input": {
            "n_pred_cells": int(pred.n_obs),
            "n_real_cells": int(real.n_obs),
            "n_genes": int(real.n_vars),
            **preprocessing,
        },
        "contexts": context_manifests,
        "skipped_contexts": skipped_contexts,
        "context_adaptive_skips": context_adaptive_skips,
        "outputs": {
            "perturbation_results": str(perturbation_path),
            "context_summary": str(context_path),
            "summary": str(summary_path),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    return CellEvalRun(
        summary_metrics=summary_metrics,
        summary_metrics_dict=summary_metrics_dict,
        perturbation_results=perturbation_results,
        context_summary=context_summary,
        manifest=manifest,
        output_dir=output_dir,
    )
