# Built-in cell-eval backend

VCBench contains a source-integrated, version-pinned implementation compatible
with `cell-eval==0.6.6`. Evaluation runs inside the VCBench process; users do
not install or invoke a separate `cell-eval` package.

## Production execution path

The default configuration is:

```yaml
data:
  evaluation:
    backend: cell_eval
```

`PerturbationModel._run_evaluation_per_cellclass()` routes predictions to
`VCBench.analysis.benchmarks.cell_eval_adapter.evaluate_with_cell_eval()`. The
adapter imports the evaluator from the repository-owned namespace:

```python
from VCBench._vendor.cell_eval import MetricsEvaluator
```

There is no production import of top-level `cell_eval`, no subprocess call to
another interpreter, and no runtime download of upstream source. The vendored
implementation is packaged under:

```text
src/VCBench/_vendor/cell_eval/
```

The legacy VCBench evaluator remains available only through the explicit
override `data.evaluation.backend=legacy`.

## Source provenance

- Upstream: <https://github.com/ArcInstitute/cell-eval>
- Compatible version: `0.6.6`
- Upstream wheel SHA256:
  `fcf72a07fb08c696695d678b29b027807460bcf91bce831eb055360d997e29d4`
- License: MIT
- Machine-readable provenance:
  `src/VCBench/_vendor/cell_eval/UPSTREAM.json`
- Namespace-change record:
  `src/VCBench/_vendor/cell_eval/UPSTREAM.md`

Runtime dependencies used by the integrated source, including `pdex`,
`polars`, `igraph`, and `PyYAML`, are VCBench dependencies. The external
`cell-eval` distribution is not a package dependency or optional extra.

## Input and aggregation contract

The adapter requires prediction and reference `AnnData` objects with matching
genes, perturbations, controls, and biological contexts. It validates finite
values, records any configured negative-prediction clipping, evaluates each
residual context independently, and averages context summaries without
replacing missing or undefined values with zero.

Metrics that require multiple perturbations are skipped explicitly for
undersized contexts. Every adaptive skip is written to the run manifest.

## Runtime provenance

Each evaluation writes a manifest containing:

- `backend=vcbench_vendored_cell_eval`;
- `cell_eval_version=0.6.6`;
- `cell_eval_source_namespace=VCBench._vendor.cell_eval`;
- the upstream source artifact SHA256;
- the resolved module and local source-file path for `MetricsEvaluator`;
- `external_cell_eval_distribution_used=false`;
- input dimensions, context boundaries, preprocessing, skipped metrics, and
  output paths.

These fields make the implementation identity auditable from each formal run,
without relying on the Python environment in which the result is later read.

## Packaging check

After building a wheel, the archive must contain
`VCBench/_vendor/cell_eval/__init__.py`, its metric modules, `LICENSE`,
`UPSTREAM.json`, and `UPSTREAM.md`. Importing the installed wheel in an
environment without external `cell-eval` must resolve `MetricsEvaluator` to a
path inside `VCBench/_vendor/cell_eval`.
